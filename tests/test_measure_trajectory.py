import json
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest
import torch

from theta_rebound.trajectory import load_experiment, select_rebound


@pytest.fixture
def measurement(monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts" / "measure_cifar_trajectory.py"
    monkeypatch.syspath_prepend(str(script.parent))
    spec = spec_from_file_location("measure_cifar_trajectory", script)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.torch, "set_num_threads", lambda _: None)
    return module


def input_file(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents)
    return path


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def test_both_datasets_use_ordered_evaluation_copies_and_raw_manifest_paths(
    tmp_path, measurement, monkeypatch
):
    root = tmp_path / "archive"
    raw = [
        input_file(root / name, f"raw {i}".encode())
        for i, name in enumerate(
            ("states/W0.safetensors", "states/rebuild-8.safetensors", "states/rebuild-2.safetensors")
        )
    ]
    copies = [
        raw[0],
        input_file(root / "eval/bn-8.safetensors", b"BN state 8"),
        input_file(root / "eval/bn-2.safetensors", b"BN state 2"),
    ]
    parquet = input_file(tmp_path / "data/test.parquet", b"synthetic parquet")
    images, labels = parquet.parent / "v6_data.npy", parquet.parent / "v6_labels.npy"
    np.save(images, np.zeros((2, 32, 32, 3), dtype=np.uint8))
    np.save(labels, np.array([0, 0], dtype=np.int32))
    loads, scored = [], []

    def read_parquet(path):
        assert path == parquet
        return np.zeros((3, 32, 32, 3), dtype=np.uint8), np.array([1, 1, 0], dtype=np.int64)

    def load_model(architecture, path):
        assert architecture == "resnet18"
        loads.append(path)
        return int(path == copies[1]), object()

    def extract_features(model, _classifier, inputs, batch_size):
        assert batch_size == 2
        scored.append(len(inputs))
        logits = torch.zeros(len(inputs), 10)
        logits[:, model] = 1.0
        return torch.zeros(len(inputs), 5), logits

    monkeypatch.setattr(measurement, "read_cifar10", read_parquet)
    monkeypatch.setattr(measurement, "load_model", load_model)
    monkeypatch.setattr(measurement, "extract_features", extract_features)
    output = tmp_path / "manifests/resnet-seed01.json"
    measurement.main(
        [
            "--checkpoint-root",
            str(root),
            "--architecture",
            "resnet18",
            "--model",
            "rn-seed01",
            "--checkpoints",
            *(str(path.relative_to(root)) for path in raw),
            "--eval-checkpoints",
            *(str(path) for path in copies),
            "--cifar10-parquet",
            str(parquet),
            "--cifar101-images",
            str(images),
            "--cifar101-labels",
            str(labels),
            "--batch-size",
            "2",
            "--output",
            str(output),
        ]
    )

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert loads == copies and scored == [3, 2] * 3
    assert payload["schema_version"] == 1
    assert payload["head"] == {"weight": "fc.weight", "bias": "fc.bias"}
    assert payload["dataset_sha256"] == {
        "CIFAR-10": [digest(parquet)],
        "CIFAR-10.1-v6": [digest(images), digest(labels)],
    }
    for i, (entry, path, measured) in enumerate(zip(payload["rounds"], raw, copies, strict=True)):
        assert entry["round"] == i
        assert entry["checkpoint"] == path.relative_to(root).as_posix() and entry["sha256"] == digest(path)
        assert entry["evaluation_checkpoint"] == measured.relative_to(root).as_posix()
        assert entry["evaluation_checkpoint_sha256"] == digest(measured)
        assert all(
            type(stat["correct"]) is int and type(stat["examples"]) is int
            for stat in entry["scores"].values()
        )
    experiment = load_experiment(output, root)
    assert experiment.model == "rn-seed01" and experiment.weight_key == "fc.weight"
    assert [row.scores["CIFAR-10"].correct for row in experiment.rounds] == [1, 2, 1]
    assert [row.scores["CIFAR-10.1-v6"].correct for row in experiment.rounds] == [2, 0, 2]
    assert select_rebound(experiment, "CIFAR-10", first_round=0).before.path == raw[0]


def test_single_dataset_defaults_to_raw_evaluation(tmp_path, measurement, monkeypatch):
    first = input_file(tmp_path / "w0.safetensors", b"W0")
    second = input_file(tmp_path / "w1.safetensors", b"W1")
    images, labels = tmp_path / "images.npy", tmp_path / "labels.npy"
    np.save(images, np.zeros((1, 32, 32, 3), dtype=np.uint8))
    np.save(labels, np.array([0]))
    monkeypatch.setattr(measurement, "load_model", lambda *_: (object(), object()))
    monkeypatch.setattr(measurement, "extract_features", lambda *_: (None, torch.zeros(1, 10)))
    output = tmp_path / "trajectory.json"
    measurement.main(
        [
            "--checkpoint-root",
            str(tmp_path),
            "--architecture",
            "vit_s4",
            "--checkpoints",
            first.name,
            second.name,
            "--cifar101-images",
            str(images),
            "--cifar101-labels",
            str(labels),
            "--output",
            str(output),
        ]
    )
    manifest = load_experiment(output)
    assert manifest.model == "vit_s4" and manifest.weight_key == "head.weight"
    rows = json.loads(output.read_text(encoding="utf-8"))["rounds"]
    for row in rows:
        assert row["checkpoint"] == row["evaluation_checkpoint"]
        assert row["sha256"] == row["evaluation_checkpoint_sha256"]
        assert row["scores"] == {"CIFAR-10.1-v6": {"correct": 1, "examples": 1}}


def test_invalid_inputs_fail_before_inference(tmp_path, measurement, capsys):
    root = tmp_path / "archive"
    first = input_file(root / "w0.safetensors", b"W0")
    second = input_file(root / "w1.safetensors", b"W1")
    outside = input_file(tmp_path / "outside.safetensors", b"another file")
    parquet = tmp_path / "test.parquet"
    required = [
        "--checkpoint-root",
        str(root),
        "--architecture",
        "resnet18",
        "--checkpoints",
        first.name,
        second.name,
    ]
    cases = [
        (["--output", str(tmp_path / "trajectory.json")], "at least one CIFAR test dataset"),
        (
            ["--output", str(tmp_path / "trajectory.json"), "--cifar101-images", "images.npy"],
            "supplied together",
        ),
        (
            [
                "--output",
                str(tmp_path / "trajectory.json"),
                "--cifar10-parquet",
                str(parquet),
                "--eval-checkpoints",
                first.name,
            ],
            "one entry per raw checkpoint",
        ),
        (
            [
                "--output",
                str(tmp_path / "trajectory.json"),
                "--cifar10-parquet",
                str(parquet),
                "--eval-checkpoints",
                first.name,
                str(outside),
            ],
            "under --checkpoint-root",
        ),
        (["--output", str(first), "--cifar10-parquet", str(parquet)], "--output must differ"),
    ]
    for extras, expected in cases:
        with pytest.raises(SystemExit) as error:
            measurement.main([*required, *extras])
        assert error.value.code == 2
        assert expected in capsys.readouterr().err
    assert first.read_bytes() == b"W0"


def test_failed_later_round_does_not_publish_manifest(tmp_path, measurement, monkeypatch, capsys):
    first = input_file(tmp_path / "w0.safetensors", b"W0")
    second = input_file(tmp_path / "w1.safetensors", b"W1")
    parquet = input_file(tmp_path / "test.parquet", b"fixture")
    output = tmp_path / "trajectory.json"
    monkeypatch.setattr(
        measurement, "read_cifar10", lambda _: (np.zeros((1, 32, 32, 3), dtype=np.uint8), np.array([0]))
    )
    monkeypatch.setattr(measurement, "load_model", lambda _, path: (path, object()))

    def predict(path, *_):
        if path == second:
            raise RuntimeError("synthetic incomplete round")
        return None, torch.zeros(1, 10)

    monkeypatch.setattr(measurement, "extract_features", predict)
    with pytest.raises(SystemExit) as error:
        measurement.main(
            [
                "--checkpoint-root",
                str(tmp_path),
                "--architecture",
                "vit_s4",
                "--checkpoints",
                first.name,
                second.name,
                "--cifar10-parquet",
                str(parquet),
                "--output",
                str(output),
            ]
        )
    assert error.value.code == 2
    assert "incomplete round" in capsys.readouterr().err
    assert not output.exists()


def test_existing_manifest_is_not_replaced(tmp_path, measurement, capsys):
    first = input_file(tmp_path / "w0.safetensors", b"W0")
    second = input_file(tmp_path / "w1.safetensors", b"W1")
    output = input_file(tmp_path / "trajectory.json", b"previous manifest")
    with pytest.raises(SystemExit) as error:
        measurement.main(
            [
                "--checkpoint-root",
                str(tmp_path),
                "--architecture",
                "vit_s4",
                "--checkpoints",
                first.name,
                second.name,
                "--cifar10-parquet",
                str(tmp_path / "test.parquet"),
                "--output",
                str(output),
            ]
        )
    assert error.value.code == 2
    assert "already exists" in capsys.readouterr().err
    assert output.read_bytes() == b"previous manifest"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("sha256", "0" * 64, "SHA-256 mismatch"),
        ("input_sha256", "0" * 64, "input chain"),
        ("round", True, "consecutive"),
        ("checkpoint", "../outside.safetensors", "under --checkpoint-root"),
    ],
)
def test_reconstruction_rejects_broken_chain_before_inference(
    tmp_path, measurement, field, value, message, capsys
):
    root = tmp_path / "archive"
    first = input_file(root / "w0.safetensors", b"W0")
    second = input_file(root / "w1.safetensors", b"W1")
    input_file(tmp_path / "outside.safetensors", b"W1")
    report = root / "reconstruction.json"
    payload = {
        "schema_version": 1,
        "architecture": "vit_s4",
        "rounds": [
            {"round": 0, "checkpoint": str(first), "sha256": digest(first)},
            {"round": 1, "checkpoint": second.name, "sha256": digest(second), "input_sha256": digest(first)},
        ],
    }
    payload["rounds"][1][field] = value
    report.write_text(json.dumps(payload), encoding="utf-8")
    output = tmp_path / "trajectory.json"
    with pytest.raises(SystemExit) as error:
        measurement.main(
            [
                "--checkpoint-root",
                str(root),
                "--architecture",
                "vit_s4",
                "--reconstruction",
                str(report),
                "--cifar10-parquet",
                str(tmp_path / "absent.parquet"),
                "--output",
                str(output),
            ]
        )
    assert error.value.code == 2
    assert message in capsys.readouterr().err
    assert not output.exists()
