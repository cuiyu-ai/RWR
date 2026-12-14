import shutil
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file


@pytest.fixture
def bridge(monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts" / "reconstruct_theta_cycles.py"
    monkeypatch.syspath_prepend(str(script.parent))
    spec = spec_from_file_location("reconstruct_theta_cycles", script)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.torch, "set_num_threads", lambda _value: None)
    return module


@pytest.fixture
def local_inputs(tmp_path):
    directory = tmp_path / "theta"
    (directory / "model").mkdir(parents=True)
    (directory / "preprocessing").mkdir()
    (directory / "model" / "config.json").write_text('{"d_model": 32}', encoding="utf-8")
    (directory / "preprocessing" / "lape_config.json").write_text("{}", encoding="utf-8")
    (directory / "REVISION.txt").write_text("a" * 40 + "\n", encoding="utf-8")
    initial, lape = tmp_path / "initial.safetensors", tmp_path / "lape.safetensors"
    save_file({"weight": torch.tensor([[0.0]])}, str(initial))
    save_file({"weight": torch.ones(2)}, str(lape))
    save_file({"stub": torch.ones(1)}, str(directory / "model" / "model.safetensors"))
    return directory, initial, lape


def tiny_model(architecture, checkpoint):
    assert architecture == "vit_s4"
    model = torch.nn.Linear(1, 1, bias=False)
    model.load_state_dict(load_file(str(checkpoint)), strict=True)
    return model.eval(), model


def test_offline_pipeline_and_ordered_raw_chain(bridge, local_inputs, tmp_path, monkeypatch):
    directory, initial, lape = local_inputs
    output = tmp_path / "output"
    output.mkdir()
    inputs = []

    class Config:
        def __init__(self, **settings):
            assert settings == {"d_model": 32}

    class Pipeline:
        model = torch.nn.Identity()

        @staticmethod
        def from_pretrained(path, *, config, local_files_only, use_safetensors):
            assert path == str(directory) and isinstance(config, Config)
            assert local_files_only is True and use_safetensors is True
            return Pipeline()

        def encode(self, model, *, lape, batch_size):
            assert batch_size == 2 and torch.equal(lape["weight"], torch.ones(2))
            weight = model.state_dict()["weight"].clone()
            inputs.append(weight.item())
            return SimpleNamespace(latents=[weight])

        def decode(self, encoded, *, lape, batch_size):
            assert batch_size == 2 and torch.equal(lape["weight"], torch.ones(2))
            return SimpleNamespace(state_dict={"weight": encoded.latents[0] + 1})

    monkeypatch.setitem(
        sys.modules, "theta", SimpleNamespace(ThetaConfig=Config, WeightSpacePipeline=Pipeline)
    )
    monkeypatch.setattr(bridge, "load_model", tiny_model)
    report = bridge.reconstruct_cycles(directory, initial, "vit_s4", output, 3, lape=lape, threads=1)
    assert inputs == [0, 1, 2]
    assert sorted(p.name for p in output.iterdir()) == [
        "reconstruction.json",
        "round-01.safetensors",
        "round-02.safetensors",
        "round-03.safetensors",
    ]
    assert bridge.read_json(output / "reconstruction.json") == report
    assert report["theta"]["revision"] == "a" * 40
    assert "directory" not in report["theta"]
    assert report["theta"]["lape"] == {"sha256": bridge.sha256(lape)}
    previous = bridge.sha256(initial)
    assert report["rounds"][0] == {"round": 0, "checkpoint": f"../{initial.name}", "sha256": previous}
    for number, row in enumerate(report["rounds"][1:], start=1):
        checkpoint = output / row["checkpoint"]
        assert row["round"] == number and row["input_sha256"] == previous
        assert row["sha256"] == bridge.sha256(checkpoint)
        assert load_file(str(checkpoint))["weight"].item() == number
        previous = row["sha256"]
    assert not list(tmp_path.glob(".tr-*"))


def test_revision_file_does_not_export_free_text(bridge, local_inputs):
    directory, _, lape = local_inputs
    (directory / "REVISION.txt").write_text(f"{'a' * 40}\n{directory}", encoding="utf-8")
    assert bridge.theta_assets(directory, lape)["revision"] is None


def test_foreign_output_is_rejected_before_opening_inputs(bridge, tmp_path):
    target = tmp_path / "foreign"
    target.mkdir()
    sentinel = target / "round-01.safetensors"
    sentinel.write_bytes(b"keep existing checkpoint")
    with pytest.raises(ValueError, match="new or empty"):
        bridge.reconstruct_cycles(
            tmp_path / "missing-theta", tmp_path / "missing-initial", "vit_s4", target, 1, threads=1
        )
    assert list(target.iterdir()) == [sentinel]
    assert sentinel.read_bytes() == b"keep existing checkpoint"


def test_invalid_decode_does_not_publish_partial_rounds(bridge, local_inputs, tmp_path, monkeypatch):
    directory, initial, lape = local_inputs
    target = tmp_path / "output"
    monkeypatch.setattr(bridge, "load_model", tiny_model)

    def encode(model, **_):
        return SimpleNamespace(latents=[model.state_dict()["weight"].clone()])

    def decode(encoded, **_):
        (weight,) = encoded.latents
        shape = (1, 1) if weight.item() == 0 else (1, 2)
        return SimpleNamespace(state_dict={"weight": torch.ones(shape)})

    monkeypatch.setattr(bridge, "load_pipeline", lambda _: SimpleNamespace(encode=encode, decode=decode))
    with pytest.raises(RuntimeError, match="size mismatch"):
        bridge.reconstruct_cycles(directory, initial, "vit_s4", target, 2, lape=lape, threads=1)
    assert not target.exists()
    assert not list(tmp_path.glob(".tr-*"))


@pytest.mark.parametrize("external", [False, True])
def test_measurement_accepts_relocated_reconstruction(bridge, local_inputs, tmp_path, monkeypatch, external):
    import measure_cifar_trajectory as measurement

    directory, initial, lape = local_inputs
    target = tmp_path / "archive" / "raw" if external else tmp_path / "raw"
    monkeypatch.setattr(bridge, "load_model", tiny_model)

    def encode(model, **_):
        return SimpleNamespace(latents=[model.weight.clone()])

    def decode(encoded, **_):
        return SimpleNamespace(state_dict={"weight": encoded.latents[0] + 1})

    monkeypatch.setattr(bridge, "load_pipeline", lambda _: SimpleNamespace(encode=encode, decode=decode))
    source = bridge.reconstruct_cycles(directory, initial, "vit_s4", target, 2, lape=lape, threads=1)
    root = tmp_path / "relocated"
    shutil.copytree(target, root / "raw")
    if external:
        assert source["rounds"][0]["checkpoint"] == initial.name
    first = "relocated.safetensors" if external else initial.name
    shutil.copyfile(initial, root / first)
    report = root / "raw" / "reconstruction.json"
    images, labels = root / "images.npy", root / "labels.npy"
    np.save(images, np.zeros((2, 32, 32, 3), dtype=np.uint8))
    np.save(labels, np.array([2, 2]))

    monkeypatch.setattr(measurement, "load_model", tiny_model)

    def predict(model, _classifier, inputs, _batch_size):
        logits = torch.zeros(len(inputs), 10)
        logits[:, int(model.weight.item())] = 1
        return None, logits

    monkeypatch.setattr(measurement, "extract_features", predict)
    manifest = root / "trajectory.json"
    measurement.main(
        [
            "--checkpoint-root",
            str(root),
            "--architecture",
            "vit_s4",
            "--reconstruction",
            str(report),
            *(["--initial", first] if external else []),
            "--cifar101-images",
            str(images),
            "--cifar101-labels",
            str(labels),
            "--output",
            str(manifest),
        ]
    )
    data = bridge.read_json(manifest)
    assert data["reconstruction_sha256"] == bridge.sha256(report)
    assert [row["sha256"] for row in data["rounds"]] == [row["sha256"] for row in source["rounds"]]
    assert [row["scores"]["CIFAR-10.1-v6"]["correct"] for row in data["rounds"]] == [0, 0, 2]
    assert [row["checkpoint"] for row in data["rounds"]] == [
        first,
        "raw/round-01.safetensors",
        "raw/round-02.safetensors",
    ]
    if external:
        with pytest.raises(ValueError, match="SHA-256 mismatch for round 0"):
            measurement.reconstruction_inputs(root, report, "vit_s4", Path("raw/round-01.safetensors"))
        with pytest.raises(ValueError, match="under --checkpoint-root"):
            measurement.reconstruction_inputs(root, report, "vit_s4", initial)
