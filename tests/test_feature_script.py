import sys
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "extract_cifar_features.py"
SPEC = spec_from_file_location("extract_cifar_features", SCRIPT)
adapter = module_from_spec(SPEC)
SPEC.loader.exec_module(adapter)


class SmallClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(3, 10)
        with torch.no_grad():
            self.head.weight.copy_(torch.arange(30, dtype=torch.float32).reshape(10, 3) / 31)
            self.head.bias.copy_(torch.arange(10, dtype=torch.float32) / 11)

    def project(self, inputs):
        vectors = inputs.flatten(1)
        return torch.stack((vectors[:, 1], 2 * vectors[:, 2], vectors[:, 3] - vectors[:, 0]), dim=1)

    def forward(self, inputs):
        return self.head(self.project(inputs))


def test_cifar101_npy_preserves_image_and_label_order(tmp_path):
    pixels = np.zeros((3, 32, 32, 3), dtype=np.uint8)
    pixels[:, 0, 0] = [[1, 10, 100], [4, 40, 240], [0, 128, 255]]
    images, labels = tmp_path / "images.npy", tmp_path / "labels.npy"
    np.save(images, pixels)
    np.save(labels, np.array([7, 0, 4], dtype=np.uint8))
    raw, targets = adapter.read_cifar101(images, labels)
    inputs, targets = adapter.normalize(raw, targets)
    expected = torch.from_numpy(pixels[:, 0, 0]).float() / 255 - torch.tensor(adapter.MEAN)
    expected /= torch.tensor(adapter.STD)
    torch.testing.assert_close(inputs[:, :, 0, 0], expected, rtol=0, atol=0)
    assert targets.dtype == np.int64
    np.testing.assert_array_equal(targets, [7, 0, 4])


def test_reader_requires_npy_without_python_objects(tmp_path):
    archive = tmp_path / "archive.npz"
    objects = tmp_path / "objects.npy"
    np.savez(archive, rows=np.arange(1))
    np.save(objects, np.array([{}], dtype=object))
    for path in (archive, objects):
        with pytest.raises(ValueError, match="numeric NPY array"):
            adapter.read_npy(path)


def test_cifar10_parquet_reads_embedded_rgb_in_order(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    image_module = pytest.importorskip("PIL.Image")
    colors = [(13, 29, 91), (202, 199, 17), (30, 0, 255)]
    encoded = []
    for color in colors:
        with BytesIO() as stream:
            image_module.new("RGB", (32, 32), color).save(stream, format="PNG")
            encoded.append({"bytes": stream.getvalue(), "path": None})
    path = tmp_path / "test.parquet"
    pq.write_table(pa.table({"img": encoded, "label": [5, 0, 9]}), path, row_group_size=1)
    images, targets = adapter.read_cifar10(path)
    assert images.dtype == np.uint8
    np.testing.assert_array_equal(images[:, 0, 0], colors)
    np.testing.assert_array_equal(images[:, 31, 31], colors)
    np.testing.assert_array_equal(targets, [5, 0, 9])


@pytest.mark.parametrize("labels", [[10, 0], [0, -1], [1.0, 2.0], [4]])
def test_normalize_rejects_invalid_labels(labels):
    images = np.zeros((2, 32, 32, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="label"):
        adapter.normalize(images, np.asarray(labels))


def test_hook_captures_classifier_inputs_in_batch_order():
    model = SmallClassifier().train()
    images = torch.arange(20, dtype=torch.float32).reshape(5, 4) / 20
    features, logits = adapter.extract_features(model, model.head, images, batch_size=2)
    expected = model.project(images)
    torch.testing.assert_close(features, expected, rtol=0, atol=0)
    torch.testing.assert_close(logits, model.head(expected))
    assert not model.training
    assert not model.head._forward_pre_hooks


def test_hook_is_removed_when_the_model_skips_the_classifier():
    classifier = nn.Linear(4, 10)
    with pytest.raises(ValueError, match="exactly once"):
        adapter.extract_features(nn.Identity(), classifier, torch.zeros(2, 4), batch_size=1)
    assert not classifier._forward_pre_hooks


def test_feature_cli_emits_aligned_cache_and_provenance(tmp_path, monkeypatch):
    checkpoint, images, labels = (tmp_path / name for name in ("w0.safetensors", "x.npy", "y.npy"))
    checkpoint.write_bytes(b"fixture checkpoint")
    np.save(images, np.arange(3 * 32 * 32 * 3, dtype=np.int32).astype(np.uint8).reshape(3, 32, 32, 3))
    np.save(labels, np.array([6, 4, 3]))
    expected_model = SmallClassifier()

    def load_model(architecture, path):
        assert (architecture, path) == ("vit_s4", checkpoint)
        return expected_model, expected_model.head

    monkeypatch.setattr(adapter, "load_model", load_model)
    monkeypatch.setattr(adapter.torch, "set_num_threads", lambda threads: None)
    output = tmp_path / "derived" / "features.npz"
    adapter.main(
        [
            "--checkpoint",
            str(checkpoint),
            "--architecture",
            "vit_s4",
            "--dataset",
            "cifar101",
            "--images",
            str(images),
            "--labels",
            str(labels),
            "--output",
            str(output),
            "--batch-size",
            "2",
        ]
    )
    inputs, _ = adapter.normalize(np.load(images), np.load(labels))
    expected_features = expected_model.project(inputs)
    with np.load(output, allow_pickle=False) as cache:
        assert set(cache.files) == {
            "features",
            "logits",
            "labels",
            "rows",
            "checkpoint_sha256",
            "dataset_sha256",
        }
        np.testing.assert_array_equal(cache["features"], expected_features.numpy())
        np.testing.assert_allclose(
            cache["logits"], expected_model.head(expected_features).detach().numpy(), atol=1e-6
        )
        np.testing.assert_array_equal(cache["labels"], [6, 4, 3])
        np.testing.assert_array_equal(cache["rows"], [0, 1, 2])
        assert cache["checkpoint_sha256"].item() == sha256(checkpoint.read_bytes()).hexdigest()
        assert cache["dataset_sha256"].tolist() == [
            sha256(path.read_bytes()).hexdigest() for path in (images, labels)
        ]


def test_npz_write_failure_removes_partial_cache(tmp_path, monkeypatch):
    output = tmp_path / "features.npz"

    def fail_after_partial_write(stream, **_arrays):
        stream.write(b"partial write")
        raise OSError("simulated write failure")

    monkeypatch.setattr(adapter.np, "savez_compressed", fail_after_partial_write)
    with pytest.raises(OSError, match="simulated"):
        adapter.save_npz(output, rows=np.arange(2))
    assert not list(tmp_path.iterdir())


def test_existing_cache_rejected_before_loading_data(tmp_path, capsys):
    output = tmp_path / "features.npz"
    output.write_bytes(b"existing cache")
    with pytest.raises(SystemExit) as error:
        adapter.main(
            [
                "--checkpoint",
                str(tmp_path / "absent.safetensors"),
                "--architecture",
                "vit_s4",
                "--dataset",
                "cifar10",
                "--images",
                str(tmp_path / "absent.parquet"),
                "--output",
                str(output),
            ]
        )
    assert error.value.code == 2
    assert "features.npz" in capsys.readouterr().err
    assert output.read_bytes() == b"existing cache"
    assert list(tmp_path.iterdir()) == [output]


def test_cpu_session_restores_rng_and_thread_count_after_exception():
    before = torch.get_rng_state()
    threads = torch.get_num_threads()
    with pytest.raises(RuntimeError, match="intentional"):
        with adapter.cpu_session(1):
            assert torch.get_num_threads() == 1
            torch.rand(10)
            raise RuntimeError("intentional error")
    assert torch.equal(torch.get_rng_state(), before)
    assert torch.get_num_threads() == threads


def test_cli_rejects_overwriting_input(tmp_path, capsys):
    checkpoint = tmp_path / "w0.safetensors"
    checkpoint.write_bytes(b"fixture checkpoint")
    with pytest.raises(SystemExit) as error:
        adapter.main(
            [
                "--checkpoint",
                str(checkpoint),
                "--architecture",
                "resnet18",
                "--dataset",
                "cifar10",
                "--images",
                str(tmp_path / "test.parquet"),
                "--output",
                str(checkpoint),
            ]
        )
    assert error.value.code == 2
    assert "--output must differ" in capsys.readouterr().err
    assert checkpoint.read_bytes() == b"fixture checkpoint"


def test_model_factory_uses_archived_architecture_arguments(tmp_path, monkeypatch):
    safetensors = pytest.importorskip("safetensors.torch")
    calls = []
    checkpoint = tmp_path / "w0.safetensors"
    weights = {"dummy": torch.tensor([1.0])}

    class Stub(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Identity()
            self.fc = nn.Identity()

        def load_state_dict(self, state_dict, strict=True):
            assert state_dict is weights and strict

    def load_file(path, device):
        assert path == str(checkpoint) and device == "cpu"
        return weights

    def vit_model(model_name, **kwargs):
        calls.append((model_name, kwargs))
        return Stub()

    def resnet_model(**kwargs):
        calls.append(("resnet18", kwargs))
        return Stub()

    monkeypatch.setattr(safetensors, "load_file", load_file)
    monkeypatch.setitem(sys.modules, "timm", SimpleNamespace(create_model=vit_model))
    monkeypatch.setitem(sys.modules, "torchvision.models", SimpleNamespace(resnet18=resnet_model))
    vit, vit_classifier = adapter.load_model("vit_s4", checkpoint)
    resnet, resnet_classifier = adapter.load_model("resnet18", checkpoint)
    assert calls == [
        (
            "vit_small_patch16_224",
            {"pretrained": False, "img_size": 32, "patch_size": 4, "num_classes": 10, "drop_path_rate": 0.1},
        ),
        ("resnet18", {"weights": None, "num_classes": 10}),
    ]
    assert vit_classifier is vit.head and resnet_classifier is resnet.fc
    assert not vit.training and not resnet.training
    assert (resnet.conv1.in_channels, resnet.conv1.out_channels) == (3, 64)
    assert (resnet.conv1.kernel_size, resnet.conv1.stride, resnet.conv1.padding) == ((3, 3), (1, 1), (1, 1))
    assert resnet.conv1.bias is None and isinstance(resnet.maxpool, nn.Identity)
