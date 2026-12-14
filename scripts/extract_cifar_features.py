import argparse
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from theta_rebound.artifacts import SafetensorError, atomic_write, require_new_output, sha256

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
ARCHITECTURES = ("vit_s4", "resnet18")
DATASETS = ("cifar10", "cifar101")
INPUT_ERRORS = (ImportError, OSError, RuntimeError, SafetensorError, ValueError)


@contextmanager
def cpu_session(threads: int) -> Iterator[None]:
    previous = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        try:
            torch.set_num_threads(threads)
            torch.random.default_generator.manual_seed(0)
            yield
        finally:
            torch.set_num_threads(previous)


def validate_destination(output: Path, inputs: Sequence[Path]) -> None:
    if output.resolve() in {path.resolve() for path in inputs}:
        raise ValueError("--output must differ from the checkpoint and dataset inputs")
    require_new_output(output)


def read_cifar10(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import pyarrow.parquet as pq
    from PIL import Image

    table = pq.read_table(path, columns=["img", "label"])
    images = np.empty((len(table), 32, 32, 3), dtype=np.uint8)
    for row, encoded in enumerate(table["img"]):
        record = encoded.as_py()
        if not isinstance(record, dict) or not isinstance(record.get("bytes"), bytes):
            raise ValueError(f"Expected embedded image bytes in Parquet row {row}")
        with Image.open(BytesIO(record["bytes"])) as image:
            if image.mode != "RGB" or image.size != (32, 32):
                raise ValueError(f"Expected a 32x32 RGB image in Parquet row {row}")
            images[row] = np.asarray(image)
    return images, np.asarray(table["label"].to_pylist())


def read_npy(path: Path) -> np.ndarray:
    with path.open("rb") as source:
        try:
            return np.lib.format.read_array(source, allow_pickle=False)
        except (EOFError, ValueError) as error:
            raise ValueError(f"Expected a numeric NPY array in {path}: {error}") from error


def read_cifar101(images: Path, labels: Path) -> tuple[np.ndarray, np.ndarray]:
    return read_npy(images), read_npy(labels)


def normalize(images: np.ndarray, labels: np.ndarray) -> tuple[Tensor, np.ndarray]:
    if images.ndim != 4 or images.shape[1:] != (32, 32, 3) or images.dtype != np.uint8:
        raise ValueError("Images must be a uint8 array with shape (N, 32, 32, 3)")
    if len(images) == 0 or labels.shape != (len(images),):
        raise ValueError("Expected one label per image and at least one image")
    if labels.dtype.kind not in "iu" or (labels < 0).any() or (labels >= 10).any():
        raise ValueError("CIFAR labels must be integers from 0 to 9")
    inputs = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).contiguous().float().div_(255)
    mean = torch.tensor(MEAN, dtype=torch.float32)[None, :, None, None]
    std = torch.tensor(STD, dtype=torch.float32)[None, :, None, None]
    inputs.sub_(mean).div_(std)
    return inputs, labels.astype(np.int64, copy=False)


def load_model(architecture: str, checkpoint: Path) -> tuple[nn.Module, nn.Module]:
    from safetensors.torch import load_file

    if architecture == "vit_s4":
        import timm

        model = timm.create_model(
            "vit_small_patch16_224",
            pretrained=False,
            img_size=32,
            patch_size=4,
            num_classes=10,
            drop_path_rate=0.1,
        )
        classifier = model.head
    elif architecture == "resnet18":
        from torchvision.models import resnet18

        model = resnet18(weights=None, num_classes=10)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        classifier = model.fc
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
    model.load_state_dict(load_file(str(checkpoint), device="cpu"), strict=True)
    return model.eval(), classifier


@torch.inference_mode()
def extract_features(
    model: nn.Module, classifier: nn.Module, inputs: Tensor, batch_size: int
) -> tuple[Tensor, Tensor]:
    if type(batch_size) is not int or batch_size <= 0 or len(inputs) == 0:
        raise ValueError("Feature extraction requires a positive batch size and nonempty inputs")
    model.eval()
    pending: list[Tensor] = []
    feature_batches: list[Tensor] = []
    logit_batches: list[Tensor] = []

    def capture(_classifier: nn.Module, args: tuple[Tensor, ...]) -> None:
        if len(args) != 1 or not isinstance(args[0], Tensor):
            raise ValueError("The classifier must consume one tensor")
        pending.append(args[0].detach().clone())

    handle = classifier.register_forward_pre_hook(capture)
    try:
        for batch in inputs.split(batch_size):
            output = model(batch)
            if len(pending) != 1:
                raise ValueError("The model must use the classifier exactly once per batch")
            vectors = pending.pop()
            if (
                not isinstance(output, Tensor)
                or vectors.ndim != 2
                or output.ndim != 2
                or len(vectors) != len(batch)
                or len(output) != len(batch)
                or vectors.shape[1] == 0
                or output.shape[1] == 0
            ):
                raise ValueError("Classifier features and logits must be aligned matrices")
            feature_batches.append(vectors.cpu())
            logit_batches.append(output.cpu())
    finally:
        handle.remove()

    features, logits = torch.cat(feature_batches), torch.cat(logit_batches)
    if not torch.isfinite(features).all() or not torch.isfinite(logits).all():
        raise ValueError("Classifier features and logits must be finite")
    reproduced = classifier(features)
    if (
        not isinstance(reproduced, Tensor)
        or reproduced.shape != logits.shape
        or not torch.allclose(reproduced, logits, rtol=1e-5, atol=1e-5)
        or not torch.equal(reproduced.argmax(1), logits.argmax(1))
    ):
        raise ValueError("The captured features do not reproduce the original classifier predictions")
    return features, logits


def save_npz(output: Path, **arrays: np.ndarray) -> None:
    def write(path: Path) -> None:
        with path.open("wb") as stream:
            np.savez_compressed(stream, **arrays)

    atomic_write(output, write)


def extract_to_cache(args: argparse.Namespace) -> None:
    data_files = [args.images]
    if args.labels is not None:
        data_files.append(args.labels)
    validate_destination(args.output, [args.checkpoint, *data_files])
    checkpoint_sha = sha256(args.checkpoint)
    dataset_shas = [sha256(path) for path in data_files]
    images, labels = (
        read_cifar10(args.images) if args.labels is None else read_cifar101(args.images, args.labels)
    )
    inputs, labels = normalize(images, labels)
    model, classifier = load_model(args.architecture, args.checkpoint)
    print(f"Extracting {len(labels)} {args.dataset} rows with {args.architecture} on CPU", flush=True)
    features, logits = extract_features(model, classifier, inputs, args.batch_size)
    if logits.shape != (len(labels), 10):
        raise ValueError("Expected ten logits per CIFAR image")
    save_npz(
        args.output,
        features=features.numpy(),
        logits=logits.numpy(),
        labels=labels,
        rows=np.arange(len(labels), dtype=np.int64),
        checkpoint_sha256=np.asarray(checkpoint_sha),
        dataset_sha256=np.asarray(dataset_shas),
    )
    print(f"Saved {args.output}", flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Extract ordered CIFAR features and logits on CPU with source file fingerprints.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--checkpoint", required=True, type=Path, help="Local safetensors checkpoint")
    parser.add_argument("--architecture", required=True, choices=ARCHITECTURES)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument(
        "--images", required=True, type=Path, help="CIFAR-10 test Parquet or CIFAR-10.1 v6 data NPY"
    )
    parser.add_argument("--labels", type=Path, help="CIFAR-10.1 v6 label NPY, required only for cifar101")
    parser.add_argument("--output", required=True, type=Path, help="New NPZ file")
    parser.add_argument("--batch-size", type=int, default=256, help="Images per forward pass")
    parser.add_argument("--threads", type=int, default=3, help="PyTorch CPU threads")
    args = parser.parse_args(argv)
    if args.threads < 1 or args.batch_size < 1:
        parser.error("--threads and --batch-size must be positive")
    if (args.dataset == "cifar101") != (args.labels is not None):
        parser.error("--labels is required for cifar101 and must be omitted for cifar10")
    try:
        with cpu_session(args.threads):
            extract_to_cache(args)
    except INPUT_ERRORS as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
