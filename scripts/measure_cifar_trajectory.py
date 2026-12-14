import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from extract_cifar_features import (
    ARCHITECTURES,
    INPUT_ERRORS,
    MEAN,
    STD,
    cpu_session,
    extract_features,
    load_model,
    normalize,
    read_cifar10,
    read_cifar101,
    validate_destination,
)
from torch import Tensor

from theta_rebound.artifacts import sha256, write_json
from theta_rebound.trajectory import read_json

HEAD_KEYS = {"vit_s4": ("head.weight", "head.bias"), "resnet18": ("fc.weight", "fc.bias")}


def checkpoint_path(root: Path, path: Path) -> Path:
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"Checkpoint must be a file under --checkpoint-root: {path}")
    return resolved


def reconstruction_inputs(
    root: Path, report: Path, architecture: str, initial: Path | None = None
) -> list[tuple[Path, str]]:
    report = report.resolve()
    data = read_json(report)
    if (
        not isinstance(data, dict)
        or type(data.get("schema_version")) is not int
        or data["schema_version"] != 1
    ):
        raise ValueError("Expected a reconstruction report with schema_version 1")
    if data.get("architecture") != architecture:
        raise ValueError("The reconstruction architecture must match --architecture")
    rounds = data.get("rounds")
    if not isinstance(rounds, list) or len(rounds) < 2:
        raise ValueError("The reconstruction report must include W0 and at least one decoded round")
    verified: list[tuple[Path, str]] = []
    for number, row in enumerate(rounds):
        if not isinstance(row, dict) or type(row.get("round")) is not int or row["round"] != number:
            raise ValueError("Reconstruction rounds must be consecutive and start at 0")
        name = row.get("checkpoint")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Missing checkpoint path for round {number}")
        if number and row.get("input_sha256") != verified[-1][1]:
            raise ValueError(f"Broken reconstruction input chain at round {number}")
        if number == 0 and initial is not None:
            path = initial
        elif number == 0 and "initial_relative_to_parent" in data:
            relative = data["initial_relative_to_parent"]
            if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
                raise ValueError("Invalid relative path for the original checkpoint")
            path = report.parent.parent / relative
        else:
            path = report.parent / name
        resolved = checkpoint_path(root, path)
        digest = sha256(resolved)
        if digest != row.get("sha256"):
            raise ValueError(f"Reconstruction SHA-256 mismatch for round {number}: {resolved}")
        verified.append((resolved, digest))
    return verified


def load_datasets(
    cifar10: Path | None, cifar101_images: Path | None, cifar101_labels: Path | None
) -> tuple[dict[str, tuple[Tensor, np.ndarray]], dict[str, list[str]]]:
    inputs, hashes = {}, {}
    if cifar10 is not None:
        hashes["CIFAR-10"] = [sha256(cifar10)]
        inputs["CIFAR-10"] = normalize(*read_cifar10(cifar10))
    if cifar101_images is not None and cifar101_labels is not None:
        hashes["CIFAR-10.1-v6"] = [sha256(cifar101_images), sha256(cifar101_labels)]
        inputs["CIFAR-10.1-v6"] = normalize(*read_cifar101(cifar101_images, cifar101_labels))
    return inputs, hashes


def measure(args: argparse.Namespace) -> None:
    root = args.checkpoint_root.resolve()
    if not root.is_dir():
        raise ValueError("--checkpoint-root must be an existing directory")
    if args.reconstruction is not None:
        checkpoints = reconstruction_inputs(root, args.reconstruction, args.architecture, args.initial)
    else:
        paths = [checkpoint_path(root, path) for path in args.checkpoints]
        checkpoints = [(path, sha256(path)) for path in paths]
    if args.eval_checkpoints is not None and len(args.eval_checkpoints) != len(checkpoints):
        raise ValueError("--eval-checkpoints must contain one entry per raw checkpoint, including W0")
    raw_paths = [path for path, _ in checkpoints]
    evaluation = (
        [checkpoint_path(root, path) for path in args.eval_checkpoints]
        if args.eval_checkpoints is not None
        else raw_paths
    )
    extra_inputs = (args.cifar10_parquet, args.cifar101_images, args.cifar101_labels, args.reconstruction)
    validate_destination(args.output, raw_paths + evaluation + [p for p in extra_inputs if p is not None])

    datasets, hashes = load_datasets(args.cifar10_parquet, args.cifar101_images, args.cifar101_labels)
    weight_key, bias_key = HEAD_KEYS[args.architecture]
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "model": args.model if args.model is not None else args.architecture,
        "head": {"weight": weight_key, "bias": bias_key},
        "dataset_sha256": hashes,
        "evaluation": {
            "architecture": args.architecture,
            "device": "cpu",
            "dtype": "float32",
            "batch_size": args.batch_size,
            "threads": args.threads,
            "torch_version": torch.__version__,
            "mean": MEAN,
            "std": STD,
        },
        "rounds": [],
    }
    if args.reconstruction is not None:
        manifest["reconstruction_sha256"] = sha256(args.reconstruction)
    for number, ((raw, raw_hash), measured) in enumerate(zip(checkpoints, evaluation, strict=True)):
        measured_hash = raw_hash if raw == measured else sha256(measured)
        model, classifier = load_model(args.architecture, measured)
        scores = {}
        for dataset, (inputs, labels) in datasets.items():
            _, logits = extract_features(model, classifier, inputs, args.batch_size)
            if logits.shape != (len(labels), 10):
                raise ValueError(f"Expected ten logits per image for round {number} on {dataset}")
            correct = int(np.count_nonzero(logits.argmax(dim=1).numpy() == labels))
            scores[dataset] = {"correct": correct, "examples": len(labels)}
            print(f"W{number} {dataset} {correct}/{len(labels)} correct", flush=True)
        manifest["rounds"].append(
            {
                "round": number,
                "checkpoint": raw.relative_to(root).as_posix(),
                "sha256": raw_hash,
                "evaluation_checkpoint": measured.relative_to(root).as_posix(),
                "evaluation_checkpoint_sha256": measured_hash,
                "scores": scores,
            }
        )
    write_json(args.output, manifest)
    print(f"Saved {args.output}", flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate an ordered sequence of CIFAR checkpoints and write a trajectory manifest.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--checkpoint-root", type=Path, required=True, help="Root containing all checkpoints")
    parser.add_argument("--architecture", choices=ARCHITECTURES, required=True)
    parser.add_argument("--model", help="Model name to record in the manifest, defaults to the architecture")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--checkpoints", type=Path, nargs="+", help="Raw W0, W1, ... in round order under --checkpoint-root"
    )
    group.add_argument(
        "--reconstruction", type=Path, help="Path to reconstruction.json with linked SHA-256 digests"
    )
    parser.add_argument(
        "--initial", type=Path, help="Relocated W0 under --checkpoint-root for --reconstruction"
    )
    parser.add_argument(
        "--eval-checkpoints",
        type=Path,
        nargs="+",
        help="Ordered evaluation copies, including W0, e.g. ResNet BN-calibrated states",
    )
    parser.add_argument(
        "--cifar10-parquet", type=Path, help="CIFAR-10 test Parquet with img and label columns"
    )
    parser.add_argument("--cifar101-images", type=Path, help="CIFAR-10.1 v6 image NPY")
    parser.add_argument("--cifar101-labels", type=Path, help="CIFAR-10.1 v6 label NPY")
    parser.add_argument("--output", type=Path, required=True, help="New manifest JSON file")
    parser.add_argument("--batch-size", type=int, default=256, help="Images per forward pass")
    parser.add_argument("--threads", type=int, default=3, help="PyTorch CPU threads")
    args = parser.parse_args(argv)

    if args.model is not None and not args.model.strip():
        parser.error("--model must be nonempty")
    if args.checkpoints is not None and len(args.checkpoints) < 2:
        parser.error("--checkpoints must list W0 and at least one reconstruction")
    if args.initial is not None and args.reconstruction is None:
        parser.error("--initial requires --reconstruction")
    if (args.cifar101_images is None) != (args.cifar101_labels is None):
        parser.error("--cifar101-images and --cifar101-labels must be supplied together")
    if args.cifar10_parquet is None and args.cifar101_images is None:
        parser.error("Provide at least one CIFAR test dataset")
    if args.batch_size < 1 or args.threads < 1:
        parser.error("--batch-size and --threads must be positive")
    try:
        with cpu_session(args.threads):
            measure(args)
    except INPUT_ERRORS as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
