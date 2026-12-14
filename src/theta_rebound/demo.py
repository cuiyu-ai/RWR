from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .artifacts import (
    SafetensorError,
    atomic_write,
    new_artifact_directory,
    sha256,
    write_checkpoint,
    write_json,
)

DESCRIPTION = "Create a six-checkpoint demonstration with synthetic features and edit configurations."


def create_demo(destination: Path) -> None:
    with new_artifact_directory(destination) as stage:
        _create_files(stage)


def _create_files(destination: Path) -> None:
    vectors = torch.arange(-2, 6, dtype=torch.float32).unsqueeze(1)
    labels = (vectors[:, 0] >= 2).long()
    rounds = []
    baseline_logits = None
    for n, shift in enumerate((-0.5, -1.5, -0.5, -4.5, -3.5, -2.5)):
        weights = torch.tensor([[0.0], [1.0]], dtype=torch.float32)
        bias = torch.tensor([0.0, shift], dtype=torch.float32)
        logits = torch.nn.functional.linear(vectors, weights, bias)
        path = destination / f"round-{n:02d}.safetensors"
        write_checkpoint(path, {"head.weight": weights, "head.bias": bias}, {"round": str(n)})
        rounds.append(
            {
                "round": n,
                "checkpoint": path.name,
                "sha256": sha256(path),
                "scores": {
                    "toy": {"correct": int((logits.argmax(1) == labels).sum()), "examples": len(labels)}
                },
            }
        )
        if n == 0:
            baseline_logits = logits
    assert baseline_logits is not None

    def save_cache(path: Path) -> None:
        with path.open("wb") as stream:
            np.savez_compressed(
                stream,
                features=vectors.numpy(),
                logits=baseline_logits.numpy(),
                labels=labels.numpy(),
                rows=np.arange(len(labels)),
                checkpoint_sha256=np.asarray(rounds[0]["sha256"]),
            )

    atomic_write(destination / "features.npz", save_cache)
    write_json(destination / "trajectory.json", {"schema_version": 1, "model": "toy", "rounds": rounds})
    translation = {"classes": [1], "family": "translation", "fields": "bias"}
    write_json(
        destination / "grid.json", [{**translation, "strength": strength} for strength in (0.25, 0.5, 1.0)]
    )
    write_json(destination / "spec.json", {**translation, "strength": 1.0})
    write_json(destination / "screen-rows.json", [0, 1, 3, 5])


def main() -> None:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("destination", type=Path, help="new or empty directory for demo files")
    args = parser.parse_args()
    try:
        create_demo(args.destination)
    except (OSError, ValueError, RuntimeError, SafetensorError) as error:
        parser.exit(2, f"make-demo: {error}\n")
    print(args.destination / "trajectory.json")


if __name__ == "__main__":
    main()
