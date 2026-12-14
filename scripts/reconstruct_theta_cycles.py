import argparse
import re
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch
from extract_cifar_features import ARCHITECTURES, INPUT_ERRORS, cpu_session, load_model
from safetensors.torch import load_file, save_file

from theta_rebound.artifacts import new_artifact_directory, sha256, write_json
from theta_rebound.trajectory import read_json


def theta_assets(directory: Path, lape: Path | None) -> dict:
    model, preprocessing = directory / "model", directory / "preprocessing"
    weights = sorted(model.glob("*.safetensors"))
    if not directory.is_dir() or not weights:
        raise ValueError("Theta directory must contain local safetensors under model/")
    files = [
        model / "config.json",
        preprocessing / "lape_config.json",
        *weights,
        *sorted(model.glob("*.safetensors.index.json")),
    ]
    bundle = [preprocessing / "lape_index.json", preprocessing / "lape.safetensors"]
    if all(path.is_file() for path in bundle):
        files.extend(bundle)
    elif lape is None:
        raise ValueError("Provide --lape or a Theta directory with both bundled LAPE files")
    revision_file = directory / "REVISION.txt"
    revision = revision_file.read_bytes().strip() if revision_file.is_file() else b""
    return {
        "revision": revision.decode("ascii") if re.fullmatch(rb"[a-fA-F0-9]{40}", revision) else None,
        "files_sha256": {path.relative_to(directory).as_posix(): sha256(path) for path in files},
        "lape": {"sha256": sha256(lape)} if lape is not None else None,
    }


def load_pipeline(directory: Path):
    try:
        from theta import ThetaConfig, WeightSpacePipeline
    except ImportError as error:
        raise ImportError("Reconstruction requires the wsl-theta 1.0.2 runtime") from error

    settings = read_json(directory / "model" / "config.json")
    if not isinstance(settings, dict):
        raise ValueError("Theta model/config.json must contain a JSON object")
    try:
        config = ThetaConfig(**settings)
    except TypeError as error:
        raise ValueError(f"Invalid Theta model/config.json: {error}") from error
    pipeline = WeightSpacePipeline.from_pretrained(
        str(directory),
        config=config,
        local_files_only=True,
        use_safetensors=True,
    )
    pipeline.model.to("cpu").eval()
    return pipeline


def finite_state(model: torch.nn.Module, number: int) -> dict[str, torch.Tensor]:
    state = model.state_dict()
    for name, tensor in state.items():
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"Round {number} produced nonfinite checkpoint values in {name}")
    return state


@torch.inference_mode()
def reconstruct_cycles(
    theta_dir: Path,
    initial: Path,
    architecture: str,
    output_dir: Path,
    rounds: int,
    *,
    lape: Path | None = None,
    batch_size: int = 2,
    threads: int = 3,
) -> dict:
    if any(type(value) is not int or value < 1 for value in (rounds, batch_size, threads)):
        raise ValueError("rounds, batch size, and threads must be positive integers")
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture: {architecture}")
    with new_artifact_directory(output_dir) as stage, cpu_session(threads):
        theta_dir, initial, output_dir = theta_dir.resolve(), initial.resolve(), output_dir.resolve()
        lape = lape.resolve() if lape is not None else None
        location = initial.name
        if initial.is_relative_to(output_dir.parent):
            location = "../" + initial.relative_to(output_dir.parent).as_posix()
        initial_record = {"round": 0, "checkpoint": location, "sha256": sha256(initial)}
        theta = theta_assets(theta_dir, lape)
        try:
            theta["version"] = version("wsl-theta")
        except PackageNotFoundError:
            theta["version"] = None
        report: dict[str, Any] = {
            "schema_version": 1,
            "architecture": architecture,
            "device": "cpu",
            "torch_version": torch.__version__,
            "theta": theta,
            "batch_size": batch_size,
            "threads": threads,
            "seed": 0,
            "operation": "Each encode and decode takes the previous raw checkpoint as input.",
            "rounds": [initial_record],
        }
        model, _ = load_model(architecture, initial)
        finite_state(model, 0)
        lape_values = load_file(str(lape), device="cpu") if lape is not None else None
        pipeline = load_pipeline(theta_dir)
        for number in range(1, rounds + 1):
            print(f"Reconstructing {architecture} round {number}/{rounds} on CPU", flush=True)
            encoded = pipeline.encode(model, lape=lape_values, batch_size=batch_size)
            decoded = pipeline.decode(encoded, lape=lape_values, batch_size=batch_size)
            model.load_state_dict(decoded.state_dict, strict=True)
            state = {
                name: value.detach().cpu().contiguous() for name, value in finite_state(model, number).items()
            }
            name = f"round-{number:02d}.safetensors"
            checkpoint = stage / name
            save_file(state, str(checkpoint))
            report["rounds"].append(
                {
                    "round": number,
                    "checkpoint": name,
                    "sha256": sha256(checkpoint),
                    "input_sha256": report["rounds"][-1]["sha256"],
                    "latent_windows": len(encoded.latents),
                }
            )
            del decoded, encoded, state
        write_json(stage / "reconstruction.json", report)
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Reconstruct a local classifier recursively on CPU. Each raw decode becomes the next input.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument(
        "--theta-dir", type=Path, required=True, help="Local Theta model and preprocessing directory"
    )
    parser.add_argument("--initial", type=Path, required=True, help="Original W0 safetensors checkpoint")
    parser.add_argument("--architecture", choices=ARCHITECTURES, required=True)
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New or empty directory for checkpoints and report"
    )
    parser.add_argument("--rounds", type=int, required=True, help="Number of encode/decode cycles")
    parser.add_argument("--lape", type=Path, help="Optional local LAPE safetensors override")
    parser.add_argument("--batch-size", type=int, default=2, help="Theta windows per batch")
    parser.add_argument("--threads", type=int, default=3, help="PyTorch CPU threads")
    args = parser.parse_args(argv)
    try:
        reconstruct_cycles(
            args.theta_dir,
            args.initial,
            args.architecture,
            args.output_dir,
            args.rounds,
            lape=args.lape,
            batch_size=args.batch_size,
            threads=args.threads,
        )
    except INPUT_ERRORS as error:
        parser.error(str(error))
    print(f"Saved checkpoints and reconstruction.json to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
