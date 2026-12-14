import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from safetensors.torch import load_file

from theta_rebound import __version__, pack_head
from theta_rebound.artifacts import require_new_output, write_json
from theta_rebound.cli import main as run
from theta_rebound.evaluation import head_digest
from theta_rebound.trajectory import read_json

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def require_match(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, got {actual!r}")


def compare_counts(label: str, actual: dict[str, Any], expected: dict[str, Any]) -> None:
    for key in ("examples", "gain_count", "loss_count", "changed_count"):
        require_match(f"{label} {key}", actual[key], expected[key])
    for arm in ("baseline", "candidate"):
        require_match(f"{label} {arm}", actual[arm]["correct"], expected[arm]["correct"])


def replay(args: argparse.Namespace, tmp: Path) -> dict[str, Any]:
    controls = read_json(ROOT / "results" / "cycle-controls.json")
    start = controls["historical_reference_start"]
    manifest = EXAMPLES / "manifests" / "vit-seed01.json"
    common = ["--manifest", str(manifest), "--checkpoint-root", str(args.checkpoint_root), "--threads", "1"]
    datasets = (
        ("cifar10", "CIFAR-10", args.cifar10_features, []),
        (
            "complement",
            "CIFAR-10",
            args.cifar10_features,
            ["--exclude-rows", str(EXAMPLES / "splits" / "cifar10-screen.json")],
        ),
        ("cifar101", "CIFAR-10.1-v6", args.cifar101_features, []),
    )
    candidates = {}
    for name in ("14072", "13854"):
        reference = controls["fixed_recipes"][name][start]
        output = tmp / f"{name}.safetensors"
        report = tmp / f"{name}.json"
        run(
            [
                "edit",
                *common,
                "--dataset",
                "CIFAR-10",
                "--spec",
                str(EXAMPLES / "specs" / f"{name}.json"),
                "--verify-gate",
                "--output",
                str(output),
                "--report",
                str(report),
            ]
        )
        edit = read_json(report)
        require_match("Reference step", edit["reference"]["from_round"], start)
        digest = head_digest(pack_head(load_file(str(output), device="cpu")))
        require_match(f"Head {name}", digest, reference["head_sha256"])
        scores = {}
        for tag, dataset, cache, rows in datasets:
            pair_report = tmp / f"{name}-{tag}.json"
            run(
                [
                    "evaluate",
                    *common,
                    "--candidate",
                    str(output),
                    "--dataset",
                    dataset,
                    "--features",
                    str(cache),
                    *rows,
                    "--report",
                    str(pair_report),
                ]
            )
            pair = read_json(pair_report)
            compare_counts(f"{name} {tag}", pair, reference["raw"]["paired"][tag])
            scores[tag] = {key: value for key, value in pair.items() if key != "rows"}
        candidates[name] = {
            "head_sha256": digest,
            "gate": edit["full_gate"],
            "measurements": scores,
        }
    return {
        "version": __version__,
        "model": controls["fixed_model"],
        "start": start,
        "candidates": candidates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rebuild both ViT seed 01 edits and compare their head fingerprints and paired counts.",
        allow_abbrev=False,
    )
    parser.add_argument("--checkpoint-root", required=True, type=Path)
    parser.add_argument("--cifar10-features", required=True, type=Path)
    parser.add_argument("--cifar101-features", required=True, type=Path)
    parser.add_argument("--report", type=Path, help="New JSON file, defaults to stdout")
    args = parser.parse_args()
    try:
        if args.report is not None:
            require_new_output(args.report)
        with TemporaryDirectory(prefix="theta-replay-") as directory:
            report = replay(args, Path(directory))
        if args.report is None:
            print(json.dumps(report, indent=2, allow_nan=False))
        else:
            write_json(args.report, report)
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
