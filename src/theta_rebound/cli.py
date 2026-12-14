from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from math import sqrt
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import torch
from safetensors.torch import load_file

from . import __version__
from .artifacts import SafetensorError, export_edit, load_checkpoint, require_new_output, sha256, write_json
from .core import EditSpec, pack_head, solve_head
from .evaluation import FeatureSet, evaluate_pair, head_digest, read_features, screen_heads
from .trajectory import Experiment, Rebound, checksum, load_experiment, read_json, select_rebound, text

DESCRIPTION = "Select a reconstruction step, screen classifier edits, and measure paired predictions."


def head(state: dict[str, torch.Tensor], experiment: Experiment) -> torch.Tensor:
    return pack_head(state, experiment.weight_key, experiment.bias_key)


def editable_head(state: dict[str, torch.Tensor], experiment: Experiment) -> torch.Tensor:
    packed = head(state, experiment)
    if any(state[key].dtype != torch.float32 for key in (experiment.weight_key, experiment.bias_key)):
        raise ValueError(
            "The original classifier weights and bias must be float32 for reproducible writeback"
        )
    return packed


def parse_spec(raw: Any) -> EditSpec:
    allowed = {"classes", "strength", "gain", "fields", "family"}
    if (
        not isinstance(raw, dict)
        or not {"classes", "strength"} <= raw.keys()
        or raw.keys() - allowed
        or not isinstance(raw["classes"], list)
    ):
        raise ValueError("An edit spec needs classes and strength, with optional gain, fields, and family")
    return EditSpec(
        tuple(raw["classes"]),
        raw["strength"],
        raw.get("gain", 1.0),
        raw.get("fields", "both"),
        raw.get("family", "class_mix"),
    )


def reference_report(experiment: Experiment, step: Rebound, first_round: int) -> dict[str, Any]:
    return {
        "model": experiment.model,
        "head": {"weight": experiment.weight_key, "bias": experiment.bias_key},
        "reference": {**step.as_dict(), "first_round": first_round},
        "checkpoint_sha256": {
            str(checkpoint.number): checkpoint.sha256
            for checkpoint in (experiment.rounds[0], step.before, step.after)
        },
    }


def feature_input(path: Path, experiment: Experiment, dataset: str) -> FeatureSet:
    expected = experiment.dataset_sha256.get(dataset)
    if experiment.dataset_sha256 and expected is None:
        raise ValueError(f"Dataset {dataset!r} has no SHA-256 entry in this manifest")
    try:
        cached = read_features(path)
    except (EOFError, BadZipFile) as error:
        raise ValueError(f"Cannot read feature archive {path}. Expected a complete NPZ file.") from error
    if expected is not None and (cached.checkpoint_sha256 is None or cached.dataset_sha256 is None):
        raise ValueError("This manifest requires checkpoint_sha256 and dataset_sha256 in the feature cache")
    if cached.checkpoint_sha256 is not None and cached.checkpoint_sha256 != experiment.rounds[0].sha256:
        raise ValueError("Feature cache checkpoint SHA-256 differs from the manifest's W0")
    found = cached.dataset_sha256
    if isinstance(found, str):
        found = (found,)
    if expected is not None and found is not None and found != expected:
        raise ValueError(f"Feature cache data SHA-256 differs from the manifest for {dataset}")
    return cached


def provenance(path: Path, cached: FeatureSet, dataset: str) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "cache_sha256": sha256(path),
        "checkpoint_sha256": cached.checkpoint_sha256,
        "dataset_sha256": cached.dataset_sha256,
    }


def row_input(path: Path | None) -> list[int] | None:
    if path is None:
        return None
    rows = read_json(path)
    if not isinstance(rows, list) or not rows or any(type(row) is not int or row < 0 for row in rows):
        raise ValueError("A row selection file must contain a nonempty JSON array of nonnegative integer IDs")
    if len(set(rows)) != len(rows):
        raise ValueError("A row selection file must not contain duplicate IDs")
    return rows


def evaluation_rows(cached: FeatureSet, include: Path | None, exclude: Path | None) -> list[int] | None:
    excluded = row_input(exclude)
    if excluded is None:
        return row_input(include)
    available = set(range(len(cached.labels)) if cached.rows is None else cached.rows.tolist())
    if not available.issuperset(excluded):
        raise ValueError("Excluded row IDs must exist in the feature cache")
    remaining = sorted(available.difference(excluded))
    if not remaining:
        raise ValueError("Excluding rows must leave at least one example")
    return remaining


def emit(report: dict[str, Any], path: Path | None) -> None:
    if path is not None:
        write_json(path, report)
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


def guard_outputs(paths: list[Path | None], inputs: list[Path | None]) -> None:
    targets = [path for path in paths if path is not None]
    outputs = [path.resolve() for path in targets]
    input_paths = {path.resolve() for path in inputs if path is not None}
    nested = any(other in path.parents for path in outputs for other in outputs)
    if nested or len(outputs) != len(set(outputs)) or input_paths.intersection(outputs):
        raise ValueError("Output paths must differ from one another and from all input paths")
    for path in targets:
        require_new_output(path)


def run_rebound(args: argparse.Namespace, experiment: Experiment) -> None:
    step = select_rebound(experiment, args.dataset, args.first_round)
    guard_outputs([args.report], [args.manifest, *[round_.path for round_ in experiment.rounds]])
    emit(reference_report(experiment, step, args.first_round), args.report)


def from_frozen_screen(args: argparse.Namespace, reference: dict[str, Any]) -> tuple[EditSpec, str]:
    frozen = read_json(args.screen_report)
    if not isinstance(frozen, dict) or any(frozen.get(key) != value for key, value in reference.items()):
        raise ValueError("The frozen screen used a different model, rebound, or checkpoint fingerprint")
    shortlist = frozen.get("shortlist")
    if not isinstance(shortlist, list) or not all(isinstance(row, dict) for row in shortlist):
        raise ValueError("Frozen report requires a shortlist of candidate objects")
    identifiers = [text(row.get("id"), "candidate ID") for row in shortlist]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Frozen shortlist contains duplicate candidate IDs")
    if args.candidate_id not in identifiers:
        raise ValueError(f"Candidate {args.candidate_id} is not in the frozen shortlist")
    chosen = shortlist[identifiers.index(args.candidate_id)]
    return parse_spec(chosen.get("spec")), checksum(chosen.get("head_sha256"), "head_sha256")


def run_edit(args: argparse.Namespace, experiment: Experiment) -> None:
    step = select_rebound(experiment, args.dataset, args.first_round)
    reference = reference_report(experiment, step, args.first_round)
    if args.spec is not None:
        if args.candidate_id is not None:
            raise ValueError("candidate-id applies only to screen-report")
        spec = parse_spec(read_json(args.spec))
        expected_head = None
    else:
        if args.candidate_id is None:
            raise ValueError("screen-report requires candidate-id")
        spec, expected_head = from_frozen_screen(args, reference)
    if args.output.suffix.lower() != ".safetensors":
        raise ValueError("The checkpoint output must end in .safetensors")
    guard_outputs(
        [args.output, args.report],
        [args.manifest, args.spec, args.screen_report, *[round_.path for round_ in experiment.rounds]],
    )
    original = load_checkpoint(experiment.rounds[0])
    before_state, after_state = (load_checkpoint(checkpoint) for checkpoint in (step.before, step.after))
    before, after = (head(state, experiment) for state in (before_state, after_state))
    original_head = editable_head(original, experiment)
    edit = solve_head(original_head, before, after, spec)
    if expected_head is not None and head_digest(edit.head) != expected_head:
        raise ValueError("Regenerated head differs from the frozen screening result")
    weight, bias = experiment.weight_key, experiment.bias_key
    state = {
        **original,
        weight: edit.head[:, :-1].to(original[weight]),
        bias: edit.head[:, -1].to(original[bias]),
    }
    total_sq = sum(
        float(value.double().square().sum()) for value in original.values() if value.is_floating_point()
    )
    full_relative_l2 = float((edit.head - original_head).norm()) / sqrt(total_sq) if total_sq else 0.0
    report = {
        **reference,
        "spec": asdict(spec),
        "roundtrip_relative_l2_head": edit.roundtrip_relative_l2,
        "relative_edit_l2_head": edit.relative_edit_l2,
        "relative_edit_l2_model": full_relative_l2,
        "min_invertibility": edit.min_invertibility,
    }
    if args.candidate_id is not None:
        report["candidate_id"] = args.candidate_id
    if args.verify_gate:
        from .gate import verify_gate

        report["full_gate"] = verify_gate(
            original, before_state, after_state, state, edit, spec, weight_key=weight, bias_key=bias
        )
    result = export_edit(args.output, state, report, args.report)
    if args.report is None:
        emit(result, None)


def run_screen(args: argparse.Namespace, experiment: Experiment) -> None:
    raw = read_json(args.grid)
    if not isinstance(raw, list) or not raw:
        raise ValueError("A screen grid must be a nonempty JSON array of edit specs")
    specs = [parse_spec(item) for item in raw]
    step = select_rebound(experiment, args.dataset, args.first_round)
    rows = row_input(args.rows)
    screening_dataset = (
        args.dataset if args.feature_dataset is None else text(args.feature_dataset, "feature-dataset")
    )
    guard_outputs(
        [args.report],
        [args.manifest, args.features, args.rows, args.grid, *[round_.path for round_ in experiment.rounds]],
    )
    cached = feature_input(args.features, experiment, screening_dataset)
    original = editable_head(load_checkpoint(experiment.rounds[0]), experiment)
    before, after = (
        head(load_checkpoint(checkpoint), experiment) for checkpoint in (step.before, step.after)
    )
    result = screen_heads(original, before, after, cached, rows, specs, top_k=args.top_k)
    emit(
        {
            **reference_report(experiment, step, args.first_round),
            "screen_data": provenance(args.features, cached, screening_dataset),
            "grid_sha256": sha256(args.grid),
            "top_k": args.top_k,
            "rows": rows,
            **result,
        },
        args.report,
    )


def run_evaluate(args: argparse.Namespace, experiment: Experiment) -> None:
    guard_outputs(
        [args.report],
        [
            args.manifest,
            args.features,
            args.candidate,
            args.rows,
            args.exclude_rows,
            *[round_.path for round_ in experiment.rounds],
        ],
    )
    cached = feature_input(args.features, experiment, args.dataset)
    original = load_checkpoint(experiment.rounds[0])
    candidate = load_file(str(args.candidate), device="cpu")
    if candidate.keys() != original.keys():
        raise ValueError("Candidate checkpoint parameters differ from W0")
    head_keys = {experiment.weight_key, experiment.bias_key}
    for key, value in original.items():
        other = candidate[key]
        if (
            other.dtype != value.dtype
            or other.shape != value.shape
            or (key not in head_keys and not torch.equal(other, value))
        ):
            raise ValueError(f"Candidate is incompatible with the W0 feature cache at {key}")
    rows = evaluation_rows(cached, args.rows, args.exclude_rows)
    measured = evaluate_pair(head(original, experiment), head(candidate, experiment), cached, rows)
    emit(
        {
            "model": experiment.model,
            "data": provenance(args.features, cached, args.dataset),
            "rows": rows,
            "original_sha256": experiment.rounds[0].sha256,
            "candidate_sha256": sha256(args.candidate),
            **measured,
        },
        args.report,
    )


def parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--manifest", type=Path, required=True, help="experiment manifest JSON")
    common.add_argument("--checkpoint-root", type=Path, help="root for relative checkpoint paths")
    common.add_argument(
        "--dataset", required=True, help="reference dataset, or evaluation dataset for evaluate"
    )
    common.add_argument("--report", type=Path, help="write the JSON report to a new file instead of stdout")
    common.add_argument("--threads", type=int, default=3, help="CPU threads for PyTorch operations")

    anchored = argparse.ArgumentParser(add_help=False, parents=[common])
    anchored.add_argument("--first-round", type=int, default=4, help="first eligible starting round")

    main = argparse.ArgumentParser(prog="theta-rebound", description=DESCRIPTION)
    main.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    actions = main.add_subparsers(dest="action", required=True)
    actions.add_parser("rebound", parents=[anchored], help="report the measured reference step").set_defaults(
        run=run_rebound
    )
    edit = actions.add_parser("edit", parents=[anchored], help="create a classifier-head edit")
    choice = edit.add_mutually_exclusive_group(required=True)
    choice.add_argument("--spec", type=Path, help="edit spec JSON")
    choice.add_argument("--screen-report", type=Path, help="frozen shortlist JSON")
    edit.add_argument("--candidate-id", help="a candidate ID in the frozen shortlist")
    edit.add_argument(
        "--verify-gate", action="store_true", help="verify the optional full-state anchored map"
    )
    edit.add_argument(
        "--output", type=Path, required=True, help="new .safetensors file for the edited checkpoint"
    )
    edit.set_defaults(run=run_edit)

    screen = actions.add_parser("screen", parents=[anchored], help="screen a grid against fixed features")
    screen.add_argument("--features", type=Path, required=True, help="W0 feature cache NPZ")
    screen.add_argument(
        "--feature-dataset", help="name of the dataset in the cache, if different from --dataset"
    )
    screen.add_argument("--rows", type=Path, required=True, help="screening row IDs as JSON")
    screen.add_argument("--grid", type=Path, required=True, help="JSON array of edit specs")
    screen.add_argument(
        "--top-k", type=int, default=4, help="distinct accuracy-ranked finalists plus best CE"
    )
    screen.set_defaults(run=run_screen)

    evaluate = actions.add_parser("evaluate", parents=[common], help="compare a candidate against W0")
    evaluate.add_argument("--candidate", type=Path, required=True, help="candidate safetensors checkpoint")
    evaluate.add_argument("--features", type=Path, required=True, help="W0 feature cache NPZ")
    subset = evaluate.add_mutually_exclusive_group()
    subset.add_argument("--rows", type=Path, help="evaluation row IDs as JSON, default all rows")
    subset.add_argument("--exclude-rows", type=Path, help="evaluate all cached IDs except those in this JSON")
    evaluate.set_defaults(run=run_evaluate)
    return main


def main(argv: list[str] | None = None) -> int:
    command = parser()
    args = command.parse_args(argv)
    if args.threads <= 0:
        command.error("threads must be positive")
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(args.threads)
        text(args.dataset, "dataset")
        experiment = load_experiment(args.manifest, args.checkpoint_root)
        with torch.inference_mode():
            args.run(args, experiment)
    except (OSError, ValueError, KeyError, RuntimeError, OverflowError, SafetensorError) as error:
        command.exit(2, f"theta-rebound: {error}\n")
    finally:
        torch.set_num_threads(previous_threads)
    return 0
