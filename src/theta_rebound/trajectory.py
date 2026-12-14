from __future__ import annotations

import json
import re
from dataclasses import dataclass
from math import isfinite
from pathlib import Path, PurePosixPath
from typing import Any


@dataclass(frozen=True)
class Score:
    correct: int
    examples: int

    @property
    def top1_pct(self) -> float:
        return 100.0 * self.correct / self.examples


@dataclass(frozen=True)
class Checkpoint:
    number: int
    path: Path
    sha256: str
    scores: dict[str, Score]


@dataclass(frozen=True)
class Experiment:
    model: str
    weight_key: str
    bias_key: str
    rounds: tuple[Checkpoint, ...]
    dataset_sha256: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class Rebound:
    dataset: str
    before: Checkpoint
    after: Checkpoint

    @property
    def gain_count(self) -> int:
        return self.after.scores[self.dataset].correct - self.before.scores[self.dataset].correct

    def as_dict(self) -> dict[str, Any]:
        before, after = self.before.scores[self.dataset], self.after.scores[self.dataset]
        return {
            "dataset": self.dataset,
            "from_round": self.before.number,
            "to_round": self.after.number,
            "before_correct": before.correct,
            "after_correct": after.correct,
            "examples": before.examples,
            "delta_pp": 100.0 * self.gain_count / before.examples,
        }


def _unique_object(entries: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in entries:
        if name in result:
            raise ValueError(f"Duplicate JSON key: {name!r}")
        result[name] = value
    return result


def _finite_number(token: str) -> float:
    value = float(token)
    if not isfinite(value):
        raise ValueError(f"Expected a finite JSON number, got {token!r}")
    return value


def read_json(path: Path) -> Any:
    try:
        return json.loads(
            path.read_text(encoding="utf-8-sig"),
            object_pairs_hook=_unique_object,
            parse_constant=_finite_number,
            parse_float=_finite_number,
        )
    except (ValueError, RecursionError) as error:
        raise ValueError(f"Invalid JSON in {path}: {error}") from error


def text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    if "\x00" in value:
        raise ValueError(f"{field} must not contain null characters")
    return value


def checksum(value: Any, field: str) -> str:
    result = text(value, field).lower()
    if re.fullmatch(r"[0-9a-f]{64}", result) is None:
        raise ValueError(f"{field} must be a SHA-256 digest")
    return result


def load_experiment(path: Path, checkpoint_root: Path | None = None) -> Experiment:
    raw = read_json(path)
    if not isinstance(raw, dict) or type(raw.get("schema_version")) is not int or raw["schema_version"] != 1:
        raise ValueError("Expected an experiment manifest with schema_version 1")
    model = text(raw.get("model"), "model")
    head = raw.get("head", {})
    if not isinstance(head, dict):
        raise ValueError("head must be an object")
    weight_key = text(head.get("weight", "head.weight"), "head.weight")
    bias_key = text(head.get("bias", "head.bias"), "head.bias")
    if weight_key == bias_key:
        raise ValueError("The classifier weight and bias keys must be distinct")
    root = (checkpoint_root if checkpoint_root is not None else path.parent).resolve()
    data = raw.get("rounds")
    if not isinstance(data, list) or len(data) < 2:
        raise ValueError("rounds must contain the original checkpoint and at least one reconstruction")
    rounds = []
    for number, entry in enumerate(data):
        if not isinstance(entry, dict) or type(entry.get("round")) is not int or entry["round"] != number:
            raise ValueError("rounds must be consecutive and start at 0")
        relative = PurePosixPath(text(entry.get("checkpoint"), "checkpoint").replace("\\", "/"))
        if relative.is_absolute() or ":" in relative.as_posix() or ".." in relative.parts:
            raise ValueError(f"Round {number} checkpoint must be a file under the checkpoint root")
        absolute = (root / relative.as_posix()).resolve()
        if not absolute.is_relative_to(root) or absolute == root:
            raise ValueError(f"Round {number} checkpoint must be a file under the checkpoint root")
        scores = {}
        measurements = entry.get("scores", {})
        if not isinstance(measurements, dict):
            raise ValueError(f"Round {number} scores must be an object")
        for dataset, item in measurements.items():
            if not isinstance(item, dict):
                raise ValueError(f"Round {number} score for {dataset} must be an object")
            correct, examples = item.get("correct"), item.get("examples")
            if (
                type(correct) is not int
                or type(examples) is not int
                or not 0 <= correct <= examples
                or examples == 0
            ):
                raise ValueError(
                    f"Round {number} score for {dataset} needs 0 <= correct <= examples and examples > 0"
                )
            scores[text(dataset, "dataset")] = Score(correct, examples)
        rounds.append(
            Checkpoint(number, absolute, checksum(entry.get("sha256"), "checkpoint SHA-256"), scores)
        )
    fingerprints = raw.get("dataset_sha256", {})
    if not isinstance(fingerprints, dict):
        raise ValueError("dataset_sha256 must be an object")
    hashes = {}
    for dataset, digests in fingerprints.items():
        if not isinstance(digests, list) or not digests:
            raise ValueError(f"Expected a nonempty list of dataset hashes for {dataset}")
        hashes[text(dataset, "dataset")] = tuple(checksum(digest, "dataset SHA-256") for digest in digests)
    return Experiment(model, weight_key, bias_key, tuple(rounds), hashes)


def select_rebound(experiment: Experiment, dataset: str, first_round: int = 4) -> Rebound:
    rounds = experiment.rounds
    if type(first_round) is not int or not 0 <= first_round < len(rounds) - 1:
        raise ValueError("first_round must leave at least one adjacent step")
    for checkpoint in rounds:
        if dataset not in checkpoint.scores:
            raise ValueError(f"Round {checkpoint.number} is missing a score for {dataset}")
    if len({checkpoint.scores[dataset].examples for checkpoint in rounds}) != 1:
        raise ValueError(f"Evaluation size changes across rounds for {dataset}")
    steps = (Rebound(dataset, rounds[n], rounds[n + 1]) for n in range(first_round, len(rounds) - 1))
    winner = max(steps, key=lambda item: item.gain_count)
    if winner.gain_count <= 0:
        raise ValueError(f"No positive adjacent change from round {first_round} on {dataset}")
    return winner
