import zlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from numbers import Integral
from pathlib import Path
from string import hexdigits
from typing import Any
from zipfile import BadZipFile

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .core import EditSpec, IllConditionedEdit, class_mix, solve_head

_Rows = Sequence[int] | Tensor | np.ndarray | None
_Report = dict[str, Any]


def _float_matrix(tensor: Tensor, name: str) -> Tensor:
    if not isinstance(tensor, Tensor) or tensor.ndim != 2 or not tensor.numel():
        raise ValueError(f"{name} must be a nonempty two-dimensional tensor")
    if tensor.layout != torch.strided or tensor.is_meta:
        raise ValueError(f"{name} must be a materialized dense tensor")
    if not tensor.is_floating_point():
        raise ValueError(f"{name} must contain floating-point values")
    tensor = tensor.detach().cpu().contiguous()
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must contain only finite values")
    return tensor


def _indices(tensor: Tensor, name: str) -> Tensor:
    if (
        not isinstance(tensor, Tensor)
        or tensor.layout != torch.strided
        or tensor.is_meta
        or tensor.is_quantized
        or tensor.ndim != 1
        or not tensor.numel()
        or tensor.dtype == torch.bool
        or tensor.is_floating_point()
        or tensor.is_complex()
    ):
        raise ValueError(f"{name} must be a nonempty one-dimensional integer tensor")
    tensor = tensor.detach().to(device="cpu", dtype=torch.long).contiguous()
    if (tensor < 0).any():
        raise ValueError(f"{name} must contain nonnegative integers")
    return tensor


def _digest_string(value: object, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in hexdigits for c in value):
        raise ValueError(f"{name} must contain SHA-256 digests as 64 hexadecimal characters")
    return value.lower()


@dataclass(frozen=True)
class FeatureSet:
    features: Tensor
    labels: Tensor
    logits: Tensor | None = None
    rows: Tensor | None = None
    checkpoint_sha256: str | None = None
    dataset_sha256: str | tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        features = _float_matrix(self.features, "features")
        labels = _indices(self.labels, "labels")
        if len(features) != len(labels):
            raise ValueError("features and labels must have the same number of rows")
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "labels", labels)
        if self.logits is not None:
            logits = _float_matrix(self.logits, "logits")
            if len(logits) != len(features) or int(labels.max()) >= logits.shape[1]:
                raise ValueError("cached logits must align with all feature rows and label classes")
            object.__setattr__(self, "logits", logits)
        if self.rows is not None:
            rows = _indices(self.rows, "rows")
            if len(rows) != len(features) or rows.unique().numel() != len(rows):
                raise ValueError("rows must contain one unique dataset row ID per feature row")
            object.__setattr__(self, "rows", rows)
        if self.checkpoint_sha256 is not None:
            object.__setattr__(
                self, "checkpoint_sha256", _digest_string(self.checkpoint_sha256, "checkpoint_sha256")
            )
        if self.dataset_sha256 is not None:
            hashes = self.dataset_sha256
            if isinstance(hashes, str):
                hashes = _digest_string(hashes, "dataset_sha256")
            elif isinstance(hashes, tuple) and hashes:
                hashes = tuple(_digest_string(value, "dataset_sha256") for value in hashes)
            else:
                raise ValueError("dataset_sha256 must be a digest or a nonempty tuple of digests")
            object.__setattr__(self, "dataset_sha256", hashes)


def _numpy_tensor(array: object, name: str, *, integer: bool = False) -> Tensor:
    if not isinstance(array, np.ndarray):
        raise ValueError(f"{name} must be a NumPy array")
    dtype: type[np.int64] | type[np.float32] | type[np.float64]
    if integer:
        if array.dtype.kind not in "iu":
            raise ValueError(f"{name} must contain integers")
        dtype = np.int64
    else:
        if array.dtype.kind != "f":
            raise ValueError(f"{name} must contain floating-point values")
        dtype = np.float64 if array.dtype.itemsize >= 8 else np.float32
    return torch.from_numpy(np.asarray(array, dtype=dtype, order="C"))


def _hash_metadata(array: object, name: str) -> str | tuple[str, ...]:
    if not isinstance(array, np.ndarray) or array.dtype.kind not in "US":
        raise ValueError(f"{name} must contain strings")
    strings = array.astype(str)
    if array.ndim == 0:
        return str(strings.item())
    if array.ndim == 1 and array.size:
        return tuple(strings.tolist())
    raise ValueError(f"{name} has an unexpected shape")


def read_features(path: str | Path) -> FeatureSet:
    try:
        archive = np.load(path, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("features must be stored in an NPZ archive")
        with archive:
            keys = set(archive.files)
            if len(keys) != len(archive.files):
                raise ValueError("feature archive contains duplicate array names")
            missing = {"features", "labels"} - keys
            if missing:
                raise ValueError(f"feature archive is missing {', '.join(sorted(missing))}")
            features = _numpy_tensor(archive["features"], "features")
            labels = _numpy_tensor(archive["labels"], "labels", integer=True)
            logits = _numpy_tensor(archive["logits"], "logits") if "logits" in keys else None
            rows = _numpy_tensor(archive["rows"], "rows", integer=True) if "rows" in keys else None
            checkpoint: str | None = None
            if "checkpoint_sha256" in keys:
                digest = _hash_metadata(archive["checkpoint_sha256"], "checkpoint_sha256")
                if not isinstance(digest, str):
                    raise ValueError("checkpoint_sha256 must contain a single digest")
                checkpoint = digest
            dataset = None
            if "dataset_sha256" in keys:
                dataset = _hash_metadata(archive["dataset_sha256"], "dataset_sha256")
            return FeatureSet(features, labels, logits, rows, checkpoint, dataset)
    except (BadZipFile, EOFError, zlib.error) as error:
        raise ValueError(f"Invalid or incomplete NPZ feature archive: {path}") from error


def _subset(features: FeatureSet, rows: _Rows) -> tuple[Tensor, Tensor, Tensor | None]:
    if rows is None:
        return features.features, features.labels, features.logits
    if isinstance(rows, Sequence) and any(
        isinstance(row, bool) or not isinstance(row, Integral) for row in rows
    ):
        raise ValueError("requested rows must be a one-dimensional sequence of integers")
    try:
        requested = torch.as_tensor(rows)
    except (TypeError, ValueError, RuntimeError, OverflowError) as error:
        raise ValueError("requested rows must be a one-dimensional sequence of integers") from error
    requested = _indices(requested, "requested rows")
    if requested.unique().numel() != len(requested):
        raise ValueError("requested rows must be unique")
    if features.rows is None:
        if int(requested.max()) >= len(features.labels):
            raise ValueError("requested row is absent from the feature set")
        indices = requested
    else:
        sorted_rows, order = features.rows.sort()
        offsets = torch.searchsorted(sorted_rows, requested)
        if (offsets >= len(order)).any() or not torch.equal(sorted_rows[offsets], requested):
            raise ValueError("requested row ID is absent from the feature set")
        indices = order[offsets]
    cached = None if features.logits is None else features.logits[indices]
    return features.features[indices], features.labels[indices], cached


def _affine_logits(head: Tensor, features: Tensor) -> Tensor:
    head = _float_matrix(head, "packed head")
    if head.shape[1] != features.shape[1] + 1:
        raise ValueError("packed head must have a row per class and feature columns followed by bias")
    head = head.to(dtype=features.dtype)
    with torch.autocast(device_type="cpu", enabled=False):
        logits = F.linear(features, head[:, :-1], head[:, -1])
    if not torch.isfinite(logits).all():
        raise IllConditionedEdit("classifier produced nonfinite logits at the feature dtype")
    return logits


def _metrics(logits: Tensor, predicted: Tensor, labels: Tensor) -> dict[str, float]:
    correct = int((predicted == labels).sum())
    ce = float(F.cross_entropy(logits.double(), labels))
    if not isfinite(ce):
        raise IllConditionedEdit("classifier produced nonfinite cross-entropy")
    return {"correct": correct, "top1_pct": 100 * correct / len(labels), "mean_cross_entropy": ce}


def _baseline(
    original: Tensor, vectors: Tensor, labels: Tensor, cached: Tensor | None
) -> tuple[Tensor, dict[str, float]]:
    logits = _affine_logits(original, vectors)
    if int(labels.max()) >= logits.shape[1]:
        raise ValueError("a label is outside the original head's class range")
    predictions = logits.argmax(1)
    if cached is not None and (
        cached.shape != logits.shape or not torch.equal(cached.argmax(1), predictions)
    ):
        raise ValueError("cached logits disagree with the supplied original head's predictions")
    return predictions, _metrics(logits, predictions, labels)


def _mcnemar_exact(gain: int, loss: int) -> float:
    n = gain + loss
    if abs(gain - loss) <= 1:
        return 1.0
    term = tail = 1
    for i in range(1, min(gain, loss) + 1):
        term = term * (n - i + 1) // i
        tail += term
    return min(1.0, (2 * tail) / (1 << n))


def _paired(
    labels: Tensor,
    old_predictions: Tensor,
    predictions: Tensor,
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> _Report:
    before = old_predictions == labels
    after = predictions == labels
    gain, loss = int((~before & after).sum()), int((before & ~after).sum())
    return {
        "examples": len(labels),
        "baseline": baseline,
        "candidate": candidate,
        "changed_count": int((old_predictions != predictions).sum()),
        "gain_count": gain,
        "loss_count": loss,
        "top1_delta_pp": 100 * (gain - loss) / len(labels),
        "mean_cross_entropy_delta": candidate["mean_cross_entropy"] - baseline["mean_cross_entropy"],
        "mcnemar_p_two_sided": _mcnemar_exact(gain, loss),
    }


@torch.inference_mode()
def evaluate_pair(original: Tensor, candidate: Tensor, features: FeatureSet, rows: _Rows = None) -> _Report:
    vectors, labels, cached = _subset(features, rows)
    old_predictions, baseline = _baseline(original, vectors, labels, cached)
    if not isinstance(candidate, Tensor) or candidate.shape != original.shape:
        raise ValueError("candidate and original heads must have the same shape")
    logits = _affine_logits(candidate, vectors)
    predictions = logits.argmax(1)
    return _paired(labels, old_predictions, predictions, baseline, _metrics(logits, predictions, labels))


@torch.inference_mode()
def head_digest(head: Tensor) -> str:
    packed = _float_matrix(head, "packed head").float()
    if not torch.isfinite(packed).all():
        raise IllConditionedEdit("packed head exceeds the float32 range")
    return sha256(packed.numpy().astype("<f4", copy=False).tobytes()).hexdigest()


def screen_heads(
    original: Tensor,
    before: Tensor,
    after: Tensor,
    features: FeatureSet,
    rows: _Rows,
    specs: Iterable[EditSpec],
    *,
    top_k: int = 4,
) -> _Report:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    vectors, labels, cached = _subset(features, rows)
    old_predictions, baseline = _baseline(original, vectors, labels, cached)
    mix = None
    seen_heads: set[str] = set()
    representatives: dict[bytes, _Report] = {}
    trials, rejected = [], []
    attempted, duplicates = 0, 0
    for attempted, spec in enumerate(specs, start=1):
        record: _Report = {
            "id": f"candidate-{attempted:05d}",
            "spec": {
                "classes": [int(index) for index in spec.classes],
                "strength": float(spec.strength),
                "gain": float(spec.gain),
                "fields": spec.fields,
                "family": spec.family,
            },
        }
        try:
            if mix is None and spec.family in {"class_mix", "off_diagonal_class_mix"}:
                mix = class_mix(before, after)
            edit = solve_head(original, before, after, spec, mix=mix)
            head_hash = head_digest(edit.head)
            if head_hash in seen_heads:
                duplicates += 1
                continue
            logits = _affine_logits(edit.head, vectors)
            predictions = logits.argmax(1)
            candidate = _metrics(logits, predictions, labels)
        except IllConditionedEdit as error:
            rejected.append({**record, "error": str(error)})
            continue
        seen_heads.add(head_hash)
        metrics = _paired(labels, old_predictions, predictions, baseline, candidate)
        row = {
            **record,
            "head_sha256": head_hash,
            "metrics": metrics,
            "relative_edit_l2": float(edit.relative_edit_l2),
            "roundtrip_relative_l2": float(edit.roundtrip_relative_l2),
            "min_invertibility": float(edit.min_invertibility),
        }
        trials.append(row)
        pattern = sha256(predictions.numpy().tobytes()).digest()
        incumbent = representatives.get(pattern)
        if incumbent is None or (
            metrics["candidate"]["mean_cross_entropy"]
            < incumbent["metrics"]["candidate"]["mean_cross_entropy"]
        ):
            representatives[pattern] = row

    def accuracy_order(row: _Report) -> tuple[int, float, str]:
        candidate = row["metrics"]["candidate"]
        return -candidate["correct"], candidate["mean_cross_entropy"], row["id"]

    ranked = sorted(representatives.values(), key=accuracy_order)
    shortlist = ranked[:top_k]
    if ranked:
        best_ce = min(ranked, key=lambda row: row["metrics"]["candidate"]["mean_cross_entropy"])
        if best_ce not in shortlist:
            shortlist.append(best_ce)
    return {
        "attempted": attempted,
        "baseline": baseline,
        "trials": trials,
        "rejected": rejected,
        "duplicate_heads": duplicates,
        "unique_prediction_patterns": len(ranked),
        "shortlist": shortlist,
    }
