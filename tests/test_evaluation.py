import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from theta_rebound.core import EditSpec, IllConditionedEdit, solve_head
from theta_rebound.evaluation import FeatureSet, evaluate_pair, read_features, screen_heads


def test_npz_rows_and_provenance(tmp_path):
    values = np.array([[1.0], [-2.0], [3.0]], dtype=np.float32)
    original = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    path = tmp_path / "features.npz"
    np.savez(
        path,
        features=values,
        labels=np.array([0, 1, 0], dtype=np.int32),
        rows=np.array([42, 17, 50], dtype=np.int64),
        logits=np.concatenate([values, -values], axis=1),
        checkpoint_sha256=b"A" * 64,
        dataset_sha256=["b" * 64, "c" * 64],
    )
    data = read_features(path)
    assert data.rows.tolist() == [42, 17, 50]
    assert data.labels.dtype == torch.long
    assert data.checkpoint_sha256 == "a" * 64
    assert data.dataset_sha256 == ("b" * 64, "c" * 64)
    score = evaluate_pair(original, original, data, rows=[50, 17])
    assert score["examples"] == 2
    assert score["baseline"]["correct"] == 2
    assert score["changed_count"] == 0
    with pytest.raises(ValueError, match="absent"):
        evaluate_pair(original, original, data, rows=[2])
    with pytest.raises(ValueError, match="unique"):
        evaluate_pair(original, original, data, rows=[17, 17])


@pytest.mark.parametrize(
    ("values", "error"),
    [
        ({"labels": np.array(0)}, "one-dimensional"),
        ({"labels": np.array([0, 2**63], dtype=np.uint64)}, "nonnegative"),
        ({"labels": [False, True]}, "integers"),
        ({"rows": [2, 2]}, "unique dataset row ID"),
        ({"logits": [[0.3, 0.8]]}, "align"),
        ({"features": [[float("nan")], [1.0]]}, "finite"),
        ({"features": [[1], [2]]}, "floating-point"),
        ({"checkpoint_sha256": "invalid"}, "SHA-256"),
        ({"checkpoint_sha256": ["a" * 64, "b" * 64]}, "single digest"),
        ({"dataset_sha256": ["c" * 64, "bad"]}, "SHA-256"),
    ],
)
def test_npz_rejects_unaligned_and_invalid_arrays(tmp_path, values, error):
    path = tmp_path / "features.npz"
    arrays = {"features": [[1.0], [2.0]], "labels": [0, 1], **values}
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match=error):
        read_features(path)


def test_npz_rejects_bad_archives_before_evaluation(tmp_path):
    path = tmp_path / "features.npz"
    np.savez(path, features=[[1.0]])
    with pytest.raises(ValueError, match="missing labels"):
        read_features(path)
    wrong_format = path.with_suffix(".npy")
    np.save(wrong_format, [0, 1])
    with pytest.raises(ValueError, match="NPZ"):
        read_features(wrong_format)
    path.write_bytes(b"PK\x03\x04incomplete")
    with pytest.raises(ValueError, match="NPZ"):
        read_features(path)


def test_npz_rejects_ambiguous_and_non_array_members(tmp_path):
    path = tmp_path / "features.npz"
    np.savez(path, labels=[0])
    with ZipFile(path, mode="a") as archive:
        archive.writestr("features.npy", b"not an array")
    with pytest.raises(ValueError, match="features must be a NumPy array"):
        read_features(path)
    with ZipFile(path, mode="a") as archive:
        archive.writestr("features", b"duplicate key")
    with pytest.raises(ValueError, match="duplicate array names"):
        read_features(path)


def test_paired_changes_exact_p_and_common_ce():
    vectors = torch.tensor([[1], [2], [3], [4], [-1], [-2]], dtype=torch.float32)
    labels = torch.tensor([1, 1, 1, 1, 0, 1])
    original = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    candidate = -original
    logits = F.linear(vectors, original[:, :-1], original[:, -1])
    data = FeatureSet(vectors, labels, logits=3 * logits)
    result = evaluate_pair(original, candidate, data)
    assert result["baseline"]["correct"] == 1
    assert result["candidate"]["correct"] == 5
    assert result["changed_count"] == 6
    assert (result["gain_count"], result["loss_count"]) == (5, 1)
    assert result["top1_delta_pp"] == pytest.approx(400 / 6)
    assert result["mcnemar_p_two_sided"] == 0.21875
    assert result["baseline"]["mean_cross_entropy"] == pytest.approx(
        float(F.cross_entropy(logits.double(), labels))
    )
    assert result["mean_cross_entropy_delta"] < 0
    subset = evaluate_pair(original, candidate, data, rows=[0, 2, 4])
    assert (subset["gain_count"], subset["loss_count"]) == (3, 0)
    with pytest.raises(ValueError, match="cached logits disagree"):
        evaluate_pair(original, candidate, FeatureSet(vectors, labels, logits=-logits))
    with pytest.raises(ValueError, match="outside"):
        evaluate_pair(original, candidate, FeatureSet(vectors, labels + 2))


@pytest.mark.parametrize("rows", [[False, 1], [0, True], [0, 1.0], [0, np.bool_(True)]])
def test_row_selection_rejects_implicit_integer_conversions(rows):
    data = FeatureSet(torch.eye(2), torch.tensor([0, 1]))
    head = torch.ones(2, 3)
    with pytest.raises(ValueError, match="sequence of integers"):
        evaluate_pair(head, head, data, rows=rows)


def test_cpu_autocast_does_not_change_predictions():
    head = torch.tensor([[1.0, 0.0], [1.001, 0.0]])
    data = FeatureSet(torch.ones(1, 1), torch.tensor([1]), logits=head[:, :1].T)
    expected = evaluate_pair(head, head, data)
    assert expected["baseline"]["correct"] == 1
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        assert evaluate_pair(head, head, data) == expected


def test_screen_deduplicates_and_freezes_separate_ce_choice(monkeypatch):
    feature_data = FeatureSet(torch.eye(4), torch.zeros(4, dtype=torch.long))

    def pack_scores(scores):
        return torch.tensor([scores + [0.0], [0.0] * 5], dtype=torch.float64)

    baseline = pack_scores([-1.0] * 4)
    alternatives = [
        pack_scores([2.0, 2.0, 2.0, -18.0]),
        pack_scores([3.0, 3.0, 3.0, -10.0]),
        pack_scores([1.0, 1.0, -0.01, -0.01]),
    ]
    specs = [EditSpec((np.int64(0),), float(i), family="translation") for i in (0, 1, 2, 2, 3)]

    def solve(_original, _before, _after, spec, *, mix):
        assert mix is None
        index = int(spec.strength)
        if index == 3:
            raise IllConditionedEdit("unstable")
        return SimpleNamespace(
            head=alternatives[index],
            relative_edit_l2=1.0,
            roundtrip_relative_l2=1e-12,
            min_invertibility=1.0,
        )

    monkeypatch.setattr("theta_rebound.evaluation.solve_head", solve)
    report = screen_heads(baseline, baseline, baseline, feature_data, None, specs, top_k=1)
    assert report["attempted"] == 5
    assert len(report["trials"]) == 3
    assert report["duplicate_heads"] == 1
    assert report["unique_prediction_patterns"] == 2
    assert report["rejected"][0]["error"] == "unstable"
    assert [row["spec"]["strength"] for row in report["shortlist"]] == [1.0, 2.0]
    assert [row["metrics"]["candidate"]["correct"] for row in report["shortlist"]] == [3, 2]
    json.dumps(report, allow_nan=False)


def test_screen_rejects_only_the_candidate_with_overflowing_logits():
    original = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    after = original.clone()
    after[0, 0] -= 2**22
    data = FeatureSet(torch.tensor([[1e33]], dtype=torch.float32), torch.tensor([0]))
    specs = [EditSpec((0,), strength, family="translation") for strength in (1.0, 0.0)]
    report = screen_heads(original, original, after, data, None, specs)
    assert report["attempted"] == 2
    assert len(report["rejected"]) == 1
    assert report["rejected"][0]["id"] == "candidate-00001"
    assert "nonfinite logits" in report["rejected"][0]["error"]
    assert [row["id"] for row in report["shortlist"]] == ["candidate-00002"]
    with pytest.raises(IllConditionedEdit, match="nonfinite logits"):
        screen_heads(after, original, after, data, None, specs)


def test_screen_agrees_with_real_solver_and_pair_evaluator():
    original = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], dtype=torch.float64)
    before = original.clone()
    after = torch.tensor([[1.2, 0.3], [-0.9, -0.2]], dtype=torch.float64)
    data = FeatureSet(torch.tensor([[1.0], [-1.0], [0.0]]), torch.tensor([0, 1, 1]))
    specs = [EditSpec((0, 1), 0.4), EditSpec((0, 1), 0.4, family="translation")]
    report = screen_heads(original, before, after, data, [2, 0], specs)
    assert len(report["trials"]) == 2
    for row, spec in zip(report["trials"], specs, strict=True):
        edit = solve_head(original, before, after, spec)
        assert row["metrics"] == evaluate_pair(original, edit.head, data, rows=[2, 0])
        assert row["roundtrip_relative_l2"] == edit.roundtrip_relative_l2
