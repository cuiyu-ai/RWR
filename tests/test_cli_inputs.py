import json

import numpy as np
import pytest
import torch

from theta_rebound import __version__
from theta_rebound.cli import evaluation_rows, feature_input, main
from theta_rebound.demo import create_demo
from theta_rebound.evaluation import FeatureSet
from theta_rebound.trajectory import load_experiment, read_json, select_rebound


def manifest_with_demo(tmp_path):
    create_demo(tmp_path)
    return tmp_path / "trajectory.json"


def test_cli_reports_installed_version(capsys):
    with pytest.raises(SystemExit) as status:
        main(["--version"])
    assert status.value.code == 0
    assert capsys.readouterr().out.strip() == f"theta-rebound {__version__}"


@pytest.mark.parametrize("raw", ['{"x":1,"x":2}', "NaN", "Infinity", "-Infinity", "1e400", "{"])
def test_invalid_json_includes_filename(tmp_path, raw):
    path = tmp_path / "bad.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="bad.json"):
        read_json(path)


@pytest.mark.parametrize("path", ["/a", "../a", "C:/a", r"..\a", ".", "a\x00b"])
def test_manifest_rejects_invalid_checkpoint_paths(tmp_path, path):
    manifest = manifest_with_demo(tmp_path)
    data = read_json(manifest)
    data["rounds"][0]["checkpoint"] = path
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint"):
        load_experiment(manifest)


@pytest.mark.parametrize(("ids", "exclude", "expected"), [(None, [1], [0, 2]), ([9, 3, 7], [3], [7, 9])])
def test_exclusion_uses_dataset_ids(tmp_path, ids, exclude, expected):
    rows = None if ids is None else torch.tensor(ids)
    cache = FeatureSet(torch.zeros(3, 2), torch.zeros(3, dtype=torch.long), rows=rows)
    path = tmp_path / "subset.json"
    path.write_text(json.dumps(exclude), encoding="utf-8")
    assert evaluation_rows(cache, None, path) == expected
    assert evaluation_rows(cache, path, None) == exclude


@pytest.mark.parametrize(
    ("ids", "message"),
    [([2], "must exist"), ([0, 1], "at least one"), ([1, 1], "duplicate")],
)
def test_invalid_excluded_ids(tmp_path, ids, message):
    cache = FeatureSet(torch.zeros(2, 2), torch.zeros(2, dtype=torch.long))
    path = tmp_path / "subset.json"
    path.write_text(json.dumps(ids), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        evaluation_rows(cache, None, path)


def test_tied_rebound_prefers_first_eligible_round(tmp_path):
    manifest = manifest_with_demo(tmp_path)
    data = read_json(manifest)
    for n, entry in enumerate(data["rounds"]):
        entry["scores"]["toy"]["correct"] = n
    manifest.write_text(json.dumps(data), encoding="utf-8")
    experiment = load_experiment(manifest)
    assert select_rebound(experiment, "toy", 0).before.number == 0
    assert select_rebound(experiment, "toy", 2).before.number == 2


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("schema_version", True, "schema_version"),
        ("rounds", [], "original checkpoint"),
        ("head", [], "head must"),
        ("head", {"bias": "head.weight"}, "distinct"),
        ("dataset_sha256", [], "dataset_sha256"),
        ("dataset_sha256", {"toy": []}, "nonempty list"),
        ("dataset_sha256", {"toy": ["not-a-hash"]}, "SHA-256"),
    ],
)
def test_invalid_manifest_fields(tmp_path, field, value, message):
    manifest = manifest_with_demo(tmp_path)
    data = read_json(manifest)
    data[field] = value
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_experiment(manifest)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("round", 3, "consecutive"),
        ("scores", [], "scores must"),
        ("scores", {"toy": 5}, "must be an object"),
        ("scores", {"toy": {"correct": 9, "examples": 8}}, "correct"),
        ("scores", {"toy": {"correct": True, "examples": 8}}, "correct"),
    ],
)
def test_invalid_measurement_fields(tmp_path, field, value, message):
    manifest = manifest_with_demo(tmp_path)
    data = read_json(manifest)
    data["rounds"][1][field] = value
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_experiment(manifest)


def test_selection_has_no_fallback_to_an_unmeasured_or_declining_step(tmp_path):
    manifest = manifest_with_demo(tmp_path)
    data = read_json(manifest)
    for entry in data["rounds"]:
        entry["scores"]["toy"]["correct"] = 8 - entry["round"]
    manifest.write_text(json.dumps(data), encoding="utf-8")
    experiment = load_experiment(manifest)
    with pytest.raises(ValueError, match="first_round"):
        select_rebound(experiment, "toy", 5)
    with pytest.raises(ValueError, match="missing a score"):
        select_rebound(experiment, "absent")
    with pytest.raises(ValueError, match="No positive"):
        select_rebound(experiment, "toy")


def test_cache_provenance_enforced_for_pinned_dataset(tmp_path):
    manifest = manifest_with_demo(tmp_path)
    cache = tmp_path / "features.npz"
    data = read_json(manifest)
    data["dataset_sha256"] = {"toy": ["a" * 64]}
    manifest.write_text(json.dumps(data), encoding="utf-8")
    experiment = load_experiment(manifest)
    with pytest.raises(ValueError, match="no SHA-256 entry"):
        feature_input(cache, experiment, "typo")
    with pytest.raises(ValueError, match="requires checkpoint_sha256 and dataset_sha256"):
        feature_input(cache, experiment, "toy")
    with np.load(cache, allow_pickle=False) as source:
        arrays = dict(source)
    for name, digest, expected_error in (
        ("dataset_sha256", "b" * 64, "data SHA-256"),
        ("checkpoint_sha256", "c" * 64, "checkpoint SHA-256"),
    ):
        copy = {**arrays, "dataset_sha256": np.array(["a" * 64]), name: np.array(digest)}
        np.savez(cache, **copy)
        with pytest.raises(ValueError, match=expected_error):
            feature_input(cache, experiment, "toy")
    np.savez(cache, **arrays, dataset_sha256=np.array(["a" * 64]))
    assert feature_input(cache, experiment, "toy").dataset_sha256 == ("a" * 64,)


@pytest.mark.parametrize("contents", [b"", b"PK\x03\x04broken"])
def test_invalid_archive_returns_cli_error(tmp_path, contents, capsys):
    manifest = manifest_with_demo(tmp_path)
    cache = tmp_path / "features.npz"
    cache.write_bytes(contents)
    threads = torch.get_num_threads()
    with pytest.raises(SystemExit) as exit_info:
        main(
            [
                "evaluate",
                "--manifest",
                str(manifest),
                "--dataset",
                "toy",
                "--candidate",
                str(tmp_path / "round-00.safetensors"),
                "--features",
                str(cache),
                "--threads",
                "1",
            ]
        )
    assert exit_info.value.code == 2
    assert "theta-rebound:" in capsys.readouterr().err
    assert torch.get_num_threads() == threads


@pytest.mark.parametrize(
    ("shortlist", "message"),
    [
        (None, "shortlist"),
        ([None], "shortlist"),
        ([{"id": "one"}, {"id": "one"}], "duplicate"),
        ([{"id": "one", "head_sha256": None}], "head_sha256"),
        ([{"id": "one", "head_sha256": "a" * 64}], "Regenerated head differs"),
    ],
)
def test_frozen_screen_cannot_bypass_head_check(tmp_path, shortlist, message, capsys):
    manifest = manifest_with_demo(tmp_path)
    common = ["--manifest", str(manifest), "--dataset", "toy", "--threads", "1"]
    assert main(["rebound", *common]) == 0
    screen = json.loads(capsys.readouterr().out)
    if isinstance(shortlist, list):
        for row in shortlist:
            if isinstance(row, dict):
                row["spec"] = read_json(tmp_path / "spec.json")
    screen["shortlist"] = shortlist
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps(screen), encoding="utf-8")
    output = tmp_path / "candidate.safetensors"
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "edit",
                *common,
                "--screen-report",
                str(frozen),
                "--candidate-id",
                "one",
                "--output",
                str(output),
            ]
        )
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert not output.exists()
