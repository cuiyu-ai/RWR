import json
from pathlib import Path

import pytest

from theta_rebound.cli import main
from theta_rebound.demo import create_demo
from theta_rebound.trajectory import load_experiment, select_rebound


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def setup_demo(tmp_path: Path):
    directory = tmp_path / "demo"
    create_demo(directory)
    return directory, ["--manifest", str(directory / "trajectory.json"), "--dataset", "toy", "--threads", "1"]


def test_screen_export_evaluate(tmp_path):
    directory, common = setup_demo(tmp_path)
    frozen = directory / "screen.json"
    assert (
        main(
            [
                "screen",
                *common,
                "--features",
                str(directory / "features.npz"),
                "--rows",
                str(directory / "screen-rows.json"),
                "--grid",
                str(directory / "grid.json"),
                "--report",
                str(frozen),
            ]
        )
        == 0
    )
    report = read(frozen)
    assert report["reference"]["from_round"] == 4
    finalist = report["shortlist"][0]
    assert finalist["metrics"]["gain_count"] == 1
    candidate = directory / "candidate.safetensors"
    assert (
        main(
            [
                "edit",
                *common,
                "--screen-report",
                str(frozen),
                "--candidate-id",
                finalist["id"],
                "--output",
                str(candidate),
            ]
        )
        == 0
    )
    metrics = directory / "paired.json"
    assert (
        main(
            [
                "evaluate",
                *common,
                "--candidate",
                str(candidate),
                "--features",
                str(directory / "features.npz"),
                "--report",
                str(metrics),
            ]
        )
        == 0
    )
    report = read(metrics)
    assert report["baseline"]["correct"] == 7 and report["candidate"]["correct"] == 8
    assert report["examples"] == 8 and report["loss_count"] == 0


def test_rebound_moves_with_measurements(tmp_path):
    directory, _ = setup_demo(tmp_path)
    path = directory / "trajectory.json"
    experiment = load_experiment(path)
    assert select_rebound(experiment, "toy").before.number == 4
    data = read(path)
    for entry, correct in zip(data["rounds"], (7, 3, 4, 8, 4, 5), strict=True):
        entry["scores"]["toy"]["correct"] = correct
    path.write_text(json.dumps(data), encoding="utf-8")
    assert select_rebound(load_experiment(path), "toy", first_round=1).before.number == 2


def test_rebound_rejects_inconsistent_denominator(tmp_path):
    directory, _ = setup_demo(tmp_path)
    path = directory / "trajectory.json"
    data = read(path)
    data["rounds"][2]["scores"]["toy"]["examples"] += 1
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="size changes"):
        select_rebound(load_experiment(path), "toy")


def test_cannot_overwrite_input_checkpoint(tmp_path, capsys):
    directory, common = setup_demo(tmp_path)
    original = directory / "round-00.safetensors"
    before = original.read_bytes()
    with pytest.raises(SystemExit) as result:
        main(["edit", *common, "--spec", str(directory / "spec.json"), "--output", str(original)])
    assert result.value.code == 2
    assert "must differ" in capsys.readouterr().err
    assert original.read_bytes() == before


def test_changed_checkpoint_is_rejected(tmp_path, capsys):
    directory, common = setup_demo(tmp_path)
    (directory / "round-05.safetensors").write_bytes(b"modified")
    output = directory / "candidate.safetensors"
    with pytest.raises(SystemExit) as result:
        main(["edit", *common, "--spec", str(directory / "spec.json"), "--output", str(output)])
    assert result.value.code == 2
    assert "SHA-256 mismatch for round 5" in capsys.readouterr().err
    assert not output.exists()
