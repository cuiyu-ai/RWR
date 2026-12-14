import subprocess
import sys

import pytest
import torch

from theta_rebound import artifacts, demo
from theta_rebound.cli import main
from theta_rebound.trajectory import read_json


def test_demo_module_entry_point(tmp_path):
    target = tmp_path / "example"
    result = subprocess.run(
        [sys.executable, "-B", "-m", "theta_rebound.demo", str(target)],
        capture_output=True,
        check=True,
        timeout=60,
    )
    assert b"trajectory.json" in result.stdout
    assert len(read_json(target / "trajectory.json")["rounds"]) == 6


def test_demo_does_not_publish_failed_build(tmp_path, monkeypatch):
    def fail(*args):
        raise OSError("disk full")

    target = tmp_path / "empty"
    target.mkdir()
    monkeypatch.setattr(demo, "write_json", fail)
    with pytest.raises(OSError, match="disk full"):
        demo.create_demo(target)
    assert target.is_dir() and not list(target.iterdir())
    assert list(tmp_path.iterdir()) == [target]


def test_external_writer_wins_race(tmp_path):
    output = tmp_path / "result.json"

    def concurrent_write(stage):
        output.write_text("other writer", encoding="utf-8")
        stage.write_text("ours", encoding="utf-8")

    with pytest.raises(FileExistsError):
        artifacts.atomic_write(output, concurrent_write)
    assert output.read_text(encoding="utf-8") == "other writer"
    assert list(tmp_path.iterdir()) == [output]


def test_edit_export_rolls_back_when_report_publication_fails(tmp_path, monkeypatch):
    output = tmp_path / "candidate.safetensors"
    report = tmp_path / "report.json"
    save = artifacts._save_json

    def save_with_race(stage, data):
        save(stage, data)
        report.write_bytes(b"other writer")

    monkeypatch.setattr(artifacts, "_save_json", save_with_race)
    with pytest.raises(FileExistsError):
        artifacts.export_edit(output, {"weights": torch.zeros(1)}, {}, report)
    assert report.read_bytes() == b"other writer"
    assert list(tmp_path.iterdir()) == [report]


def test_invalid_json_output_leaves_no_files(tmp_path):
    with pytest.raises(ValueError):
        artifacts.write_json(tmp_path / "report.json", {"score": float("nan")})
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("occupied", ["report.json", "output.safetensors"])
def test_cli_refuses_to_clobber_prior_results(tmp_path, occupied, capsys):
    demo.create_demo(tmp_path)
    (tmp_path / occupied).write_bytes(b"prior results")
    before = set(tmp_path.iterdir())
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "edit",
                "--manifest",
                str(tmp_path / "trajectory.json"),
                "--dataset",
                "toy",
                "--spec",
                str(tmp_path / "spec.json"),
                "--output",
                str(tmp_path / "output.safetensors"),
                "--report",
                str(tmp_path / "report.json"),
            ]
        )
    assert exc.value.code == 2
    assert "already exists" in capsys.readouterr().err
    assert (tmp_path / occupied).read_bytes() == b"prior results"
    assert set(tmp_path.iterdir()) == before


def test_cli_report_matches_checkpoint(tmp_path):
    demo.create_demo(tmp_path)
    checkpoint = tmp_path / "outputs" / "edited.safetensors"
    report = tmp_path / "reports" / "edit.json"
    assert (
        main(
            [
                "edit",
                "--manifest",
                str(tmp_path / "trajectory.json"),
                "--dataset",
                "toy",
                "--spec",
                str(tmp_path / "spec.json"),
                "--output",
                str(checkpoint),
                "--report",
                str(report),
            ]
        )
        == 0
    )
    result = read_json(report)
    assert result["output"] == checkpoint.name
    assert result["output_sha256"] == artifacts.sha256(checkpoint)
