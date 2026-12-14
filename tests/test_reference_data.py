import csv
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest

from theta_rebound import load_experiment, select_rebound
from theta_rebound.cli import parse_spec

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
RESULTS = ROOT / "results"
DATASETS = ("CIFAR-10", "CIFAR-10.1-v6")
CHAINS = ("vit-seed00", "vit-seed01", "resnet18")


def read_json(path):
    return json.loads(path.read_bytes())


def digest(values):
    return sha256(json.dumps(values, separators=(",", ":")).encode("ascii")).hexdigest()


def test_native_measurements_and_rebound_selection():
    rows = []
    pairs = read_json(RESULTS / "evidence.json")["native_rebound_pairs"]
    expected = {(pair["model"], pair["dataset"]): pair for pair in pairs}
    assert len(expected) == len(pairs) == 6

    for name in CHAINS:
        exp = load_experiment(EXAMPLES / "manifests" / f"{name}.json")
        assert len(exp.rounds) == 11
        for step in exp.rounds:
            assert set(step.scores) == set(DATASETS)
            for dataset in DATASETS:
                score = step.scores[dataset]
                rows.append([exp.model, dataset, step.number, score.correct, score.examples])
        for dataset in DATASETS:
            chosen = select_rebound(exp, dataset)
            pair = expected[exp.model, dataset]
            assert (chosen.before.number, chosen.after.number) == (pair["from_round"], pair["to_round"])
            assert chosen.before.scores[dataset].top1_pct == pytest.approx(pair["before_top1_pct"])
            assert chosen.after.scores[dataset].top1_pct == pytest.approx(pair["after_top1_pct"])
            assert chosen.as_dict()["delta_pp"] == pytest.approx(pair["net_pp"])
    assert len(rows) == 66
    assert digest(rows) == "84708ca4f45f7b258b28e9cc1b20b64c57812cda131469ac95d0152fd27aeb9d"


def test_paired_counts_and_cohorts():
    with (RESULTS / "paired-candidates.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = Counter((row["model"], row["trial_id"], row["dataset"]) for row in rows)
    assert len(rows) == len(keys) == 92
    for row in rows:
        assert all(keys[row["model"], row["trial_id"], dataset] == 1 for dataset in DATASETS)
        size = int(row["examples"])
        before, after = int(row["w0_correct"]), int(row["candidate_correct"])
        gained, lost = int(row["wrong_to_right"]), int(row["right_to_wrong"])
        assert 0 <= gained <= size - before and 0 <= lost <= before
        assert after - before == gained - lost
        assert float(row["net_pp"]) == pytest.approx(100 * (after - before) / size)
        assert 0 <= float(row["unadjusted_mcnemar_p"]) <= 1


def test_screen_membership_matches_archive():
    screen = read_json(EXAMPLES / "splits/cifar10-screen.json")
    assert len(screen) == len(set(screen)) == 1000
    assert all(type(item) is int and 0 <= item < 10000 for item in screen)
    assert digest(screen) == "6b39ad4a57da8410825f7b174ae5a677719ba94ef3e460bc27da61494fa65203"


@pytest.mark.parametrize("candidate", ["14072", "13854"])
def test_frozen_recipes_match_full_checkpoint_measurements(candidate):
    evidence = read_json(RESULTS / "evidence.json")
    controls = read_json(RESULTS / "cycle-controls.json")
    geometry = read_json(RESULTS / "edit-geometry.json")
    grid = read_json(EXAMPLES / "grids/seed01-shortlist.json")
    raw = read_json(EXAMPLES / "specs" / f"{candidate}.json")
    assert controls["specs"][candidate] == raw
    assert [parse_spec(item) for item in grid].count(parse_spec(raw)) == 1
    k = controls["historical_reference_start"]
    assert [k, k + 1] == evidence["source_rounds_for_main_edit"]
    nets = controls["fixed_recipes"][candidate][k]["raw"]["net"]
    recipe = evidence["candidates"][candidate]
    for name, key in zip(DATASETS, ("cifar10", "cifar101"), strict=True):
        score = recipe["scores"][name]
        baseline = evidence["baseline"][name]["correct"]
        comparison = geometry["candidates"][candidate]["comparisons"][key]["actual"]
        assert score["correct"] - baseline == nets[key] == comparison["net"]
        assert score["gain_count"] == comparison["corrected"]
        assert score["loss_count"] == comparison["lost"]
    assert (
        recipe["selection"]["correct"] + recipe["held_out_9000"]["correct"]
        == recipe["scores"]["CIFAR-10"]["correct"]
    )


@pytest.mark.parametrize("model", CHAINS)
def test_zero_shift_matches_the_corresponding_search(model):
    controls = read_json(RESULTS / "cycle-controls.json")["rescreen"][model]
    shifts = read_json(RESULTS / "reference-shifts.json")["models"][model]
    assert [row["start"] for row in controls] == list(range(10))
    assert [row["reference_row_shift"] for row in shifts] == list(range(10))
    assert len({row["valid_unique"] for row in shifts}) == 1
    first = shifts[0]
    assert [item["net_correct"] for item in first["shortlist"][:4]] == controls[first["start"]]["screen_top4"]
    for row in controls + shifts:
        assert row["attempted"] == 2880
        leaders = (
            row["screen_top4"]
            if "screen_top4" in row
            else [item["net_correct"] for item in row["shortlist"][:4]]
        )
        assert len(leaders) == 4
        assert row["positive_count_top4"] == sum(
            item["complement"] > 0 and item["cifar101"] > 0 for item in leaders
        )
