from dataclasses import replace

import pytest
import torch

from theta_rebound.core import EditSpec, IllConditionedEdit, pack_head, solve_head
from theta_rebound.gate import verify_gate


def states(weight_key="head.weight", bias_key="head.bias", family="translation"):
    original = {
        weight_key: torch.tensor([[0.4, -0.3], [1.7, 1.25]]),
        bias_key: torch.tensor([0.5, -0.1]),
        "backbone.weight": torch.tensor([1.0, 1.0]),
        "count": torch.tensor(17),
    }
    before = {
        **original,
        weight_key: torch.tensor([[0.9, -0.5], [0.2, 0.13]]),
        bias_key: torch.tensor([0.2, -0.8]),
        "backbone.weight": torch.tensor([1.25, 0.5]),
    }
    after = {
        **original,
        weight_key: torch.tensor([[0.2, -0.2], [0.19, 0.12]]),
        bias_key: torch.tensor([0.03, -0.7]),
        "backbone.weight": torch.tensor([1.5, 0.75]),
    }
    spec = EditSpec((0,), strength=4.0, family=family)
    packed = [pack_head(state, weight_key, bias_key) for state in (original, before, after)]
    edit = solve_head(*packed, spec)
    candidate = {**original, weight_key: edit.head[:, :-1].float(), bias_key: edit.head[:, -1].float()}
    return original, before, after, candidate, edit, spec


def test_gated_forward_matches_both_anchors_and_defers_rounding():
    original, before, after, candidate, edit, spec = states()
    result = verify_gate(original, before, after, candidate, edit, spec)
    assert result["gate_at_candidate"] == 0
    assert result["gate_at_before"] == 1
    assert result["backbone_determinant"] == pytest.approx(0.8)
    assert result["head_invertibility"] == 1
    assert result["relative_l2_to_original"] < 1e-7
    assert result["relative_l2_to_late_target"] == 0
    assert result["late_anchor_bit_exact"]

    source, target = pack_head(before), pack_head(after)
    late_completion = (1 - spec.strength) * (target - source)
    premature_roundtrip = (edit.apply(source) + late_completion).float().double()
    composed = (edit.apply(source, round_to_float32=False) + late_completion).float().double()
    assert not torch.equal(premature_roundtrip[0], target[0])
    torch.testing.assert_close(composed[0], target[0], rtol=0, atol=0)


def test_gate_supports_custom_head_keys_and_class_mixing():
    args = states(weight_key="fc.weight", bias_key="fc.bias", family="class_mix")
    result = verify_gate(*args, weight_key="fc.weight", bias_key="fc.bias")
    assert result["late_anchor_bit_exact"]
    assert result["head_invertibility"] == args[4].min_invertibility


def test_gate_rejects_changed_nonfloating_buffers_and_candidate_backbone():
    original, before, after, candidate, edit, spec = states()
    with pytest.raises(ValueError, match="unchanged non-floating buffers"):
        verify_gate(original, before, {**after, "count": torch.tensor(18)}, candidate, edit, spec)
    with pytest.raises(ValueError, match="changed backbone tensor"):
        verify_gate(original, before, after, {**candidate, "backbone.weight": torch.zeros(2)}, edit, spec)


def test_gate_checks_strided_singletons_bit_for_bit():
    original, before, after, candidate, edit, spec = states()
    for state in (original, before, after, candidate):
        state["singleton"] = torch.tensor([0.0, 1.0])[::2]
        state["counter"] = torch.arange(4)[1::4]
    assert verify_gate(original, before, after, candidate, edit, spec)["late_anchor_bit_exact"]
    candidate["singleton"] = torch.tensor([-0.0])
    with pytest.raises(ValueError, match="changed backbone tensor"):
        verify_gate(original, before, after, candidate, edit, spec)


def test_gate_requires_compatible_states_and_matching_edit():
    original, before, after, candidate, edit, spec = states()
    with pytest.raises(ValueError, match="same state keys"):
        verify_gate(original, {**before, "extra": torch.zeros(1)}, after, candidate, edit, spec)
    with pytest.raises(ValueError, match="shape, dtype, or device"):
        verify_gate(original, before, {**after, "head.weight": torch.zeros(1, 2)}, candidate, edit, spec)
    with pytest.raises(ValueError, match="edit spec differs"):
        verify_gate(original, before, after, candidate, edit, replace(spec, fields="weight"))
    with pytest.raises(ValueError, match="classifier does not match"):
        verify_gate(original, before, after, original, edit, spec)


def test_gate_rejects_degenerate_or_ill_conditioned_backbone():
    original, before, after, candidate, edit, spec = states()
    with pytest.raises(IllConditionedEdit, match="nonzero gate axis"):
        verify_gate(
            original, {**before, "backbone.weight": original["backbone.weight"]}, after, candidate, edit, spec
        )
    with pytest.raises(IllConditionedEdit, match="determinant magnitude"):
        verify_gate(
            original, before, {**after, "backbone.weight": original["backbone.weight"]}, candidate, edit, spec
        )
