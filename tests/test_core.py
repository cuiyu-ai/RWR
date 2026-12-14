from dataclasses import asdict
from fractions import Fraction

import numpy as np
import pytest
import torch

from theta_rebound.core import EditSpec, IllConditionedEdit, class_mix, pack_head, solve_head


@pytest.fixture
def heads():
    before = torch.tensor(
        [
            [0.41, -0.18, 0.32, 0.05, -0.04],
            [-0.31, 0.52, 0.12, 0.14, 0.05],
            [0.23, -0.37, 0.45, -0.19, -0.03],
            [0.06, 0.17, -0.29, 0.57, 0.08],
        ],
        dtype=torch.float32,
    )
    after = before + torch.tensor(
        [
            [0.004, 0.012, -0.008, 0.003, 0.010],
            [0.006, -0.009, 0.003, 0.012, -0.008],
            [0.011, 0.003, -0.016, 0.004, 0.012],
            [-0.005, -0.008, 0.007, 0.004, -0.007],
        ],
        dtype=torch.float32,
    )
    original = before + torch.tensor([-0.1, 0.041, 0.19, -0.009, 0.09], dtype=torch.float32)
    return tuple(value.double() for value in (original, before, after))


def test_pack_custom_keys_and_shape_checks():
    weight = torch.tensor([[0.3, 0.5], [0.2, 0.8]])
    bias = torch.tensor([0.1, -0.1])
    packed = pack_head({"fc.weight": weight, "fc.bias": bias}, "fc.weight", "fc.bias")
    assert packed.dtype == torch.float64
    torch.testing.assert_close(packed[:, :-1], weight.double(), rtol=0, atol=0)
    torch.testing.assert_close(packed[:, -1], bias.double(), rtol=0, atol=0)
    with pytest.raises(ValueError, match="one value per class"):
        pack_head({"head.weight": weight, "head.bias": bias[:, None]})
    with pytest.raises(ValueError, match="finite"):
        pack_head({"head.weight": weight, "head.bias": torch.tensor([0.1, float("nan")])})
    with pytest.raises(ValueError, match="head.bias"):
        pack_head({"head.weight": weight})
    with pytest.raises(ValueError, match="distinct keys"):
        pack_head({"fc": weight}, "fc", "fc")


@pytest.mark.parametrize("weight", [torch.eye(2).to_sparse(), torch.empty(2, 2, device="meta")])
def test_pack_rejects_incompatible_tensor_layouts(weight):
    with pytest.raises(ValueError, match="materialized dense"):
        pack_head({"head.weight": weight, "head.bias": torch.zeros(2)})


def test_ridge_mix_uses_after_endpoint_and_excludes_bias(heads):
    _, before, after = heads
    w, displacement = before[:, :-1], (after - before)[:, :-1]
    gram = w @ w.T
    expected = (
        displacement
        @ w.T
        @ (gram + 0.01 * gram.diagonal().mean() * torch.eye(len(w), dtype=w.dtype)).inverse()
    )
    fitted = class_mix(before, after)
    torch.testing.assert_close(fitted, expected, rtol=1e-12, atol=1e-12)
    with_bias_change = after.clone()
    with_bias_change[:, -1] += 100
    torch.testing.assert_close(class_mix(before, with_bias_change), fitted, rtol=0, atol=0)


def test_three_class_high_strength_matches_dense_reference(heads):
    original, before, after = heads
    selected = [0, 2, 3]
    gain, strength = 1.0, 4.0
    spec = EditSpec(tuple(selected), strength=strength, gain=gain)
    mix = class_mix(before, after)
    result = solve_head(original, before, after, spec, mix=mix)

    shift = after[selected] - before[selected]
    affine_target = before[selected] + strength * shift
    matrix = torch.eye(len(selected), dtype=original.dtype) + gain * strength * mix[selected][:, selected]
    expected = original.clone()
    edit = before[selected] + matrix.inverse() @ (original[selected] - affine_target)
    expected[selected] = edit.float().double()
    torch.testing.assert_close(result.head, expected, rtol=0, atol=0)
    torch.testing.assert_close(result.head[1], original[1], rtol=0, atol=0)
    assert result.min_invertibility == pytest.approx(float(torch.linalg.svdvals(matrix)[-1]))
    assert result.relative_edit_l2 == pytest.approx(float((expected - original).norm() / original.norm()))
    expected_back = original.clone()
    expected_back[selected] = (
        (affine_target + matrix @ (expected[selected] - before[selected])).float().double()
    )
    torch.testing.assert_close(result.apply(result.head), expected_back, rtol=0, atol=0)
    assert result.roundtrip_relative_l2 == pytest.approx(
        float((expected_back - original).norm() / original.norm())
    )
    torch.testing.assert_close(solve_head(original, before, after, spec).head, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("family", "fields"),
    [
        ("translation", "bias"),
        ("centered_row", "weight"),
        ("off_diagonal_class_mix", "both"),
    ],
)
def test_other_laws_recover_the_original_and_preserve_mask(heads, family, fields):
    original, before, after = heads
    result = solve_head(original, before, after, EditSpec((3, 0), 0.4, fields=fields, family=family))
    assert result.relative_edit_l2 > 0
    assert result.roundtrip_relative_l2 < 1e-7
    torch.testing.assert_close(result.apply(result.head), original, rtol=1e-7, atol=1e-8)
    torch.testing.assert_close(result.head[[1, 2]], original[[1, 2]], rtol=0, atol=0)
    if fields == "bias":
        torch.testing.assert_close(result.head[:, :-1], original[:, :-1], rtol=0, atol=0)
    elif fields == "weight":
        torch.testing.assert_close(result.head[:, -1], original[:, -1], rtol=0, atol=0)


def test_off_diagonal_edit_discards_class_mix_diagonal(heads):
    original, before, after = heads
    matrix = torch.diag(torch.tensor([-2.0, 1.0, 4.0, 1.0], dtype=torch.float64))
    spec = EditSpec((0, 2), 1.0, family="off_diagonal_class_mix")
    off_diagonal = solve_head(original, before, after, spec, mix=matrix)
    translation = solve_head(original, before, after, EditSpec((0, 2), 1.0, family="translation"))
    torch.testing.assert_close(off_diagonal.head, translation.head, rtol=0, atol=0)


def test_rejects_ill_conditioned_and_degenerate_laws(heads):
    original, before, after = heads
    with pytest.raises(IllConditionedEdit, match="singular value"):
        solve_head(original, before, after, EditSpec((0, 1), 1.0), mix=-torch.eye(len(original)))
    with pytest.raises(IllConditionedEdit, match="centered reference"):
        solve_head(original, before, after, EditSpec((0,), 1.0, fields="bias", family="centered_row"))
    with pytest.raises(IllConditionedEdit, match="determinant"):
        solve_head(original, before, torch.zeros_like(after), EditSpec((0,), 1.0, family="centered_row"))
    with pytest.raises(IllConditionedEdit, match="Gram ridge"):
        class_mix(torch.zeros_like(before), after)


@pytest.mark.parametrize(
    "spec",
    [
        {"classes": ()},
        {"classes": (0, 0)},
        {"classes": (False,)},
        {"classes": (-1,)},
        {"strength": float("inf")},
        {"strength": 10**400},
        {"strength": False},
        {"gain": float("nan")},
        {"gain": True},
        {"fields": "other"},
        {"family": "other"},
    ],
)
def test_edit_spec_validates_options(spec):
    with pytest.raises(ValueError):
        EditSpec(**{"classes": (0, 2), "strength": 1.0, **spec})


def test_real_scalars_are_normalized_before_solving(heads):
    spec = EditSpec((np.int64(0), np.int32(2)), strength=Fraction(1, 4), gain=np.float32(2))
    as_native = EditSpec((0, 2), strength=0.25, gain=2.0)
    assert asdict(spec) == asdict(as_native)
    assert all(type(index) is int for index in spec.classes)
    assert type(spec.strength) is float and type(spec.gain) is float
    torch.testing.assert_close(
        solve_head(*heads, spec).head, solve_head(*heads, as_native).head, rtol=0, atol=0
    )


@pytest.mark.parametrize("family", ["centered_row", "class_mix"])
def test_large_integer_coefficients_use_float64_arithmetic(heads, family):
    original, before, _ = heads
    spec = EditSpec((0,), 10**10, gain=10**10, family=family)
    result = solve_head(original, before, before, spec)
    torch.testing.assert_close(result.head, original, rtol=0, atol=0)


def test_rejects_mismatched_or_invalid_input(heads):
    original, before, after = heads
    spec = EditSpec((0, 2), 1.0)
    with pytest.raises(ValueError, match="same shape"):
        solve_head(original, before[:-1], after, spec)
    with pytest.raises(ValueError, match="outside"):
        solve_head(original, before, after, EditSpec((0, 4), 1.0))
    with pytest.raises(ValueError, match="square"):
        solve_head(original, before, after, spec, mix=torch.eye(3))
    with pytest.raises(ValueError, match="finite"):
        solve_head(original, before, after * float("inf"), spec)
    with pytest.raises(ValueError, match="positive norm"):
        solve_head(torch.zeros_like(original), before, after, spec)
