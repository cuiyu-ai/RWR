from collections.abc import Iterator, Mapping
from math import isfinite, sqrt

import torch
from torch import Tensor

from .core import EditSpec, HeadEdit, IllConditionedEdit, pack_head

_MIN_BACKBONE_DETERMINANT = 0.25
_MAX_ROUNDTRIP_RELATIVE_L2 = 1e-7
_State = Mapping[str, Tensor]


def _bytes(tensor: Tensor) -> Tensor:
    flat = tensor.reshape(-1).contiguous()
    if flat.stride(0) != 1:
        flat = flat.clone(memory_format=torch.contiguous_format)
    return flat.view(torch.uint8)


def _same_bits(left: Tensor, right: Tensor) -> bool:
    return (
        left.shape == right.shape and left.dtype == right.dtype and torch.equal(_bytes(left), _bytes(right))
    )


def _backbone_keys(
    original: _State,
    before: _State,
    after: _State,
    candidate: _State,
    head_keys: tuple[str, str],
) -> list[str]:
    if len(set(head_keys)) != 2 or not set(head_keys).issubset(original):
        raise ValueError("Expected distinct classifier weight and bias keys in the original state")
    if any(state.keys() != original.keys() for state in (before, after, candidate)):
        raise ValueError("Original, reference endpoints, and candidate must have the same state keys")
    backbone = []
    for key in sorted(original):
        values = (original[key], before[key], after[key], candidate[key])
        reference = values[0]
        if any(
            not isinstance(value, Tensor)
            or value.layout != torch.strided
            or value.is_meta
            or value.is_quantized
            for value in values
        ):
            raise ValueError(f"Expected dense materialized, non-quantized tensor values for {key}")
        if any(
            value.shape != reference.shape
            or value.dtype != reference.dtype
            or value.device != reference.device
            for value in values[1:]
        ):
            raise ValueError(f"State tensor shape, dtype, or device differs for {key}")
        if reference.is_complex():
            raise ValueError(f"Complex state tensors are outside the real affine proof: {key}")
        if not reference.is_floating_point():
            if key in head_keys or any(not _same_bits(reference, value) for value in values[1:]):
                raise ValueError(f"The gate requires unchanged non-floating buffers: {key}")
            continue
        if any(not torch.isfinite(value).all() for value in values):
            raise ValueError(f"State tensor must contain finite values: {key}")
        if key not in head_keys:
            if not _same_bits(reference, candidate[key]):
                raise ValueError(f"The head-only candidate has a changed backbone tensor: {key}")
            backbone.append(key)
    return backbone


def _backbone_geometry(
    original: _State, before: _State, after: _State, candidate: _State, backbone: list[str]
) -> tuple[float, float, float]:
    axis_norm_sq = step_on_axis = candidate_on_axis = before_on_axis = 0.0
    for key in backbone:
        origin = original[key].double()
        anchor = before[key].double()
        axis = anchor - origin
        axis_norm_sq += float(axis.square().sum())
        step_on_axis += float(((after[key].double() - anchor) * axis).sum())
        candidate_on_axis += float(((candidate[key].double() - origin) * axis).sum())
        before_on_axis += float(((anchor - origin) * axis).sum())
    if not isfinite(axis_norm_sq) or axis_norm_sq <= 0:
        raise IllConditionedEdit("The reference backbone does not define a finite nonzero gate axis")
    determinant = 1 + step_on_axis / axis_norm_sq
    if not isfinite(determinant) or abs(determinant) < _MIN_BACKBONE_DETERMINANT:
        raise IllConditionedEdit(f"Backbone determinant magnitude below {_MIN_BACKBONE_DETERMINANT:g}")
    return determinant, candidate_on_axis / axis_norm_sq, before_on_axis / axis_norm_sq


def _anchor_error(
    state: _State,
    target: _State,
    gate: float,
    before: _State,
    after: _State,
    head_step: Tensor,
    backbone: list[str],
    edit: HeadEdit,
    head_keys: tuple[str, str],
) -> tuple[float, bool]:
    spec = edit.spec
    packed = pack_head(state, *head_keys)
    adjusted_head = packed + gate * head_step
    selected = torch.tensor(spec.classes, dtype=torch.long, device=packed.device)
    columns = spec.columns
    transformed = edit.apply(packed, round_to_float32=False)
    correction = gate * (1 - spec.strength) * head_step[selected, columns]
    adjusted_head[selected, columns] = transformed[selected, columns] + correction
    weighted_head = (adjusted_head[:, :-1], adjusted_head[:, -1])

    def state_pairs() -> Iterator[tuple[Tensor, Tensor]]:
        for key, value in zip(head_keys, weighted_head, strict=True):
            yield value.to(target[key]), target[key]
        for key in backbone:
            step = after[key].double() - before[key].double()
            yield (state[key].double() + gate * step).to(target[key]), target[key]

    error_sq = target_sq = 0.0
    exact = True
    for mapped, expected in state_pairs():
        expected64 = expected.double()
        error_sq += float((mapped.double() - expected64).square().sum())
        target_sq += float(expected64.square().sum())
        exact = exact and _same_bits(mapped, expected)
    if not isfinite(error_sq) or not isfinite(target_sq) or target_sq <= 0:
        raise IllConditionedEdit("The full-state anchor error or target norm is invalid")
    return sqrt(error_sq / target_sq), exact


@torch.no_grad()
def verify_gate(
    original: _State,
    before: _State,
    after: _State,
    candidate: _State,
    edit: HeadEdit,
    spec: EditSpec,
    *,
    weight_key: str = "head.weight",
    bias_key: str = "head.bias",
) -> dict[str, float | bool]:
    if edit.spec != spec:
        raise ValueError("The gate edit spec differs from the fitted head law")
    head_keys = (weight_key, bias_key)
    backbone = _backbone_keys(original, before, after, candidate, head_keys)
    packed_candidate = pack_head(candidate, *head_keys)
    expected_head = torch.cat(
        (
            edit.head[:, :-1].to(candidate[weight_key]).double(),
            edit.head[:, -1:].to(candidate[bias_key]).double(),
        ),
        dim=1,
    )
    if not _same_bits(packed_candidate, expected_head):
        raise ValueError("The candidate classifier does not match the fitted edit")
    head_step = pack_head(after, *head_keys) - pack_head(before, *head_keys)
    determinant, gate_candidate, gate_before = _backbone_geometry(
        original, before, after, candidate, backbone
    )

    original_error, original_exact = _anchor_error(
        candidate, original, gate_candidate, before, after, head_step, backbone, edit, head_keys
    )
    late_error, late_exact = _anchor_error(
        before, after, gate_before, before, after, head_step, backbone, edit, head_keys
    )
    if max(original_error, late_error) > _MAX_ROUNDTRIP_RELATIVE_L2:
        raise IllConditionedEdit("The full-state affine gate failed an anchor roundtrip")
    return {
        "backbone_determinant": determinant,
        "head_invertibility": edit.min_invertibility,
        "gate_at_candidate": gate_candidate,
        "gate_at_before": gate_before,
        "relative_l2_to_original": original_error,
        "relative_l2_to_late_target": late_error,
        "original_anchor_bit_exact": original_exact,
        "late_anchor_bit_exact": late_exact,
    }
