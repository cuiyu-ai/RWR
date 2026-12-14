from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from numbers import Integral, Real

import torch
from torch import Tensor

_FIELDS = {"weight": slice(None, -1), "bias": slice(-1, None), "both": slice(None)}
_FAMILIES = {"translation", "centered_row", "class_mix", "off_diagonal_class_mix"}
_MIN_INVERTIBILITY = 0.25
_MIN_CENTERED_NORM = 1e-12
_MAX_ROUNDTRIP_ERROR = 1e-7


class IllConditionedEdit(ValueError):
    pass


def _finite_scalar(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        scalar = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} exceeds the float64 range") from error
    if not isfinite(scalar):
        raise ValueError(f"{name} must be a finite real number")
    return value if isinstance(value, int) and value.bit_length() <= 63 else scalar


@dataclass(frozen=True)
class EditSpec:
    classes: tuple[int, ...]
    strength: float
    gain: float = 1.0
    fields: str = "both"
    family: str = "class_mix"

    def __post_init__(self) -> None:
        if (
            not isinstance(self.classes, tuple)
            or not self.classes
            or any(
                isinstance(index, bool) or not isinstance(index, Integral) or index < 0
                for index in self.classes
            )
        ):
            raise ValueError("classes must be a nonempty tuple of nonnegative integer indices")
        if len(set(self.classes)) != len(self.classes):
            raise ValueError("classes must contain distinct indices")
        object.__setattr__(self, "classes", tuple(map(int, self.classes)))
        object.__setattr__(self, "strength", _finite_scalar(self.strength, "strength"))
        object.__setattr__(self, "gain", _finite_scalar(self.gain, "gain"))
        if not isinstance(self.fields, str) or self.fields not in _FIELDS:
            raise ValueError(f"Unknown head fields: {self.fields!r}")
        if not isinstance(self.family, str) or self.family not in _FAMILIES:
            raise ValueError(f"Unknown edit family: {self.family!r}")

    @property
    def columns(self) -> slice:
        return _FIELDS[self.fields]


def _finite_float(tensor: Tensor, name: str) -> Tensor:
    if not isinstance(tensor, Tensor) or not tensor.is_floating_point():
        raise ValueError(f"{name} must be a real floating-point tensor")
    if tensor.layout != torch.strided or tensor.is_meta:
        raise ValueError(f"{name} must be a materialized dense tensor")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must contain only finite values")
    return tensor.double()


def _matrix(tensor: Tensor, name: str) -> Tensor:
    matrix = _finite_float(tensor, name)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] < 2:
        raise ValueError(f"{name} must have shape (classes, features + 1) with positive sizes")
    return matrix


def _check_compatible(reference: Tensor, tensor: Tensor, name: str) -> None:
    if tensor.shape != reference.shape:
        raise ValueError(f"{name} must have the same shape as the reference head")
    if tensor.device != reference.device:
        raise ValueError(f"{name} must be on the same device as the reference head")


def _require_finite(tensor: Tensor, context: str) -> None:
    if not torch.isfinite(tensor).all():
        raise IllConditionedEdit(f"Nonfinite values while {context}")


@torch.no_grad()
def pack_head(
    state: Mapping[str, Tensor],
    weight_key: str = "head.weight",
    bias_key: str = "head.bias",
) -> Tensor:
    if weight_key == bias_key:
        raise ValueError("The classifier weight and bias must use distinct keys")
    for key in (weight_key, bias_key):
        if key not in state:
            raise ValueError(f"Missing classifier tensor: {key}")
    weight = _finite_float(state[weight_key], weight_key)
    bias = _finite_float(state[bias_key], bias_key)
    if weight.ndim != 2 or min(weight.shape) == 0:
        raise ValueError("The head weight must have shape (classes, features) with positive sizes")
    if bias.shape != (weight.shape[0],):
        raise ValueError("The head bias must have one value per class")
    if weight.device != bias.device:
        raise ValueError("The head weight and bias must be on the same device")
    return torch.cat((weight, bias[:, None]), dim=1)


@torch.no_grad()
def class_mix(before: Tensor, after: Tensor) -> Tensor:
    source = _matrix(before, "before")
    target = _matrix(after, "after")
    _check_compatible(source, target, "after")
    weights = source[:, :-1]
    delta = target[:, :-1] - weights
    gram = weights @ weights.T
    ridge = 0.01 * gram.diagonal().mean()
    if not torch.isfinite(ridge) or ridge <= 0:
        raise IllConditionedEdit("Class mixing needs a positive finite reference Gram ridge")
    identity = torch.eye(weights.shape[0], dtype=weights.dtype, device=weights.device)
    lhs, rhs = gram + ridge * identity, weights @ delta.T
    _require_finite(lhs, "forming the class-mix coefficient matrix")
    _require_finite(rhs, "forming the class-mix displacement")
    try:
        mix = torch.linalg.solve(lhs, rhs).T
    except torch.linalg.LinAlgError as error:
        raise IllConditionedEdit("The regularized class-mix solve failed") from error
    _require_finite(mix, "fitting class mixing")
    return mix


@dataclass(frozen=True)
class _ForwardLaw:
    indices: Tensor
    columns: slice
    anchor: Tensor
    target: Tensor
    class_matrix: Tensor | None = None
    axis: Tensor | None = None
    slope: Tensor | None = None

    def apply(self, head: Tensor, *, round_to_float32: bool = True) -> Tensor:
        shifted = head[self.indices, self.columns] - self.anchor
        if self.class_matrix is not None:
            returned = self.target + self.class_matrix @ shifted
        else:
            assert self.axis is not None and self.slope is not None
            returned = self.target + shifted + self.slope * (self.axis * shifted).sum(1, keepdim=True)
        output = head.clone()
        output[self.indices, self.columns] = returned.float().double() if round_to_float32 else returned
        return output


@dataclass(frozen=True)
class HeadEdit:
    head: Tensor
    roundtrip_relative_l2: float
    relative_edit_l2: float
    min_invertibility: float
    _law: _ForwardLaw = field(repr=False, compare=False)
    spec: EditSpec

    @torch.no_grad()
    def apply(self, packed: Tensor, *, round_to_float32: bool = True) -> Tensor:
        head = _matrix(packed, "packed")
        _check_compatible(self.head, head, "packed")
        recovered = self._law.apply(head, round_to_float32=round_to_float32)
        _require_finite(recovered, "applying the fitted head law")
        return recovered


def _centered_inverse(
    anchor: Tensor, step: Tensor, rhs: Tensor, strength: float, gain: float
) -> tuple[Tensor, Tensor, Tensor, float]:
    axis = anchor - anchor.mean(1, keepdim=True)
    axis_norm = axis.norm(dim=1, keepdim=True)
    _require_finite(axis_norm, "forming the centered reference norms")
    if (axis_norm <= _MIN_CENTERED_NORM).any():
        raise IllConditionedEdit("A centered reference row has insufficient norm")
    axis = axis / axis_norm
    slope = float(strength) * gain * (step - step.mean(1, keepdim=True)) / axis_norm
    determinant = 1 + (axis * slope).sum(1, keepdim=True)
    _require_finite(determinant, "checking centered-row determinants")
    minimum = float(determinant.abs().min())
    if minimum < _MIN_INVERTIBILITY:
        raise IllConditionedEdit(f"Centered-row determinant magnitude below {_MIN_INVERTIBILITY:g}")
    solved = rhs - slope * ((axis * rhs).sum(1, keepdim=True) / determinant)
    return solved, axis, slope, minimum


def _class_inverse(
    rhs: Tensor, indices: Tensor, spec: EditSpec, mix: Tensor | None
) -> tuple[Tensor, Tensor, float]:
    matrix = torch.eye(len(spec.classes), dtype=rhs.dtype, device=rhs.device)
    if spec.family != "translation":
        assert mix is not None
        submatrix = mix[indices][:, indices]
        if spec.family == "off_diagonal_class_mix":
            submatrix = submatrix - torch.diag(submatrix.diagonal())
        matrix = matrix + float(spec.strength) * spec.gain * submatrix
    _require_finite(matrix, "forming the class-affine law")
    try:
        minimum = float(torch.linalg.svdvals(matrix).min())
        if not isfinite(minimum) or minimum < _MIN_INVERTIBILITY:
            raise IllConditionedEdit(f"Class-affine singular value below {_MIN_INVERTIBILITY:g}")
        solved = torch.linalg.solve(matrix, rhs)
    except torch.linalg.LinAlgError as error:
        raise IllConditionedEdit("The class-affine solve failed") from error
    return solved, matrix, minimum


@torch.no_grad()
def solve_head(
    original: Tensor,
    before: Tensor,
    after: Tensor,
    spec: EditSpec,
    *,
    mix: Tensor | None = None,
) -> HeadEdit:
    w0, source, end = (
        _matrix(value, name) for value, name in ((original, "original"), (before, "before"), (after, "after"))
    )
    _check_compatible(w0, source, "before")
    _check_compatible(w0, end, "after")
    if max(spec.classes) >= w0.shape[0]:
        raise ValueError("A selected class lies outside the packed head")
    base_norm = float(w0.norm())
    if not isfinite(base_norm) or base_norm == 0:
        raise ValueError("The original packed head must have a finite positive norm")
    if mix is not None:
        mix = _finite_float(mix, "mix")
        if mix.shape != (w0.shape[0], w0.shape[0]) or mix.device != w0.device:
            raise ValueError("mix must be square with one row per class on the head device")
    elif spec.family in {"class_mix", "off_diagonal_class_mix"}:
        mix = class_mix(source, end)

    indices = torch.tensor(spec.classes, dtype=torch.long, device=w0.device)
    columns = spec.columns
    original_part = w0[indices, columns]
    anchor = source[indices, columns]
    step = (end - source)[indices, columns]
    target = anchor + spec.strength * step
    rhs = original_part - target
    _require_finite(rhs, "forming the affine solve target")
    if spec.family == "centered_row":
        solved, axis, slope, minimum = _centered_inverse(anchor, step, rhs, spec.strength, spec.gain)
        law = _ForwardLaw(indices, columns, anchor, target, axis=axis, slope=slope)
    else:
        solved, matrix, minimum = _class_inverse(rhs, indices, spec, mix)
        law = _ForwardLaw(indices, columns, anchor, target, class_matrix=matrix)

    edited = w0.clone()
    edited[indices, columns] = (anchor + solved).float().double()
    _require_finite(edited, "rounding the edited head to float32")
    returned = law.apply(edited)
    _require_finite(returned, "verifying the fitted head law")
    roundtrip = float((returned - w0).norm()) / base_norm
    if not isfinite(roundtrip) or roundtrip > _MAX_ROUNDTRIP_ERROR:
        raise IllConditionedEdit(f"Float32 roundtrip relative L2 is too large: {roundtrip:g}")
    relative_edit = float((edited - w0).norm()) / base_norm
    if not isfinite(relative_edit):
        raise IllConditionedEdit("The relative head edit magnitude is nonfinite")
    return HeadEdit(edited, roundtrip, relative_edit, minimum, law, spec)
