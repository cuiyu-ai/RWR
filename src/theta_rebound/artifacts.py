from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import TYPE_CHECKING, Any

from safetensors.torch import load_file, save_file
from torch import Tensor

from .trajectory import Checkpoint

if TYPE_CHECKING:
    SafetensorError: type[Exception]
else:
    from safetensors import SafetensorError as SafetensorError


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def load_checkpoint(checkpoint: Checkpoint) -> dict[str, Tensor]:
    if sha256(checkpoint.path) != checkpoint.sha256:
        raise ValueError(f"Checkpoint SHA-256 mismatch for round {checkpoint.number}: {checkpoint.path}")
    return load_file(str(checkpoint.path), device="cpu")


def require_new_output(path: Path) -> None:
    if path.is_symlink() or path.exists():
        raise ValueError(f"Output already exists: {path}. Choose a new path.")
    for parent in path.parents:
        if parent.is_dir():
            break
        if parent.is_symlink() or parent.exists():
            raise ValueError(f"Output parent is not a directory: {parent}")


def _publish(files: Mapping[Path, Path]) -> None:
    committed: dict[Path, os.stat_result] = {}
    try:
        for target, source in files.items():
            identity = source.stat()
            if os.name == "nt":
                source.rename(target)
            else:
                target.hardlink_to(source)
            committed[target] = identity
    except BaseException:
        for target, identity in committed.items():
            if target.exists() and os.path.samestat(target.lstat(), identity):
                target.unlink()
        raise


@contextmanager
def new_artifact_directory(destination: Path) -> Iterator[Path]:
    def ensure_empty() -> None:
        if destination.is_symlink() or (
            destination.exists() and (not destination.is_dir() or any(destination.iterdir()))
        ):
            raise ValueError(f"Output directory must be new or empty: {destination}")

    ensure_empty()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".tr-") as scratch:
        stage = Path(scratch)
        yield stage
        ensure_empty()
        if destination.exists():
            _publish({destination / file.name: file for file in stage.iterdir()})
        else:
            stage.rename(destination)


@contextmanager
def _staged_outputs(*paths: Path) -> Iterator[dict[Path, Path]]:
    if len(paths) != len({path.resolve() for path in paths}):
        raise ValueError("Output paths must differ from one another")
    staged = {}
    with ExitStack() as cleanup:
        for path in paths:
            require_new_output(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, prefix=".tr-", delete=False) as stream:
                temporary = Path(stream.name)
                cleanup.callback(temporary.unlink, missing_ok=True)
            staged[path] = temporary
        yield staged
        _publish(staged)


def atomic_write(path: Path, writer: Callable[[Path], Any]) -> None:
    with _staged_outputs(path) as staged:
        writer(staged[path])


def _save_json(path: Path, data: Any) -> None:
    encoded = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.write_text(encoded, encoding="utf-8", newline="\n")


def write_json(path: Path, data: Any) -> None:
    atomic_write(path, lambda temporary: _save_json(temporary, data))


def _save_checkpoint(path: Path, state: Mapping[str, Tensor], metadata: dict[str, str]) -> None:
    tensors = {name: value.detach().cpu().contiguous() for name, value in state.items()}
    save_file(tensors, str(path), metadata=metadata)


def write_checkpoint(path: Path, state: Mapping[str, Tensor], metadata: dict[str, str]) -> None:
    atomic_write(path, lambda temporary: _save_checkpoint(temporary, state, metadata))


def export_edit(
    checkpoint: Path, state: Mapping[str, Tensor], report: dict[str, Any], report_path: Path | None
) -> dict[str, Any]:
    metadata = {"theta_rebound": json.dumps(report, sort_keys=True, allow_nan=False)}
    paths = (checkpoint,) if report_path is None else (checkpoint, report_path)
    with _staged_outputs(*paths) as staged:
        _save_checkpoint(staged[checkpoint], state, metadata)
        result = {**report, "output": checkpoint.name, "output_sha256": sha256(staged[checkpoint])}
        if report_path is not None:
            _save_json(staged[report_path], result)
    return result
