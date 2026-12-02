"""Validation for pinned, security-audited pretrained model registries."""

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast


@dataclass(frozen=True, slots=True)
class AuditedCodeFile:
    path: str
    sha256: str


@dataclass(frozen=True, slots=True)
class PretrainedModelSelection:
    name: str
    model_id: str
    revision: str
    license: str
    input_shape: tuple[int, int, int, int]
    audited_code_files: tuple[AuditedCodeFile, ...]
    remote_code_execution_allowed: bool
    weight_format_allowed: str
    pickle_weight_allowed: bool


def load_registry(path: Path) -> PretrainedModelSelection:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    primary = cast(dict[str, Any], raw.get("primary"))
    if not primary:
        raise ValueError("registry must define a primary pretrained model")
    revision = _required_string(primary, "revision")
    if len(revision) != 40 or any(character not in "0123456789abcdef" for character in revision):
        raise ValueError("pretrained revision must be a full lowercase Git commit SHA")
    license_name = _required_string(primary, "license")
    if license_name == "unknown":
        raise ValueError("pretrained model license must be resolved before selection")
    shape_raw = primary.get("input_shape")
    if not isinstance(shape_raw, list) or len(shape_raw) != 4:
        raise ValueError("input_shape must define channel, depth, height, and width")
    shape = tuple(int(value) for value in shape_raw)
    if any(value <= 0 for value in shape):
        raise ValueError("input_shape values must be positive")
    code_raw = primary.get("audited_code_files")
    if not isinstance(code_raw, list) or not code_raw:
        raise ValueError("at least one audited remote-code file is required")
    code_files = tuple(
        AuditedCodeFile(
            path=_required_string(cast(dict[str, Any], item), "path"),
            sha256=_sha256_string(cast(dict[str, Any], item).get("sha256")),
        )
        for item in code_raw
    )
    selection = PretrainedModelSelection(
        name=_required_string(primary, "name"),
        model_id=_required_string(primary, "model_id"),
        revision=revision,
        license=license_name,
        input_shape=cast(tuple[int, int, int, int], shape),
        audited_code_files=code_files,
        remote_code_execution_allowed=bool(primary.get("remote_code_execution_allowed")),
        weight_format_allowed=_required_string(primary, "weight_format_allowed"),
        pickle_weight_allowed=bool(primary.get("pickle_weight_allowed")),
    )
    if selection.remote_code_execution_allowed:
        raise ValueError("Phase II registry must not authorize remote-code execution")
    if selection.weight_format_allowed != "safetensors" or selection.pickle_weight_allowed:
        raise ValueError("Phase II primary weights must be safetensors-only")
    return selection


def verify_audited_code(selection: PretrainedModelSelection, code_root: Path) -> None:
    for item in selection.audited_code_files:
        candidate = (code_root / item.path).resolve()
        if candidate.parent != code_root.resolve() or not candidate.is_file():
            raise ValueError(f"missing or unsafe audited code path: {item.path}")
        if _sha256_file(candidate) != item.sha256:
            raise ValueError(f"audited code hash mismatch: {item.path}")


def registry_summary(selection: PretrainedModelSelection) -> dict[str, object]:
    return {
        "name": selection.name,
        "model_id": selection.model_id,
        "revision": selection.revision,
        "license": selection.license,
        "input_shape": selection.input_shape,
        "audited_code_file_count": len(selection.audited_code_files),
        "remote_code_execution_allowed": selection.remote_code_execution_allowed,
        "weight_format_allowed": selection.weight_format_allowed,
        "status": "registry-valid-code-not-executed",
    }


def _required_string(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _sha256_string(value: object) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError("audited code SHA-256 must contain 64 hexadecimal characters")
    if any(character not in "0123456789abcdef" for character in value):
        raise ValueError("audited code SHA-256 must be lowercase hexadecimal")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
