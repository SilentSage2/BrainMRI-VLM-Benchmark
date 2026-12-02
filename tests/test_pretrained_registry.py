from pathlib import Path

import pytest

from mri_vlm.pretrained_registry import load_registry, registry_summary, verify_audited_code


def _write_registry(path: Path, *, revision: str = "a" * 40, code_sha: str = "b" * 64) -> None:
    path.write_text(
        f'''[primary]
name = "example"
model_id = "owner/model"
revision = "{revision}"
license = "apache-2.0"
input_shape = [1, 32, 256, 256]
remote_code_execution_allowed = false
weight_format_allowed = "safetensors"
pickle_weight_allowed = false

[[primary.audited_code_files]]
path = "modeling.py"
sha256 = "{code_sha}"
''',
        encoding="utf-8",
    )


def test_registry_requires_full_pinned_revision(tmp_path: Path) -> None:
    config = tmp_path / "registry.toml"
    _write_registry(config, revision="main")
    with pytest.raises(ValueError, match="full lowercase Git commit"):
        load_registry(config)


def test_registry_rejects_remote_code_or_pickle(tmp_path: Path) -> None:
    config = tmp_path / "registry.toml"
    _write_registry(config)
    text = config.read_text(encoding="utf-8").replace(
        "remote_code_execution_allowed = false", "remote_code_execution_allowed = true"
    )
    config.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="must not authorize remote-code"):
        load_registry(config)


def test_audited_code_hash_is_verified(tmp_path: Path) -> None:
    code = tmp_path / "modeling.py"
    code.write_text("safe = True\n", encoding="utf-8")
    import hashlib

    digest = hashlib.sha256(code.read_bytes()).hexdigest()
    config = tmp_path / "registry.toml"
    _write_registry(config, code_sha=digest)
    selection = load_registry(config)
    verify_audited_code(selection, tmp_path)
    assert registry_summary(selection)["status"] == "registry-valid-code-not-executed"
    code.write_text("safe = False\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_audited_code(selection, tmp_path)
