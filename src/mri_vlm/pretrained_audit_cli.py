"""Validate the pinned Phase II pretrained-model registry and optional code snapshot."""

import argparse
import json
from pathlib import Path

from mri_vlm.pretrained_registry import load_registry, registry_summary, verify_audited_code


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/pretrained_vlm_v2.toml"))
    parser.add_argument("--code-root", type=Path)
    args = parser.parse_args()
    selection = load_registry(args.config)
    if args.code_root is not None:
        verify_audited_code(selection, args.code_root)
    summary = registry_summary(selection)
    summary["code_hashes_verified"] = args.code_root is not None
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
