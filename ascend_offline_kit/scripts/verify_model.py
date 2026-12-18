#!/usr/bin/env python3
"""Verify a downloaded Qwen3-30B-A3B snapshot against model_manifest.json.

Only the 16 published safetensors shards carry per-file SHA-256 values in the
manifest.  Small metadata files are pinned by the immutable ModelScope revision
and are checked for presence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def human_bytes(value: int) -> str:
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024.0 or unit == "TiB":
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{value} B"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--manifest", default=root / "model_manifest.json", type=Path)
    parser.add_argument("--size-only", action="store_true", help="Skip SHA-256 reads (NOT a full verification)")
    args = parser.parse_args()

    model_dir = args.model_dir
    manifest_path = args.manifest
    if not manifest_path.is_file():
        print(f"ERROR: manifest not found: {manifest_path}", file=sys.stderr)
        return 2
    if not model_dir.is_dir():
        print(f"ERROR: model directory not found: {model_dir}", file=sys.stderr)
        return 2

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shards = manifest["weight_shards"]
    total = int(manifest["weight_shards_total_bytes"])
    declared_total = sum(int(item["size"]) for item in shards)
    if declared_total != total:
        print(
            f"ERROR: manifest is inconsistent: shard sizes sum to {declared_total}, "
            f"but weight_shards_total_bytes is {total}",
            file=sys.stderr,
        )
        return 2

    missing_required = [name for name in manifest["required_data_files"] if not (model_dir / name).is_file()]
    errors: list[str] = []
    if missing_required:
        errors.append("missing required metadata files: " + ", ".join(missing_required))

    checked_bytes = 0
    for index, item in enumerate(shards, start=1):
        path = model_dir / item["name"]
        expected_size = int(item["size"])
        if not path.is_file():
            errors.append(f"missing shard: {item['name']}")
            continue
        actual_size = path.stat().st_size
        if actual_size != expected_size:
            errors.append(
                f"size mismatch: {item['name']}: got {actual_size}, expected {expected_size}"
            )
            continue
        if not args.size_only:
            actual_hash = sha256_file(path)
            if actual_hash.lower() != item["sha256"].lower():
                errors.append(
                    f"SHA-256 mismatch: {item['name']}: got {actual_hash}, expected {item['sha256']}"
                )
                continue
        checked_bytes += expected_size
        print(
            f"[{index:02d}/{len(shards)}] {'size-ok' if args.size_only else 'sha256-ok'} "
            f"{item['name']} ({human_bytes(expected_size)})",
            flush=True,
        )

    print(f"Checked bytes: {human_bytes(checked_bytes)} / {human_bytes(total)}")
    if errors:
        print("\nVerification FAILED:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    mode = "sizes only" if args.size_only else "sizes and SHA-256"
    print(f"Verification passed ({mode}) for {manifest['model_id']} revision {manifest['revision']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
