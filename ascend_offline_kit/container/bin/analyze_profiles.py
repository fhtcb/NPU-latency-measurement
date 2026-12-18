#!/usr/bin/env python3
"""Analyze raw Ascend profiler directories (*_ascend_pt) with torch_npu.

Run this inside the container after /stop_profile.  It calls the official
torch_npu profiler analysis API, which creates ASCEND_PROFILER_OUTPUT folders
containing kernel_details.csv, op_statistic.csv, trace_view.json, etc.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def get_analyse():
    try:
        from torch_npu.profiler.profiler import analyse  # type: ignore[import-not-found]
        return analyse
    except Exception:
        try:
            from torch_npu.profiler import analyse  # type: ignore[import-not-found,no-redef]
            return analyse
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "Could not import torch_npu.profiler.analyse. "
                "Run this script inside the vLLM-Ascend image with the NPU environment sourced."
            ) from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("/workspace/profiles"), help="Directory containing *_ascend_pt")
    parser.add_argument("--force", action="store_true", help="Re-analyze directories that already have ASCEND_PROFILER_OUTPUT")
    args = parser.parse_args()

    root = args.input
    if not root.exists():
        print(f"ERROR: input does not exist: {root}", file=sys.stderr)
        return 2
    if root.is_dir():
        candidates = sorted(path for path in root.rglob("*_ascend_pt") if path.is_dir())
    else:
        candidates = [root] if root.is_dir() else []
    if not candidates:
        print(f"No *_ascend_pt directories found under {root}", file=sys.stderr)
        return 2

    analyse = get_analyse()
    failures = 0
    analyzed = 0
    for path in candidates:
        output_dir = path / "ASCEND_PROFILER_OUTPUT"
        if output_dir.exists() and not args.force:
            print(f"[skip] already analyzed: {path}")
            continue
        print(f"[analyze] {path}", flush=True)
        try:
            analyse(str(path))
            analyzed += 1
            print(f"  -> {output_dir}", flush=True)
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"  FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
    print(f"Analyzed {analyzed} directory/directories; failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
