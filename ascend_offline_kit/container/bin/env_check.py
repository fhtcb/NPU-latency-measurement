#!/usr/bin/env python3
"""Check the offline vLLM-Ascend runtime inside the target container.

This checks imports, visible NPU count and the profiling CLI.  With
--tensor-smoke it also allocates and synchronizes a tiny NPU tensor.  It is a
runtime health check, not an operator benchmark.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_command(command: list[str], timeout: int = 30) -> dict[str, Any]:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "command": command,
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
    except Exception as exc:  # noqa: BLE001 - this is a diagnostic tool
        return {"command": command, "error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tensor-smoke", action="store_true", help="Allocate/synchronize a tiny tensor on npu:0")
    parser.add_argument("--output", type=Path, help="Write the JSON report to this file")
    args = parser.parse_args()

    critical: list[str] = []
    warnings: list[str] = []
    report: dict[str, Any] = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "env": {
            key: os.environ.get(key)
            for key in (
                "ASCEND_RT_VISIBLE_DEVICES",
                "ASCEND_VISIBLE_DEVICES",
                "ASCEND_TOOLKIT_HOME",
                "ASCEND_HOME_PATH",
                "HF_HUB_OFFLINE",
                "TRANSFORMERS_OFFLINE",
                "SOC_VERSION",
            )
            if key in os.environ
        },
        "packages": {
            "torch": package_version("torch"),
            "torch-npu": package_version("torch-npu"),
            "torch_npu": package_version("torch_npu"),
            "vllm": package_version("vllm"),
            "vllm-ascend": package_version("vllm-ascend"),
            "triton-ascend": package_version("triton-ascend"),
        },
    }

    print(f"Python {report['python']} on {report['machine']}")
    print("Package metadata:")
    for name, version in report["packages"].items():
        if version:
            print(f"  {name}: {version}")

    torch = None
    try:
        import torch as torch_module  # type: ignore[import-not-found]

        torch = torch_module
        print(f"torch import: OK ({torch.__version__})")
    except Exception as exc:  # noqa: BLE001
        critical.append(f"import torch failed: {type(exc).__name__}: {exc}")
        print(f"torch import: FAILED ({exc})", file=sys.stderr)

    try:
        import torch_npu  # type: ignore[import-not-found]  # noqa: F401

        print("torch_npu import: OK")
    except Exception as exc:  # noqa: BLE001
        critical.append(f"import torch_npu failed: {type(exc).__name__}: {exc}")
        print(f"torch_npu import: FAILED ({exc})", file=sys.stderr)

    try:
        import vllm  # type: ignore[import-not-found]

        print(f"vllm import: OK ({getattr(vllm, '__version__', 'unknown')})")
    except Exception as exc:  # noqa: BLE001
        critical.append(f"import vllm failed: {type(exc).__name__}: {exc}")
        print(f"vllm import: FAILED ({exc})", file=sys.stderr)

    try:
        import vllm_ascend  # type: ignore[import-not-found]  # noqa: F401

        print("vllm_ascend import: OK")
    except Exception as exc:  # noqa: BLE001
        critical.append(f"import vllm_ascend failed: {type(exc).__name__}: {exc}")
        print(f"vllm_ascend import: FAILED ({exc})", file=sys.stderr)

    npu_info: dict[str, Any] = {}
    if torch is not None:
        try:
            if not hasattr(torch, "npu"):
                raise RuntimeError("torch.npu is absent after importing torch_npu")
            count = int(torch.npu.device_count())
            npu_info["device_count"] = count
            npu_info["device_name_0"] = torch.npu.get_device_name(0) if count > 0 else None
            print(f"Visible NPU count: {count}")
            if count == 0:
                critical.append("torch.npu.device_count() returned 0")
        except Exception as exc:  # noqa: BLE001
            critical.append(f"NPU enumeration failed: {type(exc).__name__}: {exc}")
            print(f"NPU enumeration: FAILED ({exc})", file=sys.stderr)
    report["npu"] = npu_info

    if args.tensor_smoke and torch is not None and npu_info.get("device_count", 0) > 0:
        try:
            torch.npu.set_device(0)
            tensor = torch.ones((16, 16), dtype=torch.float32, device="npu")
            value = float((tensor + 1.0).sum().cpu().item())
            torch.npu.synchronize()
            expected = 512.0
            if abs(value - expected) > 1e-3:
                raise RuntimeError(f"unexpected reduction value {value}, expected {expected}")
            report["tensor_smoke"] = {"ok": True, "device": 0, "value": value}
            print(f"Tensor smoke on npu:0: OK (sum={value})")
        except Exception as exc:  # noqa: BLE001
            report["tensor_smoke"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            critical.append(f"NPU tensor smoke failed: {type(exc).__name__}: {exc}")
            print(f"Tensor smoke on npu:0: FAILED ({exc})", file=sys.stderr)

    tools: dict[str, dict[str, Any]] = {}
    for tool in ("npu-smi", "msprof", "msserviceprofiler"):
        path = shutil.which(tool)
        tools[tool] = {"path": path}
        if path:
            print(f"{tool}: {path}")
        else:
            warnings.append(f"{tool} not found in PATH")
    report["tools"] = tools

    npu_smi = None
    if tools.get("npu-smi", {}).get("path"):
        npu_smi = run_command(["npu-smi", "info"])
        report["npu_smi"] = npu_smi
    report["warnings"] = warnings
    report["critical_errors"] = critical

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        if npu_smi is not None:
            (args.output.parent / "npu-smi-info.txt").write_text(
                npu_smi.get("stdout", "") + "\n" + npu_smi.get("stderr", ""),
                encoding="utf-8",
            )
        print(f"Report: {args.output}")

    for warning in warnings:
        print(f"WARNING: {warning}")
    if critical:
        print("\nRuntime check FAILED:", file=sys.stderr)
        for item in critical:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print("Runtime check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
