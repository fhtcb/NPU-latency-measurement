#!/usr/bin/env python3
"""Capture one Ascend PyTorch service profile with vLLM's profiler endpoints.

WARNING: this sends ONE complete request while profiling.  The resulting
trace includes prefill (and any scheduler/setup work) plus decode.  It is
therefore a kernel-identity/discovery trace, NOT a decode-only 77-point
calibration dataset.  Use the trace to see which kernels/shapes actually
execute; use a shape-controlled harness for timing points.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request


def request_json(url: str, payload: dict | None = None, timeout: float = 600.0) -> tuple[int, object]:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    if payload is None and url.endswith(("/start_profile", "/stop_profile")):
        request = urllib.request.Request(url, data=b"", headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
            try:
                parsed: object = json.loads(body) if body else None
            except json.JSONDecodeError:
                parsed = body
            return response.status, parsed
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} for {url}: {body[:2000]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach {url}: {exc.reason}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen3")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=900.0)
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    print("WARNING: this profile captures a full request (prefill + decode + scheduler), not decode only.")

    status, models = request_json(f"{base}/v1/models", timeout=30.0)
    print(f"GET /v1/models -> HTTP {status}")

    started = False
    try:
        status, body = request_json(f"{base}/start_profile", payload=None, timeout=60.0)
        started = True
        print(f"POST /start_profile -> HTTP {status}: {body}")
        time.sleep(0.2)

        status, completion = request_json(
            f"{base}/v1/completions",
            payload={
                "model": args.model,
                "prompt": args.prompt,
                "max_tokens": args.max_tokens,
                "temperature": 0.0,
            },
            timeout=args.timeout,
        )
        print(f"POST /v1/completions -> HTTP {status}")
        if isinstance(completion, dict):
            choices = completion.get("choices") or []
            text = choices[0].get("text") if choices else None
            usage = completion.get("usage")
            print(f"Generated text: {text!r}")
            print(f"Usage: {usage}")
        else:
            print(str(completion)[:1000])
    finally:
        if started:
            try:
                status, body = request_json(f"{base}/stop_profile", payload=None, timeout=120.0)
                print(f"POST /stop_profile -> HTTP {status}: {body}")
            except Exception as exc:  # noqa: BLE001
                print(f"WARNING: stop_profile failed: {exc}")

    print(
        "Profile stop requested. Raw data is under the profiler directory configured at server startup "
        "(in this v0.9.1 lock: VLLM_TORCH_PROFILER_DIR, default /workspace/profiles). "
        "It still contains prefill and decode work."
    )
    print("Next: python3 /opt/ascend-kit/bin/analyze_profiles.py --input /workspace/profiles")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
