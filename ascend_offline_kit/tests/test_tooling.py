#!/usr/bin/env python3
"""Host-side tests for the parts of the kit that do not require an NPU.

Run with:  python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]


def run_tool(relative: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(KIT / relative), *args],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


class SummaryTests(unittest.TestCase):
    def test_kernel_and_statistic_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "profiles" / "worker_0_ascend_pt" / "ASCEND_PROFILER_OUTPUT"
            root.mkdir(parents=True)
            (root / "kernel_details.csv").write_text(
                "Task ID,Name,Type,Duration(us),Input Shapes\n"
                "1,MatMul,aclnnMatmul,10.0,\"[[16, 2048], [2048, 5120]]\"\n"
                "2,MatMul,aclnnMatmul,30.0,\"[[16, 2048], [2048, 5120]]\"\n"
                "3,Add,aclnnAdd,5.0,\"[[16, 5120], [16, 5120]]\"\n"
                "4,Bad,aclnnBad,N/A,\"[[1]]\"\n",
                encoding="utf-8",
            )
            (root / "op_statistic.csv").write_text(
                "OP Type,Core Type,Count,Total Time(us),Avg Time(us)\n"
                "MatMul,AI_CORE,2,40.0,20.0\n"
                "Add,AI_VECTOR,1,5.0,5.0\n",
                encoding="utf-8",
            )
            out = Path(temp) / "out"
            result = run_tool(
                "container/bin/summarize_profile.py",
                "--input", str(root.parent.parent),
                "--output", str(out),
            )
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            for name in (
                "summary.md",
                "summary.json",
                "kernel_summary_by_name.csv",
                "kernel_summary_by_name_shape.csv",
                "op_statistic_rows.csv",
            ):
                self.assertTrue((out / name).is_file(), name)
            payload = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(payload["by_name"]), 2)
            matmul = next(row for row in payload["by_name"] if row["name"] == "MatMul")
            self.assertEqual(matmul["event_count"], 2)
            self.assertEqual(matmul["sum_us"], 40.0)
            self.assertEqual(matmul["mean_us"], 20.0)
            self.assertEqual(matmul["p90_us"], 28.0)
            self.assertEqual(matmul["shape_variants"], 1)
            self.assertEqual(len(payload["by_name_shape"]), 2)
            add = next(row for row in payload["op_statistic"] if row["op_type"] == "Add")
            self.assertEqual(add["count"], 1)
            self.assertEqual(add["total_us"], 5.0)
            markdown = (out / "summary.md").read_text(encoding="utf-8")
            self.assertIn("MatMul", markdown)
            self.assertIn("decode-only", markdown)
            self.assertIn("prefill", markdown)
            self.assertIn("not a\n> complete logical-operator cost", markdown)


class LockAndScriptTests(unittest.TestCase):
    def test_legacy_lock_and_profiler_interface(self) -> None:
        lock: dict[str, str] = {}
        for line in (KIT / "versions.env").read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            lock[key] = value
        self.assertEqual(lock["BASE_TAG"], "v0.9.1")
        self.assertEqual(lock["CANN_VERSION"], "8.2.RC1")
        self.assertEqual(lock["HDK_REQUIRED"], "25.0.RC1")
        self.assertEqual(lock["VLLM_ASCEND_VERSION"], "0.9.1")
        self.assertEqual(len(lock["BASE_INDEX_DIGEST"]), len("sha256:") + 64)

        start = (KIT / "container" / "bin" / "start_vllm.sh").read_text(encoding="utf-8")
        active = "\n".join(
            line for line in start.splitlines() if not line.lstrip().startswith("#")
        )
        self.assertIn("VLLM_TORCH_PROFILER_DIR", active)
        self.assertNotIn("--profiler-config", active)
        self.assertIn('TP_SIZE="${TP_SIZE:-4}"', active)
        self.assertIn("VLLM_USE_V1=1", active)

        container = (KIT / "scripts" / "11_start_container.sh").read_text(encoding="utf-8")
        self.assertIn("max_split_size_mb:256", container)


class ModelVerificationTests(unittest.TestCase):
    def test_manifest_sum_and_shard_hash(self) -> None:
        actual_manifest = json.loads((KIT / "model_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(
            sum(item["size"] for item in actual_manifest["weight_shards"]),
            actual_manifest["weight_shards_total_bytes"],
        )
        self.assertEqual(len(actual_manifest["weight_shards"]), 16)
        self.assertEqual(actual_manifest["revision"], "8143878278a202cc0ff9ef1bbe00b2abb1adf86d")

        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            model_dir = temp_path / "model"
            model_dir.mkdir()
            required = ["config.json", "generation_config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json"]
            for name in required:
                (model_dir / name).write_text("{}", encoding="utf-8")
            shards = []
            for index in range(16):
                name = f"model-{index+1:05d}-of-00016.safetensors"
                content = f"shard-{index}".encode()
                (model_dir / name).write_bytes(content)
                shards.append({"name": name, "size": len(content), "sha256": hashlib.sha256(content).hexdigest()})
            manifest = {
                "model_id": "test/model",
                "revision": "test-revision",
                "required_data_files": required,
                "weight_shards": shards,
                "weight_shards_total_bytes": sum(item["size"] for item in shards),
            }
            manifest_path = temp_path / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            result = run_tool("scripts/verify_model.py", "--model-dir", str(model_dir), "--manifest", str(manifest_path))
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            self.assertIn("Verification passed", result.stdout)

            (model_dir / shards[0]["name"]).write_bytes(b"corrupt")
            result = run_tool("scripts/verify_model.py", "--model-dir", str(model_dir), "--manifest", str(manifest_path))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("SHA-256 mismatch", result.stderr)

            (model_dir / shards[0]["name"]).write_bytes(b"too-short")
            result = run_tool("scripts/verify_model.py", "--model-dir", str(model_dir), "--manifest", str(manifest_path))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("size mismatch", result.stderr)


class CaptureProtocolTests(unittest.TestCase):
    def test_start_request_stop_order(self) -> None:
        records: list[str] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def _send(self, payload: object) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                records.append("GET " + self.path)
                if self.path == "/v1/models":
                    self._send({"data": [{"id": "qwen3"}]})
                else:
                    self._send({})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                records.append("POST " + self.path)
                if self.path == "/v1/completions":
                    self._send({"choices": [{"text": "Paris"}], "usage": {"completion_tokens": 1}})
                else:
                    self._send({})

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            result = run_tool(
                "container/bin/capture_service_profile.py",
                "--base-url", f"http://127.0.0.1:{port}",
                "--max-tokens", "2",
                "--timeout", "10",
            )
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            self.assertEqual(
                records,
                ["GET /v1/models", "POST /start_profile", "POST /v1/completions", "POST /stop_profile"],
            )
            self.assertIn("not decode only", result.stdout)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
