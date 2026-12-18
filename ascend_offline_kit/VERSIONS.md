# Version lock

Locked on 2026-12-18 (Asia/Shanghai). Any change to this file changes the
software/hardware measurement contract; do not mix rows of different releases.

## Runtime image

This lock targets the available internal host: Atlas A2 / Ascend 910B4,
8 × 32 GB, Ubuntu 22.04, host HDK 25.0.RC1 (`npu-smi 25.0.rc1`). The newer
vLLM-Ascend v0.30.0.post2 lock requires HDK 26.2.RC1 and CANN 9.2.1 and is
therefore **not** usable on this host without upgrading the driver/firmware.

Reported target facts used for this lock:

| Fact | Value |
|---|---|
| CPU architecture | `aarch64` |
| OS | Ubuntu 22.04 |
| NPU | 8 × Ascend 910B4, 32 GB per card, Health OK |
| `npu-smi` version | 25.0.rc1 |
| Host Docker | 29.1.3 |
| Target storage | `/data` reported sufficient |
| Driver detail | **not captured yet**; `/usr/local/Ascend/driver/version.info` and firmware version must be recorded before formal measurements |

The exact HDK name is inferred from `npu-smi 25.0.rc1`; confirm it with the
driver package's `version.info` or `npu-smi info` before freezing the
measurement manifest. The lock is ready for target validation, but has not
been executed on the target NPU yet.

| Item | Value |
|---|---|
| Repository | `quay.io/ascend/vllm-ascend` |
| Tag | `v0.9.1` (Atlas A2 / 910B variant, stable) |
| Multi-arch index digest | `sha256:8dcae11310b736ce0e83508a141a60be606606e6aced990efd431a8199a0a56b` |
| linux/arm64 manifest | `sha256:00aab714218edb81fcc077d4b6bab9c73b7a5af8c44c0f0264332f7b97efba7a` |
| linux/amd64 manifest | `sha256:c99d8f0209c6efddc5bc6db66f0c98d81125dbaf7fef71a96401d02aec1ef49b` |
| Compressed base layers, arm64 | 5.06 GB (from registry manifest; informational) |
| Created by publisher | 2025-09-03T11:44:03Z |
| Base image | `quay.io/ascend/cann:8.2.rc1-910b-ubuntu22.04-py3.11` |
| CANN in image (user-space) | 8.2.RC1 |
| vLLM | 0.9.1 (pip metadata `0.9.1+empty`, the normal device-empty build) |
| vLLM-Ascend | 0.9.1 |
| Python | 3.11.13 |
| PyTorch / torch_npu (verified in image) | 2.5.1 / 2.5.1.post1 |
| Host HDK supported by this CANN line | 25.0.RC1 (our target); Huawei's CANN 8.2.RC1 table also lists other HDKs |
| Local tags | `ascend-offline/vllm-ascend:0.9.1`; optional `ascend-offline/vllm-ascend-model:0.9.1` |

The host driver/firmware is **not** embedded in the image. The host's
`npu-smi`/driver version must remain compatible with CANN 8.2.RC1. This lock
cannot be combined with the v0.30 lock's CANN 9.2.1, torch_npu 2.10, or
vLLM 0.30 packages.

Local build verification (2026-12-18): the arm64 runtime image was assembled on
Windows Docker Desktop 29.10.2 (buildx 0.39.0, Linux amd64 engine) using the
base image above and inspected. Package metadata inside the image reported
Python 3.11.13, torch 2.5.1, torch-npu 2.5.1.post1, vLLM 0.9.1+empty and
vllm_ascend 0.9.1; CANN reported 8.2.RC1. This verifies assembly/import
metadata, not execution on an Ascend device.

The v0.9.1 Qwen3-30B-A3B tutorial requires tensor parallelism of at least 2 on
64 GB A2 cards and at least 4 on 32 GB A2 cards. For the 77-point first-round
operator calibration, use one device with the layer-shaped harness; the full
model is only needed later for serving validation.

Sources (checked 2026-12-18):

- <https://docs.vllm.ai/projects/ascend/en/latest/community/versioning_policy.html>
- <https://github.com/vllm-project/vllm-ascend/tree/v0.9.1>
- <https://github.com/vllm-project/vllm-ascend/blob/v0.9.1/Dockerfile>
- <https://github.com/vllm-project/vllm-ascend/blob/v0.9.1/docs/source/tutorials/multi_npu_qwen3_moe.md>
- <https://github.com/vllm-project/vllm-ascend/blob/v0.9.1/vllm_ascend/worker/worker_v1.py>
- <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/82RC1/releasenote/releasenote_0000.html>
- <https://quay.io/repository/ascend/vllm-ascend?tab=tags>

## Model

| Item | Value |
|---|---|
| Model | `Qwen/Qwen3-30B-A3B` |
| Source (ModelScope) | <https://modelscope.cn/models/Qwen/Qwen3-30B-A3B> |
| Revision (branch `master`) | `8143878278a202cc0ff9ef1bbe00b2abb1adf86d` |
| License | Apache-2.0 (ModelScope API metadata) |
| Precision | BF16 |
| Architecture field | `qwen3_moe` |
| Parameter count | 30,532,122,624 |
| Weight shards | 16 × safetensors |
| Weight-shard bytes | 61,066,575,648 |
| Full repository storage | 61,084,188,021 |
| Official v0.9.1 Atlas A2 requirement | 32 GB cards: TP≥4; 64 GB cards: TP≥2 |
| Pinned `config.json` (verified) | `Qwen3MoeForCausalLM`; 48 layers; hidden 2048; 32 query / 4 KV heads; 128 experts, top-8; max positions 40960 |

The per-shard sizes and SHA-256 values are in `model_manifest.json`.
`scripts/verify_model.py` verifies all 16 shards and the presence of required
metadata files. The metadata files themselves are fetched at the same pinned
revision; they do not carry separate per-file hashes in the manifest.

## What is not locked here

- Host firmware version; query it in `npu-smi info` and record it in the target manifest.
- Host kernel driver package build string; the `version.info` output is recorded by `00_inspect_target.sh`.
- Any SGLang version. SGLang is not installed in this image.
- Individual Ascend kernel binary build IDs. Discover them from the target trace and record the image digest; do not assume the image tag alone identifies a kernel binary.
- Calibration/harness code and the calibration split; these must be frozen separately when the 77-point runner is implemented.

## Reproducibility rules

1. Keep the image manifest digest, host HDK/driver/firmware, model revision, framework versions and full launch command with every dataset.
2. Do not combine timings collected under different entries of this lock in one calibration domain.
3. If you change the image/model/framework version, create a new dataset version even if the numeric shape table is unchanged.
