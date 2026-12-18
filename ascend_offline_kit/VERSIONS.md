# Version lock

Locked on 2026-12-17 (Asia/Shanghai). Any change to this file changes the
software/hardware measurement contract; do not mix rows of different releases.

## Runtime image

| Item | Value |
|---|---|
| Repository | `quay.io/ascend/vllm-ascend` |
| Tag | `v0.30.0.post2` (Atlas A2 / 910B variant) |
| Multi-arch index digest | `sha256:8be1ea4d2f0774a003aae5925a9b7a41af53e8df630e3791214c6cd41c4ab838` |
| linux/arm64 manifest | `sha256:947ea1f45331b9a4a933f127ce21c97285d0d95b7c8e56c5abe66ce74fbcd766` |
| linux/amd64 manifest | `sha256:beb3723d017984d5f649edac35b96081c0b5d28824624481c42cb573078ff404` |
| Compressed base layers, arm64 | 8.22 GB (from registry manifest; informational) |
| Created by publisher | 2026-12-08T08:57:35Z |
| CANN in image (user-space) | 9.2.1 (`/usr/local/Ascend/cann-9.2.1` in image PATH) |
| vLLM | 0.30.0 |
| vLLM-Ascend | 0.30.0.post2 |
| Python (validated) | 3.12 |
| PyTorch / torch_npu (validated) | 2.10.0 / 2.10.0.post7 |
| Host HDK (validated for A2) | 26.2.RC1 |
| Local tags | `ascend-offline/vllm-ascend:0.30.0.post2`; optional `ascend-offline/vllm-ascend-model:0.30.0.post2` |

The official release note/installation page lists a complete compatibility set.
The host driver/firmware is **not** embedded in the image.

For an alternative release, pick a complete row from the vLLM-Ascend release
compatibility matrix, rebuild the image, and create a new lock and new
measurement identifiers. Archived v0.22.1rc1 also has a Qwen3-30B-A3B tutorial
and uses CANN 9.0.0, but it is not the contract of this bundle.

Sources (checked 2026-12-17):

- <https://docs.vllm.ai/projects/ascend/en/v0.30.0/getting_started/installation.html>
- <https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/Qwen3-30B-A3B.html>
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
| Official Atlas 800I A2 requirement | 64 GB, 2–4 cards |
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
