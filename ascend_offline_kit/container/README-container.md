# Container-side profiling kit

This directory is part of the Ascend offline profiling kit. It runs on top of
the official `quay.io/ascend/vllm-ascend:v0.9.1` image (CANN 8.2.RC1). It
installs nothing and needs no network access.

## Layout

- `/opt/ascend-kit/env.sh` — source this before manual `torch_npu`/vLLM work.
- `/opt/ascend-kit/bin/start_vllm.sh` — starts `vllm serve` on 127.0.0.1 with
  Ascend PyTorch profiler endpoints enabled.
- `/opt/ascend-kit/bin/capture_service_profile.py` — sends one completion request
  while `/start_profile` ... `/stop_profile` are active. **The trace contains
  prefill and decode, so it is not a decode-only calibration dataset.**
- `/opt/ascend-kit/bin/analyze_profiles.py` — invokes official torch_npu analysis.
- `/opt/ascend-kit/bin/summarize_profile.py` — stdlib parser for
  `kernel_details.csv` / `op_summary*.csv` / `op_statistic.csv`.
- `/opt/ascend-kit/bin/env_check.py` — import/device/profiler availability check.

## Typical commands

```bash
source /opt/ascend-kit/env.sh
python3 /opt/ascend-kit/bin/env_check.py --tensor-smoke

TP_SIZE=4 MAX_MODEL_LEN=32768 /opt/ascend-kit/bin/start_vllm.sh
```

`start_vllm.sh` prints the full command. The server is started on 127.0.0.1
inside the container (the container normally uses host networking). This
image is vLLM-Ascend v0.9.1; it enables the `/start_profile` and
`/stop_profile` endpoints through the `VLLM_TORCH_PROFILER_DIR` environment
variable (set by `start_vllm.sh` to `/workspace/profiles`), not through the
newer `--profiler-config` flag.

After a profile is stopped, run:

```bash
python3 /opt/ascend-kit/bin/analyze_profiles.py --input /workspace/profiles
python3 /opt/ascend-kit/bin/summarize_profile.py \
  --input /workspace/profiles --output /workspace/reports/profile-summary
```

The summary is per source file and per kernel name / input-shape pair. It is
not a complete logical-operator cost and it is not decode-only unless the
capture itself was decode-only. Use it to discover the real kernel and fusion
boundaries, then measure the 77 shape points with a separate shape-controlled
harness and a no-profiler timing protocol.
