# 目标机操作单（离线）

适用：已把整个 bundle 目录传到 Ascend 910B4（32 GB × 8）目标机，Docker 可用，主机驱动已安装。

版本锁：vLLM-Ascend **v0.9.1**，镜像内 CANN **8.2.RC1**，目标主机 HDK **25.0.RC1**（`npu-smi 25.0.rc1`）。这是为旧 HDK 保留的稳定组合，不要把它与最新版 v0.30 的镜像/CANN 9.2.1 混用。

## 0. 先体检（只读）

```bash
bash scripts/00_inspect_target.sh | tee target-inspection.txt
uname -m
npu-smi info
```

确认目标架构、卡数/显存、HDK 版本、Docker、磁盘和现有 NPU 占用。完整模型 BF16 在 Atlas A2 32 GB 卡上官方要求 TP≥4（64 GB 卡 TP≥2）。任务书第一轮单层 shape 标定仍然只用 1 个 device。

## 1. 加载

```bash
bash scripts/10_load_target.sh
```

- 默认完整校验归档 SHA-256；急于试跑可以 `VERIFY=0`。
- runtime flavor 会解包模型到 `unpacked/models/Qwen3-30B-A3B/`。
- 修改模型位置时，在两步中都导出同一个变量：

```bash
export MODEL_ROOT=/data/models
```

- inline-model flavor 的权重已经在镜像里，跳过解包。

## 2. 启动容器

```bash
# 完整 Qwen3-30B-A3B BF16：32 GB 卡至少 TP4，这里用 4 张
NPU_DEVICES=0,1,2,3 bash scripts/11_start_container.sh
bash scripts/12_verify_container.sh
```

`NPU_DEVICES` 必须显式指定；不要默认占卡。只做单层标定时用 `NPU_DEVICES=0`，并在自己的 harness 里跑，不要用完整模型的 TP1 启动。

## 3. 真实 serving profile（发现 kernel/fusion）

```bash
bash scripts/13_start_server.sh
# 等模型加载完成
docker exec ascend-vllm tail -f /workspace/logs/vllm.log
```

另一个终端：

```bash
docker exec ascend-vllm bash -lc 'source /opt/ascend-kit/env.sh; curl -s http://127.0.0.1:8000/v1/models'
bash scripts/14_capture_profile.sh
bash scripts/15_analyze_profile.sh
```

`14_capture_profile.sh` 发的是一次完整请求，profile 同时含 prefill 和 decode；只用于核对真实 kernel 和 shape，不是 77 点 decode 标定。采样本身会扰动服务性能，正式计时请关闭采集。

输出：

- 原始：`work/profiles/*_ascend_pt/`
- 官方解析：`ASCEND_PROFILER_OUTPUT/kernel_details.csv`、`op_statistic.csv`、`trace_view.json`
- 汇总：`work/reports/profile-summary/summary.md` 及 CSV

## 4. 调整参数

```bash
# 4 卡（32 GB）示例；若用 8 卡则显式指定 0..7
NPU_DEVICES=0,1,2,3 bash scripts/11_start_container.sh
TP_SIZE=4 MAX_MODEL_LEN=32768 bash scripts/13_start_server.sh

# 改端口或模型名（capture 要相应指定地址/模型名）
PORT=8001 SERVED_MODEL_NAME=qwen3 bash scripts/13_start_server.sh
bash scripts/14_capture_profile.sh --base-url http://127.0.0.1:8001 --model qwen3
```

`13_start_server.sh` 的可转发环境变量：`TP_SIZE`、`MAX_MODEL_LEN`、`MAX_NUM_SEQS`、`SERVED_MODEL_NAME`、`PORT`、`PROFILE_DIR`、`MODEL_PATH`。默认 `TP_SIZE=4`，启动脚本会设置 `VLLM_USE_V1=1` 和 `VLLM_TORCH_PROFILER_DIR`（v0.9.1 通过后者启用 `/start_profile` 和 `/stop_profile`），不强制使用 EP/编译图参数。额外命令行参数会原样追加给 `vllm serve`。`15_analyze_profile.sh` 会使用同名的 `PROFILE_DIR` 环境变量（默认 `/workspace/profiles`）。

## 5. 进入容器、停止和清理

```bash
docker exec -it ascend-vllm bash
# 容器内
source /opt/ascend-kit/env.sh
python3 /opt/ascend-kit/bin/env_check.py --tensor-smoke
```

```bash
docker exec ascend-vllm pkill -f 'vllm serve'   # 停止服务
docker rm -f ascend-vllm                        # 删除容器（确认名字和实验）
```

容器默认只用 `--net=host`，vLLM 监听 `127.0.0.1:8000`，需要远端访问时用 SSH 端口转发。脚本默认不使用 `--privileged`，只挂载所需设备/驱动；详细安全边界和完整说明见 `README.md`。
