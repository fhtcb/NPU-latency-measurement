# NPU-latency-measurement

面向华为昇腾 910B4（Atlas A2，32 GB × 8）的离线 decode 阶段算子时延测量工具包。

当前版本锁定 **vLLM-Ascend v0.9.1**（镜像内 CANN 8.2.RC1，目标主机 HDK 25.0.RC1）。这个较旧的稳定组合是为目标服务器保留的：更新的 v0.30.0.post2 组合需要主机 HDK 26.2.RC1 和镜像内 CANN 9.2.1，不能直接混用。工具包提供：

- 基于官方 vLLM-Ascend 镜像的离线运行时构建；
- Qwen3-30B-A3B BF16 模型快照的版本锁与 SHA-256 校验；
- 目标机环境体检、Docker 镜像离线加载和最小权限容器启动；
- Ascend PyTorch Profiler 的服务级采集、官方解析与 kernel CSV 汇总脚本；
- 不依赖 NPU 或 Docker 的静态自测。

> 本仓库是构建与部署工具包，**不包含**已构建的镜像 tar、模型权重、主机 Ascend 驱动或完整的 77 点 shape-controlled 标定 harness。运行前请在目标机检查 HDK 兼容性。  
> 当前锁定的 arm64 运行时镜像已在一台 Windows Docker Desktop（x86_64）上完成跨架构组装和文件/版本检查，但尚未在目标 Ascend NPU 上执行。  
> 服务级 profile 采集的是一次完整请求，包含 prefill 和 decode；它适合识别真实 kernel、shape 和融合边界，不是 decode-only 标定结果。详细边界见工具包说明。

## 目录

```text
ascend_offline_kit/
├── README.md                  # 完整架构、步骤和限制
├── TARGET_README.md           # 目标机精简操作单
├── VERSIONS.md                # 版本锁、镜像摘要、模型 revision
├── versions.env               # 脚本读取的版本锁
├── model_manifest.json        # 模型分片大小与 SHA-256
├── scripts/                   # 体检、下载、构建、导出、加载、剖析脚本
├── container/                 # 容器内工具、Dockerfile.runtime
├── docker/Dockerfile.model    # 可选：单镜像内嵌模型层
├── tests/                     # 静态自测
└── models/                    # 构建机下载目录（大文件不提交）
```

完整说明：[ascend_offline_kit/README.md](ascend_offline_kit/README.md)  
目标机操作：[ascend_offline_kit/TARGET_README.md](ascend_offline_kit/TARGET_README.md)  
版本合同：[ascend_offline_kit/VERSIONS.md](ascend_offline_kit/VERSIONS.md)

## 快速开始

在目标 910B 上先做只读体检：

```bash
cd ascend_offline_kit
bash scripts/00_inspect_target.sh | tee target-inspection.txt
```

在联网且装有 Docker/buildx 的机器（Linux 或 Windows Docker Desktop 均可）上准备离线产物：

```bash
cd ascend_offline_kit
bash scripts/01_fetch_model.sh
bash scripts/02_build_image.sh runtime
bash scripts/03_export_bundle.sh runtime
```

Windows/Git Bash 下，模型下载脚本可使用 `PYTHON_BIN=python`，并把 `MODEL_ROOT` 指向有足够空间的数据盘（例如 `/e/models`）。在受限网络里如果 buildx 的自动拉取失败，可先手工完成 `docker pull --platform linux/arm64 quay.io/ascend/vllm-ascend:v0.9.1`。

在目标机上加载并启动：

```bash
cd ascend_offline_kit
bash scripts/10_load_target.sh
NPU_DEVICES=0,1,2,3 bash scripts/11_start_container.sh
bash scripts/12_verify_container.sh
```

如果只需要一个包含模型的镜像，可使用 `02_build_image.sh inline-model` 和 `03_export_bundle.sh inline-model`，代价是镜像体积和传输/加载时间显著增加。

## 版本与环境约束

- 镜像默认平台为 `linux/arm64`；目标为 `x86_64` 时需改成 `linux/amd64` 后重新构建。
- 镜像包含 CANN 用户态，但**不包含主机驱动**；目标机必须已安装匹配的 Ascend HDK。
- 当前锁定组合为 **HDK 25.0.RC1** + 镜像内 CANN **8.2.RC1** + vLLM **0.9.1** + vLLM-Ascend **0.9.1**。如果 HDK 版本不同，不要混用；应按主机重新选择完整发行版并重新验证。
- 模型为 `Qwen/Qwen3-30B-A3B` BF16，约 57 GiB；官方 v0.9.1 教程要求 Atlas A2 **32 GB 卡至少 TP4**（64 GB 卡至少 TP2）。第一轮单层 shape 标定只需要 1 个 device，且不需要加载完整 checkpoint。
- 目标机仍需允许 Docker 和设备挂载；脚本默认不使用 `--privileged`。

## 自测

```bash
python3 -m unittest discover -s ascend_offline_kit/tests -v
```

自测不需要 NPU 或 Docker；它验证 CSV 汇总、模型清单与校验逻辑，以及服务剖析的 HTTP 调用顺序。真实 Ascend/CANN 运行时仍必须在目标机上验证。

## 相关参考

- [vLLM-Ascend v0.9.1 源码与标签](https://github.com/vllm-project/vllm-ascend/tree/v0.9.1)
- [vLLM-Ascend v0.9.1 Qwen3-30B-A3B 多 NPU 教程](https://github.com/vllm-project/vllm-ascend/blob/v0.9.1/docs/source/tutorials/multi_npu_qwen3_moe.md)
- [vLLM-Ascend v0.9.1 Dockerfile（CANN 8.2.RC1）](https://github.com/vllm-project/vllm-ascend/blob/v0.9.1/Dockerfile)
- [CANN 8.2.RC1 版本兼容性](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/82RC1/releasenote/releasenote_0000.html)
- [vLLM-Ascend 服务性能剖析指南（一般性 profiler 开销提醒）](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/performance_and_debug/service_profiling_guide.html)
- [Qwen3-30B-A3B ModelScope](https://modelscope.cn/models/Qwen/Qwen3-30B-A3B)
