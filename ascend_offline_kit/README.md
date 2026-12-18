# 昇腾 910B4 离线 decode 算子剖析交付包

> 版本：2026-12-18。锁定 vLLM-Ascend `v0.9.1`（CANN 8.2.RC1，目标主机 HDK 25.0.RC1）。  
> 当前状态：**离线构建/部署工具包**。arm64 运行时镜像已在本机 Docker Desktop 上组装并做文件/版本检查；尚未在目标 NPU 上执行。镜像 tar 不提交到本仓库。  
> 面向目标：华为昇腾 910B4（Atlas A2）、8 × 32 GB 显存、decode 阶段算子级时延测量。

## 1. 先给结论

可行，但不建议把“完整 30B 模型 + 服务框架 + 算子剖析 + 8 卡环境”塞成一个不可变的巨型镜像后再在受限内网里调试。推荐拆成三个可独立更新的部分：

1. **运行时镜像**：官方 vLLM-Ascend v0.9.1 镜像（自带 CANN 8.2.RC1、PyTorch、torch_npu、msprof、Ascend PyTorch Profiler、vLLM-Ascend）加本包的少量剖析脚本。arm64 官方镜像压缩层约 5.1 GB。
2. **模型目录**：固定 revision 的 Qwen3-30B-A3B BF16，共约 57 GiB / 61.1 GB。单独以 tar 传入，以只读方式挂载。
3. **目标侧工作目录**：`/workspace/{profiles,reports,logs}`，放原始 profile、解析结果和日志，不用重建镜像。

这比“单镜像内嵌 57 GiB 权重”更适合受限内网。需要严格单文件时，本包也提供可选 `inline-model` 构建路径。

四个硬限制：

- **主机驱动不能放进镜像。** 镜像只带 CANN 用户态；目标机的 Ascend HDK（driver + firmware）必须已经装好且版本配套。容器通过设备节点和 `/usr/local/Ascend/driver` 等挂载使用主机驱动。
- **架构必须一致。** 默认锁为 `linux/arm64`。昇腾 A2 服务器常见的是 ARM64，但必须先看 `uname -m`；x86_64 目标必须改 `TARGET_PLATFORM=linux/amd64` 并重新构建。
- **Docker 权限是另一个门槛。** 安全策略禁止 Docker 或 host device 挂载时，镜像本身解决不了；需要管理员允许 Docker 运行，或改用内部允许的容器运行时。
- **算子标定不是“跑一次 vLLM profile”。** 服务级 profile 给你“实际执行了哪些 kernel、对应的 shape 和 device 时间”，但一次普通请求同时包含 prefill、decode、调度和通信。任务书要求的 77 个配置点需要固定 shape 的 runner、预热、重复和 split 标记。

## 2. 两个目标不要混在一起

| 目标 | 需要什么 | 全量 30B checkpoint？ | 建议 |
|---|---|---|---|
| **E2 算子时延标定**（任务书第 5 节的约 77 点） | 单设备；真实单层 shape；BF16；Qwen3-30B-A3B 的单层张量形状；可逐点调用的 kernel/fusion；每点重复计时 | **不需要**。随机权重和合法 KV/路由元数据即可 | 单独构造 shape harness；本镜像只提供运行时和剖析/解析工具 |
| **真实 serving 的算子发现/对照** | 完整模型；官方 v0.9.1 教程要求 Atlas A2 64 GB 卡 TP≥2、32 GB 卡 TP≥4；vLLM 服务、实际调度器 | 需要 | 用本镜像和模型，先做一次真实 decode 请求的 profile |

本包先把第二条路打通，同时提供与第一条路衔接的现场检查、kernel shape 提取和汇总。**不要把服务级 profile 的混合 prefill+decode 均值直接填进 77 点实测表**；它没有按 `B_A`、KV 长度或 expert histogram 扫描，也没有任务书要求的原始重复观测。

对你现有的任务书，第一轮仍然只需要 1 个 device。8 卡服务器不意味着第一轮要开 8 卡；TP8 会改变每个 rank 的 local shape，反而不能直接填 TP1 的表。完整 30B BF16 权重在单张 32 GB 卡上放不下；v0.9.1 官方 Qwen3-30B-A3B 教程要求 Atlas A2 **32 GB 卡至少 TP4**（64 GB 卡至少 TP2）。这台 8 × 32 GB 机器上，完整模型从 4 卡开始验证。

## 3. 本次锁定的软件合同

| 层 | 版本 / 约束 | 说明 |
|---|---|---|
| 镜像 | `quay.io/ascend/vllm-ascend:v0.9.1`（A2/910B 变体） | 多架构索引 `sha256:8dcae11310b736ce0e83508a141a60be606606e6aced990efd431a8199a0a56b` |
| 镜像内 CANN 用户态 | 8.2.RC1 | 基于官方 v0.9.1 Dockerfile 的 base tag 核实；华为兼容性表支持 HDK 25.0.RC1 |
| vLLM / vLLM-Ascend | 0.9.1 / 0.9.1 | 官方稳定版 |
| Python / PyTorch / torch_npu | 3.11.13 / 2.5.1 / 2.5.1.post1 | 已在拉取的 arm64 镜像中核实；vLLM 包元数据为 `0.9.1+empty` |
| 主机 HDK | **25.0.RC1**（A2） | 目标服务器的 `npu-smi 25.0.rc1` 对应此系列；若实际是不同 HDK 系列，需重新核对 |
| 平台 | `linux/arm64`（默认） | 目标若为 `x86_64` 需改为 `linux/amd64` |
| 模型 | `Qwen/Qwen3-30B-A3B`，revision `8143878278a202cc0ff9ef1bbe00b2abb1adf86d` | BF16，Apache-2.0，16 个 safetensors 分片 |
| 模型分片总字节 | 61,066,575,648 | 约 56.87 GiB；完整仓库存储约 61,084,188,021 B |
| Ascend 镜像架构摘要 | arm64 `sha256:00aab714…efba7a`；amd64 `sha256:c99d8f02…ef49b` | 详见 `VERSIONS.md` |

为什么用较旧的 v0.9.1：目标服务器的 `npu-smi` 是 25.0.rc1。当前最新 **v0.30.0.post2** 的官方验证主机 HDK 是 **26.2.RC1**，镜像内 CANN 是 9.2.1；在这台机器上不能把新版本锁当成可用组合。v0.9.1 的镜像自带 CANN 8.2.RC1，华为 CANN 8.2.RC1 兼容性文档列出 HDK 25.0.RC1；它的官方 Qwen3-30B-A3B 教程还明确支持 32GB A2 卡使用 TP4。代价是软件栈较旧，缺少较新 vLLM-Ascend 的 EP/编译图等特性，并且服务剖析入口使用环境变量 `VLLM_TORCH_PROFILER_DIR` 而不是较新的 `--profiler-config`。

若以后能把主机 HDK 升级到 26.2.RC1，可以改用 v0.30.0.post2 那套版本锁；不要在同一环境中混用两个版本的 CANN/torch_npu/vLLM。

Qwen3-30B-A3B BF16 在本仓库锁定的 v0.9.1 教程中的硬件要求（Atlas A2）：64 GB 卡至少 TP2，32 GB 卡至少 TP4；32 GB 卡不要尝试 TP1 或 TP2 的完整 BF16 推理。

## 4. 目录

```text
ascend_offline_kit/
├── README.md                         # 本文件
├── TARGET_README.md                  # 目标机精简操作单
├── VERSIONS.md                       # 锁定版本、摘要和来源
├── versions.env                      # 实际被脚本读取的版本锁
├── model_manifest.json               # 模型的 revision、分片大小与 SHA-256
├── scripts/
│   ├── 00_inspect_target.sh          # 目标主机只读体检
│   ├── 01_fetch_model.sh             # 联网构建机下载并校验模型
│   ├── 02_build_image.sh             # runtime / inline-model 构建
│   ├── 03_export_bundle.sh           # docker save + 模型 tar + 校验和
│   ├── 10_load_target.sh             # 目标机校验、docker load、解包模型
│   ├── 11_start_container.sh         # 创建容器
│   ├── 12_verify_container.sh        # 运行时体检 + 小张量 NPU 测试
│   ├── 13_start_server.sh            # 启动 vLLM（带 profiler 端点）
│   ├── 14_capture_profile.sh         # 一次混合 prefill/decode 采样
│   ├── 15_analyze_profile.sh         # 官方 analyse + 汇总 CSV
│   ├── verify_model.py               # 分片 SHA-256 校验
│   └── _common.sh
├── container/                        # 镜像内文件和 Dockerfile.runtime
├── docker/Dockerfile.model           # 可选内嵌模型层
├── tests/                            # 不依赖 NPU/Docker 的静态自测
└── models/                           # 构建机下载目录（默认不提交权重）
```

脚本都用 `bash scripts/...` 调用，避免文件被传输后丢失可执行位。

## 5. 第一步：在目标机上体检

在目标 910B 上运行，只读、不启动容器：

```bash
bash scripts/00_inspect_target.sh | tee target-inspection.txt
```

至少核对并记录：

- `uname -m` 与目标架构；
- `npu-smi info` 的卡型号、单卡显存、Health、是否已有其他进程；
- `/usr/local/Ascend/driver/version.info`（或驱动包提供的版本信息）和固件版本；
- Docker CLI、daemon、`DockerRootDir` 剩余空间、当前用户是否在 docker 组；
- `/dev/davinci[0-7]`、`/dev/davinci_manager`、`/dev/devmm_svm`、`/dev/hisi_hdc`；
- `/usr/local/Ascend/driver` 是否存在，`npu-smi` 的位置；
- 目标盘可用空间（建议至少 200 GB，见第 10 节）。

**在没有这份输出之前，不应锁定最终镜像版本或开始传输 60 GB 权重。**

## 6. 第二步：在联网构建机上准备产物

准备一台允许联网、装有 Docker 和 buildx 的机器。Linux 或 Windows Docker Desktop 都可以；构建过程不需要昇腾卡。镜像只使用 `COPY` 组装，因此可以在 x86_64 Docker Desktop 上用 `--platform linux/arm64` 构建目标镜像；这种跨架构构建只负责生成镜像，真正的 NPU 运行仍必须在目标机上验证。本包不附带已构建的 image tar，下面的命令在构建机上生成。

Windows/Git Bash 提示：模型下载脚本可以在 Git Bash 里运行；如果自带的 `python3` 是 Microsoft Store 的占位命令，请使用 `PYTHON_BIN=python`，并把 `MODEL_ROOT` 指到空间足够的数据盘（Git Bash 路径例如 `/e/models`）。Docker Desktop 的 buildx 必须能访问基础镜像；在受限网络下可先手工 `docker pull --platform linux/arm64` 成功再构建。

```bash
# 1) 下载模型并校验 16 个分片（需要联网，约 57 GiB；会读一遍 57 GiB 做 SHA-256）
bash scripts/01_fetch_model.sh

# 2) 构建运行时镜像（推荐；只复制本包的小型脚本，不执行 pip/git/apt）
bash scripts/02_build_image.sh runtime

# 3) 生成离线目录：Docker image tar.gz + 模型 tar + 脚本 + SHA256SUMS
bash scripts/03_export_bundle.sh runtime
```

产物默认在 `dist/vllm-ascend-v0.9.1-arm64-runtime/`。把它整体传到离线环境。

**可选：单镜像内嵌权重（应对“必须一个镜像文件”的约束）**

```bash
bash scripts/02_build_image.sh inline-model
bash scripts/03_export_bundle.sh inline-model
```

`inline-model` 会把约 57 GiB 权重作为 Docker 层，镜像会非常巨大；层构建和 `docker load` 都需要额外磁盘和较长时间。后续只改剖析脚本时，也要重新传输大镜像；不推荐作为日常迭代方式。它的好处是目标机不需要额外解包模型。

## 7. 第三步：在离线目标机上加载

把整个 bundle 目录传入目标机后：

```bash
bash scripts/10_load_target.sh
```

默认行为：

1. 校验 `SHA256SUMS`（会完整读一遍 image/model 归档，耗时但推荐；确认可信且急需时可用 `VERIFY=0` 跳过）；
2. `docker load` 运行时镜像；
3. 把模型 tar 解到 bundle 下的 `unpacked/models/Qwen3-30B-A3B/`；
4. 核对镜像架构和导出的 image id。

如果模型要放在另一块盘，可在整个过程中统一导出 `MODEL_ROOT`，例如：

```bash
export MODEL_ROOT=/data/models
bash scripts/10_load_target.sh
NPU_DEVICES=0,1,2,3 bash scripts/11_start_container.sh
```

`MODEL_ROOT` 必须对加载和启动两步都可见，否则启动脚本会到默认位置找模型。

创建容器并验证运行时：

```bash
# 完整 Qwen3-30B-A3B BF16 在 32 GB A2 卡上官方要求 TP>=4；这里示例用 4 张
NPU_DEVICES=0,1,2,3 bash scripts/11_start_container.sh

bash scripts/12_verify_container.sh
```

`12_verify_container.sh` 会检查 torch、torch_npu、vllm、vllm_ascend 导入、可见 NPU 数、msprof 路径，并在 `npu:0` 上做一次小张量分配/同步。报告默认保存在 bundle 的 `work/reports/env_check.json`。

如果你只做任务书第一轮的单层 shape 标定，后续应在 **单卡** 容器内跑自己的 harness；单卡拉起方式为：

```bash
NPU_DEVICES=0 bash scripts/11_start_container.sh
```

此时不要用默认 TP4 的完整模型启动命令；完整模型需要至少 4 张 32 GB 卡。

## 8. 第四步：真实 serving profile（用于发现 kernel/fusion）

这条路径用于确认真实 vLLM-Ascend 路径下到底调用了哪些设备 kernel、哪些 fused kernel，以及它们的 `Input Shapes`、持续时间。它不是 77 点标定。

```bash
# 在容器可见 4 张 32 GB 卡的前提下启动 vLLM；默认 TP_SIZE=4
bash scripts/13_start_server.sh

# 另开终端等待模型加载完成
docker exec ascend-vllm tail -f /workspace/logs/vllm.log

# 启动后，host 上可直接访问 127.0.0.1:8000
docker exec ascend-vllm bash -lc 'source /opt/ascend-kit/env.sh; curl -s http://127.0.0.1:8000/v1/models'

# 发一次请求，同时 /start_profile ... /stop_profile
bash scripts/14_capture_profile.sh

# 官方数据解析 + 本包的 kernel 汇总
bash scripts/15_analyze_profile.sh
```

需要改 TP 或上下文长度时，通过环境变量传给启动脚本：

```bash
NPU_DEVICES=0,1,2,3 bash scripts/11_start_container.sh
TP_SIZE=4 MAX_MODEL_LEN=32768 bash scripts/13_start_server.sh
```

如果自定义 `PROFILE_DIR`，启动和解析两步必须传同一个值。

当前 v0.9.1 路线下，`start_vllm.sh` 默认使用 `TP_SIZE=4`、`MAX_MODEL_LEN=32768`、`MAX_NUM_SEQS=16`、`SERVED_MODEL_NAME=qwen3`、`MODEL_PATH=/models/Qwen3-30B-A3B`、`VLLM_USE_V1=1`、`PYTORCH_NPU_ALLOC_CONF=max_split_size_mb:256`、bfloat16、关闭 prefix caching，并通过 `VLLM_TORCH_PROFILER_DIR` 启用 `/start_profile` 和 `/stop_profile`（不是新版本的 `--profiler-config`）。这个版本不使用 EP/编译图参数；仍然把额外参数追加给脚本，并冻结完整命令与框架版本。

也可以用 `docker exec -it ascend-vllm bash` 进容器，手动执行 `/opt/ascend-kit/bin/start_vllm.sh`。容器内已安装 `msprof`（若上报缺失会在 `env_check` 中警告）；本包真正依赖的是 CANN 镜像内置的 Ascend PyTorch Profiler（torch_npu profiler），不依赖额外 pip 安装的 `msserviceprofiler`。

### 采集结果是什么

`15_analyze_profile.sh` 完成后：

- 原始数据：`work/profiles/*_ascend_pt/`（重启/多次采集会生成多个目录）；
- 官方解析：每个目录下的 `ASCEND_PROFILER_OUTPUT/`，含 `kernel_details.csv`、`op_statistic.csv`、`operator_details.csv`、`trace_view.json` 等（以实际版本为准）；
- 本包汇总：`work/reports/profile-summary/`
  - `kernel_summary_by_name.csv`
  - `kernel_summary_by_name_shape.csv`
  - `op_statistic_rows.csv`
  - `summary.md` / `summary.json`

汇总中的时间单位是微秒（us），来自设备 kernel 的执行 duration，不是 host 提交时间，也不是完整逻辑算子的端到端成本。`summary` 按来源文件分别统计，**不会把多卡 rank 的耗时自动相加**。

### 为什么这不等于 decode 算子时延标定

- `14_capture_profile.sh` 发送的是一次完整请求，profile 中含 prefill、decode、调度与潜在其他工作；它不是严格的 decode 窗口。
- 服务级采样线程会和推理线程争用 CPU；[当前官方服务剖析指南](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/performance_and_debug/service_profiling_guide.html)提示采集期间端到端性能可能下降超过 10%。这一具体数值来自 latest 文档，但采集有开销是通用测量原则。所以 profiling 结果只用于**识别 kernel、shape、融合边界和异常**，不能替代独立、无采样干扰的计时协议。
- 任务书的 77 点需要固定 `B_A`、KV 长度列表、expert histogram、dtype/layout、TP、cache、eager/graph、计时边界和 split。真实 serving 的 scheduler 不会按这 77 个点给你可控输入；混长、路由和 batch 都是框架决定的。
- 服务级 trace 的 kernel 名称可能是融合组或框架特定调用，不能直接用某个 kernel 的均值替代任务书中声明的成本项。

因此，正确的衔接方式是：用这里的 trace 找到**真实 kernel 入口、输入输出布局、融合边界**；然后写 shape-controlled harness，按任务书逐点执行并对每个点使用无采样的重复计时（或只在代表点用 profiler 核实）。不要重新发明一套 kernel，也不要为了让数字好看而降低 dtype 或改 shape。

## 9. 常用容器内命令

```bash
docker exec -it ascend-vllm bash

# 每次手动命令前加载环境；start_vllm.sh 已自动加载
source /opt/ascend-kit/env.sh

# 可用参数/版本
vllm --version
python3 /opt/ascend-kit/bin/env_check.py --tensor-smoke

# 查看 CANN/torch_npu 安装
ls /usr/local/Ascend
python3 -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.device_count())'

# 查看 msprof
which msprof
msprof --help | head

# 查看 profiler 输出
ls /workspace/profiles
```

停止服务可执行 `docker exec ascend-vllm pkill -f 'vllm serve'`（会结束该容器内 vLLM 进程）；停止并删除容器则用 `docker rm -f ascend-vllm`。删除前确认容器名和正在运行的实验，避免误删其他容器。

## 10. 传输和磁盘预算

以默认 runtime flavor 为例：

- 官方镜像 arm64 压缩层约 **5.06 GB**；本地加载后约 **21.6 GB**（取决于 Docker 镜像存储格式和层共享）；构建后的镜像只多出很小的脚本层；
- Qwen3-30B-A3B 权重约 **61.1 GB**（56.87 GiB）；
- bundle 中的 image tar.gz + 模型未压缩 tar，约 **70 GB 以上**；
- 目标机还要同时容纳 Docker 已加载的镜像层、解包后的模型、Docker 临时文件。

建议：

- 构建机预留 **250 GB+** 可用空间（权重、镜像缓存、导出产物）；
- 目标机预留 **200 GB+** 可用空间；如果模型、镜像和 bundle 在同一文件系统，建议更多；
- 优先把模型放到独立数据盘（`MODEL_ROOT=/data/models`）；
- 传输前核对 `SHA256SUMS`；跨安全域传输时按单位规定使用介质/网关；
- 如果单个文件有大小限制，可对 image tar.gz 或模型 tar 做分卷（例如 `split -b 4G`），在目标机按序拼接后再做 `sha256sum -c`；不要在未校验的情况下加载拼接文件。

如果内网只允许通过内部 registry 分发，也可在联网侧把镜像推送到内部 registry，再在目标机拉取；模型仍建议作为只读数据卷单独管理。本包默认的 `docker load` 是不依赖 registry 的路径。

## 11. 安全边界

本包的容器启动脚本默认：

- 不添加 `--privileged`；
- 只挂载运行需要的设备节点和主机驱动路径；
- 使用 `--net=host` 以兼容 Ascend 多卡通信，但 vLLM 只监听 `127.0.0.1:8000`；从外部访问时请走 `ssh -L 8000:127.0.0.1:8000 user@server`，不要把推理端口直接暴露到不可信网络；
- 不把主机 CANN toolkit 目录挂进容器，避免两套用户态库互相覆盖；
- 容器默认以 root 运行（官方基础镜像的方式），写到绑定挂载目录的 trace/报告会归 root 所有。若你的组织禁止以 root 运行容器，需要另行设计用户映射并在目标机上验证所有设备/驱动的访问；
- 如果安全策略禁止 Docker daemon 或设备挂载，需要管理员书面许可或改用组织允许的容器方案；本包不会绕过这些限制。

不要把主机驱动目录挂载为不必要的可写范围；本包为兼容官方说明默认沿用可写挂载。若你的环境已验证只读挂载可行，可把 `-v /usr/local/Ascend/driver:/usr/local/Ascend/driver` 改成 `:ro` 并记录配置。

## 12. SGLang 怎么办

本包只安装 **vLLM-Ascend**，没有把 SGLang 和 vLLM 装进同一环境。两者都拥有自己的 torch_npu/CANN/扩展版本要求；合装会让锁定版本、故障定位和镜像尺寸都更复杂。

如果实验目标服务栈确定是 SGLang，应按目标机 HDK 选择 SGLang Ascend 官方镜像/发行版，单独做同样的离线 tar 化，并单独记录版本。它可以复用本包的模型 tar、检查清单和离线传输流程，但应该有自己的镜像和验证记录，不能把本镜像里的 vLLM 结果当作 SGLang 的结果。

## 13. 常见失败定位

| 现象 | 先检查 |
|---|---|
| `docker load` 失败/`invalid tar header` | 归档在传输中损坏、目标架构不对、磁盘不足；先核对 `SHA256SUMS` 与 `uname -m` |
| `npu-smi` 缺失 | 未挂载 `/usr/local/bin/npu-smi` 或主机工具位置不同；先在目标机 `command -v npu-smi` |
| `import torch_npu`/vLLM 报 `libatb.so`、`libascendcl.so` | HDK 与 CANN 不配套、驱动挂载不完整，或没有 `source /opt/ascend-kit/env.sh`；先对比主机 HDK 与第 3 节 |
| `torch.npu.device_count()` 为 0 | 设备节点未挂载、`ASCEND_RT_VISIBLE_DEVICES` 与实际设备不匹配、容器用户权限不足 |
| vLLM 启动 OOM | 完整 BF16 模型在 32 GB A2 上需要至少 TP4；按 4 张 32 GB 卡调整 `NPU_DEVICES`/`TP_SIZE`，或先只用单层 shape harness |
| `/start_profile` 返回 404 | v0.9.1 服务启动时没有 `VLLM_TORCH_PROFILER_DIR`；用本包的 `start_vllm.sh` 启动 |
| `docker load` 报 `operation not permitted` | 用户不在 docker 组、daemon 受策略限制，或安全配置禁止相关挂载 |
| profile 汇总找不到文件 | 还没运行 `15_analyze_profile.sh` 的官方 `analyse`，或输入路径不对；先看 `work/profiles/*_ascend_pt/` |
| 采集时 end-to-end 吞吐明显下降 | profiling 插桩开销；不要把这一轮的服务吞吐当作性能数字 |

## 14. 还需要补的实验代码

本包**不包含**任务书要求的 77 点 shape harness，因为它必须基于“目标栈实际调用的 kernel 入口和融合边界”来写，不能凭空猜 PyTorch 调用。建议下一阶段按以下顺序补：

1. 用真实服务的 profile 确定每个目标项对应的 kernel/fusion 名称、输入输出 layout、stride、workspace 和 dtype；
2. 为 A 侧 Attention/projection、F 侧 grouped up/gate/down 分别写 `torch_npu` 单点调用 harness，输入用真实 shape + 随机权重/合法 metadata；
3. 先选 10–20 点验证可调用、数值参考、fallback、容量和计时边界；
4. 再按任务书冻结的 calibration/held-out 清单做无采样的重复计时、raw CSV 和版本 manifest；
5. 用本镜像只做版本固定和算子身份核对，正式计时时关闭 profiler endpoint/采集。

在完成这些之前，本包能交付的是：一个可离线加载的 vLLM-Ascend 运行时、固定的 Qwen3-30B-A3B 权重、可用的 torch_npu/Ascend profiler 数据采集与解析入口，以及一条可审计的离线部署流程；**不是**一组已经拟合完成的 77 点校准数据。

## 15. 本包已做的静态自测

在任意装了 Python 3.10+ 的机器上可以运行（不需要 Docker 或 NPU）：

```bash
python3 -m unittest discover -s tests -v
```

测试覆盖：profile CSV 汇总器、模型分片清单字节一致性/校验逻辑、`start_profile → 请求 → stop_profile` 的 HTTP 顺序。它**不能**证明 Ascend/CANN 运行时、driver 挂载或真实 vLLM 推理已经工作；后者必须在目标 910B 上由 `12_verify_container.sh` 和第一次 profile 验证。

## 16. 参考资料

- vLLM-Ascend v0.9.1 源码与标签：<https://github.com/vllm-project/vllm-ascend/tree/v0.9.1>
- vLLM-Ascend v0.9.1 Dockerfile（CANN 8.2.RC1）：<https://github.com/vllm-project/vllm-ascend/blob/v0.9.1/Dockerfile>
- vLLM-Ascend v0.9.1 Qwen3-30B-A3B 多 NPU 教程（Atlas A2 32 GB 要求 TP≥4）：<https://github.com/vllm-project/vllm-ascend/blob/v0.9.1/docs/source/tutorials/multi_npu_qwen3_moe.md>
- vLLM-Ascend v0.9.1 Ascend 剖析入口（`VLLM_TORCH_PROFILER_DIR`）：<https://github.com/vllm-project/vllm-ascend/blob/v0.9.1/vllm_ascend/worker/worker_v1.py>
- CANN 8.2.RC1 版本兼容性（含 Ascend HDK 25.0.RC1）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/82RC1/releasenote/releasenote_0000.html>
- vLLM-Ascend latest 服务性能剖析指南（一般性 profiler 开销提醒，含 >10% 数值）：<https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/performance_and_debug/service_profiling_guide.html>
- vLLM-Ascend FAQ（离线 `docker save` / `docker load`、Docker 镜像仓库、镜像支持设备）：<https://docs.vllm.ai/projects/ascend/en/v0.22.1rc/faqs.html>
- 官方镜像 tag：<https://quay.io/repository/ascend/vllm-ascend?tab=tags>
- Qwen3-30B-A3B ModelScope 页面：<https://modelscope.cn/models/Qwen/Qwen3-30B-A3B>
- Ascend PyTorch Profiler 字段说明（`kernel_details.csv`、`op_summary_*.csv`）：<https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/910/devaids/Profiling/atlasprofiling_16_0067.html>
