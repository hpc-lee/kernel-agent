# 修改建议：共享服务预检与 GPU 形态区分

> 状态：预检、GPU_FORM_FACTOR、GPU 型号→SM 自动匹配、知识库 SXM/PCIe 拆分
> 已实现。B300 的 compute capability 仍需用安装的 CUDA toolchain 现场验证。

## 0. 数据来源规则

- **NVIDIA 官方**：datasheet、产品页、CUDA Programming Guide、架构白皮书。
- **主流服务器厂商官方资料**：Dell、HPE、Lenovo、Supermicro 等销售 NVIDIA
  服务器的 OEM 官方 spec sheet / product guide / technical guide 也算准确来源。
- **不作为表格数值**：第三方爆料、媒体转述、聚合数据库（Wccftech、Geekbench
  泄露、fpsbench、flopper 等）。
- **不写推导值**：不从 CUDA 核数反推 SM 数，不按 1/64、1/32 推导 FP64，
  不把 FP4 sparse 的 AI TOPS 拆成 dense/sparse 的 TF32/FP16/FP8 表，不写 `~`
  估算值。
- **可以缺失**：没有官方/OEM 官方数据就不写，标注 `not published` 或省略。
- 每份文档末尾列 `## Source`，写明 NVIDIA 或 OEM 官方来源。

## 1. 背景

当前项目只支持共享编译服务（默认 :2011）和共享 GPU 服务（默认 :2002）。
优化目标是**单卡算子性能**，因此 SXM 和 PCIe 的性能差异会直接影响：

- prompt 中注入的 SM 数、HBM 带宽、功耗/频率；
- LLM 对瓶颈的判断和策略选择；
- 同一 kernel 在 SXM 与 PCIe 上的实际性能上限。

现有实现存在四个问题：

1. `run_kernel_agent.sh` 用 `${VAR:-默认值}` 配置服务地址，地址可能被环境变量覆盖，
   且没有连通性检查。
2. `src/config/config.py` 还支持 `COMPILE_SERVER_HOST/PORT`、`GPU_SERVER_HOST/PORT`
   的拼装方式，属于第二套服务发现路径。
3. 服务健康检查在 `run_optimization.py` 里，失败只 `return`，进程退出码仍是 0。
4. GPU 文档没有区分 SXM/PCIe；同一型号的两种形态混在一份文档里，prompt 可能
   让 LLM 用错带宽或 SM 数。

## 2. 目标行为

### 2.1 只保留共享服务

- 编译和 GPU 执行只走共享 HTTP 服务，不支持本地服务启动或其他发现方式。
- 共享服务必须提前启动；启动脚本只检查，不负责启动。
- 服务地址直接写在 `run_kernel_agent.sh` 里，跨机器时改脚本中的两行。
- `config.py` 只保留 `COMPILE_SERVER_URL` / `GPU_SERVER_URL`，删除 host/port 回退。

### 2.2 启动脚本显式给出三要素

```bash
export GPU_MODEL=h100          # 基础型号：a100/a800/h100/h200/h800/h20/b100/b200/b300/a40/l40/l40s/rtx_*
export GPU_SM=sm_90a           # 编译 target（不是硬件 compute capability）
export GPU_FORM_FACTOR=sxm     # sxm | pcie
```

- `GPU_MODEL` 必须是已知型号，且在 `GPU_MODEL_TO_TARGETS` 表里；
- `GPU_SM` 必须在该型号允许的 compile target 列表里；
- `GPU_FORM_FACTOR` 必须是该型号支持的形态（见 §4.2）；
- 三者缺一不可；缺失或冲突直接 `exit 1`。

### 2.3 预检流程

`run_kernel_agent.sh` 顺序：

```
1. 校验 COMPILE_SERVER_URL / GPU_SERVER_URL / GPU_MODEL / GPU_SM / GPU_FORM_FACTOR 非空
2. 调用 scripts/check_shared_services.py
   - 编译服务 /health、/info（nvcc 支持 GPU_SM）
   - GPU 服务 /health、/gpu/info（型号、形态、compute capability）
   - 校验 GPU_MODEL + GPU_SM + GPU_FORM_FACTOR 组合
   - 失败打印“期望 vs 实际”并 exit 1
3. 调用 scripts/test_llm.py
4. 调用 scripts/run_optimization.py
```

### 2.4 失败行为

| 场景 | 行为 |
|---|---|
| 共享服务不可达 | `exit 1`，提示先启动 `scripts/start_shared_services.sh` |
| `GPU_MODEL`/`GPU_SM`/`GPU_FORM_FACTOR` 缺失 | `exit 1` |
| `GPU_SM` 不在该型号的允许 target 列表 | `exit 1` |
| 形态与型号支持列表不一致 | `exit 1` |
| 实际 compute capability 与 `GPU_SM` 不一致 | `exit 1` |
| 编译服务 nvcc 不支持 `GPU_SM` | `exit 1` |
| 全部通过 | 打印摘要，继续优化 |

## 3. 服务端接口

### 3.1 GPU 服务 `GET /gpu/info`

启动时缓存，返回实际使用的 worker GPU（所有卡型号相同，取代表卡 + 数量）：

```json
{
  "service": "gpu-server",
  "gpu_count": 4,
  "product_name": "NVIDIA H800",
  "board_part_number": "900-21010-...",
  "compute_cap": "9.0",
  "pci_bus_id": "0000:07:00.0"
}
```

- 数据来自 `nvidia-smi --query-gpu=name,compute_cap,pci.bus_id --format=csv,noheader`
  和 `nvidia-smi -q` 的 `Board Part Number`；
- 如果多张卡不一致，返回错误，预检失败；
- `compute_cap` 缺失（老驱动返回 N/A）时预检失败，不做“只比名字”的降级。

### 3.2 编译服务 `GET /info`

```json
{
  "service": "compile-server",
  "nvcc_version": "release 11.8, V11.8.89",
  "archs": ["compute_35", "...", "compute_86", "...", "compute_90"]
}
```

- 用 `nvcc --version` 和 `nvcc --list-gpu-arch` 在启动时缓存；
- `GPU_SM=sm_86` 检查 `compute_86`；`sm_90a` 检查 `compute_90a`；
- 不支持则预检失败。

## 4. GPU 型号、SM、形态的判定

### 4.1 硬编码 `GPU_MODEL_TO_TARGETS`

**硬件的 Compute Capability 和编译 target 是两件事。** H100 的硬件是 9.0；
`sm_90` 是 baseline target，`sm_90a` 是架构特定 target（wgmma/setmaxnreg/
DSMEM），不是不同的 GPU。脚本里的 `GPU_SM` 是编译 target，不是硬件
capability。

| GPU_MODEL | 硬件 Compute Capability | 允许的 GPU_SM（compile target） |
|---|---|---|
| a100, a800 | 8.0 | sm_80 |
| h100, h200, h800, h20 | 9.0 | sm_90a（覆盖 baseline sm_90，并增加 wgmma/setmaxnreg/DSMEM） |
| b100, b200 | 10.0 | sm_100a（覆盖 baseline sm_100，并增加 tcgen05/TMEM） |
| b300 | not published | sm_103a (verify with toolchain) |
| a40, rtx_a6000 | 8.6 | sm_86 |
| l40, l40s, rtx_6000_ada | 8.9 | sm_89 |
| rtx_pro_6000 | 12.0 | sm_120 |

脚本里的 `GPU_SM` 必须等于表中 target；预检比较实际 `compute_cap`（例如 9.0）
与 `GPU_SM` 的数值基准（`sm_90a` → 9.0），并检查 nvcc 支持该 target。
凡是支持 `a` target 的架构统一用 `a` 版本：Hopper 用 `sm_90a`（覆盖
baseline `sm_90`，并开放 wgmma/setmaxnreg/DSMEM），B100/B200 用 `sm_100a`
（覆盖 baseline `sm_100`，并开放 tcgen05/TMEM），B300 用 `sm_103a`
（compute capability 不在官方 datasheet，需 nvcc 验证）。
`sm_90a` / `sm_100a` / `sm_103a` 是架构特定 target，不向前兼容（例如
`sm_90a` 不能用于 sm_100/sm_103）。B300 的 compute capability 没有官方
datasheet 来源，预检只校验 nvcc 支持与实际 `compute_cap`；target 按 a-variant
策略写 `sm_103a`，但必须现场确认。

### 4.2 型号支持的形态

| 型号 | 支持形态 | 说明 |
|---|---|---|
| a100, a800 | sxm, pcie | 只保留 80GB |
| h100 | sxm, pcie | PCIe 文档包含 NVL 94GB |
| h200 | sxm, pcie | PCIe 文档包含 NVL 141GB |
| h800 | sxm, pcie | 80GB |
| h20 | sxm | Dell PowerEdge XE9680 官方：96GB HBM3、500W SXM5；无官方 SM/带宽/TFLOPS；PCIe 无官方来源 |
| b100, b200, b300 | sxm | 只有 SXM |
| a40, l40, l40s | pcie | 只有 PCIe |
| rtx_a6000, rtx_6000_ada, rtx_pro_6000 | pcie | 只有 PCIe |

### 4.3 设备名识别规则

`/gpu/info` 的 `product_name` 作为辅助判断：

```
含 "SXM"  → sxm
含 "PCIe" → pcie
含 "NVL"  → pcie（NVL 是 PCIe 形态）
都不含：
  - 型号只有一种形态 → 用型号表
  - 型号有双形态（h100/h800/h200/h20）→ 默认 sxm
```

- A100/A800 SXM 的名称通常含 `SXM4`；H100/H800/H200 SXM 的名称可能不含 `SXM`，
  所以“双形态且无 PCIe/NVL 字样”时默认 `sxm`；
- A40/L40/L40S/RTX 名称不含 `PCIe`，但它们只有 PCIe，按型号表判定；
- 脚本显式给出的 `GPU_FORM_FACTOR` 是权威值；如果设备名能判断且冲突，直接报错。

### 4.4 H100/H800 伪装

公司 H100 报成 H800 时：

- 脚本写 `GPU_MODEL=h100`、`GPU_SM=sm_90a`、`GPU_FORM_FACTOR=sxm`；
- 预检不比较型号名，只校验实际 compute capability = 9.0（与 `sm_90a` 一致）；
- 日志打印：
  ```
  GPU service reports NVIDIA H800; using explicit GPU_MODEL=h100 / sxm.
  ```
- 如果实际是 PCIe 形态，脚本必须写 `GPU_FORM_FACTOR=pcie`；设备名含 `PCIe`
  时会和脚本冲突，预检报错。

## 5. 知识库拆分

### 5.1 命名

统一使用 `<model>_<form_factor>.md`：

```
a100_sxm.md      a100_pcie.md
a800_sxm.md      a800_pcie.md
h100_sxm.md      h100_pcie.md    # pcie 文档含 H100 NVL
h200_sxm.md      h200_pcie.md    # pcie 文档含 H200 NVL
h800_sxm.md      h800_pcie.md
h20_sxm.md
b100_sxm.md  b200_sxm.md  b300_sxm.md
a40_pcie.md  l40_pcie.md  l40s_pcie.md
rtx_a6000_pcie.md  rtx_6000_ada_pcie.md  rtx_pro_6000_pcie.md
```

### 5.2 内容

- 每份文档只描述一个形态，不再同时给 SXM/PCIe 两列；
- 每份包含：`Form factor`、SM 数、显存/带宽、TDP、性能表、SM 结构、架构限制、Notes；
- A100/A800 只保留 80GB；40GB 不建文档；
- H100/H200 的 PCIe 文档把 NVL 作为该形态下的变体列出，并注明 NVL 的显存/功耗差异；
- H20 只建 `h20_sxm.md`：Dell XE9680 官方规格给出 96GB HBM3、500W SXM5；
  SM 数/带宽/L2/TFLOPS 没有官方来源，不写。PCIe H20 没有官方来源，不建文档。

### 5.3 README

- 表格按 `<model>_<form_factor>` 列出；
- 明确每份文档只对应一个形态；
- 保留 48GB/GPU 规则；
- 说明 NVL 归入 PCIe 文档。

### 5.4 代码读取

```python
def load_gpu_info(gpu_model: str, form_factor: str) -> str:
    path = REPO_ROOT / "knowledge_base" / "gpu" / f"{gpu_model}_{form_factor}.md"
    return path.read_text(encoding="utf-8") if path.exists() else ""
```

`KernelAgent` 构造时传入 `gpu_form_factor`，prompt 里增加：

```
TARGET GPU FORM FACTOR: SXM
Use only the SXM numbers in the hardware document.
```

## 6. 逐文件改动

### 6.1 `scripts/run_kernel_agent.sh`

```bash
COMPILE_SERVER_URL="http://localhost:2011"
GPU_SERVER_URL="http://localhost:2002"
export COMPILE_SERVER_URL GPU_SERVER_URL

export GPU_MODEL=h100
export GPU_SM=sm_90a
export GPU_FORM_FACTOR=sxm

python scripts/check_shared_services.py \
  --compile-url "$COMPILE_SERVER_URL" \
  --gpu-url "$GPU_SERVER_URL" \
  --gpu-model "$GPU_MODEL" \
  --gpu-sm "$GPU_SM" \
  --gpu-form-factor "$GPU_FORM_FACTOR" || exit 1

python scripts/test_llm.py || exit 1
python scripts/run_optimization.py ...
```

### 6.2 新增 `scripts/check_shared_services.py`

- 读取 `GPU_MODEL_TO_TARGETS` 和形态支持表；
- GET 编译 `/health`、`/info`；
- GET GPU `/health`、`/gpu/info`；
- 校验：
  - 型号在表中；
  - `GPU_SM` 在允许 target 列表里；
  - `GPU_FORM_FACTOR` 在型号支持列表；
  - 实际 `compute_cap` 与 `GPU_SM` 基准一致；
  - 设备名能判断时与脚本形态一致；
  - 编译服务支持 `compute_<GPU_SM>`；
- 成功打印摘要，失败打印期望 vs 实际并返回 1。

### 6.3 `src/config/config.py`

- 删除 `COMPILE_SERVER_HOST/PORT`、`GPU_SERVER_HOST/PORT` 及默认值；
- 只读 `COMPILE_SERVER_URL`、`GPU_SERVER_URL`；
- 新增 `GPU_FORM_FACTOR`。

### 6.4 `src/agents/adapters.py`

- `load_gpu_info(gpu_model, form_factor)` 读 `<model>_<form_factor>.md`。

### 6.5 `src/agents/agent.py`

- `KernelAgent.__init__` 新增 `gpu_form_factor` 参数；
- `load_gpu_info(gpu_model, gpu_form_factor)`；
- pass form factor into selection/prompts as needed.

### 6.6 `src/agents/prompts.py`

- GPU 文档已经是形态专属，不需要再过滤列；
- 增加 `TARGET GPU FORM FACTOR` 区块，明确告诉 LLM 当前形态。

### 6.7 `scripts/run_optimization.py`

- 删除 `test_server_connection` 和重复的 URL/GPU 检查；
- 保留非空保护；
- 从 config 读取 `GPU_FORM_FACTOR` 并传给 `KernelAgent`。

### 6.8 `src/servers/management.py`

- 无调用方后删除。

### 6.9 服务端

- `src/servers/gpu.py`：新增 `GET /gpu/info`；
- `src/servers/compile.py`：新增 `GET /info`；
- `scripts/start_shared_services.sh`：启动后额外 curl `/gpu/info`、`/info` 并打印。

### 6.10 文档

- 更新 `knowledge_base/gpu/README.md`；
- 更新 `oneshape-arch.md` 第五节；
- 本文档保留为修改记录。

## 7. 验收标准

1. 服务未启动：`run_kernel_agent.sh` 退出码 1，并打印可操作的启动提示。
2. 只给 `GPU_MODEL`/`GPU_SM`、不给 `GPU_FORM_FACTOR`：退出码 1。
3. `GPU_SM` 不在该型号的允许 target 列表：退出码 1，打印期望 vs 实际。
4. `GPU_FORM_FACTOR` 与型号支持列表不一致：退出码 1。
5. 实际 `compute_cap` 与 `GPU_SM` 不一致：退出码 1。
6. 编译服务 nvcc 不支持 `GPU_SM`：退出码 1。
7. 全部正确：打印服务摘要、型号/SM/形态，继续优化。
8. 单测覆盖：型号表、形态表、设备名识别、H100/H800 伪装、NVL 归入 PCIe。
9. 知识库拆分后，`README` 与文件一一对应，`validate_knowledge.py` 通过。

## 8. 待确认

1. H20 已确认：只保留 `h20_sxm.md`（Dell XE9680 官方 96GB/500W）；PCIe 无官方来源，不建文档。
2. H100 NVL / H200 NVL 归入 `*_pcie.md` 是否可接受？（当前建议：是）
3. 是否按 §5.1 将全部文件统一改名为 `<model>_<form_factor>.md`？
   这会同时更新 README、`load_gpu_info` 和测试。
4. H100/H200/H800/H20 统一使用 `sm_90a`（覆盖 baseline sm_90，并增加
   wgmma/setmaxnreg/DSMEM）；B100/B200 统一使用 `sm_100a`（覆盖 baseline
   sm_100，并增加 tcgen05/TMEM）。`sm_90` / `sm_100` 作为 baseline 事实保留在
   文档说明中，但不作为脚本默认 target。
