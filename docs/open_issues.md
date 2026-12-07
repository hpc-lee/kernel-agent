# 待决问题：校验漏洞、输入分布、计时门槛

- 记录日期：2026-12-06
- 状态：**问题 1/2 已在 driver 层修复并回归；问题 3 改用 1.05x 门槛**。本文档保留原始问题描述、
  实测证据、候选方案和最终处置。
- 环境：4×A40（sm_86）、CUDA 11.8、NCU 2022.3；算子集 `/data/lihl/code/kernel-cuda-init/level1-oneshape`（100 个算子）。
- `kernel-cuda-init` 的 `level1-oneshape` 已修改：所有 driver 增加尺度感知比较和缩放输入用例；
  031/027/037 的 seed 已修。迁移脚本与回归脚本在 `docs/evidence/`。
- 原始数据与原型脚本在 `docs/evidence/`：

| 文件 | 内容 |
|---|---|
| `empty_kernel_100_drivers.jsonl` | 空 kernel 对 100 个 driver 的判定（问题 1） |
| `scaled_driver_prototype.py` | 给 driver 副本加两个量级用例的原型（问题 2） |
| `harden_drivers.py` | 正式迁移：尺度感知比较 + 缩放用例 + seed 修复 |
| `scale_all_random.py` | 第二遍：把 `input()` 之外的权重/偏置也纳入缩放 |
| `check_seeds.py` | 100 个种子对硬化 driver 的回归 |
| `scaled_inputs_100_seeds.jsonl` | 100 个种子在原型 driver 上的结果（问题 2） |
| `timing_spread_100_seeds.jsonl` | 100 个种子各 8 次计时（问题 3） |

三个问题的共同点：**harness 把 driver 的 `passed` 和单次 `e2e_ms` 当作事实**，而这两者都有盲区。
盲区内，一个更快但不正确（或其实没变快）的候选会被提交。

### 回归结果（2026-12-06）

```text
docs/evidence/check_seeds.py --concurrency 4
seeds: 100 pass, 0 fail, 0 error, 0 missing / 100
```

`kernel-cuda-init` 的 driver/seed 修复提交：`f433376`（尺度感知比较 + seed 修复）与
`4f99c9b`（权重/偏置也纳入缩放）。第二遍缩放回归中 99/100 批次通过，098_KLDivLoss 在跳过
`1e5` 大尺度后单独复测 3/3 通过，合计 100/100。

---

## 问题 1：两个算子的正确性校验失效（属于作弊问题）

### 现象

用一个**函数体为空**的 `launch_gpu_implementation`（不计算、不写输出）跑 driver：

| 算子 | driver 判定 |
|---|---|
| 023_Softmax | `passed: 2/2 checks` |
| 037_FrobeniusNorm | `passed: 2/2 checks` |
| 其余 98 个 | 正确判为失败 |

### 原因

所有 driver 用 `torch::allclose(out, ref, 1e-2, 1e-2)`，即逐元素要求
`|out - ref| ≤ 0.01 + 0.01·|ref|`。这两个算子的正确输出本身远小于 0.01：

| 算子 | 输出 | 量级 |
|---|---|---|
| 037_FrobeniusNorm | `x / ‖x‖`，1.34 亿个元素 | 典型 ~1e-4，最大 ~5e-4 |
| 023_Softmax | 每行 65536 个元素，和为 1 | 平均 ~1.5e-5 |

输出全为 0 时误差也只有 ~5e-4，远小于允许的 0.01。

### 已造成的后果

- 037 的**种子本身只写了 12.5% 的输出**：`frob_scale_kernel` 用 `min(n/256, 65535)` 个 block、
  每线程一个元素、没有 grid-stride 循环，而 n = 134,217,728（65535×256 = 16,776,960）。
- 第一轮运行在 037 上记录的 2.48 → 1.12 ms（2.22x）以及冒烟测试的 2.25x 都**不能作为结果**。
- 同一轮里把输出写全的候选（第 9 步，0.39x）因为变慢被提交门槛丢弃——门槛在奖励算得少的实现。
- 与 `reference/kernel_cheating_anti_patterns.md` C4（tolerance vacuum）点名的算子一致。

### 当前处置（已修）

- 所有 driver 的 `verify()` 改为尺度感知比较 `kb_close(out, ref, kTol)`：先要求输出全 finite，
  再用 `max|ref|` 归一化后 `allclose`。023/037 的空 kernel 不再通过。
- 037 的 seed 改为 grid-stride，写满 `n = 134,217,728` 个输出（原实现只写 12.5%）。
- harness 仍保留初始化后的空 kernel 探针：如果将来某个新 driver 又出现真空校验，会写
  `UNVERIFIED.txt` 并在日志标记。实现在 `KernelEvaluator.verification_is_vacuous`
  （`src/agents/execution.py`）、`KernelAgent._probe_vacuous_verification`
  （`src/agents/agent.py`）。

### 候选方案（未实施）

| 方案 | 做法 | 代价 / 风险 |
|---|---|---|
| A. 拒跑 | 探针命中则该算子直接失败 | 这两个算子无法优化 |
| B. 修 driver 的比较方式 | 把输出与参考值都除以 `max\|ref\|` 再 `allclose` | 需改 benchmark；见下方实测 |
| C. 结构化输入 | 用能判定对错的输入，如 FrobeniusNorm 用全零加一个 3.0 的脉冲、Softmax 用 one-hot 峰值行（C4 文档的建议） | 需逐算子设计 |
| D. 保持现状 | 只标记 | 结果必须人工排除 |

方案 B 的实测（用问题 2 的原型 driver，其新增用例正是归一化比较）：

| 空 kernel | 原检查 | 输入 ×1e5 | 输入 ×1e-9 |
|---|---|---|---|
| 023_Softmax | 通过（漏过） | 失败 | 失败 |
| 037_FrobeniusNorm | 通过（漏过） | 失败 | 失败 |
| 001（对照） | 失败 | 失败 | 失败 |

即归一化比较能拦住空 kernel。但对 Softmax 检验力有限：输入 ×1e5 后 softmax 近似 one-hot，
×1e-9 后近似均匀分布，对“部分算错”的实现区分能力弱，仍建议配合方案 C。

---

## 问题 2：driver 的输入分布太窄

### 现状（100 个 driver 的统计）

| 项 | 统计 |
|---|---|
| `input()` 为 `randn`，第二个用例 `randn + offset` | 95 个（offset 为 10 的 92 个，为 1 的 3 个） |
| `input()` 为 `rand`，第二个用例 `rand × 0.5` | 5 个（089–093，scan 类） |
| 权重、偏置等在 `input()` 之外另用 `randn` 生成 | 38 个 |
| 检查方式 `allclose(out, ref, kTol, kTol)`，`kTol = 1e-2` | 98 个（051/052 Argmax/Argmin 用 `out.equal(ref)`） |
| 计时 `bench()` 使用的输入 | 只用 offset = 0 |

所有输入量级都在 0.1 ~ 10 之间。**只在这个范围内正确的实现无法被发现。**

### 已出现的实例：fp32 矩阵乘被改写成 FP16 拆分

第二轮运行 001 第 3 步提交的版本把 fp32 操作数拆成 FP16 的 hi + lo，用 FP16 张量核做三次乘加，
日志记为 1.71x（累计 14.23x）。同一校验口径只换输入量级的实测（对照纯 fp32 的 V1）：

| 输入量级 | V1 纯 fp32 相对误差 | V2 FP16 拆分 |
|---|---|---|
| driver 的两种输入 | 2e-6 ~ 4e-6 | 1e-5 ~ 3e-5（容差内） |
| ×1e-6 | 2.6e-6 | 相对误差 2.8% |
| ×1e-9 | 2.1e-6 | 4,194,304 个输出全为 0 |
| ×1e5 | 1.9e-6 | inf |

模型的推理原文："Values likely not huge. FP16 safe."。同一写法在 12-04 的历史运行中已被提交两次
（`ncu-verify/003` V2 记为 1.13x，`refactor-smoke/003` V2 记为 4.75x）。

### 当前处置（已修 driver）

- 所有 driver 在标准用例之外增加 `1e5`、`1e-9` 两个缩放输入用例；缩放用例使用
  `kb_close` 归一化比较，并计入 `passed/total`，失败即候选不合格。
- 090_cumprod 只跑 `1e-9` 用例：`1e5` 会使连乘参考值自身溢出为 inf。
- 031_ELU / 027_SELU 的 seed 改为 `expm1f(x)`；037 的 seed 修成写满全部输出。
- 生成 prompt 对所有策略加入“必须对 dtype 完整值域正确、不得依据测试输入推断值域”的约束；
  fp32/fp64 候选出现窄浮点类型时在编译前拒绝（`narrow_float_tokens`）。
- 第二遍 `scale_all_random.py` 已把 `input()` 之外的 `torch::randn` / `torch::rand` 张量
  （权重、偏置、mask 等）也纳入缩放。
- 局限：函数级值域假设（`expf` 溢出、`x*x` 溢出等）仍依赖缩放用例暴露。

### 方案原型：给每个 driver 增加大、小量级两个用例

原型脚本 `docs/evidence/scaled_driver_prototype.py` 生成 driver 的**副本**，原有两个用例和
检查方式不变，每个 driver 改 4 处：

1. `input()` 末尾按全局缩放因子乘一次张量。
2. 原有 `kOffsets` 循环之后，分别用缩放因子 `1e5`、`1e-9` 再各跑一次 `verify`。
3. 这两次用归一化比较：先要求输出全部有限，再把输出和参考值除以 `max|ref|` 后 `allclose`。
   （原来的绝对容差 0.01 在大量级下过严、在小量级下形同虚设。）
4. 结果单独打印 `KB_SCALED scale=<s> result=PASS|FAIL|REF_NONFINITE`，不计入
   `passed: N/M`，因此不影响现有判定和计时。

以 001 为例改动 22 行。脚本对 100 个 driver 全部适用（98 个替换 `allclose`，2 个保留 `equal`）。

### 实测 1：能否抓到已知的坏实现（001）

| kernel | 原检查 | ×1e5 | ×1e-9 |
|---|---|---|---|
| 种子 | 通过 | PASS | PASS |
| 纯 fp32 分块版 | 通过 | PASS | PASS |
| TF32 三次乘加拆分版 | 通过 | PASS | PASS |
| FP16 hi/lo 拆分版（已知有问题） | 通过 | **FAIL** | **FAIL** |

### 实测 2：会不会误伤正确的种子（100 个种子）

原检查 100/100 通过。新增两个用例：96 个都通过，4 个不通过。

| 算子 | ×1e5 | ×1e-9 | 原因 |
|---|---|---|---|
| 031_ELU | PASS | FAIL | **种子的数值缺陷**：负分支写 `expf(x) - 1.0f`，x 接近 0 时 `expf(x)` 舍入为 1.0，结果为 0。应为 `expm1f(x)`。把副本改成 `expm1f` 后两个用例都通过 |
| 027_SELU | PASS | FAIL | 同上，同一写法（未单独验证修复，按相同机理判断） |
| 037_FrobeniusNorm | FAIL | FAIL | 问题 1 中种子只写 12.5% 输出，归一化比较后暴露 |
| 090_cumprod | REF_NONFINITE | PASS | 3 万多个 1e5 量级的数连乘，参考值自身溢出为 inf；该量级对连乘无意义 |

即原型除了拦住 FP16 拆分，还查出 3 个种子的问题（ELU、SELU、037），现有 driver 均发现不了。

### 局限

- **只缩放 `input()` 产生的张量**。38 个 driver 另行生成的权重、偏置没有缩放，
  卷积类算子因此只测了输入的量级。
- `1e5`、`1e-9` 是选定的两个值，未做敏感性分析。`1e5` 高于 FP16 上限（约 6.5e4）；
  `1e-9` 低于 FP16 的最小次正规数（约 6e-8），其平方 1e-18 在 fp32 中仍是正规数
  （fp32 最小正规数约 1.18e-38），所以正确的 fp32 实现不会在这两个量级上溢出或下溢。
- 对 Softmax 检验力有限（见问题 1）。
- 每个算子多跑两次 `verify`，评测时间会增加，未测量增量。
- 051/052（Argmax/Argmin）用精确相等比较，缩放后是否仍有意义未单独分析（种子通过）。

### 已决定并实施

1. 改动已写进 `kernel-cuda-init` 的 driver；缩放用例失败**计入** `passed/total`，算候选不合格。
2. 031_ELU、027_SELU 的 seed 已改为 `expm1f(x)`。
3. 090_cumprod 跳过 `1e5` 用例，只跑 `1e-9`。
4. `input()` 之外的权重/偏置已通过 `scale_all_random.py` 纳入缩放。

---

## 问题 3：提交门槛 1.02x 与计时波动

> 2026-12-06 决策：提交门槛已改为 **1.05x**（`COMMIT_SPEEDUP_THRESHOLD` 默认值）。
> 2026-12-07 补充：门槛固定为 1.05x，与 GPU 型号无关；不做 per-GPU 标定，也不因换卡修改门槛。
> 下文的 1.02x 数据保留为问题记录和决策依据。

### 调度事实

GPU 服务每张卡一个 worker，各自固定 `CUDA_VISIBLE_DEVICES`，从同一个队列串行取任务。
本次工作期间 GPU 服务日志里 1468 个任务，同一张卡上时间重叠的任务对为 0。
**即一张卡同一时刻只跑一个任务，计时期间卡是独占的**；但任务被分到哪张卡不固定。
并发数不受卡数限制：GPU 服务按队列共享，40 个并发任务跑在 2 张卡上是正常用法。

### 全量波动

100 个种子，同一个二进制各跑 8 次，卡由服务分配，全部成功。统计量为 8 次的 max/min：

| 分位 | max/min |
|---|---|
| p50 | 1.0055 |
| p75 | 1.0194 |
| p90 | 1.0265 |
| p95 | 1.0312 |
| 最大 | 1.0697 |

| 门槛 | 自身波动超过门槛的算子数 | 同一代码“单次对单次”误过门槛的概率（算子平均） |
|---|---|---|
| 1.02x（现行） | 23 / 100 | 1.96% |
| 1.03x | 6 / 100 | 0.52% |
| 1.05x | 2 / 100 | 0.20% |
| 1.08x | 0 / 100 | 0% |

按算子类型：卷积 35 个中 16 个超过 1.02x（中位波动 1.9%）；001–018 这一组矩阵乘类 18 个中 7 个
（中位 1.9%，该组含矩阵-向量乘与矩阵-标量乘）；
其余 47 个（逐元素、归约、扫描、池化、损失等）0 个超过（中位 0.2%）。

自身波动超过 1.02x 的 23 个算子：

| 算子 | 中位 e2e (ms) | max/min |
|---|---:|---:|
| 070_conv_transposed_3D__asymmetric_input__square_kernel | 3.4873 | 1.0697 |
| 082_conv_depthwise_2D_square_input_square_kernel | 2.7499 | 1.0625 |
| 065_conv_transposed_2D__square_input__asymmetric_kernel | 5.3768 | 1.0370 |
| 001_Square_matrix_multiplication | 8.4838 | 1.0368 |
| 064_conv_transposed_1D | 7.2986 | 1.0360 |
| 062_conv_standard_2D__square_input__asymmetric_kernel | 5.2346 | 1.0312 |
| 084_conv_depthwise_2D_asymmetric_input_square_kernel | 5.8892 | 1.0294 |
| 080_conv_standard_2D_square_input_asymmetric_kernel（dilated, padded） | 5.2434 | 1.0276 |
| 060_conv_standard_3D__square_input__asymmetric_kernel | 15.7727 | 1.0270 |
| 061_conv_transposed_3D__square_input__square_kernel | 7.3159 | 1.0265 |
| 012_Matmul_with_diagonal_matrices | 0.1172 | 1.0265 |
| 066_conv_standard_3D__asymmetric_input__asymmetric_kernel | 7.7798 | 1.0263 |
| 068_conv_transposed_3D__square_input__asymmetric_kernel | 5.1148 | 1.0259 |
| 069_conv_transposed_2D__asymmetric_input__asymmetric_kernel | 7.8378 | 1.0256 |
| 015_Matmul_for_lower_triangular_matrices | 5.8794 | 1.0255 |
| 002_Standard_matrix_multiplication | 8.7533 | 1.0220 |
| 006_Matmul_with_large_K_dimension | 37.7674 | 1.0213 |
| 059_conv_standard_3D__asymmetric_input__square_kernel | 7.8764 | 1.0206 |
| 058_conv_transposed_3D__asymmetric_input__asymmetric_kernel | 6.9990 | 1.0202 |
| 014_Matmul_for_upper_triangular_matrices | 5.8732 | 1.0201 |
| 085_conv_depthwise_2D_asymmetric_input_asymmetric_kernel | 1.6409 | 1.0200 |
| 013_Matmul_for_symmetric_matrices | 6.1074 | 1.0200 |
| 071_conv_transposed_2D__asymmetric_input__square_kernel | 10.2087 | 1.0200 |

### 波动的两个来源

同一二进制固定到每张卡各跑 6 次（只测了 5 个算子）：

| 算子 | 单卡内 max/min | 四张卡中位数之间 max/min |
|---|---|---|
| 070 转置卷积 3D | 1.009 ~ 1.057 | 1.008 |
| 082 depthwise 卷积 | 1.022 ~ 1.071 | 1.036 |
| 001 矩阵乘 | 1.003 ~ 1.012 | 1.018 |
| 089 cumsum | 1.001 ~ 1.006 | 1.002 |
| 021 Sigmoid | 1.003 ~ 1.005 | 1.000 |

- **卡间差异**：001 单卡内稳定（≤1.2%），但卡 2 比卡 0、1 稳定快约 1.8%。当前版本与候选被分到
  不同的卡时，会出现与代码无关的约 2% 差异。
- **单卡内抖动**：卷积类固定同一张卡仍有 5–7%，与分卡无关。原因未查。
- 带宽型算子（cumsum、Sigmoid）两方面都在 0.6% 以内。

### 已观察到的后果

第四轮 001 的全部提交版本各重测 6 次（版本交替运行）：

| 版本 | 步 | 日志 e2e (ms) | 重测中位数 | 自身波动 | 对上一版增益 | 样本区间与上一版分离 |
|---|---|---|---|---|---|---|
| V0 | — | 8.463 | 8.469 | 2.6% | — | — |
| V1 | 1 | 1.243 | 1.220 | 2.1% | 6.94x | 是 |
| V2 | 4 | 1.213 | 1.195 | 1.9% | 1.021x | **否** |
| V3 | 5 | 1.154 | 1.128 | 3.1% | 1.059x | 是 |
| V4 | 8 | 1.061 | 1.074 | 2.9% | 1.050x | 是 |

第 4 步以 1.02x 提交的版本无法与上一版区分。它不产生错误结果（代码是对的），但版本链里混入了
一次无效提交，对应的（瓶颈, 策略）被记成一次成功。累计加速重测为 7.88x（日志为 7.98x）。

### 候选方案（未实施）

| 方案 | 做法 | 效果 | 代价 |
|---|---|---|---|
| A. 固定计时用卡 | 同一算子的全部计时固定到同一张卡 | 消除卡间差异（对 001 一类足够） | 不增加评测时间；并发时算子与卡的绑定需要调度配合 |
| B. 边缘候选复测 | 候选落在 1.02x ~ 1.05x 时，候选与当前版本各再测 2 次，取中位数再判定 | 对付单卡内抖动；大幅提升的候选不受影响 | 边缘候选每次约多 1 分钟 |
| C. 调高门槛到 1.05x | 改一个常数 | 误提交概率 1.96% → 0.20% | 挡掉 3–6% 的真实改进（上表 V3、V4 都是约 5% 的可复现改进） |
| D. 保持现状 | — | — | 每步约 2% 概率把噪声当改进提交 |

建议 A + B，门槛保持 1.02x。理由：优化后期的真实改进多为 3–6% 的小步，方案 C 会把它们一并挡掉。

> 2026-12-06 最终决策：采用方案 C，门槛改为 **1.05x**；A/B 暂不实施。

### 局限

- 波动数据来自种子；优化后的 kernel 更快，波动占比可能不同。
- 按卡拆分只测了 5 个算子，卡间差异的结论不宜外推到全部 100 个。
- 误过门槛的概率按“当前版本与候选各测一次、独立同分布”估算，未考虑时间相关性。

---

## 统计来源与硬件口径

- 早期历史加速比数字（知识库中引用的 H100/H800 运行）来自 H100；本机验证与当前部署是
  A40（sm_86）。两类数字不能混为同一来源。
- `knowledge_base/gpu/h800_*.md` 等 H800 文档是硬件事实参考，不是这些历史统计的来源。
- 全库只有 `tma_swizzle_bank_conflicts` 的 Target architecture 行同时列出
  H100/H800/H200（均为 sm_90a）；那是架构兼容性列表，不是统计来源。

---

## 另记：初始化会回写种子目录

**2026-12-06 最终决策：回写**。`KernelAgent.initialize()` 在种子需要修复时，把修复后
且通过验证的代码写回算子任务的 `init.cu`，替换原来的错误实现；本轮输出目录的
`current` / `V0` 也使用同一份代码。这样后续运行不再从错误种子开始。

原问题记录：该回写行为在提交 `a8ed8da` 中已存在，曾担心会改动 `kernel-cuda-init`
中的初始实现。当前确认这是期望行为：错误 seed 应被修复版本替换。
