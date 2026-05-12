```md
# 实验 04：VD-RLSD（Visual Degradation RLSD）

> Last updated: 2026-05-04
>
> **规划此实验前已阅读 `README_VD-RLSD.md`** ✓
>
> 对应方法：**VD-RLSD**（Visual-Degraded Self-Distilled RLVR）
>
> 方法理论详见 [`README_VD-RLSD.md`](../README_VD-RLSD.md)，本文件只记录实验配置、实现约定与运行状态。

---

## 实验动机

原始 RLSD 用“标准答案特权”构造 token-level credit。  
本实验改用**视觉退化教师**（白图 / 黑图 / 无图）构造视觉对照信号：

- student 看原图
- teacher 看退化图
- 对同一条 student rollout 做逐 token scoring

需要特别区分两个量：

### 1. Raw visual gap（分析 / 可视化用）
\[
\Delta_t^{\text{raw}}
=
\log P_S(y_t) - \log P_T^{\text{deg}}(y_t)
\]

含义：
- raw gap 大：该 token 更依赖图像
- raw gap 小：该 token 更接近语言模板或非视觉 token

该量主要用于：
- 可视化
- 机制验证
- 判断视觉退化信号是否存在

### 2. Training delta（训练用）
为了尽量保留 RLSD 原始的 `sign(A)` 赏罚机制，训练时不直接使用 raw gap，而使用其重编码版本：

\[
\Delta_t^{\text{train}}
=
-\Delta_t^{\text{raw}}
=
\log P_T^{\text{deg}}(y_t) - \log P_S(y_t)
\]

也就是说：

- **raw gap**：反映视觉依赖程度
- **training delta**：用于对齐 RLSD 的更新机制语义

核心优势：
- 不需要 ground-truth answer 作为 teacher 输入
- 直接面向视觉 grounding
- 在替换 token-level 信号来源的同时，尽量保留 RLSD 原始的 credit assignment 结构

完整方法见 `README_VD-RLSD.md`。

---

## 实现状态

> **当前状态：P0（本地 forward 替换 vLLM teacher）+ P1（监控指标）已实现，待运行验证**

### 架构变化（2026-05-06）

原始方案使用独立 vLLM Teacher 进程（`distillation.enabled=True`）：权重冻结在 step 0，随训练进行产生"模型代沟"（frozen brain），导致 Δ_t 信号污染。

**新方案（local-forward）**：Actor 用当前权重直接做二次 forward，pixel_values 替换为零/全一。Teacher 权重始终与 Student 同步。详见 `VD_RLSD_Action_Plan.md`。

已完成的代码改动：

| 改动 | 文件 | 说明 |
|---|---|---|
| `AdvantageEstimator.VD_RLSD` + `compute_vd_rlsd_advantage()` | `verl/trainer/ppo/core_algos.py` | VD-RLSD advantage 计算；新增 `metrics_out` 参数输出 P1 监控指标 |
| `vd_rlsd_wt_mode`, `vd_rlsd_degradation_mode` | `verl/trainer/config/algorithm.py` + `ppo_trainer.yaml` | 新增 `vd_rlsd_degradation_mode: "noimg"` |
| `_compute_vd_degraded_log_prob()` | `verl/trainer/ppo/ray_trainer.py` | **新方法**：用当前 Actor 权重 + 退化 pixel_values 做二次 forward，结果存为 `teacher_logprobs` |
| 训练循环调用 | `verl/trainer/ppo/ray_trainer.py` | `old_log_prob` 之后、`adv` 之前插入 VD 退化 forward；向后兼容旧 streaming teacher 路径 |
| `compute_advantage()` 新增 `metrics_out` | `verl/trainer/ppo/ray_trainer.py` | 收集 `vd_rlsd/delta_train_mean`、`vd_rlsd/delta_train_std`、`vd_rlsd/wt_clip_rate` |
| 新训练脚本 | `run_vd_rlsd_localfwd_mmfinereason_node2_mbsz4.sh` | `distillation.enabled=False`，`STUDENT_GPUS_PER_NODE=8`，主方案 `DEGRADATION_MODE=noimg` |

旧脚本（`run_vd_rlsd_mmfinereason_node2_mbsz4.sh`）保留，继续使用旧 vLLM teacher 路径（向后兼容）。

---

## 关键实现约定（务必统一）

### 约定 1：raw gap 与 training delta 必须分开命名
建议统一为：

- `delta_raw = student_lp - teacher_lp`
- `delta_train = -delta_raw`

避免出现：
- 文档里的 Δ 和代码里的 delta 不是同一个量
- 可视化与训练符号相反却未注明

### 约定 2：训练主方案使用 training delta
主方案不是直接用：

\[
w_t = \exp(\Delta_t^{\text{raw}})
\]

而是：

\[
w_t = \exp(\operatorname{sign}(A)\cdot \Delta_t^{\text{train}})
\]

即：

\[
w_t = \exp(\operatorname{sign}(A)\cdot (-\Delta_t^{\text{raw}}))
\]

### 约定 3：可视化仍使用 raw gap
所有可视化 / 统计 / token 分析图，统一使用：

\[
\Delta_t^{\text{raw}} = \log P_S - \log P_T^{\text{deg}}
\]

不要混入 training delta。

---

## 权重变体设计

> **当前主线**：尽量保留 RLSD 原始的 2×2 赏罚机制，只替换 token-level 信号来源。

### 为什么主方案保留 RLSD 的 sign(A)

原始 RLSD 使用：

\[
w_t = \exp(\operatorname{sign}(A)\cdot \Delta_t)
\]

它的核心价值不只是一个公式，而是一套明确的 credit assignment 机制：

- 正样本中，强化一类 token、弱化另一类 token
- 负样本中，减轻一类 token 的惩罚、加重另一类 token 的惩罚

当前 VD-RLSD 的主线不是重新发明一套完全对称的视觉 token 加权方法，而是：

> **尽量保留 RLSD 的赏罚机制，只把原始答案特权信号替换为视觉退化信号的重编码版本。**

因此训练中保留 `sign(A)`，并对 raw gap 做符号翻转。

---

### 三种变体

| 变体 | 公式 | 语义 | 角色 |
|---|---|---|---|
| **rlsd_style（主方案）** | `exp(sign(A) · Δ_train)` | 保留 RLSD 原始赏罚逻辑 | **主方案** |
| symmetric_raw | `exp(Δ_raw)` | 视觉 token 不论对错都放大更新幅度 | 对照 |
| positive_only_raw | `exp(Δ_raw)` if A>0 else `1` | 只在答对时放大视觉 token | 对照 |

统一外框：

\[
\tilde w_t = \mathrm{clip}(w_t, 1-\epsilon_w, 1+\epsilon_w)
\]

\[
\hat A_t = A \cdot ((1-\lambda) + \lambda \cdot \tilde w_t)
\]

其中 λ 从 `lambda_init` 线性衰减到 0（衰减周期 = `lambda_decay_steps`），与 RLSD 一致。

---

## 当前代码检查清单

正式启动训练前，需逐项确认：

### 1. `compute_advantage()` 中传入的 delta 到底是什么
必须确认当前：

```python
delta_t = old_log_probs - teacher_lp
```

这里代表的是：

- `delta_raw`  
还是
- `delta_train`

如果这里是 `student_lp - teacher_lp`，那它是 **raw gap**，  
那么在 `compute_vd_rlsd_advantage()` 内部必须再取负，或在外部先翻转后传入。

### 2. `wt_mode=rlsd_style` 是否已经对应 training delta
主方案下应满足：

```python
w_t = exp(sign(A) * delta_train)
```

而不是：

```python
w_t = exp(sign(A) * delta_raw)
```

### 3. 默认脚本参数是否与当前文档一致
当前建议默认值应为：

```bash
DEGRADATION_MODE=noimg
VD_RLSD_WT_MODE=rlsd_style
```

而不是之前的 `symmetric`。

---

## Phase A：训练前可视化验证（建议先做）

在正式训练之前，先用已有 rollout 数据验证 raw visual gap 的信号质量：

1. 取 RLSD/GRPO 已保存的 rollout parquet
2. 对其中样本分别跑 white / black / noimg teacher scoring
3. 计算：

\[
\Delta_t^{\text{raw}} = \log P_S - \log P_T^{\text{deg}}
\]

验证假设：
- 视觉相关 token（颜色、数字、位置词）的 raw gap 显著大于 0
- 逻辑/格式 token（therefore、`\boxed{}`）的 raw gap 接近 0
- 不同退化条件的 raw gap 分布具有稳定性

参考可视化工具：  
`/lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/OPD/reward_vis/md/`

---

## 超参配置

Phase A 不涉及训练超参，Phase B 正式训练参考：

| 参数 | 值 | 说明 |
|---|---|---|
| Learning rate | 1e-6 | 与 RLSD 一致 |
| Rollouts per prompt (G) | 8 | 与 RLSD 一致 |
| Max prompt length | 8192 | 与 RLSD 一致 |
| Max response length | 4096 | 与 RLSD 一致 |
| Training steps | 200 | 与 RLSD 一致 |
| λ 初始值 | 0.5 | 与 RLSD 一致 |
| λ decay 步数 | 50 | 与 RLSD 一致 |
| ε_w | 0.2 | 与 RLSD 一致 |
| `degradation_mode` | noimg / white / black | 建议先跑 noimg，再对比 white/black |
| `distillation_loss_coef` | 0.0 | 不使用模仿损失，只用 RLVR |

---

## 训练脚本

**推荐脚本（vLLM teacher + 每 10 步同步，类 DQN target network）**：`run_vd_rlsd_paper_exact_mmfinereason_node2_mbsz4.sh`

```bash
# 主方案（noimg 退化）
DEGRADATION_MODE=noimg \
VD_RLSD_WT_MODE=rlsd_style \
bash run_vd_rlsd_paper_exact_mmfinereason_node2_mbsz4.sh

# 对比：black 退化
DEGRADATION_MODE=black \
VD_RLSD_WT_MODE=rlsd_style \
bash run_vd_rlsd_paper_exact_mmfinereason_node2_mbsz4.sh
```

与 local-forward 脚本的关键差异：

| 参数 | local-forward | paper-exact |
|---|---|---|
| `distillation.enabled` | `False` | `True` |
| teacher 来源 | actor 当前权重实时 forward | 独立 vLLM teacher 进程（colocated） |
| teacher sync | 每步实时 | 每 10 步 NFS checkpoint 同步 |
| `enable_resource_pool` | — | `False`（teacher 进入 global_pool，与 rollout 时分复用） |
| `tensor_model_parallel_size` | — | `8`（TP=8，全部 GPU 共享） |
| `gpu_memory_utilization` | `0.8` | `0.6`（teacher + rollout 共享显存） |

**local-forward 脚本（实时同步，保留作对比）**：`run_vd_rlsd_localfwd_mmfinereason_node2_mbsz4.sh`

```bash
DEGRADATION_MODE=noimg \
VD_RLSD_WT_MODE=rlsd_style \
bash run_vd_rlsd_localfwd_mmfinereason_node2_mbsz4.sh
```

**最旧脚本（vLLM teacher frozen，保留作对照）**：`run_vd_rlsd_mmfinereason_node2_mbsz4.sh`

```bash
DEGRADATION_MODE=noimg \
VD_RLSD_WT_MODE=rlsd_style \
bash run_vd_rlsd_mmfinereason_node2_mbsz4.sh
```

---

## 数据格式要求

与实验 01/02/03 共用数据（`MMFineReason-verl-format`），**无需新增字段**。

与 RLSD 不同，VD-RLSD 的 teacher 特权信息来自退化图（运行时构造），不需要 `teacher_prompt` 列。

---

## 待做实验 / 消融计划

### 已计划的对照实验

| 实验 | 关键改动 | 脚本 | 核心假设 |
|---|---|---|---|
| **主方案（baseline）** | noimg, delta_mode=train, wt_mode=rlsd_style | `run_vd_rlsd_paper_exact_mmfinereason_node2_mbsz4.sh` | 保留 RLSD 赏罚机制，用 δ_train 替换 GT 特权信号 |
| **δ_raw 对照** | noimg, delta_mode=**raw**, wt_mode=rlsd_style | `run_vd_rlsd_paper_exact_mmfinereason_node2_mbsz4_δ_raw.sh` | 不翻转符号，直接用视觉依赖度接入 RLSD 公式 |
| **symmetric 对照** | noimg, delta_mode=raw, wt_mode=**symmetric** | `run_vd_rlsd_paper_exact_mmfinereason_node2_mbsz4_symmetric_raw.sh` | 不分对错，统一放大 visual token 的更新幅度 |
| **white 对照** | **white**, delta_mode=train, wt_mode=rlsd_style | `run_vd_rlsd_paper_exact_mmfinereason_node2_mbsz4_white.sh` | 有内容图 vs 空白图，信号是否比 noimg 更精细 |

### 实验动机说明

**δ_raw 对照**

主方案用 δ_train = −δ_raw 是为了"对齐 RLSD 公式语义"，但语义对齐是形式上的：RLSD 的 Δ_t 衡量"teacher 比 student 更确定"，而 δ_raw 衡量"student 比 blind teacher 更依赖视觉"，方向相反但含义不同。直接用 δ_raw 不翻转的含义是：对正样本，放大 visual token 的强化；对负样本，减轻 visual token 的惩罚。这与 δ_train 的语义恰好相反，值得对比哪个更有效。

**symmetric_raw 对照**

wt_mode=symmetric_raw 即 w_t = exp(δ_raw)，不使用 sign(A)，无论对错都放大 visual token 的更新幅度。语义最简单：视觉依赖越强的 token，梯度越大。缺点是负样本的 visual token 也被放大，可能引入噪声。

### 其他待验证的点（暂无脚本）

- **λ 衰减消融**：VD-RLSD 当前 λ=1.0 不衰减；跑 λ=0.5 + 50 步衰减对照（与原始 RLSD 一致）
- **teacher_sync_interval 消融**：noimg 模式 teacher 是纯文本，理论上模型代沟影响更小，interval=50 是否足够
- **δ_raw 阈值过滤**：|δ_raw| < τ 时 w_t=1，只对视觉依赖明显的 token 施加权重，过滤低信噪比 token
- **视觉 grounding 分析**：将 benchmark 题目按视觉依赖程度分组，验证 VD-RLSD 的提升是否集中在视觉依赖题

---

## 实验结果

> 待填写

| Benchmark | VD-RLSD | RLSD@200 | GRPO@400 | 论文 RLSD |
|---|---|---|---|---|
| MathVision | — | — | 51.28 | 52.73 |
| MathVista | — | — | 76.90 | 78.10 |
| MMMU | — | — | 70.09 | 67.22 |
| MathVerse All | — | — | 58.93 | — |
| MMMU_Pro_10c | — | — | 56.71 | — |

---

## 问题记录

### [2026-05-04] 方法主线切换
- 早期版本将主方案设为 `symmetric = exp(Δ_raw)`，强调“视觉 token 不论对错都放大”
- 当前版本改为：**保留 RLSD 原始 `sign(A)` 赏罚机制为主**
- 因此需明确区分：
  - `raw gap`：分析用
  - `training delta`：训练用（符号翻转后接入 RLSD 公式）

### [2026-05-04] 待确认项
- `ray_trainer.py` 当前传入的是 `delta_raw` 还是 `delta_train`
- `compute_vd_rlsd_advantage()` 内部是否已按主方案处理符号
- 脚本默认 `VD_RLSD_WT_MODE` 是否已切到 `rlsd_style`

### [2026-05-05] BUG：Image features and image tokens do not match（训练崩溃）

**现象**

训练启动后 compute_log_prob 阶段崩溃，报错：

```
ValueError: Image features and image tokens do not match: tokens: 4768, features 4767
```

（偶发，不是每条样本都触发。）

**根因分析**

Qwen3-VL 的 `_get_input_embeds` 会统计 `input_ids`（prompt + response 整体拼接）中 `image_token_id`（`151655`，即 `<|image_pad|>`）的总数，然后与 `image_embeds.shape[0]`（视觉编码器实际产出的 feature 数）做比对。

**已通过数据验证排除的原因：**

| 候选原因 | 验证方式 | 结论 |
|---|---|---|
| 模型在 response 里生成了 `<|image_pad|>` | 扫描步骤 1–37 全部 75,776 条 parquet，检查 `responses` 列中 151655 的出现次数 | **排除**：出现次数为零 |
| teacher noimg 路径污染了学生的 `input_ids` | 阅读 `normalize_token_ids()`（`.tolist()` 创建副本）和 `compute_teacher_logprobs_batch()` 源码 | **排除**：操作的是 Python 列表副本，不影响原始 tensor |
| `batch.reorder()` 导致 image 与 token 错位 | 阅读 `protocol.py:DataProto.reorder()` 源码（同步更新 `non_tensor_batch`） | **排除** |

由此可以确定：**多出的那个 `<|image_pad|>` 一定来自 prompt**，而非 response。差值恰好为 1（4768 - 4767），指向某些样本在 prompt 阶段的 token 数与 pixel_values feature 数不一致。

**待验证假设**（需运行 `check_image_pad_mismatch.py`）：

Qwen3-VL image processor 对某些特定图片尺寸/宽高比，tokenizer 嵌入的 `<|image_pad|>` 数量与视觉编码器实际产出的 patch feature 数量之间存在 off-by-1 差异。

验证方法：

```bash
# 在 verl071 conda 环境的开发机上运行
conda activate verl071
cd /lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1/examples/on_policy_distillation_trainer
python check_script/check_image_pad_mismatch.py
```

若输出有 `MISMATCH` 行，则假设成立；同时可得到触发 bug 的具体图片尺寸。

**问题与 noimg/white/GRPO 的关系**：任何训练模式遇到该样本都会崩溃。noimg 0504_train 在第 42 步命中，是随机 shuffle 顺序的偶然；旧版 0504 和 GRPO 运行时只是尚未碰到该样本。

**影响的代码路径**

compute_log_prob 在两条路径都会走到这里：

- **新 worker（active，`trainer.use_legacy_worker_impl=disable`）**：
  `engine_workers.py:compute_log_prob` → `engine/fsdp/transformer_impl.py:forward_step` → `qwen3_vl.py:_get_input_embeds`
- **旧 worker（`fsdp_workers.py`）**：
  `dp_actor.py:_forward_micro_batch` → 最终也走到 `qwen3_vl.py:_get_input_embeds`

**修复**

修复位置：`verl/models/transformers/qwen3_vl.py:_get_input_embeds`

当 `n_image_tokens > n_image_features`（processor off-by-1）时，不再 raise，而是从 mask 末尾裁掉多余的 True 位置，使得 mask 中 True 的数量恰好等于 `n_image_features`：

```python
if n_image_tokens > n_image_features:
    excess = n_image_tokens - n_image_features
    mask_flat = mask.flatten().clone()
    true_indices = mask_flat.nonzero(as_tuple=False).squeeze(-1)
    mask_flat[true_indices[-excess:]] = False
    mask = mask_flat.view_as(mask)
```

`n_image_tokens < n_image_features` 的情况（真正的 feature 缺失错误）仍然 raise。

### [2026-05-08] BUG：VD-RLSD white/black 模式 teacher vLLM triton_mrope CUDA crash

**现象**

使用 `DEGRADATION_MODE=white`（或 `black`）运行 paper-exact 脚本时，teacher vLLM 进程崩溃：

```
IndexKernel.cu: masked_scatter_size_check: Assertion `totalElements <= srcSize` failed.
```

崩溃发生在 `triton_mrope`（teacher vLLM 侧，非 student 侧），进程为 `vLLMHttpServer`。

**根因分析**

vLLM 处理 Qwen3-VL 时，mrope 需要：
- `totalElements`：`sequence_ids`（prompt + response 拼接序列）中 visual token ID（`151652–151656`）的总数
- `srcSize`：图片经 vision encoder 实际产生的 feature 数

两者必须严格相等。

white/black 模式下：
- prompt 部分的 image token 数量与白/黑色图片（相同尺寸）的 feature 数匹配——**这部分正常**
- 但 `sequence_ids` 包含完整的 `prompt + response`。若 student 的 response 中恰好含有 hallucinated 的 visual token（如幻觉产生的 `<|image_pad|>` = 151655），mrope 将其也计入 `totalElements`，导致 `totalElements > srcSize` → crash

注意：`noimg` 模式不受影响，因为它直接从 `prompt_ids` 剥除所有 visual token 并不传图片，mrope 不涉及图片。

**修复**

`verl/experimental/teacher_loop/teacher_manager.py`，white/black 分支末尾添加与 RLSD 分支相同的 response sanitization：将 `sequence_ids[prompt_length:]`（response 部分）中的所有 visual token ID 替换为 `pad_token_id`，防止 mrope 将其误计为图片位置。

对应的 RLSD 分支已有相同逻辑（teacher_manager.py lines 228–246），本次补齐 VD-RLSD 路径。

实际实现为在 `tasks.append(...)` 之前插入通用 response sanitization（universal guard），覆盖所有 teacher 路径（RLSD、VD-RLSD、base），无论 `DEGRADATION_MODE` 取值。

---

### [2026-05-08] BUG：distillation_loss_coef=0.0 时训练崩溃（no_padding_2_padding AssertionError）

**现象**

VD-RLSD paper-exact 模式（`distillation.enabled=True`，`distillation_loss_coef=0.0`）训练到第 49 步崩溃：

```
AssertionError
File "verl/workers/utils/padding.py", in no_padding_2_padding
    assert values.shape[0] == sequence_offsets[-1]
```

崩溃发生在 `verl/trainer/distillation/losses.py`（`compute_distillation_loss_reverse_kl_estimator` 内）。

**根因分析**

`distillation_ppo_loss` 在最终 policy loss 计算时始终执行 `distillation_loss()`，无论 `distillation_loss_coef` 是否为 `0.0`。`distillation_loss()` 内部调用 `no_padding_2_padding(data["teacher_logprobs"], data)`，该函数期望 packed 格式 `(total_tokens, K)`。

但 `teacher_model_manager.compute_logprobs()` 返回的是 padded 格式 `(B, prompt_width + response_width, K)`，`shape[0]` 与 `sequence_offsets[-1]`（packed token 总数）不匹配 → assert 失败。

**修复**

`verl/trainer/distillation/losses.py`，`distillation_ppo_loss` 函数：提前计算 `distillation_loss_coef`，当其为 `0.0` 时跳过 `distillation_loss()` 调用：

```python
if distillation_loss_coef == 0.0:
    distill_loss, distill_metrics = 0.0, {}
else:
    distill_loss, distill_metrics = distillation_loss(config, distillation_config, model_output, data)
```

文件：`verl/trainer/distillation/losses.py`，`distillation_ppo_loss` 函数。

---

### [2026-05-09] BUG：VD-RLSD white/noimg 模式 teacher vLLM deepstack CUDA crash

**现象**

white 模式：第 32 步正常，第 33 步崩溃；noimg 模式：第 39 步附近崩溃。错误表现为：

```
# 初始版本（无 CUDA_LAUNCH_BLOCKING）：错误延迟到下游同步点
torch.AcceleratorError: CUDA error: device-side assert triggered
# 位置：vllm/model_executor/models/qwen3_vl.py:1041
#        hidden_states = hidden_states + deepstack_input_embeds[...]

# 加了 CUDA_LAUNCH_BLOCKING=1 后暴露真实崩溃点：
torch.AcceleratorError: CUDA error: device-side assert triggered
# 位置：vllm/model_executor/models/utils.py:411
#        inputs_embeds.masked_scatter_(is_multimodal.unsqueeze(-1), ...)
# 随后 handle_output 也崩溃（CUDA context 已损坏）→ worker 进程死亡
```

**根因分析**

`_merge_multimodal_embeddings`（`vllm/model_executor/models/utils.py`）里的 `masked_scatter_`：当 `is_multimodal` mask 中 True 的数量（`totalElements`，来自 `input_ids` 中 visual token 数）多于 vision encoder 实际产出的 feature 数（`srcSize`）时，CUDA kernel 触发 `totalElements > srcSize` device-side assert。

由于 CUDA kernel 异步执行，assert 并非立即抛出 Python 异常：
- 不加 `CUDA_LAUNCH_BLOCKING`：pending CUDA error 延迟到下一个同步点（deepstack layer 的加法）才暴露，错误位置是 qwen3_vl.py:1041
- 加了 `CUDA_LAUNCH_BLOCKING=1`：assert 在 masked_scatter_ 处同步抛出，错误位置正确（utils.py:411）——但 CUDA context 已被污染

无论哪种情况，CUDA context 一旦损坏，后续 `handle_output(e)` 里的 CUDA IPC 操作也抛异常 → `worker_busy_loop` 的 except 块外再次抛出未被捕获的异常 → worker 进程死亡 → teacher server 永久宕机。

**修复**

在 `masked_scatter_` 调用**之前**用一次 `is_multimodal.sum().item()`（纯 CPU 计数）做预检查。mismatch 时直接 raise Python ValueError，不进入 `masked_scatter_`，CUDA context 完全不被触碰：

```python
num_expected_tokens = is_multimodal.sum().item()
if flattened.shape[0] != num_expected_tokens:
    raise ValueError(...)   # 纯 Python，CUDA context 保持干净
inputs_embeds.masked_scatter_(...)
```

vLLM 的 `asyncio.gather(..., return_exceptions=True)` 捕获 ValueError → 该样本返回 zero logprobs → teacher server **不崩溃，训练继续**。

性能代价：每张图片一次 `.item()` sync（≈ 0.1ms），rollout 阶段约 64 次，合计几 ms/step，可忽略。

文件：`/lpai/volumes/base-4o-lx-my/zhenglihao/env/conda/envs/verl071/lib/python3.12/site-packages/vllm/model_executor/models/utils.py`，`_merge_multimodal_embeddings` 函数。

> **坑记录（2026-05-09）**：
> 1. 曾尝试在 `qwen3_vl.py` 顶部加 `CUDA_LAUNCH_BLOCKING=1`。该环境变量使每个 CUDA kernel 都变成同步执行（vLLM 每次 forward 数百到数千个 kernel），rollout 和 teacher 全部受影响，训练时间直接翻倍。应去掉，不要用这个方案。
> 2. 曾尝试只改 except 块（不加预检查，不加 CUDA_LAUNCH_BLOCKING）：没有 CUDA_LAUNCH_BLOCKING 时，masked_scatter_ 的 assert 异步触发，try-except 早已退出捕获不到，async CUDA error 在下游暴露 → context 损坏 → worker 死亡。except 块方案**必须依赖** CUDA_LAUNCH_BLOCKING，而 CUDA_LAUNCH_BLOCKING 代价太大，所以此方案不可用。
> 3. 最终方案：预检查（一次 `.item()` sync/image）+ 去掉 CUDA_LAUNCH_BLOCKING，性能与原始持平。

---

VD-RLSD 与 RLSD 共享同一套 teacher 同步机制。

### 背景

VD-RLSD teacher 用退化图像做 forward，若 teacher 权重永远冻结在 step 0，随学生进化会产生"模型代沟"噪声（frozen brain），污染视觉退化信号 Δ_t。与 RLSD 论文一样，teacher 应每 10 步从 actor 同步一次权重。

### 实现

`ray_trainer.py` 中训练循环的 teacher sync 条件已扩展为同时覆盖 `rlsd` 和 `vd_rlsd`：

```python
if (
    self.config.algorithm.adv_estimator in ("rlsd", "vd_rlsd")
    and self.teacher_model_manager is not None
    and self.distillation_config is not None
):
```

其余实现（`load_weights_from_hf`、`sync_weights_from_checkpoint`、NFS 临时 checkpoint 路径）与 RLSD 完全共用，详见 `03_rlsd.md` §Teacher 定期同步。

### 脚本

新脚本：`run_vd_rlsd_paper_exact_mmfinereason_node2_mbsz4.sh`

与旧脚本的差异：`distillation.enabled=True`、`enable_resource_pool=False`（teacher 进入 global_pool 与 rollout 时分复用）、`distillation_loss_coef=0.0`、`rlsd_teacher_sync_interval=10`、`rollout.gpu_memory_utilization=0.5`、`teacher.gpu_memory_utilization=0.3`。
```