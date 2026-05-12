# 实验 04：VD-RLSD 紧急修复与下一步行动计划

> **Last updated**: 2026-05-06
> **当前阶段**: P0 + P1 已实现，待运行验证
> **前置结论**: 原始 RLSD 框架由于 Teacher 权重冻结，导致 $\Delta_t$ 信号被”模型代沟”严重污染，致使 RLSD 性能反而低于纯 GRPO。由于 VD-RLSD 建立在该框架之上，必须优先修复地基。

---

## 核心病因总结

1. **Teacher 权重代沟 (The “Frozen Brain” Problem)**：
   Teacher 进程当前处于冻结状态（Step 0 权重），而 Student（Actor）在不断更新。随着训练进行（如 Step 50 后），两者的 KL 散度急剧拉大。此时 $\Delta_t = \log P_T - \log P_S$ 测量的不再是”视觉退化特征”，而是”旧模型与新模型的差距”，导致所有 Token 的 Advantage 失去精细调节意义。
2. **截断率失控 (Clip Rate Explosion)**：
   由于上述权重漂移，$\Delta_t$ 的绝对值极易过大，导致大量的 $w_t$ 触发 $1 \pm \epsilon_w$（0.8 或 1.2）的强硬截断。RLSD 的 Token 级别信用分配退化为粗暴的常量加减。

---

## 行动清单（按优先级排序）

### ✅ [P0] 架构极简重构：废弃独立 Teacher，改用 Actor 本地二次 Forward
**状态：已实现**

**动机**：VD-RLSD 的 teacher 和 student 只是图像输入不同、权重应该完全一样，不需要独立 vLLM teacher 进程。

**实施方案**：
1. **`distillation.enabled=False`** — 彻底停用 vLLM Teacher 进程，释放 4 GPU
2. **新增 `_compute_vd_degraded_log_prob()`** — 在 Actor 上用当前权重做第二次 forward，将 `pixel_values` 替换：
   - `noimg` / `black` → `torch.zeros_like(pixel_values)`
   - `white` → `torch.ones_like(pixel_values)`
3. **结果存为 `teacher_logprobs`** — shape `(batch, response_length)`，与现有 `compute_advantage` VD-RLSD 分支兼容
4. **向后兼容**：若 `teacher_logprobs` 已由旧 streaming teacher 填充（`distillation.enabled=True`），则跳过本地 forward

**改动文件**：
| 文件 | 改动 |
|---|---|
| `verl/trainer/config/algorithm.py` | 新增 `vd_rlsd_degradation_mode: str = “noimg”` |
| `verl/trainer/config/ppo_trainer.yaml` | 新增 `vd_rlsd_degradation_mode: “noimg”` |
| `verl/trainer/ppo/ray_trainer.py` | 新增 `_compute_vd_degraded_log_prob()` 方法；训练循环中在 `old_log_probs` 计算后、`adv` 计算前插入调用 |
| `run_vd_rlsd_localfwd_mmfinereason_node2_mbsz4.sh` | 新脚本，`distillation.enabled=False`，`STUDENT_GPUS_PER_NODE=8` |

**优势**：
- 权重 100% 同步，彻底消除 frozen brain
- 节省 4 GPU（原 teacher 进程占用）
- 无异步通信，工程复杂度大幅降低

**代价**：
- compute_log_prob 阶段多一次 actor forward（约 +50% 时间，但比 vLLM teacher 更稳定）

---

### ✅ [P1] 监控补全：在 Tensorboard/Wandb 中打点关键指标
**状态：已实现**

**改动文件**：
| 文件 | 改动 |
|---|---|
| `verl/trainer/ppo/core_algos.py` | `compute_vd_rlsd_advantage()` 新增 `metrics_out` 参数，写入 `delta_train_mean`、`delta_train_std`、`wt_clip_rate` |
| `verl/trainer/ppo/ray_trainer.py` | `compute_advantage()` 新增 `metrics_out` 参数；训练循环收集结果，以 `vd_rlsd/` 前缀上报 metrics |

**指标含义**：
- `vd_rlsd/delta_train_mean`：$\Delta_t^{\text{train}}$ 均值，反映视觉退化信号强度
- `vd_rlsd/delta_train_std`：$\Delta_t^{\text{train}}$ 标准差，反映信号分布
- `vd_rlsd/wt_clip_rate`：被 clip 到边界的 token 比例，**正常预期 10%~30%；超过 50% 说明 Δ 过大需要 Temperature 缩放**

---

### 🔍 [P2] Phase A：机制前置验证（待做）
不要急着跑完整的 200 步 RL，先拿少量样本跑一次前向，验证”视觉退化”假设是否成立。

**实施方案**：
1. 挑出几个包含”视觉词”（如 red, square, left）和”逻辑词”（如 therefore, answer is 42）的典型 Rollout 样本。
2. 按照 P0 的方法，跑出正常 Logprob 和无图 Logprob。
3. **必须看到的结果**：
   - 视觉词：$\Delta_t^{\text{raw}} = \log P_S - \log P_T > 0$（且差值较大）
   - 逻辑词：$\Delta_t^{\text{raw}} \approx 0$

---

## 公式与符号约定检查碑

- **Raw Gap (分析用)**：$\Delta_t^{\text{raw}} = \log P_S(y_t | \text{Image}) - \log P_T(y_t | \text{NoImage})$
- **Training Delta (训练用)**：$\Delta_t^{\text{train}} = -\Delta_t^{\text{raw}}$
- **RLSD Weight (乘数因子)**：$w_t = \exp(\operatorname{sign}(A) \cdot \Delta_t^{\text{train}})$

*(确认：如果 $A>0$ 且该词极度依赖视觉 ($\Delta_{\text{raw}}>0$, $\Delta_{\text{train}}<0$)，那么 $w_t = \exp(-|X|) < 1$，与原始 RLSD 对齐！如果需要放大该词的贡献，应切为 `symmetric` 变体验证。)*

---

## 运行方法

```bash
# 主方案（noimg，rlsd_style权重）
DEGRADATION_MODE=noimg \
VD_RLSD_WT_MODE=rlsd_style \
bash run_vd_rlsd_localfwd_mmfinereason_node2_mbsz4.sh

# 对比：不同退化条件
DEGRADATION_MODE=black \
VD_RLSD_WT_MODE=rlsd_style \
bash run_vd_rlsd_localfwd_mmfinereason_node2_mbsz4.sh

# 对比：不同权重机制
DEGRADATION_MODE=noimg \
VD_RLSD_WT_MODE=symmetric \
bash run_vd_rlsd_localfwd_mmfinereason_node2_mbsz4.sh
```


---

## 核心病因总结

1. **Teacher 权重代沟 (The "Frozen Brain" Problem)**：
   Teacher 进程当前处于冻结状态（Step 0 权重），而 Student（Actor）在不断更新。随着训练进行（如 Step 50 后），两者的 KL 散度急剧拉大。此时 $\Delta_t = \log P_T - \log P_S$ 测量的不再是“视觉退化特征”，而是“旧模型与新模型的差距”，导致所有 Token 的 Advantage 失去精细调节意义。
2. **截断率失控 (Clip Rate Explosion)**：
   由于上述权重漂移，$\Delta_t$ 的绝对值极易过大，导致大量的 $w_t$ 触发 $1 \pm \epsilon_w$（0.8 或 1.2）的强硬截断。RLSD 的 Token 级别信用分配退化为粗暴的常量加减。

---

## 行动清单（按优先级排序）

### 🚨 [P0] 架构极简重构：废弃独立 Teacher，改用 Actor 本地二次 Forward
**（针对 VD-RLSD 的终极解决方案，完全绕过复杂的分布式权重同步）**

- **动机**：VD-RLSD 的核心是不看图（NoImage）或看黑白图，它**不需要**标准答案（特权信息）作为输入，这就意味着 Teacher 和 Student 的文本 Prompt 是一模一样的，仅仅是图像输入不同。
- **实施方案**：
  1. **移除 vLLM Teacher 进程**：彻底停用 `experimental/teacher_loop` 及其繁琐的异步通信代码，这样再也不会有 Teacher 端 OOM、TMA 崩溃等工程 Bug。
  2. **Actor 内部双算**：在 PPO 的 Actor 节点计算 Logprob 时（即 Student 计算 $P_S$ 的地方），直接复制一份当前 Batch 的数据。
  3. **图像退化掩码**：将这份复制数据中的 `pixel_values` 替换为零矩阵（Black），或者直接截断/替换 `image_pad` 的注意力掩码（NoImage）。
  4. **二次 Forward**：用**当前完全相同的权重**，对退化后的数据再做一次 `forward` 拿到退化版的 Logprob（即 $P_T$）。
  5. **计算 $\Delta$**：在本地直接相减 `delta_train = pt_logprob - ps_logprob`。
- **优势**：保证权重 100% 同步，通信开销为 0，工程复杂度大幅降低，且完全契合“自身视觉退化”的实验动机。

### ⚡ [P1] 监控补全：在 Wandb 中打点关键指标
即使 P0 修复，也必须监控 RLSD 乘数因子是否真的在发挥作用。

- **实施方案**：
  在 `compute_vd_rlsd_advantage` 中增加以下 Logging：
  - `delta_train_mean`: $\Delta_t^{	ext{train}}$ 的平均值
  - `delta_train_max` / `delta_train_min`: 监控是否出现极端异常值
  - `wt_clip_rate`: 被 `clip(w_t, 1-eps, 1+eps)` 截断的 token 占比。**正常预期应在 10%~30% 之间。如果高达 50%+，说明 $\Delta$ 缩放系数有问题，需要额外加 Temperature 除以 T。**

### 🔍 [P2] Phase A：机制前置验证（Logprob 差异分析）
不要急着跑完整的 200 步 RL，先拿少量样本跑一次前向，验证“视觉退化”假设是否成立。

- **实施方案**：
  1. 挑出几个包含“视觉词”（如 red, square, left）和“逻辑词”（如 therefore, answer is 42）的典型 Rollout 样本。
  2. 按照 P0 的方法，跑出正常 Logprob 和 无图 Logprob。
  3. **必须看到的结果**：
     - 视觉词：$\Delta_t^{	ext{raw}} = \log P_S - \log P_T > 0$ （且差值较大，说明原图确实提供了关键信心）。
     - 逻辑词：$\Delta_t^{	ext{raw}} pprox 0$ （看不看图不影响该词生成的概率）。

---

## 公式与符号约定检查碑

**必须在代码中严格审查以下逻辑是否一致**：

- **Raw Gap (分析用)**：$\Delta_t^{	ext{raw}} = \log P_S(y_t | Image) - \log P_T(y_t | NoImage)$
- **Training Delta (训练用)**：$\Delta_t^{	ext{train}} = -\Delta_t^{	ext{raw}}$
- **RLSD Weight (乘数因子)**：$w_t = \exp(\operatorname{sign}(A) \cdot \Delta_t^{	ext{train}})$

*(确认：如果 $A>0$ 且该词极度依赖视觉 ($\Delta_{raw}>0$, $\Delta_{train}<0$)，那么 $w_t = \exp(-|X|) < 1$，与原始 RLSD 对齐！如果需要放大该词的贡献，应切为 `symmetric` 变体验证。)*
