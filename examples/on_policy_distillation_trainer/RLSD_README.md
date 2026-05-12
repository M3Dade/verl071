# RLSD: RLVR with Self-Distillation

复现论文 [Self-Distilled RLVR (arXiv:2604.03128)](https://arxiv.org/abs/2604.03128) 的说明文档。

---

## 论文核心思想

### 背景：三种训练范式的对比

| 方法 | Trajectory | 信号密度 | 泄漏风险 | 方向来源 |
|---|---|---|---|---|
| GRPO (RLVR) | On-policy | 弱（序列级） | 无 | 环境奖励 |
| OPD | On-policy | 丰富（token 级） | 无 | Teacher |
| OPSD | On-policy | 丰富（token 级） | **严重** | Teacher |
| **RLSD (本文)** | On-policy | 丰富（token 级） | **无** | **环境奖励** |

**OPSD 为什么失败？** 论文证明（Theorem 1）：当 teacher 和 student 存在信息不对称时（teacher 能看到参考答案 r，student 不能），OPSD 目标函数存在一个不可消除的互信息下界 $I(Y_t; R \mid X, Y_{<t}) > 0$，导致梯度中含有 r 特定偏差，模型在推理时会泄漏看不见的参考答案。

**RLSD 的解法**：不做分布匹配（distribution matching），而是把 teacher/student 概率比作为 **token 级 credit 权重**，让环境奖励（正确性）独占方向控制权。

---

## RLSD 算法

### 核心公式（Algorithm 1）

**Step 1：On-policy rollout（无特权信息）**

```
y^(i) ~ π_θ(· | x)       # student 模式，不知道答案 r
```

**Step 2：序列级 advantage（来自验证器）**

```
A^(i) = (R(x, y^(i)) - μ_G) / σ_G
```

**Step 3：Token 级 credit via 自蒸馏（单次额外前向）**

```
Δ_t = sg( log π_θ(y_t | x, r, y_{<t})    ← teacher 模式（加入答案 r）
         - log π_θ(y_t | x,    y_{<t}) )  ← student 模式

w_t = exp( sign(A) · Δ_t )    ← 证据比率 P_T/P_S 或 P_S/P_T

Â_t = A · ((1-λ) + λ · clip(w_t, 1-ε_w, 1+ε_w))
```

**Step 4：策略更新**

```
L_RLSD(θ) = E[ 1/G Σ_i  1/|y^(i)| Σ_t  min(ρ_t·Â_t, clip(ρ_t, 1-ε, 1+ε)·Â_t) ]
```

### 直觉理解

`w_t` 是一个**贝叶斯证据比率**（Theorem 4）：

- `w_t > 1`：生成 token `y_t` 增强了"轨迹通向正确答案"的后验信心 → 若 A>0 则放大奖励
- `w_t < 1`：生成 `y_t` 削弱后验信心 → 若 A>0 则缩小奖励（该 token 不那么关键）
- `w_t = 1`：token `y_t` 与答案无关（如连接词"therefore"）→ baseline advantage

关键保证：`w_t > 0` 恒成立，因此 `sign(Â_t) = sign(A)` 永远不变。环境奖励决定方向，teacher 只调节大小。

### 2×2 信用分配矩阵

| | Δ_t > 0（answer-teacher 支持该 token） | Δ_t < 0（answer-teacher 不支持该 token） |
|---|---|---|
| **A > 0（答对）** | w_t > 1，放大奖励——"大功臣" | w_t < 1，减小奖励——"废话弯路" |
| **A < 0（答错）** | w_t < 1，减小惩罚——"无辜的好词" | w_t > 1，放大惩罚——"罪魁祸首" |

这个矩阵成立的前提：**Δ_t 和 A 处于同一语义空间（都描述"正确性"）。**

- `A`：这条轨迹对不对（序列级）
- `Δ_t`：answer-conditioned teacher 对这个 token 的支持程度（token 级正确性证据）
- `sign(A) · Δ_t`：把两层正确性信号相乘，方向一致时放大，方向相反时缩小

公式因此实现了：**保护无辜的好词，重锤罪魁祸首。**

---

## 与 run_qwen3_vl_geo3k.sh 的对比

`run_qwen3_vl_geo3k.sh` 实现的是 **PG-style OPD**（Thinking Machines 博客方案）：

```
reward = -KL_distillation = log π_teacher - log π_student   (K1 estimator)
```

teacher 是**外部更大模型**（4B→2B），task reward 关闭（`use_task_rewards=False`）。

RLSD 的关键区别：

| 维度 | PG-OPD (run_qwen3_vl_geo3k.sh) | RLSD |
|---|---|---|
| Teacher 来源 | 外部大模型（独立推理） | 同一模型 + 答案 r（自蒸馏） |
| 方向信号 | 负 KL 蒸馏损失 | GRPO 环境奖励（正确性） |
| Task reward | 关闭 | **开启** |
| 组合方式 | 蒸馏即 advantage | **乘法调制** GRPO advantage |
| 特权信息 | 无（teacher 和 student 同输入） | 仅最终答案 r（无推理链） |

---

## verl 现有代码分析

### distillation 框架的工作流程

```
distillation_ppo_loss() [losses.py:161]
  │
  ├─ [use_policy_gradient=True]  → K1 loss 取负作为 advantage
  │    advantages = -distillation_losses.detach()
  │    → policy_loss_fn(advantages=...) [vanilla PPO]
  │
  └─ [use_task_rewards=True]     → 加上 GRPO task reward loss
       total = grpo_loss + distill_loss * coef   ← 加法组合
```

### RLSD 需要的 vs verl 现有支持

| RLSD 需要 | verl 0.7.1 现状 | Gap |
|---|---|---|
| GRPO 环境奖励提供方向 | ✓ `use_task_rewards=True` | — |
| 同模型 teacher + 答案 r | 部分支持（OPD 框架，需同路径配置） | 数据需含 r |
| Token 级 **乘法** advantage 调制 | ✗ 只有加法组合 | **需实现** |
| λ 线性衰减调度 | ✗ | **需实现** |
| Teacher 每 10 步同步 student | ✗ | **需实现** |

### 现有框架能近似的部分

**GRPO+OPSD**（论文中的 baseline）可直接运行：

```
total_loss = grpo_loss + λ · KL_distillation_loss
```

这是加法组合，论文 Table 2 结果比 RLSD 差 3.27 个点（因为 KL loss 无界、scale 不匹配）。

---

## 脚本使用

### 环境变量

```bash
export DATA_PATH=/path/to/your/data    # 包含 geo3k/train.parquet, geo3k/test.parquet
```

### 模式一：纯 GRPO baseline（论文对照组）

```bash
MODE=grpo_baseline bash run_rlsd_geo3k.sh
```

复现论文 Table 2 中的 GRPO 结果（序列级 uniform advantage，无蒸馏）。

### 模式二：GRPO+OPSD 近似（论文另一 baseline，最接近 RLSD 的现有实现）

```bash
MODE=grpo_opsd bash run_rlsd_geo3k.sh
```

Teacher = 同一模型（自蒸馏），GRPO direction + KL 加法组合。可用于对比实验。

---

## 实现完整 RLSD 需要的代码改动

### 1. `verl/trainer/ppo/core_algos.py`：新增 RLSD advantage estimator

```python
@register_adv_est(AdvantageEstimator.RLSD)
def compute_rlsd_advantage(
    token_level_rewards: torch.Tensor,   # GRPO 环境奖励
    delta_t: torch.Tensor,               # log P_T - log P_S，来自自蒸馏
    response_mask: torch.Tensor,
    index: np.ndarray,
    lambda_coef: float = 0.5,            # 当前 λ（外部 decay 后传入）
    eps_w: float = 0.2,                  # ε_w
    **kwargs,
):
    # Step 1: GRPO 序列级 advantage（与标准 GRPO 相同）
    grpo_advantages, returns = compute_grpo_outcome_advantage(
        token_level_rewards, response_mask, index, **kwargs
    )

    # Step 2: token 级证据权重
    sign_A = grpo_advantages.sign()                          # shape (bs, seq_len)
    w_t = torch.exp(sign_A * delta_t)                        # 证据比率
    w_t_clipped = torch.clamp(w_t, 1 - eps_w, 1 + eps_w)

    # Step 3: 混合调制（λ 线性衰减由 trainer 控制）
    A_hat = grpo_advantages * ((1 - lambda_coef) + lambda_coef * w_t_clipped)

    return A_hat, returns
```

### 2. `verl/workers/config/distillation.py`：新增 RLSD 配置

```python
@dataclass
class RLSDConfig(BaseConfig):
    enabled: bool = False
    lambda_init: float = 0.5          # λ 初始值
    lambda_decay_steps: int = 50      # λ 线性衰减到 0 的步数
    eps_w: float = 0.2                # clip bound ε_w
    teacher_sync_interval: int = 10   # 每 N 步同步 teacher 参数
```

### 3. Distillation worker：输出 `delta_t` 而非只输出 loss

当前框架将 `log P_T - log P_S`（K1 loss）直接作为 reward 传给 policy gradient。RLSD 需要将其作为 per-token 权重传给 advantage estimator（在 actor 端使用，而非 critic/reward 端）。

### 4. Teacher 参数同步

论文 §5.1："teacher model parameters are synchronized with the student model every 10 training steps and kept frozen in between."

当前 OPD 框架 teacher 是静态外部模型。RLSD 需要在 `ray_trainer.py` 的训练循环中加入定期同步。

### 5. 数据格式

Teacher 需要在 prompt 中看到 ground-truth answer r。Geo3k 数据集自带答案字段，需在数据预处理中将答案拼接到 teacher 的 prompt（但不出现在 student 的 prompt 中）。

论文原文："RLSD requires only the final ground-truth answer without any reasoning trace."

---

## 论文实验设置速查

| 参数 | 值 |
|---|---|
| 模型 | Qwen3-VL-8B-Instruct |
| 训练数据 | MMFineReason-123K（难样本过滤后的 MMFineReason-1.8M 子集） |
| 验证集 | MMMU, MathVista, MathVision, ZeroBench, WeMath |
| Max context | 8192（prompt 4096 + response 4096） |
| Batch size | 256 |
| Rollouts per prompt (G) | 8 |
| Learning rate | 1e-6 |
| GRPO clipping | ε_low=0.2, ε_high=0.28 |
| KL penalty | 无 |
| Entropy reg | 无 |
| λ 初始值 | 0.5 |
| λ decay 步数 | 50 |
| ε_w | 0.2 |
| Teacher sync 间隔 | 10 steps |
| 硬件 | 4 节点 × 8×H200 (140GB) |

---

## 论文主要结论（Table 2，Qwen3-VL-8B）

| Method | MMMU | MathVista | MathVision | ZeroBench | Wemath | Avg |
|---|---|---|---|---|---|---|
| Base LLM | 62.44 | 73.80 | 47.37 | 19.76 | 54.10 | 51.49 |
| GRPO | 65.11 | 76.20 | 48.82 | 22.60 | 56.57 | 53.86 |
| OPSD | 63.82 | 75.10 | 47.53 | 21.06 | 54.95 | 52.49 |
| GRPO+OPSD | 63.22 | 75.90 | 48.52 | 22.16 | 54.76 | 52.91 |
| **RLSD** | **67.22** | **78.10** | **52.73** | 24.85 | **58.00** | **56.18** |

RLSD 在 200 步就超过了 GRPO 跑 400 步的结果，且无 OPSD 的后期退化问题。
