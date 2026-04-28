# 实验 02：GRPO + OPD(self)

> **规划此实验前已阅读 `RLSD_README.md`** ✓
>
> 对应论文方法：论文 Table 2 中的 **GRPO+OPSD** baseline（§5.1）

---

## 实验动机

在跑完整 RLSD 之前，先跑这个 baseline 的目的：

1. **验证数据和训练流程**：确认 MMFineReason 数据预处理、verl 训练管道、reward 计算均正常
2. **建立对比基线**：给后续 RLSD 实验提供参照点
3. **验证论文中 GRPO+OPSD 结论**：论文显示 GRPO+OPSD avg=52.91，低于 GRPO 的 53.86，负向结果也值得复现确认

### 与论文 GRPO+OPSD 的差异

论文 GRPO+OPSD 的 teacher 是**同模型 + 条件化于答案 r**（真正的 OPSD）。

本实验的 teacher 是**同模型 frozen copy，不传入答案 r**，因此：
- 严格来说是 **GRPO + OPD(self)**，不是 GRPO+OPSD
- Teacher 不含特权信息 → K1 loss 初始≈0，随 student 训练偏离 frozen teacher 而增大
- 效果等价于 GRPO + "KL 惩罚偏离初始权重"

要实现真正的 GRPO+OPSD，需修改 teacher inference pipeline，在 teacher prompt 中加入 answer r。

---

## 环境与数据

| 项目 | 内容 |
|---|---|
| 模型 | `/lpai/dataset/zhenglihao-model/0-1-2/Qwen3-VL-8B-Instruct` |
| 原始数据 | MMFineReason-SFT-123K（18 个 parquet shard，共 122,603 条） |
| 预处理后数据 | `/lpai/volumes/base-4o-lx-my/zhenglihao/data/OPD/MMFineReason-verl-format/` |
| 训练脚本 | `run_grpo_opd_self_mmfinereason.sh` |
| 预处理脚本 | `prepare_mmfinereason.py` |

### 数据字段说明

原始数据关键字段：

| 字段 | 含义 | 本实验用法 |
|---|---|---|
| `question` | 含 `<image>` 的问题文本 | student/teacher prompt |
| `answer` | 最终答案（数字或字母） | `reward_model.ground_truth`，GRPO reward 来源 |
| `image` | 图片 bytes | 多模态输入 |
| `qwen3vl_235b_thinking_response` | 235B 模型推理链 | 本实验**未使用**（OPSD 用，RLSD 不用） |
| `pass_rate` | 模型通过率（均为 0.0） | 已确认为纯难样本集 |

---

## 超参配置

### 来自论文 §5.1

| 参数 | 论文值 | 本实验 | 说明 |
|---|---|---|---|
| Learning rate | 1e-6 | 1e-6 | ✓ 一致 |
| Rollouts per prompt (G) | 8 | 8 | ✓ 一致 |
| Max prompt length | 4096 | 4096 | ✓ 一致 |
| Max response length | 4096 | 4096 | ✓ 一致 |
| ε_low (GRPO clip) | 0.2 | 0.2 | ✓ 一致 |
| ε_high (GRPO clip) | 0.28 | 0.28 | ✓ 一致 |
| KL penalty | 无 | 无（`use_kl_in_reward=False`） | ✓ 一致 |
| Entropy reg | 无 | 无 | ✓ 一致 |
| Batch size | 256 | **256** | 梯度累积（32 步，micro_bsz=1/GPU）|
| **Training steps** | **400** | **400** | 论文 GRPO+OPSD 跑 400 步；RLSD 只需 200 步即可超越 |
| Hardware | 4×8×H200 | 1×8×H200 | — |

### 本实验特有

| 参数 | 值 | 说明 |
|---|---|---|
| `use_task_rewards` | True | GRPO loss 启用，方向由正确性决定 |
| `use_policy_gradient` | True | K1 蒸馏作 policy gradient 信号 |
| `distillation_loss_coef` | 0.5 | 论文 λ_init=0.5 |
| `loss_mode` | k1 | `log π_student - log π_teacher` |
| Teacher 模型 | 同 8B | frozen copy，无特权信息 r |

---

## 启动方法

**Step 1：预处理数据（只需一次）**

```bash
cd /lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1

python3 examples/on_policy_distillation_trainer/prepare_mmfinereason.py \
    --input_dir /lpai/dataset/zhenglihao-data/0-1-1/MMFineReason-SFT-123K-Qwen3-VL-235B-Thinking/data \
    --output_dir /lpai/volumes/base-4o-lx-my/zhenglihao/data/OPD/MMFineReason-verl-format
```

**Step 2：启动训练**

```bash
bash examples/on_policy_distillation_trainer/run_grpo_opd_self_mmfinereason.sh
```

**Checkpoint 位置**

```
/lpai/volumes/.../verl_checkpoints/rlsd_paper_reproduction/grpo_opd_self/model-Qwen3-VL-8B-Instruct/mmfinereason/
```

---

## 监控指标

训练过程中重点关注（TensorBoard / console log）：

| 指标 | 正常预期 | 异常信号 |
|---|---|---|
| `train/reward` | 稳定上升 | 震荡或下降 |
| `train/kl` | K1 从 0 缓慢增大 | 爆炸性增大（>10）|
| `distillation/loss` | 与 reward 同向变化 | 持续为负或跑飞 |
| `train/entropy` | 缓慢下降但不崩塌 | 快速趋近 0（entropy collapse）|
| `val/reward_score` | 每 5 步记录，跟踪趋势 | 早期达峰后下降（OPSD 退化特征）|

若出现 OPSD 退化特征（val reward 早期达峰后下降），说明 K1 distillation 信号带来了负面影响，参考论文 §3 的分析。

---

## Reward 函数

`data_source='MMFineReason'` → 路由到 `geo3k.compute_score`（见 `verl/utils/reward_score/__init__.py`）

```
score = 0.9 × acc_reward + 0.1 × format_reward
```

| 分量 | 实现 | 说明 |
|---|---|---|
| `acc_reward` | `mathruler.grade_answer(extract_boxed(pred), gt)` | 从 `\boxed{}` 提取后做数值/表达式等价比较 |
| `format_reward` | 正则匹配 `<think>.*</think>.*\boxed{.*}` | 与 thinking instruction 要求一致 |

选择 geo3k 而非 math_dapo 的原因：math_dapo 默认用 `Answer:` 正则提取答案，不认识 `\boxed{}`，会导致得分全为 -1。

**已知局限**：`mathruler` 是几何库，对多选题（A/B/C/D）或纯文字答案处理行为未知。训练时需关注 reward 分布，若大量样本得 0 则可能是打分问题。

---

## 实验结果

> 待填写

| 步数 | val reward | 备注 |
|---|---|---|
| — | — | — |

**最终评估**（论文使用 MMMU / MathVista / MathVision / ZeroBench / WeMath）：

| Benchmark | 本实验 | 论文 GRPO+OPSD | 论文 GRPO |
|---|---|---|---|
| MMMU | — | 63.22 | 65.11 |
| MathVista | — | 75.90 | 76.20 |
| MathVision | — | 48.52 | 48.82 |
| ZeroBench | — | 22.16 | 22.60 |
| Wemath | — | 54.76 | 56.57 |
| **Avg** | — | **52.91** | **53.86** |

---

## 问题记录

### BUG-01：parquet 写入格式不兼容（ArrowNotImplementedError）

**现象**

```
pyarrow.lib.ArrowNotImplementedError: Nested data conversions not implemented
for chunked array outputs
```

**根因**

原始 `prepare_mmfinereason.py` 使用 `pandas.DataFrame.to_parquet()` + `np.array(dtype=object)`，
写出的 parquet schema 与 `datasets.load_dataset("parquet", ...)` 不兼容。

**修复**

改用 `datasets.load_dataset()` → `dataset.map(features=OUTPUT_FEATURES)` → `dataset.to_parquet()`，
并定义显式 `OUTPUT_FEATURES`（HuggingFace `Features` 类型），确保 schema 一致。

---

### BUG-02：reward 函数未注册（NotImplementedError）

**现象**

```
NotImplementedError: Reward function is not implemented for data_source='MMFineReason'
```

**根因**

`verl/utils/reward_score/__init__.py` 没有 `'MMFineReason'` 的 case。

**修复**

将 `"MMFineReason"` 加入 `geo3k` 分支：

```python
elif data_source in ["hiyouga/geometry3k", "MMFineReason"]:
    from . import geo3k
    res = geo3k.compute_score(solution_str, ground_truth)
```

选择 `geo3k` 而非 `math_dapo` 的原因：`math_dapo` 默认用 `Answer:\s*` 正则，
不识别 `\boxed{}`，会导致所有样本得分为 -1。`geo3k` 使用 `extract_boxed_content`，
与 thinking instruction 要求的输出格式完全匹配。

**已知局限**：`mathruler` 以几何题为基准开发，对 MCQ（A/B/C/D）或纯文字答案的处理
行为未知，训练时需监控 reward 分布。

