# 实验 01：GRPO Baseline

> **规划此实验前已阅读 `RLSD_README.md`** ✓
>
> 对应论文方法：论文 Table 2 中的 **GRPO** baseline（§5.1）

---

## 实验动机

- 建立最干净的参照基线：纯 GRPO，无任何蒸馏
- 对应论文 GRPO 结果（avg=53.86），用于与后续 GRPO+OPD(self) 和 RLSD 对比
- 验证 verl 训练流程、数据、reward 函数本身是否工作正常

---

## 超参配置

与实验 02 完全相同，唯一区别：**不启用 distillation**。

| 参数 | 值 |
|---|---|
| `distillation.enabled` | False |
| 其余超参 | 同实验 02 |

---

## 训练脚本

`run_grpo_baseline_mmfinereason.sh`

---

## 启动方法

**Step 1：数据预处理**（已完成则跳过，与实验 02 共用数据）

```bash
python3 examples/on_policy_distillation_trainer/prepare_mmfinereason.py \
    --input_dir /lpai/dataset/zhenglihao-data/0-1-1/MMFineReason-SFT-123K-Qwen3-VL-235B-Thinking/data \
    --output_dir /lpai/volumes/base-4o-lx-my/zhenglihao/data/OPD/MMFineReason-verl-format
```

**Step 2：启动训练**

```bash
bash examples/on_policy_distillation_trainer/run_grpo_baseline_mmfinereason.sh
```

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

**已知局限**：`mathruler` 是几何库，对多选题（A/B/C/D）或纯文字答案处理行为未知。训练时需关注 reward 分布，若大量样本得 0 则可能是打分问题。

---

## 实验结果

> 待填写

| Benchmark | 本实验 | 论文 GRPO |
|---|---|---|
| MMMU | — | 65.11 |
| MathVista | — | 76.20 |
| MathVision | — | 48.82 |
| ZeroBench | — | 22.60 |
| Wemath | — | 56.57 |
| **Avg** | — | **53.86** |

---

## 问题记录

**BUG-01：parquet schema 不兼容（已修复）**

症状：`pyarrow.lib.ArrowNotImplementedError: Nested data conversions not implemented for chunked array outputs`

原因：`prepare_mmfinereason.py` 原版用 `pandas.DataFrame.to_parquet()` + `np.array(dtype=object)` 写数据，verl 用 `datasets.load_dataset("parquet", ...)` 读取时 schema 不兼容。

修复：改为 `datasets.Dataset.from_list()` + `dataset.to_parquet()`，与 geo3k 预处理脚本一致。需重新跑预处理。

---

**BUG-02：reward 函数未注册（已修复）**

症状：`NotImplementedError: Reward function is not implemented for data_source='MMFineReason'`

原因：`verl/utils/reward_score/__init__.py` 没有 `MMFineReason` 的处理分支。

修复：在 `__init__.py` 中将 `MMFineReason` 路由到 `geo3k.compute_score`。选择 geo3k 而非 math_dapo 的原因见上方 Reward 函数章节。
