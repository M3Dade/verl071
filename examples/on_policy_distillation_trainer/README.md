# RLSD 论文复现实验

复现论文 **Self-Distilled RLVR**（[arXiv:2604.03128](https://arxiv.org/abs/2604.03128)）的实验记录。

---

## ⚠️ 实验规范：每次计划实验前必读

> **在规划任何新实验之前，先完整阅读 [`RLSD_README.md`](./RLSD_README.md)。**
>
> 原因：确认实验设计与论文方法的对应关系，避免超参或方法理解偏差导致无效训练。
> 重点关注：算法核心公式、与 GRPO/OPD/OPSD 的区别、论文超参表（§5.1）。

---

## 实验进度总览

| # | 实验名 | 方法 | 状态 | 结果 | 文档 |
|---|---|---|---|---|---|
| 01 | GRPO Baseline | 纯 GRPO，无蒸馏 | 🔲 待运行 | — | [01_grpo_baseline.md](./experiments/01_grpo_baseline.md) |
| 02 | GRPO+OPD(self) | GRPO + 自蒸馏 K1（无特权信息） | 🔲 待运行 | — | [02_grpo_opd_self.md](./experiments/02_grpo_opd_self.md) |
| 03 | RLSD | 论文方法（需代码实现） | 🔲 待实现 | — | [03_rlsd.md](./experiments/03_rlsd.md) |
| 04 | VD-RLSD | 视觉退化教师替代答案特权 | 🔲 待实现 | — | [04_VD-RLSD.md](./experiments/04_VD-RLSD.md) |

状态说明：🔲 待运行 / 🔄 运行中 / ✅ 完成 / ❌ 失败

---

## 文件结构

```
examples/on_policy_distillation_trainer/
│
├── README.md                          # 本文件：总索引
├── RLSD_README.md                     # 论文理论分析（每次实验前必读）
├── README_VD-RLSD.md                  # VD-RLSD 方法理论文档
│
├── experiments/                       # 各实验的详细记录
│   ├── 01_grpo_baseline.md
│   ├── 02_grpo_opd_self.md
│   ├── 03_rlsd.md
│   └── 04_VD-RLSD.md
│
├── data_preprocess_mmfinereason.md            # 数据预处理说明及 Bug 记录
├── prepare_mmfinereason.py                    # 数据预处理：MMFineReason → verl 格式
├── run_grpo_baseline_mmfinereason.sh          # 实验01 单节点
├── run_grpo_baseline_mmfinereason_nnodes.sh   # 实验01 多节点（NNODES=4/2）
├── run_grpo_opd_self_mmfinereason.sh          # 实验02 单节点
├── run_grpo_opd_self_mmfinereason_nnodes.sh   # 实验02 多节点（NNODES=4/2）
├── run_rlsd_mmfinereason_node2_mbsz4.sh       # 实验03 VD-RLSD 2节点
├── run_vd_rlsd_mmfinereason_node2_mbsz4.sh   # 实验04 VD-RLSD 2节点（DEGRADATION_MODE/VD_RLSD_WT_MODE 可配）
└── run_qwen3_vl_geo3k_zlh.sh                 # 参考：geo3k OPD 脚本（PG-OPD，无 task reward）
```

---

## 数据与模型路径

| 资源 | 路径 |
|---|---|
| 模型 | `/lpai/dataset/zhenglihao-model/0-1-2/Qwen3-VL-8B-Instruct` |
| 原始训练数据 | `/lpai/dataset/zhenglihao-data/0-1-1/MMFineReason-SFT-123K-Qwen3-VL-235B-Thinking/data/` |
| verl 格式数据（预处理后） | `/lpai/volumes/base-4o-lx-my/zhenglihao/data/OPD/MMFineReason-verl-format/` |
| Checkpoint 目录 | `/lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1/verl_checkpoints/` |

**数据预处理**（仅需跑一次，所有实验共用）：

详见 [`data_preprocess_mmfinereason.md`](./data_preprocess_mmfinereason.md)，包含字段说明、运行方法及 Bug 记录。

---

## 论文核心结论（对照参考）

| 方法 | MMMU | MathVista | MathVision | ZeroBench | Wemath | Avg |
|---|---|---|---|---|---|---|
| Base LLM | 62.44 | 73.80 | 47.37 | 19.76 | 54.10 | 51.49 |
| GRPO | 65.11 | 76.20 | 48.82 | 22.60 | 56.57 | 53.86 |
| OPSD | 63.82 | 75.10 | 47.53 | 21.06 | 54.95 | 52.49 |
| GRPO+OPSD | 63.22 | 75.90 | 48.52 | 22.16 | 54.76 | 52.91 |
| **RLSD** | **67.22** | **78.10** | **52.73** | 24.85 | **58.00** | **56.18** |

RLSD 在 200 步超过 GRPO 跑 400 步的结果。

---

## Rollout 输出文件格式

训练过程会保存两种 rollout 文件，路径均在 `trainer.default_local_dir` 下。

### train_rollouts/*.jsonl（文本日志，每 step 一个文件）

路径：`<exp_dir>/train_rollouts/<step>.jsonl`，每行一个 JSON 对象。

| 字段 | 类型 | 说明 |
|---|---|---|
| `input` | str | prompt 原文（多模态 token 已被文字占位） |
| `output` | str | 模型生成的 response 文本 |
| `gts` | str | ground truth 答案 |
| `score` | float | 该样本的 reward 得分 |
| `acc` | float | 当前 step 的平均准确率 |
| `step` | int | 所属 training step |

### train/rollout_step_*.parquet（tensor 级数据）

路径：`<exp_dir>/train/rollout_step_<step>.parquet`，shape `(batch_size, 15)`，每列存 numpy array。

| 列名 | 说明 |
|---|---|
| `prompts` | prompt token ids（1D int array） |
| `responses` | response token ids（1D int array） |
| `response_mask` | response 有效位掩码（0/1） |
| `input_ids` | prompt + response 拼接后的完整 token ids |
| `attention_mask` | attention mask |
| `position_ids` | 3D position ids（Qwen3-VL 使用） |
| `old_log_probs` | rollout 时 student 每个 response token 的 log prob |
| `teacher_logprobs` | teacher 每个 response token 的 log prob（VD-RLSD/RLSD 专用） |
| `teacher_ids` | teacher scoring 时对应的 token ids |
| `rm_scores` | reward model 打分（token-level） |
| `token_level_scores` | token 级 reward 分数 |
| `token_level_rewards` | 含 KL 惩罚后的 token 级 reward |
| `advantages` | 计算后的 advantage |
| `returns` | returns |
| `dummy_tensor` | 占位用 |

---

## 添加新实验

1. 先读 `RLSD_README.md`，确认实验动机
2. 在上方表格添加新行，分配编号
3. 在 `experiments/` 下新建对应文档（参考现有文档格式）
4. 写训练脚本，放在本目录下
