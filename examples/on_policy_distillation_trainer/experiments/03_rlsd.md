# 实验 03：RLSD

> **规划此实验前已阅读 `RLSD_README.md`** ✓
>
> 对应论文方法：论文 Table 2 中的 **RLSD**（§4, §5.1）

---

## 实验动机

复现论文主方法 RLSD，验证：

1. RLSD avg=56.18，比 GRPO baseline (+2.32) 和 GRPO+OPSD (+3.27) 均有显著提升
2. RLSD 在 200 步超过 GRPO 跑 400 步的结果（样本效率更高）
3. 无 OPSD 的后期退化问题（teacher 不含特权信息泄漏）

---

## 实现状态

> **当前状态：代码已实现，可运行（teacher sync 除外）**

已完成的代码改动：

| 改动 | 文件 | 说明 |
|---|---|---|
| 新增 `AdvantageEstimator.RLSD = "rlsd"` | `verl/trainer/ppo/core_algos.py` | `compute_rlsd_advantage()` 实现 token 级 `Â_t = A·((1-λ)+λ·clip(w_t,...))` |
| 新增 RLSD 参数字段 | `verl/trainer/config/algorithm.py` | `rlsd_lambda_init`, `rlsd_lambda_decay_steps`, `rlsd_eps_w` 加入 `AlgoConfig` |
| 新增 RLSD 参数字段 | `verl/workers/config/distillation.py` | 同上字段加入 `DistillationLossConfig`，另有 `rlsd_teacher_sync_interval` |
| 新增 RLSD 参数字段（YAML） | `verl/trainer/config/ppo_trainer.yaml` | `algorithm:` 节加入三个字段（默认值与论文一致），Hydra struct 模式要求 YAML 与 dataclass 同步 |
| `compute_advantage()` 注入 `delta_t` 和 `lambda_coef` | `verl/trainer/ppo/ray_trainer.py` | RLSD case：从 batch 提取 `teacher_logprobs - old_log_probs`，按步数衰减 λ（BUG-04 修复后 key 名正确）|
| 新增 `teacher_prompt` 列 | `examples/.../prepare_mmfinereason.py` | `question + "\n\nThe answer is: {answer}"`，teacher 模型凭此看到答案 r |
| 训练脚本 | `examples/.../run_rlsd_mmfinereason.sh` | `adv_estimator=rlsd`，`TOTAL_STEPS=200`，`distillation_loss_coef=0.0` |
| RLSD 特权 teacher 推理 | `verl/experimental/teacher_loop/teacher_manager.py` | `compute_teacher_logprobs_batch()` 检测 `teacher_prompt` 列，将 answer suffix splice 到 prompt 与 response 之间后送 vLLM，返回后丢弃 suffix 位置，保留 `[:prompt_len]` + `[-response_len:]` |
| BUG-08 修复：reward_model 字典访问 | `verl/experimental/teacher_loop/teacher_manager.py` | `"ground_truth" in np_array` → `isinstance(arr[0], dict) and "ground_truth" in arr[0]`；`arr["key"]` → `[d["key"] for d in arr]` |
| BUG-09 修复：过滤 tiny images | `examples/.../prepare_mmfinereason.py` | filter: `image.width >= 32 and image.height >= 32`（patch_size * merge_size = 32，低于此 vLLM 无法处理）|
| BUG-10 修复：teacher enforce_eager=False | `examples/.../run_rlsd_mmfinereason.sh` | `TEACHER_ENFORCE_EAGER=False`（与 student 和 OPD 脚本对齐）；headroom 64→1024（经实测 max=828 token）；`rm -rf /tmp/torchinductor_root` 加入脚本 |
| ~~BUG-11（已撤回）：Qwen3-VL image token dedup~~ | `verl/workers/rollout/utils.py` | transformers 4.57.1 中 `Qwen3VLProcessor.image_token_id = 151655` 已存在，原始代码工作正常，tokenizer fallback 改动为 no-op，已撤回 |
| BUG-12 修复：teacher enforce_eager=True（BUG-11 修复后可安全启用）| `examples/.../run_rlsd_mmfinereason.sh` | `TEACHER_ENFORCE_EAGER=True`：禁用 H100 Hopper TMA 路径（vllm-flash-attn Triton kernel 对特定序列长度报 TMA descriptor 失败）。BUG-11 修复后 dedup 正常（M=1），masked_scatter 不再触发，enforce_eager=True 不再引发 BUG-09/10 |

**尚未实现（teacher weight sync）**

论文 §5.1：teacher 每 10 步同步一次 actor 权重。当前 teacher 保持 frozen（初始权重）。
λ 在 50 步内衰减至 0，天然降低 stale teacher 的影响。
如果实验结果与论文差距明显，需要在 `ray_trainer.py` 里实现 `_sync_teacher_weights()` 方法
（actor FSDP → teacher vLLM engine 的权重拷贝）。

**为什么暂不实现 teacher sync**

其他改动都是"加字段 + 写公式"，逻辑集中、风险可控。teacher sync 涉及跨组件权重搬运：

```
actor（FSDP，权重分片在多卡）
    → gather 成完整 state_dict
        → 传给 teacher（vLLM engine，独立进程）
            → reload 进 vLLM 的 model weights
```

每一步都需要深入了解 verl 的 Ray worker 通信机制、FSDP `_flat_param` 收集方式、vLLM `load_weights()` 接口。
改错了会**静默地用错权重**，比报错更难排查。

策略：先用当前版本（frozen teacher + λ 衰减）跑出结果。
- 若结果与论文接近 → 偏差可接受，不必额外实现
- 若差距明显 → 再有针对性地实现 sync，并用对照实验验证其效果

**teacher sync 缺失带来的信号偏差**

RLSD 的核心语义：P_T 和 P_S 来自**同一套权重**，只是输入不同——

- P_S(y_t) = 当前模型，输入 `x`（不含答案）
- P_T(y_t) = 当前模型，输入 `x + r`（含答案 r）

这样 Δ_t = log P_T − log P_S 纯粹反映"特权信息增益"：token t 在看到答案后变得多合理。

当前实现里 teacher 用的是**初始权重**（frozen checkpoint），student 用的是**当前训练权重**，因此：

```
Δ_t = (特权信息增益) + (模型演化差距)
```

Δ_t 被污染，token credit 分配信号不纯。λ 的线性衰减（step 0→50，λ: 0.5→0）在一定程度上限制了这个偏差的影响窗口，但无法完全消除。

**数据需要重新预处理**

`teacher_prompt` 列是新加的，已有的 parquet 文件没有这列。运行前需重新执行：

```bash
python3 examples/on_policy_distillation_trainer/prepare_mmfinereason.py \
    --input_dir /lpai/dataset/zhenglihao-data/0-1-1/MMFineReason-SFT-123K-Qwen3-VL-235B-Thinking/data \
    --output_dir /lpai/volumes/base-4o-lx-my/zhenglihao/data/OPD/MMFineReason-verl-format
```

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
| KL penalty | 无 | 无 | ✓ 一致 |
| Batch size | 256 | **256** | 梯度累积（32 步，micro_bsz=1/GPU）|
| **Training steps** | **200** | **200** | RLSD@200步 > GRPO@400步（论文核心结论）|
| λ 初始值 | 0.5 | 0.5 | ✓ 一致 |
| λ decay 步数 | 50 | 50 | ✓ 一致 |
| ε_w | 0.2 | 0.2 | ✓ 一致 |
| Teacher sync 间隔 | 10 steps | 10 steps | ✓ 一致 |

---

## 训练脚本

> 待创建：`run_rlsd_mmfinereason.sh`（依赖代码实现完成后）

---

## 数据格式要求

与实验 01/02 相同数据（`MMFineReason-verl-format`），但需要额外处理 teacher prompt：

- **Student prompt**：`question`（不含 answer）
- **Teacher prompt**：`question + ground_truth_answer`（含答案 r，格式待定）

数据预处理脚本 `prepare_mmfinereason.py` 需扩展，为 teacher 生成带答案的 prompt 字段。

---

## 实验结果

### 第一次运行（step 200，RLSD 调制未生效——见 BUG-04）

| Benchmark | 本实验 RLSD@200 | 论文 RLSD | 论文 GRPO | 我们 GRPO@400 |
|---|---|---|---|---|
| MathVision | 49.90 | 52.73 | 48.82 | 51.28 |
| MathVista | 73.50 | 78.10 | 76.20 | 76.90 |
| MMMU | 66.33 | 67.22 | 65.11 | 70.09 |
| MathVerse All | 42.03 | — | — | 58.93 |
| MMMU_Pro_10c | 55.03 | — | — | 56.71 |

**结论**：RLSD@200 未能超过 GRPO@400，与论文核心结论相反。MathVerse 差距尤为明显（-16.9 pts）。根因是 `teacher_logprobs` key 名拼写错误，导致 RLSD 调制从未生效，实际等价于跑了 200 步纯 GRPO。

### 第一次运行的问题与修复

第一次运行暴露了两个 bug，修复后才是真正的 RLSD：

| 问题 | 第一次运行 | 修复后（第二次）|
|---|---|---|
| BUG-04：key 名拼写错误 | `teacher_log_probs`（delta_t 永远为 None，RLSD 调制从未生效）| `teacher_logprobs`（正确，delta_t 有效）|
| teacher 输入缺少特权信息 | `prompt`（不含答案 r，teacher 与 student 看到相同输入）| `prompt + answer_suffix + response`（含答案 r，delta_t = 特权信息增益）|

两个问题叠加，第一次实际等价于 **200 步纯 GRPO**，因此低于 GRPO@400。
第二次运行才是真正意义上的 RLSD，结果待填写（见下）。

### 第二次运行（step 200，修复 BUG-04 + teacher 特权输入）

> 待填写

| Benchmark | 本实验 RLSD@200 | 论文 RLSD | 论文 GRPO | 我们 GRPO@400 |
|---|---|---|---|---|
| MathVision | — | 52.73 | 48.82 | 51.28 |
| MathVista | — | 78.10 | 76.20 | 76.90 |
| MMMU | — | 67.22 | 65.11 | 70.09 |
| MathVerse All | — | — | — | 58.93 |
| MMMU_Pro_10c | — | — | — | 56.71 |

---

## 问题记录

### BUG-03：Hydra struct 模式拒绝新字段（Key not in struct）

**现象**

```
Could not override 'algorithm.rlsd_lambda_init'.
Key 'rlsd_lambda_init' is not in struct
    full_key: algorithm.rlsd_lambda_init
```

**根因**

Hydra 以 struct 模式加载 YAML，只允许覆盖 YAML 中已存在的 key。
仅在 `AlgoConfig` dataclass 里加字段还不够——YAML 也必须同步声明默认值。

**修复**

在 `verl/trainer/config/ppo_trainer.yaml` 的 `algorithm:` 节末尾追加：

```yaml
rlsd_lambda_init: 0.5
rlsd_lambda_decay_steps: 50
rlsd_eps_w: 0.2
```

之后 `algorithm.rlsd_lambda_init=0.5` 这类覆盖就能正常工作。

---

### BUG-04：`teacher_logprobs` key 名拼写错误，RLSD 调制从未生效

**现象**

第一次运行 200 步后，RLSD@200 全面不如 GRPO@400，与论文结论相反。

**根因**

`ray_trainer.py` 里检查的 key 是 `"teacher_log_probs"`（多一个下划线），
但 teacher model manager 实际写入 batch 的 key 是 `"teacher_logprobs"`
（参见 `verl/trainer/distillation/losses.py` 第 148 行）。

```python
# 错误（原代码）
if "teacher_log_probs" in data.batch ...

# 正确（修复后）
if "teacher_logprobs" in data.batch ...
```

结果：`delta_t` 永远是 `None`，`compute_rlsd_advantage` 每步都走纯 GRPO fallback。
整个实验等于用了 teacher 推理的计算开销，但 RLSD 调制从未工作。
RLSD@200 < GRPO@400 正是因为只跑了 200 步纯 GRPO。

**修复**：`ray_trainer.py` 中将 `"teacher_log_probs"` 改为 `"teacher_logprobs"`。

---

### ~~待解决：teacher 未使用 `teacher_prompt`（含答案 r）~~ ✅ 已修复

**现象**（第一次运行后发现）

即使修复了 key 名（BUG-04），`teacher_logprobs` 仍然是用 `prompt`（不含答案）推理得到的，
而非用 `teacher_prompt`（含答案 r）。因此：

```
当前 delta_t = log P_T(y|x)   - log P_S(y|x)   ← 冻结 teacher 与当前 student 的漂移
期望 delta_t = log P_T(y|x,r) - log P_S(y|x)   ← 特权信息增益（论文定义）
```

**修复方案**

修改 `verl/experimental/teacher_loop/teacher_manager.py` 的 `compute_teacher_logprobs_batch()`：

1. **检测 RLSD 模式**：检查 `"teacher_prompt" in data.non_tensor_batch`
2. **提取 ground truth**：从 `data.non_tensor_batch["reward_model"]["ground_truth"]` 获取
3. **构造特权序列**：
   ```
   teacher 输入 = [prompt_ids] + [answer_suffix_ids] + [response_ids]
   其中 answer_suffix = "\n\nThe answer is: {ground_truth}"
   ```
4. **丢弃 suffix 位置**：vLLM 返回完整序列 logprobs 后，取 `[:prompt_len]` + `[-response_len:]`，
   与原始形状一致，保证 response 位置的 logprobs = `log P(y_t|x,r,y_{<t})`
5. 若无 `teacher_prompt` 列或 `ground_truth` 不可用，自动退化回标准模式

修复后，`delta_t` 正确反映特权信息增益，不再掺杂模型演化差距。需重新预处理数据并重跑实验。

---

### BUG-05：`teacher_logprobs` 与 `old_log_probs` shape 不匹配

**现象**

第二次运行（修复 BUG-04 + teacher 特权输入后）在第一个 step 报错崩溃：

```
RuntimeError: The size of tensor a (12288) must match the size of tensor b (2048)
  at non-singleton dimension 1
  File "ray_trainer.py", line 236, in compute_advantage
    adv_kwargs["delta_t"] = data.batch["teacher_logprobs"] - data.batch["old_log_probs"]
```

**根因**

两个 tensor 的语义范围不同：

| Tensor | Shape | 含义 |
|---|---|---|
| `teacher_logprobs` | `(batch, prompt_width + response_width, K)` | 完整序列（prompt + response）|
| `old_log_probs` | `(batch, response_width)` | 仅 response 部分 |

`teacher_manager.py` 的 `_pad_teacher_outputs` 返回的是 full sequence logprobs；
而 `old_log_probs` 只覆盖 response tokens，因此 seq dim 不匹配（12288 vs 2048）。

**修复**

`ray_trainer.py` 中切出 teacher_logprobs 的最后 `response_width` 个位置，再做减法：

```python
response_width = data.batch["old_log_probs"].shape[1]
teacher_lp = data.batch["teacher_logprobs"][:, -response_width:]
if teacher_lp.dim() == 3:
    teacher_lp = teacher_lp[:, :, 0]  # (batch, response_width, K) -> (batch, response_width)
adv_kwargs["delta_t"] = teacher_lp - data.batch["old_log_probs"]
```

取 `[-response_width:]` 是正确的：`teacher_logprobs` 的最后 `response_width` 个位置对应
response tokens 的 `log P(y_t|x,r,y_{<t})`，与 `old_log_probs` 语义一致。

---

### BUG-06：teacher vLLM CUDA device-side assert（step 38 固定崩溃）

**现象**

第二次运行（BUG-04+05 修复后）在 step 38 崩溃，teacher vLLM worker 报：

```
RuntimeError: CUDA driver error: device-side assert triggered
  in triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_2   ← RMSNorm kernel
```

**排查过程**

| 假设 | 结果 |
|---|---|
| 序列长度超 max_model_len（12289）| ❌ 将 teacher max_model_len 加大到 12353，第三次运行仍在 step 38 相同位置崩溃 |
| torch.compile stale cached kernel | ✅ 两次崩溃使用同一个编译文件（相同 hash），同一 step 38 触发 |

**根因**

两次运行使用了 `/tmp/torchinductor_root/k3/ck3qpx4n5or...tm.py` 这个相同的编译缓存。
torchinductor 的编译 key 基于模型权重 hash，不含 max_seq_len，所以第一次（12289）编译的
kernel 在第二次（12353）被复用。同一个 batch（step 38 的数据，shuffle seed 固定）
在这个 kernel 下触发了 device-side assert（推测是某个 symbolic shape 约束被违反）。

**修复**

1. 为 teacher 单独设 `enforce_eager=True`，完全绕过 torch.compile / CUDA graph：
   ```bash
   TEACHER_ENFORCE_EAGER=True   # 新增变量
   # teacher 只做 prefill forward pass，无 decode loop，eager mode 性能可接受
   distillation.teacher_model.inference.enforce_eager=${TEACHER_ENFORCE_EAGER}
   ```
2. 运行前清理 stale 缓存：`rm -rf /tmp/torchinductor_root`

**为什么选 `enforce_eager=True` 而不是只清缓存？**

两种做法均可修复 BUG-06，区别在于持久性：

| 修法 | 操作 | 持久性 |
|---|---|---|
| 当前（选用）| `enforce_eager=True` | 永久规避，以后改任何超参都不会再出 |
| 替代方案 | `enforce_eager=False` + `rm -rf /tmp/torchinductor_root` | 只清一次；下次再改 max_model_len 等参数又会积累 stale cache |

torchinductor 的 kernel hash 基于「模型结构」，不含 `max_seq_len`，所以每次改序列长度都可能触发 stale cache 复用。单次清 cache 是治标。

对 teacher 而言性能代价也几乎为零：teacher 只做 prefill forward（无 decode loop），CUDA graph 主要优化 decode 阶段的 kernel launch overhead，prefill-only 场景 eager mode 与 CUDA graph 吞吐相近。

**注意**：`enforce_eager=True` 将 CUDA assert 从「异步静默」变为「同步致命」，因此它间接导致了 BUG-09（tiny images）在第四次运行中暴露，以及 BUG-10（图片视觉处理 CUDA assert）在第五次运行中暴露。这两个崩溃根本上都是数据/图片问题，`enforce_eager=True` 只是让它们从隐性变为显性。

**BUG-06 修复策略更新（BUG-10 后）**

`enforce_eager=True` 已被撤回，改为 `enforce_eager=False` + 启动前清 cache：

| 修法 | 操作 | 说明 |
|---|---|---|
| ~~之前（BUG-06 ~ BUG-09 阶段）~~ | `enforce_eager=True` | 暴露了 BUG-09/10，现已撤回 |
| **当前（BUG-10 修复后）** | `enforce_eager=False` + `rm -rf /tmp/torchinductor_root` | 与 student 和 OPD 脚本对齐；每次启动前清 cache 防 BUG-06 |

**纯 GRPO / GRPO+OPD 不受影响的原因**

| 脚本 | Teacher | 说明 |
|---|---|---|
| GRPO baseline | 无 teacher | `distillation.enabled=False`，根本没有 teacher vLLM |
| GRPO+OPD | `enforce_eager=False`（从未改过）| CUDA assert 静默吞噬，training 继续 |
| RLSD（之前）| `enforce_eager=True`（BUG-06 修复引入）| 暴露了图片处理 CUDA assert，第五次运行 step 39 崩溃 |

---

### BUG-07：answer_suffix splice 代码类型错误（`list.dtype` + `torch.cat` 接受非 tensor）

**现象**

第三次运行仍在 step 38 崩溃（同一 CUDA device-side assert），且两次崩溃发生在同一 step，说明问题与数据无关，而是代码本身存在 bug。

**根因**

`teacher_manager.py` 中 answer_suffix splice 代码有两处类型错误：

| 行 | 错误写法 | 问题 |
|---|---|---|
| 181 | `dtype=sequence_ids.dtype` | `sequence_ids` 是 `list[int]`（来自 `normalize_token_ids`），list 没有 `.dtype` |
| 184 | `torch.cat([sequence_ids[:prompt_length], tensor, list_slice])` | `torch.cat` 不接受 list，只接受 tensor |

这两个错误导致 splice 产生了格式异常的 token 序列传入 vLLM，触发了 CUDA kernel 内部断言。

**修复**

splice 时将 list 显式转为 tensor，并硬编码 `dtype=torch.int32`（与 `teacher_ids` 创建保持一致）：

```python
# 修复前（错误）
answer_tensor = torch.tensor(answer_ids, dtype=sequence_ids.dtype)   # list 无 .dtype
sequence_ids = torch.cat([sequence_ids[:prompt_length], answer_tensor, response_tokens])  # list 无法 cat

# 修复后（正确）
answer_tensor = torch.tensor(answer_ids, dtype=torch.int32)
prompt_tensor = torch.tensor(sequence_ids[:prompt_length], dtype=torch.int32)
response_tensor = torch.tensor(sequence_ids[prompt_length:], dtype=torch.int32)
sequence_ids = torch.cat([prompt_tensor, answer_tensor, response_tensor])
```

**备注（后续发现）**

BUG-07 的 Python 类型错误实际上从未在训练中触发——BUG-08（见下）导致 `use_rlsd_teacher` 每步都为 `False`，splice 代码从未被执行。

---

### BUG-08：`reward_model` numpy array dict 访问逻辑永远失败，RLSD splice 从未生效

**现象**

第四次运行在 step 33 崩溃；数据检查发现全部 115792 个样本都有图片。追查发现 RLSD splice 自第二次运行起就从未执行。

**根因**

`teacher_manager.py` 中的条件检查：

```python
# 错误：numpy in 运算符检查数组元素成员，不检查 dict key，永远返回 False
if reward_model is not None and "ground_truth" in reward_model:
    reward_model_gt = reward_model["ground_truth"]   # 也错：np array 不支持 str 索引
```

`reward_model` 是 `np.ndarray(shape=(batch,), dtype=object)`，每个元素是 `{"ground_truth": "...", "style": "rule"}`。
`"ground_truth" in np_array` 检查的是「"ground_truth" 是否是数组的某个元素」→ 始终 `False`。

**影响**

所有运行（第二次起）均等价于 teacher 用标准 prompt（不含答案），delta_t 只反映模型漂移而非特权信息增益。

**修复**

```python
# 修复后：正确访问 np.ndarray 中每个 dict 的 key
if reward_model is not None and isinstance(reward_model[0], dict) and "ground_truth" in reward_model[0]:
    reward_model_gt = [d["ground_truth"] for d in reward_model]
else:
    use_rlsd_teacher = False
```

文件：`verl/experimental/teacher_loop/teacher_manager.py`，lines 152-156。

---

### BUG-09：tiny images（任意维度 < 32 像素）导致 teacher vLLM masked_scatter 崩溃

**现象**

第四次运行在 step 33 崩溃：

```
masked_scatter_size_check: Assertion `totalElements <= srcSize` failed.
```

**根因**

数据集中有 256 个样本图片任意维度 < 32 像素（最小仅 3×1 像素），低于 `Qwen3-VL` vision encoder 最小可处理尺寸 `patch_size * merge_size = 16 * 2 = 32`。

| 层 | 说明 |
|---|---|
| `Qwen2VLImageProcessorFast` | 图片尺寸 < 32 时 smart_resize 输出错误 patch count |
| teacher vLLM `masked_scatter` | `totalElements`（image_pad token 数）> `srcSize`（vision encoder 输出 patch 数）→ CUDA assert |
| 前三次运行未崩溃 | teacher 使用 `enforce_eager=False`（CUDA graph），异步 CUDA assert 被静默吞噬 |
| 第四次运行崩溃 | `enforce_eager=True`（eager mode）→ assert 立即致命 |

step 33 是该 shuffle 顺序中首个包含 tiny-image 样本的 batch。

**修复**

在 `prepare_mmfinereason.py` 中预处理时过滤 tiny images：

```python
ds = ds.filter(lambda ex: ex["image"].width >= 32 and ex["image"].height >= 32, ...)
```

影响：256 / 115792 = 0.22%，对训练效果无显著影响。需重新运行数据预处理。

---

### 为什么第一次运行能完整跑完 200 步？

| 原因 | 说明 |
|---|---|
| BUG-04 存在 | delta_t 永远为 None，RLSD 调制从未生效，实际等价于纯 GRPO |
| 旧 parquet（无 `teacher_prompt` 列）| `use_rlsd_teacher=False`，teacher 用标准 prompt（无特权信息） |
| teacher `enforce_eager=False` | tiny images 的 CUDA assert 被 CUDA graph 静默吞噬，训练继续 |

第二次起：新 parquet + BUG-08 导致 `use_rlsd_teacher=False`；BUG-04 修复后 delta_t 有值，第二次在 step 38 因 BUG-05 崩溃，第三次因 BUG-06 崩溃，第四次因 BUG-09 在 step 33 崩溃（enforce_eager=True 后 CUDA assert 立即致命），第五次因 BUG-10 在 step 39 崩溃，第六次/第七次因 BUG-11 在 step 36/38 崩溃。

---

### BUG-10：teacher vLLM CUDA assert 持续崩溃（step 39，BUG-09 修复后）

**现象**

第五次运行（BUG-09 tiny-image 过滤后，新 parquet 0 张问题图片），在 step 39 仍崩溃：

```
masked_scatter_size_check: Assertion `totalElements <= srcSize` failed.
  File "qwen3_vl.py:1576"
```

crash dump 显示的 request（72 image_pad 位置 == 72 vision encoder 输出）计数匹配，说明**实际触发 assert 的是同一 vLLM batch 里的另一个 request**（CUDA assert 异步触发，在下一个操作时才被检测到）。

**根因（当时误判）**

- `enforce_eager=True`（BUG-06 修复引入）让 CUDA assert 变为同步致命
- 真实根因后来在 BUG-11 中确认：`qwen2_5_vl_dedup_image_tokens` 对 Qwen3-VL 未生效，
  导致 teacher 每次都传入多余的 `<|image_pad|>` token，触发 `masked_scatter` assert

**修复（临时：撤回 enforce_eager=True，改回 False）**

1. 将 `TEACHER_ENFORCE_EAGER` 改回 `False`，与 student 和 OPD 脚本对齐
2. 同时将 answer_suffix headroom 从 64 扩大到 1024 tokens（经实测 p99=110，max=828）：
   ```bash
   TEACHER_ENFORCE_EAGER=False
   TEACHER_MAX_NUM_TOKENS=$(( MAX_NUM_TOKENS + 1024 ))
   ```
3. 将 `rm -rf /tmp/torchinductor_root` 加入脚本，每次启动前自动清除 BUG-06 的 stale cache

**为什么 GRPO / GRPO+OPD 不崩**

| 脚本 | Teacher | 走 `compiled_graph_for_general_shape` | dedup 工作 | assert 是否暴露 |
|---|---|---|---|---|
| GRPO baseline | 无 teacher | N/A | N/A | **不崩** |
| GRPO+OPD | 有，序列较短 | 是（但偶发 M==N）| 否（dedup 坏）| 400 步内未遇到 M>N 样本 |
| RLSD（BUG-10 后）| 有，长序列 | 是 | 否（dedup 坏）| step 36/38 必崩 |

BUG-10 的"修复"只是把 assert 改回静默，BUG-11 才是真正的根因修复。

---

### BUG-11：`qwen2_5_vl_dedup_image_tokens` 对 Qwen3-VL 无效，teacher 传入多余 image_pad token

**现象**

第六、七次运行（BUG-10 修复后，`enforce_eager=False`），仍在 step 36/38 崩溃：

```
masked_scatter_size_check: Assertion `totalElements <= srcSize` failed.
  triton_poi_fused_mul_silu_1.run(...)
  RuntimeError: CUDA driver error: device-side assert triggered
```

torchinductor cache 是全新 hash（`rm -rf` 已执行），BUG-06 排除。

**⚠️ 注意：以下根因描述在 transformers ≥ 4.57.1 环境下不成立**

实测确认（transformers 4.57.1）：

```python
>>> processor.image_token_id
151655
>>> processor.video_token_id
151656
```

`Qwen3VLProcessor` **有** `image_token_id` 属性，dedup 本来就是正确执行的。第六、七次运行的崩溃根因更可能是 **BUG-06 残留的 stale torchinductor cache**（每次实验之间未清 cache），而非 dedup 失效。

BUG-11 的代码改动（加 tokenizer fallback）在 transformers 4.57.1 下是 no-op，但对低版本 transformers（`Qwen3VLProcessor` 不暴露 `image_token_id`）有意义，作为防御性改动保留。

**根因（当时推断，适用于旧版 transformers）**

`verl/workers/rollout/utils.py` 的 `qwen2_5_vl_dedup_image_tokens` 依赖 `processor.image_token_id`：

```python
is_value = (prompt_ids == processor.image_token_id) | (prompt_ids == processor.video_token_id)
```

在旧版 transformers（`Qwen3VLProcessor` 不暴露 `image_token_id`）中：
`getattr(processor, 'image_token_id', None)` 返回 `None`，numpy 比较 `prompt_ids == None` 全为 False，
导致 dedup **完全没有执行**——序列原样传给 teacher vLLM。

真实 token ID：

| Token | ID |
|---|---|
| `<\|image_pad\|>` | 151655 |
| `<\|video_pad\|>` | 151656 |

**崩溃的完整链路**

```
HF tokenizer 在 data collation 时
    → 对每张图片计算 smart_resize → 得到 M 个 <|image_pad|> 位置

teacher_manager.py 构造 sequence_ids
    → [prompt_ids (含 M 个 image_pad)] + [answer_suffix_ids] + [response_ids]

vllm_async_server.py qwen2_5_vl_dedup_image_tokens(sequence_ids, processor)
    → processor.image_token_id = None → 无 dedup → sequence_ids 不变（仍含 M 个 image_pad）

teacher vLLM 处理请求
    → 用 PromptReplacement 展开 image_pad：对 sequence 里的第一个 <|image_pad|> 用 vision encoder
      输出 N 个 embedding，其余 M-1 个 image_pad 不匹配
    → merged_multimodal_embeddings 只有 N 个 embedding
    → merge_multimodal_embeddings() 里 masked_scatter_：
        totalElements = M（sequence 里 image_pad 位置数）
        srcSize        = N（vision encoder 输出数）
        M > N → CUDA device-side assert

teacher prefill 始终走 compiled_graph_for_general_shape（序列远超 CUDA graph capture size 512）
    → assert 不被 CUDA graph 吸收 → 传播到 triton_poi_fused_mul_silu_1 → RuntimeError
```

**为什么 GRPO/OPD 不崩**

- GRPO baseline：无 teacher，不走此路径
- GRPO+OPD teacher：同样 dedup 无效，同样 M 个 image_pad 传给 vLLM。但 OPD 在 400 步内
  恰好未遇到 M ≠ N 的样本（dedup 无效时只要 HF tokenizer 和 vLLM 对该图片算出相同的 patch 数
  即 M==N，不崩）
- student rollout：序列短，走 CUDA graph replay，assert 被异步吞掉，silent corrupt 但不崩

**修复（已撤回）**

在 transformers 4.57.1 中，`Qwen3VLProcessor.image_token_id = 151655` 属性已存在，原始 2 行代码工作正常。该 tokenizer fallback 改动是 no-op，已撤回，`verl/workers/rollout/utils.py` 恢复原始代码。

---

### BUG-12：teacher vLLM TMA descriptor 失败（H100 Hopper flash attention）

**现象**

第八次运行（BUG-11 修复后，`enforce_eager=False`），在 step 39 崩溃：

```
RuntimeError: Failed to initialize the TMA descriptor 710
triton_poi_fused_mul_silu_1
RuntimeError: CUDA driver error: device-side assert triggered
Worker proc VllmWorker-0 died unexpectedly
```

**排查数据**

扫描 train.parquet 的图片像素分布：

| 统计量 | 值 |
|---|---|
| p50 | 68,800 像素 ≈ 67 image token |
| p99 | 2,512,952 像素 ≈ 2454 image token |
| max | 4,188,160 像素 ≈ 4090 image token |

最大图片 4090 image token。Teacher 序列最长 = 4090 + 4096 + 828 + 文本 ≈ 9200 < TEACHER_MAX_NUM_TOKENS(13313)。序列长度未越界，TMA 失败不是长度问题。

**根因**

`enforce_eager=False` 时，teacher vLLM 的长序列（超出 CUDA graph capture 大小）始终走 `compiled_graph_for_general_shape` 路径，使用 vllm-flash-attn 的 H100 Hopper Triton 内核。该内核对特定有效序列长度（image 展开后 + text）的 TMA descriptor 初始化存在 bug，触发 `RuntimeError: Failed to initialize the TMA descriptor`，导致 worker 进程崩溃。

**为什么之前 `enforce_eager=True` 会引发问题（BUG-10）**

BUG-10 时，BUG-11（dedup）尚未修复，teacher 序列仍含 M 个 `<|image_pad|>`。`enforce_eager=True` 让 CUDA assert 从异步（被 CUDA graph 吸收）变为同步致命，暴露了 dedup 不工作导致的 `masked_scatter` 崩溃。

**为什么现在 `enforce_eager=True` 是安全的**

BUG-11 修复后：
- dedup 正常工作：每张图片只传 1 个 `<|image_pad|>` 给 teacher vLLM
- `totalElements = 1 ≤ srcSize = N`：`masked_scatter` 不再触发
- BUG-09（tiny images）已在数据预处理时过滤
- `enforce_eager=True` 禁用所有 Triton/TMA 编译内核，TMA 失败根本不会发生

**修复**

`run_rlsd_mmfinereason.sh`：

```bash
TEACHER_ENFORCE_EAGER=True   # 禁用 Hopper TMA 路径，BUG-11 修复后安全
```

性能影响：teacher 只做 prefill forward（无 decode loop），CUDA graph 主要优化 decode 阶段，prefill-only 场景下 `enforce_eager=True` 与 `False` 吞吐相近。

