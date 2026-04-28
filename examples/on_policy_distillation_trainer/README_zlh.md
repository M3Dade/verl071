# On-Policy Distillation: Qwen3-VL Geo3K 实验配置说明

脚本：`run_qwen3_vl_geo3k_zlh.sh`

---

## 模型与数据

| 角色 | 路径 |
|------|------|
| Student | `/lpai/dataset/zhenglihao-model/0-1-2/Qwen3-VL-2B-Instruct` |
| Teacher | `/lpai/dataset/zhenglihao-model/0-1-2/Qwen3-VL-4B-Instruct` |
| 训练数据 | `/lpai/dataset/zhenglihao-data/0-1-1/geo3k/train.parquet` |
| 验证数据 | `/lpai/dataset/zhenglihao-data/0-1-1/geo3k/test.parquet` |

---

## 单机还是多机

**单机 8 卡即可。**

核心参数：`distillation.teacher_model.enable_resource_pool=True`

Teacher 模型复用 student rollout worker 的 GPU 资源池，两者分时占用同一批卡，不并行运行。执行顺序：

```
student rollout → teacher inference（同卡） → student update → 循环
```

`TEACHER_RESOURCE_POOL=False` 时 teacher 才需要独占 GPU，那种情况才需要多机或更多卡。

---

## H100（开发机）vs H200（生产机）配置差异

| 参数 | H100 (dev) | H200 (prod) | 原因 |
|------|-----------|------------|------|
| `STUDENT_WORLD_SIZE` | 4 | 8 | H200 用满 8 卡，提升吞吐 |
| `TEACHER_WORLD_SIZE` | 4 | 8 | 同上，resource pool 共享 |
| `TRAIN_PROMPT_BSZ` | 128 | 256 | 卡数翻倍，global batch 相应翻倍 |
| `STUDENT_MICRO_BATCH_SIZE_PER_GPU` | 1 | 2 | H200 显存 141GB，单卡可放更多 |
| `USE_DYNAMIC_BSZ` | False | True | 多模态序列长度不均，动态 BSZ 提升利用率 |
| `param_offload` | True | **False** | H200 显存充足，offload 反而拖慢速度 |
| `optimizer_offload` | True | **False** | 同上 |

**offload 说明**：H100 dev 机开 offload 是为了节省显存保证能跑起来；H200 141GB 放 2B student + 优化器状态完全够用，关掉 offload 可以明显提速。

---

## 主要超参说明

- **`DISTILLATION_LOSS_MODE=k1`**：标准 KL 蒸馏损失，配合 `USE_POLICY_GRADIENT=True` 同时做策略梯度更新。
- **`MAX_RESPONSE_LENGTH=2048`**：Geo3K 几何推理题，2048 token 对 2B 模型基本够用，如果推理被截断可适当调大。
- **`actor.optim.lr=1e-6`**：on-policy 蒸馏学习率不宜过大，1e-6 是保守起点。
- **`trainer.logger`**：同时启用 `console`、`wandb`、`tensorboard` 三路日志。
- **`mm_processor_cache_gb=0`**：多模态 processor 缓存关闭，避免显存被图像缓存占用。

---

## 调参建议

**如果 OOM：**
1. 先把 `STUDENT_MICRO_BATCH_SIZE_PER_GPU` 从 2 降回 1
2. 再考虑开 `param_offload=True`
3. 最后降低 `gpu_memory_utilization`（当前 0.8）

**如果想提速：**
- 开启 `USE_DYNAMIC_BSZ=True`（H200 版已开启）
- `actor.use_torch_compile=True`（已开启）

**如果效果不好：**
- 尝试 `DISTILLATION_LOSS_MODE="k3"` 或 `"forward_kl_topk"`
- 调整 `DISTILLATION_LOSS_MAX_CLAMP` 和 `DISTILLATION_LOG_PROB_MIN_CLAMP`
