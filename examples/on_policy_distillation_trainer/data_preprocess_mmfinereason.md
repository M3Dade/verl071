# 数据预处理：MMFineReason → verl 格式

对应脚本：`prepare_mmfinereason.py`

---

## 原始数据

| 项目 | 内容 |
|---|---|
| 来源 | MMFineReason-SFT-123K（含 235B Thinking Response） |
| 路径 | `/lpai/dataset/zhenglihao-data/0-1-1/MMFineReason-SFT-123K-Qwen3-VL-235B-Thinking/data/` |
| 格式 | 18 个 parquet shard（`train-00000-of-00018.parquet` … `train-00017-of-00018.parquet`） |
| 总量 | 约 122,603 条 |

关键字段：

| 字段 | 类型 | 说明 |
|---|---|---|
| `question` | str | 含 `<image>` 占位符的问题文本 |
| `answer` | str | 最终答案（数字/字母） |
| `image` | Image() | 单张 PIL 图片 |
| `id` | str/int | 样本 ID |
| `source` | str | 子数据集来源 |
| `pass_rate` | float | 模型通过率（本数据集均为 0.0，为纯难样本） |
| `qwen3vl_235b_thinking_response` | str | 235B 模型推理链（本系列实验暂未使用） |

---

## 输出格式

切分规则：shard 0–16 → `train.parquet`，shard 17 → `val.parquet`

| 字段 | 类型 | 说明 |
|---|---|---|
| `images` | `Sequence(Image())` | 单张图片包成列表（verl 多模态接口要求） |
| `data_source` | str | 固定为 `"MMFineReason"` |
| `prompt` | `[{role, content}]` | `role="user"`，content = 原始问题 + thinking instruction |
| `ability` | str | 固定为 `"math"` |
| `reward_model` | `{ground_truth, style}` | `style="rule"`，GRPO reward 来源 |
| `extra_info` | `{answer, id, source, pass_rate}` | 调试/过滤用 |

输出路径（默认）：

```
/lpai/volumes/base-4o-lx-my/zhenglihao/data/OPD/MMFineReason-verl-format/
├── train.parquet   # ~115K 条
└── val.parquet     # ~6.8K 条
```

---

## 运行方法

```bash
cd /lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1

python3 examples/on_policy_distillation_trainer/prepare_mmfinereason.py \
    --input_dir /lpai/dataset/zhenglihao-data/0-1-1/MMFineReason-SFT-123K-Qwen3-VL-235B-Thinking/data \
    --output_dir /lpai/volumes/base-4o-lx-my/zhenglihao/data/OPD/MMFineReason-verl-format \
    --train_shards 0-16 \
    --val_shard 17 \
    --num_proc 8
```

---

## Bug 记录

### [2026-04-18] ArrowNotImplementedError：parquet 写入 schema 未显式声明导致训练时无法读取

**现象**

训练启动后，在 `_read_files_and_tokenize` 阶段崩溃：

```
pyarrow.lib.ArrowNotImplementedError: Nested data conversions not implemented
for chunked array outputs
```

数据预处理本身（写 parquet）不报错，问题在训练时读取时才暴露。

**根因**

`map()` 使用 `num_proc=8` 多进程时，每个 worker 各自生成一个 Arrow table。
HuggingFace 合并这些 chunks 时，若列的类型未显式声明，嵌套类型列（此处为
`images: Sequence(Image())`）会以 **chunked nested array** 形式写入 parquet。
PyArrow 可以写入，但无法通过 `datasets.load_dataset("parquet", ...)` 读回——
这正是 verl `rl_dataset.py` 加载数据的方式。

geo3k 的同款脚本不出此问题，原因是其 `images` 列直接继承自原始数据集已有的
`Sequence(Image())` feature 类型，map 过程中类型被透传，无需推断。
而 `prepare_mmfinereason.py` 的 `images` 列是用 `[example["image"]]`
现场构建的 Python 列表，HuggingFace 只能推断类型，多进程合并时产生 schema 不一致。

**修复**

在 `map()` 调用时通过 `features=OUTPUT_FEATURES` 显式声明所有输出列的类型：

```python
OUTPUT_FEATURES = Features({
    "images": Sequence(Image()),
    "data_source": Value("string"),
    "prompt": [{"role": Value("string"), "content": Value("string")}],
    "ability": Value("string"),
    "reward_model": {"ground_truth": Value("string"), "style": Value("string")},
    "extra_info": {
        "answer": Value("string"),
        "id": Value("string"),
        "source": Value("string"),
        "pass_rate": Value("float64"),
    },
})

ds = ds.map(
    process_fn,
    num_proc=args.num_proc,
    remove_columns=ds.column_names,
    features=OUTPUT_FEATURES,   # <-- 关键修复
    desc=f"Converting {split}",
)
```

每个 worker 输出 schema 统一，合并后 parquet 可正常读取。

**处置**

修复后需**重新运行预处理脚本**，覆盖原有 parquet 文件，再启动训练。
