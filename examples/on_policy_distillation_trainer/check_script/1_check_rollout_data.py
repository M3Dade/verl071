import pandas as pd
import json

file_path = "/lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1/verl_checkpoints/rlsd_paper_reproduction_h200_ray_auto/rlsd/model-Qwen3-VL-8B-Instruct/mmfinereason_2node16gpu_mbsz4/train_rollouts/38.jsonl"

data = []
with open(file_path, 'r') as f:
    for line in f:
        data.append(json.loads(line))

df = pd.DataFrame(data)

print("=== 1. JSONL 文件中包含的所有列名 ===")
print(df.columns.tolist())

print("\n=== 2. 第一条数据抽样检查 (截断显示) ===")
for col in df.columns:
    val = df[col].iloc[0]
    print(f"- {col} (类型: {type(val).__name__}): {str(val)[:80]}...")

# 假设常见的 key 是 'prompt_token_ids' 和 'responses' 或者 'response_token_ids'
# 如果你在上面打印出的列名中看到了它们，可以取消下面代码的注释来计算长度：

"""
# 替换成你实际看到的列名
prompt_col = 'prompt_token_ids'  # 或者 'prompt'
response_col = 'responses'       # 或者 'response_token_ids'

# 如果存的是 list，用 len() 计算长度
df['prompt_len'] = df[prompt_col].apply(lambda x: len(x) if isinstance(x, list) else len(str(x)))
df['response_len'] = df[response_col].apply(lambda x: len(x) if isinstance(x, list) else len(str(x)))
df['total_len'] = df['prompt_len'] + df['response_len']

print("\n=== 3. 序列长度统计 ===")
print("最大总长度:", df['total_len'].max())
print("引发最大长度的样本索引 (index):", df['total_len'].idxmax())

# 打印最长那条数据的相关信息
max_idx = df['total_len'].idxmax()
print(f"\n最长样本信息 (Index: {max_idx}):")
print(f"Prompt 长度: {df.loc[max_idx, 'prompt_len']}")
print(f"Response 长度: {df.loc[max_idx, 'response_len']}")
"""