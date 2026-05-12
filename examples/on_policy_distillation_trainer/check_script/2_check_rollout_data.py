import pandas as pd
import json

file_path = "/lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1/verl_checkpoints/rlsd_paper_reproduction_h200_ray_auto/rlsd/model-Qwen3-VL-8B-Instruct/mmfinereason_2node16gpu_mbsz4/train_rollouts/38.jsonl"

data = []
with open(file_path, 'r') as f:
    for line in f:
        data.append(json.loads(line))

df = pd.DataFrame(data)

# 由于值是字符串，我们用字符数作为长度的代理指标
df['input_len'] = df['input'].apply(lambda x: len(str(x)))
df['output_len'] = df['output'].apply(lambda x: len(str(x)))
df['gts_len'] = df['gts'].apply(lambda x: len(str(x)))

# 模拟 Teacher 模型的拼接长度估算
df['teacher_total_len'] = df['input_len'] + df['gts_len'] + df['output_len']

print("=== 1. 序列长度统计 (按字符数估算) ===")
print(f"最大 Teacher 拼接总长度: {df['teacher_total_len'].max()}")
print(f"最大 Input 长度: {df['input_len'].max()}")
print(f"最大 Output 长度: {df['output_len'].max()}")
print(f"最大 Ground Truth 长度: {df['gts_len'].max()}")

print("\n=== 2. 最可疑样本排查 (Top 3 最长) ===")
# 找出最有可能让 Teacher 崩溃的 Top 3 样本
top_3_idx = df.nlargest(3, 'teacher_total_len').index

for rank, idx in enumerate(top_3_idx, 1):
    row = df.loc[idx]
    print(f"\n--------------------------------------------------")
    print(f"[Rank {rank}] 索引(Index): {idx}")
    print(f"长度详情 - 总长: {row['teacher_total_len']} (Input: {row['input_len']}, Output: {row['output_len']}, GTS: {row['gts_len']})")
    
    input_str = str(row['input'])
    
    print("\n[Input 截取预览]:")
    # 打印前 200 个字符看看结构
    print(input_str[:200])
    
    # 如果包含 image 或者特定标签，尝试找出来
    if "<image>" in input_str or "<|image_pad|>" in input_str:
        pad_count = input_str.count("<|image_pad|>")
        print(f"\n[!] 发现图像标记！包含 {pad_count} 个 <|image_pad|>")
    
    # 看看里面有没有包含明显的文件路径 (比如 /lpai/...)
    import re
    paths = re.findall(r'/[a-zA-Z0-9_./-]+', input_str)
    if paths:
        print(f"\n[!] 发现疑似文件路径: {paths[0]}")