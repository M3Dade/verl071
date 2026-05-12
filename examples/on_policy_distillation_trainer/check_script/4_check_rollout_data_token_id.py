import pandas as pd
import json
from transformers import AutoTokenizer

model_path = "/lpai/dataset/zhenglihao-model/0-1-2/Qwen3-VL-8B-Instruct"
jsonl_path = "/lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1/verl_checkpoints/rlsd_paper_reproduction_h200_ray_auto/rlsd/model-Qwen3-VL-8B-Instruct/mmfinereason_2node16gpu_mbsz4/train_rollouts/38.jsonl"

print(f"正在从本地加载 Tokenizer: {model_path} ...")
# 用 AutoTokenizer 处理文本足够了，速度快
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
IMAGE_PAD_ID = 151655

print("正在读取 38.jsonl ...")
data = []
with open(jsonl_path, 'r') as f:
    for line in f:
        data.append(json.loads(line))
df = pd.DataFrame(data)

# 我们直接精准狙击刚才字符最长的前 3 名 (Index: 1926, 1660, 1913)
suspect_indices = [1926, 1660, 1913]

print("\n=== 🎯 真实 Token 精确测量与毒药扫描 ===")
for idx in suspect_indices:
    row = df.loc[idx]
    
    # 获取精确的 Token IDs
    input_ids = tokenizer.encode(str(row['input']))
    output_ids = tokenizer.encode(str(row['output']))
    gts_ids = tokenizer.encode(str(row['gts']))
    
    total_tokens = len(input_ids) + len(output_ids) + len(gts_ids)
    
    print(f"\n[Index {idx}] 精确 Token 统计:")
    print(f"  - Input Token 数: {len(input_ids)}")
    print(f"  - Output Token 数: {len(output_ids)}")
    print(f"  - GTS Token 数:   {len(gts_ids)}")
    print(f"  => Teacher 拼接总长度估算: {total_tokens} Tokens")
    
    # 扫描幻觉图像占位符 (致命毒药)
    pad_count = output_ids.count(IMAGE_PAD_ID)
    if pad_count > 0:
        print(f"  🚨 致命发现！Student 在生成的文字中幻觉出了 {pad_count} 个 <|image_pad|> (Token ID 151655)！")
    else:
        print(f"  ✅ Output 中未发现幻觉图像 Token。")

print("\n=== 🕵️‍♀️ 全局扫描所有样本的 Output ===")
bad_samples = []
# 抽样扫描前 1000 条，或者如果想扫描全量把 df.head(1000) 换成 df 即可
for idx, row in df.iterrows():
    output_str = str(row['output'])
    # 简单前置过滤，加速扫描
    if "<|image_pad|>" in output_str:
         bad_samples.append(idx)
    else:
         # 偶尔 tokenizer 会编码出来，兜底查一下 ID
         ids = tokenizer.encode(output_str)
         if IMAGE_PAD_ID in ids:
             bad_samples.append(idx)

if bad_samples:
    print(f"🚨 警报！整个 Batch 中共发现 {len(bad_samples)} 个样本发生图像占位符幻觉！")
    print(f"样本索引: {bad_samples[:10]} ...")
else:
    print("✅ 全局未发现图像占位符幻觉。")