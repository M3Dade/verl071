import pandas as pd
import numpy as np

# 直接读取保存了原始 Token IDs 的 Parquet 文件
parquet_path = "/lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1/verl_checkpoints/rlsd_paper_reproduction_h200_ray_auto/rlsd/model-Qwen3-VL-8B-Instruct/mmfinereason_2node16gpu_mbsz4/train/rollout_step_38.parquet"

df = pd.read_parquet(parquet_path)

print("=== 1. 抓捕隐形的 Image Token ===")
# Qwen3-VL 的 <|image_pad|> 是 151655, <|video_pad|> 是 151656
bad_image_tokens = [151655, 151656]

# 找到包含生成的 response token IDs 的列
resp_col = 'responses' if 'responses' in df.columns else 'response_ids' if 'response_ids' in df.columns else None

if resp_col:
    # 检查 Student 的回答中是否混入了非法的图像 Token
    has_bad_tokens = df[resp_col].apply(lambda x: any(t in bad_image_tokens for t in x))
    bad_df = df[has_bad_tokens]
    
    if len(bad_df) > 0:
        print(f"🚨 致命发现: 共有 {len(bad_df)} 个样本在生成的 Response 中幻觉出了图像占位符！")
        print("这就是导致 Teacher vLLM 位置编码数组越界 (CUDA assert) 的真凶！")
        print("出问题的样本 Index:", bad_df.index.tolist()[:5])
        
        # 打印第一个案发现场
        first_bad_idx = bad_df.index[0]
        bad_array = df.loc[first_bad_idx, resp_col]
        # 找出毒药在数组中的具体位置
        poison_positions = [i for i, t in enumerate(bad_array) if t in bad_image_tokens]
        print(f"-> 样本 {first_bad_idx} 的毒药位置在 Token 下标: {poison_positions}")
    else:
        print("✅ 生成的 Token IDs 中未发现图像占位符。如果这条通过了，我们再排查极端分辨率图片。")
        
    print("\n=== 2. 真实 Token 长度统计 ===")
    df['resp_len'] = df[resp_col].apply(len)
    print(f"最大 Response 长度 (Tokens): {df['resp_len'].max()}")
    
else:
    print("未能自动识别列名，Parquet 中现有的列:", df.columns.tolist())