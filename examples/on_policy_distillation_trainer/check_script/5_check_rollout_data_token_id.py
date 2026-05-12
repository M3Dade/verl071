import pandas as pd

parquet_path = "/lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1/verl_checkpoints/rlsd_paper_reproduction_h200_ray_auto/rlsd/model-Qwen3-VL-8B-Instruct/mmfinereason_2node16gpu_mbsz4/train/rollout_step_38.parquet"
df = pd.read_parquet(parquet_path)

# 根据 verl 的默认结构定位列名
prompt_col = 'prompts' if 'prompts' in df.columns else 'prompt_token_ids'
resp_col = 'responses' if 'responses' in df.columns else 'response_token_ids' if 'response_token_ids' in df.columns else 'response_ids'

print(f"正在读取底层张量: Prompt列 -> {prompt_col}, Response列 -> {resp_col}")

# ==========================================
# 1. 测算绝对真实的底层 Token 长度
# ==========================================
df['real_prompt_len'] = df[prompt_col].apply(len)
df['real_resp_len'] = df[resp_col].apply(len)
# Teacher 的真实拼接长度 = prompt(含几千个图片占位符) + 10(拼接的答案后缀) + response
df['real_teacher_total'] = df['real_prompt_len'] + 10 + df['real_resp_len']

max_total = df['real_teacher_total'].max()
print(f"\n=== 1. 真实底层 Token 长度统计 ===")
print(f"最大底层拼接总长度: {max_total} Tokens")
print(f"最大底层 Prompt 长度 (包含真实图片占位符): {df['real_prompt_len'].max()}")

if max_total > 13313:
    print(f"\n🚨 破案了！底层真实长度 ({max_total}) 超出了 TEACHER_MAX_NUM_TOKENS (13313)！")
    print("原因: 某张图片的 patch 数量极其庞大，加上 4096 的文本，直接撑爆了 vLLM 配置的上限，导致越界。")
else:
    print("\n✅ 底层总长度安全，未超过 13313。")

# ==========================================
# 2. 全面扫描所有的视觉特殊控制 Token
# ==========================================
# 151652: <|vision_start|>
# 151653: <|vision_end|>
# 151655: <|image_pad|>
# 151656: <|video_pad|>
vision_tokens = [151652, 151653, 151655, 151656]

print("\n=== 2. 全面扫描幻觉控制 Token ===")
def find_vision_tokens(token_list):
    return [t for t in token_list if t in vision_tokens]

df['hallucinated_tokens'] = df[resp_col].apply(find_vision_tokens)
bad_df = df[df['hallucinated_tokens'].apply(len) > 0]

if len(bad_df) > 0:
    print(f"🚨 致命发现: 共有 {len(bad_df)} 个样本在生成的 Response 中幻觉出了视觉控制符！")
    print("这绝对是导致 mRoPE 内部逻辑崩溃的原因！")
    for idx, row in bad_df.head().iterrows():
        print(f"  - 样本 {idx} 包含非法 Token: {row['hallucinated_tokens']}")
else:
    print("✅ 未发现任何幻觉视觉控制符。")