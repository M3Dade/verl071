import pandas as pd
import numpy as np  # 补上了这个缺失的 import
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info
import torch
import PIL.Image
import io

# 1. 加载你的本地 Processor
model_path = "/lpai/dataset/zhenglihao-model/0-1-2/Qwen3-VL-8B-Instruct"
print(f"正在加载 Processor: {model_path} ...")
processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

# 2. 加载 Parquet
parquet_path = "/lpai/volumes/base-4o-lx-my/zhenglihao/data/OPD/MMFineReason-verl-format/train.parquet"
print(f"正在加载数据集: {parquet_path} ...")
df = pd.read_parquet(parquet_path)

print(f"数据集实际包含的列: {df.columns.tolist()}")

# 3. 确定图像列名
image_col = 'images' if 'images' in df.columns else 'image' if 'image' in df.columns else None

if not image_col:
    raise ValueError("数据集中找不到 image 或 images 列，请检查上面的列名输出！")

# 我们找一张分辨率可能比较极端的图片（简单起见先拿第一条测试，如果你知道哪条数据最变态，可以修改 iloc[0]）
sample = df.iloc[0] 
img_data = sample[image_col]

# 处理多图列表的情况，取出第一张图
if isinstance(img_data, list) or isinstance(img_data, np.ndarray):
    img_data = img_data[0]

# 如果 img_data 是 bytes，我们需要转换成 PIL Image 给 processor
if isinstance(img_data, bytes):
    img_data = PIL.Image.open(io.BytesIO(img_data))

print(f"成功提取图片！即将进行 Qwen3-VL 底层视觉处理...")

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": img_data},
            {"type": "text", "text": "Dummy text for position id calculation"}
        ],
    }
]

# 让 processor 真实模拟组装过程
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
image_inputs, video_inputs = process_vision_info(messages)

print("正在计算 Position IDs (这真实模拟了 vLLM 里的底层张量分配)...")
inputs = processor(
    text=[text],
    images=image_inputs,
    videos=video_inputs,
    padding=True,
    return_tensors="pt",
)

# 直接抓取模型计算出的真实 3D Position IDs
position_ids = inputs["position_ids"]

print("\n" + "="*50)
print(f"📊 该样本的真实 Token 数量 (序列长度): {inputs['input_ids'].shape[1]}")
print(f"🌋 该样本计算出的 Position ID 最大数值: {position_ids.max().item()}")
print("="*50 + "\n")

if position_ids.max().item() >= 13313:
    print("🎯 铁证如山：Token 总数完全合法，但二维图片维度膨胀，直接导致 Position ID 的数值击穿了 13313 的限制！")
    print("👉 请立刻去修改 run_rlsd_mmfinereason.sh，把 TEACHER_MAX_MODEL_LEN 改为 32768！")
else:
    print("这个样本还没击穿 13313。但由于 Qwen3-VL 的动态分辨率特性，数据集中必然存在更长/更宽的图片。")
    print("👉 强烈建议把 TEACHER_MAX_MODEL_LEN 设置为 32768，这是解决多模态 RoPE 越界最根本的方案。")