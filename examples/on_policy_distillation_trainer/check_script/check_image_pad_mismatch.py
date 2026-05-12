"""
验证 Qwen3-VL processor 处理训练集时 image_pad token 数量是否等于 pixel_values features 数量。

复现训练流水线的 tokenization 路径：
  1. _build_messages: 把 prompt content 里的 <image> 替换成 {"type":"image","image":PIL}
  2. apply_chat_template(messages_with_image_blocks, tokenize=False)
  3. processor(text=text, images=images)

用法：
    python check_script/check_image_pad_mismatch.py

如果有不匹配的样本，会打印出样本 index、token 数、feature 数、图片尺寸。
"""

import io
import re

import pandas as pd
from PIL import Image
from transformers import AutoProcessor

MODEL_PATH = "/lpai/dataset/zhenglihao-model/0-1-2/Qwen3-VL-8B-Instruct"
DATA_PATH = "/lpai/volumes/base-4o-lx-my/zhenglihao/data/OPD/MMFineReason-verl-format/train.parquet"

print("Loading processor...")
processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
_tok = getattr(processor, "tokenizer", processor)
IMAGE_TOKEN_ID = _tok.convert_tokens_to_ids("<|image_pad|>")
if IMAGE_TOKEN_ID is None or IMAGE_TOKEN_ID == _tok.unk_token_id:
    IMAGE_TOKEN_ID = 151655  # Qwen3-VL fallback
print(f"image_token_id = {IMAGE_TOKEN_ID}")

print("Loading data...")
df = pd.read_parquet(DATA_PATH)
print(f"Total samples: {len(df)}")


def build_messages(prompt_list, pil_images):
    """
    复现 verl RLHFDataset._build_messages：
    把 message content 里的 <image> 占位符替换成 {"type":"image","image":PIL}，
    其余文字片段变成 {"type":"text","text":...}。
    apply_chat_template 需要这种结构化 content 才能正确展开 image_pad token。
    """
    messages = [dict(m) for m in prompt_list]  # shallow copy
    img_offset = 0
    for msg in messages:
        content = msg.get("content", "")
        if not isinstance(content, str):
            continue
        segments = re.split(r"(<image>)", content)
        segments = [s for s in segments if s]
        content_list = []
        for seg in segments:
            if seg == "<image>":
                assert img_offset < len(pil_images)
                content_list.append({"type": "image", "image": pil_images[img_offset]})
                img_offset += 1
            else:
                content_list.append({"type": "text", "text": seg})
        msg["content"] = content_list
    return messages


mismatches = []
for idx in range(len(df)):
    row = df.iloc[idx]
    img_list = row["images"]
    prompt_list = row["prompt"]

    pil_images = []
    for img_info in img_list:
        img = Image.open(io.BytesIO(img_info["bytes"])).convert("RGB")
        pil_images.append(img)

    if not pil_images:
        continue

    # Step 1: build structured messages (mirrors _build_messages in rl_dataset.py)
    messages = build_messages(prompt_list.tolist(), pil_images)

    # Step 2: apply_chat_template on structured messages (no raw images passed here)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # Step 3: processor tokenizes and encodes pixel_values
    try:
        out = processor(text=text, images=pil_images, return_tensors="pt")
    except Exception as e:
        print(f"[{idx}] processor error: {e}", flush=True)
        continue

    input_ids = out["input_ids"][0]
    pixel_values = out.get("pixel_values")
    if pixel_values is None:
        continue

    n_tokens = (input_ids == IMAGE_TOKEN_ID).sum().item()
    n_features = pixel_values.shape[0]

    if n_tokens != n_features:
        img_sizes = [img.size for img in pil_images]
        mismatches.append((idx, n_tokens, n_features, img_sizes))
        print(
            f"[{idx}] MISMATCH: tokens={n_tokens}, features={n_features}, "
            f"diff={n_tokens - n_features}, img_sizes={img_sizes}",
            flush=True,
        )

    if idx % 5000 == 0 and idx > 0:
        print(f"  checked {idx}/{len(df)}, mismatches so far: {len(mismatches)}", flush=True)

print(f"\nDone. Total mismatches: {len(mismatches)} / {len(df)}")
for m in mismatches[:20]:
    print(f"  idx={m[0]}, tokens={m[1]}, features={m[2]}, diff={m[1]-m[2]}, sizes={m[3]}")
