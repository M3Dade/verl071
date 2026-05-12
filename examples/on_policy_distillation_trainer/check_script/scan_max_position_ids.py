# import os
# import io
# import sys
# import math
# import traceback
# import argparse
# import pandas as pd
# import numpy as np

# from PIL import Image
# from transformers import AutoProcessor
# from qwen_vl_utils import process_vision_info


# VISION_START_ID = 151652
# VISION_END_ID = 151653
# IMAGE_PAD_ID = 151655
# VIDEO_PAD_ID = 151656


# def parse_args():
#     parser = argparse.ArgumentParser(description="Scan train.parquet and find max Qwen3-VL position_ids.")
#     parser.add_argument(
#         "--model_path",
#         type=str,
#         default="/lpai/dataset/zhenglihao-model/0-1-2/Qwen3-VL-8B-Instruct",
#         help="Local Qwen3-VL model path"
#     )
#     parser.add_argument(
#         "--parquet_path",
#         type=str,
#         default="/lpai/volumes/base-4o-lx-my/zhenglihao/data/OPD/MMFineReason-verl-format/train.parquet",
#         help="Path to train.parquet"
#     )
#     parser.add_argument(
#         "--output_csv",
#         type=str,
#         default="scan_position_ids_results.csv",
#         help="Where to save scan results"
#     )
#     parser.add_argument(
#         "--topk",
#         type=int,
#         default=20,
#         help="How many top samples to print"
#     )
#     parser.add_argument(
#         "--limit",
#         type=int,
#         default=-1,
#         help="Limit number of rows to scan; -1 means full scan"
#     )
#     parser.add_argument(
#         "--text_fallback",
#         type=str,
#         default="Describe the image.",
#         help="Fallback text if no prompt column exists"
#     )
#     return parser.parse_args()


# def infer_columns(df):
#     cols = df.columns.tolist()

#     image_col = None
#     for c in ["images", "image"]:
#         if c in cols:
#             image_col = c
#             break

#     prompt_col = None
#     for c in ["prompt", "teacher_prompt", "question", "text"]:
#         if c in cols:
#             prompt_col = c
#             break

#     return image_col, prompt_col


# def decode_single_image(x):
#     """
#     Decode one image object into PIL.Image.
#     Supports:
#       - PIL.Image
#       - bytes
#       - str path
#       - dict with {"bytes": ...} or {"path": ...}
#     """
#     if isinstance(x, Image.Image):
#         return x.convert("RGB")

#     if isinstance(x, bytes):
#         return Image.open(io.BytesIO(x)).convert("RGB")

#     if isinstance(x, str):
#         # Assume file path
#         return Image.open(x).convert("RGB")

#     if isinstance(x, dict):
#         if "bytes" in x and x["bytes"] is not None:
#             return Image.open(io.BytesIO(x["bytes"])).convert("RGB")
#         if "path" in x and x["path"] is not None:
#             return Image.open(x["path"]).convert("RGB")

#     raise TypeError(f"Unsupported single image type: {type(x)}")


# def decode_image_field(x):
#     """
#     Decode image field from a row.
#     Supports:
#       - single image object
#       - list / ndarray of image objects
#     Returns:
#       images: list[PIL.Image]
#     """
#     if isinstance(x, (list, tuple, np.ndarray)):
#         imgs = []
#         for item in x:
#             imgs.append(decode_single_image(item))
#         if len(imgs) == 0:
#             raise ValueError("Image list is empty.")
#         return imgs

#     # single image
#     return [decode_single_image(x)]


# def build_messages(images, text_prompt):
#     content = []
#     for img in images:
#         content.append({"type": "image", "image": img})
#     content.append({"type": "text", "text": text_prompt})
#     return [{"role": "user", "content": content}]


# def count_special_tokens(input_ids_1d):
#     ids = input_ids_1d.tolist()
#     return {
#         "vision_start_count": ids.count(VISION_START_ID),
#         "vision_end_count": ids.count(VISION_END_ID),
#         "image_pad_count": ids.count(IMAGE_PAD_ID),
#         "video_pad_count": ids.count(VIDEO_PAD_ID),
#     }


# def analyze_position_ids(position_ids):
#     """
#     Return a dict:
#       - pos_shape
#       - pos_global_max
#       - pos_global_min
#       - pos_dim0_max/...
#     """
#     out = {
#         "pos_shape": str(tuple(position_ids.shape)),
#         "pos_global_max": int(position_ids.max().item()),
#         "pos_global_min": int(position_ids.min().item()),
#         "pos_dim0_max": None,
#         "pos_dim1_max": None,
#         "pos_dim2_max": None,
#         "pos_dim0_min": None,
#         "pos_dim1_min": None,
#         "pos_dim2_min": None,
#     }

#     if position_ids.dim() == 3:
#         shape = tuple(position_ids.shape)

#         # Case A: [3, B, L]
#         if shape[0] == 3:
#             out["pos_dim0_max"] = int(position_ids[0].max().item())
#             out["pos_dim1_max"] = int(position_ids[1].max().item())
#             out["pos_dim2_max"] = int(position_ids[2].max().item())
#             out["pos_dim0_min"] = int(position_ids[0].min().item())
#             out["pos_dim1_min"] = int(position_ids[1].min().item())
#             out["pos_dim2_min"] = int(position_ids[2].min().item())

#         # Case B: [B, 3, L]
#         elif shape[1] == 3:
#             out["pos_dim0_max"] = int(position_ids[:, 0, :].max().item())
#             out["pos_dim1_max"] = int(position_ids[:, 1, :].max().item())
#             out["pos_dim2_max"] = int(position_ids[:, 2, :].max().item())
#             out["pos_dim0_min"] = int(position_ids[:, 0, :].min().item())
#             out["pos_dim1_min"] = int(position_ids[:, 1, :].min().item())
#             out["pos_dim2_min"] = int(position_ids[:, 2, :].min().item())

#     return out


# def safe_get_prompt(row, prompt_col, fallback):
#     if prompt_col is None:
#         return fallback
#     val = row[prompt_col]
#     if val is None:
#         return fallback
#     val = str(val)
#     if len(val.strip()) == 0:
#         return fallback
#     return val


# def main():
#     args = parse_args()

#     print("=" * 80)
#     print("Loading processor")
#     print("=" * 80)
#     print(f"model_path = {args.model_path}")
#     processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)

#     print("\n" + "=" * 80)
#     print("Loading parquet")
#     print("=" * 80)
#     print(f"parquet_path = {args.parquet_path}")
#     df = pd.read_parquet(args.parquet_path)
#     print(f"num_rows = {len(df)}")
#     print(f"columns = {df.columns.tolist()}")

#     image_col, prompt_col = infer_columns(df)
#     if image_col is None:
#         raise ValueError(f"Cannot find image column in {df.columns.tolist()}")

#     print(f"\nDetected image_col = {image_col}")
#     print(f"Detected prompt_col = {prompt_col}")

#     n = len(df) if args.limit < 0 else min(len(df), args.limit)
#     print(f"Will scan {n} rows")

#     results = []
#     error_count = 0

#     global_best = {
#         "idx": None,
#         "pos_global_max": -1,
#     }

#     for idx in range(n):
#         try:
#             row = df.iloc[idx]

#             images = decode_image_field(row[image_col])
#             prompt_text = safe_get_prompt(row, prompt_col, args.text_fallback)

#             messages = build_messages(images, prompt_text)

#             text = processor.apply_chat_template(
#                 messages,
#                 tokenize=False,
#                 add_generation_prompt=True,
#             )

#             image_inputs, video_inputs = process_vision_info(messages)

#             inputs = processor(
#                 text=[text],
#                 images=image_inputs,
#                 videos=video_inputs,
#                 padding=True,
#                 return_tensors="pt",
#             )

#             input_ids = inputs["input_ids"]
#             seq_len = int(input_ids.shape[-1])

#             pos_info = {
#                 "pos_shape": None,
#                 "pos_global_max": None,
#                 "pos_global_min": None,
#                 "pos_dim0_max": None,
#                 "pos_dim1_max": None,
#                 "pos_dim2_max": None,
#                 "pos_dim0_min": None,
#                 "pos_dim1_min": None,
#                 "pos_dim2_min": None,
#             }

#             if "position_ids" in inputs:
#                 position_ids = inputs["position_ids"]
#                 pos_info = analyze_position_ids(position_ids)

#             special = count_special_tokens(input_ids[0])

#             image_sizes = [f"{img.size[0]}x{img.size[1]}" for img in images]

#             item = {
#                 "row_idx": idx,
#                 "num_images": len(images),
#                 "image_sizes": "|".join(image_sizes),
#                 "seq_len": seq_len,
#                 **pos_info,
#                 **special,
#                 "prompt_preview": prompt_text[:200].replace("\n", "\\n"),
#             }
#             results.append(item)

#             pos_val = item["pos_global_max"] if item["pos_global_max"] is not None else -1
#             if pos_val > global_best["pos_global_max"]:
#                 global_best["idx"] = idx
#                 global_best["pos_global_max"] = pos_val
#                 print(
#                     f"[NEW BEST] idx={idx} seq_len={seq_len} "
#                     f"pos_global_max={pos_val} image_sizes={item['image_sizes']}"
#                 )
#             elif idx % 50 == 0:
#                 print(
#                     f"[{idx}/{n}] seq_len={seq_len} "
#                     f"pos_global_max={item['pos_global_max']} image_sizes={item['image_sizes']}"
#                 )

#         except Exception as e:
#             error_count += 1
#             err_msg = f"{type(e).__name__}: {str(e)}"
#             print(f"[ERROR] idx={idx} -> {err_msg}")

#             results.append({
#                 "row_idx": idx,
#                 "num_images": None,
#                 "image_sizes": None,
#                 "seq_len": None,
#                 "pos_shape": None,
#                 "pos_global_max": None,
#                 "pos_global_min": None,
#                 "pos_dim0_max": None,
#                 "pos_dim1_max": None,
#                 "pos_dim2_max": None,
#                 "pos_dim0_min": None,
#                 "pos_dim1_min": None,
#                 "pos_dim2_min": None,
#                 "vision_start_count": None,
#                 "vision_end_count": None,
#                 "image_pad_count": None,
#                 "video_pad_count": None,
#                 "prompt_preview": None,
#                 "error": err_msg,
#             })

#     print("\n" + "=" * 80)
#     print("Scan finished")
#     print("=" * 80)
#     print(f"total_scanned = {n}")
#     print(f"errors = {error_count}")

#     result_df = pd.DataFrame(results)
#     result_df.to_csv(args.output_csv, index=False)
#     print(f"Saved CSV to: {args.output_csv}")

#     ok_df = result_df[result_df["pos_global_max"].notna()].copy()

#     if len(ok_df) == 0:
#         print("No valid samples found.")
#         return

#     ok_df = ok_df.sort_values(by="pos_global_max", ascending=False)

#     print("\n" + "=" * 80)
#     print(f"Top {args.topk} samples by pos_global_max")
#     print("=" * 80)
#     show_cols = [
#         "row_idx",
#         "num_images",
#         "image_sizes",
#         "seq_len",
#         "pos_shape",
#         "pos_global_max",
#         "pos_dim0_max",
#         "pos_dim1_max",
#         "pos_dim2_max",
#         "vision_start_count",
#         "vision_end_count",
#         "image_pad_count",
#         "video_pad_count",
#     ]
#     print(ok_df[show_cols].head(args.topk).to_string(index=False))

#     print("\n" + "=" * 80)
#     print("Global summary")
#     print("=" * 80)
#     print(f"max seq_len = {int(ok_df['seq_len'].max())}")
#     print(f"max pos_global_max = {int(ok_df['pos_global_max'].max())}")

#     if ok_df["pos_dim0_max"].notna().any():
#         print(f"max pos_dim0_max = {int(ok_df['pos_dim0_max'].max())}")
#     if ok_df["pos_dim1_max"].notna().any():
#         print(f"max pos_dim1_max = {int(ok_df['pos_dim1_max'].max())}")
#     if ok_df["pos_dim2_max"].notna().any():
#         print(f"max pos_dim2_max = {int(ok_df['pos_dim2_max'].max())}")

#     over_13313 = ok_df[ok_df["pos_global_max"] >= 13313]
#     print(f"num samples with pos_global_max >= 13313: {len(over_13313)}")

#     if len(over_13313) > 0:
#         print("\nSamples exceeding 13313:")
#         print(over_13313[show_cols].head(args.topk).to_string(index=False))


# if __name__ == "__main__":
#     main()
import pandas as pd
import numpy as np

parquet_path = "/lpai/volumes/base-4o-lx-my/zhenglihao/code/labs/verl-0.7.1/verl_checkpoints/rlsd_paper_reproduction_h200_ray_auto/rlsd/model-Qwen3-VL-8B-Instruct/mmfinereason_2node16gpu_mbsz4/train/rollout_step_38.parquet"

df = pd.read_parquet(parquet_path)

print("Columns:", df.columns.tolist())
print(f"num_rows = {len(df)}")

# 基础长度统计
df["prompt_len"] = df["prompts"].apply(len)
df["response_len"] = df["responses"].apply(len)
df["input_len"] = df["input_ids"].apply(len)









