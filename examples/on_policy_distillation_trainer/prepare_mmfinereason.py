"""
Convert MMFineReason-SFT-123K (raw HuggingFace format) to verl training format.

Raw columns:
  question   : str, contains '<image>' tag
  answer     : str, ground truth final answer
  image      : Image() — PIL Image when decoded
  (others not used for GRPO/GRPO+OPD)

Output columns (matching geo3k verl format):
  images         : Sequence(Image()) — list containing the single image
  data_source    : str
  prompt         : list of {role, content} dicts  — student prompt (question only)
  teacher_prompt : list of {role, content} dicts  — privileged prompt (question + answer r)
                   Used by RLSD teacher model. Δ_t = log P_T(y|x,r) − log P_S(y|x).
                   For GRPO / GRPO+OPD experiments this column is unused.
  ability        : str
  reward_model   : {ground_truth: str, style: str}
  extra_info     : {answer, id, source, pass_rate}

Why not load raw data directly:
  - column names differ (question→prompt, answer→reward_model, image→images)
  - prompt must be a list of role/content dicts
  - reward_model must be a structured dict
  - image must be wrapped in a list

Usage:
  python prepare_mmfinereason.py \
      --input_dir /lpai/dataset/.../data \
      --output_dir /lpai/dataset/.../verl_format \
      --train_shards 0-16 \
      --val_shard 17
"""

import argparse
import glob
import os

import datasets
from datasets import Features, Image, Sequence, Value

OUTPUT_FEATURES = Features({
    "images": Sequence(Image()),
    "data_source": Value("string"),
    "prompt": [{"role": Value("string"), "content": Value("string")}],
    "teacher_prompt": [{"role": Value("string"), "content": Value("string")}],
    "ability": Value("string"),
    "reward_model": {"ground_truth": Value("string"), "style": Value("string")},
    "extra_info": {
        "answer": Value("string"),
        "id": Value("string"),
        "source": Value("string"),
        "pass_rate": Value("float64"),
    },
})

THINKING_INSTRUCTION = (
    " You FIRST think about the reasoning process as an internal monologue "
    "and then provide the final answer. "
    "The reasoning process MUST BE enclosed within <think> </think> tags. "
    "The final answer MUST BE put in \\boxed{}."
)


def make_process_fn():
    def process_fn(example):
        question = example["question"]  # already has '<image>' tag

        if "<think>" not in question and "\\boxed{}" not in question:
            question = question.rstrip() + THINKING_INSTRUCTION

        answer = str(example["answer"]).strip()

        # Teacher prompt: question + ground-truth answer r (privileged info for RLSD).
        # The teacher model is conditioned on r, enabling Δ_t = log P_T(y|x,r) − log P_S(y|x).
        # For GRPO / GRPO+OPD experiments this field is present but ignored.
        teacher_question = question + f"\n\nThe answer is: {answer}"

        return {
            # Wrap single image in list; HuggingFace encodes PIL→bytes on to_parquet()
            "images": [example["image"]],
            "data_source": "MMFineReason",
            "prompt": [{"role": "user", "content": question}],
            "teacher_prompt": [{"role": "user", "content": teacher_question}],
            "ability": "math",
            "reward_model": {
                "ground_truth": answer,
                "style": "rule",
            },
            "extra_info": {
                "answer": answer,
                "id": str(example["id"]),
                "source": str(example.get("source", "")),
                "pass_rate": float(example.get("pass_rate", 0.0)),
            },
        }

    return process_fn


def shard_paths(input_dir: str, indices: list[int]) -> list[str]:
    return [os.path.join(input_dir, f"train-{i:05d}-of-00018.parquet") for i in indices]


def parse_shard_range(s: str) -> list[int]:
    if "-" in s:
        start, end = s.split("-")
        return list(range(int(start), int(end) + 1))
    return [int(s)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dir",
        default="/lpai/dataset/zhenglihao-data/0-1-1/MMFineReason-SFT-123K-Qwen3-VL-235B-Thinking/data",
    )
    parser.add_argument(
        "--output_dir",
        default="/lpai/volumes/base-4o-lx-my/zhenglihao/data/OPD/MMFineReason-verl-format",
    )
    parser.add_argument("--train_shards", default="0-16")
    parser.add_argument("--val_shard", default="17")
    parser.add_argument("--num_proc", type=int, default=8)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    process_fn = make_process_fn()

    splits = {
        "train": parse_shard_range(args.train_shards),
        "val": parse_shard_range(args.val_shard),
    }

    for split, indices in splits.items():
        files = shard_paths(args.input_dir, indices)
        print(f"\nLoading {split} ({len(files)} shards)...")

        # Load via datasets — preserves Image() feature type correctly
        ds = datasets.load_dataset("parquet", data_files=files, split="train")
        print(f"  Loaded {len(ds)} rows. Features: {ds.features}")

        # Filter out samples with tiny images (min dimension < 32).
        # Qwen3-VL vision encoder uses patch_size=16, merge_size=2, so the minimum
        # processable dimension is 16*2=32 pixels. Images smaller than this cause
        # a CUDA masked_scatter assertion failure in vLLM's vision encoder.
        before = len(ds)
        ds = ds.filter(
            lambda ex: ex["image"].width >= 32 and ex["image"].height >= 32,
            num_proc=args.num_proc,
            desc=f"Filtering tiny images ({split})",
        )
        print(f"  Filtered {before - len(ds)} tiny-image samples (kept {len(ds)})")

        print(f"  Converting...")
        ds = ds.map(
            process_fn,
            num_proc=args.num_proc,
            remove_columns=ds.column_names,
            features=OUTPUT_FEATURES,
            desc=f"Converting {split}",
        )

        out_path = os.path.join(args.output_dir, f"{split}.parquet")
        ds.to_parquet(out_path)
        print(f"  Saved → {out_path} ({len(ds)} rows)")
        print(f"  Output features: {ds.features}")

    print("\nDone.")


if __name__ == "__main__":
    main()
