#!/usr/bin/env python3
"""
Diagnostic 1: Check whether answer_suffix contains special/image token IDs.

WHAT THIS CHECKS
----------------
In teacher_manager.py, the RLSD answer suffix is built as:
    answer_suffix = f"\n\nThe answer is: {ground_truth}"
    answer_ids = text_tokenizer.encode(answer_suffix, add_special_tokens=False)

If any token in answer_ids happens to be:
  - image_pad  (Qwen3-VL: 151655)
  - video_pad  (Qwen3-VL: 151656)
  - vision_start (151652) / vision_end (151653)
  - any other special token

… then the spliced sequence [prompt_ids + answer_ids + response_ids] would
contain extra "visual" tokens that were NOT in the original prompt_ids, and
vLLM / Qwen3-VL's masked_scatter assertion might fail.

HOW TO RUN
----------
    python diag_01_check_answer_suffix_tokens.py \
        --parquet /lpai/volumes/base-4o-lx-my/zhenglihao/data/OPD/MMFineReason-verl-format/train.parquet \
        --model   /lpai/dataset/zhenglihao-model/0-1-2/Qwen3-VL-8B-Instruct
"""

import argparse
import sys
from collections import Counter

import pandas as pd
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--show-n", type=int, default=10,
        help="Print up to N offending samples in detail"
    )
    args = parser.parse_args()

    print(f"Loading tokenizer from {args.model} …")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    # Collect all special token IDs for cross-reference reporting.
    special_ids: dict[int, str] = {}
    for tok_str, tok_id in tok.get_added_vocab().items():
        special_ids[tok_id] = tok_str

    KNOWN_VISUAL_IDS = {
        151652: "<|vision_start|>",
        151653: "<|vision_end|>",
        151654: "<|vision_pad|>",
        151655: "<|image_pad|>",
        151656: "<|video_pad|>",
    }

    print(f"\nKnown visual token IDs: {KNOWN_VISUAL_IDS}")
    print(f"Total special tokens in vocab: {len(special_ids)}\n")
    print(f"Loading parquet {args.parquet} …")
    df = pd.read_parquet(args.parquet)
    print(f"  rows: {len(df)}  columns: {list(df.columns)}\n")

    # ------------------------------------------------------------------ #
    # Locate ground_truth column.
    # In MMFineReason verl-format, it lives inside the reward_model column
    # as a list of dicts, OR as a flat ground_truth / answer column.
    # ------------------------------------------------------------------ #
    if "ground_truth" in df.columns:
        answers = df["ground_truth"].tolist()
    elif "reward_model" in df.columns:
        first = df["reward_model"].iloc[0]
        if isinstance(first, dict) and "ground_truth" in first:
            answers = [row["ground_truth"] for row in df["reward_model"]]
        else:
            print("ERROR: reward_model column doesn't contain dicts with 'ground_truth'.")
            sys.exit(1)
    else:
        print("ERROR: Could not find ground_truth in parquet. Available columns:", list(df.columns))
        sys.exit(1)

    print(f"Found {len(answers)} ground-truth answers. Tokenising answer_suffix for each …\n")

    hit_ids: Counter = Counter()          # visual/special token hit counts
    offending: list[dict] = []            # detailed records

    for i, answer in enumerate(answers):
        suffix = f"\n\nThe answer is: {answer}"
        ids = tok.encode(suffix, add_special_tokens=False)

        hits = {tid: special_ids.get(tid, f"<unknown_{tid}>")
                for tid in ids if tid in special_ids}
        visual_hits = {tid: name for tid, name in hits.items() if tid in KNOWN_VISUAL_IDS}

        if visual_hits:
            hit_ids.update(visual_hits.keys())
            offending.append({
                "row": i,
                "answer": answer[:120],
                "suffix": suffix[:160],
                "visual_ids": visual_hits,
            })

    # ------------------------------------------------------------------ #
    # Summary
    # ------------------------------------------------------------------ #
    print("=" * 70)
    if not offending:
        print("✅  CLEAN: No visual/image-pad token IDs found in any answer_suffix.")
        print("    Suggestion 1 can be ruled out as a cause of the BUG-11 crash.")
    else:
        print(f"⚠️  FOUND {len(offending)} samples whose answer_suffix tokenises to visual IDs!\n")
        print(f"  Visual token hit breakdown: {dict(hit_ids)}\n")
        print(f"  Showing up to {args.show_n} offending samples:")
        for rec in offending[: args.show_n]:
            print(f"\n  Row {rec['row']}:")
            print(f"    answer   : {rec['answer']}")
            print(f"    suffix   : {rec['suffix']}")
            print(f"    visual_ids: {rec['visual_ids']}")
    print("=" * 70)

    # ------------------------------------------------------------------ #
    # Extra: scan raw answer text for special-token-looking substrings
    # (e.g. literal "<|image_pad|>" in a ground truth)
    # ------------------------------------------------------------------ #
    print("\n--- Scanning raw answer text for '<|...>' patterns ---")
    import re
    pattern = re.compile(r"<\|[^|>]+\|>")
    raw_hits = []
    for i, answer in enumerate(answers):
        matches = pattern.findall(str(answer))
        if matches:
            raw_hits.append((i, answer[:120], matches))

    if not raw_hits:
        print("✅  No '<|...|>' patterns found in raw answer text.")
    else:
        print(f"⚠️  Found {len(raw_hits)} answers containing '<|...|>' patterns!")
        for row, ans, matches in raw_hits[: args.show_n]:
            print(f"  Row {row}: {matches!r}  |  answer: {ans!r}")


if __name__ == "__main__":
    main()
