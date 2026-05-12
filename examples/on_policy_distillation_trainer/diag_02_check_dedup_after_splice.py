#!/usr/bin/env python3
"""
Diagnostic 2: Force-run dedup after RLSD splice and verify no image_pad tokens leak.

WHAT THIS CHECKS
----------------
In teacher_manager.py (lines 182-188), the RLSD splice is:

    answer_tensor  = torch.tensor(answer_ids, dtype=torch.int32)
    prompt_tensor  = torch.tensor(sequence_ids[:prompt_length], dtype=torch.int32)
    response_tensor= torch.tensor(sequence_ids[prompt_length:], dtype=torch.int32)
    sequence_ids   = torch.cat([prompt_tensor, answer_tensor, response_tensor])

The concern:
  (a) answer_suffix tokenises to image_pad (151655) or video_pad (151656)
      → new visual tokens injected mid-sequence
  (b) last token of prompt_tensor == image_pad AND
      first token of answer_tensor == image_pad
      → consecutive duplicate at the prompt/suffix boundary
      → dedup would collapse them, changing sequence length

If either (a) or (b) is true, vLLM's masked_scatter assertion can fire.

HOW TO RUN
----------
    # Full scan of all parquet rows (may take a few minutes):
    python diag_02_check_dedup_after_splice.py \
        --parquet /lpai/volumes/base-4o-lx-my/zhenglihao/data/OPD/MMFineReason-verl-format/train.parquet \
        --model   /lpai/dataset/zhenglihao-model/0-1-2/Qwen3-VL-8B-Instruct

    # Quick mode: tokenise prompts with images for N samples and check splice boundary
    python diag_02_check_dedup_after_splice.py \
        --parquet /lpai/volumes/base-4o-lx-my/zhenglihao/data/OPD/MMFineReason-verl-format/train.parquet \
        --model   /lpai/dataset/zhenglihao-model/0-1-2/Qwen3-VL-8B-Instruct \
        --n-samples 200 \
        --tokenize-images   # slower but checks real image_pad positions in prompt
"""

import argparse
import sys
from io import BytesIO

import numpy as np
import pandas as pd
import torch
from transformers import AutoProcessor, AutoTokenizer

IMAGE_PAD_ID  = 151655   # <|image_pad|>
VIDEO_PAD_ID  = 151656   # <|video_pad|>
VISION_IDS    = {IMAGE_PAD_ID, VIDEO_PAD_ID}

ANSWER_SUFFIX_TEMPLATE = "\n\nThe answer is: {}"


# --------------------------------------------------------------------------- #
# Same dedup function as verl/workers/rollout/utils.py                        #
# --------------------------------------------------------------------------- #
def qwen2_5_vl_dedup_image_tokens(prompt_ids: list[int], processor) -> list[int]:
    if (
        processor is not None
        and hasattr(processor, "image_processor")
        and "Qwen2VLImageProcessor" in processor.image_processor.__class__.__name__
    ):
        ids = np.array(prompt_ids)
        mask = np.ones(len(ids), dtype=bool)
        is_val = (ids == processor.image_token_id) | (ids == processor.video_token_id)
        mask[1:] &= ~(is_val[1:] & is_val[:-1])
        return ids[mask].tolist()
    return prompt_ids


def check_processor_dedup_attr(processor):
    """Confirm that dedup will actually run (i.e. the attribute guard passes)."""
    has_img_proc = hasattr(processor, "image_processor")
    cls_name = processor.image_processor.__class__.__name__ if has_img_proc else "(none)"
    will_run = has_img_proc and "Qwen2VLImageProcessor" in cls_name
    print(f"  processor.image_processor class : {cls_name}")
    print(f"  dedup will execute              : {will_run}")
    if will_run:
        print(f"  processor.image_token_id        : {getattr(processor, 'image_token_id', 'MISSING')}")
        print(f"  processor.video_token_id        : {getattr(processor, 'video_token_id', 'MISSING')}")
    return will_run


# --------------------------------------------------------------------------- #
# Splice simulation                                                            #
# --------------------------------------------------------------------------- #
def simulate_splice_and_dedup(
    prompt_ids: list[int],
    answer: str,
    response_ids: list[int],
    text_tokenizer,
    processor,
    row_idx: int,
    verbose: bool = False,
) -> dict:
    """
    Simulate the teacher_manager.py RLSD splice and check whether dedup changes
    the result.

    Returns a dict with diagnostic fields.
    """
    answer_suffix = ANSWER_SUFFIX_TEMPLATE.format(answer)
    answer_ids = text_tokenizer.encode(answer_suffix, add_special_tokens=False)

    prompt_tensor   = torch.tensor(prompt_ids, dtype=torch.int32)
    answer_tensor   = torch.tensor(answer_ids, dtype=torch.int32)
    response_tensor = torch.tensor(response_ids, dtype=torch.int32)
    spliced = torch.cat([prompt_tensor, answer_tensor, response_tensor]).tolist()

    deduped = qwen2_5_vl_dedup_image_tokens(spliced, processor)

    # ---- counts ----
    n_img_pad_prompt   = sum(1 for t in prompt_ids  if t in VISION_IDS)
    n_img_pad_answer   = sum(1 for t in answer_ids  if t in VISION_IDS)
    n_img_pad_response = sum(1 for t in response_ids if t in VISION_IDS)
    n_before = len(spliced)
    n_after  = len(deduped)
    removed  = n_before - n_after

    # ---- boundary check ----
    boundary_a_hit = (
        len(prompt_ids) > 0 and len(answer_ids) > 0
        and prompt_ids[-1] in VISION_IDS and answer_ids[0] in VISION_IDS
    )
    boundary_b_hit = (
        len(answer_ids) > 0 and len(response_ids) > 0
        and answer_ids[-1] in VISION_IDS and response_ids[0] in VISION_IDS
    )

    result = {
        "row"              : row_idx,
        "n_img_pad_prompt" : n_img_pad_prompt,
        "n_img_pad_answer" : n_img_pad_answer,
        "n_img_pad_response": n_img_pad_response,
        "len_before"       : n_before,
        "len_after"        : n_after,
        "removed"          : removed,
        "boundary_A"       : boundary_a_hit,   # prompt[-1]/answer[0] both visual
        "boundary_B"       : boundary_b_hit,   # answer[-1]/response[0] both visual
        "answer_ids_visual": [t for t in answer_ids if t in VISION_IDS],
        "answer_prefix_ids": answer_ids[:8],
        "prompt_suffix_ids": prompt_ids[-5:] if prompt_ids else [],
    }

    if verbose or removed > 0 or boundary_a_hit or boundary_b_hit:
        print(f"\n  [Row {row_idx}]")
        print(f"    answer_suffix     : {answer_suffix[:80]!r}")
        print(f"    answer_ids[:8]    : {answer_ids[:8]}")
        print(f"    prompt_ids[-5:]   : {prompt_ids[-5:]}")
        print(f"    visual in answer  : {result['answer_ids_visual']}")
        print(f"    boundary_A (P→A)  : {boundary_a_hit}")
        print(f"    boundary_B (A→R)  : {boundary_b_hit}")
        print(f"    dedup removed     : {removed} tokens")

    return result


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--model",   required=True)
    parser.add_argument("--n-samples", type=int, default=0,
                        help="0 = all rows; >0 = first N rows (faster)")
    parser.add_argument("--tokenize-images", action="store_true",
                        help="Actually tokenise images via Qwen3-VL processor to "
                             "get real image_pad positions in prompt_ids "
                             "(requires PIL + enough CPU RAM)")
    args = parser.parse_args()

    # ---------------------------------------------------------------------- #
    # Load processor / tokenizer                                              #
    # ---------------------------------------------------------------------- #
    print(f"Loading processor from {args.model} …")
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    text_tokenizer = getattr(processor, "tokenizer", processor)

    print("\n[Dedup guard check]")
    dedup_will_run = check_processor_dedup_attr(processor)
    if not dedup_will_run:
        print("\n⚠️  WARNING: dedup_will_run=False – qwen2_5_vl_dedup_image_tokens is a no-op!")
        print("   This means ALL consecutive image_pad pairs survive → BUG-11 vector is open.")

    # ---------------------------------------------------------------------- #
    # Load parquet                                                             #
    # ---------------------------------------------------------------------- #
    print(f"\nLoading parquet {args.parquet} …")
    df = pd.read_parquet(args.parquet)
    if args.n_samples > 0:
        df = df.head(args.n_samples)
    print(f"  Processing {len(df)} rows.\n")

    # ---- Locate ground_truth ----
    if "ground_truth" in df.columns:
        answers = df["ground_truth"].tolist()
    elif "reward_model" in df.columns:
        first = df["reward_model"].iloc[0]
        if isinstance(first, dict) and "ground_truth" in first:
            answers = [row["ground_truth"] for row in df["reward_model"]]
        else:
            print("ERROR: reward_model does not contain dicts with 'ground_truth'")
            sys.exit(1)
    else:
        print("ERROR: No ground_truth column found. Columns:", list(df.columns))
        sys.exit(1)

    # ---------------------------------------------------------------------- #
    # Mode A: lightweight – only tokenise answer_suffix, use synthetic prompt #
    # Mode B: full  – tokenise real images to get true prompt_ids             #
    # ---------------------------------------------------------------------- #
    results = []
    n_dedup_needed = 0
    n_boundary_a   = 0
    n_boundary_b   = 0
    n_answer_visual = 0

    if not args.tokenize_images:
        print("[Mode: lightweight – answer_suffix tokens only, synthetic prompt tail]")
        print("  (prompt_ids simulated as a 10-token tail ending with image_pad)")
        print("  This catches answer_suffix visual tokens and boundary_A if prompt ends with image_pad.\n")

        # Worst-case prompt: ends with IMAGE_PAD_ID
        synthetic_prompt = [100, 200, 300, IMAGE_PAD_ID, IMAGE_PAD_ID]   # simulate dedup already done
        # After internal dedup the tail is: [..., IMAGE_PAD_ID]
        synthetic_prompt_deduped = [100, 200, 300, IMAGE_PAD_ID]

        for i, answer in enumerate(answers):
            # Simulate: response is plain text (no visual tokens)
            response_ids = [500, 501, 502]
            r = simulate_splice_and_dedup(
                prompt_ids     = synthetic_prompt_deduped,
                answer         = str(answer),
                response_ids   = response_ids,
                text_tokenizer = text_tokenizer,
                processor      = processor,
                row_idx        = i,
                verbose        = False,
            )
            results.append(r)
            if r["removed"] > 0:           n_dedup_needed  += 1
            if r["boundary_A"]:            n_boundary_a    += 1
            if r["boundary_B"]:            n_boundary_b    += 1
            if r["answer_ids_visual"]:     n_answer_visual += 1

    else:
        print("[Mode: full – loading actual images and tokenising with processor]")
        try:
            from PIL import Image
        except ImportError:
            print("ERROR: pillow not installed. Install with: pip install pillow")
            sys.exit(1)

        # Locate image column
        image_col = None
        for col in ("image", "images"):
            if col in df.columns:
                image_col = col
                break
        if image_col is None:
            print("ERROR: No image/images column found in parquet. Columns:", list(df.columns))
            sys.exit(1)

        # Locate prompt column
        prompt_col = None
        for col in ("prompt", "teacher_prompt", "question", "data/prompt"):
            if col in df.columns:
                prompt_col = col
                break
        if prompt_col is None:
            print("WARNING: No known prompt column. Columns:", list(df.columns))
            print("  Falling back to first string column that isn't ground_truth/reward_model.")
            for col in df.columns:
                if col not in ("ground_truth", "reward_model", image_col) and df[col].dtype == object:
                    prompt_col = col
                    print(f"  Using column: {prompt_col}")
                    break
        if prompt_col is None:
            print("ERROR: Could not determine prompt column.")
            sys.exit(1)

        print(f"  image_col = {image_col},  prompt_col = {prompt_col}\n")

        for i, (answer, raw_img, prompt_text) in enumerate(
            zip(answers, df[image_col], df[prompt_col])
        ):
            # Decode image
            try:
                if isinstance(raw_img, bytes):
                    img = Image.open(BytesIO(raw_img)).convert("RGB")
                elif isinstance(raw_img, dict) and "bytes" in raw_img:
                    img = Image.open(BytesIO(raw_img["bytes"])).convert("RGB")
                else:
                    img = raw_img  # assume PIL already
            except Exception as e:
                print(f"  [Row {i}] Could not load image: {e} – skipping")
                continue

            # Tokenise with processor to get real image_pad tokens in prompt
            try:
                enc = processor(
                    text=str(prompt_text),
                    images=[img],
                    return_tensors="pt",
                    padding=False,
                )
                prompt_ids = enc["input_ids"][0].tolist()
            except Exception as e:
                print(f"  [Row {i}] Processor error: {e} – skipping")
                continue

            # Run dedup on prompt first (mirrors what rollout worker does)
            prompt_ids = qwen2_5_vl_dedup_image_tokens(prompt_ids, processor)

            # Synthetic response (no real rollout available)
            response_ids = [500, 501, 502]

            r = simulate_splice_and_dedup(
                prompt_ids     = prompt_ids,
                answer         = str(answer),
                response_ids   = response_ids,
                text_tokenizer = text_tokenizer,
                processor      = processor,
                row_idx        = i,
                verbose        = False,
            )
            results.append(r)
            if r["removed"] > 0:           n_dedup_needed  += 1
            if r["boundary_A"]:            n_boundary_a    += 1
            if r["boundary_B"]:            n_boundary_b    += 1
            if r["answer_ids_visual"]:     n_answer_visual += 1

            if (i + 1) % 500 == 0:
                print(f"  … processed {i+1}/{len(df)} rows")

    # ---------------------------------------------------------------------- #
    # Summary                                                                  #
    # ---------------------------------------------------------------------- #
    n_total = len(results)
    print("\n" + "=" * 70)
    print(f"SUMMARY  ({n_total} samples checked)")
    print("=" * 70)
    print(f"  dedup would remove tokens  : {n_dedup_needed}  (non-zero = forced re-dedup IS needed)")
    print(f"  boundary_A hits (P[-1]/A[0] both visual) : {n_boundary_a}")
    print(f"  boundary_B hits (A[-1]/R[0] both visual) : {n_boundary_b}")
    print(f"  answer_suffix contains visual token IDs  : {n_answer_visual}")
    print()
    if n_dedup_needed == 0 and n_answer_visual == 0:
        print("✅  CLEAN: dedup after torch.cat would not change any sequence.")
        print("   Forced re-dedup (Suggestion 2) is safe to add but not required")
        print("   by this data.")
    else:
        print("⚠️  ACTION NEEDED: see counts above. Force-run dedup after torch.cat")
        print("   in teacher_manager.py to prevent extra visual tokens entering vLLM.")
        if n_answer_visual > 0:
            # Show a few examples
            print("\n  Offending rows (answer_suffix has visual IDs):")
            for r in results:
                if r["answer_ids_visual"]:
                    print(f"    row {r['row']}: visual={r['answer_ids_visual']}  "
                          f"prefix={r['answer_prefix_ids']}")
    print("=" * 70)

    # ---------------------------------------------------------------------- #
    # Extra check: confirm image_token_id on processor matches known value    #
    # ---------------------------------------------------------------------- #
    print("\n[Token ID cross-check]")
    for attr in ("image_token_id", "video_token_id"):
        val = getattr(processor, attr, "MISSING")
        expected = IMAGE_PAD_ID if "image" in attr else VIDEO_PAD_ID
        status = "✅" if val == expected else "⚠️"
        print(f"  {status} processor.{attr} = {val}  (expected {expected})")


if __name__ == "__main__":
    main()
