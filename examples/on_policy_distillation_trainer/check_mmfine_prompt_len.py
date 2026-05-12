import argparse
import os
from typing import Any, List

import pandas as pd
from tqdm import tqdm
from transformers import AutoProcessor, AutoTokenizer


def get_tokenizer(model_path: str):
    tokenizer = None
    try:
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        if hasattr(processor, "tokenizer"):
            tokenizer = processor.tokenizer
            print("[info] loaded tokenizer from AutoProcessor")
    except Exception as e:
        print(f"[warn] AutoProcessor load failed: {e}")

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        print("[info] loaded tokenizer from AutoTokenizer")

    return tokenizer


def normalize_prompt_field(prompt_field: Any) -> List[dict]:
    """
    prompt_field 可能是:
      - numpy array([{'role':..., 'content':...}], dtype=object)
      - list[dict]
      - 单个 dict
    统一转成 list[dict]
    """
    if prompt_field is None:
        return []

    if hasattr(prompt_field, "tolist"):
        prompt_field = prompt_field.tolist()

    if isinstance(prompt_field, dict):
        return [prompt_field]

    if isinstance(prompt_field, list):
        return prompt_field

    return []


def extract_text_from_content(content: Any) -> str:
    """
    兼容:
      - content 是字符串
      - content 是 list[{"type":"text","text":"..."}, {"type":"image",...}]
    """
    if content is None:
        return ""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        texts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    texts.append(item.get("text", ""))
                elif item.get("type") == "image":
                    texts.append("<image>")
                else:
                    texts.append(str(item))
            else:
                texts.append(str(item))
        return "".join(texts)

    return str(content)


def prompt_to_text(prompt_field: Any) -> str:
    msgs = normalize_prompt_field(prompt_field)
    parts = []
    for msg in msgs:
        if not isinstance(msg, dict):
            parts.append(str(msg))
            continue

        role = msg.get("role", "")
        content = extract_text_from_content(msg.get("content", ""))

        if role:
            parts.append(f"{role}: {content}")
        else:
            parts.append(content)

    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--max_prompt", type=int, default=8192)
    parser.add_argument("--show_topk", type=int, default=20)
    args = parser.parse_args()

    print(f"[info] parquet    : {args.parquet}")
    print(f"[info] model_path : {args.model_path}")
    print(f"[info] max_prompt : {args.max_prompt}")

    tokenizer = get_tokenizer(args.model_path)

    df = pd.read_parquet(args.parquet)
    print(f"[info] num_rows   : {len(df)}")
    print(f"[info] columns    : {list(df.columns)}")

    if "prompt" not in df.columns:
        raise ValueError("column `prompt` not found in parquet")

    lens = []
    over_samples = []

    for idx, row in tqdm(df.iterrows(), total=len(df)):
        prompt_text = prompt_to_text(row["prompt"])

        token_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        n_tokens = len(token_ids)
        lens.append(n_tokens)

        if n_tokens > args.max_prompt:
            over_samples.append({
                "idx": idx,
                "prompt_len": n_tokens,
                "prompt_preview": prompt_text[:1000].replace("\n", "\\n"),
            })

    print("\n========== Summary ==========")
    print(f"total samples              : {len(df)}")
    print(f"max prompt tokens          : {max(lens) if lens else 0}")
    print(f"min prompt tokens          : {min(lens) if lens else 0}")
    print(f"avg prompt tokens          : {sum(lens)/len(lens) if lens else 0:.2f}")
    print(f"num > {args.max_prompt}    : {len(over_samples)}")

    # 分桶
    buckets = {
        "<=1024": 0,
        "1025-2048": 0,
        "2049-4096": 0,
        "4097-8192": 0,
        ">8192": 0,
    }
    for x in lens:
        if x <= 1024:
            buckets["<=1024"] += 1
        elif x <= 2048:
            buckets["1025-2048"] += 1
        elif x <= 4096:
            buckets["2049-4096"] += 1
        elif x <= 8192:
            buckets["4097-8192"] += 1
        else:
            buckets[">8192"] += 1

    print("\nlength buckets:")
    for k, v in buckets.items():
        print(f"{k:>12}: {v}")

    if over_samples:
        over_samples = sorted(over_samples, key=lambda x: x["prompt_len"], reverse=True)
        print(f"\nTop {min(args.show_topk, len(over_samples))} overlong samples:")
        for item in over_samples[:args.show_topk]:
            print("-" * 100)
            print(f"idx          : {item['idx']}")
            print(f"prompt_len   : {item['prompt_len']}")
            print(f"preview      : {item['prompt_preview']}")

        out_csv = os.path.splitext(args.parquet)[0] + f".over_{args.max_prompt}.csv"
        pd.DataFrame(over_samples).to_csv(out_csv, index=False)
        print(f"\n[info] overlong sample list saved to: {out_csv}")


if __name__ == "__main__":
    main()