"""
检查 rollout parquet 文件的内容与统计信息。

用法：
    python check_parquet.py <parquet_file_or_dir> [--token TOKEN_ID] [--col COLUMN] [--rows N]

示例：
    # 查看单个文件的基本统计
    python check_parquet.py rollout_step_37.parquet

    # 扫描目录下所有 parquet，检查 response 里是否有 token 151655
    python check_parquet.py <exp_dir>/train/ --token 151655

    # 打印前 3 行的 responses token ids
    python check_parquet.py rollout_step_37.parquet --col responses --rows 3
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd


def load_files(path):
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "rollout_step_*.parquet")))
        if not files:
            files = sorted(glob.glob(os.path.join(path, "*.parquet")))
    else:
        files = [path]
    return files


def print_schema(df):
    print(f"shape: {df.shape}")
    print(f"columns ({len(df.columns)}):")
    for col in df.columns:
        val = df[col].iloc[0]
        arr = np.array(val)
        print(f"  {col:25s}  dtype={df[col].dtype}  sample_shape={arr.shape}  sample={repr(str(val)[:80])}")


def scan_token(files, token_id):
    total = 0
    hits = 0
    for fpath in files:
        df = pd.read_parquet(fpath)
        for i, row in df.iterrows():
            resp = np.array(row["responses"])
            prompt = np.array(row["prompts"])
            inp = np.array(row["input_ids"])
            total += 1

            in_resp = (resp == token_id).sum()
            in_prompt = (prompt == token_id).sum()
            in_input = (inp == token_id).sum()

            if in_resp > 0 or in_prompt != in_input:
                hits += 1
                print(
                    f"{os.path.basename(fpath)} row {i}: "
                    f"in_resp={in_resp}  in_prompt={in_prompt}  in_input_ids={in_input}"
                )
    print(f"\ntotal rows={total}, rows with issues={hits}")


def print_col(files, col, n_rows):
    shown = 0
    for fpath in files:
        df = pd.read_parquet(fpath)
        for i, row in df.iterrows():
            val = np.array(row[col])
            print(f"[{os.path.basename(fpath)} row {i}] {col}: shape={val.shape}")
            print(f"  {val}")
            print()
            shown += 1
            if shown >= n_rows:
                return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="parquet file or directory containing parquet files")
    parser.add_argument("--token", type=int, default=None,
                        help="scan all files for this token id in responses / prompt vs input_ids mismatch")
    parser.add_argument("--col", type=str, default=None,
                        help="print values of this column for the first --rows rows")
    parser.add_argument("--rows", type=int, default=5,
                        help="number of rows to print (used with --col)")
    args = parser.parse_args()

    files = load_files(args.path)
    if not files:
        print(f"No parquet files found at: {args.path}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(files)} file(s)")

    if args.token is not None:
        print(f"\nScanning for token {args.token} in responses (and prompt vs input_ids mismatch)...\n")
        scan_token(files, args.token)
    elif args.col is not None:
        print(f"\nPrinting column '{args.col}' for first {args.rows} row(s):\n")
        print_col(files, args.col, args.rows)
    else:
        # default: print schema of first file
        df = pd.read_parquet(files[0])
        print(f"\n=== {os.path.basename(files[0])} ===")
        print_schema(df)


if __name__ == "__main__":
    main()
