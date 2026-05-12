"""
检查 rollout jsonl 文件的内容与统计信息。

用法：
    python check_jsonl.py <jsonl_file_or_dir> [--search KEYWORD] [--rows N] [--field FIELD]

示例：
    # 查看单个文件的前 5 条记录（input/output/score）
    python check_jsonl.py 41.jsonl

    # 扫描目录下所有 jsonl，统计 output 里包含某关键字的条数
    python check_jsonl.py <exp_dir>/train_rollouts/ --search '<|image_pad|>'

    # 打印某个字段的前 N 条完整内容
    python check_jsonl.py 41.jsonl --field output --rows 2
"""

import argparse
import glob
import json
import os
import sys


def load_files(path):
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.jsonl")))
    else:
        files = [path]
    return files


def print_summary(files, n_rows):
    shown = 0
    for fpath in files:
        with open(fpath) as f:
            for line in f:
                d = json.loads(line)
                print(f"[{os.path.basename(fpath)}]")
                for k, v in d.items():
                    v_repr = repr(v)[:120] if not isinstance(v, str) else repr(v[:120])
                    print(f"  {k}: {v_repr}")
                print()
                shown += 1
                if shown >= n_rows:
                    return


def search_keyword(files, keyword):
    total = 0
    hits = 0
    for fpath in files:
        with open(fpath) as f:
            for i, line in enumerate(f):
                d = json.loads(line)
                total += 1
                output = d.get("output", "") or d.get("response", "")
                if keyword in output:
                    hits += 1
                    print(f"{os.path.basename(fpath)} line {i}: FOUND in output")
                    print(f"  output[:200] = {repr(output[:200])}")
                    print()
    print(f"\ntotal={total}, hits={hits}")


def print_field(files, field, n_rows):
    shown = 0
    for fpath in files:
        with open(fpath) as f:
            for i, line in enumerate(f):
                d = json.loads(line)
                val = d.get(field, "<field not found>")
                print(f"[{os.path.basename(fpath)} line {i}] {field}:")
                print(val)
                print()
                shown += 1
                if shown >= n_rows:
                    return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="jsonl file or directory containing jsonl files")
    parser.add_argument("--search", type=str, default=None,
                        help="keyword to search in the 'output' field of each record")
    parser.add_argument("--field", type=str, default=None,
                        help="print this field's full value for the first --rows records")
    parser.add_argument("--rows", type=int, default=5,
                        help="number of records to show (used with default summary or --field)")
    args = parser.parse_args()

    files = load_files(args.path)
    if not files:
        print(f"No jsonl files found at: {args.path}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(files)} file(s)")

    if args.search is not None:
        print(f"\nSearching for '{args.search}' in output field...\n")
        search_keyword(files, args.search)
    elif args.field is not None:
        print(f"\nPrinting field '{args.field}' for first {args.rows} record(s):\n")
        print_field(files, args.field, args.rows)
    else:
        print(f"\nShowing first {args.rows} record(s):\n")
        print_summary(files, args.rows)


if __name__ == "__main__":
    main()
