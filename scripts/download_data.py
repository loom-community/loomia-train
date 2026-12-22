#!/usr/bin/env python3
"""用标准库流式抽样 MiniMind 预训练 JSONL。"""

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

MINIMIND_URL = "https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/main/pretrain_t2t_mini.jsonl"


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def convert_minimind(url=MINIMIND_URL, output="data/minimind/pretrain.jsonl", mb=20, force=False):
    out = Path(output)
    if out.exists() and out.stat().st_size and not force:
        print(f"已存在且非空，跳过：{out}")
        return 0, out.stat().st_size, 0
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    written = rows = bad = 0
    limit = mb * 1024 * 1024
    try:
        print(f"来源：{url}\n协议提示：混合协议（含 CC-BY-NC），仅供学习，不再分发")
        with urllib.request.urlopen(url) as response, tmp.open("wb") as dest:
            for raw in response:
                try:
                    row = json.loads(raw)
                    text = row["text"]
                    if not isinstance(text, str):
                        raise ValueError
                except (ValueError, TypeError, KeyError, json.JSONDecodeError):
                    bad += 1
                    continue
                encoded = (json.dumps({"text": text}, ensure_ascii=False) + "\n").encode("utf-8")
                dest.write(encoded)
                written += len(encoded)
                rows += 1
                if written >= limit:
                    break
        tmp.replace(out)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    print(f"写出条数：{rows}，字节数：{written}，坏行：{bad}")
    return rows, written, bad


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["loomia-mini", "minimind"], default="loomia-mini")
    parser.add_argument("--mb", type=int, default=20)
    parser.add_argument("--output", default="data/minimind/pretrain.jsonl")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if args.source == "loomia-mini":
        print("loomia-mini 数据包尚未发布托管；请使用 data/tiny/pretrain.jsonl，或加 --source minimind。", file=sys.stderr)
        return 2
    convert_minimind(output=args.output, mb=args.mb, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
