#!/usr/bin/env python3
"""用标准库流式抽样并转换 MiniMind JSONL。"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

MINIMIND_URLS = {
    "pretrain": "https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/main/pretrain_t2t_mini.jsonl",
    "sft": "https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/main/sft_t2t_mini.jsonl",
}


def _write_stream(url, output, mb, force, transform):
    out = Path(output)
    if out.exists() and out.stat().st_size and not force:
        print(f"已存在且非空，跳过：{out}")
        return 0, out.stat().st_size, 0
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    written = rows = skipped = 0
    limit = mb * 1024 * 1024
    try:
        print(f"来源：{url}\n协议提示：混合协议（含 CC-BY-NC），仅供学习，不再分发")
        with urllib.request.urlopen(url) as response, tmp.open("wb") as dest:
            for raw in response:
                try:
                    row = json.loads(raw)
                    converted = transform(row)
                except (ValueError, TypeError, KeyError, json.JSONDecodeError):
                    skipped += 1
                    continue
                if converted is None:
                    skipped += 1
                    continue
                encoded = (json.dumps(converted, ensure_ascii=False) + "\n").encode("utf-8")
                dest.write(encoded)
                written += len(encoded)
                rows += 1
                if written >= limit:
                    break
        tmp.replace(out)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    print(f"写出条数：{rows}，字节数：{written}，跳过：{skipped}")
    return rows, written, skipped


def _pretrain(row):
    text = row["text"]
    if not isinstance(text, str):
        raise ValueError("text 不是字符串")
    return {"text": text}


def _sft(row):
    conversations = row["conversations"]
    if not isinstance(conversations, list) or len(conversations) != 2:
        return None
    user, assistant = conversations
    if (user.get("role"), assistant.get("role")) != ("user", "assistant"):
        return None
    question, answer = user["content"], assistant["content"]
    if not isinstance(question, str) or not isinstance(answer, str):
        return None
    if "<think>" in question or "<think>" in answer or "</think>" in question or "</think>" in answer:
        return None
    if any(marker in question.lower() or marker in answer.lower() for marker in ("tool", "tool_call", "function_call")):
        return None
    if len((f"问：{question}\n答：{answer}\n").encode("utf-8")) > 256:
        return None
    return {"conversations": conversations}


def convert_minimind(url=None, output=None, mb=20, force=False, kind="pretrain"):
    kind = kind or "pretrain"
    if kind not in MINIMIND_URLS:
        raise ValueError(f"不支持的数据类型：{kind}")
    url = url or MINIMIND_URLS[kind]
    output = output or f"data/minimind/{kind}.jsonl"
    return _write_stream(url, output, mb, force, _sft if kind == "sft" else _pretrain)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["loomia-mini", "minimind"], default="loomia-mini")
    parser.add_argument("--kind", choices=["pretrain", "sft"], default="pretrain")
    parser.add_argument("--mb", type=int, default=20)
    parser.add_argument("--output", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if args.source == "loomia-mini":
        print("loomia-mini 数据包尚未发布托管；请使用 data/tiny，或加 --source minimind。", file=sys.stderr)
        return 2
    convert_minimind(output=args.output, mb=args.mb, force=args.force, kind=args.kind)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
