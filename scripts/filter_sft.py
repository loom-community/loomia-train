#!/usr/bin/env python3
"""Filter MiniMind SFT to short single-turn samples and reservoir-sample a subset."""
import argparse
import json
import random
from pathlib import Path


def filter_sft(source, output, limit=20000, seed=0):
    rng = random.Random(seed)
    stats = {"raw": 0, "invalid_json": 0, "not_single_turn": 0, "bad_roles": 0,
             "bad_content": 0, "think_or_tool": 0, "too_long": 0, "eligible": 0}
    sample = []
    with Path(source).open(encoding="utf-8") as src:
        for line in src:
            if not line.strip():
                continue
            stats["raw"] += 1
            try:
                row = json.loads(line)
                conversations = row["conversations"]
            except (json.JSONDecodeError, KeyError, TypeError):
                stats["invalid_json"] += 1
                continue
            if not isinstance(conversations, list) or len(conversations) != 2:
                stats["not_single_turn"] += 1
                continue
            user, assistant = conversations
            if not isinstance(user, dict) or not isinstance(assistant, dict):
                stats["bad_roles"] += 1
                continue
            if (user.get("role"), assistant.get("role")) != ("user", "assistant"):
                stats["bad_roles"] += 1
                continue
            question, answer = user.get("content"), assistant.get("content")
            if not isinstance(question, str) or not isinstance(answer, str) or not question or not answer:
                stats["bad_content"] += 1
                continue
            lowered = (question + answer).lower()
            if "<think>" in lowered or "</think>" in lowered or any(
                marker in lowered for marker in ("tool", "tool_call", "function_call")
            ):
                stats["think_or_tool"] += 1
                continue
            if len(f"问：{question}\n答：{answer}\n".encode("utf-8")) > 256:
                stats["too_long"] += 1
                continue
            stats["eligible"] += 1
            if len(sample) < limit:
                sample.append(row)
            else:
                index = rng.randrange(stats["eligible"])
                if index < limit:
                    sample[index] = row
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as dest:
        for row in sample:
            dest.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats["sampled"] = len(sample)
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(filter_sft(args.source, args.output, args.limit, args.seed), ensure_ascii=False))


if __name__ == "__main__":
    main()
