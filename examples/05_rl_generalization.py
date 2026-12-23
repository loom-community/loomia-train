#!/usr/bin/env python3
"""REINFORCE across multiple answers, with paraphrase and unseen-prompt evaluation."""
import argparse
import json
from pathlib import Path

import torch
from loomia import load, save
from loomia_train.rl import policy, reinforce_step

TRAIN_TASKS = [
    ("问：1+1=?\n答：", ord("2")),
    ("问：2+2=?\n答：", ord("4")),
    ("问：3+0=?\n答：", ord("3")),
    ("问：0+4=?\n答：", ord("4")),
]
PARAPHRASE_TASKS = [
    ("问：一加一等于几？\n答：", ord("2")),
    ("问：二加二等于几？\n答：", ord("4")),
    ("问：三加零等于几？\n答：", ord("3")),
    ("问：零加四等于几？\n答：", ord("4")),
]
UNSEEN_TASKS = [
    ("问：1+2=?\n答：", ord("3")),
    ("问：1+0=?\n答：", ord("1")),
]


@torch.no_grad()
def success_rate(model, prompt, target, samples=256):
    distribution = policy(model, prompt)
    return float((distribution.sample((samples,)) == target).float().mean())


def evaluate(model):
    return {
        "paraphrase": {prompt: success_rate(model, prompt, target) for prompt, target in PARAPHRASE_TASKS},
        "unseen": {prompt: success_rate(model, prompt, target) for prompt, target in UNSEEN_TASKS},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="weights/sft.pt")
    parser.add_argument("--out", default="weights/rl_multi.pt")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.manual_seed(0)
    model = load(args.base).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    print(json.dumps({"phase": "before", **evaluate(model)}, ensure_ascii=False), flush=True)
    for step in range(args.steps):
        prompt, target = TRAIN_TASKS[step % len(TRAIN_TASKS)]
        loss, reward = reinforce_step(model, optimizer, prompt, target)
        row = {"step": step + 1, "loss": loss, "reward": reward}
        if (step + 1) % 100 == 0 or step + 1 == args.steps:
            row.update(evaluate(model))
        print(json.dumps(row, ensure_ascii=False), flush=True)
    print(json.dumps({"phase": "after", **evaluate(model)}, ensure_ascii=False), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save(model, args.out)


if __name__ == "__main__":
    main()
