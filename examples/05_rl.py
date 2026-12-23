#!/usr/bin/env python3
"""Learn a verifiable single-byte answer from sampled rewards."""
import argparse
import json
from pathlib import Path

import torch
from loomia import load, save
from loomia_train.rl import policy, reinforce_step


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="weights/sft.pt")
    parser.add_argument("--out", default="weights/rl.pt")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.manual_seed(0)
    model = load(args.base).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    tasks = [("问：1+1=?\n答：", ord("2")), ("问：0+2=?\n答：", ord("2"))]
    heldout = ("问：2+0=?\n答：", ord("2"))
    for step in range(args.steps):
        prompt, target = tasks[step % len(tasks)]
        loss, reward = reinforce_step(model, optimizer, prompt, target)
        with torch.no_grad():
            probability = float(policy(model, heldout[0]).probs[heldout[1]])
        print(json.dumps({"step": step + 1, "loss": loss, "reward": reward,
                          "heldout_probability": probability}), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save(model, args.out)


if __name__ == "__main__":
    main()
