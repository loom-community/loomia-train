#!/usr/bin/env python3
"""Full-parameter SFT for the default 3M model with periodic checkpoints."""
import argparse
from pathlib import Path

import torch
from loomia import Config, load, save
from loomia_train.data import SFTData
from loomia_train.train import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--holdout", type=int, default=512)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    args = parser.parse_args()
    torch.manual_seed(0)
    model = load(args.base).cuda()
    data = SFTData(args.data, Config().ctx_len, 0, holdout=args.holdout)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"train={len(data.samples)} val={len(data.val_samples)} skipped={data.skipped}", flush=True)
    train(model, lambda: data.batch(16, "cuda"), args.steps, lr=1e-4,
          log_every=100, val_batch=lambda: data.val_batch(16, "cuda"),
          log_path=out / "loss.jsonl", checkpoint_every=args.checkpoint_every,
          checkpoint=lambda step: save(model, str(out / f"step-{step}.pt")))


if __name__ == "__main__":
    main()
