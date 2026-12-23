#!/usr/bin/env python3
"""Train the default 3M model, saving periodic model weights."""
import argparse
from pathlib import Path

import torch
from loomia import Config, GPT, save
from loomia_train.data import PretrainData
from loomia_train.train import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    args = parser.parse_args()
    torch.manual_seed(0)
    cfg = Config()
    model = GPT(cfg).cuda()
    data = PretrainData(args.data, cfg.ctx_len, 0, holdout=4096)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"parameters={sum(p.numel() for p in model.parameters())}", flush=True)
    def batch():
        return data.batch(16, "cuda")
    def validation():
        return data.val_batch(16, "cuda")
    train(model, batch, args.steps, log_every=100, val_batch=validation,
          log_path=out / "loss.jsonl", checkpoint_every=args.checkpoint_every,
          checkpoint=lambda step: save(model, str(out / f"step-{step}.pt")))


if __name__ == "__main__":
    main()
