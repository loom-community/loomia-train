#!/usr/bin/env python3
"""训练 01：先固定一个 batch 过拟合，再在 tiny 语料上训练并生成。"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from loomia import Config, GPT, generate, load, save
from loomia_train.data import PretrainData
from loomia_train.train import train


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", default=str(ROOT / "data/tiny/pretrain.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "weights/base.pt"))
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    # ctx_len 与 examples/02_sft.py 保持一致：02 会 --base 加载这里产出的权重
    cfg = Config(d_model=64, n_layer=2, n_head=4, ctx_len=128, ffn_dim=176)
    data = PretrainData(args.data, cfg.ctx_len, args.seed)
    model = GPT(cfg)
    fixed = data.batch(args.batch_size)
    fixed_history = train(model, lambda: fixed, max(10, args.steps), args.lr, args.seed, log_every=0)
    print(f"过拟合 loss: {fixed_history[0]:.4f} -> {fixed_history[-1]:.4f}")
    history = train(model, lambda: data.batch(args.batch_size), args.steps, args.lr, args.seed, log_every=max(1, args.steps // 2))
    print(f"语料训练 loss: {history[0]:.4f} -> {history[-1]:.4f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save(model, args.out)
    restored = load(args.out)
    sample = generate(restored, "语言模型", max_new_tokens=24, seed=args.seed)
    print(f"生成样例：{sample!r}")
    print(f"权重文件：{args.out} ({Path(args.out).stat().st_size} bytes)")


if __name__ == "__main__":
    main()
