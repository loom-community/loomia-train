#!/usr/bin/env python3
"""训练 02：用单轮问答做最简 SFT 全参微调。"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from loomia import Config, GPT, generate, load, save
from loomia_train.data import SFTData
from loomia_train.train import train


def shown(model, seed):
    prompt = "问：你会做什么？\n答："
    text = generate(model, prompt, max_new_tokens=48, seed=seed)
    return text.split("\n问：", 1)[0]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", default=str(ROOT / "data/tiny/sft.jsonl"))
    parser.add_argument("--base", default=None)
    parser.add_argument("--out", default=str(ROOT / "weights/sft.pt"))
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    cfg = Config(d_model=64, n_layer=2, n_head=4, ctx_len=128, ffn_dim=176)
    data = SFTData(args.data, cfg.ctx_len, args.seed, holdout=1)
    model = load(args.base) if args.base else GPT(cfg)
    print(f"SFT 样本：{len(data.samples)}，留出：{len(data.val_samples)}，跳过：{data.skipped}（{data.skip_reasons}）")
    print(f"训练前：{shown(model, args.seed)!r}")
    history = train(model, lambda: data.batch(args.batch_size), args.steps, args.lr, args.seed,
                    log_every=max(1, args.steps // 2),
                    val_batch=lambda: data.val_batch(args.batch_size))
    print(f"训练后：{shown(model, args.seed)!r}")
    print(f"loss 首尾：{history[0]:.4f} -> {history[-1]:.4f}")
    print("说明：这个 tiny byte 模型主要学习问答格式，不代表真正理解或具备助手能力。")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save(model, args.out)
    restored = load(args.out)
    print(f"加载后：{shown(restored, args.seed)!r}")
    print(f"权重文件：{args.out} ({Path(args.out).stat().st_size} bytes)")


if __name__ == "__main__":
    main()
