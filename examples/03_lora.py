#!/usr/bin/env python3
"""训练 03：用 LoRA（rank=4，只换注意力 Q/V）复现训练 02 的 SFT，并把旁路合并回原权重。"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from loomia import Config, GPT, generate, load, save
from loomia_train.data import SFTData
from loomia_train.lora import apply_lora, merge_lora, save_delta
from loomia_train.train import count_trainable, train

PROMPT = "问：你会做什么？\n答："


def shown(model, seed):
    return generate(model, PROMPT, max_new_tokens=48, seed=seed).split("\n问：", 1)[0]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--data", default=str(ROOT / "data/tiny/sft.jsonl"))
    parser.add_argument("--base", default=None, help="预训练权重；不给则从随机权重开始")
    parser.add_argument("--out", default=str(ROOT / "weights/lora_delta.pt"))
    parser.add_argument("--out-merged", default=str(ROOT / "weights/lora.pt"))
    args = parser.parse_args(argv)

    cfg = Config(d_model=64, n_layer=2, n_head=4, ctx_len=128, ffn_dim=176)
    data = SFTData(args.data, cfg.ctx_len, args.seed, holdout=1)
    torch.manual_seed(args.seed)
    model = load(args.base) if args.base else GPT(cfg)
    total = sum(p.numel() for p in model.parameters())
    apply_lora(model, rank=args.rank)
    trainable = count_trainable(model)
    print(f"SFT 样本：{len(data.samples)}，留出：{len(data.val_samples)}")
    print(f"可训参数：{trainable} / {total}（{trainable / total:.2%}）")
    print(f"训练前：{shown(model, args.seed)!r}")
    history = train(model, lambda: data.batch(args.batch_size), args.steps, args.lr,
                    args.seed, log_every=max(1, args.steps // 2),
                    val_batch=lambda: data.val_batch(args.batch_size))
    print(f"训练后：{shown(model, args.seed)!r}")
    print(f"loss 首尾：{history[0]:.4f} -> {history[-1]:.4f}")

    x = data.val_batch(1)[0]
    with torch.no_grad():
        before = model(x)
    merge_lora(model)
    with torch.no_grad():
        after = model(x)
    same = torch.allclose(before, after, atol=1e-5)
    print(f"合并等价：{same}（最大差 {(before - after).abs().max().item():.2e}）")
    print(f"合并后可训参数：{count_trainable(model)}")
    if not same:
        print("合并前后 logits 不一致，检查 scaling 与 delta 计算", file=sys.stderr)
        return 1

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_delta(model, args.out, base_ref=args.base)
    save(model, args.out_merged)
    print(f"增量权重：{args.out} ({Path(args.out).stat().st_size} bytes)")
    print(f"合并权重：{args.out_merged} ({Path(args.out_merged).stat().st_size} bytes)")
    print("合并版是普通 loomia 权重，本体可直接 load；增量版只含 A/B，需配合同一基座。")
    print("说明：这个 tiny byte 模型主要学习问答格式，不代表真正理解或具备助手能力。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
