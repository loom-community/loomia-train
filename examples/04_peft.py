#!/usr/bin/env python3
"""训练 04：Adapter 与 Prefix-Tuning，并与全参 SFT / LoRA 同条件对照。

对照公平性（DESIGN 第 5 节）：四种方法共用同一基座权重、同一 SFT 数据与切分、
同步数与种子，差异只在可训参数。跑完打印对照表：可训参数量 / train loss /
val loss / 生成样例 / 能否合并回原权重。
"""
import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from loomia import Config, GPT, generate, load
from loomia_train import adapter as adapter_mod
from loomia_train import lora as lora_mod
from loomia_train import prefix as prefix_mod
from loomia_train.data import SFTData
from loomia_train.train import count_trainable, evaluate, train

PROMPT = "问：你会做什么？\n答："


def shown(model, seed):
    return generate(model, PROMPT, max_new_tokens=32, seed=seed).split("\n问：", 1)[0]


def run_one(name, base, base_params, data, args, prepare, save_delta=None, out_dir=None):
    """同一基座深拷贝一份，按 prepare 挂上方法，训练并回收对照表一行。"""
    model = prepare(copy.deepcopy(base))
    trainable = count_trainable(model)
    torch.manual_seed(args.seed)
    history = train(model, lambda: data.batch(args.batch_size), args.steps, args.lr,
                    args.seed, log_every=0,
                    val_batch=lambda: data.val_batch(args.batch_size))
    if save_delta is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        save_delta(model, out_dir / f"{name}_delta.pt", args.base or "random-init")
    return {
        "method": name,
        "trainable": trainable,
        "ratio": trainable / base_params,
        "train_loss": history[-1],
        "val_loss": evaluate(model, lambda: data.val_batch(args.batch_size)),
        "sample": shown(model, args.seed),
        "mergeable": name in ("full", "lora"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", default=str(ROOT / "data/tiny/sft.jsonl"))
    parser.add_argument("--base", default=None, help="共用基座权重；不给则随机初始化一份")
    parser.add_argument("--out-dir", default=str(ROOT / "weights"))
    args = parser.parse_args(argv)

    cfg = Config(d_model=64, n_layer=2, n_head=4, ctx_len=128, ffn_dim=176)
    data = SFTData(args.data, cfg.ctx_len, args.seed, holdout=1)
    torch.manual_seed(args.seed)
    base = load(args.base) if args.base else GPT(cfg)
    base_params = sum(p.numel() for p in base.parameters())
    out_dir = Path(args.out_dir)
    print(f"SFT 样本：{len(data.samples)}，留出：{len(data.val_samples)}，"
          f"基座：{args.base or 'random-init'}（{base_params} 参数）")

    rows = [
        run_one("full", base, base_params, data, args, lambda m: m),
        run_one("lora", base, base_params, data, args, lambda m: lora_mod.apply_lora(m),
                lora_mod.save_delta, out_dir),
        run_one("adapter", base, base_params, data, args,
                lambda m: adapter_mod.apply_adapter(m), adapter_mod.save_delta, out_dir),
        run_one("prefix", base, base_params, data, args,
                lambda m: prefix_mod.apply_prefix(m), prefix_mod.save_delta, out_dir),
    ]

    print("\n方法      可训参数   占基座比   train loss  val loss  可合并")
    for row in rows:
        print(f"{row['method']:<9} {row['trainable']:>8}  {row['ratio']:>8.2%}  "
              f"{row['train_loss']:>10.4f}  {row['val_loss']:>8.4f}  "
              f"{'是' if row['mergeable'] else '否':>5}")
    print("\n生成样例（同 prompt、同 seed）：")
    for row in rows:
        print(f"  {row['method']:<9} {row['sample']!r}")

    print(f"\n增量权重（只含新增参数）：{out_dir}/lora_delta.pt、adapter_delta.pt、prefix_delta.pt")
    print("LoRA 可用 examples/03_lora.py 合并回普通权重；Adapter 与 Prefix 无法合并，推理时有额外开销。")
    print("BitFit（只训 bias）与 IA3（只训缩放向量）属选择性路线，本篇只讲不实现；")
    print("P-Tuning 只在输入层加 soft prompt，与每层都加的 Prefix-Tuning 不同，留作练习。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
