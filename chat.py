#!/usr/bin/env python3
"""一条命令加载训练好的权重并对比各版本输出。

权重版本：base（预训练基座）、sft（全参微调）、lora（合并版，普通 loomia 权重）、
adapter / prefix（增量版，需配合同名基座权重才能还原）。
权重文件由 examples/01–04 训练产出到 weights/；发布后的下载脚本见 DESIGN 第 6 节。
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from loomia import generate, load
from loomia_train import adapter as adapter_mod
from loomia_train import prefix as prefix_mod

VERSIONS = ("base", "sft", "lora", "adapter", "prefix")
# 版本 -> (权重文件名, 是否需要基座还原)
FILES = {
    "base": ("base.pt", False),
    "sft": ("sft.pt", False),
    "lora": ("lora.pt", False),
    "adapter": ("adapter_delta.pt", True),
    "prefix": ("prefix_delta.pt", True),
}
HINTS = {
    "base": "PYTHONPATH=src python examples/01_pretrain.py",
    "sft": "PYTHONPATH=src python examples/02_sft.py",
    "lora": "PYTHONPATH=src python examples/03_lora.py",
    "adapter": "PYTHONPATH=src python examples/04_peft.py",
    "prefix": "PYTHONPATH=src python examples/04_peft.py",
}


def load_version(name, weights_dir, base_path):
    """加载一个版本的模型；缺文件时抛 FileNotFoundError 并给出可执行的下一步。"""
    filename, needs_base = FILES[name]
    path = Path(weights_dir) / filename
    if not path.exists():
        raise FileNotFoundError(f"缺少 {path}：先跑 `{HINTS[name]}` 训练，或下载已发布权重")
    if not needs_base:
        return load(path)
    if base_path is None or not base_path.exists():
        raise FileNotFoundError(
            f"{name} 是增量权重，需要基座才能还原；用 --base 指定基座 .pt（缺 {base_path}）"
        )
    base = load(base_path)
    if name == "adapter":
        return adapter_mod.load_delta(adapter_mod.apply_adapter(base), path)
    return prefix_mod.load_delta(prefix_mod.apply_prefix(base), path)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", nargs="+", default=["sft"], choices=[*VERSIONS, "all"],
                        help="要对比的版本，可多值或 all")
    parser.add_argument("--prompt", default="问：你会做什么？\n答：")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--weights-dir", default=str(ROOT / "weights"))
    parser.add_argument("--base", default=None, help="adapter/prefix 增量所需的基座 .pt")
    parser.add_argument("--extra", nargs="*", default=[], metavar="NAME=PATH",
                        help="额外对比完整权重，格式 name=/path/to/weight.pt")
    args = parser.parse_args(argv)

    names = list(VERSIONS) if "all" in args.weights else args.weights
    weights_dir = Path(args.weights_dir)
    base_path = Path(args.base) if args.base else weights_dir / "base.pt"
    missing = []
    shown = 0
    for name in names:
        try:
            model = load_version(name, weights_dir, base_path)
        except FileNotFoundError as exc:
            missing.append(str(exc))
            continue
        text = generate(model, args.prompt, max_new_tokens=args.max_new_tokens, seed=args.seed)
        print(f"[{name}] {text.split(chr(10) + '问：', 1)[0]!r}")
        shown += 1
    for message in missing:
        print(message, file=sys.stderr)
    for item in args.extra:
        if "=" not in item:
            print(f"--extra 需要 NAME=PATH 格式：{item}", file=sys.stderr)
            missing.append(item)
            continue
        name, path = item.split("=", 1)
        path = Path(path)
        if not path.exists():
            message = f"缺少 {path}：额外权重 {name} 不存在"
            print(message, file=sys.stderr)
            missing.append(message)
            continue
        model = load(path)
        text = generate(model, args.prompt, max_new_tokens=args.max_new_tokens, seed=args.seed)
        print(f"[{name}] {text.split(chr(10) + '问：', 1)[0]!r}")
        shown += 1
    if not shown:
        return 2
    if missing:
        return 1
    print("\n诚实口径：3M 参数、上下文 256 bytes 的模型只会格式学习与学舌式接话，不是可用助手。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
