"""预训练数据：把 JSONL 文本变成 byte token 流并随机取 batch。"""

import json
import random
from pathlib import Path

import torch


class PretrainData:
    """读取 ``{\"text\": ...}`` JSONL；token 是 UTF-8 的单字节。"""

    def __init__(self, path: str | Path, ctx_len: int, seed: int = 0):
        self.ctx_len = ctx_len
        self.rng = random.Random(seed)
        tokens: list[int] = []
        with Path(path).open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    text = row["text"]
                    if not isinstance(text, str):
                        raise TypeError("text 不是字符串")
                except (json.JSONDecodeError, KeyError, TypeError) as exc:
                    raise ValueError(f"第 {line_no} 行不是有效的预训练样本: {exc}") from exc
                tokens.extend(text.encode("utf-8"))
        if len(tokens) < ctx_len + 1:
            raise ValueError(
                f"数据太短：需要至少 ctx_len+1={ctx_len + 1} 个字节，实际 {len(tokens)}"
            )
        self.tokens = tokens

    def batch(self, batch_size: int, device: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        """随机取连续片段；y 是 x 向右错一位的下一字节标签。"""
        max_start = len(self.tokens) - self.ctx_len - 1
        starts = [self.rng.randint(0, max_start) for _ in range(batch_size)]
        x = torch.tensor([self.tokens[s : s + self.ctx_len] for s in starts], dtype=torch.long, device=device)
        y = torch.tensor([self.tokens[s + 1 : s + self.ctx_len + 1] for s in starts], dtype=torch.long, device=device)
        return x, y

    __call__ = batch


def random_batch(data: PretrainData, batch_size: int, device="cpu"):
    """训练循环可接收的简短 callable 适配器。"""
    return data.batch(batch_size, device)
