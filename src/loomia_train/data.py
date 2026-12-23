"""JSONL 数据读取与 byte-level 随机 batch。"""

import json
import random
from pathlib import Path

import torch


class PretrainData:
    """读取 ``{"text": ...}`` JSONL；token 是 UTF-8 的单字节。"""

    def __init__(self, path: str | Path, ctx_len: int, seed: int = 0, holdout: int = 0):
        self.ctx_len = ctx_len
        self.rng = random.Random(seed)
        self.holdout = holdout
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
        self.val_tokens = tokens[-holdout:] if holdout else []
        self.train_tokens = tokens[: len(tokens) - holdout] if holdout else tokens
        if len(self.train_tokens) < ctx_len + 1:
            raise ValueError(f"留出 {holdout} 字节后训练数据不足 ctx_len+1")

    def batch(self, batch_size: int, device: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        """随机取连续片段；y 是 x 向右错一位的下一字节标签。"""
        pool = self.train_tokens
        max_start = len(pool) - self.ctx_len - 1
        starts = [self.rng.randint(0, max_start) for _ in range(batch_size)]
        x = torch.tensor([pool[s : s + self.ctx_len] for s in starts], dtype=torch.long, device=device)
        y = torch.tensor([pool[s + 1 : s + self.ctx_len + 1] for s in starts], dtype=torch.long, device=device)
        return x, y

    def val_batch(self, batch_size: int, device: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        """尾部留出片段：每次返回同样的 batch，保证 val loss 可比。"""
        if len(self.val_tokens) < self.ctx_len + 1:
            raise ValueError(f"没有留出验证数据：val_tokens 只有 {len(self.val_tokens)} 字节")
        pool = self.val_tokens
        max_start = len(pool) - self.ctx_len - 1
        stride = max(1, (max_start + 1) // batch_size)
        starts = [min(max_start, i * stride) for i in range(batch_size)]
        x = torch.tensor([pool[s : s + self.ctx_len] for s in starts], dtype=torch.long, device=device)
        y = torch.tensor([pool[s + 1 : s + self.ctx_len + 1] for s in starts], dtype=torch.long, device=device)
        return x, y

    __call__ = batch


class SFTData:
    """读取单轮 user→assistant 对话，并生成带回答 loss mask 的 byte batch。

    为了保持教程的最小核心，多轮、system、tool 等无法表达为本模板的样本会跳过。
    """

    def __init__(self, path: str | Path, ctx_len: int, seed: int = 0, holdout: int = 0):
        self.ctx_len = ctx_len
        self.rng = random.Random(seed)
        self.holdout = holdout
        self.samples: list[tuple[list[int], list[int]]] = []
        self.val_samples: list[tuple[list[int], list[int]]] = []
        self.skipped = 0
        self.skip_reasons: dict[str, int] = {}
        with Path(path).open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    conversations = row["conversations"]
                    if not isinstance(conversations, list) or len(conversations) != 2:
                        raise ValueError("不是单轮对话")
                    user, assistant = conversations
                    if (user.get("role"), assistant.get("role")) != ("user", "assistant"):
                        raise ValueError("角色不是 user→assistant")
                    question, answer = user["content"], assistant["content"]
                    if not isinstance(question, str) or not isinstance(answer, str):
                        raise ValueError("content 不是字符串")
                except (json.JSONDecodeError, KeyError, TypeError, AttributeError, ValueError) as exc:
                    self._skip(str(exc).split(":", 1)[0])
                    continue
                prefix = f"问：{question}\n答："
                text = prefix + answer + "\n"
                ids = list(text.encode("utf-8"))
                if len(ids) > ctx_len:
                    self._skip("超长")
                    continue
                if len(ids) < 2:
                    self._skip("太短")
                    continue
                # ids 的第 i 项预测 ids[i]；所以 x=ids[:-1] 后，y[j]=ids[j+1]。
                # 回答区域从 prefix_len 开始，y 中对应的索引正是 prefix_len-1 起。
                prefix_len = len(prefix.encode("utf-8"))
                labels = [-100] * (len(ids) - 1)
                for j in range(prefix_len - 1, len(labels)):
                    labels[j] = ids[j + 1]
                self.samples.append((ids[:-1], labels))
        if not self.samples:
            raise ValueError(f"没有可用 SFT 样本（跳过 {self.skipped} 条）")
        if holdout:
            if holdout >= len(self.samples):
                raise ValueError(f"留出 {holdout} 条后没有训练样本（共 {len(self.samples)} 条）")
            self.val_samples = self.samples[-holdout:]
            self.samples = self.samples[:-holdout]

    def _skip(self, reason: str) -> None:
        self.skipped += 1
        self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + 1

    def batch(self, batch_size: int, device: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        """随机抽样并右填充；padding label=-100，不参与 loss。

        因果注意力只能向左看，右侧 padding 位不会出现在真实 token 的右边，且其
        label 被忽略，因此不会污染任何真实位置的预测。
        """
        picked = [self.rng.choice(self.samples) for _ in range(batch_size)]
        return self._pack(picked, device)

    def val_batch(self, batch_size: int, device: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        """尾部留出样本，按固定顺序取前 batch_size 条。"""
        if not self.val_samples:
            raise ValueError("没有留出验证样本：构造时 holdout 为 0")
        picked = self.val_samples[:batch_size]
        return self._pack(picked, device)

    def _pack(self, picked, device) -> tuple[torch.Tensor, torch.Tensor]:
        width = max(len(x) for x, _ in picked)
        x = torch.zeros((len(picked), width), dtype=torch.long, device=device)
        y = torch.full((len(picked), width), -100, dtype=torch.long, device=device)
        for row, (ids, labels) in enumerate(picked):
            x[row, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            y[row, : len(labels)] = torch.tensor(labels, dtype=torch.long, device=device)
        return x, y

    __call__ = batch


def random_batch(data: PretrainData, batch_size: int, device="cpu"):
    """训练循环可接收的简短 callable 适配器。"""
    return data.batch(batch_size, device)
