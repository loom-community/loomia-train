"""最小、可复用的语言模型训练循环。"""

import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F


def count_trainable(model) -> int:
    """可训参数量（PEFT 对照表的第一列）。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train(
    model,
    get_batch,
    steps: int,
    lr: float = 3e-4,
    seed: int = 0,
    log_every: int = 10,
    max_grad_norm: float = 1.0,
    val_batch=None,
    log_path: str | Path | None = None,
    checkpoint_every: int = 0,
    checkpoint=None,
):
    """训练 ``model``；get_batch() 返回 (x, y)，返回每步 loss 历史。

    只优化 requires_grad 的参数，所以 PEFT 冻结基座后无需另写循环。
    val_batch 给定则同时记录验证 loss；log_path 给定则把每步追加成 jsonl。
    """
    if steps < 1:
        raise ValueError("steps 必须为正数")
    random.seed(seed)
    torch.manual_seed(seed)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("没有可训参数：全部被冻结了")
    optimizer = torch.optim.AdamW(trainable, lr=lr)
    history = []
    log_file = Path(log_path).open("a", encoding="utf-8") if log_path else None
    for step in range(steps):
        x, y = get_batch()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)  # forward 只负责给出 logits，标签右移在数据层完成
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        value = float(loss.detach())
        history.append(value)
        row = {"step": step + 1, "loss": value}
        if val_batch is not None:
            row["val_loss"] = evaluate(model, val_batch)
        if log_file:
            log_file.write(json.dumps(row) + "\n")
            log_file.flush()
        if log_every and (step == 0 or (step + 1) % log_every == 0 or step + 1 == steps):
            extra = "" if "val_loss" not in row else f" val {row['val_loss']:.4f}"
            print(f"step {step + 1:>4}/{steps} loss {value:.4f}{extra}")
        if checkpoint is not None and (step + 1 == steps or (checkpoint_every and (step + 1) % checkpoint_every == 0)):
            checkpoint(step + 1)
    if log_file:
        log_file.close()
    return history


@torch.no_grad()
def evaluate(model, get_batch) -> float:
    """在固定验证 batch 上算一次 loss，不更新参数。"""
    was_training = model.training
    model.eval()
    x, y = get_batch()
    logits = model(x)
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100
    )
    model.train(was_training)
    return float(loss)


train_steps = train
