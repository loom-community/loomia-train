"""最小、可复用的语言模型训练循环。"""

import random

import torch
import torch.nn.functional as F


def train(
    model,
    get_batch,
    steps: int,
    lr: float = 3e-4,
    seed: int = 0,
    log_every: int = 10,
    max_grad_norm: float = 1.0,
):
    """训练 ``model``；get_batch() 返回 (x, y)，返回每步 loss 历史。"""
    if steps < 1:
        raise ValueError("steps 必须为正数")
    random.seed(seed)
    torch.manual_seed(seed)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    history = []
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
        if log_every and (step == 0 or (step + 1) % log_every == 0 or step + 1 == steps):
            print(f"step {step + 1:>4}/{steps} loss {value:.4f}")
    return history


train_steps = train
