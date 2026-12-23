"""训练 04（下）：Prefix-Tuning —— 每层注意力前拼一小段可学习的虚拟 K/V。

与 P-Tuning 的区别：P-Tuning 只在输入 embedding 前加 soft prompt，
Prefix-Tuning 每一层的注意力都加；虚拟 token 不占真实上下文位置、不参与 RoPE。
基座全部冻结，只训这份 prefix 张量；它无法合并回原权重，推理时每层都要多拼一段 K/V。

注入点用 core 预留的插座 GPT.forward(idx, prefix=...)，默认 None 时与无 prefix 完全一致。
"""

import torch
import torch.nn as nn

DELTA_FORMAT_VERSION = 1
PREFIX_LEN = 8


class PrefixModel(nn.Module):
    """把 prefix 参数挂在 GPT 外面，前向时通过 core 的插座传进去。

    暴露 cfg 与 parameters()，所以 loomia 的 generate / 训练循环一样能用。
    """

    def __init__(self, model, prefix_len: int = PREFIX_LEN, std: float = 0.02):
        super().__init__()
        self.model = model
        self.prefix_len = prefix_len
        self.cfg = model.cfg
        cfg = model.cfg
        for p in model.parameters():
            p.requires_grad = False
        self.prefix = nn.Parameter(
            torch.randn(cfg.n_layer, 2, cfg.n_head, prefix_len, cfg.head_dim) * std
        )

    def forward(self, idx: torch.Tensor, prefix=None) -> torch.Tensor:
        return self.model(idx, self.prefix if prefix is None else prefix)


def apply_prefix(model, prefix_len: int = PREFIX_LEN) -> PrefixModel:
    """冻结基座，返回带可学习 prefix 的包装模型。"""
    return PrefixModel(model, prefix_len)


def save_delta(wrapped: PrefixModel, path, base_ref: str | None = None) -> None:
    """只存 prefix 张量与方法配置（n_layer*2*n_head*prefix_len*head_dim 个数）。"""
    torch.save(
        {
            "format_version": DELTA_FORMAT_VERSION,
            "method": "prefix",
            "prefix_len": wrapped.prefix_len,
            "base_ref": base_ref,
            "state_dict": {"prefix": wrapped.prefix.detach().cpu()},
        },
        path,
    )


def load_delta(wrapped: PrefixModel, path) -> PrefixModel:
    """把 prefix 张量装回一个已经 apply_prefix 过的包装模型。"""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("method") != "prefix":
        raise ValueError(f"不是 Prefix 增量权重：{checkpoint.get('method')}")
    if checkpoint.get("format_version") != DELTA_FORMAT_VERSION:
        raise ValueError(f"不支持的增量格式版本：{checkpoint.get('format_version')}")
    prefix = checkpoint["state_dict"]["prefix"]
    if tuple(prefix.shape) != tuple(wrapped.prefix.shape):
        raise ValueError(
            f"prefix 形状不符：文件 {tuple(prefix.shape)}，模型 {tuple(wrapped.prefix.shape)}"
        )
    with torch.no_grad():
        wrapped.prefix.copy_(prefix)
    return wrapped
