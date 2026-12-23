"""训练 04（上）：Adapter —— 在每个 Transformer Block 后面插一个小瓶颈模块。

结构是 降维 → SiLU → 升维，升维层零初始化，所以刚插上去时 adapter(x) == 0，
整个模型输出与基座完全一致（恒等初始化）。基座冻结，只训 Adapter；
它是并联在主干上的额外模块，无法合并回原权重，推理时多两次矩阵乘。
"""

import torch
import torch.nn as nn

from loomia.model import Block

DELTA_FORMAT_VERSION = 1


class Adapter(nn.Module):
    """d_model → bottleneck → d_model 的残差小模块。"""

    def __init__(self, d_model: int, bottleneck: int = 16):
        super().__init__()
        self.down = nn.Linear(d_model, bottleneck, bias=False)
        self.up = nn.Linear(bottleneck, d_model, bias=False)
        nn.init.zeros_(self.up.weight)  # 恒等初始化：一开始 adapter 输出全是 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(torch.nn.functional.silu(self.down(x)))


class WrappedBlock(nn.Module):
    """把原 Block 包起来，前向变成 block(x) + adapter(block(x))。

    签名必须与 core 的 Block.forward(x, cos, sin, prefix_kv=None) 一致，
    这样 GPT 的遍历循环无需任何改动。
    """

    def __init__(self, block: Block, adapter: Adapter):
        super().__init__()
        self.block = block
        self.adapter = adapter
        for p in self.block.parameters():
            p.requires_grad = False

    def forward(self, x, cos, sin, prefix_kv=None):
        out = self.block(x, cos, sin, prefix_kv)
        return out + self.adapter(out)


def apply_adapter(model, bottleneck: int = 16):
    """把 blocks[i] 换成 WrappedBlock，冻结基座，只留 Adapter 可训。"""
    for p in model.parameters():
        p.requires_grad = False
    for i, block in enumerate(model.blocks):
        if isinstance(block, WrappedBlock):
            raise ValueError("已经加过 Adapter 了")
        model.blocks[i] = WrappedBlock(block, Adapter(model.cfg.d_model, bottleneck))
    return model


def adapter_modules(model):
    """遍历模型里所有 Adapter。"""
    for module in model.modules():
        if isinstance(module, Adapter):
            yield module


def save_delta(model, path, base_ref: str | None = None) -> None:
    """只存 Adapter 的 down/up 权重与方法配置。"""
    first = next(adapter_modules(model), None)
    torch.save(
        {
            "format_version": DELTA_FORMAT_VERSION,
            "method": "adapter",
            "bottleneck": first.down.out_features if first else 0,
            "base_ref": base_ref,
            "state_dict": {
                n: t.detach().cpu()
                for n, t in model.state_dict().items()
                if ".adapter." in n
            },
        },
        path,
    )


def load_delta(model, path):
    """把增量装回一个已经 apply_adapter 过的模型，返回该模型。"""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("method") != "adapter":
        raise ValueError(f"不是 Adapter 增量权重：{checkpoint.get('method')}")
    if checkpoint.get("format_version") != DELTA_FORMAT_VERSION:
        raise ValueError(f"不支持的增量格式版本：{checkpoint.get('format_version')}")
    missing, unexpected = model.load_state_dict(checkpoint["state_dict"], strict=False)
    real_missing = [k for k in missing if ".adapter." in k]
    if real_missing or unexpected:
        raise ValueError(f"增量与模型不匹配：缺 {real_missing}，多 {unexpected}")
    return model
