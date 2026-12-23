"""训练 03：LoRA —— 低秩旁路只替换注意力的 Q / V 投影。

原权重 W 冻结，旁边挂一条 W + B@A·(alpha/rank) 的低秩支路；
B 零初始化，所以刚挂上时输出与基座完全一致。训完可以把支路乘回 W，
推理时零额外开销。
"""

import torch
import torch.nn as nn

DELTA_FORMAT_VERSION = 1
TARGETS = ("q_proj", "v_proj")


class LoRALinear(nn.Module):
    """包住原来的 nn.Linear，只训练低秩的 A / B。"""

    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 8.0):
        super().__init__()
        if base.bias is not None:
            raise ValueError("loomia 的注意力投影无 bias，LoRA 只处理无 bias 的 Linear")
        self.base = base
        self.rank = rank
        self.scaling = alpha / rank
        out_dim, in_dim = base.weight.shape
        self.lora_A = nn.Parameter(torch.randn(rank, in_dim) / in_dim**0.5)
        self.lora_B = nn.Parameter(torch.zeros(out_dim, rank))
        for p in self.base.parameters():
            p.requires_grad = False

    def delta(self) -> torch.Tensor:
        """合并时要加回原权重的量：B@A * scaling。"""
        return (self.lora_B @ self.lora_A) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scaling


def apply_lora(model, rank: int = 4, alpha: float = 8.0):
    """把每层注意力的 q_proj / v_proj 换成 LoRALinear，冻结其余全部参数，返回模型。"""
    for p in model.parameters():
        p.requires_grad = False
    for block in model.blocks:
        for name in TARGETS:
            setattr(block.attn, name, LoRALinear(getattr(block.attn, name), rank, alpha))
    return model


def lora_modules(model):
    """遍历模型里所有 LoRALinear，顺序与 apply_lora 一致。"""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            yield module


@torch.no_grad()
def merge_lora(model):
    """把旁路乘回原权重，再把 LoRALinear 换回普通 Linear（推理零额外开销）。"""
    for block in model.blocks:
        for name in TARGETS:
            module = getattr(block.attn, name)
            if not isinstance(module, LoRALinear):
                continue
            merged = nn.Linear(module.base.in_features, module.base.out_features, bias=False)
            merged.weight = nn.Parameter(module.base.weight.data + module.delta().data)
            merged.weight.requires_grad = False  # 合并结果是推理用的普通权重
            setattr(block.attn, name, merged)
    return model


def save_delta(model, path, base_ref: str | None = None) -> None:
    """只存增量：A/B 张量 + 方法配置 + 基座引用，不存冻结的基座权重。"""
    names = [n for n, m in model.named_modules() if isinstance(m, LoRALinear)]
    first = next(lora_modules(model), None)
    torch.save(
        {
            "format_version": DELTA_FORMAT_VERSION,
            "method": "lora",
            "rank": first.rank if first else 0,
            "scaling": first.scaling if first else 1.0,
            "base_ref": base_ref,
            "module_names": names,
            "state_dict": {
                n: t.detach().cpu()
                for n, t in model.state_dict().items()
                if "lora_A" in n or "lora_B" in n
            },
        },
        path,
    )


def load_delta(model, path):
    """把增量装回一个已经 apply_lora 过的模型，返回该模型。"""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("method") != "lora":
        raise ValueError(f"不是 LoRA 增量权重：{checkpoint.get('method')}")
    if checkpoint.get("format_version") != DELTA_FORMAT_VERSION:
        raise ValueError(f"不支持的增量格式版本：{checkpoint.get('format_version')}")
    missing, unexpected = model.load_state_dict(checkpoint["state_dict"], strict=False)
    real_missing = [k for k in missing if "lora_A" in k or "lora_B" in k]
    if real_missing or unexpected:
        raise ValueError(f"增量与模型不匹配：缺 {real_missing}，多 {unexpected}")
    return model
