"""loomia-train：loomia 的训练仓库。

数据下载、预训练、SFT 全参微调与 PEFT（LoRA / Adapter / Prefix-Tuning），
全部只实现最简核心。设计见仓库根目录 DESIGN.md，逐篇落地：
data.py / train.py（训练 01–02）、lora.py（训练 03）、adapter.py / prefix.py（训练 04）。
"""

__version__ = "0.1.0"
