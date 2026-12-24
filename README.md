# loomia-train

[loomia](https://github.com/loom-community/loomia) 的训练仓库：数据下载、预训练、
后训练（SFT 全参微调 + LoRA / Adapter / Prefix-Tuning 三种 PEFT），以及训练好的
权重下载。全部只实现最简核心，带读者亲手把一个 3M 参数的 byte 级小模型
从随机权重训到能以问答格式接话。

> Training companion for loomia: data download, pretraining, SFT and PEFT
> (LoRA / Adapter / Prefix-Tuning), each in its simplest core form, plus
> downloadable trained weights.

loomia 与 [LOOM](https://github.com/loom-community/loom)（Loop Orchestration & Operations Management）同源同目的：让用户快速入门、
从零复现。loomia 本体只保留模型框架（tokenizer、结构、生成、权重存取），
**一切训练内容都在本仓库**。判断任何部件去留只问一句：
删掉它，读者还能不能理解并复现训练？能，就删。

## 状态

✅ 训练 01–04 全部落地（训练代码、tiny example、下载转换与测试），`chat.py` 可对比五个版本。

- **训练 01 预训练**：数据三档与下载 → 手写训练循环（随机 batch、label 右移、
  cross-entropy、AdamW、梯度裁剪）→ 先过拟合一个 batch，再训出基座权重
- **训练 02 SFT 全参微调**：纯文本问答模板 `问：…\n答：…` + loss mask（只算回答）+ 全参更新
- **训练 03 PEFT · LoRA**：低秩旁路只替换注意力 Q/V（rank=4），训完合并回原权重
- **训练 04 PEFT · Adapter 与 Prefix-Tuning**：两条加参数路线 + PEFT 全景对照表
  （BitFit / IA3 只讲不实现）；四种方法同基座、同数据、同步数对照

尚未落地：loomia-mini 数据包与双源 sha256 下载（`download_data.py --source loomia-mini`
会直接提示未发布）、`scripts/download_weights.py`（权重未发布，暂无真实 URL）、
`docs/` 教程正本（按发布铁律走草稿评审）。

删掉：分布式与混合精度、学习率调度器全家桶、断点续训、实验追踪、评测基准、
多轮对话 / system prompt / tool call / packing、QLoRA / rsLoRA / DoRA / PEFT 库兼容。

## 快速开始

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e . --no-deps
PYTHONPATH=src python examples/01_pretrain.py
PYTHONPATH=src python examples/02_sft.py --base weights/base.pt
PYTHONPATH=src python examples/03_lora.py --base weights/base.pt
PYTHONPATH=src python examples/04_peft.py --base weights/base.pt
python chat.py --weights all
python scripts/download_data.py --source minimind --kind sft --mb 5
```

默认 tiny 样本无需下载；MiniMind 数据含混合协议（包括 CC-BY-NC），仅供学习、不再分发。
四个 example 串成一条链：01 产出 `weights/base.pt`，02/03/04 都从它出发，
保证「同基座、同数据、同步骤」的对照公平性；`chat.py` 再并排对比五份产出。

## 数据与权重（规划）

数据三档，从易到难：

1. **自带 tiny 样本**（`data/tiny/`，零下载跑通流程）
2. **loomia-mini 数据包**（预训练约 20MB、SFT 约 5MB，ModelScope + HuggingFace 双源，
   一条命令下载并校验 sha256；只收允许再分发的来源，逐项注明协议，见 `data/README.md`）
3. **MiniMind 原始数据**（可选抽样转换；其数据混合多种协议含 CC-BY-NC 非商业条款，
   仅供学习、不随本仓库再分发）

训练好的权重（基座 / 全参 SFT / 三种 PEFT 各一份，约 6–12MB）将发布在
GitHub Releases 并做 ModelScope / HuggingFace 镜像，附配置、数据版本与训练日志；
`chat.py` 一条命令加载对比各版本（发布前先用 examples 在本地训出这五份）。
PEFT 三种方法各自保存增量：LoRA 是 A/B 张量（另发布合并版普通权重），
Adapter 是 down/up 权重，Prefix 是一份 `(n_layer, 2, n_head, 8, head_dim)` 张量，
都带方法配置与基座引用，加载时需要同一份基座。

诚实口径：3M 参数、上下文 256 bytes（约 85 个汉字）的模型，训完是格式学习 +
学舌式接话，不是可用助手。本仓库教的是训练机制，不是效果。

## 与 loomia 的接口

本仓库依赖 loomia 的公开接口（契约见 DESIGN.md 第 2 节），用包装/子类接入，
不改 loomia core：

- `GPT.forward(idx, prefix=None) -> logits`，只出 logits，loss 在本仓库手写
- 注意力投影为四个独立 `nn.Linear`（无 bias）：`blocks[i].attn.q_proj / k_proj / v_proj / o_proj`
  ——LoRA 只替换 Q/V
- `blocks` 是 `nn.ModuleList` 且可包装替换——Adapter 由此接入
- `prefix` 是 core 预留给 Prefix-Tuning 的插座，默认 `None` 时与无 prefix 完全一致
- 权重单个 `.pt`：`{"format_version": 1, "config": {...}, "state_dict": ...}`

## 设计参考与致谢

- [MiniMind](https://github.com/jingyaogong/minimind)（Apache-2.0）：借鉴「PyTorch 原生
  从零实现」立场与数据组织方式（数据单独托管、jsonl、mini/full 分档），注明出处，
  不整段复制代码与数据。
- [Happy-LLM](https://github.com/datawhalechina/happy-llm)（CC BY-NC-SA 4.0）：
  只借鉴教学顺序的思想，不复制文字、图与代码。

## License

Apache-2.0
