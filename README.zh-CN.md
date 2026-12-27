# loomia-train

[English](README.md) | [简体中文](README.zh-CN.md)

**从零训练 [loomia](https://github.com/loom-community/loomia)：数据下载、预训练、SFT、
PEFT（LoRA / Adapter / Prefix-Tuning），以及最简 RL 一步。**

本仓是 `loomia` 的训练配套。模型本体（tokenizer、结构、生成、权重存取）留在 `loomia`，
**一切训练内容都在本仓库**，每部分只实现最简核心，带读者把一个约 3M 参数的 byte 级小模型
从随机权重训到能以问答格式接话。

loomia 与 [LOOM](https://github.com/loom-community/loom)（Loop Orchestration & Operations
Management）同源同目的：让用户快速入门、从零复现。判断任何部件去留只问一句：删掉它，
读者还能不能理解并复现训练？能，就删。

## 状态

训练 01–05 全部落地（训练代码、tiny example、数据转换与测试），`chat.py` 可并排对比产出的权重。

- **训练 01 预训练**：数据三档与下载 → 手写训练循环（随机 batch、label 右移、cross-entropy、
  AdamW、梯度裁剪）→ 先过拟合一个 batch，再训出基座权重。
- **训练 02 SFT 全参微调**：纯文本问答模板 `问：…\n答：…` + loss mask（只算回答）+ 全参更新。
- **训练 03 PEFT · LoRA**：低秩旁路只替换注意力 Q/V（rank=4），训完合并回原权重。
- **训练 04 PEFT · Adapter 与 Prefix-Tuning**：两条加参数路线 + PEFT 全景对照表
  （BitFit / IA3 只讲不实现）；四种方法同基座、同数据、同步数对照。
- **训练 05 RL**：带组内奖励基线的单字节 REINFORCE（`src/loomia_train/rl.py`），另有多答案
  版本，评估改写提示与未见提示。

诚实口径：RL 能学会训练提示上被奖励的那个字节，但对中文数字改写和未见算术组合的泛化很弱，
不能当作算术推理。3M 参数、上下文 256 bytes 的模型训完是格式学习 + 学舌式接话，不是可用助手。
本仓库教的是训练机制，不是效果。包含 RTX 3090 实测在内的过程记录见
[PLAN-2026-12-23.md](PLAN-2026-12-23.md)。

尚未落地：loomia-mini 数据包与双源 sha256 下载（`download_data.py --source loomia-mini`
会直接提示未发布）、`scripts/download_weights.py`（权重未发布，暂无真实 URL）、`docs/` 教程正本。

刻意删掉：分布式与混合精度、学习率调度器全家桶、断点续训、实验追踪、评测基准、多轮对话 /
system prompt / tool call / packing、QLoRA / rsLoRA / DoRA / PEFT 库兼容。

## 快速开始

需要 Python 3.10 或更新。

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e . --no-deps
PYTHONPATH=src python examples/01_pretrain.py
PYTHONPATH=src python examples/02_sft.py --base weights/base.pt
PYTHONPATH=src python examples/03_lora.py --base weights/base.pt
PYTHONPATH=src python examples/04_peft.py --base weights/base.pt
PYTHONPATH=src python examples/05_rl.py --base weights/sft.pt
python chat.py --weights all
python scripts/download_data.py --source minimind --kind sft --mb 5
```

`pip install -e . --no-deps` 假定已安装 `loomia`；声明的依赖是
`loomia @ git+https://github.com/loom-community/loomia@main`，联网时直接 `pip install -e .` 也可以。

默认 tiny 样本无需下载。四个核心 example 串成一条链：01 产出 `weights/base.pt`，02/03/04 都从
它出发，保证「同基座、同数据、同步数」的对照公平性；`chat.py` 再并排对比五份产出。
MiniMind 数据含混合协议（包括 CC-BY-NC），仅供学习、不再分发。

### 全量数据与 RL 泛化

```bash
PYTHONPATH=src python examples/01_pretrain_full.py --data data/pretrain.jsonl --out weights/full-base.pt
PYTHONPATH=src python examples/02_sft_full.py --base weights/full-base.pt --data data/sft.jsonl --out weights/full-sft.pt
PYTHONPATH=src python examples/05_rl_generalization.py --base weights/sft.pt
python scripts/filter_sft.py --help
```

`*_full.py` 需要显式数据/输出路径并按步保存 checkpoint；`05_rl_generalization.py` 在训练前后
打印改写提示与未见提示的成功率；`scripts/filter_sft.py` 把 MiniMind SFT 过滤成短单轮样本。

### 权重对比

```bash
python chat.py --weights all --prompt '问：你会做什么？\n答：'
python chat.py --weights sft --extra rl=weights/rl.pt
```

`--weights` 可取 `base`、`sft`、`lora`、`adapter`、`prefix` 或 `all`。adapter/prefix 是增量，
需要匹配的基座（`--base`）。`--extra NAME=PATH` 可把任意完整权重加入对比。缺文件时打印可执行
的下一步提示，而不是抛栈。

## 测试

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

CI（`.github/workflows/ci.yml`）安装 CPU 版 torch 与 `loomia`，跑单元测试，用两步预算实跑
example 01–04，并执行 `chat.py --weights all`。

## 数据与权重

数据三档，从易到难：

1. **自带 tiny 样本**（`data/tiny/`，零下载跑通流程）
2. **loomia-mini 数据包**（规划中：预训练约 20MB、SFT 约 5MB，ModelScope + HuggingFace 双源，
   一条命令下载并校验 sha256；只收允许再分发的来源，逐项注明协议，见 `data/README.md`）
3. **MiniMind 原始数据**（可选抽样转换；其数据混合多种协议含 CC-BY-NC 非商业条款，仅供学习、
   不随本仓库再分发）

训练好的权重（基座 / 全参 SFT / 三种 PEFT 各一份，约 6–12MB）计划发布在 GitHub Releases 并做
ModelScope / HuggingFace 镜像，附配置、数据版本与训练日志；发布前先用 examples 在本地训出。
PEFT 三种方法各自保存增量：LoRA 是 A/B 张量（另产出合并版普通权重），Adapter 是 down/up 权重，
Prefix 是一份 `(n_layer, 2, n_head, 8, head_dim)` 张量，都带方法配置与基座引用，加载时需要同一份基座。

## 与 loomia 的接口

本仓库依赖 loomia 的公开接口（契约见 DESIGN.md 第 2 节），用包装/子类接入，不改 loomia core：

- `GPT.forward(idx, prefix=None) -> logits`，只出 logits，loss 在本仓库手写
- 注意力投影为四个独立 `nn.Linear`（无 bias）：`blocks[i].attn.q_proj / k_proj / v_proj / o_proj`
  ——LoRA 只替换 Q/V
- `blocks` 是 `nn.ModuleList` 且可包装替换——Adapter 由此接入
- `prefix` 是 core 预留给 Prefix-Tuning 的插座，默认 `None` 时与无 prefix 完全一致
- 权重单个 `.pt`：`{"format_version": 1, "config": {...}, "state_dict": ...}`

## 文档与生态

- 双语教程站的 [loomia-train 指南](https://loom-community.github.io/docs/zh/loomia-train/)
  （[English](https://loom-community.github.io/docs/loomia-train/)）。
- [`loomia`](https://github.com/loom-community/loomia) —— 模型本体。
- [`loom`](https://github.com/loom-community/loom) —— 同一社区的治理型 Agent 运行时。
- [DESIGN.md](DESIGN.md) —— 设计正本；[PLAN-2026-12-23.md](PLAN-2026-12-23.md) —— 过程与实测
  记录；[data/README.md](data/README.md) —— 数据卡与协议立场。

## 设计参考与致谢

- [MiniMind](https://github.com/jingyaogong/minimind)（Apache-2.0）：借鉴「PyTorch 原生从零
  实现」立场与数据组织方式（数据单独托管、jsonl、mini/full 分档），注明出处，不整段复制
  代码与数据。
- [Happy-LLM](https://github.com/datawhalechina/happy-llm)（CC BY-NC-SA 4.0）：只借鉴教学顺序
  的思想，不复制文字、图与代码。

## 许可证

Apache-2.0，见 [LICENSE](LICENSE)。
