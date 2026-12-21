# loomia-train 设计规划

> 状态：2026-12-21 Maxime 已按推荐定版（仓库名 loomia-train、core 预留 prefix 钩子、
> 先建仓放骨架）。本文件是训练仓库的设计正本；loomia 本体设计正本在 loomia 仓库 DESIGN.md，
> 其第 9 节已确认第 2 节全部接口契约。

## 1. 定位与边界

- 仓库名建议：`loom-community/loomia-train`。理由：承载数据下载 + 预训练 + 后训练
  （SFT 全参 + PEFT）+ 训练好的权重，`loomia-finetune` 只覆盖后训练、名实不符。
- 与 LOOM / loomia 同目的：让读者快速入门、从零复现。判断去留只问一句：
  删掉它，读者还能不能理解并复现训练？能，就删。
- 只做最简核心：手写训练循环、纯文本问答模板 + loss mask、三件 PEFT 各一文件 <80 行。
  删：分布式、混合精度、调度器全家桶、断点续训（优化器状态）、wandb、评测基准、
  多轮/system/tool call/packing、QLoRA/rsLoRA/DoRA/PEFT 库兼容。
- 依赖 loomia 模型代码，用包装/子类接入，**不改 loomia core**（第 2 节的 Prefix 钩子是唯一
  需要本体拍板的例外，见 2.3）。
- 诚实口径：3M byte 级模型、ctx 256 bytes ≈ 85 个汉字。训完是格式学习 + 学舌式接话，
  不是可用助手；所有篇章与权重说明都明说。

## 2. 与 loomia 本体的接口契约（核对结果）

定版结果（2026-12-21 本体确认，写入 loomia DESIGN.md 第 9 节）：以下 8 项全部采纳
本仓推荐契约——prefix 插座、forward 只出 logits、Q/K/V/O 独立 Linear 无 bias、
blocks 可包装替换、ffn_dim=688（约 3.2M 参数）、权重单 `.pt` 格式、
tokenizer 无特殊 token、generate 签名。本仓按此锁定，改动须两仓同步。

### 2.1 契约清单（已定版，保留决策记录）

1. **Prefix-Tuning 的注入点（最关键）**：每层注意力拼虚拟 K/V 需要注意力内部配合。
   包装层无法从外部注入——若 core 不预留，本仓只能重写 Block/Attention 前向，
   与本体代码重复且必然漂移。三个选项：
   - A（推荐）：core 预留可选参数，如 `GPT.forward(idx, prefix=None)` 逐层传给
     `Attention.forward(x, prefix_kv=None)`，默认 None 时与无 prefix 完全一致，
     约多 5 行，教学上可一句话带过「这是给训练仓库留的插座」。
   - B：本仓子类化并复制 Block 前向。零 core 改动，但复制教学核心代码，违背单源。
   - C：只在 embedding 层加 soft prompt。那是 P-Tuning 不是 Prefix-Tuning，
     命名不诚实，不推荐。
2. **forward 签名与 loss 归属**：推荐 `forward(idx) -> logits` 只出 logits，
   shift + cross-entropy + loss mask 全部在本仓训练循环里手写（预训练与 SFT 共用
   同一条 loss 路径，SFT 只多一个 mask）。若 core 内置 `forward(idx, targets)` 算
   无 mask loss，SFT 仍须绕开它，两条路径反而费解。
3. **注意力投影的模块命名与拆分**：LoRA 只替换 Q/V，要求 Q、K、V、O 是四个独立
   `nn.Linear`（不能是融合 qkv），且属性名稳定为公开契约（如
   `blocks[i].attn.q_proj / v_proj`）。是否有 bias 也须定版（影响 LoRA 包装与参数量）。
4. **Block 容器可替换性**：Adapter 靠把 `blocks[i]` 换成
   `WrappedBlock(原block, adapter)`、前向 `adapter(block(x))` 接入，要求 GPT 前向
   是遍历 `self.blocks` 的简单循环、Block 前向签名为 `forward(x) -> x`。
   满足则 Adapter 零 core 改动。
5. **配置字段名与未定超参**：字段名（`block_size` 还是 `ctx_len` 等）、SwiGLU 中间维
   （决定参数量是否真约 3M：中间维 512 → 约 2.6M，1024 → 约 4.2M，须本体定版）、
   RoPE theta、RMSNorm eps、dropout 有无、embedding 与输出层权重绑定方式。
6. **权重文件格式**：推荐单个 `.pt`，`torch.save({"format_version": 1, "config": {...},
   "state_dict": ...})`，零额外依赖（不用 safetensors）；`load` 接受路径与
   `map_location`，返回 eval 模式模型。格式版本字段为将来改格式留退路。
7. **Tokenizer 接口**：`encode(str) -> list[int]`、`decode(list[int]) -> str`；
   无 BOS/EOS 特殊 token（与设计一致）则生成停止条件只能是 max_new_tokens 或
   模板边界（如生成到 `\n问：` 截断），chat.py 采用后者，须本体确认无特殊 token 定版；
   decode 遇到非法 UTF-8 字节序列的策略（`errors="replace"`）须定版。
8. **generate 签名**：入参是 prompt 字符串还是 id 列表、是否接受已加载模型实例；
   本仓 chat.py 需要「给定模型 + prompt 文本 → 续写文本」的最小面。

### 2.2 本仓对契约的用法（确认后即锁定）

- LoRA：遍历 `blocks[i].attn`，把 `q_proj`/`v_proj` 换成 `LoRALinear(原Linear, rank=4)`，
  冻结其余参数；合并 = 把 `B@A * (alpha/rank)` 加回原权重后换回普通 Linear。
- Adapter：`blocks[i] = WrappedBlock(blocks[i], Adapter(d_model, bottleneck))`，
  升维层零初始化保证初始恒等。
- Prefix：依赖 2.1-1 的选项 A；每层一份可学习 K/V，长度 8，形状
  `(n_layer, 2, n_head, prefix_len, head_dim)`，其余参数冻结。
- 三种 PEFT 都只保存增量参数 + 方法配置（rank / bottleneck / prefix_len）+ 基座版本引用；
  LoRA 额外发布合并后的完整权重（可被 loomia 本体直接加载）。

## 3. 仓库目录结构（拟）

```
loomia-train/
  README.md            # 定位、诚实口径、与 loomia 的关系、致谢、数据与权重入口
  DESIGN.md            # 本文件定版后入仓
  pyproject.toml       # 依赖：torch + loomia（git 钉版，见第 7 节）
  data/
    tiny/              # 自带 tiny 样本（几十条，零下载跑通全流程）
      pretrain.jsonl   # {"text": ...}
      sft.jsonl        # {"conversations": [{role, content}, ...]}
    README.md          # 数据卡：来源、协议、规模、sha256、版本
  scripts/
    download_data.py   # 标准库 urllib；双源 + sha256 校验 + 已存在跳过；--source minimind
    download_weights.py# 同上，拉权重到 weights/
  src/loomia_train/
    data.py            # jsonl 读取、byte 编码、随机 batch、SFT 模板与 loss mask
    train.py           # 手写训练循环（预训练与 SFT/PEFT 共用，只差 mask 与可训参数）
    lora.py            # <80 行
    adapter.py         # <80 行
    prefix.py          # <80 行
  examples/            # 每篇一个可运行脚本：01_pretrain.py / 02_sft.py / 03_lora.py / 04_peft.py
  chat.py              # 下载权重后一条命令加载对话，对比 base/sft/lora/adapter/prefix
  tests/               # 见第 8 节验收门
  docs/                # 教程正本（训练 01–04）
```

每篇打 tag（`train-ep01`…），读者 checkout 对应 tag 跟写，与本体 ep tag 体系对齐。

## 4. 数据方案与 license 核查计划

三档获取（沿用本体 DESIGN 第 6 节）：自带 tiny / loomia-mini 默认包
（预训练约 20MB、SFT 约 5MB，ModelScope + HuggingFace 双源）/
`--source minimind` 进阶抽样转换。

关键约束（byte 级小模型）：ctx 256 bytes ≈ 85 汉字，样本须按字节长度过滤——
预训练文本切成 ≤256 bytes 的片段取样，SFT 问答拼模板后总长 ≤256 bytes，
超长直接丢弃并在数据卡注明丢弃率。数据量以「字节 token 数」计：
20MB ≈ 20M token，训练步数按 pilot 实测吞吐定版（先小跑测速再定默认 steps，
不预先承诺时长）。

license 核查计划（建数据包前逐项完成，结果写入数据卡）：

1. 候选来源清单：每个来源记录原始出处 URL、协议名称与原文链接、是否允许
   再分发/商用/演绎、署名要求、抓取日期。只借鉴 MiniMind 的组织与格式，
   其数据混合协议含 CC-BY-NC 等非商业条款——**不随 loomia 再分发**，
   `--source minimind` 只在读者本机下载转换并明示仅供学习。
2. loomia-mini 默认包只收「允许再分发」的来源：宽松协议（Apache/MIT/CC-BY/
   公共领域）或自写/自生成并人工抽检的样本；CC-BY-SA 类须评估 share-alike
   对数据包与所训权重的影响，NC 类一律不进默认包。
3. 权重发布与数据协议联动：公开发布的基座/SFT/PEFT 权重只用默认包数据训练，
   保证权重可随仓库自由分发；用 MiniMind 数据训的权重不发布。
4. happy-llm（CC BY-NC-SA 4.0）：只借鉴教学顺序，不复制文字、图、代码与数据。
5. 数据卡逐项注明来源与协议，下载脚本打印协议提示；sha256 与版本号随数据包发布，
   权重 manifest 引用数据版本（见第 6 节）。

## 5. 训练链路（每步一个可运行里程碑）

共用一条手写训练循环：随机 batch → label 右移 → cross-entropy（SFT 带 mask）→
AdamW → 梯度裁剪 → 定期打印/落盘 loss（jsonl 日志，无实验追踪依赖）。
固定随机种子；train/val 切分只做最简版（尾部留出固定条数）。

1. **预训练**：先单 batch 过拟合（loss 降到接近 0，证明循环无 bug），
   再在 loomia-mini 上训基座。里程碑：loss 曲线下降 + 基座学舌式接话。
2. **SFT 全参**：`问：{q}\n答：{a}\n` 模板，loss 只算回答部分（含结尾换行），
   全参更新。里程碑：未见过的问题能以问答格式作答（格式学习，非真懂）。
3. **LoRA**：同数据同任务，rank=4 只替换 Q/V，训完合并。
   里程碑：合并前后 logits 一致（数值检验）+ 可训参数量对照。
4. **Adapter 与 Prefix-Tuning**：同任务各训一份；BitFit/IA3 只进对照表。
   里程碑：全参 vs 三种 PEFT 对照表由读者亲手跑出
   （可训参数量 / val loss / 生成样例 / 推理额外开销 / 能否合并）。

对照公平性：四种方法共用同一基座权重、同一 SFT 数据与切分、同步数与种子，
差异只在可训参数——对照表才成立，这一点写进教程与脚本默认值。

## 6. 权重发布

- 发布物：基座、全参 SFT、LoRA（合并版 + 增量）、Adapter 增量、Prefix 增量，
  各一份；fp32 约 12MB / fp16 约 6MB（以本体参数量定版为准）。
- 渠道：GitHub Releases 为主，ModelScope / HuggingFace 镜像；
  版本号 `weights-v1` 起，更新不覆盖旧版。
- 每份权重附 `manifest.json`：模型配置、数据版本与 sha256、训练步数与种子、
  最终 train/val loss、loomia 与 loomia-train 的 git commit、文件 sha256。
- `chat.py --weights {base,sft,lora,adapter,prefix}`：缺权重时提示先跑
  `download_weights.py`；同一问题并排对比各版本输出。
- 权重协议：随仓库 Apache-2.0 发布的前提是训练数据满足第 4 节第 3 条；
  manifest 中注明。

## 7. 与 loomia 本体的依赖方式

- 推荐：`pyproject.toml` 中 git 依赖钉 tag
  （`loomia @ git+https://github.com/loom-community/loomia@v0.1.0`），
  本体发版后本仓 bump 钉版并跑全量冒烟。读者一条 `pip install -e .` 完成。
- 并行开发期：本地用 editable 路径覆盖（`pip install -e ../loomia`），
  CI 始终按钉版 git 依赖装，保证读者路径真实可用。
- 不用 git submodule（新手 clone 易漏 `--recursive`），不 vendor 复制本体代码
  （单源原则）。PyPI 发布等本体核心成形、名字核查后再议，届时切换为版本依赖。

## 8. 验收门（代码阶段执行，设计先定版）

- 单 batch 过拟合：预训练与 SFT 各一份，loss 显著下降至接近 0。
- loss mask 单元检验：问题部分 label 为 -100，回答部分与模板对齐（逐字节核对）。
- LoRA 合并等价：合并前后同一输入 logits `allclose`；冻结参数 grad 为 None。
- Adapter 恒等初始化：未训练时加 Adapter 与基座输出 `allclose`。
- Prefix 形状与冻结：prefix 参与注意力（改 prefix 输出必变）、基座 grad 为 None。
- 下载脚本：sha256 不符时报错退出且不留半成品；已存在且校验通过则跳过。
- 权重往返：保存 → 新进程加载 → 同 prompt 同种子生成一致；chat.py 五版本可切换。
- 读者路径：干净环境按 README 从 clone 到跑通 tiny 样本全流程，无需改代码。

## 9. 系列篇章大纲（训练仓库 4 篇）

沿用 LOOM 教学法：手写最小版 → 对照源码 → 跑 example → 动手练习；
发布铁律不变（草稿 → 共同修改 → Maxime 确认最终版 → 才发布，节奏跟流量）。

- **训练 01 预训练**：数据三档与下载 → batch 与 label 右移 → 训练循环 →
  单 batch 过拟合 → 训基座。里程碑：自己的基座权重 + 接话样例。
- **训练 02 SFT 全参**：conversations 格式 → 问答模板 → loss mask → 全参微调。
  里程碑：问答形状成立，讲清格式学习与「真懂」的边界。
- **训练 03 LoRA**：低秩旁路手写 → 只替换 Q/V → 合并与等价检验。
  里程碑：用约百分之一可训参数复现 SFT，对照表第一行。
- **训练 04 Adapter 与 Prefix-Tuning + PEFT 全景**：两条加参数路线手写 →
  P-Tuning 区别（留练习）→ BitFit/IA3 只讲 → 四方法对照表收官。
  里程碑：读者亲手跑出的完整对照表。

## 10. 决策记录（2026-12-21 Maxime 按推荐定版）

1. 仓库名 `loomia-train`（推荐）还是 `loomia-finetune`。
2. Prefix 注入点：是否同意本体 core 预留可选 prefix 参数（2.1-1 选项 A，推荐）；
   不同意则本仓复制 Block 前向（选项 B）或砍 Prefix 只讲不实现。
3. 数据立场：默认包只收可再分发来源、权重只用默认包数据训（推荐，见第 4 节）；
   代价是数据搜集与清洗工作量大于直接转发 MiniMind 数据。
4. 依赖方式：git 钉 tag（推荐）还是等 PyPI。
5. 本设计确认后：建仓 + 骨架（README/DESIGN/CI 冒烟）先行，
   还是等本体接口契约（第 2 节清单）全部定版后再建仓。
