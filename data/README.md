# 数据卡

数据不进代码仓（tiny 样本除外），按需下载到本目录。格式与 MiniMind 对齐：
预训练 `{"text": ...}`、SFT `{"conversations": [{"role": ..., "content": ...}]}`，
学到的格式可直接迁移。设计与 license 立场见根目录 DESIGN.md 第 4 节。

## 三档数据

| 档 | 内容 | 获取 | 协议 |
| --- | --- | --- | --- |
| tiny（自带） | `tiny/pretrain.jsonl`、`tiny/sft.jsonl`，各几条自写样本 | 随仓库，零下载 | Apache-2.0（自写） |
| loomia-mini（默认，规划中） | 预训练约 20MB、SFT 约 5MB | `python scripts/download_data.py`（ModelScope + HuggingFace 双源，sha256 校验） | 只收允许再分发的来源，逐项注明于下 |
| MiniMind 原始数据（可选） | 其 mini 档抽样转换（只取单轮、过滤超长） | `python scripts/download_data.py --source minimind` | 混合多种协议含 CC-BY-NC 非商业条款，仅供学习，不随本仓库再分发 |

## 约束

- 模型上下文 256 bytes（约 85 个汉字）：SFT 问答拼成 `问：…\n答：…\n` 模板后
  总长须 ≤256 bytes，超长样本在数据制作时丢弃并注明丢弃率。
- 公开发布的权重只用 loomia-mini 默认包数据训练，保证权重可自由分发；
  用 MiniMind 数据训的权重不发布。

## loomia-mini 来源清单

（数据包制作时逐项填写：来源、原始出处 URL、协议名称与原文链接、
是否允许再分发/商用/演绎、署名要求、抓取日期、样本数与字节数、sha256。）
