# loomia-train

[English](README.md) | [简体中文](README.zh-CN.md)

**Train [loomia](https://github.com/loom-community/loomia) from scratch: data download,
pretraining, SFT, PEFT (LoRA / Adapter / Prefix-Tuning), and a minimal RL step.**

This is the training companion of `loomia`. The model itself — tokenizer, architecture,
generation, weight I/O — stays in `loomia`; **everything about training lives here**, each part
in its simplest core form, so a reader can take a ~3M-parameter byte-level model from random
weights to answering in a question/answer format.

`loomia` shares its purpose with [LOOM](https://github.com/loom-community/loom) (Loop
Orchestration & Operations Management): get readers started fast and able to reproduce from
scratch. The rule for keeping any part is one question: if we delete it, can the reader still
understand and reproduce training? If yes, delete it.

## Status

Training stages 01–05 are implemented with training code, tiny examples, data conversion, and
tests; `chat.py` compares the produced weights side by side.

- **01 Pretraining** — three data tiers and download → hand-written training loop (random
  batches, shifted labels, cross-entropy, AdamW, gradient clipping) → overfit one batch first,
  then train base weights.
- **02 Full-parameter SFT** — plain-text `问：…\n答：…` template, loss mask on the answer only,
  all parameters updated.
- **03 PEFT · LoRA** — low-rank bypass on attention Q/V only (rank 4), merged back into the base
  weights after training.
- **04 PEFT · Adapter and Prefix-Tuning** — two additive-parameter routes plus a PEFT overview
  table (BitFit / IA3 are explained, not implemented); four methods compared on the same base,
  data, and step count.
- **05 RL** — single-byte REINFORCE with a group reward baseline (`src/loomia_train/rl.py`),
  plus a multi-answer run that evaluates paraphrased and unseen prompts.

Honest results: RL learns the rewarded byte for the trained prompts, but generalization to
Chinese-number paraphrases and unseen arithmetic combinations is weak. Do not read it as
arithmetic reasoning. A ~3M-parameter model with a 256-byte context learns format and echoes
continuations; it is not a usable assistant. This repository teaches training mechanics, not
quality. The running experiment log, including the RTX 3090 runs, is
[PLAN-2026-12-23.md](PLAN-2026-12-23.md).

Not landed yet: the `loomia-mini` data package and its dual-source sha256 download
(`download_data.py --source loomia-mini` reports that it is unpublished), a
`scripts/download_weights.py` (no weights are published, so there is no real URL), and the
`docs/` tutorial text of record.

Removed on purpose: distributed training and mixed precision, the full scheduler family,
resume-from-checkpoint machinery, experiment tracking, evaluation benchmarks, multi-turn
dialogue / system prompts / tool calls / packing, and QLoRA / rsLoRA / DoRA / PEFT-library
compatibility.

## Quick start

Requires Python 3.10 or newer.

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

`pip install -e . --no-deps` expects `loomia` to be installed already; the declared dependency is
`loomia @ git+https://github.com/loom-community/loomia@main`, so `pip install -e .` also works
with network access.

The tiny samples need no download. The four core examples form one chain: 01 writes
`weights/base.pt`, and 02/03/04 all start from it, which keeps the "same base, same data, same
steps" comparison fair. `chat.py` then compares the five produced versions side by side.

### Full-data runs and RL generalization

```bash
PYTHONPATH=src python examples/01_pretrain_full.py --data data/pretrain.jsonl --out weights/full-base.pt
PYTHONPATH=src python examples/02_sft_full.py --base weights/full-base.pt --data data/sft.jsonl --out weights/full-sft.pt
PYTHONPATH=src python examples/05_rl_generalization.py --base weights/sft.pt
python scripts/filter_sft.py --help
```

The `*_full.py` examples take explicit data/output paths and save periodic checkpoints;
`05_rl_generalization.py` prints paraphrase and unseen-prompt success rates before and after
training; `scripts/filter_sft.py` filters MiniMind SFT down to short single-turn samples.

### Comparing weights

```bash
python chat.py --weights all --prompt '问：你会做什么？\n答：'
python chat.py --weights sft --extra rl=weights/rl.pt
```

`--weights` accepts `base`, `sft`, `lora`, `adapter`, `prefix`, or `all`. Adapter and Prefix are
deltas and need the matching base (`--base`). `--extra NAME=PATH` adds any other full weight file
to the comparison. Missing files print an actionable hint instead of a traceback.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

CI (`.github/workflows/ci.yml`) installs CPU torch and `loomia`, runs the unit tests, runs
examples 01–04 with a two-step budget, and runs `chat.py --weights all`.
The suite currently has 41 tests.

## Data and weights

Three data tiers, from easy to hard:

1. **Bundled tiny samples** (`data/tiny/`) — run the whole pipeline with zero downloads.
2. **`loomia-mini` package** (planned: ~20MB pretraining, ~5MB SFT, ModelScope + HuggingFace
   mirrors, one command with sha256 verification; only sources that permit redistribution, each
   with its license recorded in `data/README.md`).
3. **MiniMind raw data** (optional sampled conversion; its data mixes licenses including
   CC-BY-NC non-commercial terms, so it is for study only and is not redistributed here).

Trained weights (base / full SFT / three PEFT variants, roughly 6–12MB each) are planned for
GitHub Releases with ModelScope / HuggingFace mirrors, together with configuration, data version,
and training logs. Until then, train them locally with the examples. PEFT methods save deltas:
LoRA saves A/B tensors (a merged plain weight is also produced), Adapter saves down/up weights,
and Prefix saves one `(n_layer, 2, n_head, 8, head_dim)` tensor. Each delta carries its method
configuration and base reference and needs the same base to load.

## Interface with loomia

This repository uses `loomia`'s public surface (contract in `DESIGN.md` section 2) through
wrappers and subclasses, without changing `loomia` core:

- `GPT.forward(idx, prefix=None) -> logits` — logits only; the loss is hand-written here.
- Attention projections are four separate bias-free `nn.Linear` modules
  (`blocks[i].attn.q_proj / k_proj / v_proj / o_proj`) — LoRA replaces Q/V only.
- `blocks` is an `nn.ModuleList` whose entries can be wrapped — that is how Adapter attaches.
- `prefix` is the socket core reserves for Prefix-Tuning; with the default `None`, behavior is
  identical to having no prefix.
- Weights are a single `.pt`: `{"format_version": 1, "config": {...}, "state_dict": ...}`.

## Documentation and ecosystem

- [loomia-train guide](https://loom-community.github.io/docs/loomia-train/) on the bilingual
  tutorial site ([中文](https://loom-community.github.io/docs/zh/loomia-train/)).
- [`loomia`](https://github.com/loom-community/loomia) — the model itself.
- [`loom`](https://github.com/loom-community/loom) — the governed agent runtime of the same
  community.
- [DESIGN.md](DESIGN.md) — design of record; [PLAN-2026-12-23.md](PLAN-2026-12-23.md) — running
  experiment log; [data/README.md](data/README.md) — data card and license stance.

## Acknowledgements

- [MiniMind](https://github.com/jingyaogong/minimind) (Apache-2.0) — the stance of implementing
  from scratch in native PyTorch and the data organization (separate hosting, jsonl, mini/full
  tiers). Attribution is kept; code and data are not copied wholesale.
- [Happy-LLM](https://github.com/datawhalechina/happy-llm) (CC BY-NC-SA 4.0) — only the idea of a
  teaching order; no text, figures, or code are copied.

## License

Apache-2.0. See [LICENSE](LICENSE).
