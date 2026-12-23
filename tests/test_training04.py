"""训练 04 验收门：Adapter 恒等初始化、Prefix 形状与冻结、四法同基座对照、权重往返。"""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from loomia import Config, GPT, generate
from loomia_train import adapter as adapter_mod
from loomia_train import lora as lora_mod
from loomia_train import prefix as prefix_mod
from loomia_train.data import SFTData
from loomia_train.train import count_trainable, evaluate, train


def make_model(seed=0):
    cfg = Config(d_model=32, n_layer=2, n_head=4, ctx_len=32, ffn_dim=64)
    torch.manual_seed(seed)
    return GPT(cfg)


class TestAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_identity_init(self):
        model = make_model()
        x = torch.randint(0, 256, (2, 16))
        with torch.no_grad():
            before = model(x)
        adapter_mod.apply_adapter(model, bottleneck=8)
        with torch.no_grad():
            after = model(x)
        self.assertTrue(torch.allclose(before, after))  # 升维零初始化 → 恒等

    def test_block_wrapped_and_signature_kept(self):
        model = make_model()
        adapter_mod.apply_adapter(model)
        self.assertTrue(all(isinstance(b, adapter_mod.WrappedBlock) for b in model.blocks))
        self.assertIsInstance(model.blocks, torch.nn.ModuleList)  # core 契约不变
        with self.assertRaises(ValueError):
            adapter_mod.apply_adapter(model)  # 不重复包装

    def test_base_frozen_and_adapter_trains(self):
        model = make_model()
        adapter_mod.apply_adapter(model, bottleneck=8)
        base_params = [p for n, p in model.named_parameters() if ".adapter." not in n]
        self.assertEqual(count_trainable(model),
                         sum(p.numel() for n, p in model.named_parameters() if ".adapter." in n))
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        train(model, lambda: (x, y), 4, lr=1e-2, seed=0, log_every=0)
        model.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1)).backward()
        self.assertTrue(all(p.grad is None for p in base_params))
        self.assertTrue(all(p.grad is not None
                            for n, p in model.named_parameters() if ".adapter." in n))

    def test_delta_roundtrip(self):
        model = make_model()
        adapter_mod.apply_adapter(model, bottleneck=8)
        with torch.no_grad():
            model.blocks[0].adapter.up.weight += 0.05
        path = self.dir / "adapter_delta.pt"
        adapter_mod.save_delta(model, path, base_ref="base.pt")
        checkpoint = torch.load(path, weights_only=True)
        self.assertEqual(checkpoint["method"], "adapter")
        self.assertEqual(checkpoint["bottleneck"], 8)
        self.assertTrue(all(".adapter." in k for k in checkpoint["state_dict"]))

        fresh = adapter_mod.apply_adapter(make_model(), bottleneck=8)
        adapter_mod.load_delta(fresh, path)
        x = torch.randint(0, 256, (2, 16))
        with torch.no_grad():
            self.assertTrue(torch.allclose(model(x), fresh(x)))


class TestPrefix(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_shape_and_freeze(self):
        model = make_model()
        cfg = model.cfg
        wrapped = prefix_mod.apply_prefix(model, prefix_len=8)
        self.assertEqual(tuple(wrapped.prefix.shape),
                         (cfg.n_layer, 2, cfg.n_head, 8, cfg.head_dim))
        self.assertEqual(count_trainable(wrapped), wrapped.prefix.numel())
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))

    def test_prefix_participates_in_attention(self):
        model = make_model()
        x = torch.randint(0, 256, (2, 16))
        with torch.no_grad():
            plain = model(x)
        wrapped = prefix_mod.apply_prefix(model)
        with torch.no_grad():
            with_prefix = wrapped(x)
            zero = wrapped(x, prefix=torch.zeros_like(wrapped.prefix))
        self.assertFalse(torch.allclose(plain, with_prefix))  # prefix 确实进了注意力
        self.assertFalse(torch.allclose(with_prefix, zero))  # 改 prefix 输出必变
        self.assertEqual(count_trainable(wrapped), wrapped.prefix.numel())
        wrapped.prefix.grad = None
        train(wrapped, lambda: (x, torch.randint(0, 256, (2, 16))), 3, lr=1e-2,
              seed=0, log_every=0)
        model.zero_grad(set_to_none=True)
        wrapped(x).sum().backward()
        self.assertIsNotNone(wrapped.prefix.grad)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_generate_and_delta_roundtrip(self):
        model = make_model()
        wrapped = prefix_mod.apply_prefix(model)
        text = generate(wrapped, "问：你好\n答：", 8, seed=1)
        self.assertIsInstance(text, str)
        path = self.dir / "prefix_delta.pt"
        prefix_mod.save_delta(wrapped, path, base_ref="base.pt")
        checkpoint = torch.load(path, weights_only=True)
        self.assertEqual(checkpoint["method"], "prefix")
        self.assertEqual(checkpoint["prefix_len"], 8)
        self.assertEqual(list(checkpoint["state_dict"]), ["prefix"])

        fresh = prefix_mod.apply_prefix(make_model())
        prefix_mod.load_delta(fresh, path)
        self.assertTrue(torch.allclose(fresh.prefix, wrapped.prefix))
        self.assertEqual(generate(fresh, "问：你好\n答：", 8, seed=1), text)

        broken = prefix_mod.apply_prefix(make_model(), prefix_len=4)
        with self.assertRaises(ValueError):
            prefix_mod.load_delta(broken, path)


class TestFairComparison(unittest.TestCase):
    """DESIGN 5 节：四法同基座、同数据、同步数、同种子，差异只在可训参数。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "sft.jsonl"
        rows = [
            {"conversations": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]},
            {"conversations": [{"role": "user", "content": "c"}, {"role": "assistant", "content": "d"}]},
        ]
        self.path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_trainable_params_and_val_loss_are_measurable(self):
        data = SFTData(self.path, 32, holdout=1)
        self.assertEqual(len(data.samples), 1)
        self.assertEqual(len(data.val_samples), 1)
        val = data.val_batch(1)
        self.assertEqual(val[0].shape[0], 1)

        ratios = {}
        for name, prepare in (
            ("full", lambda m: m),
            ("lora", lambda m: lora_mod.apply_lora(m, rank=4)),
            ("adapter", lambda m: adapter_mod.apply_adapter(m, bottleneck=8)),
            ("prefix", lambda m: prefix_mod.apply_prefix(m)),
        ):
            model = prepare(make_model())
            total = sum(p.numel() for p in make_model().parameters())
            history = train(model, lambda: data.batch(1), 4, lr=1e-2, seed=0, log_every=0,
                            val_batch=lambda: data.val_batch(1))
            val_loss = evaluate(model, lambda: data.val_batch(1))
            self.assertEqual(len(history), 4)
            self.assertIsInstance(val_loss, float)
            ratios[name] = count_trainable(model) / total

        self.assertEqual(ratios["full"], 1.0)
        for name in ("lora", "adapter", "prefix"):
            self.assertLess(ratios[name], 0.5)  # PEFT 明显少于全参


if __name__ == "__main__":
    unittest.main()
