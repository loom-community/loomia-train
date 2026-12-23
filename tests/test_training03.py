"""训练 03 验收门：LoRA 合并等价、冻结参数无梯度、可训参数量对照、增量往返。"""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from loomia import Config, GPT, generate, load, save
from loomia_train.data import SFTData
from loomia_train.lora import apply_lora, lora_modules, merge_lora, load_delta, save_delta
from loomia_train.train import count_trainable, train


def make_model(seed=0):
    cfg = Config(d_model=32, n_layer=2, n_head=4, ctx_len=32, ffn_dim=64)
    torch.manual_seed(seed)
    return GPT(cfg)


class TestTraining03(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.path = self.dir / "sft.jsonl"
        self.path.write_text(
            json.dumps({"conversations": [{"role": "user", "content": "a"},
                                          {"role": "assistant", "content": "b"}]},
                       ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_only_qv_replaced_and_base_frozen(self):
        model = make_model()
        total = sum(p.numel() for p in model.parameters())
        apply_lora(model, rank=4)
        self.assertEqual(len(list(lora_modules(model))), 2 * model.cfg.n_layer)  # 每层 Q + V
        for block in model.blocks:
            self.assertTrue(hasattr(block.attn.q_proj, "lora_A"))
            self.assertTrue(hasattr(block.attn.v_proj, "lora_A"))
            self.assertFalse(hasattr(block.attn.k_proj, "lora_A"))
            self.assertFalse(hasattr(block.attn.o_proj, "lora_A"))
        trainable = count_trainable(model)
        self.assertLess(trainable / total, 0.05)  # 约百分之一量级
        for module in lora_modules(model):
            self.assertFalse(module.base.weight.requires_grad)

    def test_zero_init_is_identity(self):
        model = make_model()
        x = torch.randint(0, 256, (2, 16))
        with torch.no_grad():
            before = model(x)
        apply_lora(model)
        with torch.no_grad():
            after = model(x)
        self.assertTrue(torch.allclose(before, after))  # B 零初始化 → 初始等价

    def test_merge_is_equivalent_and_frozen_grad_none(self):
        model = make_model()
        data = SFTData(self.path, model.cfg.ctx_len)
        apply_lora(model, rank=4)
        train(model, lambda: data.batch(2), 6, lr=3e-2, seed=0, log_every=0)
        frozen = [p for n, p in model.named_parameters() if "lora_" not in n]
        model.zero_grad(set_to_none=True)
        x_grad = data.batch(1)[0]
        torch.nn.functional.cross_entropy(
            model(x_grad).reshape(-1, 256), x_grad.reshape(-1)).backward()
        self.assertTrue(all(p.grad is None for p in frozen))  # 冻结参数 grad 为 None
        self.assertTrue(all(p.grad is not None for p in model.parameters() if p.requires_grad))

        x = data.batch(1)[0]
        with torch.no_grad():
            before = model(x)
        merge_lora(model)
        with torch.no_grad():
            after = model(x)
        self.assertTrue(torch.allclose(before, after, atol=1e-5))
        self.assertEqual(list(lora_modules(model)), [])
        self.assertEqual(count_trainable(model), 0)  # 合并后回到全冻结的普通权重

    def test_merged_weights_loadable_by_loomia(self):
        model = make_model()
        apply_lora(model)
        merge_lora(model)
        path = self.dir / "merged.pt"
        save(model, path)
        restored = load(path)
        self.assertEqual(
            generate(model, "abc", 4, seed=3), generate(restored, "abc", 4, seed=3)
        )

    def test_delta_roundtrip(self):
        model = make_model()
        data = SFTData(self.path, model.cfg.ctx_len)
        apply_lora(model, rank=4)
        train(model, lambda: data.batch(2), 4, lr=3e-2, seed=0, log_every=0)
        path = self.dir / "delta.pt"
        save_delta(model, path, base_ref="base.pt")
        checkpoint = torch.load(path, weights_only=True)
        self.assertEqual(checkpoint["method"], "lora")
        self.assertEqual(checkpoint["rank"], 4)
        self.assertTrue(all("lora" in k for k in checkpoint["state_dict"]))
        base_path = self.dir / "base.pt"
        save(make_model(), base_path)
        self.assertLess(path.stat().st_size, base_path.stat().st_size)  # 只有增量，不含基座

        fresh = make_model()
        apply_lora(fresh, rank=4)
        load_delta(fresh, path)
        x = data.batch(1)[0]
        with torch.no_grad():
            self.assertTrue(torch.allclose(model(x), fresh(x)))

    def test_delta_rejects_wrong_method(self):
        model = make_model()
        apply_lora(model)
        path = self.dir / "delta.pt"
        torch.save({"format_version": 1, "method": "adapter", "state_dict": {}}, path)
        with self.assertRaises(ValueError):
            load_delta(model, path)


if __name__ == "__main__":
    unittest.main()
