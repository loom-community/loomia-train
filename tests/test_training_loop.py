"""训练循环与数据切分的验收门：val loss、jsonl 日志、只优化可训参数、holdout 不重叠。"""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from loomia import Config, GPT
from loomia_train.data import PretrainData, SFTData
from loomia_train.train import count_trainable, evaluate, train


def make_model(seed=0):
    cfg = Config(d_model=16, n_layer=1, n_head=4, ctx_len=16, ffn_dim=32)
    torch.manual_seed(seed)
    return GPT(cfg)


class TestTrainLoop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.path = self.dir / "pretrain.jsonl"
        self.path.write_text(json.dumps({"text": "abcdefgh" * 8}) + "\n", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_rejects_no_trainable_params(self):
        model = make_model()
        for p in model.parameters():
            p.requires_grad = False
        with self.assertRaises(ValueError):
            train(model, lambda: (torch.zeros(1, 4, dtype=torch.long),) * 2, 1)

    def test_val_loss_and_jsonl_log(self):
        data = PretrainData(self.path, 8, holdout=16)
        model = make_model()
        log = self.dir / "loss.jsonl"
        train(model, lambda: data.batch(2), 3, lr=1e-2, seed=0, log_every=0,
              val_batch=lambda: data.val_batch(2), log_path=log)
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual([r["step"] for r in rows], [1, 2, 3])
        self.assertTrue(all(isinstance(r["val_loss"], float) for r in rows))
        # val loss 可重复：evaluate 不更新参数
        first = evaluate(model, lambda: data.val_batch(2))
        second = evaluate(model, lambda: data.val_batch(2))
        self.assertEqual(first, second)

    def test_only_trainable_params_are_optimized(self):
        model = make_model()
        kept = model.embed.weight
        model.embed.weight.requires_grad = False
        data = PretrainData(self.path, 8)
        before = kept.detach().clone()
        train(model, lambda: data.batch(2), 3, lr=1e-1, seed=0, log_every=0)
        self.assertTrue(torch.equal(before, kept))  # 冻结的参数一步都没动
        self.assertEqual(count_trainable(model),
                         sum(p.numel() for p in model.parameters() if p.requires_grad))


class TestHoldout(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_pretrain_holdout_default_is_noop(self):
        path = self.dir / "p.jsonl"
        path.write_text(json.dumps({"text": "abcdefgh" * 8}) + "\n", encoding="utf-8")
        plain = PretrainData(path, 8)
        held = PretrainData(path, 8, holdout=0)
        self.assertEqual(plain.tokens, held.train_tokens)
        self.assertEqual(held.val_tokens, [])
        with self.assertRaises(ValueError):
            held.val_batch(1)

    def test_pretrain_holdout_is_tail_and_disjoint(self):
        path = self.dir / "p.jsonl"
        text = "abcdefghijklmnopqrstuvwxyz"
        path.write_text(json.dumps({"text": text}) + "\n", encoding="utf-8")
        data = PretrainData(path, 4, holdout=6)
        self.assertEqual(data.train_tokens, list(text[:20].encode()))
        self.assertEqual(data.val_tokens, list(text[20:].encode()))
        vx, vy = data.val_batch(2)
        self.assertEqual(vx.shape, (2, 4))
        self.assertTrue(torch.equal(vx, data.val_batch(2)[0]))  # 固定 batch，可比

    def test_sft_holdout_splits_tail_samples(self):
        path = self.dir / "s.jsonl"
        rows = [{"conversations": [{"role": "user", "content": f"q{i}"},
                                   {"role": "assistant", "content": f"a{i}"}]}
                for i in range(4)]
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                        encoding="utf-8")
        data = SFTData(path, 64, holdout=1)
        self.assertEqual(len(data.samples), 3)
        self.assertEqual(len(data.val_samples), 1)
        vx, vy = data.val_batch(1)
        self.assertEqual(vx.shape[0], 1)
        self.assertNotIn(bytes(vx[0].tolist()), [bytes(s[0]) for s in data.samples])

    def test_sft_holdout_too_large_is_explicit(self):
        path = self.dir / "s.jsonl"
        path.write_text(json.dumps({"conversations": [
            {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}) + "\n",
            encoding="utf-8")
        with self.assertRaises(ValueError):
            SFTData(path, 64, holdout=2)


if __name__ == "__main__":
    unittest.main()
