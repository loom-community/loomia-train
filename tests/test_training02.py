import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import scripts.download_data as download_data
from loomia import Config, GPT
from loomia_train.data import SFTData
from loomia_train.train import train


class TestTraining02(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "sft.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rows):
        self.path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

    def test_mask_is_byte_aligned(self):
        self.write([{"conversations": [{"role": "user", "content": "猫"}, {"role": "assistant", "content": "回答✓"}]}])
        data = SFTData(self.path, 64)
        x, y = data.batch(1)
        prefix = "问：猫\n答："
        self.assertEqual(bytes(y[0][y[0] != -100].tolist()).decode(), "回答✓\n")
        self.assertEqual(int((y[0] == -100).sum()), len(prefix.encode()) - 1)

    def test_filters_and_counts(self):
        self.write([
            {"conversations": [{"role": "user", "content": "ok"}, {"role": "assistant", "content": "yes"}]},
            {"conversations": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]},
            {"conversations": [{"role": "system", "content": "a"}, {"role": "assistant", "content": "b"}]},
            {"conversations": [{"role": "user", "content": "x" * 100}, {"role": "assistant", "content": "y"}]},
        ])
        data = SFTData(self.path, 32)
        self.assertEqual(len(data.samples), 1)
        self.assertEqual(data.skipped, 3)

    def test_overfit_and_all_parameters_train(self):
        self.write([{"conversations": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}])
        cfg = Config(d_model=16, n_layer=1, n_head=4, ctx_len=32, ffn_dim=32)
        model = GPT(cfg)
        data = SFTData(self.path, cfg.ctx_len)
        history = train(model, lambda: data.batch(2), 12, lr=3e-3, seed=0, log_every=0)
        self.assertLess(history[-1], history[0] * 0.95)
        x, y = data.batch(1)
        model.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1), ignore_index=-100).backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters() if p.requires_grad))

    def test_download_sft_filters_local_stream(self):
        source = b"\n".join([
            json.dumps({"conversations": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}).encode(),
            json.dumps({"conversations": [{"role": "user", "content": "<think>x"}, {"role": "assistant", "content": "b"}]}).encode(),
            json.dumps({"conversations": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}, {"role": "user", "content": "z"}]}).encode(),
            b"bad-json",
        ]) + b"\n"
        output = Path(self.tmp.name) / "out.jsonl"
        with patch.object(download_data.urllib.request, "urlopen", return_value=io.BytesIO(source)):
            rows, written, skipped = download_data.convert_minimind("https://example.test", output, mb=1, kind="sft")
        self.assertEqual((rows, skipped), (1, 3))
        self.assertGreater(written, 0)


if __name__ == "__main__":
    unittest.main()
