import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import scripts.download_data as download_data

import torch

from loomia import Config, GPT, generate, load, save
from loomia_train.data import PretrainData
from loomia_train.train import train


class TestTraining01(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "data.jsonl"
        self.path.write_text(json.dumps({"text": "abcdefghijklmnop"}) + "\n", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_batch_label_shift(self):
        data = PretrainData(self.path, 4, seed=1)
        x, y = data.batch(8)
        for row_x, row_y in zip(x, y):
            # 已知连续 ASCII 文本：每个 y 都是 token 流的下一个字节。
            self.assertEqual(row_y[:-1].tolist(), row_x[1:].tolist())
            self.assertEqual(row_y[-1].item(), row_x[-1].item() + 1)

    def test_short_data_is_explicit(self):
        with self.assertRaises(ValueError):
            PretrainData(self.path, 100)

    def test_overfit(self):
        cfg = Config(d_model=32, n_layer=1, n_head=4, ctx_len=8, ffn_dim=64)
        model = GPT(cfg)
        data = PretrainData(self.path, cfg.ctx_len, seed=0)
        batch = data.batch(2)
        history = train(model, lambda: batch, 8, lr=3e-3, seed=0, log_every=0)
        self.assertLess(history[-1], history[0] * 0.9)

    def test_save_load_generation(self):
        cfg = Config(d_model=32, n_layer=1, n_head=4, ctx_len=16, ffn_dim=64)
        model = GPT(cfg)
        path = Path(self.tmp.name) / "model.pt"
        save(model, path)
        restored = load(path)
        self.assertEqual(generate(model, "abc", 4, seed=3), generate(restored, "abc", 4, seed=3))

    def test_download_converts_valid_and_skips_bad_rows(self):
        source = b'{"text":"alpha"}\nnot-json\n{}\n{"text":"beta"}\n'
        response = io.BytesIO(source)
        output = Path(self.tmp.name) / "converted.jsonl"
        with patch.object(download_data.urllib.request, "urlopen", return_value=response):
            rows, written, bad = download_data.convert_minimind("https://example.test", output, mb=1)
        self.assertEqual((rows, bad), (2, 2))
        self.assertEqual([json.loads(line)["text"] for line in output.read_text().splitlines()], ["alpha", "beta"])
        self.assertGreater(written, 0)


if __name__ == "__main__":
    unittest.main()
