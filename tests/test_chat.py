"""chat.py 验收门：五版本可切换、增量需基座还原、缺权重时给出明确提示。"""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import torch

import chat
from loomia import Config, GPT, save
from loomia_train import adapter as adapter_mod
from loomia_train import prefix as prefix_mod


def make_model(seed=0):
    cfg = Config(d_model=16, n_layer=1, n_head=4, ctx_len=32, ffn_dim=32)
    torch.manual_seed(seed)
    return GPT(cfg)


class TestChat(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_missing_weights_reports_next_step(self):
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = chat.main(["--weights", "base", "--weights-dir", str(self.dir)])
        self.assertEqual(code, 2)
        self.assertIn("examples/01_pretrain.py", err.getvalue())

    def test_delta_version_needs_base(self):
        model = make_model()
        prefix_mod.save_delta(prefix_mod.apply_prefix(model), self.dir / "prefix_delta.pt")
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = chat.main(["--weights", "prefix", "--weights-dir", str(self.dir)])
        self.assertEqual(code, 2)
        self.assertIn("--base", err.getvalue())

    def test_loads_and_compares_versions(self):
        base = make_model()
        save(base, self.dir / "base.pt")
        save(make_model(1), self.dir / "sft.pt")
        adapter_mod.save_delta(adapter_mod.apply_adapter(base), self.dir / "adapter_delta.pt")
        prefix_mod.save_delta(prefix_mod.apply_prefix(base), self.dir / "prefix_delta.pt")

        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            code = chat.main(["--weights", "base", "sft", "adapter", "prefix",
                              "--weights-dir", str(self.dir), "--max-new-tokens", "4"])
        self.assertEqual(code, 0)
        text = out.getvalue()
        for name in ("base", "sft", "adapter", "prefix"):
            self.assertIn(f"[{name}]", text)
        self.assertIn("诚实口径", text)

    def test_all_expands_to_five_versions(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = chat.main(["--weights", "all", "--weights-dir", str(self.dir)])
        self.assertEqual(code, 2)  # 一个权重都没有
        self.assertEqual(len(err.getvalue().strip().splitlines()), len(chat.VERSIONS))

    def test_extra_full_weight_is_compared(self):
        save(make_model(2), self.dir / "custom.pt")
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            code = chat.main(["--weights", "base", "--weights-dir", str(self.dir),
                              "--extra", f"custom={self.dir / 'custom.pt'}",
                              "--max-new-tokens", "4"])
        self.assertEqual(code, 1)  # base 缺失，但 extra 成功
        self.assertIn("[custom]", out.getvalue())


if __name__ == "__main__":
    unittest.main()
