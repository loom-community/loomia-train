"""骨架冒烟测试：包可导入、tiny 数据格式合法且满足字节长度约束。

训练代码落地后，本文件由 DESIGN.md 第 8 节的验收门测试逐步替代/扩充。
"""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CTX_BYTES = 256  # loomia 默认上下文（bytes）


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class TestSkeleton(unittest.TestCase):
    def test_package_importable(self):
        import loomia_train

        self.assertTrue(loomia_train.__version__)

    def test_tiny_pretrain_format(self):
        rows = load_jsonl(ROOT / "data" / "tiny" / "pretrain.jsonl")
        self.assertGreaterEqual(len(rows), 1)
        for row in rows:
            self.assertIsInstance(row["text"], str)
            self.assertTrue(row["text"].strip())

    def test_tiny_sft_format_and_byte_budget(self):
        rows = load_jsonl(ROOT / "data" / "tiny" / "sft.jsonl")
        self.assertGreaterEqual(len(rows), 1)
        for row in rows:
            conv = row["conversations"]
            self.assertEqual([m["role"] for m in conv], ["user", "assistant"])
            # SFT 模板：问：{q}\n答：{a}\n，拼完须装进上下文
            text = f"问：{conv[0]['content']}\n答：{conv[1]['content']}\n"
            self.assertLessEqual(len(text.encode("utf-8")), CTX_BYTES)


if __name__ == "__main__":
    unittest.main()
