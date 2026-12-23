import json
import tempfile
import unittest
from pathlib import Path

from scripts.filter_sft import filter_sft


class TestFilterSFT(unittest.TestCase):
    def test_filters_and_samples_short_single_turn(self):
        rows = [
            {"conversations": [{"role": "user", "content": "1+1"}, {"role": "assistant", "content": "2"}]},
            {"conversations": [{"role": "user", "content": "长"}, {"role": "assistant", "content": "答" * 200}]},
            {"conversations": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}, {"role": "user", "content": "again"}]},
            {"conversations": [{"role": "user", "content": "tool"}, {"role": "assistant", "content": "call"}]},
            {"text": "not sft"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "raw.jsonl"
            output = Path(directory) / "filtered.jsonl"
            source.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
            stats = filter_sft(source, output, limit=1, seed=0)
            self.assertEqual(stats["raw"], 5)
            self.assertEqual(stats["eligible"], 1)
            self.assertEqual(stats["sampled"], 1)
            self.assertEqual(stats["too_long"], 1)
            self.assertEqual(stats["not_single_turn"], 1)
            self.assertEqual(stats["think_or_tool"], 1)
            self.assertEqual(stats["invalid_json"], 1)
            self.assertEqual(len(output.read_text(encoding="utf-8").splitlines()), 1)
