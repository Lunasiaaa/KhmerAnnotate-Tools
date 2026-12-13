"""Tests for tools/txt_to_jsonl.py (made-up text only)."""
import json
import tempfile
import unittest
from pathlib import Path

from tools import txt_to_jsonl


class TxtToJsonlTests(unittest.TestCase):
    def test_lines_become_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "demo.txt"
            # BOM, blank lines and surrounding spaces are dropped; Khmer is kept as is.
            source.write_text("\ufeff  Alice went home.  \n\n\u1780\u1781 \u1782\u17d4\n", encoding="utf-8")
            target, count = txt_to_jsonl.convert(source)
            self.assertEqual(target, Path(tmp) / "demo.jsonl")
            self.assertEqual(count, 2)
            rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(rows, [
                {"id": "demo-0001", "text": "Alice went home."},
                {"id": "demo-0002", "text": "\u1780\u1781 \u1782\u17d4"},
            ])

    def test_jsonl_input_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "demo.jsonl"
            source.write_text("x\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                txt_to_jsonl.convert(source)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "s.txt"
            source.write_text("one\ntwo\n", encoding="utf-8")
            self.assertEqual(txt_to_jsonl.main([str(source)]), 0)
            self.assertEqual(len((Path(tmp) / "s.jsonl").read_text(encoding="utf-8").splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
