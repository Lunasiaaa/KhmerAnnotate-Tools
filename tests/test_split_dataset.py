"""Tests for tools/split_dataset.py (made-up sentences only)."""
import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path

from baseline.data import read_conll
from checker.ner_io import read_export
from tools import split_dataset as sd

NAMES = (("Alice", "PER"), ("Paris", "LOC"), ("Acme", "ORG"), ("Bob", "PER"), ("Oslo", "LOC"), ("Globex", "ORG"))


def make_corpus(folder: Path, articles=60, files=3, seed=0) -> int:
    """Write CoNLL-U files with NER= in MISC; 3-5 sentences per article. Returns the sentence count."""
    rng = random.Random(seed)
    total = 0
    blocks = {f: [] for f in range(files)}
    for a in range(articles):
        for n in range(1, rng.randint(3, 5) + 1):
            name, label = rng.choice(NAMES)
            words = [("the", "O"), (name, f"B-{label}"), ("said", "O"), ("hello", "O"), (".", "O")]
            if rng.random() < 0.3:
                words.insert(2, ("Group", f"I-{label}"))
            lines = [f"# sent_id = test_v1-{1000 + a}-{n:04d}", "# text = " + " ".join(w for w, _ in words)]
            lines += [f"{i}\t{w}\t_\t_\t_\t_\t_\t_\t_\tNER={t}" for i, (w, t) in enumerate(words, 1)]
            blocks[a % files].append("\n".join(lines) + "\n")
            total += 1
    for f, sents in blocks.items():
        (folder / f"part_{f:02d}.conllu").write_text("\n".join(sents) + "\n", encoding="utf-8")
    return total


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.src = self.root / "curated"
        self.src.mkdir()
        self.total = make_corpus(self.src)

    def tearDown(self):
        self.tmp.cleanup()

    def freeze(self, **kw):
        kw.setdefault("max_diff", 100.0)
        return sd.freeze([self.src], self.root / "v1", guideline="v9", source_note="made-up", date="2000-01-01",
                         **kw)

    def test_article_of(self):
        self.assertEqual(sd.article_of("voa_x-123-0004"), "voa_x-123")
        with self.assertRaises(ValueError):
            sd.article_of("no-number-part")

    def test_articles_stay_together_and_sizes_near_target(self):
        sentences = sd.load([self.src])
        split = sd.assign(sentences, 42)
        parts = sd.by_split(sentences, split)
        self.assertEqual(sd.leaks(parts), [])
        self.assertEqual(sum(len(p) for p in parts.values()), self.total)
        for name in ("dev", "test"):
            self.assertGreaterEqual(len(parts[name]), 0.1 * self.total)
            self.assertLess(len(parts[name]), 0.1 * self.total + 5)

    def test_same_seed_same_split(self):
        sentences = sd.load([self.src])
        self.assertEqual(sd.assign(sentences, 7), sd.assign(sentences, 7))

    def test_balance_check_moves_to_next_seed(self):
        sentences = sd.load([self.src])
        gaps = [max(sd.share_gaps(sd.by_split(sentences, sd.assign(sentences, s))).values()) for s in range(42, 52)]
        limit = min(gaps) + 1e-9
        seed, _, tried = sd.choose(sentences, 42, 0.1, 0.1, limit)
        self.assertEqual(seed, 42 + gaps.index(min(gaps)))
        self.assertEqual([s for s, _ in tried], list(range(42, seed + 1)))
        with self.assertRaises(ValueError):
            sd.choose(sentences, 42, 0.1, 0.1, -1.0, tries=3)

    def test_written_files_read_back(self):
        result = self.freeze()
        out = self.root / "v1"
        split = json.loads((out / "split.json").read_text(encoding="utf-8"))
        original = {s.sent_id: s for s in sd.load([self.src])}
        seen = 0
        for name in sd.SPLITS:
            baseline = read_conll(out / f"{name}.conll")
            checker = read_export(out / f"{name}.conll", allow_empty=True).sentences
            self.assertEqual(len(baseline), result["counts"][name]["sentences"])
            for b, c in zip(baseline, checker):
                src = original[c.sent_id]
                self.assertEqual((b.sent_id, b.tokens, b.tags), (c.sent_id, src.tokens, src.tags))
                self.assertEqual(b.doc_id, sd.article_of(c.sent_id))
                self.assertEqual(split[b.doc_id], name)
                seen += 1
        self.assertEqual(seen, self.total)

    def test_checksums_and_datacard(self):
        self.freeze()
        out = self.root / "v1"
        for name in ("train.conll", "dev.conll", "test.conll", "split.json", "DATACARD.md", "SHA256SUMS"):
            self.assertNotIn(b"\r", (out / name).read_bytes(), name)  # sha256sum -c needs plain \n
        sums = (out / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(sums), 5)
        for line in sums:
            digest, name = line.split("  ")
            self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), digest)
        card = (out / "DATACARD.md").read_text(encoding="utf-8")
        self.assertIn("guideline: v9", card)
        self.assertIn(f"| {self.total} |", card)

    def test_next_version(self):
        self.assertEqual(sd.next_version("v1"), "v1.1")
        self.assertEqual(sd.next_version("v1.1"), "v1.2")

    def test_reuse_split_for_a_fixed_version(self):
        self.freeze()
        v1 = self.root / "v1"
        # a label fix in the source: the first sentence with a LOC name becomes PER
        part = self.src / "part_00.conllu"
        blocks = part.read_text(encoding="utf-8").split("\n\n")
        k = next(i for i, b in enumerate(blocks) if "-LOC" in b)
        fixed_id = blocks[k].splitlines()[0].removeprefix("# sent_id = ")
        blocks[k] = blocks[k].replace("-LOC", "-PER")
        part.write_text("\n\n".join(blocks), encoding="utf-8")

        result = sd.freeze([self.src], self.root / "v1.1", guideline="v9", source_note="made-up", date="2000-01-02",
                           split_file=v1 / "split.json", version="v1.1", compare=v1, seed=999)
        out = self.root / "v1.1"
        self.assertEqual((out / "split.json").read_bytes(), (v1 / "split.json").read_bytes())
        for name in sd.SPLITS:
            old = [s.sent_id for s in read_conll(v1 / f"{name}.conll")]
            self.assertEqual([s.sent_id for s in read_conll(out / f"{name}.conll")], old)
        self.assertEqual([c[1] for c in result["changes"]], [fixed_id])
        card = (out / "DATACARD.md").read_text(encoding="utf-8")
        for text in ("dataset v1.1", "reused from", "becomes v1.2", "1 sentences have different labels", fixed_id):
            self.assertIn(text, card)
        self.assertNotIn("Seed:", card)

    def test_split_file_must_match_the_data(self):
        self.freeze()
        split = json.loads((self.root / "v1" / "split.json").read_text(encoding="utf-8"))
        split.pop(sorted(split)[0])
        bad = self.root / "bad_split.json"
        bad.write_text(json.dumps(split), encoding="utf-8")
        with self.assertRaises(ValueError):
            sd.freeze([self.src], self.root / "v2", guideline="v9", source_note="made-up", split_file=bad)
        self.assertFalse((self.root / "v2").exists())

    def test_never_overwrites(self):
        self.freeze()
        with self.assertRaises(FileExistsError):
            self.freeze()


if __name__ == "__main__":
    unittest.main()
