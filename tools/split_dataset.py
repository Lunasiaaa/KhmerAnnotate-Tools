"""Split the curated dataset into train / dev / test by article and freeze it.

Every sentence id looks like ``<prefix>-<article>-<NNNN>``. The article id is
the sentence id without its last ``-NNNN`` part, and every sentence of an
article goes to the same split, so no article is in two splits.

Articles are shuffled with a fixed seed. Dev is filled first, then test, until
each has about ``--dev`` / ``--test`` of the sentences; the rest is train. If
the ORG or LOC share of the entities in dev or test differs from train by more
than ``--max-diff`` percentage points, the next seed is tried (seed + 1, ...).

Output folder (it must not exist yet; a frozen version is never overwritten):

    train.conll, dev.conll, test.conll   token<TAB>IOB2 tag, one sentence per
                                         block, with "# doc_id" / "# sent_id"
                                         lines (read by baseline/data.py and
                                         checker/ner_io.py)
    split.json                           article id -> "train" / "dev" / "test"
    DATACARD.md                          counts per split and per label
    SHA256SUMS                           checksums of the files above

Usage:
    .venv\\Scripts\\python.exe tools/split_dataset.py data/curated --out data/v1 ^
        --guideline v2.2 --source-note "data/curated/ after curation + follow-up"
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checker.ner_io import Sentence, export_files, read_export  # noqa: E402

SPLITS = ("train", "dev", "test")
LABELS = ("PER", "LOC", "ORG")
BALANCED = ("ORG", "LOC")
_LAST_PART = re.compile(r"-\d+$")


def article_of(sent_id: str) -> str:
    """``voa-123-0004`` -> ``voa-123``."""
    if not sent_id or not _LAST_PART.search(sent_id):
        raise ValueError(f"sentence id has no -NNNN part: {sent_id!r}")
    return _LAST_PART.sub("", sent_id)


def load(paths) -> list[Sentence]:
    """All sentences, in file order then sentence order."""
    sentences = []
    for path in export_files([Path(p) for p in paths]):
        sentences.extend(read_export(path, allow_empty=True).sentences)
    ids = [s.sent_id for s in sentences]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate sentence ids")
    return sentences


def assign(sentences, seed: int, dev: float = 0.1, test: float = 0.1) -> dict[str, str]:
    """Article id -> split. Dev then test are filled to their target; the rest is train."""
    sizes = Counter(article_of(s.sent_id) for s in sentences)
    articles = sorted(sizes)
    random.Random(seed).shuffle(articles)
    target = {"dev": dev * len(sentences), "test": test * len(sentences)}
    count = Counter()
    split = {}
    for article in articles:
        name = next((n for n in ("dev", "test") if count[n] < target[n]), "train")
        split[article] = name
        count[name] += sizes[article]
    return split


def by_split(sentences, split: dict[str, str]) -> dict[str, list[Sentence]]:
    out = {name: [] for name in SPLITS}
    for s in sentences:
        out[split[article_of(s.sent_id)]].append(s)
    return out


def counts(sentences) -> dict:
    labels = Counter(span.label for s in sentences for span in s.spans)
    total = sum(labels.values())
    return {
        "articles": len({article_of(s.sent_id) for s in sentences}),
        "sentences": len(sentences),
        "tokens": sum(len(s.tokens) for s in sentences),
        "entities": total,
        "labels": {label: labels[label] for label in LABELS},
        "share": {label: (100 * labels[label] / total if total else 0.0) for label in LABELS},
    }


def share_gaps(parts: dict[str, list[Sentence]]) -> dict[str, float]:
    """Percentage-point gap from train, for ORG and LOC in dev and test."""
    c = {name: counts(parts[name]) for name in SPLITS}
    return {f"{name} {label}": abs(c[name]["share"][label] - c["train"]["share"][label])
            for name in ("dev", "test") for label in BALANCED}


def choose(sentences, seed: int, dev: float, test: float, max_diff: float, tries: int = 1000):
    """First seed from ``seed`` whose split passes the balance check: (seed, split, tried seeds)."""
    tried = []
    for candidate in range(seed, seed + tries):
        split = assign(sentences, candidate, dev, test)
        gaps = share_gaps(by_split(sentences, split))
        tried.append((candidate, max(gaps.values())))
        if max(gaps.values()) <= max_diff:
            return candidate, split, tried
    raise ValueError(f"no seed in {seed}..{seed + tries - 1} keeps the ORG/LOC share within {max_diff} points")


def leaks(parts: dict[str, list[Sentence]]) -> list[str]:
    """Articles found in more than one split (must be empty)."""
    seen = Counter()
    for name in SPLITS:
        for article in {article_of(s.sent_id) for s in parts[name]}:
            seen[article] += 1
    return sorted(a for a, n in seen.items() if n > 1)


def write_conll(sentences, path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for s in sentences:
            out.write(f"# doc_id = {article_of(s.sent_id)}\n# sent_id = {s.sent_id}\n")
            for token, tag in zip(s.tokens, s.tags):
                out.write(f"{token}\t{tag}\n")
            out.write("\n")


def datacard(parts, seed, tried, max_diff, guideline, source_note, date) -> str:
    c = {name: counts(parts[name]) for name in SPLITS}
    total = counts([s for name in SPLITS for s in parts[name]])
    rows = [*((name, c[name]) for name in SPLITS), ("total", total)]
    lines = [
        "# Khmer NER dataset v1", "",
        f"- Date frozen: {date}",
        f"- Source: {source_note}",
        f"- Annotation guideline: {guideline}",
        "- Labels: PER, LOC, ORG (IOB2, one tag per word)",
        "- Split: 80/10/10 by article (article = sentence id without its last -NNNN part); "
        "no article is in two splits",
        f"- Seed: {seed}" + ("" if len(tried) == 1 else
                              f" (seeds {tried[0][0]}-{tried[-2][0]} failed the balance check)"),
        f"- Balance check: ORG and LOC share of entities in dev and test within {max_diff:g} "
        "percentage points of train",
        "- Frozen: never edit these files; any later fix becomes v1.1", "",
        "## Files", "",
        "- `train.conll`, `dev.conll`, `test.conll`: one word per line, `word<TAB>tag`, a blank line "
        "after each sentence; each sentence starts with `# doc_id = <article>` and `# sent_id = <id>`",
        "- `split.json`: article id -> split",
        "- `SHA256SUMS`: checksums (check with `sha256sum -c SHA256SUMS`)", "",
        "## Sizes", "",
        "| split | articles | sentences | tokens | entities |", "|---|---:|---:|---:|---:|",
        *(f"| {n} | {x['articles']} | {x['sentences']} | {x['tokens']} | {x['entities']} |" for n, x in rows),
        "", "## Entities per label", "",
        "| split | PER | LOC | ORG | PER % | LOC % | ORG % |", "|---|---:|---:|---:|---:|---:|---:|",
        *(f"| {n} | " + " | ".join(str(x["labels"][l]) for l in LABELS) + " | "
          + " | ".join(f"{x['share'][l]:.1f}" for l in LABELS) + " |" for n, x in rows),
    ]
    return "\n".join(lines) + "\n"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(paths, out: Path, *, seed=42, dev=0.1, test=0.1, max_diff=5.0, guideline, source_note,
           date=None) -> dict:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already has files: a frozen version is never overwritten")
    sentences = load(paths)
    used, split, tried = choose(sentences, seed, dev, test, max_diff)
    parts = by_split(sentences, split)
    bad = leaks(parts)
    if bad:
        raise AssertionError(f"articles in two splits: {bad}")
    out.mkdir(parents=True, exist_ok=True)
    for name in SPLITS:
        write_conll(parts[name], out / f"{name}.conll")
    (out / "split.json").write_text(json.dumps(dict(sorted(split.items())), indent=1) + "\n",
                                     encoding="utf-8", newline="\n")
    date = date or dt.date.today().isoformat()
    (out / "DATACARD.md").write_text(datacard(parts, used, tried, max_diff, guideline, source_note, date),
                                     encoding="utf-8", newline="\n")
    files = [f"{n}.conll" for n in SPLITS] + ["split.json", "DATACARD.md"]
    (out / "SHA256SUMS").write_text("".join(f"{sha256(out / f)}  {f}\n" for f in files), encoding="utf-8",
                                    newline="\n")
    return {"seed": used, "tried": tried, "counts": {n: counts(parts[n]) for n in SPLITS},
            "gaps": share_gaps(parts)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path, help="curated files or folders (.conllu with NER=)")
    parser.add_argument("--out", type=Path, required=True, help="new folder, e.g. data/v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.1)
    parser.add_argument("--max-diff", type=float, default=5.0, help="max ORG/LOC share gap in points")
    parser.add_argument("--guideline", required=True, help="guideline version for the data card")
    parser.add_argument("--source-note", required=True, help="where the data comes from, for the data card")
    parser.add_argument("--date", help="date for the data card (default today)")
    args = parser.parse_args(argv)
    result = freeze(args.paths, args.out, seed=args.seed, dev=args.dev, test=args.test,
                    max_diff=args.max_diff, guideline=args.guideline, source_note=args.source_note,
                    date=args.date)
    if result["seed"] != args.seed:
        print("seeds tried (seed, largest gap):", ", ".join(f"{s} {g:.1f}" for s, g in result["tried"]))
    print(f"seed {result['seed']}")
    for name, c in result["counts"].items():
        shares = " ".join(f"{l} {c['share'][l]:.1f}%" for l in LABELS)
        print(f"  {name:5} {c['articles']:4} articles {c['sentences']:5} sentences {c['tokens']:6} tokens "
              f"{c['entities']:5} entities  {shares}")
    print("  largest ORG/LOC gap from train: " + ", ".join(f"{k} {v:.1f}" for k, v in result["gaps"].items()))
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
