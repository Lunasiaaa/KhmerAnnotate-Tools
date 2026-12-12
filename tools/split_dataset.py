"""Split the curated dataset into train / dev / test by article and freeze it.

Every sentence id looks like ``<prefix>-<article>-<NNNN>``. The article id is
the sentence id without its last ``-NNNN`` part, and every sentence of an
article goes to the same split, so no article is in two splits.

Articles are shuffled with a fixed seed. Dev is filled first, then test, until
each has about ``--dev`` / ``--test`` of the sentences; the rest is train. If
the ORG or LOC share of the entities in dev or test differs from train by more
than ``--max-diff`` percentage points, the next seed is tried (seed + 1, ...).

With ``--split`` an existing ``split.json`` is reused instead (no shuffle, no
seed): every article must be in it. Use this for a fixed version such as v1.1,
so the label fixes do not move sentences between splits. ``--compare`` lists
the sentences whose labels differ from an earlier version folder.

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
    .venv\\Scripts\\python.exe tools/split_dataset.py data/curated --out data/v1.1 ^
        --split data/v1/split.json --version v1.1 --compare data/v1 ^
        --guideline v2.2 --source-note "data/curated/ after curation + follow-up + audit fixes"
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


def read_split(path: Path, sentences) -> dict[str, str]:
    """An existing split.json; it must name every article of ``sentences`` and nothing else."""
    split = json.loads(Path(path).read_text(encoding="utf-8"))
    articles = {article_of(s.sent_id) for s in sentences}
    missing, extra = sorted(articles - set(split)), sorted(set(split) - articles)
    bad = sorted(a for a, name in split.items() if name not in SPLITS)
    if missing or extra or bad:
        raise ValueError(f"{path} does not match the data: {len(missing)} articles missing (e.g. {missing[:3]}), "
                         f"{len(extra)} not in the data (e.g. {extra[:3]}), {len(bad)} with an unknown split")
    return split


def next_version(version: str) -> str:
    """``v1`` -> ``v1.1``, ``v1.1`` -> ``v1.2``."""
    head, dot, last = version.rpartition(".")
    return f"{head}.{int(last) + 1}" if dot and last.isdigit() else f"{version}.1"


def label_changes(parts: dict[str, list[Sentence]], earlier: Path) -> list[tuple[str, str, str, str]]:
    """(split, sent_id, spans only in the earlier version, spans only in this one), per changed sentence."""
    old = {s.sent_id: s for name in SPLITS
           for s in read_export(Path(earlier) / f"{name}.conll", allow_empty=True).sentences}
    out = []
    for name in SPLITS:
        for s in parts[name]:
            before = old.get(s.sent_id)
            a = {(x.start, x.end, x.label) for x in before.spans} if before else set()
            b = {(x.start, x.end, x.label) for x in s.spans}
            if before is None or a != b:
                show = lambda xs: "; ".join(f"[{' '.join(s.tokens[i:j])}] {lab} (words {i + 1}-{j})"
                                            for i, j, lab in sorted(xs)) or "-"
                out.append((name, s.sent_id, "(not in the earlier version)" if before is None else show(a - b),
                            show(b - a)))
    return out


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


def datacard(parts, seed, tried, max_diff, guideline, source_note, date, version="v1", split_file=None,
             changes=None, earlier=None) -> str:
    c = {name: counts(parts[name]) for name in SPLITS}
    total = counts([s for name in SPLITS for s in parts[name]])
    rows = [*((name, c[name]) for name in SPLITS), ("total", total)]
    lines = [
        f"# Khmer NER dataset {version}", "",
        f"- Date frozen: {date}",
        f"- Source: {source_note}",
        f"- Annotation guideline: {guideline}",
        "- Labels: PER, LOC, ORG (IOB2, one tag per word)",
        "- Split: 80/10/10 by article (article = sentence id without its last -NNNN part); "
        "no article is in two splits",
        *([f"- Split: reused from `{split_file}` (no reshuffle)"] if split_file else [
            f"- Seed: {seed}" + ("" if len(tried) == 1 else
                                  f" (seeds {tried[0][0]}-{tried[-2][0]} failed the balance check)"),
            f"- Balance check: ORG and LOC share of entities in dev and test within {max_diff:g} "
            "percentage points of train"]),
        f"- Frozen: never edit these files; any later fix becomes {next_version(version)}", "",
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
    if changes is not None:
        lines += ["", f"## Label changes vs {earlier}", "",
                  f"{len(changes)} sentences have different labels; words and sentences are unchanged.", ""]
        if changes:
            lines += ["| split | sent_id | before | after |", "|---|---|---|---|"]
            lines += [f"| {n} | {sid} | {a} | {b} |" for n, sid, a, b in changes]
    return "\n".join(lines) + "\n"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(paths, out: Path, *, seed=42, dev=0.1, test=0.1, max_diff=5.0, guideline, source_note,
           date=None, split_file=None, version="v1", compare=None) -> dict:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already has files: a frozen version is never overwritten")
    sentences = load(paths)
    if split_file:
        used, split, tried = None, read_split(split_file, sentences), []
    else:
        used, split, tried = choose(sentences, seed, dev, test, max_diff)
    parts = by_split(sentences, split)
    changes = label_changes(parts, compare) if compare else None
    bad = leaks(parts)
    if bad:
        raise AssertionError(f"articles in two splits: {bad}")
    out.mkdir(parents=True, exist_ok=True)
    for name in SPLITS:
        write_conll(parts[name], out / f"{name}.conll")
    (out / "split.json").write_text(json.dumps(dict(sorted(split.items())), indent=1) + "\n",
                                     encoding="utf-8", newline="\n")
    date = date or dt.date.today().isoformat()
    card = datacard(parts, used, tried, max_diff, guideline, source_note, date, version,
                    Path(split_file).as_posix() if split_file else None, changes,
                    Path(compare).as_posix() if compare else None)
    (out / "DATACARD.md").write_text(card, encoding="utf-8", newline="\n")
    files = [f"{n}.conll" for n in SPLITS] + ["split.json", "DATACARD.md"]
    (out / "SHA256SUMS").write_text("".join(f"{sha256(out / f)}  {f}\n" for f in files), encoding="utf-8",
                                    newline="\n")
    return {"seed": used, "tried": tried, "counts": {n: counts(parts[n]) for n in SPLITS},
            "gaps": share_gaps(parts), "changes": changes}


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
    parser.add_argument("--split", type=Path, help="reuse this split.json (no shuffle; --seed is not used)")
    parser.add_argument("--version", default="v1", help="version name for the data card (default v1)")
    parser.add_argument("--compare", type=Path, help="earlier version folder: list sentences whose labels differ")
    args = parser.parse_args(argv)
    result = freeze(args.paths, args.out, seed=args.seed, dev=args.dev, test=args.test,
                    max_diff=args.max_diff, guideline=args.guideline, source_note=args.source_note,
                    date=args.date, split_file=args.split, version=args.version, compare=args.compare)
    if args.split:
        print(f"split reused from {args.split}")
    else:
        if result["seed"] != args.seed:
            print("seeds tried (seed, largest gap):", ", ".join(f"{s} {g:.1f}" for s, g in result["tried"]))
        print(f"seed {result['seed']}")
    for name, c in result["counts"].items():
        shares = " ".join(f"{l} {c['share'][l]:.1f}%" for l in LABELS)
        print(f"  {name:5} {c['articles']:4} articles {c['sentences']:5} sentences {c['tokens']:6} tokens "
              f"{c['entities']:5} entities  {shares}")
    print("  largest ORG/LOC gap from train: " + ", ".join(f"{k} {v:.1f}" for k, v in result["gaps"].items()))
    if result["changes"] is not None:
        print(f"  sentences with label changes vs {args.compare}: {len(result['changes'])}")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
