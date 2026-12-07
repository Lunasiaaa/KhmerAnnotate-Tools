"""Flag likely guideline violations in annotated exports (CSV report).

Follows guideline v2.1 (guidelines/annotation_guideline_v2.md). Word lists are
in checker/label_rules.toml (editable). Every row is an "error" unless marked
"review":

    title              PER span starts with a title or honorific (4.1)
    location_type      LOC span starts with a location type word such as khaet
                       (province), except listed exceptions such as Tonle Sap
                       and the United States (4.2)
    org_type           the word just before an ORG span is an organization type
                       word such as krasuong (ministry), which belongs inside
                       (4.3). Before a Latin-script name it is only "review",
                       because 4.7 lets a description stay outside the span.
    punctuation        span starts or ends with a quote or punctuation mark (3.2)
    never_label        the span is only a never-label word such as a pronoun,
                       "company" or "government" on its own (6)
    fixed_label        a name with a fixed label got another one, e.g. VOA or
                       the Khmer Rouge not labelled ORG (5.3)
    unlabelled_repeat  a labelled string also appears unlabelled in the same
                       sentence: every mention is labelled (3.1)
    inconsistent       the same string has different labels across the files.
                       The same name gets the same label everywhere (2, 5.1).

Not counted by unlabelled_repeat and inconsistent (allowed by 5.1): a name
inside a longer span (for example a country inside an ORG name, 4.8 and 3.4),
and a name right after a currency, language or nationality word (5.1).

Words are normalised like the cleaner does (typing order, subscript da/ta)
before comparing, so different ways of typing the same word still match.
A token that starts with a title or type word glued to more text (e.g. the
title lok written together with a name) is flagged too.

Examples (run from the repository root):

    python checker/label_checker.py exports/ann1/main_01.tsv
    python checker/label_checker.py exports/ann1 exports/ann2 --out reports/label_check.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import tomllib
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checker.ner_io import ExportError, FORMATS, Document, attach_source, export_files, read_export  # noqa: E402
from cleaner.clean_text import normalise_khmer  # noqa: E402

CONFIG = Path(__file__).resolve().parent / "label_rules.toml"
WORD_LISTS = ("titles", "location_type_words", "location_exceptions", "org_type_words", "edge_punctuation",
              "never_label", "no_label_before")
KEYS = ("labels",) + WORD_LISTS + ("fixed_labels",)
_MARK_RE = re.compile("[ា-៓៝]")  # continues the same syllable
_KHMER_RE = re.compile("[ក-៿᧠-᧿]")
_LATIN_RE = re.compile("[A-Za-z]")
CHECKS = ("title", "location_type", "org_type", "punctuation", "never_label", "fixed_label",
          "unlabelled_repeat", "inconsistent")
ERROR, REVIEW = "error", "review"
FIELDS = ["check", "severity", "file", "sent_id", "label", "span", "detail", "sentence"]


def norm(text: str) -> str:
    return normalise_khmer(unicodedata.normalize("NFC", text))


def key_of(text: str) -> str:
    """Comparison key: normalised, without spaces, a final full stop dropped, Latin case ignored."""
    return norm(text).replace(" ", "").rstrip(".").casefold()


def load_rules(path: Path = CONFIG) -> dict:
    with path.open("rb") as stream:
        rules = tomllib.load(stream)
    missing = [k for k in KEYS if k not in rules]
    if missing:
        raise SystemExit(f"{path}: missing keys: {', '.join(missing)}")
    for key in WORD_LISTS:
        rules[key] = [norm(w) for w in rules[key]]
    rules["labels"] = list(rules["labels"])
    rules["never_label_keys"] = {key_of(w) for w in rules["never_label"]}
    rules["fixed_label_keys"] = {key_of(w): label for label, words in rules["fixed_labels"].items() for w in words}
    return rules


def starts_with_word(token: str, words: list[str]) -> str | None:
    """The word that the token is, or starts with (glued to more text)."""
    t = norm(token)
    for w in sorted(words, key=len, reverse=True):
        if t == w or (t.startswith(w) and not _MARK_RE.match(t[len(w)])):
            return w
    return None


def is_latin(text: str) -> bool:
    """Latin-script name: has Latin letters and no Khmer letters."""
    return bool(_LATIN_RE.search(text)) and not _KHMER_RE.search(text)


def after_no_label_word(tokens: list[str], start: int, rules: dict) -> bool:
    """The word just before position start is a currency/language/nationality word (5.1)."""
    return start > 0 and norm(tokens[start - 1]) in rules["no_label_before"]


def check_documents(docs: list[Document], rules: dict) -> list[dict]:
    rows = []
    by_string: dict[str, Counter] = defaultdict(Counter)
    examples: dict[str, list[str]] = defaultdict(list)
    first_text: dict[str, str] = {}
    for doc in docs:
        for sentence in doc.sentences:
            tokens = sentence.tokens
            sid = sentence.sent_id or f"{doc.name}#{sentence.index + 1}"
            spans = sentence.spans
            covered = {i for span in spans for i in range(span.start, span.end)}
            normed = [norm(t) for t in tokens]

            def add(check, span, detail, severity=ERROR):
                rows.append({"check": check, "severity": severity, "file": doc.name, "sent_id": sid,
                             "label": span.label, "span": span.text(tokens), "detail": detail,
                             "sentence": sentence.display_text()})

            repeats_seen = set()
            for span in spans:
                first, last = tokens[span.start], tokens[span.end - 1]
                text = span.text(tokens)
                key = key_of(text)
                if span.label == "PER":
                    word = starts_with_word(first, rules["titles"])
                    if word:
                        add("title", span, f"PER span starts with the title {word}")
                if span.label == "LOC":
                    word = starts_with_word(first, rules["location_type_words"])
                    joined = norm("".join(tokens[span.start:span.end]))
                    if word and not any(joined.startswith(e) for e in rules["location_exceptions"]):
                        add("location_type", span, f"LOC span starts with the type word {word}")
                if span.label == "ORG" and span.start > 0:
                    before = normed[span.start - 1]
                    if before in rules["org_type_words"]:
                        if is_latin(text):
                            add("org_type", span, f"review (4.7): type word {before} is just before a Latin-script "
                                "ORG name; inside if it is part of the real name, outside if it only describes it",
                                REVIEW)
                        else:
                            add("org_type", span, f"type word {before} is just before the ORG span; it belongs inside")
                edge = [c for c in (first[:1], last[-1:]) if c in rules["edge_punctuation"]]
                if edge:
                    add("punctuation", span, "span starts or ends with " + " ".join(dict.fromkeys(edge)))
                if key in rules["never_label_keys"]:
                    add("never_label", span, "span is only a never-label word (6)")
                fixed = rules["fixed_label_keys"].get(key)
                if fixed and fixed != span.label:
                    add("fixed_label", span, f"always {fixed} (5.3), labelled {span.label}")
                # 3.1: the same words elsewhere in the sentence, outside every span
                size = span.end - span.start
                target = normed[span.start:span.end]
                if key not in repeats_seen:
                    for i in range(len(tokens) - size + 1):
                        if normed[i:i + size] == target and not covered & set(range(i, i + size)) \
                                and not after_no_label_word(tokens, i, rules):
                            add("unlabelled_repeat", span, f"also appears unlabelled at word {i + 1} (3.1)")
                            repeats_seen.add(key)
                            break
                if not after_no_label_word(tokens, span.start, rules):
                    by_string[key][span.label] += 1
                    if len(examples[key]) < 5:
                        examples[key].append(f"{sid}:{span.label}")
                    first_text.setdefault(key, text)
    for key, labels in sorted(by_string.items()):
        if len(labels) > 1:
            counts = ", ".join(f"{lab} x{n}" for lab, n in labels.most_common())
            rows.append({"check": "inconsistent", "severity": ERROR, "file": "", "sent_id": "",
                         "label": "/".join(sorted(labels)), "span": first_text[key],
                         "detail": f"same name, different labels (2, 5.1): {counts}; e.g. {', '.join(examples[key])}",
                         "sentence": ""})
    return rows


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # show Khmer as code points instead of crashing
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path, help="export files or folders")
    parser.add_argument("--config", type=Path, default=CONFIG, help="word lists (default checker/label_rules.toml)")
    parser.add_argument("--format", default="auto", choices=("auto",) + FORMATS)
    parser.add_argument("--source", type=Path, help="source .conllu file or folder (gives sentence ids)")
    parser.add_argument("--out", type=Path, default=Path("reports/label_check.csv"))
    parser.add_argument("--allow-empty", action="store_true")
    args = parser.parse_args(argv)

    rules = load_rules(args.config)
    try:
        docs = [read_export(p, args.format, allow_empty=args.allow_empty) for p in export_files(args.paths)]
    except ExportError as error:
        print("ERROR: " + str(error).encode("ascii", "backslashreplace").decode(), file=sys.stderr)
        return 2
    for doc in docs:
        note = attach_source(doc, args.source)
        if note:
            print("note: " + note)
    rows = check_documents(docs, rules)
    counts = Counter((r["check"], r["severity"]) for r in rows)
    spans = sum(len(s.spans) for d in docs for s in d.sentences)
    print(f"{len(docs)} file(s), {sum(len(d.sentences) for d in docs)} sentences, {spans} spans")
    print(f"  {'check':18} {'error':>5} {'review':>6}")
    for check in CHECKS:
        print(f"  {check:18} {counts[(check, ERROR)]:>5} {counts[(check, REVIEW)]:>6}")
    errors = sum(n for (_, sev), n in counts.items() if sev == ERROR)
    print(f"  {'total':18} {errors:>5} {len(rows) - errors:>6}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
