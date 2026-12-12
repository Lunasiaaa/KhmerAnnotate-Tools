"""Apply the curation workbook to the official annotations: curated dataset v1.

Reads the official version of every main file from an INCEpTION project export
(WebAnno TSV 3, annotation/<document>/<user>.tsv), builds one gold version of
the double-labelled files, applies the decisions in the curation workbook and
writes:

    <out>/main_XX.conllu                  curated files: the source CoNLL-U with
                                          NER=<IOB2 tag> in MISC (every checker
                                          tool reads this)
    <reports>/curation_changes.csv        one row per span change
    <reports>/curation_not_applied.csv    decisions that could not be applied
    <reports>/curation_summary.md         counts, checker before/after,
                                          validation, statistics
    <reports>/curation_label_check_before.csv and ..._after.csv

How decisions are applied
-------------------------
Tabs are applied in this order: Disagreements -> Checker errors -> Type words
+ facilities -> ORG multi-variant -> ORG never labelled -> Missed by string.
"Sample check" and "Checker spot-check" are information only.

1. Gold for the double files = the spans both annotators agree on, plus the
   "final" column of the Disagreements tabs.
2. Row-level rows (they give file + sent_id) change only that sentence. The
   spans they decide are locked: a later tab that would change a locked span
   is not applied and is logged as a conflict.
3. String-level rows (Missed by string, ORG multi-variant, ORG never labelled,
   and the "inconsistent" rows of Checker errors) apply to every occurrence in
   the listed files. Longer strings go first. An occurrence right after a
   currency/language/nationality word (5.1) or inside a longer span is skipped.
   "skip", "no span", "(none)" and "N" add nothing and remove the label where
   it already exists, unless the row says otherwise.
4. Spans never overlap: a new span replaces the spans it overlaps (logged).
5. A decision whose text cannot be found as whole tokens, or that is
   ambiguous, is not applied: it goes to curation_not_applied.csv.

Example (run from the repository root):

    python tools/apply_curation.py \\
        --export data/exports/khmerannotate_inception_export_2026-12-12 \\
        --workbook data/curation/curation_workbook.xlsx \\
        --source data/samples/inception --out data/curated --reports reports
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checker.dataset_stats import stats  # noqa: E402
from checker.iob import LABELS, iob2_problems  # noqa: E402
from checker.label_checker import check_documents, key_of, load_rules, norm  # noqa: E402
from checker.ner_io import Document, Sentence, read_export, read_source  # noqa: E402
from checker.validate_export import validate  # noqa: E402

# Official owners (the hand-made split; see CLAUDE.md). Files 37-40 have two.
OFFICIAL = {}
for _name, _files in [("Thearith", [*range(1, 7), 37, 40]), ("Darren", [*range(7, 13), 38, 39]),
                      ("Rathana", [*range(13, 19), 39]), ("Sivming", [*range(19, 25), 38]),
                      ("Sousdey", [*range(25, 31), 40]), ("Meas", [*range(31, 37), 37])]:
    for _i in _files:
        OFFICIAL.setdefault(f"main_{_i:02d}", []).append(_name)

TAB_DIS = ("Disagreements 38", "Disagreements 37-39-40")
TAB_CHECK, TAB_TYPE = "Checker errors", "Type words + facilities"
TAB_MULTI, TAB_NEVER, TAB_MISSED = "ORG multi-variant", "ORG never labelled", "Missed by string"
TAB_ORDER = (*TAB_DIS, TAB_CHECK, TAB_TYPE, TAB_MULTI, TAB_NEVER, TAB_MISSED)
INFO_TABS = ("Sample check", "Checker spot-check")

LABEL = r"(PER|LOC|ORG)"
BRACKET_RE = re.compile(r"\[([^\[\]]+)\]\s*" + LABEL + "?")
NOOP_RE = re.compile(r"^(ok|ignore|keep|leave|no change)\b", re.I)
SID_RE = re.compile(r"voa_khmer_v1-\d+-\d+")
NO_SPAN_NOTE = "disagreement resolved as no span (the span stays out of gold)"


class ParseError(ValueError):
    """The decision text is not one of the forms this script understands."""


# ---------------------------------------------------------------- workbook

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
       "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def _col(ref: str) -> int:
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n


def read_xlsx(path: Path) -> dict[str, list[dict]]:
    """Every sheet as a list of row dicts (header -> value) with "_row" = the
    Excel row number. Standard library only."""
    m = "{%s}" % _NS["m"]
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", _NS):
                shared.append("".join(t.text or "" for t in si.iter(m + "t")))
        rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
        out = {}
        for sheet in ET.fromstring(z.read("xl/workbook.xml")).find("m:sheets", _NS):
            target = rels[sheet.get("{%s}id" % _NS["r"])].lstrip("/")
            target = target if target.startswith("xl/") else "xl/" + target
            rows = []
            for row in ET.fromstring(z.read(target)).iter(m + "row"):
                cells = {}
                for c in row.findall("m:c", _NS):
                    kind, v = c.get("t"), c.find("m:v", _NS)
                    if kind == "inlineStr":
                        value = "".join(t.text or "" for t in c.iter(m + "t"))
                    elif v is None:
                        value = None
                    elif kind == "s":
                        value = shared[int(v.text)]
                    elif kind in ("str", "e"):
                        value = v.text
                    elif kind == "b":
                        value = v.text == "1"
                    else:
                        number = float(v.text)
                        value = int(number) if number.is_integer() else number
                    cells[_col(c.get("r"))] = value
                rows.append((int(row.get("r")), cells))
            if not rows:
                out[sheet.get("name")] = []
                continue
            header = rows[0][1]
            out[sheet.get("name")] = [
                {"_row": number, **{header[k]: cells.get(k) for k in header}} for number, cells in rows[1:]]
        return out


# ---------------------------------------------------------------- sentences

def tkey(text: str) -> str:
    """Matching key: normalised like the cleaner, no spaces, Latin case ignored."""
    return norm(str(text)).replace(" ", "").casefold()


def overlaps(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def touches(a, b) -> bool:
    return a[1] == b[0] or b[1] == a[0]


@dataclass
class Sent:
    file: str
    sid: str
    tokens: list[str]
    spans: dict = field(default_factory=dict)  # (start, end) -> label, end exclusive

    def __post_init__(self):
        self.keys = [tkey(t) for t in self.tokens]

    def text(self, rng) -> str:
        return " ".join(self.tokens[rng[0]:rng[1]])

    def show(self, rng, label=None) -> str:
        return f"[{self.text(rng)}] {label or self.spans.get(rng)}"

    def find(self, text: str) -> list[tuple[int, int]]:
        """Token windows whose joined key equals the key of text."""
        target = tkey(text)
        found = []
        if not target:
            return found
        for i in range(len(self.keys)):
            acc = ""
            for j in range(i, len(self.keys)):
                acc += self.keys[j]
                if acc == target:
                    found.append((i, j + 1))
                    break
                if not target.startswith(acc):
                    break
        return found

    def spans_with(self, text: str, label: str | None = None) -> list[tuple[int, int]]:
        key = tkey(text)
        return sorted(r for r, lab in self.spans.items()
                      if tkey(self.text(r)) == key and (label is None or lab == label))

    def classify(self, w):
        """unlabelled / exact / inside / contains / partial, and the spans involved."""
        cov = sorted(r for r in self.spans if overlaps(r, w))
        if not cov:
            return "unlabelled", cov
        if cov == [w]:
            return "exact", cov
        if len(cov) == 1 and cov[0][0] <= w[0] and cov[0][1] >= w[1]:
            return "inside", cov
        if all(w[0] <= r[0] and r[1] <= w[1] for r in cov):
            return "contains", cov
        return "partial", cov

    def tags(self) -> list[str]:
        tags = ["O"] * len(self.tokens)
        for (a, b), lab in self.spans.items():
            tags[a] = f"B-{lab}"
            for i in range(a + 1, b):
                tags[i] = f"I-{lab}"
        return tags


def from_sentence(file: str, s: Sentence) -> Sent:
    return Sent(file, s.sent_id, list(s.tokens), {(sp.start, sp.end): sp.label for sp in s.spans})


# ---------------------------------------------------------------- decisions

def strip_notes(text: str) -> str:
    """Drop explanations in parentheses, but keep a parenthesis that starts
    with a [span] (e.g. "( [Xayaburi] LOC )")."""
    prev = None
    while prev != text:
        prev = text
        text = re.sub(r"\((?!\s*\[)[^()]*\)", "", text)
    return text


def brackets(text: str, default: str | None) -> list[tuple[str, str | None]]:
    """[span] LABEL pairs. Without a label after the bracket: "<LABEL> span" in
    the text, else the default."""
    spanword = re.search(r"\b" + LABEL + r" span\b", text)
    out = []
    for m in BRACKET_RE.finditer(text):
        out.append((m.group(1).strip(), m.group(2) or (spanword.group(1) if spanword else default)))
    return out


def parse_row_decision(text, default_label: str | None = None) -> list[tuple]:
    """Ops for a row-level decision (one sentence):

        ("keep",)                       nothing to change; lock the row's span
        ("no_label",)                   the row's spans get no label
        ("remove_ref",)                 remove the span the row is about
        ("remove_text", text, label)    remove the span with this text
        ("relabel_ref", old, new)       relabel the span the row is about
        ("relabel_text", text, old, new)
        ("set", text, label, at_word)   this text must be one span with label
    """
    if text is None or not str(text).strip():
        raise ParseError("no decision in the workbook")
    raw = str(text).replace("->", "→").strip()
    body = strip_notes(raw).strip()
    if NOOP_RE.match(body) and "[" not in body:
        return [("keep",)]
    ops = []
    for clause in re.split(r";|\s—\s|\s+and\s+(?=add\b)", body):
        c = clause.strip(" ,.:")
        lc = c.lower()
        if not c:
            continue
        if lc.startswith(("remove", "delete")):
            found = brackets(c, None)
            ops += [("remove_text", t, lab) for t, lab in found] if found else [("remove_ref",)]
            continue
        m = re.match(r"no span for (.+)$", c, re.I)
        if m:
            ops.append(("remove_text", m.group(1).strip(), None))
            continue
        if lc.startswith(("no span", "no label", "do not add")) or lc.endswith("no label"):
            ops.append(("no_label",))
            continue
        m = re.match(r"relabel\s+" + LABEL + r"\s*→\s*" + LABEL + "$", c)
        if m:
            ops.append(("relabel_ref", m.group(1), m.group(2)))
            continue
        m = (re.match(r"relabel\s+(?:existing\s+)?\[([^\]]+)\]\s*" + LABEL + r"\s*→\s*" + LABEL, c)
             or re.match(r"relabel\s+(?:existing\s+)?(.+?)\s+" + LABEL + r"\s*→\s*" + LABEL, c))
        if m:
            ops.append(("relabel_text", m.group(1).strip(), m.group(2), m.group(3)))
            continue
        found = brackets(c, default_label)
        if found:
            if any(lab is None for _, lab in found):
                raise ParseError(f"no label for a span in: {c}")
            if lc.startswith("replace with"):
                ops.append(("remove_ref",))
            at = re.search(r"at word (\d+)", c)
            ops += [("set", t, lab, int(at.group(1)) if at and len(found) == 1 else None) for t, lab in found]
            continue
        if NOOP_RE.match(c):
            ops.append(("keep",))
        # anything else is an explanation ("X outside", "brackets outside")
    if not ops:
        raise ParseError(f"could not read the decision: {raw}")
    return ops


def first_label(text) -> str | None:
    m = re.search(r"\b" + LABEL + r"\b", str(text or ""))
    return m.group(1) if m else None


def files_of(value) -> list[str]:
    return re.findall(r"main_\d+", str(value or ""))


# ---------------------------------------------------------------- curator

@dataclass
class Ctx:
    tab: str
    row: int | str
    string_level: bool = False


class Curator:
    def __init__(self, sents: dict, rules: dict):
        self.sents = sents                      # (file, sid) -> Sent, in file order
        self.rules = rules
        self.no_label_before = set(rules["no_label_before"])
        self.changes: list[dict] = []
        self.not_applied: list[dict] = []
        self.locks = defaultdict(list)          # (file, sid) -> [(rng, label or None, tab, row)]
        self.kept = {}                          # (file, sid, key) -> "tab row N" for keep rows
        self.done = Counter()                   # (tab, status) -> rows
        self.agreed = Counter()                 # label -> spans both annotators agree on (37-40)

    # ---- helpers
    def by_files(self, files):
        wanted = set(files)
        return [s for (f, _), s in self.sents.items() if not wanted or f in wanted]

    def after_no_label_word(self, s: Sent, start: int) -> bool:
        return start > 0 and norm(s.tokens[start - 1]) in self.no_label_before

    def fail(self, ctx: Ctx, reason: str, s: Sent | None = None):
        self.not_applied.append({"tab": ctx.tab, "workbook_row": ctx.row, "reason": reason,
                                 "file": s.file if s else "", "sent_id": s.sid if s else ""})

    def lock(self, s: Sent, rng, label, ctx: Ctx):
        if not ctx.string_level:
            self.locks[(s.file, s.sid)].append((rng, label, ctx.tab, ctx.row))

    def conflict(self, s: Sent, new: dict, ctx: Ctx) -> str | None:
        """A lock from another tab (any lock, for string-level rows) that the
        change from s.spans to new would break."""
        old = s.spans
        removed = {r: lab for r, lab in old.items() if new.get(r) != lab}
        added = {r: lab for r, lab in new.items() if old.get(r) != lab}
        for rng, label, tab, row in self.locks[(s.file, s.sid)]:
            if tab == ctx.tab and not ctx.string_level:
                continue
            if label is None:
                hit = rng in added
            else:
                hit = removed.get(rng) == label or any(overlaps(r, rng) and (r, lab) != (rng, label)
                                                         for r, lab in added.items())
            if hit:
                was = s.show(rng, label) if label else f"[{s.text(rng)}] no label"
                return f"conflict with {tab} row {row} (row-level fix kept: {was})"
        return None

    def commit(self, s: Sent, new: dict, ctx: Ctx, note: str = "") -> str:
        old = s.spans
        removed = sorted(r for r, lab in old.items() if new.get(r) != lab)
        added = sorted(r for r, lab in new.items() if old.get(r) != lab)
        if not removed and not added:
            return "already"
        reason = self.conflict(s, new, ctx)
        if reason:
            self.fail(ctx, reason, s)
            return "conflict"

        def record(rng, before, after, extra=""):
            self.changes.append({"file": s.file, "sent_id": s.sid, "token_range": f"{rng[0] + 1}-{rng[1]}",
                                 "before": before, "after": after, "tab": ctx.tab, "workbook_row": ctx.row,
                                 "note": "; ".join(x for x in (note, extra) if x)})
        for r in removed:
            if r in new:
                record(r, s.show(r, old[r]), s.show(r, new[r]))
            else:
                by = [a for a in added if overlaps(a, r)]
                record(r, s.show(r, old[r]), "",
                       "overlaps " + ", ".join(s.show(a, new[a]) for a in by) if by else "")
        for a in added:
            if a not in old:
                record(a, "", s.show(a, new[a]))
        s.spans = dict(new)
        return "changed"

    @staticmethod
    def with_span(spans: dict, rng, label) -> dict:
        new = {r: lab for r, lab in spans.items() if not overlaps(r, rng)}
        new[rng] = label
        return new

    def locate(self, s: Sent, text: str, refs, label, spans, at_word=None):
        """The token window for text: at word N if given, else the one that
        overlaps (or touches) the row's reference ranges, else the only one."""
        occs = s.find(text)
        if not occs:
            return None, f"text not found as whole tokens: [{text}]"
        if at_word:
            occs = [o for o in occs if o[0] == at_word - 1]
            if not occs:
                return None, f"[{text}] not found at word {at_word}"
        cands = [o for o in occs if any(overlaps(o, r) for r in refs)]
        cands = cands or [o for o in occs if any(touches(o, r) for r in refs)]
        if not cands:
            if len(occs) > 1:
                return None, f"ambiguous: [{text}] occurs {len(occs)} times and none is at the row's span"
            cands = occs
        todo = [o for o in cands if spans.get(o) != label]
        return (todo or cands)[0], None

    # ---- one row-level decision in one sentence
    def run_row(self, s: Sent, ops, refs, ref_spans, ctx: Ctx, keep_key: str | None = None) -> str:
        new = dict(s.spans)
        problems, targets, cleared = [], [], []
        ref_spans = [r for r in ref_spans if r in new]
        for op in ops:
            kind = op[0]
            if kind == "keep":
                for r in ref_spans:
                    self.lock(s, r, new[r], ctx)
                if keep_key:
                    self.kept[(s.file, s.sid, keep_key)] = f"{ctx.tab} row {ctx.row}"
            elif kind == "remove_ref":
                live = [r for r in ref_spans if r in new]
                if live:
                    new.pop(live[0])
                    cleared.append(live[0])
            elif kind == "remove_text":
                _, text, label = op
                hits = [r for r in s.find(text) if r in new and (label is None or new[r] == label)]
                near = [r for r in hits if any(overlaps(r, x) or touches(r, x) for x in refs)] or hits
                if len(near) > 1 and not refs:
                    problems.append(f"ambiguous removal of [{text}]")
                for r in near[:1]:
                    new.pop(r)
                    cleared.append(r)
            elif kind == "relabel_ref":
                _, old_label, new_label = op
                live = [r for r in ref_spans if new.get(r) == old_label]
                if live:
                    new[live[0]] = new_label
                    targets.append(live[0])
                elif not any(new.get(r) == new_label for r in refs):
                    problems.append(f"no {old_label} span to relabel")
            elif kind == "relabel_text":
                _, text, old_label, new_label = op
                hits = [r for r in s.find(text) if new.get(r) == old_label]
                near = [r for r in hits if any(overlaps(r, x) or touches(r, x) for x in refs)]
                near = near or (hits if len(hits) == 1 else [])
                if near:
                    new[near[0]] = new_label
                    targets.append(near[0])
                elif hits:
                    problems.append(f"ambiguous: {len(hits)} [{text}] {old_label} spans")
                elif not [r for r in s.find(text) if new.get(r) == new_label]:
                    problems.append(f"no [{text}] {old_label} span to relabel")
            elif kind == "set":
                _, text, label, at_word = op
                rng, why = self.locate(s, text, refs, label, new, at_word)
                if rng is None:
                    problems.append(why)
                    continue
                new = self.with_span(new, rng, label)
                targets.append(rng)
            elif kind == "no_label":
                for r in ref_spans:
                    if r in new and not any(overlaps(r, t) for t in targets):
                        new.pop(r)
                        cleared.append(r)
                for r in refs:
                    if not any(overlaps(r, t) for t in targets):
                        cleared.append(r)
            elif kind == "set_else_remove":
                _, text, label, word = op
                ref = ref_spans[0] if ref_spans else None
                if ref is None:
                    problems.append("no span to extend or remove")
                elif ref[0] > 0 and tkey(s.tokens[ref[0] - 1]) == tkey(word):
                    rng, why = self.locate(s, text, [ref], label, new)
                    if rng is None:
                        problems.append(why)
                    else:
                        new = self.with_span(new, rng, label)
                        targets.append(rng)
                else:
                    new.pop(ref)
                    cleared.append(ref)
        if problems:
            self.fail(ctx, "; ".join(problems), s)
            return "not applied"
        status = self.commit(s, new, ctx)
        if status != "conflict":
            for t in targets:
                if t in s.spans:
                    self.lock(s, t, s.spans[t], ctx)
            for r in cleared:
                if r not in s.spans:
                    self.lock(s, r, None, ctx)
        return status

    # ---- string level: one occurrence
    def place(self, s: Sent, w, targets, ctx: Ctx, include_before=None, note="", only_if_partial=False) -> str:
        """Put targets [(text, label)] at the occurrence window w. A target must
        overlap or touch w, or touch a target placed before it ("[X] ORG +
        [Y] LOC"). With only_if_partial, the spans already inside w must all be
        targets (an earlier tab labelled part of the occurrence)."""
        new, placed = dict(s.spans), []
        for text, label in targets:
            anchors = [w] + placed
            occs = [o for o in s.find(text) if overlaps(o, w)] or \
                   [o for o in s.find(text) if any(touches(o, a) for a in anchors)]
            if not occs:
                self.fail(ctx, f"text not found as whole tokens at the occurrence: [{text}]", s)
                return "not applied"
            rng = occs[0]
            if include_before and rng[0] > 0 and tkey(s.tokens[rng[0] - 1]) == tkey(include_before):
                rng = (rng[0] - 1, rng[1])
            new = self.with_span(new, rng, label)
            placed.append(rng)
        if only_if_partial and any(overlaps(r, w) and new.get(r) != lab for r, lab in s.spans.items()):
            return "skipped"  # the occurrence is labelled some other way: leave it
        if w in s.spans and w not in placed:
            new.pop(w, None)  # the variant's own span is replaced by the target(s)
        return self.commit(s, new, ctx, note)

    def remove_exact(self, s: Sent, w, ctx: Ctx, note="") -> str:
        new = dict(s.spans)
        new.pop(w, None)
        return self.commit(s, new, ctx, note)

    # ================================================================ tabs
    def build_gold(self, file: str, a_doc: Document, b_doc: Document, names, rows) -> None:
        """Agreed spans of the two annotators + the "final" column of their rows."""
        A = {s.sent_id: from_sentence(file, s) for s in a_doc.sentences}
        B = {s.sent_id: from_sentence(file, s) for s in b_doc.sentences}
        for sid, a in A.items():
            b = B[sid]
            agreed = {r: lab for r, lab in a.spans.items() if b.spans.get(r) == lab}
            self.agreed.update(agreed.values())
            self.sents[(file, sid)] = Sent(file, sid, a.tokens, agreed)
        used = defaultdict(set)
        for tab, row in rows:
            ctx = Ctx(tab, row["_row"])
            sid = row["sent_id"]
            s = self.sents.get((file, sid))
            if s is None:
                self.fail(ctx, "sentence not in the file")
                continue
            refs, shown = [], []
            for side in ("a", "b"):
                text, label, who = row[f"span_{side}"], row[f"label_{side}"], row[f"annotator_{side}"]
                if who not in names:
                    refs = None
                    break
                ann_sents = A if who == names[0] else B
                if text is None:
                    shown.append(f"{who}: (none)")
                    continue
                own = ann_sents[sid]
                cand = [r for r in own.spans_with(text, label) if r not in used[(who, sid)]
                        and s.spans.get(r) != label]
                if not cand:
                    refs = None
                    break
                used[(who, sid)].add(cand[0])
                refs.append(cand[0])
                shown.append(f"{who}: {own.show(cand[0])}")
            if refs is None:
                self.fail(ctx, "the annotators' spans in this row were not found", s)
                continue
            try:
                ops = parse_row_decision(row["final"], row["label_b"] or row["label_a"])
            except ParseError as error:
                self.fail(ctx, str(error), s)
                continue
            start = len(self.changes)
            status = self.run_row(s, ops, refs, [], ctx)
            self.done[(tab, status)] += 1
            for change in self.changes[start:]:
                change["note"] = "; ".join(x for x in ("annotators: " + " | ".join(shown), change["note"]) if x)
            if status == "already" and any(op[0] == "no_label" for op in ops):
                self.changes.append({"file": file, "sent_id": sid,
                                     "token_range": ", ".join(f"{r[0] + 1}-{r[1]}" for r in refs),
                                     "before": " | ".join(shown), "after": "(no span)", "tab": tab,
                                     "workbook_row": row["_row"], "note": NO_SPAN_NOTE})
        # disagreement spans that no workbook row talks about
        for sid, a in A.items():
            b, s = B[sid], self.sents[(file, sid)]
            for who, own in ((names[0], a), (names[1], b)):
                for r, lab in own.spans.items():
                    decided = [x[0] for x in self.locks[(file, sid)] if x[2] in TAB_DIS]
                    if s.spans.get(r) != lab and r not in used[(who, sid)] and \
                            not (a.spans.get(r) == lab and b.spans.get(r) == lab) and \
                            not any(overlaps(r, d) for d in decided):
                        self.fail(Ctx("Disagreements", "-"),
                                  f"disagreement with no workbook row: {who} {own.show(r)} (left out of gold)", s)

    def apply_checker(self, rows) -> None:
        for row in rows:
            ctx = Ctx(TAB_CHECK, row["_row"])
            if not row.get("file") or row["file"].startswith("("):
                self.apply_inconsistent(row, ctx)
                continue
            s = self.sents.get((row["file"], row["sent_id"]))
            if s is None:
                self.fail(ctx, "sentence not found")
                continue
            span, label = row["span"] or "", row["label"]
            if row["check"] == "html_entity":  # a text problem, not a label: nothing to apply
                self.done[(TAB_CHECK, "already")] += 1
                continue
            ref_spans = s.spans_with(span, label) if span else []
            refs = ref_spans or s.find(span)
            try:
                ops = parse_row_decision(row["fix"], label)
            except ParseError as error:
                self.fail(ctx, str(error), s)
                continue
            self.done[(TAB_CHECK, self.run_row(s, ops, refs, ref_spans, ctx, tkey(span)))] += 1

    def apply_inconsistent(self, row, ctx: Ctx) -> None:
        """A Checker errors row about one string across all files."""
        fix, string = str(row.get("fix") or "").strip(), row.get("span") or ""
        if row["check"] != "inconsistent" or not fix:
            self.fail(ctx, f"row without a file: {row['check']}")
            return
        key = key_of(string)
        if SID_RE.search(fix):  # "sid: instruction | sid: instruction"
            ctx = Ctx(ctx.tab, ctx.row)  # row level: it names the sentences
            for part in fix.split("|"):
                m = re.match(r"\s*(voa_khmer_v1-\d+-\d+):\s*(.+)$", part)
                if not m:
                    self.fail(ctx, f"could not read: {part.strip()}")
                    continue
                hits = [s for (f, sid), s in self.sents.items() if sid == m.group(1)]
                if not hits:
                    self.fail(ctx, f"sentence {m.group(1)} not found")
                    continue
                s = hits[0]
                ref_spans = [r for r in s.spans if key_of(s.text(r)) == key]
                instr = m.group(2)
                cond = re.search(r"when (\S+) is right before it, otherwise remove", instr)
                found = brackets(instr, first_label(instr))
                if cond and found:
                    ops = [("set_else_remove", found[0][0], found[0][1], cond.group(1))]
                else:
                    try:
                        ops = parse_row_decision(instr)
                    except ParseError as error:
                        self.fail(ctx, str(error), s)
                        continue
                self.done[(ctx.tab, self.run_row(s, ops, ref_spans, ref_spans, ctx))] += 1
            return
        ctx = Ctx(ctx.tab, ctx.row, string_level=True)
        m_all = re.match(r"make all " + LABEL, fix, re.I)
        m_rep = re.match(r"replace with \[([^\]]+)\]\s*" + LABEL, fix, re.I)
        if not (m_all or m_rep or fix.lower().startswith("remove all")):
            self.fail(ctx, f"could not read the decision: {fix}")
            return
        statuses = Counter()
        for s in self.sents.values():
            for r in sorted(r for r in s.spans if key_of(s.text(r)) == key):
                if r not in s.spans or self.after_no_label_word(s, r[0]):
                    continue
                new = dict(s.spans)
                if m_all:
                    new[r] = m_all.group(1)
                elif m_rep:
                    inner = [o for o in s.find(m_rep.group(1)) if r[0] <= o[0] and o[1] <= r[1]]
                    if not inner:
                        self.fail(ctx, f"[{m_rep.group(1)}] not inside the span", s)
                        continue
                    new = self.with_span(new, inner[0], m_rep.group(2))
                else:
                    new.pop(r)
                statuses[self.commit(s, new, ctx)] += 1
        self.done[(ctx.tab, "changed" if statuses["changed"] else "already")] += 1

    def apply_type_words(self, rows) -> None:
        for row in rows:
            ctx = Ctx(TAB_TYPE, row["_row"])
            s = self.sents.get((row["file"], row["sent_id"]))
            if s is None:
                self.fail(ctx, "sentence not found")
                continue
            word = row["token / span"] or ""
            if row["list"] == "facility":
                label = first_label(row["result / label"])
                ref_spans = s.spans_with(word, label)
                refs = ref_spans or s.find(word)
            else:
                nxt = row["next word"]
                pos = [i for i in range(len(s.tokens)) if s.keys[i] == tkey(word)
                       and (nxt is None or (i + 1 < len(s.tokens) and s.keys[i + 1] == tkey(nxt)))]
                refs = [(i, i + 2) for i in pos]
                ref_spans = [r for i in pos for r in s.spans if r[0] <= i < r[1]] + \
                            [r for i in pos for r in s.spans if r[0] == i + 1]
                label = None
            try:
                ops = parse_row_decision(row["decision"], label or (s.spans.get(ref_spans[0]) if ref_spans else None))
            except ParseError as error:
                self.fail(ctx, str(error), s)
                continue
            key = tkey(s.text(ref_spans[0])) if ref_spans else tkey(word)
            self.done[(TAB_TYPE, self.run_row(s, ops, refs, ref_spans, ctx, key))] += 1

    # ---- string-level tabs
    def occurrences(self, files, text, ctx, skip_after=True, skip_sids=(), skip_files=(), after_word=None,
                    skip_after_word=None):
        """(sentence, window, class, covering spans) for every occurrence of text."""
        for s in self.by_files(files):
            if s.sid in skip_sids or s.file in skip_files:
                continue
            for w in s.find(text):
                prev = tkey(s.tokens[w[0] - 1]) if w[0] > 0 else ""
                if skip_after and self.after_no_label_word(s, w[0]):
                    continue
                if after_word and prev != tkey(after_word):
                    continue
                if skip_after_word and prev == tkey(skip_after_word):
                    continue
                kind, cov = s.classify(w)
                yield s, w, kind, cov

    def apply_multi_variant(self, rows) -> None:
        for row in sorted(rows, key=lambda r: -len(tkey(r["variant"] or ""))):
            ctx = Ctx(TAB_MULTI, row["_row"], string_level=True)
            variant, dspan, dlabel = row["variant"] or "", str(row["decision span"] or ""), str(row["decision label"] or "")
            files = files_of(row["files"])
            statuses = Counter()
            if dspan.strip() in ("(none)", "") or dlabel.lower().startswith("no span"):
                for s, w, kind, cov in self.occurrences(files, variant, ctx, skip_after=False):
                    if kind == "exact":
                        statuses[self.remove_exact(s, w, ctx, "no span for this variant")] += 1
                self.done[(ctx.tab, "changed" if statuses["changed"] else "already")] += 1
                continue
            include = re.search(r"include (\S+) when it precedes", dlabel)
            include = include.group(1) if include else None
            labels = [first_label(p) for p in dlabel.split("+")]
            per_file = defaultdict(list)
            for f, nth, text in re.findall(r"(main_\d+)(?:\s+(\d+)(?:st|nd|rd|th))?:\s*([^|]+)", dspan):
                per_file[f].append((int(nth) if nth else None, text.strip()))
            parts = [p.strip() for p in dspan.split("+")] if not per_file else []
            if per_file:
                files = sorted(per_file)
            if not labels or labels[0] is None or (parts and len([x for x in labels if x]) not in (1, len(parts))):
                self.fail(ctx, f"could not read the decision label: {dlabel}")
                continue
            seen = Counter()
            for s, w, kind, cov in self.occurrences(files, variant, ctx, skip_after=False):
                seen[s.file] += 1
                if kind == "unlabelled" and self.after_no_label_word(s, w[0]):
                    continue
                if kind == "inside":
                    continue
                if kind == "partial":
                    self.fail(ctx, f"[{variant}] crosses an existing span: "
                                   + ", ".join(s.show(r) for r in cov), s)
                    continue
                if per_file:
                    pick = [t for n, t in per_file[s.file] if n in (None, seen[s.file])]
                    if not pick:
                        self.fail(ctx, f"no decision for occurrence {seen[s.file]} in {s.file}", s)
                        continue
                    targets = [(pick[0], labels[0])]
                else:
                    targets = [(p, labels[i] if len(labels) > 1 else labels[0]) for i, p in enumerate(parts)]
                statuses[self.place(s, w, targets, ctx, include)] += 1
            self.done[(ctx.tab, "changed" if statuses["changed"] else "already")] += 1

    def apply_never_labelled(self, rows) -> None:
        for row in sorted(rows, key=lambda r: -len(tkey(r["candidate text"] or ""))):
            ctx = Ctx(TAB_NEVER, row["_row"], string_level=True)
            cand, yes, decision = row["candidate text"] or "", str(row["is ORG? (Y/N)"] or "").strip().upper(), \
                str(row["decision span"] or "").strip()
            files = files_of(row["files"])
            statuses = Counter()
            if yes not in ("Y", "N"):
                self.fail(ctx, f"is ORG? is {yes!r}, not Y or N")
                continue
            if yes == "N":
                found = brackets(strip_notes(decision), "ORG")
                sid = SID_RE.search(decision)
                if found and sid:  # "label ... instead: [X] ORG in <sid>"
                    hits = [s for s in self.sents.values() if s.sid == sid.group(0)]
                    for s in hits:
                        rng, why = self.locate(s, found[0][0], s.find(cand), found[0][1], s.spans)
                        if rng is None:
                            self.fail(ctx, why, s)
                        else:
                            statuses[self.commit(s, self.with_span(s.spans, rng, found[0][1]), ctx)] += 1
                elif found:  # "but [X] LOC": label only the part inside the candidate
                    for s, w, kind, cov in self.occurrences(files, cand, ctx):
                        if kind in ("unlabelled", "contains"):
                            statuses[self.place(s, w, found, ctx, only_if_partial=kind == "contains")] += 1
                else:
                    for s, w, kind, cov in self.occurrences(files, cand, ctx, skip_after=False):
                        if kind == "exact":
                            statuses[self.remove_exact(s, w, ctx, "not an ORG")] += 1
                self.done[(ctx.tab, "changed" if statuses["changed"] else "already")] += 1
                continue
            names = full_name_candidates(decision)
            skip_sids = set(re.findall(r"[Ss]kip in (voa_khmer_v1-\d+-\d+)", decision))
            no_after = re.search(r"no label when it follows (\S+)", decision)
            for s, w, kind, cov in self.occurrences(files, cand, ctx, skip_sids=skip_sids,
                                                    skip_after_word=no_after.group(1) if no_after else None):
                if kind != "unlabelled":
                    continue
                spots = sorted({o for n in names for o in s.find(n) if o[0] <= w[0] and o[1] >= w[1]},
                               key=lambda o: o[0] - o[1])
                if not spots:
                    self.fail(ctx, f"full name not found around [{cand}]", s)
                    continue
                statuses[self.commit(s, self.with_span(s.spans, spots[0], "ORG"), ctx)] += 1
            self.done[(ctx.tab, "changed" if statuses["changed"] else "already")] += 1

    def apply_missed(self, rows) -> None:
        for row in sorted(rows, key=lambda r: -len(tkey(r["string"] or ""))):
            ctx = Ctx(TAB_MISSED, row["_row"], string_level=True)
            string, decision, notes = row["string"] or "", str(row["decision (label / skip)"] or "").strip(), \
                str(row["notes"] or "")
            files = files_of(row["files"])
            statuses = Counter()
            if not decision:
                self.fail(ctx, "no decision in the workbook")
                continue
            if decision.lower().startswith("skip"):
                keep_before = re.search(r"that have no (\S+) right after", notes)
                with_name = re.search(r"\bonly with an? (country|city|name)", notes)
                for s, w, kind, cov in self.occurrences([], string, ctx, skip_after=False):
                    if kind != "exact":
                        continue
                    if keep_before and w[1] < len(s.tokens) and s.keys[w[1]] == tkey(keep_before.group(1)):
                        continue
                    if with_name and any(r[0] == w[1] for r in s.spans):
                        continue  # "ORG only with a country or name": a name follows, so it stays
                    statuses[self.remove_exact(s, w, ctx, "decision: skip")] += 1
                self.done[(ctx.tab, "changed" if statuses["changed"] else "already")] += 1
                continue
            after = re.match(LABEL + r" after (\S+), else skip", decision)
            label = first_label(decision)
            if label is None:
                self.fail(ctx, f"could not read the decision: {decision}")
                continue
            pairs = re.findall(LABEL + r":\s*([^|]+)", decision)
            if pairs:
                targets = [(t.strip(), lab) for lab, t in pairs]
            elif re.search(r"span \[", notes):
                targets = brackets(notes, label)
            else:
                targets = [(string, label)]
            per_file = {}
            full = re.search(r"full name:\s*(main_\d+):\s*([^|]+)\|(.*)", notes)
            if full:
                per_file[full.group(1)] = full.group(2).strip()
                for f in files_of(full.group(3)):
                    per_file[f] = full.group(2).strip()
            skip_files = set(re.findall(r"skip in (main_\d+)", notes))
            relabel_existing = "also relabel" in notes
            for s, w, kind, cov in self.occurrences(files if not relabel_existing else [], string, ctx,
                                                    skip_files=skip_files):
                if after and (w[0] == 0 or s.keys[w[0] - 1] != tkey(after.group(2))):
                    if kind == "exact":
                        statuses[self.remove_exact(s, w, ctx, f"only after {after.group(2)}")] += 1
                    continue
                if kind == "exact" and relabel_existing and s.spans[w] != label:
                    new = dict(s.spans)
                    new[w] = label
                    statuses[self.commit(s, new, ctx, "also relabel the existing spans")] += 1
                    continue
                if kind not in ("unlabelled", "contains") or (files and s.file not in files):
                    continue
                here = [(per_file[s.file], label)] if s.file in per_file else targets
                statuses[self.place(s, w, here, ctx, only_if_partial=kind == "contains")] += 1
            self.done[(ctx.tab, "changed" if statuses["changed"] else "already")] += 1


def full_name_candidates(decision: str) -> list[str]:
    """Possible full names in an "ORG never labelled" Y decision."""
    out = [t for t, _ in brackets(decision, None)]
    lead = re.split(r"[(;]", decision)[0]
    out += [x.strip(" []") for x in lead.split(" / ")]
    for inner in re.findall(r"\(([^()]*)\)", decision):
        for part in re.split(r",\s*or\s+|;", inner):
            part = re.sub(r"^\s*e\.g\.\s*", "", part)
            out.append(re.sub(r"\s+if that is the text\s*$", "", part).strip())
    keep = re.search(r"keep (\S+) inside if it follows", decision)
    if keep:
        out += [f"{x} {keep.group(1)}" for x in list(out)]
    return sorted({x for x in out if x}, key=len, reverse=True)


# ---------------------------------------------------------------- output

def write_conllu(source: Path, sents: dict, file: str, out: Path) -> None:
    lines, sid, pos = [], None, 0
    tags = {}
    for raw in source.read_text(encoding="utf-8-sig").split("\n"):
        line = raw.rstrip("\r")
        if line.startswith("# sent_id"):
            sid = line.partition("=")[2].strip()
            tags = sents[(file, sid)].tags()
            pos = 0
        cols = line.split("\t")
        if len(cols) >= 10 and re.fullmatch(r"\d+", cols[0]):
            misc = cols[9]
            ner = f"NER={tags[pos]}"
            cols[9] = ner if misc in ("_", "") else f"{misc}|{ner}"
            if cols[1] != sents[(file, sid)].tokens[pos]:
                raise SystemExit(f"{file} {sid}: token {pos + 1} differs from the export")
            pos += 1
            line = "\t".join(cols)
        lines.append(line)
    out.write_text("\n".join(lines), encoding="utf-8")


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def label_counts(sents) -> Counter:
    c = Counter()
    for s in sents:
        for lab in s.spans.values():
            c[lab] += 1
    return c


def classify_remaining(row: dict, curator: Curator) -> str:
    """known exception (why) / missed fix, for a checker row after curation."""
    check, span = row["check"], row["span"]
    first = span.split(" ")[0] if span else ""
    if check in ("title", "location_type", "org_type"):
        word = row["detail"].split(" the title ")[-1].split(" type word ")[-1].split(" ")[0]
        if check != "org_type" and norm(first) != norm(word):
            return "known exception (segmentation: type word glued to the name)"
    if check == "punctuation":
        edge = [t for t in (span.split(" ")[0], span.split(" ")[-1]) if t]
        if any(len(t) > 1 for t in edge):
            return "known exception (segmentation: punctuation glued to a word)"
    if row["severity"] == "review":
        return "review (4.7)"
    kept = curator.kept.get((row["file"], row["sent_id"], tkey(span)))
    if kept:
        return f"known exception (the workbook keeps it: {kept})"
    return "missed fix"


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", type=Path, required=True, help="unzipped INCEpTION project export")
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True, help="folder with the source main_XX.conllu files")
    parser.add_argument("--out", type=Path, default=Path("data/curated"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--questions", type=Path, help="markdown file added to the summary as 'Questions'")
    args = parser.parse_args(argv)

    rules = load_rules()
    book = read_xlsx(args.workbook)
    missing = [t for t in TAB_ORDER if t not in book]
    if missing:
        raise SystemExit(f"workbook has no tab(s): {', '.join(missing)}")

    # official versions
    official: dict[tuple[str, str], Document] = {}
    extra = []
    for folder in sorted((args.export / "annotation").iterdir()):
        doc = folder.name.split(".")[0]
        if doc not in OFFICIAL:
            continue
        for tsv in sorted(folder.glob("*.tsv")):
            if tsv.stem == "INITIAL_CAS":
                continue
            if tsv.stem in OFFICIAL[doc]:
                d = read_export(tsv, allow_empty=True)
                d.path = Path(f"{doc}.{tsv.stem}.tsv")
                official[(doc, tsv.stem)] = d
            else:
                extra.append(f"{doc}/{tsv.stem}")
    absent = [f"{doc}/{ann}" for doc, anns in OFFICIAL.items() for ann in anns if (doc, ann) not in official]
    if absent:
        raise SystemExit("official version missing: " + ", ".join(absent))

    before_rows = check_documents(list(official.values()), rules)
    write_csv(args.reports / "curation_label_check_before.csv", before_rows,
              ["check", "severity", "file", "sent_id", "label", "span", "detail", "sentence"])

    curator = Curator({}, rules)
    dis_rows = defaultdict(list)
    for tab in TAB_DIS:
        for row in book[tab]:
            dis_rows[row["file"]].append((tab, row))
    for doc in sorted(OFFICIAL):
        anns = OFFICIAL[doc]
        if len(anns) == 1:
            for s in official[(doc, anns[0])].sentences:
                curator.sents[(doc, s.sent_id)] = from_sentence(doc, s)
        else:
            curator.build_gold(doc, official[(doc, anns[0])], official[(doc, anns[1])], anns, dis_rows[doc])
    curator.sents = dict(sorted(curator.sents.items(), key=lambda kv: kv[0][0]))  # file order, sentences kept

    curator.apply_checker(book[TAB_CHECK])
    curator.apply_type_words(book[TAB_TYPE])
    curator.apply_multi_variant(book[TAB_MULTI])
    curator.apply_never_labelled(book[TAB_NEVER])
    curator.apply_missed(book[TAB_MISSED])

    # sanity: no overlaps, valid IOB2
    for s in curator.sents.values():
        rs = sorted(s.spans)
        assert all(a[1] <= b[0] for a, b in zip(rs, rs[1:])), (s.file, s.sid)
        assert not iob2_problems(s.tags()), (s.file, s.sid)

    args.out.mkdir(parents=True, exist_ok=True)
    for doc in sorted(OFFICIAL):
        write_conllu(args.source / f"{doc}.conllu", curator.sents, doc, args.out / f"{doc}.conllu")
    write_csv(args.reports / "curation_changes.csv", curator.changes,
              ["file", "sent_id", "token_range", "before", "after", "tab", "workbook_row", "note"])
    write_csv(args.reports / "curation_not_applied.csv", curator.not_applied,
              ["tab", "workbook_row", "reason", "file", "sent_id"])

    curated = [read_export(args.out / f"{doc}.conllu", allow_empty=True) for doc in sorted(OFFICIAL)]
    after_rows = check_documents(curated, rules)
    for r in after_rows:
        r["status"] = classify_remaining(r, curator) if r["check"] != "inconsistent" else "missed fix"
    write_csv(args.reports / "curation_label_check_after.csv", after_rows,
              ["check", "severity", "status", "file", "sent_id", "label", "span", "detail", "sentence"])
    issues = {d.name: validate(d, read_source(args.source / f"{d.name}.conllu"))[0] for d in curated}
    numbers = stats(curated)

    # ---------------- summary
    L = []
    L.append("# Curation summary: dataset v1\n")
    L.append(f"Export: `{args.export.as_posix()}`. Workbook: `{args.workbook.as_posix()}`. "
             f"Output: `{args.out.as_posix()}/main_01..main_40.conllu` (CoNLL-U, NER=<IOB2> in MISC).\n")
    L.append(f"Official versions used: {len(official)} (files 01-36 one each, 37-40 two each). "
             f"Extra versions ignored: {', '.join(extra) or 'none'}.\n")
    L.append("## Changes per tab\n")
    L.append("A row is \"changed\" if it changed at least one span, \"nothing to change\" if the data already "
             "matched it (or it says keep/ok/ignore), \"not applied\" if no part of it could be applied and "
             "\"partly\" if some occurrences were applied and others were not. For the Disagreements tabs, "
             "\"no span\" counts the rows resolved as no span (the span stays out of gold).\n")
    L.append("| tab | rows | changed | nothing to change | not applied | partly | added | removed | relabelled "
             "| no span |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    per_tab = defaultdict(Counter)
    changed_rows, nospan_rows = defaultdict(set), defaultdict(set)
    for c in curator.changes:
        if c["note"].endswith(NO_SPAN_NOTE):
            per_tab[c["tab"]]["no span"] += 1
            nospan_rows[c["tab"]].add(str(c["workbook_row"]))
            continue
        kind = "relabelled" if c["before"] and c["after"] else "added" if c["after"] else "removed"
        per_tab[c["tab"]][kind] += 1
        changed_rows[c["tab"]].add(str(c["workbook_row"]))
    na_rows = defaultdict(set)
    for n in curator.not_applied:
        na_rows[n["tab"]].add(str(n["workbook_row"]))
    for tab in (*TAB_ORDER, "Disagreements"):
        n_rows = len(book.get(tab, []))
        changed, failed = changed_rows[tab], na_rows[tab]
        partly, not_applied = changed & failed, failed - changed
        nothing = n_rows - len(changed | failed | nospan_rows[tab]) if n_rows else 0
        if not (n_rows or failed):
            continue
        L.append(f"| {tab} | {n_rows or '-'} | {len(changed - failed)} | {nothing} | {len(not_applied)} "
                 f"| {len(partly)} | {per_tab[tab]['added']} | {per_tab[tab]['removed']} "
                 f"| {per_tab[tab]['relabelled']} | {per_tab[tab]['no span']} |")
    total = Counter()
    for t in per_tab.values():
        total.update(t)
    L.append(f"\nTotal span changes: {sum(total[k] for k in ('added', 'removed', 'relabelled'))} "
             f"(added {total['added']}, removed {total['removed']}, relabelled {total['relabelled']}). "
             f"A boundary change is one removal plus one addition. Not-applied entries: {len(curator.not_applied)} "
             f"({sum(1 for n in curator.not_applied if n['reason'].startswith('conflict'))} of them conflicts). "
             "Details: `curation_changes.csv`, `curation_not_applied.csv`.\n")

    L.append("## Spans per label, before and after\n")
    L.append("| set | PER | LOC | ORG | total |")
    L.append("|---|---:|---:|---:|---:|")

    def line(name, c):
        L.append(f"| {name} | {c['PER']} | {c['LOC']} | {c['ORG']} | {sum(c.values())} |")
    single = [d for (doc, _), d in official.items() if len(OFFICIAL[doc]) == 1]
    line("files 01-36, official (before)", Counter(sp.label for d in single for s in d.sentences for sp in s.spans))
    line("files 01-36, curated (after)",
         label_counts(s for (f, _), s in curator.sents.items() if len(OFFICIAL[f]) == 1))
    for i in (0, 1):
        docs = [official[(doc, OFFICIAL[doc][i])] for doc in OFFICIAL if len(OFFICIAL[doc]) == 2]
        line(f"files 37-40, annotator {i + 1} of each pair (before)",
             Counter(sp.label for d in docs for s in d.sentences for sp in s.spans))
    line("files 37-40, spans both annotators agree on (before)", curator.agreed)
    line("files 37-40, gold (after)", label_counts(s for (f, _), s in curator.sents.items() if len(OFFICIAL[f]) == 2))
    line("all 40 files, curated (after)", label_counts(curator.sents.values()))

    L.append("\n## Label checker, before and after\n")
    L.append("Before: the 44 official versions (37-40 counted once per annotator). After: the 40 curated files.\n")
    L.append("| check | errors before | errors after | review before | review after |")
    L.append("|---|---:|---:|---:|---:|")
    cb = Counter((r["check"], r["severity"]) for r in before_rows)
    ca = Counter((r["check"], r["severity"]) for r in after_rows)
    for check in ("title", "location_type", "org_type", "punctuation", "never_label", "fixed_label",
                  "unlabelled_repeat", "inconsistent"):
        L.append(f"| {check} | {cb[(check, 'error')]} | {ca[(check, 'error')]} | {cb[(check, 'review')]} "
                 f"| {ca[(check, 'review')]} |")
    eb = sum(n for (_, sev), n in cb.items() if sev == "error")
    ea = sum(n for (_, sev), n in ca.items() if sev == "error")
    L.append(f"| **total** | **{eb}** | **{ea}** | {len(before_rows) - eb} | {len(after_rows) - ea} |")

    L.append("\n## Validation (curated files against the source CoNLL-U)\n")
    bad = {k: v for k, v in issues.items() if v}
    L.append("All 40 files: no issues (no missing/extra sentences, same tokens, valid IOB2, labels PER/LOC/ORG)."
             if not bad else "Issues: " + "; ".join(f"{k}: {len(v)}" for k, v in bad.items()))
    L.append("\n## Dataset statistics (curated, 40 files)\n")
    L.append(f"{numbers['sentences']} sentences, {numbers['tokens']} tokens "
             f"({numbers['avg_tokens_per_sentence']:.1f} per sentence), "
             f"{numbers['sentences_with_entities']} sentences with at least one entity, "
             f"{numbers['entities']} entities (average {numbers['avg_span_tokens']:.2f} tokens).\n")
    L.append("| label | entities | share | avg tokens |")
    L.append("|---|---:|---:|---:|")
    for lab, v in numbers["labels"].items():
        L.append(f"| {lab} | {v['entities']} | {v['share']:.1%} | {v['avg_span_tokens']:.2f} |")

    L.append("\n## Remaining checker rows after curation\n")
    L.append("Each row is marked \"known exception\" (segmentation, html_entity, or a row the workbook says to "
             "keep), \"review (4.7)\", or \"missed fix\". Sentences are in `curation_label_check_after.csv`.\n")
    L.append("| check | severity | status | file | sent_id | label | span |")
    L.append("|---|---|---|---|---|---|---|")
    for r in after_rows:
        L.append(f"| {r['check']} | {r['severity']} | {r['status']} | {r['file']} | {r['sent_id']} "
                 f"| {r['label']} | {r['span']} |")
    L.append("\nNot a checker check, but still open: the html_entity row (main_07, voa_khmer_v1-2490750-0006) "
             "is left as it is, as the workbook says (fixed in the next data version).\n")
    if args.questions and args.questions.is_file():
        L.append("## Questions\n")
        L.append(args.questions.read_text(encoding="utf-8").strip() + "\n")
    (args.reports / "curation_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    print(f"curated: {len(curated)} files, {sum(len(d.sentences) for d in curated)} sentences, "
          f"{numbers['entities']} entities")
    print(f"changes: {len(curator.changes)} rows (added {total['added']}, removed {total['removed']}, "
          f"relabelled {total['relabelled']}); not applied: {len(curator.not_applied)}")
    print(f"label checker errors: before {eb}, after {ea}; "
          f"missed fix rows after: {sum(1 for r in after_rows if r['status'] == 'missed fix')}")
    print(f"validation issues: {sum(len(v) for v in issues.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
