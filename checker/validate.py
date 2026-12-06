"""Validate token-level Khmer NER annotations stored as JSONL.

The checker expects one sentence per line.  A labelled record has this shape::

    {
        "id": "voa_khmer_v1-123-1",
        "text": "...",
        "tokens": ["...", "..."],
        "space_after": [false, false],
        "labels": ["B-PER", "O"]
    }

Allowed labels are ``O`` and BIO labels for ``PER``, ``LOC`` and ``ORG``.
This module validates the project's internal JSONL representation.  Reading
INCEpTION exports belongs in a separate converter once the team has a real
export file to test against.

Examples (run from the repository root)::

    python checker/validate.py data/annotations/pilot.jsonl
    python checker/validate.py data/annotations/pilot.jsonl --report reports/pilot_issues.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


ENTITY_TYPES = frozenset({"PER", "LOC", "ORG"})
BIO_LABELS = frozenset(
    {"O"} | {f"{prefix}-{entity}" for prefix in ("B", "I") for entity in ENTITY_TYPES}
)


@dataclass(frozen=True)
class Issue:
    """One problem found in an annotation record."""

    line: int
    record_id: str
    code: str
    message: str
    token_index: int | None = None


def rebuild_text(tokens: list[str], space_after: list[bool]) -> str:
    """Rebuild a sentence using the segmenter's ``space_after`` flags."""
    return "".join(
        token + (" " if has_space else "")
        for token, has_space in zip(tokens, space_after)
    )


def _is_punctuation_only(token: str) -> bool:
    return bool(token) and all(
        unicodedata.category(char).startswith(("P", "S")) for char in token
    )


def validate_record(
    record: object,
    *,
    line: int = 1,
    label_field: str = "labels",
    allow_unlabelled: bool = False,
) -> list[Issue]:
    """Return all structural and BIO errors in one sentence record."""
    if not isinstance(record, dict):
        return [Issue(line, "", "RECORD_NOT_OBJECT", "JSON value must be an object")]

    record_id = str(record.get("id") or "")
    issues: list[Issue] = []

    def add(code: str, message: str, token_index: int | None = None) -> None:
        issues.append(Issue(line, record_id, code, message, token_index))

    if not record_id:
        add("MISSING_ID", "record must have a non-empty id")

    text = record.get("text")
    if not isinstance(text, str) or not text:
        add("INVALID_TEXT", "text must be a non-empty string")

    tokens = record.get("tokens")
    if not isinstance(tokens, list) or not tokens:
        add("INVALID_TOKENS", "tokens must be a non-empty list")
        return issues
    if any(not isinstance(token, str) or not token for token in tokens):
        add("INVALID_TOKEN", "every token must be a non-empty string")
        return issues
    for index, token in enumerate(tokens):
        if token != token.strip() or any(char in token for char in "\t\r\n"):
            add(
                "TOKEN_HAS_WHITESPACE",
                "token must not contain leading, trailing, tab or newline whitespace",
                index,
            )

    space_after = record.get("space_after")
    if not isinstance(space_after, list) or len(space_after) != len(tokens):
        add("SPACE_LENGTH", "space_after must have one value for every token")
    elif any(type(value) is not bool for value in space_after):
        add("INVALID_SPACE_VALUE", "space_after values must be true or false")
    else:
        rebuilt = rebuild_text(tokens, space_after)
        if isinstance(text, str) and rebuilt != text:
            add("TEXT_MISMATCH", "tokens and space_after do not reconstruct text exactly")

    labels = record.get(label_field)
    if labels is None and allow_unlabelled:
        return issues
    if not isinstance(labels, list):
        add("MISSING_LABELS", f"{label_field} must be a list")
        return issues
    if len(labels) != len(tokens):
        add("LABEL_LENGTH", f"{label_field} must have one label for every token")
        return issues

    previous_prefix = "O"
    previous_entity = ""
    for index, (token, label) in enumerate(zip(tokens, labels)):
        if not isinstance(label, str) or label not in BIO_LABELS:
            add(
                "UNKNOWN_LABEL",
                f"label must be O or B-/I- followed by PER, LOC or ORG; got {label!r}",
                index,
            )
            previous_prefix, previous_entity = "O", ""
            continue

        if label == "O":
            previous_prefix, previous_entity = "O", ""
            continue

        prefix, entity = label.split("-", 1)
        if prefix == "I" and not (
            previous_prefix in {"B", "I"} and previous_entity == entity
        ):
            add(
                "INVALID_BIO_TRANSITION",
                f"{label} must follow B-{entity} or I-{entity}",
                index,
            )
        if _is_punctuation_only(token):
            add(
                "PUNCTUATION_LABELLED",
                f"punctuation-only token {token!r} should normally be O",
                index,
            )
        previous_prefix, previous_entity = prefix, entity

    return issues


def validate_jsonl(
    path: Path,
    *,
    label_field: str = "labels",
    allow_unlabelled: bool = False,
) -> tuple[int, list[Issue]]:
    """Validate a JSONL file and return ``(record_count, issues)``."""
    issues: list[Issue] = []
    seen_ids: dict[str, int] = {}
    records = 0

    with path.open(encoding="utf-8") as stream:
        for line_number, raw_line in enumerate(stream, 1):
            if not raw_line.strip():
                continue
            records += 1
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                issues.append(
                    Issue(
                        line_number,
                        "",
                        "INVALID_JSON",
                        f"invalid JSON at column {exc.colno}: {exc.msg}",
                    )
                )
                continue

            issues.extend(
                validate_record(
                    record,
                    line=line_number,
                    label_field=label_field,
                    allow_unlabelled=allow_unlabelled,
                )
            )
            if isinstance(record, dict):
                record_id = str(record.get("id") or "")
                if record_id:
                    if record_id in seen_ids:
                        issues.append(
                            Issue(
                                line_number,
                                record_id,
                                "DUPLICATE_ID",
                                f"id was already used on line {seen_ids[record_id]}",
                            )
                        )
                    else:
                        seen_ids[record_id] = line_number

    return records, issues


def write_report(path: Path, issues: Iterable[Issue]) -> None:
    """Write issues as UTF-8 JSONL for later review."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for issue in issues:
            stream.write(json.dumps(asdict(issue), ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="annotated JSONL file")
    parser.add_argument(
        "--label-field",
        default="labels",
        help="record field containing BIO labels (default: labels)",
    )
    parser.add_argument(
        "--allow-unlabelled",
        action="store_true",
        help="validate segmented records even when the label field is absent",
    )
    parser.add_argument("--report", type=Path, help="optional JSONL issue report")
    args = parser.parse_args(argv)

    if not args.input.is_file():
        parser.error(f"input file not found: {args.input}")

    try:
        record_count, issues = validate_jsonl(
            args.input,
            label_field=args.label_field,
            allow_unlabelled=args.allow_unlabelled,
        )
    except OSError as exc:
        print(f"Could not read {args.input}: {exc}", file=sys.stderr)
        return 2

    if args.report:
        try:
            write_report(args.report, issues)
        except OSError as exc:
            print(f"Could not write {args.report}: {exc}", file=sys.stderr)
            return 2

    print(f"{args.input}: {record_count} records, {len(issues)} issues")
    for issue in issues[:20]:
        location = f"line {issue.line}"
        if issue.record_id:
            location += f", id={issue.record_id}"
        if issue.token_index is not None:
            location += f", token={issue.token_index}"
        print(f"  {location}: {issue.code}: {issue.message}")
    if len(issues) > 20:
        print(f"  ... {len(issues) - 20} more issues")
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
