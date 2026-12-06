"""Measure exact entity agreement between two Khmer NER annotation files.

Both inputs use the internal JSONL format validated by ``checker/validate.py``.
The result is a JSON summary that can be rendered with ``checker/report.py``.

Example::

    python checker/agreement.py annotator_a.jsonl annotator_b.jsonl \
        --output reports/agreement.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

try:
    from checker.validate import ENTITY_TYPES, validate_record
except ModuleNotFoundError:  # Allows: python checker/agreement.py ...
    from validate import ENTITY_TYPES, validate_record


Entity = tuple[str, int, int]


def entities_from_bio(labels: list[str]) -> set[Entity]:
    """Return ``(type, start_token, end_token)`` entities; end is exclusive."""
    entities: set[Entity] = set()
    current_type: str | None = None
    start = 0

    def finish(end: int) -> None:
        nonlocal current_type
        if current_type is not None:
            entities.add((current_type, start, end))
            current_type = None

    for index, label in enumerate(labels):
        if label == "O":
            finish(index)
            continue
        prefix, entity_type = label.split("-", 1)
        if prefix == "B" or entity_type != current_type:
            finish(index)
            current_type = entity_type
            start = index
    finish(len(labels))
    return entities


def read_annotations(path: Path, label_field: str = "labels") -> dict[str, dict]:
    """Read and validate one annotation JSONL file, keyed by sentence id."""
    records: dict[str, dict] = {}
    problems: list[str] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                problems.append(f"line {line_number}: invalid JSON: {exc.msg}")
                continue
            issues = validate_record(record, line=line_number, label_field=label_field)
            problems.extend(f"line {issue.line}: {issue.code}: {issue.message}" for issue in issues)
            record_id = str(record.get("id") or "") if isinstance(record, dict) else ""
            if record_id in records:
                problems.append(f"line {line_number}: duplicate id {record_id!r}")
            elif record_id:
                records[record_id] = record
    if problems:
        preview = "\n".join(f"  {problem}" for problem in problems[:20])
        remainder = f"\n  ... {len(problems) - 20} more" if len(problems) > 20 else ""
        raise ValueError(f"{path} has {len(problems)} validation problems:\n{preview}{remainder}")
    return records


def _score(reference: set[Entity], compared: set[Entity]) -> dict[str, float | int]:
    true_positive = len(reference & compared)
    false_positive = len(compared - reference)
    false_negative = len(reference - compared)
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 1.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "reference": len(reference),
        "compared": len(compared),
        "match": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _entity_dict(entity: Entity, tokens: list[str]) -> dict[str, object]:
    entity_type, start, end = entity
    return {
        "type": entity_type,
        "start_token": start,
        "end_token": end,
        "text": "".join(tokens[start:end]),
    }


def measure_agreement(
    annotator_a: dict[str, dict],
    annotator_b: dict[str, dict],
    *,
    label_field: str = "labels",
) -> dict[str, object]:
    """Return entity F1, token agreement and sentence disagreements."""
    ids_a, ids_b = set(annotator_a), set(annotator_b)
    shared_ids = sorted(ids_a & ids_b)
    missing_in_a = sorted(ids_b - ids_a)
    missing_in_b = sorted(ids_a - ids_b)
    all_a: set[tuple[str, str, int, int]] = set()
    all_b: set[tuple[str, str, int, int]] = set()
    token_total = token_matches = exact_sentences = 0
    disagreements: list[dict[str, object]] = []

    for record_id in shared_ids:
        row_a, row_b = annotator_a[record_id], annotator_b[record_id]
        if row_a["tokens"] != row_b["tokens"] or row_a["text"] != row_b["text"]:
            raise ValueError(f"{record_id}: annotators do not have the same text and tokens")
        labels_a, labels_b = row_a[label_field], row_b[label_field]
        entities_a = entities_from_bio(labels_a)
        entities_b = entities_from_bio(labels_b)
        all_a.update((record_id, *entity) for entity in entities_a)
        all_b.update((record_id, *entity) for entity in entities_b)
        token_total += len(labels_a)
        token_matches += sum(a == b for a, b in zip(labels_a, labels_b))
        if entities_a == entities_b:
            exact_sentences += 1
        else:
            disagreements.append(
                {
                    "id": record_id,
                    "text": row_a["text"],
                    "only_a": [
                        _entity_dict(entity, row_a["tokens"])
                        for entity in sorted(entities_a - entities_b)
                    ],
                    "only_b": [
                        _entity_dict(entity, row_a["tokens"])
                        for entity in sorted(entities_b - entities_a)
                    ],
                }
            )

    def without_id(items: set[tuple[str, str, int, int]]) -> set[Entity]:
        # Sentence id remains part of equality while the score helper receives
        # a consistently shaped tuple.
        return {(f"{record_id}:{entity_type}", start, end) for record_id, entity_type, start, end in items}

    per_type: dict[str, dict[str, float | int]] = {}
    for entity_type in sorted(ENTITY_TYPES):
        type_a = {item for item in all_a if item[1] == entity_type}
        type_b = {item for item in all_b if item[1] == entity_type}
        per_type[entity_type] = _score(without_id(type_a), without_id(type_b))

    return {
        "sentences_a": len(annotator_a),
        "sentences_b": len(annotator_b),
        "shared_sentences": len(shared_ids),
        "missing_in_a": missing_in_a,
        "missing_in_b": missing_in_b,
        "exact_sentence_matches": exact_sentences,
        "exact_sentence_rate": exact_sentences / len(shared_ids) if shared_ids else 0.0,
        "token_labels": {
            "total": token_total,
            "match": token_matches,
            "agreement": token_matches / token_total if token_total else 0.0,
        },
        "entities": {
            "overall": _score(without_id(all_a), without_id(all_b)),
            "by_type": per_type,
        },
        "disagreement_count": len(disagreements),
        "disagreements": disagreements,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotator_a", type=Path)
    parser.add_argument("annotator_b", type=Path)
    parser.add_argument("--label-field", default="labels")
    parser.add_argument("--output", type=Path, required=True, help="agreement JSON file")
    args = parser.parse_args(argv)

    try:
        rows_a = read_annotations(args.annotator_a, args.label_field)
        rows_b = read_annotations(args.annotator_b, args.label_field)
        result = measure_agreement(rows_a, rows_b, label_field=args.label_field)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2

    overall = result["entities"]["overall"]
    print(
        f"{args.output}: {result['shared_sentences']} shared sentences; "
        f"entity F1={overall['f1']:.3f}; "
        f"token agreement={result['token_labels']['agreement']:.3f}; "
        f"{result['disagreement_count']} sentence disagreements"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
