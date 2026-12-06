"""Render a checker agreement JSON file as a readable local HTML report.

Example::

    python checker/report.py reports/agreement.json \
        --output reports/agreement.html
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path


def _percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def _entity_list(items: list[dict]) -> str:
    if not items:
        return '<span class="muted">None</span>'
    return "".join(
        f'<li><strong>{html.escape(str(item["type"]))}</strong> '
        f'{html.escape(str(item["text"]))} '
        f'<span class="muted">tokens {item["start_token"]}–{item["end_token"]}</span></li>'
        for item in items
    )


def build_html(result: dict, title: str = "Annotation agreement report") -> str:
    """Return a standalone UTF-8 HTML agreement report."""
    overall = result["entities"]["overall"]
    type_rows = "".join(
        "<tr>"
        f"<td>{html.escape(entity_type)}</td>"
        f"<td>{score['reference']}</td><td>{score['compared']}</td>"
        f"<td>{score['match']}</td><td>{_percent(score['precision'])}</td>"
        f"<td>{_percent(score['recall'])}</td><td>{_percent(score['f1'])}</td>"
        "</tr>"
        for entity_type, score in result["entities"]["by_type"].items()
    )
    disagreement_sections = "".join(
        '<section class="card">'
        f'<h3>{html.escape(str(item["id"]))}</h3>'
        f'<p class="khmer">{html.escape(str(item["text"]))}</p>'
        '<div class="columns"><div><h4>Only annotator A</h4><ul>'
        f'{_entity_list(item["only_a"])}</ul></div>'
        '<div><h4>Only annotator B</h4><ul>'
        f'{_entity_list(item["only_b"])}</ul></div></div></section>'
        for item in result["disagreements"]
    )
    missing_a = ", ".join(map(str, result["missing_in_a"])) or "None"
    missing_b = ", ".join(map(str, result["missing_in_b"])) or "None"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{html.escape(title)}</title>
<style>
body {{ max-width: 1100px; margin: 0 auto; padding: 24px; font-family: system-ui, "Noto Sans Khmer", sans-serif; color: #202124; background: #f5f6f8; }}
h1, h2, h3, h4 {{ margin-top: 0; }}
.summary, .card {{ background: white; border: 1px solid #dfe1e5; border-radius: 10px; padding: 18px; margin: 16px 0; }}
.metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; }}
.metric {{ background: #eef3fd; border-radius: 8px; padding: 12px; }}
.metric strong {{ display: block; font-size: 1.5rem; }}
table {{ width: 100%; border-collapse: collapse; background: white; }}
th, td {{ padding: 9px; border-bottom: 1px solid #ddd; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
.columns {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }}
.khmer {{ font-size: 1.15rem; line-height: 1.9; }}
.muted {{ color: #697386; font-size: .9rem; }}
@media (max-width: 700px) {{ .columns {{ grid-template-columns: 1fr; }} }}
</style></head><body>
<h1>{html.escape(title)}</h1>
<section class="summary"><div class="metrics">
<div class="metric"><span>Shared sentences</span><strong>{result['shared_sentences']}</strong></div>
<div class="metric"><span>Exact sentence agreement</span><strong>{_percent(result['exact_sentence_rate'])}</strong></div>
<div class="metric"><span>Token-label agreement</span><strong>{_percent(result['token_labels']['agreement'])}</strong></div>
<div class="metric"><span>Entity F1</span><strong>{_percent(overall['f1'])}</strong></div>
</div>
<p><strong>Missing in A:</strong> {html.escape(missing_a)}</p>
<p><strong>Missing in B:</strong> {html.escape(missing_b)}</p></section>
<h2>Entity scores</h2>
<table><thead><tr><th>Type</th><th>A</th><th>B</th><th>Match</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
<tbody>{type_rows}</tbody></table>
<h2>Disagreements ({result['disagreement_count']})</h2>
{disagreement_sections or '<p class="summary">No entity disagreements.</p>'}
</body></html>"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="agreement JSON from agreement.py")
    parser.add_argument("--output", type=Path, required=True, help="HTML report")
    parser.add_argument("--title", default="Annotation agreement report")
    args = parser.parse_args(argv)
    try:
        result = json.loads(args.input.read_text(encoding="utf-8"))
        page = build_html(result, args.title)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(page, encoding="utf-8")
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(f"Could not build report: {exc}", file=sys.stderr)
        return 2
    print(f"{args.output}: {result['disagreement_count']} disagreements")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
