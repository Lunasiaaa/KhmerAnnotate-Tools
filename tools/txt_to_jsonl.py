"""Turn a plain text file (one sentence per line) into the JSONL that
tools/segment.py reads.

Each non-empty line becomes {"id": "<name>-0001", "text": "<the line>"},
where <name> is the file name without its extension. Empty lines are skipped.
The output is written next to the input, with the extension .jsonl.

Tag new text with the model in three steps (from the repository root):

    python tools/txt_to_jsonl.py my_text.txt
    python tools/segment.py my_text --dir <folder of my_text.txt>
    python baseline/predict.py --model-dir <best_model> --input <folder>/my_text_tokens.jsonl --output tagged.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def convert(source: Path) -> tuple[Path, int]:
    """Write ``source`` with a .jsonl extension; return (target, sentence count)."""
    target = source.with_suffix(".jsonl")
    if target == source:
        raise ValueError(f"{source} already has the .jsonl extension")
    lines = [line.strip() for line in source.read_text(encoding="utf-8-sig").splitlines()]
    count = 0
    with target.open("w", encoding="utf-8", newline="\n") as out:
        for text in lines:
            if not text:
                continue
            count += 1
            record = {"id": f"{source.stem}-{count:04d}", "text": text}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    return target, count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="text file, one sentence per line (UTF-8)")
    args = parser.parse_args(argv)
    target, count = convert(args.source)
    print(f"{target}: {count} sentences")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
