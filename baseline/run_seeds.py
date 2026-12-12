"""Train and test the baseline once per seed, then summarise mean +/- std.

Each seed runs ``baseline/train_xlmr.py`` on fixed train/dev/test files (the
best checkpoint is chosen by dev F1, and test is evaluated once with it). The
console output of each run is also saved to ``train.log``. The epoch
checkpoints (about 1 GB each) are deleted after each run; ``best_model/`` is
kept.

Usage (from the repository root):

    python baseline/run_seeds.py --data-dir data/v1.3 --seeds 1 2 3 \\
        --output-dir outputs/xlmr_v1_3

    # CPU smoke test: 1 epoch on 50 training sentences, one seed
    python baseline/run_seeds.py --data-dir data/v1.3 --seeds 1 \\
        --output-dir outputs/smoke -- --epochs 1 --limit-train 50

Everything after ``--`` is passed to ``train_xlmr.py`` unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
TYPES = ("PER", "LOC", "ORG")


def run_one(seed: int, args: argparse.Namespace, extra: list[str]) -> dict[str, Any]:
    out = args.output_dir / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-u", str(ROOT / "baseline" / "train_xlmr.py"),
        "--train", str(args.data_dir / "train.conll"),
        "--dev", str(args.data_dir / "dev.conll"),
        "--test", str(args.data_dir / "test.conll"),
        "--model-name", args.model_name,
        "--seed", str(seed),
        "--output-dir", str(out),
        *extra,
    ]
    print(f"\n=== seed {seed} ===\n{' '.join(cmd)}", flush=True)
    start = time.time()
    with (out / "train.log").open("w", encoding="utf-8") as log:
        log.write(" ".join(cmd) + "\n")
        # progress bars redraw at most every 30 s, so the log stays readable
        env = {**os.environ, "TQDM_MININTERVAL": "30", "PYTHONIOENCODING": "utf-8"}
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", env=env)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        code = proc.wait()
    if code != 0:
        raise SystemExit(f"seed {seed} failed (exit {code}); see {out / 'train.log'}")
    if not args.keep_checkpoints:
        shutil.rmtree(out / "checkpoints", ignore_errors=True)
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    metrics["wall_seconds"] = round(time.time() - start, 1)
    return metrics


def mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def summary_markdown(runs: dict[int, dict[str, Any]], args: argparse.Namespace, extra: list[str]) -> str:
    seeds = sorted(runs)
    first = runs[seeds[0]]
    rows = [*TYPES, "micro avg"]

    def stat(run: dict[str, Any], split: str, row: str, key: str) -> float:
        metrics = run[split]
        return float((metrics["overall"] if row == "micro avg" else metrics["per_entity"][row])[key])

    lines = [
        f"# Baseline {first['hyperparameters']['model_name']} on {args.data_dir.as_posix()}",
        "",
        f"Seeds: {', '.join(map(str, seeds))}. Metric: {first['metric']}. Each run keeps the "
        "checkpoint with the best dev F1 and evaluates test once with it. Mean ± sample "
        "standard deviation over the seeds.",
        "",
        "## Test",
        "",
        "| type | precision | recall | F1 | support |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        cells = []
        for key in ("precision", "recall", "f1"):
            m, s = mean_std([stat(runs[x], "test", row, key) for x in seeds])
            cells.append(f"{m:.4f} ± {s:.4f}")
        support = int(stat(first, "test", row, "support"))
        lines.append(f"| {row} | {' | '.join(cells)} | {support} |")
    m, s = mean_std([float(runs[x]["best_dev_f1"]) for x in seeds])
    lines += [
        "",
        f"Best dev F1 (micro): {m:.4f} ± {s:.4f}.",
        "",
        "## Per seed",
        "",
        "| seed | best epoch | epochs run | dev F1 | test P | test R | test F1 | PER F1 | LOC F1 | ORG F1 | train time (s) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for x in seeds:
        r = runs[x]
        o = r["test"]["overall"]
        per = r["test"]["per_entity"]
        lines.append(
            f"| {x} | {r['best_epoch']} | {r['epochs_run']} | {float(r['best_dev_f1']):.4f} | "
            f"{o['precision']:.4f} | {o['recall']:.4f} | {o['f1']:.4f} | "
            + " | ".join(f"{per[t]['f1']:.4f}" for t in TYPES)
            + f" | {r['train_seconds']} |"
        )
    lines += ["", "## Test errors (span level, per seed)", "",
              "| seed | missed | spurious | wrong type | wrong boundary | wrong boundary and type |",
              "|---:|---:|---:|---:|---:|---:|"]
    for x in seeds:
        c = runs[x]["test_error_counts"]
        lines.append(f"| {x} | {c['missed']} | {c['spurious']} | {c['type_error']} | "
                     f"{c['boundary_error']} | {c['boundary_and_type_error']} |")
    lines += ["", "## Settings", "", "| setting | value |", "|---|---|"]
    for key, value in first["hyperparameters"].items():
        if key != "seed":
            lines.append(f"| {key} | {value} |")
    lines += [
        f"| device | {first['device']} |",
        f"| torch / transformers | {first['versions']['torch']} / {first['versions']['transformers']} |",
        f"| extra arguments | {' '.join(extra) or '(none)'} |",
        "",
        "Per-run files: `seed_N/metrics.json`, `results.md`, `test_errors.csv`, "
        "`dev_f1_per_epoch.csv`, `train.log`.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1:]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/v1.3"),
                        help="folder with train.conll, dev.conll, test.conll")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--model-name", default="xlm-roberta-base")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/xlmr_v1_3"))
    parser.add_argument("--keep-checkpoints", action="store_true",
                        help="keep the epoch checkpoints (about 1 GB each)")
    args = parser.parse_args(argv)
    shown_data_dir = args.data_dir
    args.data_dir, args.output_dir = args.data_dir.resolve(), args.output_dir.resolve()
    for name in ("train.conll", "dev.conll", "test.conll"):
        if not (args.data_dir / name).is_file():
            raise SystemExit(f"missing {args.data_dir / name}")

    runs = {seed: run_one(seed, args, extra) for seed in args.seeds}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.data_dir = shown_data_dir
    (args.output_dir / "summary.md").write_text(summary_markdown(runs, args, extra), encoding="utf-8")
    (args.output_dir / "summary.json").write_text(
        json.dumps({str(k): v for k, v in runs.items()}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nWrote {args.output_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
