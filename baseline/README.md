# Baseline XLM-RoBERTa NER (`baseline/`)

Training, evaluation, error analysis, and prediction scripts for Khmer NER
with flat whole-word IOB2 labels (`O`, `B-PER`, `I-PER`, `B-LOC`, `I-LOC`,
`B-ORG`, `I-ORG`).

## Supported input formats (single file or folder)

The baseline is trained on the frozen dataset v1: the curated main-set files,
exported from INCEpTION as **WebAnno TSV 3** (the team's only export format)
and split 80/10/10 by article. INCEpTION's CoNLL-U export has no NE labels, so
it cannot be used. Formats 2–4 below are for files made some other way.

1. **WebAnno TSV 3 (`.tsv`, the team's format):** Reads INCEpTION's native TSV 3
   exports via `checker/ner_io.py` and keeps `#Sentence.id` (e.g.
   `voa_khmer_v1-7956321-0003`), automatically extracting the article ID so
   sentences from the same news story never leak across train/dev/test.
2. **CoNLL-2002 (`.conll`, `.bio`, `.txt`):** One `word<TAB>TAG` per line.
   Pass `--source data/samples/inception` to match sentences back to their
   source `.conllu` files and recover article IDs before splitting.
3. **CoNLL-U with NER (`.conllu`):** Tags in `MISC` (`NER=B-PER`) or column 11.
4. **Pre-tokenized JSONL (`.jsonl`):** `{"tokens": [...], "tags": [...], "doc_id": "..."}`.

Both single files and folders (e.g. `exports/final/` containing `main_01.tsv`
through `main_40.tsv`) are accepted. `exports/` and `outputs/` are gitignored:
they hold real sentences, so never commit them.

## Dataset v1.3: 3 seeds (the reported baseline)

`baseline/run_seeds.py` trains `xlm-roberta-base` on the fixed split in
`data/v1.3/` once per seed (1, 2, 3). Each run keeps the checkpoint with the
best dev F1 and evaluates test once with it. The metric is span-level
precision, recall and F1 with seqeval in strict IOB2 mode, per type and micro
average; the same metric picks the best checkpoint.

```bash
python baseline/run_seeds.py --data-dir data/v1.3 --seeds 1 2 3 --output-dir outputs/xlmr_v1_3
```

Settings: the defaults of `train_xlmr.py` (8 epochs, batch size 16, learning
rate 3e-5, weight decay 0.01, warmup 10%, max length 256, early stopping after
3 epochs without a better dev F1, fp16 on GPU, label on the first subword).

Each `seed_N/` folder gets `metrics.json`, `results.md` (per-type table),
`test_errors.csv` (sent_id, gold span, predicted span, error type: missed,
spurious, wrong type or wrong boundary), `dev_f1_per_epoch.csv` and
`train.log`. `summary.md` gives mean ± standard deviation over the seeds.
The epoch checkpoints are deleted after each run; `best_model/` is kept.

### Results (dataset v1.3, seeds 1-3)

Test set, mean ± standard deviation over seeds 1, 2 and 3:

| Type | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| PER | 0.959 ± 0.005 | 0.965 ± 0.000 | 0.962 ± 0.003 | 113 |
| LOC | 0.928 ± 0.007 | 0.956 ± 0.011 | 0.942 ± 0.008 | 197 |
| ORG | 0.852 ± 0.035 | 0.840 ± 0.029 | 0.846 ± 0.027 | 125 |
| Micro average | 0.915 ± 0.013 | 0.925 ± 0.004 | 0.920 ± 0.007 | 435 |

Best dev F1 (micro): 0.946 ± 0.003.

Settings: xlm-roberta-base, 8 epochs, batch size 16, learning rate 3e-5,
weight decay 0.01, warmup 10%, max length 256, early stopping patience 3,
fp16; about 2.5 minutes of training per seed on a Kaggle T4.

Quick CPU check (1 epoch on 50 training sentences):

```bash
python baseline/run_seeds.py --data-dir data/v1.3 --seeds 1 --output-dir outputs/smoke -- --epochs 1 --limit-train 50
```

To run it on a Kaggle GPU, see `README_KAGGLE.md` and `kaggle_baseline.ipynb`.

## 1. Validate & create leak-free splits locally (no GPU or PyTorch required)

From a folder of curated WebAnno TSV 3 exports:

```bash
python baseline/train_xlmr.py \
  --input exports/final \
  --output-dir outputs/xlmr_baseline \
  --dry-run
```

Or from CoNLL-2002 exports (attaching sentence/article IDs from the source
`.conllu` folder):

```bash
python baseline/train_xlmr.py \
  --input exports/final \
  --source data/samples/inception \
  --output-dir outputs/xlmr_baseline \
  --dry-run
```

This validates IOB2 sequences, splits `80/10/10` grouped by article ID
(`--seed 42`), checks for zero document leakage, and writes reproducible
CoNLL-2002 splits to `outputs/xlmr_baseline/splits/` (`train.conll`,
`dev.conll`, `test.conll`).

## 2. Train on a GPU (recommended: Kaggle free T4 (used for the reported results); Colab also works)

`xlm-roberta-base` has 278M parameters and trains in a few minutes on a T4 GPU:

```bash
pip install -r baseline/requirements-baseline.txt

python baseline/train_xlmr.py \
  --train outputs/xlmr_baseline/splits/train.conll \
  --dev outputs/xlmr_baseline/splits/dev.conll \
  --test outputs/xlmr_baseline/splits/test.conll \
  --output-dir outputs/xlmr_baseline \
  --epochs 8 \
  --batch-size 16 \
  --learning-rate 3e-5 \
  --seed 42
```

Or train directly from a folder of curated `.tsv` exports in one command:

```bash
python baseline/train_xlmr.py \
  --input exports/final \
  --output-dir outputs/xlmr_baseline \
  --epochs 8 --batch-size 16 --learning-rate 3e-5 --seed 42
```

To compare against `microsoft/mdeberta-v3-base`, change only `--model-name`:

```bash
python baseline/train_xlmr.py \
  --model-name microsoft/mdeberta-v3-base \
  --train outputs/xlmr_baseline/splits/train.conll \
  --dev outputs/xlmr_baseline/splits/dev.conll \
  --test outputs/xlmr_baseline/splits/test.conll \
  --output-dir outputs/mdeberta_baseline
```

Training saves:

- `outputs/xlmr_baseline/best_model/` — best checkpoint by dev span F1
- `outputs/xlmr_baseline/training_history.json` — per-epoch train/dev loss & F1
- `outputs/xlmr_baseline/run_summary.json` — exact config, counts, leakage & metrics
- `outputs/xlmr_baseline/dev_predictions.conll` and `test_predictions.conll`
- `outputs/xlmr_baseline/dev_error_report.html` and `test_error_report.html`

## 3. Evaluate & generate 300-DPI charts

From a saved checkpoint:

```bash
python baseline/evaluate.py \
  --model-dir outputs/xlmr_baseline/best_model \
  --data outputs/xlmr_baseline/splits/test.conll \
  --history outputs/xlmr_baseline/training_history.json \
  --output-dir outputs/xlmr_baseline/eval
```

Or locally without PyTorch/GPU from a saved 3-column `test_predictions.conll`:

```bash
python baseline/evaluate.py \
  --predictions outputs/xlmr_baseline/test_predictions.conll \
  --history outputs/xlmr_baseline/training_history.json \
  --output-dir outputs/xlmr_baseline/eval
```

Outputs `metrics.json`, `error_report.html` (open in a browser to read Khmer
spans properly), and 4 PNG charts (`per_entity_prf1.png`,
`entity_confusion_matrix.png`, `error_breakdown.png`, `training_curves.png`).

## 4. Tag new Khmer sentences (`predict.py`)

`predict.py` needs text that is already split into words. It does not run the
word segmenter. Raw Khmer text goes through three steps:

```text
my_text.txt -> tools/txt_to_jsonl.py -> tools/segment.py -> baseline/predict.py
```

1. Put one sentence per line in a UTF-8 text file, for example
   `demo/my_text.txt`, and turn it into JSONL:

   ```powershell
   .venv\Scripts\python.exe tools/txt_to_jsonl.py demo/my_text.txt
   ```

   This writes `demo/my_text.jsonl`, one line per sentence:
   `{"id": "my_text-0001", "text": "..."}`.

2. Split the words with khmercut (the segmentation venv, see the main README):

   ```powershell
   $env:PYTHONUTF8 = "1"
   .venv-seg\Scripts\python.exe tools/segment.py my_text --dir demo
   ```

   This writes `demo/my_text_tokens.jsonl`, which adds `tokens` (the words)
   and `space_after` to each line.

3. Tag the words with a trained model (a Python with `requirements-baseline.txt`):

   ```powershell
   python baseline/predict.py --model-dir outputs/xlmr_v1_3/seed_1/best_model `
     --input demo/my_text_tokens.jsonl --output demo/my_text_tagged.jsonl
   ```

   Use `--output ....conll` for one word and its tag per line instead.

`predict.py` also reads a `.txt` file whose words are already separated by
spaces, `.conll` files, and any JSONL with a `tokens` list (and optional `id`
or `sent_id`). JSONL output has the tags, the entity spans, and
`least_confidence` and `mean_entropy` per sentence (for Active Learning). It
runs on CPU and works offline (`HF_HUB_OFFLINE=1`) when `best_model/` holds
the tokenizer files.

## Tests

```bash
python -m unittest discover -s tests -t .
```
