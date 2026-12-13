# Run the XLM-R baseline on Kaggle (dataset v1.3)

This runs `xlm-roberta-base` on `data/v1.3` with 3 seeds on a free Kaggle GPU
and gives you one zip with the results. A real run took about 10 minutes for
the 3 seeds (about 2.5 minutes of training per seed on a T4).

You need: a Kaggle account with a verified phone number (Kaggle needs this for
GPU and Internet), and the file `baseline_v1_3_kaggle.zip` from the project
lead.

The zip holds real annotated VOA sentences. Keep the Kaggle dataset and the
notebook **private**, and do not share them. No token or password is needed:
`xlm-roberta-base` is a public model. Do not add any token or secret to the
notebook.

## 1. Upload the zip as a private dataset

1. Go to kaggle.com > **Datasets** > **New Dataset**.
2. Drag `baseline_v1_3_kaggle.zip` into the upload box. Kaggle unzips it.
3. Title: `khmer-baseline-v1-3` (any name works).
4. Check that the visibility is **Private**. Then click **Create**.

## 2. Create the notebook

1. On your computer, unzip `baseline_v1_3_kaggle.zip` and find
   `kaggle_baseline.ipynb` in it.
2. Go to kaggle.com > **Code** > **New Notebook**.
3. **File > Import Notebook**, and choose `kaggle_baseline.ipynb`.
4. In the right-hand panel, click **Add Input** > **Your Work** (or
   **Datasets**) and add `khmer-baseline-v1-3`.
5. In the right-hand panel under **Session options**:
   - **Accelerator: GPU T4 x2** (or GPU P100). The notebook uses one GPU.
   - **Internet: On**.

## 3. Run it

Either:

- **Run All** (the browser tab must stay open, about 10 minutes), or
- **Save Version > Save & Run All (Commit)**. This runs in the background;
  you can close the browser. Open the notebook later to see the result.

The notebook:

1. checks the GPU,
2. copies the code and data to `/kaggle/working/khmer` and checks the data
   checksums,
3. installs `baseline/requirements-baseline.txt`,
4. trains and tests seeds 1, 2 and 3 (`baseline/run_seeds.py`),
5. shows the summary table, and
6. zips the results to `outputs_v1_3.zip` (without the 1 GB models).

If **Save & Run All** stays on "Starting…" for more than 10 minutes, cancel
it. Use **Run All** in the edit session instead, and download the results
from `/kaggle/working` (step 4) **before** you stop the session: stopping it
deletes `/kaggle/working`.

### Keep a model for a demo

The zip has no model by default. To keep one model:

1. In the training cell, change `--seeds 1 2 3` to `--seeds 1`.
2. In the last cell, set `INCLUDE_MODEL = True`.

`outputs_v1_3.zip` then holds `seed_1/best_model/` (about 1 GB). Download it
and keep it outside the repository; model files are never committed.

## 4. Download the results

- After **Run All**: click the `outputs_v1_3.zip` link under the last cell.
- After **Save & Run All**: open the saved version > **Output** tab >
  download `outputs_v1_3.zip`.

Unzip it into the repository folder, so you get `outputs/xlmr_v1_3/`. The
`outputs/` folder is never committed.

What is in it:

- `outputs/xlmr_v1_3/summary.md`: mean ± standard deviation over the 3 seeds
  (test precision, recall and F1 per type and micro average), per-seed
  results, error counts and all settings.
- `outputs/xlmr_v1_3/seed_N/`: `metrics.json`, `results.md` (per-type
  table), `test_errors.csv` (sent_id, gold span, predicted span, error type),
  `dev_f1_per_epoch.csv`, `train.log`, and predictions and HTML error reports.

## If something goes wrong

- "No GPU": set the accelerator to a GPU and run again.
- "baseline/run_seeds.py not found": the dataset is not added as input.
- `pip` or the model download fails: Internet is off, or the phone number is
  not verified.
- Kaggle gives about 30 GPU hours a week; one 3-seed run uses about 10
  minutes.
