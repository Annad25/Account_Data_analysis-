# Peakflo Expense Classification

Submission-ready hybrid expense classifier for the `accounts-bills.json` take-home dataset.

## What Is Included

- `peakflo_expense_classifier_final.ipynb`
  - Final notebook for Executive Summary, EDA, Methodology, Evaluation, Results, and Discussion.
- `peakflo_expense_classifier_final.html`
  - Pre-rendered view of the full writeup. Open in any browser, no Python required.
- `run_pipeline.py`
  - Script entry point for training and evaluation without relying on notebook state.
- `src/peakflo_expense_classifier/`
  - Modular implementation for loading data, feature engineering, leak-aware splits, modeling, evaluation, and Plotly visualizations.
- `embeddings_cache.pkl`
  - Local embedding cache. The code is cache-first and will reuse this file when available.
- `outputs/`
  - Pre-computed CSVs from a previous `run_pipeline.py` run (metrics summary, per-class metrics, top confusions, predictions).

## Final Modeling Approach

The final design is a modular hybrid classifier:

1. `TF-IDF (word + char)` branch
2. `pattern-aware text normalization` for billing templates and recurring descriptions
3. `controlled vendor features` inside the sparse branch
4. `MiniLM embedding` branch
5. `amount features`
6. `soft vendor prior` built from training data only
7. `prototype reranking` over top candidate classes

This structure keeps pretrained embeddings in the solution, acknowledges that recurring vendors are a real business signal in expense classification, and uses direct train-only blending plus prototype reranking rather than a brittle cascade. Vendor identity is handled in a leak-aware way and is stress-tested with a vendor holdout split.

## Labeling Strategy

The dataset contains 6 `accountId -> accountName` inconsistencies. The notebook and script therefore report:

- `Canonical account name`
  - Primary evaluation after normalizing inconsistent names within each `accountId`.
- `Raw account name`
  - Sensitivity check using the original labels exactly as provided.

This makes the label-noise decision explicit instead of hiding it in preprocessing.

## Evaluation Design

The project includes three leak-aware evaluation views:

- `row_stratified`
  - Primary benchmark.
- `group_oid`
  - Stress test against same-bill leakage.
- `group_vendorId`
  - Cold-start vendor stress test.

## Setup

```bash
pip install -r requirements.txt
```

If you plan to run the notebook interactively, also make sure Jupyter is available in your environment.

## Run The Script

From the project root:

```bash
python run_pipeline.py
```

Optional arguments:

```bash
python run_pipeline.py --data-path accounts-bills.json --cache-path embeddings_cache.pkl --output-dir outputs
```

The script writes:

- `outputs/metrics_summary.csv`
- `outputs/label_normalization_report.csv`
- `outputs/canonical_row_predictions.csv`
- `outputs/run_summary.json`

## Run The Notebook

Open:

```bash
jupyter notebook peakflo_expense_classifier_final.ipynb
```

Then run the cells top to bottom. The notebook imports all modeling code from `src/peakflo_expense_classifier`, so the notebook remains readable and the implementation stays testable.

## Embeddings

The code uses a cache-first embedding loader:

- If `embeddings_cache.pkl` exists and matches the cleaned text, it is reused.
- Otherwise the code will try to load `all-MiniLM-L6-v2` via `sentence-transformers`.

If you run this in an environment without network access, keep the cache file alongside the project.

## Design Principles Followed

- Train-only fitting for every learned component
- Explicit handling of label noise
- Stress tests for leakage and cold-start scenarios
- Reusable modules instead of notebook-only logic
- Confidence output for optional human-review routing
