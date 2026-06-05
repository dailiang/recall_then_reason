# MEDEC — Medical Error Detection and Correction

LLM-based framework for detecting and correcting clinical errors in medical
notes, evaluated on the [MEDEC dataset](https://aclanthology.org/2024.clinicalnlp-1.30/).
We compare a **single-pass baseline** against a **two-stage
audit-then-adjudicate pipeline** and report detection, localization, and
correction metrics.

## Method Overview

### One-Stage Baseline

A single LLM call acts as both auditor and adjudicator. The model receives
the clinical note and outputs a structured JSON indicating whether an error
exists, plus the original and corrected sentences when applicable.

```
Clinical Note ──▶ [Chief Physician LLM] ──▶ {has_error, error_type, original, corrected}
```

### Two-Stage Framework

**Stage 1 — High-Recall Scanning:** Three independent "Clinical Auditor" LLM
passes run **in parallel** on the same note. Each flags potential
discrepancies between objective data (labs, vitals) and textual claims
(diagnosis, treatment). The auditors are instructed to over-report rather
than miss errors.

**Stage 2 — High-Precision Adjudication:** A single "Chief Physician" pass
receives the original note plus all three auditor reports, applies
presumption-of-innocence rules and the "0 or 1 error" constraint, and
produces the final verdict.

```
                   ┌─▶ [Auditor 1] ─┐
Clinical Note ─────┼─▶ [Auditor 2] ─┼─▶ [Chief Physician] ─▶ Final Verdict
                   └─▶ [Auditor 3] ─┘
```

## Project Structure

```
src/
├── prompts.py          # Prompt templates (PROMPT_ONE, PROMPT_RECALL, PROMPT_DECIDE, PROMPT_JUDGE)
├── llm_client.py       # Shared LLM client: API calls, thinking-tag stripping, JSON extraction
├── run_one_stage.py    # One-Stage Baseline pipeline
├── run_two_stage.py    # Two-Stage Framework pipeline
├── run_eval.py         # Evaluation script (Detection Acc, Localization Acc, P/R/F1)
├── .env                # API credentials (not tracked by git)
├── data/
│   ├── MEDEC-Partl-DataSet-with-ErrorType.csv   # Input dataset (1417 notes)
│   ├── results_one_stage_<MODEL>.csv            # One-Stage predictions
│   ├── results_two_stage_<MODEL>.csv            # Two-Stage predictions
│   └── eval_results.csv                         # Evaluation metrics
└── scripts/
    └── sample_dataset.py  # Utility to sample the dataset
```

## Prerequisites

- Python `3.10.15`
- An OpenAI-compatible LLM API endpoint

## Setup

```bash
# 1. Install Python 3.10.15 via pyenv
brew install pyenv
pyenv install 3.10.15

# 2. Create and activate the venv
~/.pyenv/versions/3.10.15/bin/python3.10 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

If `pyenv install 3.10.15` fails on macOS, install build deps first:

```bash
brew install openssl readline sqlite3 xz zlib tcl-tk
```

## Configuration

Create `src/.env` with your LLM API credentials:

```env
LLM_API_KEY=your-api-key-here
LLM_API_BASE=https://your-api-endpoint/v1
LLM_MODEL_NAME=your-model-name
```

| Variable | Description |
|---|---|
| `LLM_API_KEY` | API key for authentication |
| `LLM_API_BASE` | Base URL of the OpenAI-compatible API endpoint |
| `LLM_MODEL_NAME` | Model identifier (e.g., `DeepSeek-R1-0528`, `Qwen3.5-122B-A10B`) |

The LLM client automatically handles:
- Stripping thinking tags (`<think>`, `<thinking>`, `<reasoning>`, etc.) from reasoning models
- Robust JSON extraction with multi-layer auto-repair for malformed output
- Automatic retries (up to 3 attempts) with exponential back-off
- Configurable request timeout (default 120 s)

## Usage

Activate the virtual environment before running any script:

```bash
source .venv/bin/activate
```

### 1. One-Stage Baseline

```bash
python src/run_one_stage.py                # Quick test (10 samples)
python src/run_one_stage.py --sample 20    # Custom sample size
python src/run_one_stage.py --all           # Full dataset
python src/run_one_stage.py --all --workers 5  # 5 concurrent rows
```

### 2. Two-Stage Framework

```bash
python src/run_two_stage.py                # Quick test (10 samples)
python src/run_two_stage.py --sample 20    # Custom sample size
python src/run_two_stage.py --all           # Full dataset
python src/run_two_stage.py --all --workers 5  # 5 concurrent rows
```

### 3. Evaluation

```bash
# Evaluate both experiments
python src/run_eval.py \
  src/data/results_one_stage_Qwen3.5-122B-A10B.csv \
  src/data/results_two_stage_Qwen3.5-122B-A10B.csv

# Single experiment
python src/run_eval.py src/data/results_one_stage_Qwen3.5-122B-A10B.csv

# Custom output path & concurrency for LLM overlap checks
python src/run_eval.py src/data/results_*.csv -o my_eval.csv --workers 10
```

Output: `src/data/eval_results.csv` (default), one row per experiment.

### Robustness Features

Both pipeline scripts support:
- **Checkpoint resume** — results are appended row-by-row; on restart, already-processed Text IDs are skipped automatically.
- **Row-level concurrency** — `--workers N` (default 3) processes N rows in parallel via `ThreadPoolExecutor`.
- **Request timeout** — each LLM call has a 120 s timeout to prevent hanging.
- **Graceful error handling** — failed rows are skipped (logged) without crashing the run; re-running picks them up.

### Evaluation Metrics

| Metric | Description |
|---|---|
| Detection Accuracy | Overall accuracy of error existence prediction |
| Localization Accuracy | Accuracy including sentence-level overlap verification (LLM-judged) |
| Precision of Loc. | TP / (TP + FP) on error-present cases |
| Recall of Loc. | TP / (TP + FN) on error-present cases |
| F1-score | Harmonic mean of Precision and Recall |

Sentence overlap is determined by substring matching first; when that fails,
an LLM judge (`PROMPT_OVERLAP`) decides semantic equivalence. The evaluation
script also runs overlap checks concurrently (`--workers`, default 5).

## Rebuilding the Environment

```bash
deactivate 2>/dev/null
rm -rf .venv
~/.pyenv/versions/3.10.15/bin/python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```