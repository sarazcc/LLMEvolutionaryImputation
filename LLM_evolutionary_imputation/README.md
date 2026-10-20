# Evolutionary Imputation

LLM-driven evolutionary search for tabular imputers. The search loop is blind to ground truth: candidates are scored on a self-supervised proxy built by hiding extra observed cells.

Two profiles:

- `synthvar` (default): imputes `SynthVar1` to `SynthVar10` on the semi-synthetic FIRE benchmark at 30% / 50% / 80% MNAR missingness.
- `real`: imputes `hba1c`, `weight`, `bp_syst_mean`, `bp_diast_mean`, `ldl`, `hdl`, `egfr`, and `diff_weight` on the BMI/GLP1 follow-up cohort.

The active profile is auto-detected from `--dataset` (it is `real` if and only if `--dataset real` is passed), or you can set `EVOLUTIONARY_IMPUTATION_PROFILE` explicitly.

## Data layout

`synthvar` profile expects:

- `datasets/miss30/synthetics.csv`
- `datasets/miss50/synthetics.csv`
- `datasets/miss80/synthetics.csv`

`real` profile expects:

- `datasets/real.csv`

## Setup

```bash
.venv/bin/pip install -r requirements.txt
```

Required environment variable: `OPENAI_API_KEY`.

For an OpenAI model (default), set `OPENAI_API_KEY` to a real OpenAI key and leave the defaults below. The OpenAI Python SDK is also used as a universal client for any OpenAI-compatible endpoint (vLLM, OpenRouter, llama.cpp server, etc.). To run an open-source model served by such an endpoint, set:

- `OPENAI_BASE_URL` → the alternative server URL
- `OPENAI_API_MODE=chat` → use Chat Completions
- `OPENAI_MODEL` → the model name exposed by that server
- `OPENAI_API_KEY` → whatever credential the server expects (a dummy value if none)

Optional environment variables (defaults shown):

- `OPENAI_MODEL=gpt-5.4`
- `OPENAI_API_MODE=responses`
- `EVOLUTIONARY_IMPUTATION_RUNS=./runs`
- `EVOLUTIONARY_IMPUTATION_MAX_ITERATIONS=20`
- `EVOLUTIONARY_IMPUTATION_PROXY_HOLDOUT_FRACTION=0.10`
- `EVOLUTIONARY_IMPUTATION_PROXY_SEED=7`
- `EVOLUTIONARY_IMPUTATION_PROXY_CORR_Y_WEIGHT=2.0`
- `EVOLUTIONARY_IMPUTATION_PROXY_CORR_T_WEIGHT=0.5`
- `EVOLUTIONARY_IMPUTATION_CANDIDATE_TIMEOUT_SECONDS=180`
- `EVOLUTIONARY_IMPUTATION_CANDIDATE_MEMORY_MB=6144`

## Run

Synthvar:

```bash
.venv/bin/python -m evolutionary_imputation.cli search --dataset miss80 --iterations 20
```

Real:

```bash
.venv/bin/python -m evolutionary_imputation.cli search --dataset real --iterations 20
```

Each run creates a fresh timestamped folder under `runs/` containing:

- the generated candidate files
- per-iteration JSON records
- `history.jsonl`
- `best_candidate.py`
- `best_record.json`
- `<dataset>_imputed.csv` (e.g. `miss80_imputed.csv`)
- `imputation_summary.json`

Selection minimizes:

```text
RMSE + EVOLUTIONARY_IMPUTATION_PROXY_CORR_Y_WEIGHT * corr_y_error + EVOLUTIONARY_IMPUTATION_PROXY_CORR_T_WEIGHT * corr_t_error
```

`MAE` is reported as a diagnostic. 

## Candidate interface

A candidate is a Python module with:

```python
CANDIDATE_NAME = "short_name"
CANDIDATE_DESCRIPTION = "one sentence"

def impute(masked_df):
    ...
    return imputed_df
```


Candidate execution is isolated in a child Python process with the configured timeout and memory cap. A failing candidate is recorded and the search continues.
