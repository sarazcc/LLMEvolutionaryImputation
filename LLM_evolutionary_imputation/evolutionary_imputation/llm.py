from __future__ import annotations

import os
import re

from openai import NotFoundError, OpenAI

from .constants import (
    IMPUTE_OUTCOME,
    OUTCOME_COL,
    PROFILE,
    TARGET_COLUMNS,
)

_SYNTHVAR_SYSTEM_PROMPT = """
You improve Python imputation code for a blind evolutionary search loop.

You must obey these rules:
- Only use the dataframe passed into impute(masked_df).
- Only impute SynthVar1 to SynthVar10.
- Never alter non-target columns.
- Never alter already observed target values.
- When imputing at row `(pat_id=i, year_month=t)`, do not read `outcome`, `lag_outcome`, or any SynthVar value at year_month > t.
- Do not perform file I/O, network I/O, or subprocess calls.
- Do not loop over missing rows and compare them one by one against all observed rows.
- Keep runtime reasonable on six-figure-row datasets.
- Return only Python source code for a complete module.

The selection score (lower is better) is
    s = RMSE + lambda_Y * corr_y_error + lambda_T * corr_t_error
on extra-hidden observed SynthVar cells, where corr_y_error and corr_t_error are
absolute drifts of (target, outcome) and (target, treatment) correlations between
observed and imputed data. MAE is reported as a diagnostic but is not part of the
selection score.

Proxy metrics are computed only from the masked input and extra-hidden observed
target cells.

Prioritize methods that lower RMSE while keeping correlation drift small. Do not
chase smoother trajectories at the cost of much worse holdout RMSE, and avoid
candidate behavior that noticeably distorts outcome or treatment correlations.
""".strip()


_REAL_TARGETS_PHRASE = ", ".join(TARGET_COLUMNS)
_REAL_OUTCOME_TARGET_CLAUSE = (
    f"- `{OUTCOME_COL}` is included in TARGET_COLUMNS for this run; impute only its "
    "originally missing cells and never overwrite observed outcome values.\n"
    if IMPUTE_OUTCOME
    else ""
)

_REAL_COHORT_CONTEXT = """
Real target-trial context:
- Eligible cohort: adults with confirmed type 2 diabetes from an active-comparator
  target-trial emulation of first second-line treatment.
- Treatment strategies: initiate GLP-1 receptor agonist vs initiate SGLT2 inhibitor;
  continuation is intended over the 12-month follow-up.
- Assignment/emulation: patients are classified by their observed first GLP-1/SGLT2
  prescription at baseline; `treated` is the GLP-1-vs-SGLT2 strategy indicator.
- Eligibility/timing: index date is first GLP-1 or SGLT2 prescription; patients have
  at least one BMI measurement in the 365 days before initiation and at least two BMI
  measurements in the 390-day follow-up window.
- Follow-up grid: outcomes and repeated measures are aligned to 30-day target dates
  from baseline through day 390; `target_day` is the grid day, while `days_to_target`
  and `days_to_target_w` are measurement-window offsets for BMI and weight.
- Baseline confounders are from the index month. Key confounders subject to MNAR
  missingness include HbA1c, eGFR, lipids, and blood pressure.
- Primary estimand context: per-protocol effect of GLP-1 initiation/continuation vs
  SGLT2 initiation/continuation on 12-month body-weight change. Per-protocol deviation
  and outcome non-measurement are handled downstream using IPC weights.
- `diff_weight` is the body-weight change outcome and is included in TARGET_COLUMNS;
  impute it with extra caution, never overwriting observed values.
""".strip()


_REAL_SYSTEM_PROMPT = f"""
You improve Python imputation code for a blind evolutionary search loop.

You must obey these rules:
- Only use the dataframe passed into impute(masked_df).
- Only impute the target columns: {_REAL_TARGETS_PHRASE}.
  Import the canonical list as `from evolutionary_imputation.constants import TARGET_COLUMNS` —
  do NOT hardcode SynthVar1..SynthVar10; those columns do not exist on this dataset.
{_REAL_OUTCOME_TARGET_CLAUSE.rstrip()}
- Never alter non-target columns.
- Never alter already observed target values.
- When imputing at row `(pat_id=i, year_month=t)`, do not read any target value at year_month > t.
- Do not perform file I/O, network I/O, or subprocess calls.
- Do not loop over missing rows and compare them one by one against all observed rows.
- Keep runtime reasonable on six-figure-row datasets.
- Return only Python source code for a complete module.

The selection score (lower is better) is
    s = RMSE + lambda_Y * corr_y_error + lambda_T * corr_t_error
on extra-hidden observed target cells, where corr_y_error and corr_t_error are
absolute drifts of (target, `{OUTCOME_COL}`) and (target, `treated`) correlations
between observed and imputed data. MAE is reported as a diagnostic but is not
part of the selection score.

Proxy metrics are computed only from the masked input and extra-hidden observed
target cells. Proxy MAE/RMSE are normalized target-by-target by observed SD before
averaging, so weight/BP do not dominate hba1c/lipid columns just because of units.

{_REAL_COHORT_CONTEXT}

Prioritize methods that lower RMSE while keeping correlation drift small. Do not
chase smoother trajectories at the cost of much worse holdout RMSE, and avoid
candidate behavior that noticeably distorts outcome or treatment correlations.
""".strip()


def get_system_prompt() -> str:
    if PROFILE == "real":
        return _REAL_SYSTEM_PROMPT
    return _SYNTHVAR_SYSTEM_PROMPT


def build_candidate_prompt(
    iteration: int,
    best_code: str,
    proxy_summary: str,
    recent_feedback: str,
    dataset_names: list[str] | tuple[str, ...],
) -> str:
    if PROFILE == "real":
        return _build_real_candidate_prompt(
            iteration, best_code, proxy_summary, recent_feedback, dataset_names
        )
    datasets_line = ", ".join(dataset_names)
    selection_lines = (
        "- Selection score (lower is better): s = RMSE + lambda_Y * corr_y_error\n"
        "      + lambda_T * corr_t_error, where corr_*_error are absolute drifts of\n"
        "      (target, outcome) and (target, treatment) correlations between observed\n"
        "      and imputed data"
    )
    method_tips = (
        "Favor robust, vectorized imputers that minimize holdout RMSE while keeping\n"
        "correlation drift small. MAE is reported as a diagnostic only.\n"
        "Concretely consider:\n"
        "  - tree-based regressors (RandomForest, ExtraTrees, GradientBoosting) with `n_jobs=1`\n"
        "  - ridge/elastic-net with engineered interaction or lag features\n"
        "  - within-patient ffill for past-only temporal smoothing\n"
    )
    return f"""
Write a new candidate module for iteration {iteration}.

Interface:

```python
CANDIDATE_NAME = "short_name"
CANDIDATE_DESCRIPTION = "one sentence"

def impute(masked_df):
    ...
    return imputed_df
```

You may import:
- numpy
- pandas
- sklearn
- scipy
- evolutionary_imputation.constants
- evolutionary_imputation.candidate_helpers

Project context:
    - Dataset: {datasets_line}
    - Targets: SynthVar1 to SynthVar10
    {selection_lines}
    - The search only uses the masked dataframe and those proxy holdout labels
    - Do not introduce spurious outcome-correlation inflation just to improve pointwise fit

Current best proxy summary:
{proxy_summary}

Recent feedback:
{recent_feedback}

Current best code:
```python
{best_code}
```

Focus on a real algorithmic improvement, not cosmetic edits.
{method_tips}Avoid candidates that fit missing targets by leaning so hard on outcome-linked signal that
they distort the observed treatment/outcome correlation structure.
Avoid row-wise nearest-neighbor scans, nested data-dependent loops, and any algorithm that scales quadratically with the number of rows.
Return only Python source code.
""".strip()


def _build_real_candidate_prompt(
    iteration: int,
    best_code: str,
    proxy_summary: str,
    recent_feedback: str,
    dataset_names: list[str] | tuple[str, ...],
) -> str:
    datasets_line = ", ".join(dataset_names)
    targets_line = _REAL_TARGETS_PHRASE
    selection_lines = (
        "- Selection score (lower is better): s = RMSE + lambda_Y * corr_y_error\n"
        "      + lambda_T * corr_t_error, with target-normalized RMSE on extra-hidden\n"
        "      observed target cells and corr_*_error the absolute drifts of\n"
        "      (target, outcome) and (target, treatment) correlations between observed\n"
        "      and imputed data"
    )
    method_tips = (
        "Favor robust, vectorized imputers that minimize holdout RMSE while keeping\n"
        "correlation drift small. MAE is reported as a diagnostic only.\n"
    )
    return f"""
Write a new candidate module for iteration {iteration}.

Interface:

```python
CANDIDATE_NAME = "short_name"
CANDIDATE_DESCRIPTION = "one sentence"

def impute(masked_df):
    ...
    return imputed_df
```

You may import:
- numpy
- pandas
- sklearn
- scipy
- evolutionary_imputation.constants  (use TARGET_COLUMNS, PATIENT_COL, TIME_COL — do NOT hardcode SynthVar*)
- evolutionary_imputation.candidate_helpers

Project context (REAL EHR profile):
    - Dataset: {datasets_line} (BMI/GLP1 follow-up cohort)
    - Targets: {targets_line}
    - Treatment column: `treated` (0/1). Outcome column: `{OUTCOME_COL}`.
    - `pat_id` and `year_month` are the patient/time keys; year_month is stored as a
      days-since-epoch integer (parse with pd.to_datetime(..., unit="D") if you need dates,
      or just rely on numeric ordering).
    - Target-trial emulation: adults with T2DM initiating GLP-1 or SGLT2 as first
      second-line therapy; index date is first GLP-1/SGLT2 prescription.
    - Eligibility/timing: at least one BMI in the 365 days before index and at least
      two BMI measurements in the 390-day follow-up; repeated outcomes are aligned to
      30-day target dates from baseline through day 390.
    - Useful timing columns: `target_day` gives the 30-day grid; `days_to_target` and
      `days_to_target_w` give BMI/weight measurement-window offsets from each target day.
    - Baseline confounders come from the index month; HbA1c, eGFR, lipids, and BP are
      key MNAR-prone eligibility/confounding variables.
    - Per-protocol deviation and outcome non-measurement are handled downstream with IPCW;
      preserve treatment/outcome relationships rather than using them to overfit imputations.
    {selection_lines}
    - Proxy pointwise errors are normalized target-by-target by observed SD before averaging
    - The search only uses the masked dataframe and those proxy holdout labels
    - Do not introduce spurious outcome-correlation inflation just to improve pointwise fit

Current best proxy summary:
{proxy_summary}

Recent feedback:
{recent_feedback}

Current best code:
```python
{best_code}
```

Focus on a real algorithmic improvement, not cosmetic edits.
{method_tips}Avoid candidates that fit missing targets by leaning so hard on outcome-linked signal that
they distort the observed treatment/outcome correlation structure.
Avoid row-wise nearest-neighbor scans, nested data-dependent loops, and any algorithm that scales quadratically with the number of rows.
Return only Python source code.
""".strip()


def generate_candidate_code(model: str, prompt: str) -> str:
    client = OpenAI()
    api_mode = os.getenv("OPENAI_API_MODE", "responses").strip().lower()
    messages = [
        {"role": "system", "content": get_system_prompt()},
        {"role": "user", "content": prompt},
    ]

    try:
        if api_mode == "chat":
            response = client.chat.completions.create(
                model=model,
                messages=messages,
            )
            text = response.choices[0].message.content or ""
        elif api_mode == "responses":
            response = client.responses.create(
                model=model,
                input=messages,
                store=False,
            )
            text = response.output_text
        else:
            raise ValueError(
                "OPENAI_API_MODE must be either 'responses' or 'chat'. "
                f"Got: {api_mode!r}."
            )
    except NotFoundError as exc:
        raise RuntimeError(
            f"Model {model!r} was not found by the configured OpenAI-compatible endpoint. "
            "For an open-source model served by a local or alternative endpoint, set "
            "OPENAI_BASE_URL to that server, OPENAI_API_MODE=chat if it does not support "
            "the Responses API, and OPENAI_MODEL to the model name exposed by that server."
        ) from exc

    text = text.strip()
    if not text:
        raise ValueError("The model returned an empty response.")

    fenced = re.fullmatch(r"```python\s*(.*?)\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()

    return text.rstrip() + "\n"
