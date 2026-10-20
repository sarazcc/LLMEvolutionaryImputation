from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import PROFILE, TARGET_COLUMNS

if PROFILE == "real":
    STATIC_NUMERIC_COLUMNS = (
        "treated",
        "target_day",
        "days_to_target",
        "days_to_target_w",
        "followup_days_actual",
        "birth_year",
        "age_at_baseline",
        "age_at_month",
        "bmi_baseline",
        "weight_baseline",
        "has_hypertension",
        "has_dyslipidemia",
        "has_dm",
        "has_obesity",
        "has_ckd",
        "has_depression",
        "has_asthma",
        "has_atrial_fibrillation_flatter",
        "has_neoplasms",
        "has_chd",
        "has_atherosclerosis",
        "has_cerebrovascular_diseases",
        "has_pad",
        "has_copd",
        "cvd",
        "n_antihypertensive_drugs",
        "n_diabetes_drugs",
        "on_diabetes_drug",
        "on_lipid_lowering",
        "on_anticoagulant",
        "on_respiratory",
        "on_gastrointestinal",
        "on_antibiotic",
        "on_musculoskeletal",
        "on_corticosteroid",
        "on_thyroid_drug",
        "on_oncology_immunosuppressant",
        "on_glp1",
        "on_sglt2",
        "on_a10b_other",
        "on_a10a",
        "on_statin",
        "on_antihypertensive",
        "censored_after_target",
    )
    CATEGORICAL_COLUMNS = ("sex",)
    GROUP_MEDIAN_COLUMNS = ("sex", "has_dm", "treated", "on_glp1", "on_sglt2")
else:
    STATIC_NUMERIC_COLUMNS = (
        "birth_year",
        "age_at_month",
        "has_hypertension",
        "has_dm",
        "has_dyslipidemia",
        "has_ckd",
        "on_antihypertensive",
        "on_diabetes_drug",
        "on_statin",
        "on_oncology_immunosuppressant",
        "cvd",
        "has_asthma",
        "has_obesity",
        "has_cerebrovascular_diseases",
        "has_atherosclerosis",
        "on_glp1",
        "on_sglt2",
        "assign_glp1",
        "assign_sglt2",
        "outcome",
        "lag_outcome",
    )
    CATEGORICAL_COLUMNS = ("sex", "assign_group")
    GROUP_MEDIAN_COLUMNS = ("sex", "assign_group", "has_dm", "on_glp1", "on_sglt2")
HELPER_COLUMNS = (
    "_row_id",
    "year_month_dt",
    "month_index",
    "month_number",
    "month_sin",
    "month_cos",
)


def prepare_working_frame(masked_df: pd.DataFrame) -> pd.DataFrame:
    work = masked_df.copy()
    work["_row_id"] = np.arange(len(work))
    raw_ym = work["year_month"]
    if pd.api.types.is_numeric_dtype(raw_ym):
        # Real profile stores year_month as days-since-epoch integers.
        work["year_month_dt"] = pd.to_datetime(raw_ym, unit="D", errors="coerce")
    else:
        work["year_month_dt"] = pd.to_datetime(raw_ym, errors="coerce")
    work["month_index"] = (
        work["year_month_dt"].dt.year * 12 + work["year_month_dt"].dt.month
    )
    work["month_number"] = work["year_month_dt"].dt.month
    work["month_sin"] = np.sin(2.0 * np.pi * work["month_number"].fillna(0) / 12.0)
    work["month_cos"] = np.cos(2.0 * np.pi * work["month_number"].fillna(0) / 12.0)
    work = work.sort_values(["pat_id", "year_month_dt", "_row_id"]).reset_index(drop=True)
    return work


def build_static_feature_frame(work: pd.DataFrame) -> pd.DataFrame:
    numeric_columns = [column for column in STATIC_NUMERIC_COLUMNS if column in work.columns]
    base = work[numeric_columns + ["month_index", "month_number", "month_sin", "month_cos"]].copy()

    for column in base.columns:
        base[column] = pd.to_numeric(base[column], errors="coerce")
        base[column] = base[column].fillna(base[column].median())

    categoricals = work.loc[:, list(CATEGORICAL_COLUMNS)].fillna("missing").astype(str)
    encoded = pd.get_dummies(categoricals, prefix=list(CATEGORICAL_COLUMNS), dtype=float)
    return pd.concat([base, encoded], axis=1)


def initial_target_fill(work: pd.DataFrame) -> pd.DataFrame:
    targets = work.loc[:, list(TARGET_COLUMNS)].copy()
    patient_ids = work["pat_id"]
    forward_fill = targets.groupby(patient_ids).ffill()
    targets = targets.fillna(forward_fill)

    for column in TARGET_COLUMNS:
        group_median = work.groupby(list(GROUP_MEDIAN_COLUMNS))[column].transform("median")
        targets[column] = targets[column].fillna(group_median)
        global_median = pd.to_numeric(work[column], errors="coerce").median()
        if not pd.isna(global_median):
            targets[column] = targets[column].fillna(global_median)
        targets[column] = targets[column].fillna(0.0)

    return targets


def build_result_frame(
    original_df: pd.DataFrame,
    work: pd.DataFrame,
    imputed_targets: pd.DataFrame,
) -> pd.DataFrame:
    result = work.copy()
    result.loc[:, list(TARGET_COLUMNS)] = imputed_targets.loc[:, list(TARGET_COLUMNS)]
    result = result.sort_values("_row_id").reset_index(drop=True)
    result = result.drop(columns=[column for column in HELPER_COLUMNS if column in result.columns])
    result = result.loc[:, original_df.columns]
    return result
