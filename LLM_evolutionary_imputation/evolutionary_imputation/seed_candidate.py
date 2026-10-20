from __future__ import annotations

import pandas as pd

from evolutionary_imputation.candidate_helpers import (
    build_result_frame,
    initial_target_fill,
    prepare_working_frame,
)

CANDIDATE_NAME = "seed_patient_fill_v1"
CANDIDATE_DESCRIPTION = "Within-patient ffill with group-median fallback."


def impute(masked_df: pd.DataFrame) -> pd.DataFrame:
    work = prepare_working_frame(masked_df)
    targets = initial_target_fill(work)
    return build_result_frame(masked_df, work, targets)
