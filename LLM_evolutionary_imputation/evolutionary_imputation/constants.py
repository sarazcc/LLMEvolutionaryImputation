from __future__ import annotations

import os
import sys

PROFILE_ENV_VAR = "EVOLUTIONARY_IMPUTATION_PROFILE"


def _detect_profile() -> str:
    explicit = os.environ.get(PROFILE_ENV_VAR, "").strip().lower()
    if explicit in {"real", "synthvar"}:
        return explicit

    argv = sys.argv
    for index, arg in enumerate(argv):
        if arg == "--dataset" and index + 1 < len(argv):
            return "real" if argv[index + 1].strip() == "real" else "synthvar"
        if arg.startswith("--dataset=") and arg.split("=", 1)[1].strip() == "real":
            return "real"
    return "synthvar"


PROFILE = _detect_profile()
IMPUTE_OUTCOME = PROFILE == "real"
# Persist the detected profile so child processes (e.g. candidate_runner
# launched via subprocess.run) re-detect the same profile.
os.environ[PROFILE_ENV_VAR] = PROFILE

# CLI choices accept every profile's datasets; the active profile narrows the
# loaded set.
CLI_DATASET_NAMES = ("miss30", "miss50", "miss80", "real")

PATIENT_COL = "pat_id"
TIME_COL = "year_month"

if PROFILE == "real":
    REAL_TARGET_COLUMNS = (
        "hba1c",
        "weight",
        "bp_syst_mean",
        "bp_diast_mean",
        "ldl",
        "hdl",
        "egfr",
    )
    REAL_OUTCOME_TARGET_COLUMN = "diff_weight"
    DATASET_NAMES = ("real",)
    TARGET_COLUMNS = (*REAL_TARGET_COLUMNS, REAL_OUTCOME_TARGET_COLUMN)
    TREATMENT_COL = "treated"
    OUTCOME_COL = REAL_OUTCOME_TARGET_COLUMN
    MASKED_PATH_RELATIVE = "real.csv"
    # Hard clinical-plausibility bounds for the real EHR cohort. Imputed cells are
    # clamped into these ranges as a final safety net, so candidates can never emit
    # negative weights, etc. Bounds are deliberately wide so they only catch nonsense, not legitimate extremes.
    PLAUSIBLE_RANGES: dict[str, tuple[float, float]] = {
        "hba1c": (3.0, 20.0),            # %
        "weight": (25.0, 300.0),         # kg
        "bp_syst_mean": (50.0, 260.0),   # mmHg
        "bp_diast_mean": (20.0, 180.0),  # mmHg
        "ldl": (0.1, 15.0),              # mmol/L
        "hdl": (0.1, 10.0),              # mmol/L
        "egfr": (1.0, 250.0),            # mL/min/1.73m^2
        "diff_weight": (-200.0, 200.0),  # kg change from baseline
    }
else:
    DATASET_NAMES = ("miss30", "miss50", "miss80")
    TARGET_COLUMNS = tuple(f"SynthVar{i}" for i in range(1, 11))
    TREATMENT_COL = "assign_glp1"
    OUTCOME_COL = "outcome"
    MASKED_PATH_RELATIVE = "{name}/synthetics.csv"
    # Synthvar targets are normalized synthetic variables with no physical meaning,
    # so no clinical plausibility bounds apply.
    PLAUSIBLE_RANGES = {}
