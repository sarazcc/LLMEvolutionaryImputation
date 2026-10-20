from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _float_env(name: str, default: str) -> float:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        value = default
    return float(value)


def _int_env(name: str, default: str) -> int:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        value = default
    return int(value)


@dataclass(slots=True)
class Settings:
    project_root: Path
    openai_model: str
    runs_dir: Path
    max_iterations: int
    proxy_holdout_fraction: float
    proxy_seed: int
    candidate_timeout_seconds: int
    candidate_memory_limit_mb: int
    proxy_corr_y_weight: float
    proxy_corr_t_weight: float

    @classmethod
    def from_env(cls, project_root: Path | None = None) -> "Settings":
        load_dotenv()

        root = (project_root or Path.cwd()).resolve()
        runs_value = os.getenv("EVOLUTIONARY_IMPUTATION_RUNS", "runs")
        runs_dir = Path(runs_value)
        if not runs_dir.is_absolute():
            runs_dir = (root / runs_dir).resolve()

        return cls(
            project_root=root,
            openai_model=os.getenv("OPENAI_MODEL", "gpt-5.4"),
            runs_dir=runs_dir,
            max_iterations=_int_env("EVOLUTIONARY_IMPUTATION_MAX_ITERATIONS", "20"),
            proxy_holdout_fraction=_float_env(
                "EVOLUTIONARY_IMPUTATION_PROXY_HOLDOUT_FRACTION", "0.10"
            ),
            proxy_seed=_int_env("EVOLUTIONARY_IMPUTATION_PROXY_SEED", "7"),
            candidate_timeout_seconds=_int_env(
                "EVOLUTIONARY_IMPUTATION_CANDIDATE_TIMEOUT_SECONDS", "180"
            ),
            candidate_memory_limit_mb=_int_env(
                "EVOLUTIONARY_IMPUTATION_CANDIDATE_MEMORY_MB", "6144"
            ),
            proxy_corr_y_weight=_float_env("EVOLUTIONARY_IMPUTATION_PROXY_CORR_Y_WEIGHT", "2.0"),
            proxy_corr_t_weight=_float_env("EVOLUTIONARY_IMPUTATION_PROXY_CORR_T_WEIGHT", "0.5"),
        )

    def require_openai_key(self) -> None:
        if not os.getenv("OPENAI_API_KEY"):
            raise SystemExit(
                "OPENAI_API_KEY is missing. Set it in your environment or in a local .env file."
            )
