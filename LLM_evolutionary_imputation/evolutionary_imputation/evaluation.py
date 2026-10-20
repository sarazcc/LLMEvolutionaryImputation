from __future__ import annotations

import ast
import math
import subprocess
import sys
import tempfile
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from tqdm.auto import tqdm

from .constants import (
    DATASET_NAMES,
    OUTCOME_COL,
    PATIENT_COL,
    PLAUSIBLE_RANGES,
    PROFILE,
    TARGET_COLUMNS,
    TIME_COL,
    TREATMENT_COL,
)
from .data import ProjectData

BANNED_IMPORT_ROOTS = {
    "builtins",
    "httpx",
    "openai",
    "os",
    "pathlib",
    "requests",
    "shutil",
    "socket",
    "subprocess",
    "urllib",
}
BANNED_CALL_NAMES = {"__import__", "compile", "eval", "exec", "input", "open"}
BANNED_ATTRIBUTE_NAMES = {
    "read_csv",
    "read_excel",
    "read_feather",
    "read_json",
    "read_parquet",
    "read_pickle",
    "to_csv",
    "to_excel",
    "to_feather",
    "to_json",
    "to_parquet",
    "to_pickle",
}


@dataclass(slots=True)
class DatasetMetrics:
    name: str
    masked_cells: int
    mae: float
    rmse: float
    bias_abs: float
    cse: float
    ac_error: float
    sc_error: float
    corr_t_error: float
    corr_y_error: float
    ovl: float
    ks: float
    sd_ratio_penalty: float
    worst_sd_ratio_penalty: float


@dataclass(slots=True)
class AggregateMetrics:
    masked_cells: int
    mae: float
    rmse: float
    bias_abs: float
    cse: float
    ac_error: float
    sc_error: float
    corr_t_error: float
    corr_y_error: float
    ovl: float
    ks: float
    sd_ratio_penalty: float
    worst_sd_ratio_penalty: float
    by_dataset: list[DatasetMetrics]


@dataclass(slots=True)
class CandidateEvaluation:
    candidate_name: str
    candidate_description: str
    candidate_path: str
    proxy: AggregateMetrics | None
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class CandidateIdentity:
    name: str
    description: str


def evaluate_candidate_proxy(
    candidate_path: Path,
    data: ProjectData,
    holdout_fraction: float,
    base_seed: int,
    timeout_seconds: int,
    memory_limit_mb: int,
    progress_desc: str | None = None,
) -> CandidateEvaluation:
    candidate = _prepare_candidate(candidate_path)
    dataset_metrics: list[DatasetMetrics] = []
    dataset_bundles = list(data.datasets.values())
    iterator = dataset_bundles
    progress_bar = None
    if progress_desc:
        progress_bar = tqdm(
            dataset_bundles,
            desc=progress_desc,
            unit="dataset",
            dynamic_ncols=True,
            leave=False,
        )
        iterator = progress_bar

    for bundle in iterator:
        canonical_index = DATASET_NAMES.index(bundle.name)
        proxy_input, holdout_mask = _build_proxy_input(
            bundle.masked_df,
            holdout_fraction=holdout_fraction,
            seed=base_seed + canonical_index * 1000,
        )
        predicted_df = _run_candidate(
            candidate_path,
            proxy_input,
            timeout_seconds=timeout_seconds,
            memory_limit_mb=memory_limit_mb,
        )
        dataset_metrics.append(
            _score_frame(
                dataset_name=bundle.name,
                input_df=proxy_input,
                reference_df=bundle.masked_df,
                predicted_df=predicted_df,
                mask_df=holdout_mask,
            )
        )

    if progress_bar is not None:
        progress_bar.close()

    return CandidateEvaluation(
        candidate_name=candidate.name,
        candidate_description=candidate.description,
        candidate_path=str(candidate_path),
        proxy=_aggregate_metrics(dataset_metrics),
    )


def materialize_candidate_datasets(
    candidate_path: Path,
    data: ProjectData,
    timeout_seconds: int,
    memory_limit_mb: int,
    progress_desc: str | None = None,
) -> dict[str, pd.DataFrame]:
    _prepare_candidate(candidate_path)
    outputs: dict[str, pd.DataFrame] = {}
    dataset_bundles = list(data.datasets.values())
    iterator = dataset_bundles
    progress_bar = None
    if progress_desc:
        progress_bar = tqdm(
            dataset_bundles,
            desc=progress_desc,
            unit="dataset",
            dynamic_ncols=True,
            leave=False,
        )
        iterator = progress_bar

    for bundle in iterator:
        outputs[bundle.name] = _run_candidate(
            candidate_path,
            bundle.masked_df,
            timeout_seconds=timeout_seconds,
            memory_limit_mb=memory_limit_mb,
        )

    if progress_bar is not None:
        progress_bar.close()

    return outputs


def try_evaluate_candidate_proxy(
    candidate_path: Path,
    data: ProjectData,
    holdout_fraction: float,
    base_seed: int,
    timeout_seconds: int,
    memory_limit_mb: int,
    progress_desc: str | None = None,
) -> CandidateEvaluation:
    try:
        return evaluate_candidate_proxy(
            candidate_path,
            data,
            holdout_fraction,
            base_seed,
            timeout_seconds,
            memory_limit_mb,
            progress_desc=progress_desc,
        )
    except Exception:
        return CandidateEvaluation(
            candidate_name=candidate_path.stem,
            candidate_description="",
            candidate_path=str(candidate_path),
            proxy=None,
            error=traceback.format_exc(),
        )


def _prepare_candidate(candidate_path: Path) -> CandidateIdentity:
    source = candidate_path.read_text()
    tree = _validate_candidate_source(source, candidate_path)
    return CandidateIdentity(
        name=_extract_string_assignment(tree, "CANDIDATE_NAME", candidate_path.stem),
        description=_extract_string_assignment(tree, "CANDIDATE_DESCRIPTION", ""),
    )


def _validate_candidate_source(source: str, candidate_path: Path) -> ast.Module:
    tree = ast.parse(source, filename=str(candidate_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BANNED_IMPORT_ROOTS:
                    raise ValueError(f"{candidate_path} imports banned module {root}.")

        if isinstance(node, ast.ImportFrom):
            if node.module is None:
                continue
            root = node.module.split(".")[0]
            if root in BANNED_IMPORT_ROOTS:
                raise ValueError(f"{candidate_path} imports banned module {root}.")

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in BANNED_CALL_NAMES:
                raise ValueError(f"{candidate_path} calls banned function {node.func.id}.")

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in BANNED_ATTRIBUTE_NAMES:
                raise ValueError(f"{candidate_path} uses banned file I/O method {node.func.attr}.")

    return tree


def _extract_string_assignment(tree: ast.Module, variable_name: str, default: str) -> str:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == variable_name:
                    try:
                        value = ast.literal_eval(node.value)
                    except (ValueError, SyntaxError):
                        return default
                    return value if isinstance(value, str) else default
    return default


def _run_candidate(
    candidate_path: Path,
    input_df: pd.DataFrame,
    timeout_seconds: int,
    memory_limit_mb: int,
) -> pd.DataFrame:
    project_root = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory(prefix="evolutionary_imputation_") as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        input_path = temp_dir / "input.pkl"
        output_path = temp_dir / "output.pkl"
        input_df.to_pickle(input_path)

        command = [
            sys.executable,
            "-m",
            "evolutionary_imputation.candidate_runner",
            "--candidate",
            str(candidate_path),
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--memory-limit-mb",
            str(memory_limit_mb),
        ]

        try:
            completed = subprocess.run(
                command,
                cwd=project_root,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"{candidate_path} exceeded the per-dataset timeout of {timeout_seconds} seconds."
            ) from exc

        if completed.returncode != 0:
            stderr = (completed.stderr or "").strip()
            stdout = (completed.stdout or "").strip()
            detail = stderr or stdout or f"process exited with code {completed.returncode}"
            if completed.returncode < 0:
                detail = f"process ended from signal {-completed.returncode}: {detail}"
            raise RuntimeError(f"{candidate_path} failed in the candidate subprocess: {detail}")

        if not output_path.exists():
            raise RuntimeError(f"{candidate_path} did not produce an output dataframe.")

        output_df = pd.read_pickle(output_path)
        if not isinstance(output_df, pd.DataFrame):
            raise TypeError("Candidate imputer must return a pandas DataFrame.")

        _validate_output_frame(input_df, output_df)
        output_df = _clamp_imputed_to_plausible(input_df, output_df)
        return output_df


def _clamp_imputed_to_plausible(
    input_df: pd.DataFrame, output_df: pd.DataFrame
) -> pd.DataFrame:
    """Clamp imputed cells (cells originally NaN in input_df) to clinically plausible
    ranges. Observed cells are left untouched — they already passed the validator.
    """
    if not PLAUSIBLE_RANGES:
        return output_df
    clamped = output_df.copy()
    for column, (lo, hi) in PLAUSIBLE_RANGES.items():
        if column not in clamped.columns or column not in input_df.columns:
            continue
        imputed_mask = input_df[column].isna().to_numpy()
        if not imputed_mask.any():
            continue
        values = pd.to_numeric(clamped[column], errors="coerce").to_numpy(dtype=float, copy=True)
        values[imputed_mask] = np.clip(values[imputed_mask], lo, hi)
        clamped[column] = values
    return clamped


def _validate_output_frame(input_df: pd.DataFrame, output_df: pd.DataFrame) -> None:
    if list(output_df.columns) != list(input_df.columns):
        raise ValueError("Candidate output must keep the same columns and order.")

    if len(output_df) != len(input_df):
        raise ValueError("Candidate output must keep the same row count.")

    protected_columns = [column for column in input_df.columns if column not in TARGET_COLUMNS]
    if not input_df.loc[:, protected_columns].equals(output_df.loc[:, protected_columns]):
        raise ValueError("Candidate changed protected columns or row order.")

    observed_mask = input_df.loc[:, list(TARGET_COLUMNS)].notna()
    if not input_df.loc[:, list(TARGET_COLUMNS)].where(observed_mask).equals(
        output_df.loc[:, list(TARGET_COLUMNS)].where(observed_mask)
    ):
        raise ValueError("Candidate changed observed target values.")

    if output_df.loc[:, list(TARGET_COLUMNS)].isna().any().any():
        raise ValueError("Candidate left missing values in the target columns.")

def _structural_errors(reference_df: pd.DataFrame, predicted_df: pd.DataFrame) -> tuple[float, float]:
    """
    Compute mean absolute errors in lag-1 autocorrelation and mean step change,
    averaged across target columns. Reference patterns come from observed (non-NaN)
    consecutive pairs in reference_df; imputed patterns from all pairs in predicted_df.
    No ground truth is used — both sides derive from the masked or imputed data only.
    """
    cols = list(TARGET_COLUMNS)
    ref_s = reference_df.sort_values([PATIENT_COL, TIME_COL])
    imp_s = predicted_df.sort_values([PATIENT_COL, TIME_COL])

    ref_ac: dict[str, list[float]] = {c: [] for c in cols}
    ref_sc_sum: dict[str, float] = {c: 0.0 for c in cols}
    ref_sc_n: dict[str, int] = {c: 0 for c in cols}
    imp_ac: dict[str, list[float]] = {c: [] for c in cols}
    imp_sc_sum: dict[str, float] = {c: 0.0 for c in cols}
    imp_sc_n: dict[str, int] = {c: 0 for c in cols}

    for _, g in ref_s.groupby(PATIENT_COL, sort=False):
        arr = g[cols].to_numpy(dtype=float)
        for ci, col in enumerate(cols):
            v = arr[:, ci]
            obs = ~np.isnan(v)
            both = obs[:-1] & obs[1:]
            n = int(both.sum())
            if n >= 3:
                c = _safe_pair_corr(v[:-1][both], v[1:][both])
                if not math.isnan(c):
                    ref_ac[col].append(c)
            if n > 0:
                ref_sc_sum[col] += float(np.abs(v[1:][both] - v[:-1][both]).sum())
                ref_sc_n[col] += n

    for _, g in imp_s.groupby(PATIENT_COL, sort=False):
        arr = g[cols].to_numpy(dtype=float)
        for ci, col in enumerate(cols):
            v = arr[:, ci]
            if len(v) >= 3:
                c = _safe_pair_corr(v[:-1], v[1:])
                if not math.isnan(c):
                    imp_ac[col].append(c)
            if len(v) >= 2:
                imp_sc_sum[col] += float(np.abs(np.diff(v)).sum())
                imp_sc_n[col] += len(v) - 1

    ac_errs, sc_errs = [], []
    for col in cols:
        if ref_ac[col] and imp_ac[col]:
            ac_errs.append(abs(float(np.mean(imp_ac[col])) - float(np.mean(ref_ac[col]))))
        if ref_sc_n[col] > 0 and imp_sc_n[col] > 0:
            sc_errs.append(abs(imp_sc_sum[col] / imp_sc_n[col] - ref_sc_sum[col] / ref_sc_n[col]))

    return (
        float(np.mean(ac_errs)) if ac_errs else float("nan"),
        float(np.mean(sc_errs)) if sc_errs else float("nan"),
    )


def _safe_pair_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or len(y) < 3:
        return float("nan")

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    if int(valid.sum()) < 3:
        return float("nan")

    x = x[valid]
    y = y[valid]
    if float(np.std(x)) <= 0.0 or float(np.std(y)) <= 0.0:
        return float("nan")

    return float(np.corrcoef(x, y)[0, 1])


def _build_proxy_input(
    masked_df: pd.DataFrame,
    holdout_fraction: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if PROFILE == "real":
        return _build_real_proxy_input(masked_df, holdout_fraction, seed)

    target_frame = masked_df.loc[:, list(TARGET_COLUMNS)]
    eligible_mask = target_frame.notna()
    rng = np.random.default_rng(seed)
    random_values = rng.random(target_frame.shape)
    holdout_mask = pd.DataFrame(
        random_values < holdout_fraction,
        index=target_frame.index,
        columns=target_frame.columns,
    ) & eligible_mask

    proxy_input = masked_df.copy()
    proxy_input.loc[:, list(TARGET_COLUMNS)] = target_frame.mask(holdout_mask)
    return proxy_input, holdout_mask


def _build_real_proxy_input(
    masked_df: pd.DataFrame,
    holdout_fraction: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Real-profile rows are a monthly panel where one observed measurement is often
    copied across adjacent rows. Hold out whole contiguous value runs so simple
    forward/backward filling cannot reconstruct proxy targets from neighbor leaks.
    """
    target_columns = list(TARGET_COLUMNS)
    holdout_mask = pd.DataFrame(False, index=masked_df.index, columns=target_columns)
    rng = np.random.default_rng(seed)

    if PATIENT_COL not in masked_df.columns or TIME_COL not in masked_df.columns:
        return _build_cellwise_proxy_input(masked_df, holdout_fraction, rng)

    sort_columns = [PATIENT_COL, TIME_COL]
    sorted_df = masked_df.sort_values(sort_columns, kind="mergesort")

    for _, patient_frame in sorted_df.groupby(PATIENT_COL, sort=False):
        for column in target_columns:
            values = pd.to_numeric(patient_frame[column], errors="coerce")
            observed = values.notna()
            if not observed.any():
                continue

            segment_start = observed.ne(observed.shift(fill_value=False))
            value_changed = values.ne(values.shift()) & observed
            segment_ids = (segment_start | value_changed).cumsum()
            observed_segments = segment_ids[observed].unique()
            if len(observed_segments) == 0:
                continue

            selected_segments = observed_segments[
                rng.random(len(observed_segments)) < holdout_fraction
            ]
            if len(selected_segments) == 0:
                continue

            selected = observed & segment_ids.isin(selected_segments)
            holdout_mask.loc[patient_frame.index[selected], column] = True

    if not holdout_mask.to_numpy().any():
        return _build_cellwise_proxy_input(masked_df, holdout_fraction, rng)

    proxy_input = masked_df.copy()
    proxy_input.loc[:, target_columns] = masked_df.loc[:, target_columns].mask(holdout_mask)
    return proxy_input, holdout_mask


def _build_cellwise_proxy_input(
    masked_df: pd.DataFrame,
    holdout_fraction: float,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    target_frame = masked_df.loc[:, list(TARGET_COLUMNS)]
    eligible_mask = target_frame.notna()
    random_values = rng.random(target_frame.shape)
    holdout_mask = pd.DataFrame(
        random_values < holdout_fraction,
        index=target_frame.index,
        columns=target_frame.columns,
    ) & eligible_mask

    proxy_input = masked_df.copy()
    proxy_input.loc[:, list(TARGET_COLUMNS)] = target_frame.mask(holdout_mask)
    return proxy_input, holdout_mask


def _score_frame(
    dataset_name: str,
    input_df: pd.DataFrame,
    reference_df: pd.DataFrame,
    predicted_df: pd.DataFrame,
    mask_df: pd.DataFrame,
) -> DatasetMetrics:
    masked_cells = int(mask_df.to_numpy().sum())
    if masked_cells == 0:
        raise ValueError(f"{dataset_name} produced an empty evaluation mask.")

    mae, rmse, bias_abs = _pointwise_error_metrics(
        reference_df=reference_df,
        predicted_df=predicted_df,
        mask_df=mask_df,
    )
    cse = _consecutive_step_error(input_df, reference_df, predicted_df)
    ac_error, sc_error = _structural_errors(reference_df, predicted_df)
    corr_t_error, corr_y_error = _correlation_errors(reference_df, predicted_df)
    ovl, ks, sd_ratio_penalty, worst_sd_ratio_penalty = _distribution_match(
        input_df, predicted_df
    )
    return DatasetMetrics(
        name=dataset_name,
        masked_cells=masked_cells,
        mae=mae,
        rmse=rmse,
        bias_abs=bias_abs,
        cse=cse,
        ac_error=ac_error,
        sc_error=sc_error,
        corr_t_error=corr_t_error,
        corr_y_error=corr_y_error,
        ovl=ovl,
        ks=ks,
        sd_ratio_penalty=sd_ratio_penalty,
        worst_sd_ratio_penalty=worst_sd_ratio_penalty,
    )


def _pointwise_error_metrics(
    reference_df: pd.DataFrame,
    predicted_df: pd.DataFrame,
    mask_df: pd.DataFrame,
) -> tuple[float, float, float]:
    if PROFILE == "real":
        return _real_normalized_pointwise_error_metrics(reference_df, predicted_df, mask_df)

    reference_values = reference_df.loc[:, list(TARGET_COLUMNS)].where(mask_df)
    predicted_values = predicted_df.loc[:, list(TARGET_COLUMNS)].where(mask_df)
    errors = (predicted_values - reference_values).stack()
    return (
        float(errors.abs().mean()),
        float(np.sqrt(np.mean(np.square(errors)))),
        float(abs(errors.mean())),
    )


def _real_normalized_pointwise_error_metrics(
    reference_df: pd.DataFrame,
    predicted_df: pd.DataFrame,
    mask_df: pd.DataFrame,
) -> tuple[float, float, float]:
    """
    Real-profile targets use different clinical units. Normalize each target's
    holdout errors by its observed SD before averaging, so columns do
    not dominate other columns purely because of scale.
    """
    target_mae: list[float] = []
    target_rmse: list[float] = []
    target_bias: list[float] = []

    for column in TARGET_COLUMNS:
        mask = mask_df[column]
        reference = pd.to_numeric(reference_df.loc[mask, column], errors="coerce")
        predicted = pd.to_numeric(predicted_df.loc[mask, column], errors="coerce")
        valid = reference.notna() & predicted.notna()
        if not valid.any():
            continue

        scale = _real_target_scale(reference_df[column])
        errors = (predicted.loc[valid] - reference.loc[valid]).to_numpy(dtype=float) / scale
        target_mae.append(float(np.mean(np.abs(errors))))
        target_rmse.append(float(np.sqrt(np.mean(np.square(errors)))))
        target_bias.append(float(np.mean(errors)))

    if not target_mae:
        return float("nan"), float("nan"), float("nan")

    return (
        float(np.mean(target_mae)),
        float(np.mean(target_rmse)),
        float(np.mean(np.abs(target_bias))),
    )


def _real_target_scale(values: pd.Series) -> float:
    observed = pd.to_numeric(values, errors="coerce")
    observed = observed[np.isfinite(observed)]
    if len(observed) >= 2:
        sd = float(observed.std(ddof=1))
        if math.isfinite(sd) and sd > 0.0:
            return sd

    if len(observed) >= 4:
        iqr = float(observed.quantile(0.75) - observed.quantile(0.25))
        robust_sd = iqr / 1.349 if iqr > 0.0 else float("nan")
        if math.isfinite(robust_sd) and robust_sd > 0.0:
            return robust_sd

    return 1.0


def _aggregate_metrics(dataset_metrics: list[DatasetMetrics]) -> AggregateMetrics:
    masked_cells = sum(metric.masked_cells for metric in dataset_metrics)
    weighted_mae = sum(metric.mae * metric.masked_cells for metric in dataset_metrics) / masked_cells
    weighted_mse = (
        sum((metric.rmse**2) * metric.masked_cells for metric in dataset_metrics) / masked_cells
    )
    weighted_bias = sum(metric.bias_abs * metric.masked_cells for metric in dataset_metrics) / masked_cells
    cse_vals = [m.cse for m in dataset_metrics if not math.isnan(m.cse)]
    ac_vals = [m.ac_error for m in dataset_metrics if not math.isnan(m.ac_error)]
    sc_vals = [m.sc_error for m in dataset_metrics if not math.isnan(m.sc_error)]
    corr_t_vals = [m.corr_t_error for m in dataset_metrics if not math.isnan(m.corr_t_error)]
    corr_y_vals = [m.corr_y_error for m in dataset_metrics if not math.isnan(m.corr_y_error)]
    ovl_vals = [m.ovl for m in dataset_metrics if not math.isnan(m.ovl)]
    ks_vals = [m.ks for m in dataset_metrics if not math.isnan(m.ks)]
    sd_vals = [m.sd_ratio_penalty for m in dataset_metrics if not math.isnan(m.sd_ratio_penalty)]
    worst_sd_vals = [
        m.worst_sd_ratio_penalty
        for m in dataset_metrics
        if not math.isnan(m.worst_sd_ratio_penalty)
    ]
    return AggregateMetrics(
        masked_cells=masked_cells,
        mae=float(weighted_mae),
        rmse=float(math.sqrt(weighted_mse)),
        bias_abs=float(weighted_bias),
        cse=float(np.mean(cse_vals)) if cse_vals else float("nan"),
        ac_error=float(np.mean(ac_vals)) if ac_vals else float("nan"),
        sc_error=float(np.mean(sc_vals)) if sc_vals else float("nan"),
        corr_t_error=float(np.mean(corr_t_vals)) if corr_t_vals else float("nan"),
        corr_y_error=float(np.mean(corr_y_vals)) if corr_y_vals else float("nan"),
        ovl=float(np.mean(ovl_vals)) if ovl_vals else float("nan"),
        ks=float(np.mean(ks_vals)) if ks_vals else float("nan"),
        sd_ratio_penalty=float(np.mean(sd_vals)) if sd_vals else float("nan"),
        worst_sd_ratio_penalty=float(np.max(worst_sd_vals)) if worst_sd_vals else float("nan"),
        by_dataset=dataset_metrics,
    )


def _consecutive_step_error(
    input_df: pd.DataFrame,
    reference_df: pd.DataFrame,
    predicted_df: pd.DataFrame,
) -> float:
    cols = list(TARGET_COLUMNS)
    raw_s = input_df.sort_values([PATIENT_COL, TIME_COL])
    ref_s = reference_df.sort_values([PATIENT_COL, TIME_COL])
    pred_s = predicted_df.sort_values([PATIENT_COL, TIME_COL])

    errs: list[float] = []
    for patient_id, raw_group in raw_s.groupby(PATIENT_COL, sort=False):
        ref_group = ref_s.loc[raw_group.index, cols]
        pred_group = pred_s.loc[raw_group.index, cols]
        raw_arr = raw_group[cols].to_numpy(dtype=float)
        ref_arr = ref_group.to_numpy(dtype=float)
        pred_arr = pred_group.to_numpy(dtype=float)

        if len(raw_arr) < 2:
            continue

        transitions = np.isnan(raw_arr[1:, :]) & ~np.isnan(raw_arr[:-1, :])
        if not transitions.any():
            continue

        ref_vals = ref_arr[1:, :][transitions]
        pred_vals = pred_arr[1:, :][transitions]
        valid = np.isfinite(ref_vals) & np.isfinite(pred_vals)
        if valid.any():
            errs.extend(np.abs(pred_vals[valid] - ref_vals[valid]).tolist())

    return float(np.mean(errs)) if errs else float("nan")


def _correlation_errors(reference_df: pd.DataFrame, predicted_df: pd.DataFrame) -> tuple[float, float]:
    corr_t_errors: list[float] = []
    corr_y_errors: list[float] = []

    for column in TARGET_COLUMNS:
        if column not in reference_df.columns or column not in predicted_df.columns:
            continue

        ref_corr_t = reference_df[TREATMENT_COL].corr(reference_df[column])
        pred_corr_t = predicted_df[TREATMENT_COL].corr(predicted_df[column])
        if pd.notna(ref_corr_t) and pd.notna(pred_corr_t):
            corr_t_errors.append(abs(float(pred_corr_t) - float(ref_corr_t)))

        if column != OUTCOME_COL:
            ref_corr_y = reference_df[OUTCOME_COL].corr(reference_df[column])
            pred_corr_y = predicted_df[OUTCOME_COL].corr(predicted_df[column])
            if pd.notna(ref_corr_y) and pd.notna(pred_corr_y):
                corr_y_errors.append(abs(float(pred_corr_y) - float(ref_corr_y)))

    return (
        float(np.mean(corr_t_errors)) if corr_t_errors else float("nan"),
        float(np.mean(corr_y_errors)) if corr_y_errors else float("nan"),
    )


def _distribution_match(
    input_df: pd.DataFrame,
    predicted_df: pd.DataFrame,
    bins: int = 50,
    min_samples: int = 5,
) -> tuple[float, float, float, float]:
    """
    GT-free distribution check per target column. Reference = observed (non-NaN)
    cells in input_df; imputed sample = predicted_df values where input_df was NaN.
    Returns (mean OVL, mean KS statistic, mean SD-ratio penalty, worst
    SD-ratio penalty) over columns with enough data. OVL ↑ (1 = identical),
    KS ↓ (0 = identical), SD-ratio penalty ↓ (0 = imputed SD within
    0.5x..1.5x observed SD).
    """
    ovl_vals: list[float] = []
    ks_vals: list[float] = []
    sd_ratio_penalties: list[float] = []

    for column in TARGET_COLUMNS:
        if column not in input_df.columns or column not in predicted_df.columns:
            continue

        observed_mask = input_df[column].notna().to_numpy()
        if not observed_mask.any() or observed_mask.all():
            continue

        obs = pd.to_numeric(input_df[column], errors="coerce").to_numpy()
        imp = pd.to_numeric(predicted_df[column], errors="coerce").to_numpy()
        obs = obs[observed_mask]
        imp = imp[~observed_mask]
        obs = obs[np.isfinite(obs)]
        imp = imp[np.isfinite(imp)]
        if len(obs) < min_samples or len(imp) < min_samples:
            continue

        ovl_vals.append(_overlap_coefficient(obs, imp, bins=bins))
        ks_vals.append(float(ks_2samp(obs, imp).statistic))
        sd_ratio_penalty = _sd_ratio_penalty(obs, imp)
        if not math.isnan(sd_ratio_penalty):
            sd_ratio_penalties.append(sd_ratio_penalty)

    return (
        float(np.nanmean(ovl_vals)) if ovl_vals else float("nan"),
        float(np.mean(ks_vals)) if ks_vals else float("nan"),
        float(np.mean(sd_ratio_penalties)) if sd_ratio_penalties else float("nan"),
        float(np.max(sd_ratio_penalties)) if sd_ratio_penalties else float("nan"),
    )


def _sd_ratio_penalty(
    observed: np.ndarray,
    imputed: np.ndarray,
    low: float = 0.5,
    high: float = 1.5,
) -> float:
    observed_sd = float(np.std(observed, ddof=1)) if len(observed) > 1 else float("nan")
    imputed_sd = float(np.std(imputed, ddof=1)) if len(imputed) > 1 else float("nan")
    if (
        not math.isfinite(observed_sd)
        or not math.isfinite(imputed_sd)
        or observed_sd <= 0.0
        or imputed_sd < 0.0
    ):
        return float("nan")

    ratio = imputed_sd / observed_sd
    if ratio < low:
        return float((low - ratio) / low)
    if ratio > high:
        return float((ratio - high) / high)
    return 0.0


def _overlap_coefficient(a: np.ndarray, b: np.ndarray, bins: int) -> float:
    lo = float(min(a.min(), b.min()))
    hi = float(max(a.max(), b.max()))
    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        return float("nan")

    edges = np.linspace(lo, hi, bins + 1)
    pa, _ = np.histogram(a, bins=edges)
    pb, _ = np.histogram(b, bins=edges)
    sa = pa.sum()
    sb = pb.sum()
    if sa == 0 or sb == 0:
        return float("nan")

    pa = pa / sa
    pb = pb / sb
    return float(np.minimum(pa, pb).sum())
