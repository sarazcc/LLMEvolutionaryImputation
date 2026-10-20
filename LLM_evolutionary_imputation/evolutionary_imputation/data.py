from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

from .constants import DATASET_NAMES, MASKED_PATH_RELATIVE

# Columns that are dropped at load time.
LEAK_COLUMNS = (
    "outcome_mu_obs",
    "outcome_eps_main",
    "outcome_eps_spike",
    "Y0",
    "Y1",
)


@dataclass(slots=True)
class DatasetBundle:
    name: str
    masked_df: pd.DataFrame


@dataclass(slots=True)
class ProjectData:
    datasets: dict[str, DatasetBundle]


def load_project_data(
    project_root: Path,
    progress_desc: str | None = None,
    datasets_filter: list[str] | None = None,
) -> ProjectData:
    datasets_dir = project_root / "datasets"

    if datasets_filter is not None:
        invalid = [name for name in datasets_filter if name not in DATASET_NAMES]
        if invalid:
            raise ValueError(
                f"Unknown dataset(s) {invalid}. Valid choices are {list(DATASET_NAMES)}."
            )
        dataset_names = list(datasets_filter)
    else:
        dataset_names = list(DATASET_NAMES)
    iterator = dataset_names
    progress_bar = None
    if progress_desc:
        progress_bar = tqdm(
            dataset_names,
            desc=progress_desc,
            unit="dataset",
            dynamic_ncols=True,
            leave=False,
        )
        iterator = progress_bar

    bundles: dict[str, DatasetBundle] = {}
    for name in iterator:
        masked_path = datasets_dir / MASKED_PATH_RELATIVE.format(name=name)
        masked_df = pd.read_csv(masked_path)
        masked_df = masked_df.drop(
            columns=[c for c in LEAK_COLUMNS if c in masked_df.columns]
        )
        bundles[name] = DatasetBundle(name=name, masked_df=masked_df)

    if progress_bar is not None:
        progress_bar.close()

    return ProjectData(datasets=bundles)
