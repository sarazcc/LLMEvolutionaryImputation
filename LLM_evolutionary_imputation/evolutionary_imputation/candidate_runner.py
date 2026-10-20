from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd

try:
    import resource
except ImportError: 
    resource = None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a candidate imputer in an isolated process.")
    parser.add_argument("--candidate", required=True, help="Path to the candidate module")
    parser.add_argument("--input", required=True, help="Pickled input dataframe")
    parser.add_argument("--output", required=True, help="Pickled output dataframe")
    parser.add_argument(
        "--memory-limit-mb",
        type=int,
        default=0,
        help="Soft process memory limit in MB. Use 0 to disable the limit.",
    )
    args = parser.parse_args(argv)

    candidate_path = Path(args.candidate).resolve()
    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()

    _apply_memory_limit(args.memory_limit_mb)

    input_df = pd.read_pickle(input_path)
    module = _load_candidate_module(candidate_path)
    output_df = module.impute(input_df.copy(deep=True))
    if not isinstance(output_df, pd.DataFrame):
        raise TypeError("Candidate imputer must return a pandas DataFrame.")

    output_df.to_pickle(output_path)
    return 0


def _load_candidate_module(candidate_path: Path):
    module_name = f"evolutionary_candidate_runner_{candidate_path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, candidate_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load candidate module from {candidate_path}.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, "impute"):
        raise AttributeError(f"{candidate_path} does not define impute(masked_df).")

    return module


def _apply_memory_limit(memory_limit_mb: int) -> None:
    if memory_limit_mb <= 0 or resource is None:
        return

    limit_bytes = memory_limit_mb * 1024 * 1024
    for limit_name in ("RLIMIT_AS", "RLIMIT_DATA", "RLIMIT_RSS"):
        if not hasattr(resource, limit_name):
            continue
        limit = getattr(resource, limit_name)
        try:
            soft, hard = resource.getrlimit(limit)
            new_soft = limit_bytes
            if hard not in (-1, resource.RLIM_INFINITY):
                new_soft = min(new_soft, hard)
            resource.setrlimit(limit, (new_soft, hard))
        except (OSError, ValueError):
            continue


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc: 
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise
