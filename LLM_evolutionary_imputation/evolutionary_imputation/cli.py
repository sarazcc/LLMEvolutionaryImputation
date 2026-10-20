from __future__ import annotations

import argparse

from .config import Settings
from .constants import (
    CLI_DATASET_NAMES,
    DATASET_NAMES,
    PROFILE,
    TARGET_COLUMNS,
)
from .evolution import run_search


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evolutionary imputation search")
    subparsers = parser.add_subparsers(dest="command", required=True)

    search_parser = subparsers.add_parser("search", help="Run the blind evolutionary loop")
    search_parser.add_argument(
        "--dataset",
        required=True,
        choices=list(CLI_DATASET_NAMES),
        help="Dataset to search on. Synthvar profile: miss30, miss50, miss80. Real profile: real.",
    )
    search_parser.add_argument("--iterations", type=int, default=None, help="Override the env iteration count")
    search_parser.set_defaults(handler=handle_search)

    args = parser.parse_args(argv)
    args.handler(args)


def handle_search(args: argparse.Namespace) -> None:
    if args.dataset not in DATASET_NAMES:
        raise SystemExit(
            f"Dataset '{args.dataset}' is not part of the active profile {DATASET_NAMES}. "
            "Set EVOLUTIONARY_IMPUTATION_PROFILE=real or pick a dataset from the active profile."
        )
    settings = Settings.from_env()
    settings.require_openai_key()
    print(f"Saving search run in: {settings.runs_dir}")
    print(f"Searching on dataset: {args.dataset}")
    if PROFILE == "real":
        print(f"Target columns: {', '.join(TARGET_COLUMNS)}")
    result = run_search(
        settings,
        dataset=args.dataset,
        iterations=args.iterations,
    )

    print(f"Run directory: {result['run_dir']}")
    print(f"Best candidate: {result['best_candidate_path']}")
    print("Best proxy")
    _print_metric_block_obj(result["best_proxy"]["proxy"])
    print("Imputed outputs")
    for dataset_name, output_path in result["imputed_outputs"].items():
        print(f"  {dataset_name}: {output_path}")


def _print_metric_block_obj(metrics: dict) -> None:
    print(
        f"  overall mae={metrics['mae']:.6f} rmse={metrics['rmse']:.6f} "
        f"corr_t_error={metrics['corr_t_error']:.6f} "
        f"corr_y_error={metrics['corr_y_error']:.6f} "
        f"cells={metrics['masked_cells']}"
    )
    for dataset_metric in metrics["by_dataset"]:
        print(
            f"  {dataset_metric['name']}: mae={dataset_metric['mae']:.6f} "
            f"rmse={dataset_metric['rmse']:.6f} "
            f"corr_t_error={dataset_metric['corr_t_error']:.6f} "
            f"corr_y_error={dataset_metric['corr_y_error']:.6f} "
            f"cells={dataset_metric['masked_cells']}"
        )


if __name__ == "__main__":
    main()
