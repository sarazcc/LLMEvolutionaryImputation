from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from tqdm.auto import tqdm

from .config import Settings
from .constants import IMPUTE_OUTCOME, PROFILE, TARGET_COLUMNS
from .data import load_project_data
from .evaluation import (
    materialize_candidate_datasets,
    try_evaluate_candidate_proxy,
)
from .llm import build_candidate_prompt, generate_candidate_code
from .runs import create_run_dir, write_json


def run_search(
    settings: Settings,
    dataset: str,
    iterations: int | None = None,
) -> dict:
    total_iterations = iterations if iterations is not None else settings.max_iterations
    run_dir = create_run_dir(settings.runs_dir, f"search_{dataset}")
    data = load_project_data(
        settings.project_root,
        progress_desc="Loading search data",
        datasets_filter=[dataset],
    )
    history_path = run_dir / "history.jsonl"

    seed_source = Path(__file__).with_name("seed_candidate.py")
    seed_code = seed_source.read_text()
    best_candidate_path = run_dir / "candidate_000_seed.py"
    best_candidate_path.write_text(seed_code)

    with tqdm(
        total=total_iterations + 1,
        desc="Search iterations",
        unit="iter",
        dynamic_ncols=True,
    ) as iteration_bar:
        iteration_bar.set_postfix_str("seed proxy")
        best_proxy = try_evaluate_candidate_proxy(
            best_candidate_path,
            data,
            holdout_fraction=settings.proxy_holdout_fraction,
            base_seed=settings.proxy_seed,
            timeout_seconds=settings.candidate_timeout_seconds,
            memory_limit_mb=settings.candidate_memory_limit_mb,
            progress_desc="Seed proxy",
        )
        if best_proxy.error:
            raise RuntimeError(f"Seed candidate failed:\n{best_proxy.error}")

        best_record = _build_record(
            iteration=0,
            status="seed",
            proxy_result=best_proxy,
        )
        write_json(run_dir / "iter_000.json", best_record)
        _append_record(history_path, best_record)
        history_records = [best_record]
        iteration_bar.update(1)

        for iteration in range(1, total_iterations + 1):
            iteration_bar.set_postfix_str(f"iter {iteration}: model call")
            prompt = build_candidate_prompt(
                iteration=iteration,
                best_code=best_candidate_path.read_text(),
                proxy_summary=_format_proxy_summary(best_proxy, settings),
                recent_feedback=_format_recent_feedback(history_records),
                dataset_names=list(data.datasets.keys()),
            )

            candidate_code = generate_candidate_code(settings.openai_model, prompt)
            candidate_path = run_dir / f"candidate_{iteration:03d}.py"
            candidate_path.write_text(candidate_code)

            iteration_bar.set_postfix_str(f"iter {iteration}: proxy")
            proxy_result = try_evaluate_candidate_proxy(
                candidate_path,
                data,
                holdout_fraction=settings.proxy_holdout_fraction,
                base_seed=settings.proxy_seed,
                timeout_seconds=settings.candidate_timeout_seconds,
                memory_limit_mb=settings.candidate_memory_limit_mb,
                progress_desc=f"Iter {iteration} proxy",
            )

            status = "evaluated"

            if proxy_result.error is None and proxy_result.proxy is not None:
                if _selection_score(proxy_result.proxy, settings) < _selection_score(
                    best_proxy.proxy,
                    settings,
                ):
                    best_proxy = proxy_result
                    best_candidate_path = candidate_path
                    status = "new_best"

            record = _build_record(
                iteration=iteration,
                status=status if proxy_result.error is None else "failed",
                proxy_result=proxy_result,
            )
            write_json(run_dir / f"iter_{iteration:03d}.json", record)
            _append_record(history_path, record)
            history_records.append(record)
            iteration_bar.update(1)
            iteration_bar.set_postfix_str(f"iter {iteration}: {status}")

    (run_dir / "best_candidate.py").write_text(best_candidate_path.read_text())
    with tqdm(total=2, desc="Finalize search", unit="step", dynamic_ncols=True) as finalize_bar:
        finalize_bar.set_postfix_str("materializing best")
        outputs = materialize_candidate_datasets(
            best_candidate_path,
            data,
            timeout_seconds=settings.candidate_timeout_seconds,
            memory_limit_mb=settings.candidate_memory_limit_mb,
            progress_desc="Best candidate outputs",
        )
        finalize_bar.update(1)

        finalize_bar.set_postfix_str("saving csvs")
        output_paths: dict[str, str] = {}
        for dataset_name, output_df in outputs.items():
            output_path = run_dir / f"{dataset_name}_imputed.csv"
            output_df.to_csv(output_path, index=False)
            output_paths[dataset_name] = str(output_path)

        write_json(
            run_dir / "imputation_summary.json",
            {
                "candidate_path": str(best_candidate_path),
                "target_columns": list(TARGET_COLUMNS),
                "outcome_imputation": IMPUTE_OUTCOME,
                "outputs": output_paths,
            },
        )
        finalize_bar.update(1)

    write_json(
        run_dir / "best_record.json",
        {
            "best_candidate_path": str(best_candidate_path),
            "target_columns": list(TARGET_COLUMNS),
            "outcome_imputation": IMPUTE_OUTCOME,
            "best_proxy": asdict(best_proxy),
        },
    )

    return {
        "run_dir": str(run_dir),
        "best_candidate_path": str(best_candidate_path),
        "best_proxy": asdict(best_proxy),
        "iterations": total_iterations,
        "imputed_outputs": output_paths,
    }


def _build_record(
    iteration: int,
    status: str,
    proxy_result,
) -> dict:
    return {
        "iteration": iteration,
        "status": status,
        "candidate_name": proxy_result.candidate_name,
        "candidate_description": proxy_result.candidate_description,
        "candidate_path": proxy_result.candidate_path,
        "proxy": proxy_result.to_dict().get("proxy"),
        "error": proxy_result.error,
    }


def _selection_score(proxy, settings: Settings) -> float:
    return (
        proxy.rmse
        + settings.proxy_corr_y_weight * proxy.corr_y_error
        + settings.proxy_corr_t_weight * proxy.corr_t_error
    )


def _format_proxy_summary(proxy_result, settings: Settings) -> str:
    proxy = proxy_result.proxy
    lines = [
        (
            "selection_rule=lowest proxy composite="
            "rmse + "
            f"{settings.proxy_corr_y_weight:.2f}*corr_y_error + "
            f"{settings.proxy_corr_t_weight:.2f}*corr_t_error"
        ),
        *(
            ["real_profile_pointwise_errors=target-normalized by observed SD"]
            if PROFILE == "real"
            else []
        ),
        f"overall_mae={proxy.mae:.6f}",
        f"overall_rmse={proxy.rmse:.6f}",
        f"overall_corr_t_error={proxy.corr_t_error:.6f}",
        f"overall_corr_y_error={proxy.corr_y_error:.6f}",
        f"masked_cells={proxy.masked_cells}",
    ]
    for metric in proxy.by_dataset:
        lines.append(
            f"{metric.name}: mae={metric.mae:.6f}, rmse={metric.rmse:.6f}, "
            f"corr_t_error={metric.corr_t_error:.6f}, corr_y_error={metric.corr_y_error:.6f}, "
            f"cells={metric.masked_cells}"
        )
    return "\n".join(lines)


def _format_recent_feedback(history_records: list[dict], limit: int = 3) -> str:
    relevant = history_records[-limit:]
    lines: list[str] = []
    for record in relevant:
        if record["error"]:
            lines.append(f"- iter {record['iteration']}: failed with {record['error'].splitlines()[-1]}")
            continue

        proxy = record["proxy"]
        lines.append(
            f"- iter {record['iteration']}: rmse={proxy['rmse']:.6f}, "
            f"mae={proxy['mae']:.6f}, corr_y_error={proxy['corr_y_error']:.6f}, "
            f"corr_t_error={proxy['corr_t_error']:.6f}, status={record['status']}"
        )
    return "\n".join(lines) if lines else "- none"


def _append_record(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
