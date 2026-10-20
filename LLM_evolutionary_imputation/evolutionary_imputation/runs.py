from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


def create_run_dir(runs_dir: Path, run_kind: str) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    base_dir = runs_dir / f"{run_kind}_{timestamp}"
    run_dir = base_dir
    suffix = 1

    while run_dir.exists():
        run_dir = runs_dir / f"{base_dir.name}_{suffix:02d}"
        suffix += 1

    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2))
