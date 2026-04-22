from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from .security import require_columns, safe_join, validate_probability_series

SUBMISSION_COLUMNS = ["row_id", "rule_violation"]


def load_csv(
    base_dir: Path,
    filename: str,
    required_columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    csv_path = safe_join(base_dir, filename)
    df = pd.read_csv(csv_path)
    if required_columns:
        require_columns(df, required_columns, csv_path.name)
    return df


def write_submission(df: pd.DataFrame, output_path: Path) -> Path:
    require_columns(df, SUBMISSION_COLUMNS, "submission")
    validate_probability_series(df["rule_violation"], "rule_violation")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df[SUBMISSION_COLUMNS].to_csv(output_path, index=False)
    return output_path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
