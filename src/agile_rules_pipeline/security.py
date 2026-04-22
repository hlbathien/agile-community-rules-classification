from __future__ import annotations

import math
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
_TOKEN_REPLACEMENTS = {
    "[INST]": "[inst]",
    "[/INST]": "[/inst]",
    "[SEP]": "[sep]",
    "[CLS]": "[cls]",
}


def safe_join(base_dir: Path, *parts: str) -> Path:
    base = base_dir.resolve()
    candidate = base.joinpath(*parts).resolve()
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise ValueError(f"Path traversal attempt detected: {candidate}") from exc
    return candidate


def sanitize_prompt_text(text: object, max_chars: int) -> str:
    if not isinstance(text, str):
        return ""

    cleaned = _CONTROL_CHARS.sub(" ", text)
    for old, new in _TOKEN_REPLACEMENTS.items():
        cleaned = cleaned.replace(old, new)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars]
    return cleaned


def require_columns(df: pd.DataFrame, columns: Iterable[str], frame_name: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{frame_name} missing required columns: {missing}")


def enforce_row_limit(df: pd.DataFrame, max_rows: int, frame_name: str) -> None:
    if len(df) > max_rows:
        raise ValueError(
            f"{frame_name} row count {len(df)} exceeds configured limit {max_rows}"
        )


def validate_probability_series(series: pd.Series, column_name: str) -> None:
    if series.isna().any():
        raise ValueError(f"Probability column {column_name} contains null values")

    values = series.astype(float).to_numpy()
    if not np.isfinite(values).all():
        raise ValueError(f"Probability column {column_name} contains non-finite values")

    if (values < 0).any() or (values > 1).any():
        min_val = float(values.min())
        max_val = float(values.max())
        raise ValueError(
            f"Probability column {column_name} out of range [0,1], got min={min_val} max={max_val}"
        )


def validate_branch_weights(weights: dict[str, float], required: Iterable[str]) -> None:
    required_set = set(required)
    missing = required_set.difference(weights)
    if missing:
        raise ValueError(f"Missing branch weights for: {sorted(missing)}")

    total = 0.0
    for name in required_set:
        value = float(weights[name])
        if value < 0:
            raise ValueError(f"Negative branch weight for {name}: {value}")
        total += value

    if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"Branch weights must sum to 1.0, got {total}")
