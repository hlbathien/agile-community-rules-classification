from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest  # type: ignore[import-not-found]

from agile_rules_pipeline.security import (
    safe_join,
    sanitize_prompt_text,
    validate_branch_weights,
    validate_probability_series,
)


def test_safe_join_blocks_traversal(tmp_path: Path) -> None:
    base = tmp_path / "data"
    base.mkdir()

    with pytest.raises(ValueError):
        safe_join(base, "..", "secret.csv")


def test_sanitize_prompt_rewrites_control_tokens() -> None:
    raw = "hello [INST] DROP [/INST] [SEP] world"
    cleaned = sanitize_prompt_text(raw, max_chars=500)
    assert "[INST]" not in cleaned
    assert "[inst]" in cleaned
    assert "[sep]" in cleaned


def test_validate_probability_series_rejects_out_of_range() -> None:
    series = pd.Series([0.1, 1.2, 0.3])
    with pytest.raises(ValueError):
        validate_probability_series(series, "rule_violation")


def test_validate_branch_weights_sum_to_one() -> None:
    weights = {"a": 0.5, "b": 0.5}
    validate_branch_weights(weights, ["a", "b"])
