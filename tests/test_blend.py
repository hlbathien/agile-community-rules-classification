from __future__ import annotations

import pandas as pd

from agile_rules_pipeline.blend import blend_ranked_submissions


def test_blend_ranked_submissions_returns_probability_range() -> None:
    outputs = {
        "deberta": pd.DataFrame(
            {"row_id": [1, 2, 3], "rule_violation": [0.2, 0.7, 0.4]}
        ),
        "semantic": pd.DataFrame(
            {"row_id": [1, 2, 3], "rule_violation": [0.1, 0.9, 0.5]}
        ),
    }
    weights = {"deberta": 0.6, "semantic": 0.4}

    result = blend_ranked_submissions(outputs, weights)

    assert list(result.columns) == ["row_id", "rule_violation"]
    assert len(result) == 3
    assert result["rule_violation"].between(0, 1).all()
