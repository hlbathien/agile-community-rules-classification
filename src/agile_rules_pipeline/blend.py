from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from .io_utils import load_csv, write_submission
from .security import validate_branch_weights


def rank_normalize(series: pd.Series) -> pd.Series:
    return series.rank(method="average") / (len(series) + 1)


def load_branch_outputs(output_dir: Path, branches: Iterable[str]) -> dict[str, pd.DataFrame]:
    outputs: dict[str, pd.DataFrame] = {}
    for branch in branches:
        filename = f"submission_{branch}.csv"
        outputs[branch] = load_csv(
            output_dir,
            filename,
            required_columns=["row_id", "rule_violation"],
        )
    return outputs


def blend_ranked_submissions(
    outputs: dict[str, pd.DataFrame],
    weights: dict[str, float],
) -> pd.DataFrame:
    branch_names = list(outputs.keys())
    validate_branch_weights(weights, branch_names)

    base_branch = branch_names[0]
    combined = outputs[base_branch][["row_id"]].copy()

    for branch_name, frame in outputs.items():
        branch_frame = frame[["row_id", "rule_violation"]].copy()
        combined = combined.merge(
            branch_frame,
            on="row_id",
            how="inner",
            suffixes=("", f"_{branch_name}"),
            validate="one_to_one",
        )

    blended = pd.Series(0.0, index=combined.index)
    for branch_name in branch_names:
        column = "rule_violation" if branch_name == base_branch else f"rule_violation_{branch_name}"
        blended += weights[branch_name] * rank_normalize(combined[column])

    result = combined[["row_id"]].copy()
    result["rule_violation"] = blended
    return result


def blend_from_files(
    output_dir: Path,
    branches: Iterable[str],
    weights: dict[str, float],
    output_filename: str = "submission.csv",
) -> Path:
    outputs = load_branch_outputs(output_dir, branches)
    blended = blend_ranked_submissions(outputs, weights)
    return write_submission(blended, output_dir / output_filename)
