from __future__ import annotations

from pathlib import Path

import pandas as pd

from agile_rules_pipeline.config import PipelineConfig
from agile_rules_pipeline.data import get_binary_training_dataframe, prepare_binary_inputs


def _write_sample_data(base_dir: Path) -> None:
    train = pd.DataFrame(
        {
            "body": ["visit https://example.com/path", "second comment"],
            "rule": ["No spam", "No abuse"],
            "subreddit": ["test", "test"],
            "rule_violation": [1, 0],
            "positive_example_1": ["spam msg", "bad abuse"],
            "positive_example_2": ["promo", "insult"],
            "negative_example_1": ["legit chat", "normal text"],
            "negative_example_2": ["question", "help reply"],
        }
    )
    test = pd.DataFrame(
        {
            "row_id": [11, 12],
            "body": ["test body", "another body"],
            "rule": ["No spam", "No abuse"],
            "subreddit": ["test", "test"],
            "positive_example_1": ["spam", "abuse"],
            "positive_example_2": ["buy now", "insult me"],
            "negative_example_1": ["thanks", "good day"],
            "negative_example_2": ["discussion", "civil text"],
        }
    )

    train.to_csv(base_dir / "train.csv", index=False)
    test.to_csv(base_dir / "test.csv", index=False)


def test_binary_training_dataframe_and_input_text(tmp_path: Path) -> None:
    _write_sample_data(tmp_path)

    cfg = PipelineConfig(
        data_dir=tmp_path,
        output_dir=tmp_path / "out",
        cache_dir=tmp_path / "cache",
    )
    cfg.ensure_dirs()

    train_df = get_binary_training_dataframe(cfg)
    prepared = prepare_binary_inputs(train_df, cfg)

    assert len(train_df) > 0
    assert "input_text" in prepared.columns
    assert prepared["input_text"].str.contains("[SEP]", regex=False).all()
