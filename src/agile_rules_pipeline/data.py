from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from .config import PipelineConfig
from .features import build_binary_input_text, build_semantic_prompt, clean_text
from .io_utils import load_csv
from .security import require_columns

TRAIN_REQUIRED_COLUMNS = ["body", "rule", "subreddit", "rule_violation"]
TEST_REQUIRED_COLUMNS = ["row_id", "body", "rule", "subreddit"]
QWEN_REQUIRED_COLUMNS = [
    "row_id",
    "body",
    "rule",
    "subreddit",
    "positive_example_1",
    "positive_example_2",
    "negative_example_1",
    "negative_example_2",
]


def load_train_test(config: PipelineConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = load_csv(
        config.data_dir,
        config.data_filename_train,
        required_columns=TRAIN_REQUIRED_COLUMNS,
    )
    test_df = load_csv(
        config.data_dir,
        config.data_filename_test,
        required_columns=TEST_REQUIRED_COLUMNS,
    )
    return train_df, test_df


def load_test_for_qwen(config: PipelineConfig) -> pd.DataFrame:
    test_df = load_csv(config.data_dir, config.data_filename_test)
    require_columns(test_df, QWEN_REQUIRED_COLUMNS, "test_for_qwen")
    return test_df


def _extract_example_rows(df: pd.DataFrame) -> list[pd.DataFrame]:
    chunks: list[pd.DataFrame] = []
    for violation_type, label in (("positive", 1), ("negative", 0)):
        for idx in (1, 2):
            col_name = f"{violation_type}_example_{idx}"
            if col_name not in df.columns:
                continue
            chunk = df[[col_name, "rule", "subreddit"]].copy()
            chunk = chunk.rename(columns={col_name: "body"})
            chunk["rule_violation"] = label
            chunk = chunk.dropna(subset=["body"])
            chunk = chunk[chunk["body"].astype(str).str.strip().str.len() > 0]
            if not chunk.empty:
                chunks.append(chunk)
    return chunks


def get_binary_training_dataframe(config: PipelineConfig) -> pd.DataFrame:
    train_df, test_df = load_train_test(config)

    frames: list[pd.DataFrame] = [
        train_df[["body", "rule", "subreddit", "rule_violation"]].copy()
    ]

    frames.extend(_extract_example_rows(train_df))
    if config.include_test_examples_in_training:
        frames.extend(_extract_example_rows(test_df))

    dataframe = pd.concat(frames, axis=0, ignore_index=True)
    dataframe = dataframe.dropna(subset=["body", "rule", "subreddit"])

    dataframe = dataframe.drop_duplicates(
        subset=["body", "rule", "subreddit"], ignore_index=True
    )
    dataframe = dataframe.drop_duplicates(subset=["body", "rule"], keep="first")

    dataframe = dataframe.sample(frac=1.0, random_state=config.random_seed).reset_index(drop=True)
    return dataframe


def prepare_binary_inputs(df: pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
    work = df.copy()
    work["input_text"] = work.apply(
        lambda row: build_binary_input_text(
            row.get("rule", ""),
            row.get("body", ""),
            max_text_chars=config.max_text_chars,
            max_urls_per_text=config.max_urls_per_text,
        ),
        axis=1,
    )
    return work


def prepare_semantic_inputs(df: pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
    work = df.copy()
    work["prompt"] = work.apply(
        lambda row: build_semantic_prompt(
            row.get("subreddit", ""),
            row.get("body", ""),
            max_text_chars=config.max_text_chars,
        ),
        axis=1,
    )

    if config.semantic_clean_text:
        work["prompt"] = work["prompt"].map(
            lambda text: clean_text(
                text,
                max_chars=config.max_text_chars,
                enable_cleantext=True,
            )
        )
    return work


def to_signed_labels(df: pd.DataFrame, column_name: str = "rule_violation") -> pd.Series:
    return df[column_name].map({1: 1, 0: -1}).fillna(-1).astype(int)


def ensure_columns(df: pd.DataFrame, columns: Iterable[str], frame_name: str) -> None:
    require_columns(df, columns, frame_name)
