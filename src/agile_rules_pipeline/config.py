from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_BRANCH_WEIGHTS: dict[str, float] = {
    "deberta": 0.5,
    "semantic": 0.1,
    "distilroberta": 0.1,
    "qwen14b": 0.1,
    "deberta_auc": 0.2,
}

SUPPORTED_BRANCHES: tuple[str, ...] = tuple(DEFAULT_BRANCH_WEIGHTS.keys())

_PATH_FIELDS = {"data_dir", "output_dir", "cache_dir"}
_INT_FIELDS = {
    "random_seed",
    "max_text_chars",
    "max_urls_per_text",
    "semantic_top_k",
    "semantic_batch_size",
    "transformers_epochs",
    "transformers_max_length",
    "transformers_batch_size",
    "workers",
}
_BOOL_FIELDS = {
    "continue_on_branch_error",
    "include_test_examples_in_training",
    "semantic_clean_text",
}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class PipelineConfig:
    data_dir: Path = Path(os.getenv("ACRC_DATA_DIR", "./data"))
    output_dir: Path = Path(os.getenv("ACRC_OUTPUT_DIR", "./artifacts"))
    cache_dir: Path = Path(os.getenv("ACRC_CACHE_DIR", "./artifacts/cache"))

    data_filename_train: str = os.getenv("ACRC_TRAIN_FILENAME", "train.csv")
    data_filename_test: str = os.getenv("ACRC_TEST_FILENAME", "test.csv")

    random_seed: int = int(os.getenv("ACRC_RANDOM_SEED", "42"))
    max_text_chars: int = int(os.getenv("ACRC_MAX_TEXT_CHARS", "8000"))
    max_urls_per_text: int = int(os.getenv("ACRC_MAX_URLS_PER_TEXT", "20"))

    semantic_top_k: int = int(os.getenv("ACRC_SEMANTIC_TOP_K", "2000"))
    semantic_batch_size: int = int(os.getenv("ACRC_SEMANTIC_BATCH_SIZE", "128"))
    semantic_clean_text: bool = _env_bool("ACRC_SEMANTIC_CLEAN_TEXT", True)

    transformers_epochs: int = int(os.getenv("ACRC_TRANSFORMERS_EPOCHS", "3"))
    transformers_max_length: int = int(os.getenv("ACRC_TRANSFORMERS_MAX_LENGTH", "512"))
    transformers_batch_size: int = int(os.getenv("ACRC_TRANSFORMERS_BATCH_SIZE", "8"))
    workers: int = int(os.getenv("ACRC_DATALOADER_WORKERS", "0"))

    transformers_model_distilroberta: str = os.getenv(
        "ACRC_MODEL_DISTILROBERTA", "distilroberta-base"
    )
    transformers_model_deberta_auc: str = os.getenv(
        "ACRC_MODEL_DEBERTA_AUC", "microsoft/deberta-v3-base"
    )

    qwen14b_model_path: str = os.getenv("ACRC_QWEN14B_MODEL_PATH", "")
    qwen14b_lora_path: str = os.getenv("ACRC_QWEN14B_LORA_PATH", "")

    qwen3_embedding_model_path: str = os.getenv(
        "ACRC_QWEN3_EMBED_MODEL", "Qwen/Qwen3-Embedding-0.6B"
    )
    qwen3_embedding_adapter_path: str = os.getenv("ACRC_QWEN3_EMBED_ADAPTER", "")

    include_test_examples_in_training: bool = _env_bool(
        "ACRC_INCLUDE_TEST_EXAMPLES", True
    )
    continue_on_branch_error: bool = _env_bool("ACRC_CONTINUE_ON_BRANCH_ERROR", True)

    branch_weights: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_BRANCH_WEIGHTS)
    )

    def ensure_dirs(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def to_json_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["data_dir"] = str(self.data_dir)
        data["output_dir"] = str(self.output_dir)
        data["cache_dir"] = str(self.cache_dir)
        return data


def _coerce_value(key: str, value: Any) -> Any:
    if key in _PATH_FIELDS:
        return Path(value)
    if key in _INT_FIELDS:
        return int(value)
    if key in _BOOL_FIELDS:
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"1", "true", "yes", "on"}
    return value


def apply_overrides(cfg: PipelineConfig, overrides: dict[str, Any]) -> PipelineConfig:
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            continue
        setattr(cfg, key, _coerce_value(key, value))
    cfg.ensure_dirs()
    return cfg


def load_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> PipelineConfig:
    cfg = PipelineConfig()
    if config_path is not None:
        payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
        apply_overrides(cfg, payload)
    if overrides:
        apply_overrides(cfg, overrides)
    cfg.ensure_dirs()
    return cfg
