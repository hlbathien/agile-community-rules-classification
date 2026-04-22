from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import PipelineConfig
from ..io_utils import load_csv, write_json
from ..logging_utils import get_logger
from .base import BranchResult

logger = get_logger(__name__)


def _macro_f1(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> float:
    y_pred = (y_prob >= threshold).astype(int)
    eps = 1e-8
    scores: list[float] = []
    for idx in range(y_true.shape[1]):
        tp = int(((y_pred[:, idx] == 1) & (y_true[:, idx] == 1)).sum())
        fp = int(((y_pred[:, idx] == 1) & (y_true[:, idx] == 0)).sum())
        fn = int(((y_pred[:, idx] == 0) & (y_true[:, idx] == 1)).sum())
        scores.append((2 * tp) / (2 * tp + fp + fn + eps))
    return float(np.mean(scores))


def run(
    config: PipelineConfig,
    csv_name: str = "train_multilabel.csv",
    model_name_or_path: str = "microsoft/deberta-large",
    num_labels: int = 6,
) -> BranchResult:
    try:
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
        AutoModelForSequenceClassification = transformers.AutoModelForSequenceClassification
        AutoTokenizer = transformers.AutoTokenizer
        Trainer = transformers.Trainer
        TrainingArguments = transformers.TrainingArguments
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise RuntimeError(
            "deberta_multilabel requires optional dependencies. Install with .[transformers]"
        ) from exc

    logger.info("Running multi-label DeBERTa training csv=%s", csv_name)

    required_cols = ["text"] + [f"rule_{i}" for i in range(1, num_labels + 1)]
    df = load_csv(config.data_dir, csv_name, required_columns=required_cols)

    train_idx, val_idx = train_test_split(
        df.index,
        test_size=0.15,
        random_state=config.random_seed,
        stratify=(df[[f"rule_{i}" for i in range(1, num_labels + 1)]].sum(axis=1) > 0).astype(int),
    )
    train_df = df.loc[train_idx].reset_index(drop=True)
    val_df = df.loc[val_idx].reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)

    class MultiLabelDataset(torch.utils.data.Dataset):
        def __init__(self, frame: pd.DataFrame):
            self.texts = frame["text"].astype(str).tolist()
            self.labels = (
                frame[[f"rule_{i}" for i in range(1, num_labels + 1)]]
                .fillna(0)
                .astype(int)
                .to_numpy(dtype=np.float32)
            )

        def __len__(self) -> int:
            return len(self.texts)

        def __getitem__(self, index: int) -> dict:
            encoded = tokenizer(
                self.texts[index],
                truncation=True,
                padding="max_length",
                max_length=256,
                return_tensors="pt",
            )
            item = {key: value.squeeze(0) for key, value in encoded.items()}
            item["labels"] = torch.tensor(self.labels[index], dtype=torch.float32)
            return item

    train_dataset = MultiLabelDataset(train_df)
    val_dataset = MultiLabelDataset(val_df)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        num_labels=num_labels,
    )
    model.config.problem_type = "multi_label_classification"

    def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
        logits, labels = eval_pred
        probs = 1.0 / (1.0 + np.exp(-logits))
        return {"macro_f1": _macro_f1(labels, probs)}

    output_dir = config.output_dir / "deberta_multilabel_model"
    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=max(2, config.transformers_epochs),
        learning_rate=2e-5,
        per_device_train_batch_size=max(1, config.transformers_batch_size),
        per_device_eval_batch_size=max(1, config.transformers_batch_size * 2),
        save_strategy="epoch",
        evaluation_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to="none",
        logging_steps=20,
        save_total_limit=2,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    eval_result = trainer.evaluate()
    report = {
        "macro_f1": float(eval_result.get("eval_macro_f1", 0.0)),
        "eval_loss": float(eval_result.get("eval_loss", 0.0)),
        "rows_train": int(len(train_df)),
        "rows_eval": int(len(val_df)),
    }

    report_path = write_json(config.output_dir / "deberta_multilabel_report.json", report)
    best_model_path = Path(trainer.state.best_model_checkpoint or output_dir)

    return BranchResult(
        name="deberta_multilabel",
        output_path=best_model_path,
        rows=len(train_df),
        metadata={
            "report": str(report_path),
            "model": model_name_or_path,
            "csv": csv_name,
        },
    )
