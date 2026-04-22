from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import PipelineConfig
from ..data import get_binary_training_dataframe, load_train_test, prepare_binary_inputs
from ..io_utils import write_submission
from ..logging_utils import get_logger
from .base import BranchResult

logger = get_logger(__name__)


@dataclass(slots=True)
class TransformersBinaryBranchConfig:
    branch_name: str
    model_name_or_path: str
    learning_rate: float
    epochs: int


def run_transformers_binary_branch(
    config: PipelineConfig,
    branch_cfg: TransformersBinaryBranchConfig,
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
            "transformers branch requires optional dependencies. Install with .[transformers]"
        ) from exc

    logger.info("Running branch=%s model=%s", branch_cfg.branch_name, branch_cfg.model_name_or_path)

    training_df = get_binary_training_dataframe(config)
    training_df = prepare_binary_inputs(training_df, config)

    test_df = load_train_test(config)[1]
    test_df = prepare_binary_inputs(test_df, config)

    tokenizer = AutoTokenizer.from_pretrained(branch_cfg.model_name_or_path)

    class BinaryDataset(torch.utils.data.Dataset):
        def __init__(self, texts: list[str], labels: list[int] | None = None):
            self.encodings = tokenizer(
                texts,
                truncation=True,
                padding=True,
                max_length=config.transformers_max_length,
            )
            self.labels = labels

        def __len__(self) -> int:
            return len(self.encodings["input_ids"])

        def __getitem__(self, index: int) -> dict:
            item = {
                key: torch.tensor(value[index])
                for key, value in self.encodings.items()
            }
            if self.labels is not None:
                item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
            return item

    train_idx, eval_idx = train_test_split(
        training_df.index,
        test_size=0.15,
        random_state=config.random_seed,
        stratify=training_df["rule_violation"]
        if training_df["rule_violation"].nunique() > 1
        else None,
    )

    train_split = training_df.loc[train_idx].reset_index(drop=True)
    eval_split = training_df.loc[eval_idx].reset_index(drop=True)

    train_dataset = BinaryDataset(
        train_split["input_text"].astype(str).tolist(),
        train_split["rule_violation"].astype(int).tolist(),
    )
    eval_dataset = BinaryDataset(
        eval_split["input_text"].astype(str).tolist(),
        eval_split["rule_violation"].astype(int).tolist(),
    )
    test_dataset = BinaryDataset(test_df["input_text"].astype(str).tolist())

    model = AutoModelForSequenceClassification.from_pretrained(
        branch_cfg.model_name_or_path,
        num_labels=2,
    )

    branch_output_dir = config.output_dir / f"{branch_cfg.branch_name}_model"
    training_args = TrainingArguments(
        output_dir=str(branch_output_dir),
        num_train_epochs=branch_cfg.epochs,
        learning_rate=branch_cfg.learning_rate,
        per_device_train_batch_size=config.transformers_batch_size,
        per_device_eval_batch_size=max(1, config.transformers_batch_size * 2),
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_steps=20,
        report_to="none",
        save_strategy="epoch",
        evaluation_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )

    trainer.train()

    predictions = trainer.predict(test_dataset)
    probabilities = torch.nn.functional.softmax(
        torch.tensor(predictions.predictions),
        dim=1,
    )[:, 1].numpy()

    submission = pd.DataFrame(
        {
            "row_id": test_df["row_id"],
            "rule_violation": probabilities,
        }
    )

    output_path = write_submission(
        submission,
        config.output_dir / f"submission_{branch_cfg.branch_name}.csv",
    )

    return BranchResult(
        name=branch_cfg.branch_name,
        output_path=Path(output_path),
        rows=len(submission),
        metadata={
            "model": branch_cfg.model_name_or_path,
            "epochs": branch_cfg.epochs,
            "learning_rate": branch_cfg.learning_rate,
        },
    )
