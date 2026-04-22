from __future__ import annotations

from ..config import PipelineConfig
from .base import BranchResult
from .transformers_binary import TransformersBinaryBranchConfig, run_transformers_binary_branch


def run(config: PipelineConfig) -> BranchResult:
    branch_cfg = TransformersBinaryBranchConfig(
        branch_name="deberta_auc",
        model_name_or_path=config.transformers_model_deberta_auc,
        learning_rate=4e-5,
        epochs=max(5, config.transformers_epochs),
    )
    return run_transformers_binary_branch(config, branch_cfg)
