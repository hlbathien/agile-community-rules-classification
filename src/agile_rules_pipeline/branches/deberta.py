from __future__ import annotations

from ..config import PipelineConfig
from .base import BranchResult
from .transformers_binary import TransformersBinaryBranchConfig, run_transformers_binary_branch


def run(config: PipelineConfig) -> BranchResult:
    branch_cfg = TransformersBinaryBranchConfig(
        branch_name="deberta",
        model_name_or_path="microsoft/deberta-large",
        learning_rate=2e-5,
        epochs=max(2, config.transformers_epochs),
    )
    return run_transformers_binary_branch(config, branch_cfg)
