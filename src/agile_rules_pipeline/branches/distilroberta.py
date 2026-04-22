from __future__ import annotations

from ..config import PipelineConfig
from .base import BranchResult
from .transformers_binary import TransformersBinaryBranchConfig, run_transformers_binary_branch


def run(config: PipelineConfig) -> BranchResult:
    branch_cfg = TransformersBinaryBranchConfig(
        branch_name="distilroberta",
        model_name_or_path=config.transformers_model_distilroberta,
        learning_rate=2e-5,
        epochs=config.transformers_epochs,
    )
    return run_transformers_binary_branch(config, branch_cfg)
