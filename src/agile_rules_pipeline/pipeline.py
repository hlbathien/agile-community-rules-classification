from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path

from .blend import blend_from_files
from .branches import deberta, deberta_auc, distilroberta, qwen14b, semantic
from .branches.base import BranchResult
from .config import SUPPORTED_BRANCHES, PipelineConfig
from .io_utils import write_json
from .logging_utils import configure_logging, get_logger

logger = get_logger(__name__)

BranchCallable = Callable[[PipelineConfig], BranchResult]

BRANCH_REGISTRY: dict[str, BranchCallable] = {
    "deberta": deberta.run,
    "semantic": semantic.run,
    "distilroberta": distilroberta.run,
    "qwen14b": qwen14b.run,
    "deberta_auc": deberta_auc.run,
}


def _normalize_weights(
    weights: dict[str, float],
    active_branches: Iterable[str],
) -> dict[str, float]:
    active = list(active_branches)
    raw_sum = sum(float(weights.get(name, 0.0)) for name in active)
    if raw_sum <= 0:
        raise ValueError("Active branch weights sum to zero")
    return {name: float(weights[name]) / raw_sum for name in active}


def run_branch(config: PipelineConfig, branch_name: str) -> BranchResult:
    if branch_name not in BRANCH_REGISTRY:
        raise ValueError(
            f"Unsupported branch: {branch_name}. Supported={list(BRANCH_REGISTRY.keys())}"
        )
    return BRANCH_REGISTRY[branch_name](config)


def run_blend(
    config: PipelineConfig,
    branches: Iterable[str],
    output_filename: str = "submission.csv",
) -> Path:
    branch_list = list(branches)
    normalized_weights = _normalize_weights(config.branch_weights, branch_list)
    return blend_from_files(
        output_dir=config.output_dir,
        branches=branch_list,
        weights=normalized_weights,
        output_filename=output_filename,
    )


def run_pipeline(
    config: PipelineConfig,
    branches: Iterable[str] | None = None,
    continue_on_error: bool | None = None,
) -> dict:
    configure_logging(config.output_dir)

    branch_list = list(branches) if branches else list(SUPPORTED_BRANCHES)
    continue_flag = (
        config.continue_on_branch_error
        if continue_on_error is None
        else continue_on_error
    )

    logger.info("Pipeline started with branches=%s", branch_list)
    manifest: dict = {
        "started_at": datetime.now(UTC).isoformat(),
        "config": config.to_json_dict(),
        "branches": {},
        "errors": [],
    }

    successful_branches: list[str] = []
    for branch in branch_list:
        try:
            result = run_branch(config, branch)
            successful_branches.append(branch)
            manifest["branches"][branch] = {
                "status": "ok",
                "output": str(result.output_path),
                "rows": result.rows,
                "metadata": result.metadata,
            }
            logger.info("Branch completed: %s", branch)
        except Exception as exc:  # pragma: no cover - runtime branch errors
            error_payload = {
                "branch": branch,
                "status": "failed",
                "error": str(exc),
            }
            manifest["branches"][branch] = error_payload
            manifest["errors"].append(error_payload)
            logger.exception("Branch failed: %s", branch)
            if not continue_flag:
                manifest["finished_at"] = datetime.now(UTC).isoformat()
                write_json(config.output_dir / "run_manifest.json", manifest)
                raise

    if not successful_branches:
        raise RuntimeError("No branch completed successfully; blend skipped")

    blended_path = run_blend(config, successful_branches)
    manifest["blend"] = {
        "status": "ok",
        "output": str(blended_path),
        "branches": successful_branches,
    }

    manifest["finished_at"] = datetime.now(UTC).isoformat()
    write_json(config.output_dir / "run_manifest.json", manifest)

    logger.info("Pipeline completed. Final submission=%s", blended_path)
    return manifest
