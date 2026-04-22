from __future__ import annotations

import importlib
from pathlib import Path

import pandas as pd

from ..blend import rank_normalize
from ..config import PipelineConfig
from ..data import (
    get_binary_training_dataframe,
    load_train_test,
    prepare_semantic_inputs,
    to_signed_labels,
)
from ..io_utils import write_submission
from ..logging_utils import get_logger
from .base import BranchResult

logger = get_logger(__name__)

EMBEDDING_MODEL_QUERY = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
    "Query:"
)


def _resolve_embedding_model_path(config: PipelineConfig) -> str:
    if not config.qwen3_embedding_adapter_path:
        return config.qwen3_embedding_model_path

    merged_dir = config.cache_dir / "qwen3_embedding_merged"
    if merged_dir.exists():
        return str(merged_dir)

    try:
        peft = importlib.import_module("peft")
        transformers = importlib.import_module("transformers")
        PeftConfig = peft.PeftConfig
        PeftModel = peft.PeftModel
        AutoModelForCausalLM = transformers.AutoModelForCausalLM
        AutoTokenizer = transformers.AutoTokenizer
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise RuntimeError(
            "Adapter merge requires optional dependencies. Install with .[semantic,transformers]"
        ) from exc

    logger.info("Merging Qwen3 embedding adapter into base model")
    model = AutoModelForCausalLM.from_pretrained(config.qwen3_embedding_model_path)
    tokenizer = AutoTokenizer.from_pretrained(config.qwen3_embedding_model_path)

    adapter_config = PeftConfig.from_pretrained(config.qwen3_embedding_adapter_path)
    lora_model = PeftModel.from_pretrained(
        model,
        config.qwen3_embedding_adapter_path,
        config=adapter_config,
    )
    merged_model = lora_model.merge_and_unload()

    merged_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(merged_dir)
    merged_model.save_pretrained(merged_dir)
    return str(merged_dir)


def run(config: PipelineConfig) -> BranchResult:
    try:
        torch = importlib.import_module("torch")
        sentence_transformers = importlib.import_module("sentence_transformers")
        sentence_transformers_util = importlib.import_module("sentence_transformers.util")
        SentenceTransformer = sentence_transformers.SentenceTransformer
        dot_score = sentence_transformers_util.dot_score
        semantic_search = sentence_transformers_util.semantic_search
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise RuntimeError(
            "semantic branch requires optional dependencies. Install with .[semantic]"
        ) from exc

    logger.info("Running branch=semantic")

    corpus_df = get_binary_training_dataframe(config)
    corpus_df = prepare_semantic_inputs(corpus_df, config)
    corpus_df["signed_label"] = to_signed_labels(corpus_df)

    test_df = load_train_test(config)[1]
    test_df = prepare_semantic_inputs(test_df, config)

    model_path = _resolve_embedding_model_path(config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedding_model = SentenceTransformer(model_name_or_path=model_path, device=device)

    result_parts: list[pd.DataFrame] = []
    for rule_name in test_df["rule"].dropna().unique().tolist():
        test_part = test_df[test_df["rule"] == rule_name].reset_index(drop=True)
        corpus_part = corpus_df[corpus_df["rule"] == rule_name].reset_index(drop=True)

        if corpus_part.empty:
            fallback = test_part[["row_id"]].copy()
            fallback["raw_score"] = 0.0
            result_parts.append(fallback)
            continue

        top_k = min(config.semantic_top_k, len(corpus_part))

        query_embeddings = embedding_model.encode(
            sentences=test_part["prompt"].astype(str).tolist(),
            prompt=EMBEDDING_MODEL_QUERY,
            batch_size=config.semantic_batch_size,
            show_progress_bar=False,
            convert_to_tensor=True,
            device=device,
            normalize_embeddings=True,
        )
        document_embeddings = embedding_model.encode(
            sentences=corpus_part["prompt"].astype(str).tolist(),
            batch_size=config.semantic_batch_size,
            show_progress_bar=False,
            convert_to_tensor=True,
            device=device,
            normalize_embeddings=True,
        )

        matches = semantic_search(
            query_embeddings,
            document_embeddings,
            top_k=top_k,
            score_function=dot_score,
        )

        signed_labels = corpus_part["signed_label"].to_numpy(dtype=float)
        scores: list[float] = []
        for row_hits in matches:
            total = 0.0
            for hit in row_hits:
                corpus_id = int(hit["corpus_id"])
                total += float(hit["score"]) * signed_labels[corpus_id]
            scores.append(total)

        part = test_part[["row_id"]].copy()
        part["raw_score"] = scores
        result_parts.append(part)

    raw_scores = pd.concat(result_parts, axis=0, ignore_index=True)
    submission = test_df[["row_id"]].merge(raw_scores, on="row_id", how="left")
    submission["raw_score"] = submission["raw_score"].fillna(0.0)
    submission["rule_violation"] = rank_normalize(submission["raw_score"])

    output_path = write_submission(
        submission[["row_id", "rule_violation"]],
        config.output_dir / "submission_semantic.csv",
    )

    return BranchResult(
        name="semantic",
        output_path=Path(output_path),
        rows=len(submission),
        metadata={
            "model": model_path,
            "device": device,
            "top_k": config.semantic_top_k,
        },
    )
