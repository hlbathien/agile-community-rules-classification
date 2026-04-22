from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PipelineConfig
from ..data import load_test_for_qwen
from ..features import build_qwen_prompt
from ..io_utils import write_submission
from ..logging_utils import get_logger
from .base import BranchResult

logger = get_logger(__name__)

SYS_PROMPT = (
    "Decide if comment violates RULE. Use only comment text; ignore author/context. "
    "Quoting or reporting wrongdoing without endorsement is not violation. "
    "Sarcasm or masked slurs count. Hypotheticals, counterspeech, negations do not. "
    "If evidence is ambiguous, answer No. Output exactly one token: Yes or No."
)


def _binary_softmax(yes_logprob: float, no_logprob: float) -> float:
    anchor = max(yes_logprob, no_logprob)
    yes_exp = np.exp(yes_logprob - anchor)
    no_exp = np.exp(no_logprob - anchor)
    return float(yes_exp / (yes_exp + no_exp))


def run(config: PipelineConfig) -> BranchResult:
    if not config.qwen14b_model_path:
        raise ValueError("qwen14b_model_path is required for qwen14b branch")

    try:
        torch = importlib.import_module("torch")
        vllm = importlib.import_module("vllm")
        mclp_module = importlib.import_module("logits_processor_zoo.vllm")
        MultipleChoiceLogitsProcessor = mclp_module.MultipleChoiceLogitsProcessor
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise RuntimeError(
            "qwen14b branch requires optional dependencies. Install with .[qwen]"
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("qwen14b branch requires CUDA-enabled GPU")

    logger.info("Running branch=qwen14b model=%s", config.qwen14b_model_path)

    test_df = load_test_for_qwen(config)

    tensor_parallel_size = max(1, torch.cuda.device_count())
    llm = vllm.LLM(
        config.qwen14b_model_path,
        quantization="gptq" if "gptq" in config.qwen14b_model_path.lower() else None,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=0.95,
        trust_remote_code=True,
        dtype="half",
        enforce_eager=True,
        max_model_len=2836,
        disable_log_stats=True,
        enable_prefix_caching=True,
        enable_lora=bool(config.qwen14b_lora_path),
        max_lora_rank=32,
    )

    tokenizer = llm.get_tokenizer()

    prompts: list[str] = []
    for row in test_df.itertuples(index=False):
        user_text = build_qwen_prompt(
            subreddit=row.subreddit,
            rule=row.rule,
            positive_1=row.positive_example_1,
            positive_2=row.positive_example_2,
            negative_1=row.negative_example_1,
            negative_2=row.negative_example_2,
            body=row.body,
            max_text_chars=config.max_text_chars,
        )
        messages = [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": user_text},
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        ) + "Answer:"
        prompts.append(prompt)

    mclp = MultipleChoiceLogitsProcessor(tokenizer, choices=["Yes", "No"])

    sampling_params = vllm.SamplingParams(
        skip_special_tokens=True,
        max_tokens=1,
        logits_processors=[mclp],
        logprobs=2,
    )

    generate_kwargs = {"use_tqdm": True}
    if config.qwen14b_lora_path:
        lora_module = importlib.import_module("vllm.lora.request")
        LoRARequest = lora_module.LoRARequest

        generate_kwargs["lora_request"] = LoRARequest("default", 1, config.qwen14b_lora_path)

    outputs = llm.generate(prompts, sampling_params, **generate_kwargs)

    yes_probs: list[float] = []
    for output in outputs:
        token_scores: dict[str, float] = {}
        logprobs = output.outputs[0].logprobs
        if logprobs and logprobs[0]:
            for entry in logprobs[0].values():
                token_scores[(entry.decoded_token or "").strip()] = float(entry.logprob)

        yes_logprob = token_scores.get("Yes", -20.0)
        no_logprob = token_scores.get("No", -20.0)
        yes_probs.append(_binary_softmax(yes_logprob, no_logprob))

    submission = pd.DataFrame(
        {
            "row_id": test_df["row_id"],
            "rule_violation": yes_probs,
        }
    )

    output_path = write_submission(
        submission,
        config.output_dir / "submission_qwen14b.csv",
    )

    return BranchResult(
        name="qwen14b",
        output_path=Path(output_path),
        rows=len(submission),
        metadata={
            "model": config.qwen14b_model_path,
            "tensor_parallel_size": tensor_parallel_size,
            "has_lora": bool(config.qwen14b_lora_path),
        },
    )
