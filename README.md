# Agile Community Rules Classification

Production-ready, modular pipeline for rule-violation scoring with multiple model branches and rank-based ensemble blending.

## What This Repository Provides
- End-to-end pipeline orchestration through CLI.
- Branch runners for:
  - DeBERTa binary classifier
  - DistilRoBERTa binary classifier
  - DeBERTa AUC-oriented binary classifier
  - Qwen3 embedding semantic retrieval branch
  - Qwen14B vLLM branch
  - Legacy DeBERTa multi-label trainer
- Security controls for safe path handling, prompt sanitization, and output validation.
- Automated tests and CI workflow.

## Quickstart
1. Create and activate virtual environment.
2. Install package:
   - Minimal: `pip install -e .`
   - Development: `pip install -e .[dev]`
   - Full pipeline dependencies: `pip install -e .[transformers,semantic,qwen,dev]`
3. Prepare data files in data directory:
   - `train.csv`
   - `test.csv`
4. Optional: copy and edit `config/pipeline.example.json`.
5. Run pipeline:
   - `acrc --config config/pipeline.example.json run-all`

Outputs are written to `artifacts/` by default.

## Command Reference
- Run all configured branches + blend:
  - `acrc run-all`
- Run one branch:
  - `acrc run-branch deberta`
  - `acrc run-branch distilroberta`
  - `acrc run-branch deberta_auc`
  - `acrc run-branch semantic`
  - `acrc run-branch qwen14b`
- Blend existing branch outputs:
  - `acrc blend --branches deberta semantic distilroberta qwen14b deberta_auc`
- Run legacy multi-label trainer:
  - `acrc run-multilabel --csv-name train_multilabel.csv`

## Data Contract
### Required `train.csv` columns
- `body`
- `rule`
- `subreddit`
- `rule_violation`

Optional training-augmentation columns in `train.csv` and `test.csv`:
- `positive_example_1`
- `positive_example_2`
- `negative_example_1`
- `negative_example_2`

### Required `test.csv` columns
- `row_id`
- `body`
- `rule`
- `subreddit`

Additional required columns for Qwen14B branch:
- `positive_example_1`
- `positive_example_2`
- `negative_example_1`
- `negative_example_2`

## Security and Reliability
- Threat model: see `THREAT_MODEL.md`.
- Security policy: see `SECURITY.md`.
- All file paths are validated under configured base directories.
- Prompt text is sanitized before model inference.
- Final submission values are validated to stay in `[0, 1]`.

## Development Quality Gates
- Lint: `ruff check .`
- Test: `pytest`
- CI workflow runs on push and pull request.

## Repository Layout
- `src/agile_rules_pipeline/`: core package
- `src/agile_rules_pipeline/branches/`: branch runners
- `tests/`: unit tests
- `config/`: example runtime configuration
- `.github/workflows/ci.yml`: CI pipeline

## Notes
- Heavy branches require GPU and optional dependencies.
- vLLM/Qwen branch is designed for CUDA runtime.
- For production deployment, pin model artifact versions and enforce runtime quotas.
