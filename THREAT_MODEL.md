# Threat Model

## Scope
Pipeline ingests CSV data, trains and runs multiple model branches, blends scores, and writes submission files.

## Attack Surface
1. Data ingestion: untrusted CSV paths and malformed rows.
2. Prompt construction: user text injected into LLM prompts.
3. Model loading: remote or local artifact trust and dependency supply-chain risk.
4. Resource usage: large batch sizes causing memory exhaustion.
5. Output integrity: tampered branch files before blending.

## High-Risk Findings
1. Path traversal risk if file joins are not validated.
2. Prompt-injection risk in Qwen branch if control tokens are not sanitized.
3. Resource exhaustion risk in semantic and large-model branches.
4. Supply-chain risk for model artifacts loaded from external registries.

## Implemented Controls
1. Safe path join with base-directory boundary checks.
2. Required-column validation for all CSV contracts.
3. Prompt sanitization for control tokens and control characters.
4. Branch weight validation and normalized weighted blend.
5. Probability range validation before writing final submissions.
6. CI automation for lint and tests.

## Residual Risks
1. External model trust cannot be fully eliminated without artifact signing.
2. LLM prompt-injection can still reduce classification quality.
3. GPU-heavy branches need runtime quotas in production orchestrators.

## Required Operational Controls
1. Pin and verify model artifact versions.
2. Enforce per-job GPU memory and runtime budgets.
3. Restrict write permissions on output directory.
4. Keep branch outputs immutable before blend stage.
