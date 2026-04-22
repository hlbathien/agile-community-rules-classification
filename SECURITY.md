# Security Policy

## Scope
This repository contains ML pipeline code for rule-violation classification. Inputs, model artifacts, and runtime resources must be treated as potentially adversarial.

## Supported Versions
Only latest main branch is supported.

## Reporting
Please open a private security report through repository security advisory channel.

## Hardening Requirements
- Validate all file paths against configured base directories.
- Sanitize prompt text before LLM inference.
- Enforce resource limits on batch size, token length, and dataset size.
- Prefer pinned model artifacts and verify source integrity.
- Run CI security checks before release.

## Residual Risks
- LLM prompt-injection attacks can still degrade quality.
- Supply-chain risk exists for remote model downloads.
- Large-model branches require strict GPU quota controls in production.
