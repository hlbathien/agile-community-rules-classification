# Strict Adversarial Code Review

## Review Scope
- Data ingestion and file access
- Feature engineering and prompt construction
- Model branch execution
- Ensemble blending and output generation
- CI and repository publication controls

## Findings and Fix Status

### 1. Path traversal in file operations
- Risk: reading or writing files outside intended workspace.
- Severity: Critical
- Fix: implemented `safe_join` and centralized CSV load/write through guarded I/O helpers.
- Status: Fixed

### 2. Prompt-injection via unsanitized user text
- Risk: adversarial text modifies LLM behavior.
- Severity: High
- Fix: added `sanitize_prompt_text` and prompt builders that sanitize all dynamic fields.
- Status: Fixed

### 3. Resource exhaustion risk in heavy branches
- Risk: memory/OOM failure and service instability.
- Severity: High
- Fix: centralized runtime config, bounded batch/token settings, branch-level optional dependency guards, explicit GPU requirement checks for Qwen14B.
- Status: Mitigated

### 4. Inconsistent branch blending assumptions
- Risk: invalid blend from bad weights or missing outputs.
- Severity: Medium
- Fix: enforced branch weight validation and normalized active branch weights in pipeline.
- Status: Fixed

### 5. Missing reproducibility and audit trail
- Risk: hard to trace run conditions and errors.
- Severity: Medium
- Fix: added manifest output with branch status, outputs, config snapshot, timestamps.
- Status: Fixed

### 6. Missing automated quality gates
- Risk: regressions merge undetected.
- Severity: High
- Fix: added CI workflow for lint and tests.
- Status: Fixed

## Remaining Risks
1. External model artifact trust remains supply-chain sensitive.
2. Prompt-injection can still degrade model quality, even when sanitized.
3. GPU branches still require deployment-level quota and isolation.

## Recommended Operational Controls
1. Pin model artifact versions and checksums.
2. Run heavy branches in isolated jobs with strict memory/time budgets.
3. Keep submission artifacts immutable between branch output and blend.
4. Review and update threat model at each major model/config change.
