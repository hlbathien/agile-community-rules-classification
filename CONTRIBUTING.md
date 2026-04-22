# Contributing

## Setup
1. Create virtual environment.
2. Install package with development dependencies.
3. Run tests and lint before opening PR.

## Commands
- Install: `pip install -e .[dev]`
- Test: `pytest`
- Lint: `ruff check .`

## Pull Request Rules
- Keep PR focused and small.
- Add tests for behavior changes.
- Include short risk note for model/pipeline changes.
- Do not commit large model checkpoints or generated submissions.
