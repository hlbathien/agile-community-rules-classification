"""Thin wrapper for pipeline CLI.

This file preserves the original notebook entrypoint name while routing all
execution through the modular production package.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _main() -> int:
    from agile_rules_pipeline.cli import main

    return main()


if __name__ == "__main__":
    raise SystemExit(_main())
