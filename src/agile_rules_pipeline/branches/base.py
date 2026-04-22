from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass(slots=True)
class BranchResult:
    name: str
    output_path: Path
    rows: int
    metadata: dict[str, Any] = field(default_factory=dict)


class BranchRunner(Protocol):
    def run(self) -> BranchResult:
        ...
