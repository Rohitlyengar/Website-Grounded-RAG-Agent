from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
from typing import Any


def estimate_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """Count tokens with tiktoken when available; use a documented fallback otherwise."""
    try:
        import tiktoken

        try:
            encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    except ImportError:
        # A conservative approximation for environments that skip optional tokenization.
        return max(1, round(len(text) / 4))


@dataclass
class UsageRecord:
    operation: str
    input_tokens: int = 0
    output_tokens: int = 0
    embedding_tokens: int = 0
    estimated_cost_usd: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def cost_for(
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        embedding_tokens: int = 0,
        input_rate: float,
        output_rate: float,
        embedding_rate: float,
) -> float:
    return round(
        (input_tokens / 1_000_000) * input_rate
        + (output_tokens / 1_000_000) * output_rate
        + (embedding_tokens / 1_000_000) * embedding_rate,
        8,
    )


def save_usage(path: Path, records: list[UsageRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([record.to_dict() for record in records], indent=2), encoding="utf-8")


def load_usage(path: Path) -> list[UsageRecord]:
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [UsageRecord(**item) for item in raw]
