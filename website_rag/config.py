from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_SEED_URL = "https://docs.python.org/3/tutorial/index.html"
DEFAULT_SCOPE_PREFIX = "/3/"


@dataclass(frozen=True)
class Settings:
    seed_url: str = DEFAULT_SEED_URL
    scope_prefix: str = DEFAULT_SCOPE_PREFIX
    max_pages: int = 20
    data_dir: Path = Path("data")
    persist_dir: Path = Path("data/chroma")
    collection_name: str = "python-docs"
    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o-mini"
    chunk_size: int = 900
    chunk_overlap: int = 120
    retrieval_k: int = 5
    request_timeout: int = 20
    chat_input_usd_per_1m: float = 0.15
    chat_output_usd_per_1m: float = 0.60
    embedding_usd_per_1m: float = 0.02

    @classmethod
    def from_env(cls, **overrides: object) -> "Settings":
        load_dotenv()
        values: dict[str, object] = {
            "embedding_model": os.getenv("EMBEDDING_MODEL", cls.embedding_model),
            "chat_model": os.getenv("CHAT_MODEL", cls.chat_model),
            "chat_input_usd_per_1m": float(os.getenv("CHAT_INPUT_USD_PER_1M", cls.chat_input_usd_per_1m)),
            "chat_output_usd_per_1m": float(os.getenv("CHAT_OUTPUT_USD_PER_1M", cls.chat_output_usd_per_1m)),
            "embedding_usd_per_1m": float(os.getenv("EMBEDDING_USD_PER_1M", cls.embedding_usd_per_1m)),
        }
        values.update({key: value for key, value in overrides.items() if value is not None})
        return cls(**values)

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.persist_dir.parent.mkdir(parents=True, exist_ok=True)
