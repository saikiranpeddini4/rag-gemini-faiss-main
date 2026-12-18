
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    # --------------------------------------------------
    # Gemini AI
    # --------------------------------------------------
    api_key: str = ""
    embed_model: str = "gemini-embedding-001"
    gen_model: str = "gemini-3.5-flash-lite"

    embed_dim: int = 768
    embed_batch_size: int = 32
    embed_min_interval: float = 0.7
    max_retries: int = 6

    # --------------------------------------------------
    # Storage
    # --------------------------------------------------
    data_dir: Path = BASE_DIR / "data"

    # --------------------------------------------------
    # Semantic chunking
    # --------------------------------------------------
    breakpoint_percentile: float = 90.0
    buffer_size: int = 1
    min_chunk_chars: int = 300
    max_chunk_chars: int = 1800
    overlap_sentences: int = 1

    # --------------------------------------------------
    # Other chunking strategies
    # --------------------------------------------------
    chunking_strategy: str = "semantic"
    chunk_size: int = 500
    chunk_overlap: int = 75

    # --------------------------------------------------
    # Retrieval
    # --------------------------------------------------
    top_k: int = 5
    fusion: str = "rrf"
    alpha: float = 0.5
    rrf_k: int = 60
    candidate_multiplier: int = 4

    # --------------------------------------------------
    # Cross-encoder reranking
    # --------------------------------------------------
    reranker_enabled: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_top_n: int = 20

    # --------------------------------------------------
    # Storage paths
    # --------------------------------------------------
    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    # --------------------------------------------------
    # Environment configuration
    # --------------------------------------------------
    @classmethod
    def from_env(cls) -> "Settings":

        data_dir = Path(
            os.getenv("DATA_DIR", str(BASE_DIR / "data"))
        )

        if not data_dir.is_absolute():
            data_dir = (BASE_DIR / data_dir).resolve()

        return cls(
            # Gemini
            api_key=(
                os.getenv("GEMINI_API_KEY")
                or os.getenv("GOOGLE_API_KEY")
                or ""
            ),
            embed_model=os.getenv(
                "GEMINI_EMBED_MODEL",
                cls.embed_model,
            ),
            gen_model=os.getenv(
                "GEMINI_GEN_MODEL",
                cls.gen_model,
            ),
            embed_dim=int(
                os.getenv("EMBED_DIM", cls.embed_dim)
            ),
            embed_batch_size=int(
                os.getenv(
                    "EMBED_BATCH_SIZE",
                    cls.embed_batch_size,
                )
            ),
            embed_min_interval=float(
                os.getenv(
                    "EMBED_MIN_INTERVAL",
                    cls.embed_min_interval,
                )
            ),
            max_retries=int(
                os.getenv("MAX_RETRIES", cls.max_retries)
            ),

            # Storage
            data_dir=data_dir,

            # Chunking
            chunking_strategy=os.getenv(
                "CHUNKING_STRATEGY",
                cls.chunking_strategy,
            ).lower(),
            chunk_size=int(
                os.getenv("CHUNK_SIZE", cls.chunk_size)
            ),
            chunk_overlap=int(
                os.getenv(
                    "CHUNK_OVERLAP",
                    cls.chunk_overlap,
                )
            ),
            breakpoint_percentile=float(
                os.getenv(
                    "BREAKPOINT_PERCENTILE",
                    cls.breakpoint_percentile,
                )
            ),
            buffer_size=int(
                os.getenv("BUFFER_SIZE", cls.buffer_size)
            ),
            min_chunk_chars=int(
                os.getenv(
                    "MIN_CHUNK_CHARS",
                    cls.min_chunk_chars,
                )
            ),
            max_chunk_chars=int(
                os.getenv(
                    "MAX_CHUNK_CHARS",
                    cls.max_chunk_chars,
                )
            ),
            overlap_sentences=int(
                os.getenv(
                    "OVERLAP_SENTENCES",
                    cls.overlap_sentences,
                )
            ),

            # Retrieval
            top_k=int(os.getenv("TOP_K", cls.top_k)),
            fusion=os.getenv("FUSION", cls.fusion).lower(),
            alpha=float(os.getenv("ALPHA", cls.alpha)),
            rrf_k=int(os.getenv("RRF_K", cls.rrf_k)),
            candidate_multiplier=int(
                os.getenv(
                    "CANDIDATE_MULTIPLIER",
                    cls.candidate_multiplier,
                )
            ),

            # Cross-encoder reranking
            reranker_enabled=os.getenv(
                "RERANKER_ENABLED",
                "false",
            ).lower() in {"1", "true", "yes", "on"},

            reranker_model=os.getenv(
                "RERANKER_MODEL",
                cls.reranker_model,
            ),

            reranker_top_n=int(
                os.getenv(
                    "RERANKER_TOP_N",
                    cls.reranker_top_n,
                )
            ),
        )
