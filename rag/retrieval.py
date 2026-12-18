
"""Hybrid retrieval: dense FAISS + sparse BM25 + optional cross-encoder reranking."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi

from .config import Settings
from .store import Chunk, VectorStore


_TOKEN = re.compile(r"\w+", re.UNICODE)

_STOP = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for",
    "with", "is", "are", "was", "were", "be", "been", "it", "this",
    "that", "these", "those", "as", "at", "by", "from", "what",
    "which", "who", "how", "do", "does", "did", "i", "you", "we",
    "they", "he", "she",
}


def tokenize(text: str) -> list[str]:
    return [
        token
        for token in _TOKEN.findall(text.lower())
        if token not in _STOP
    ]


class CrossEncoderReranker:
    """Lazy-loaded local cross-encoder reranker."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load_model(self):
        with self._lock:
            if self._model is not None:
                return self._model

            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError(
                    "Cross-encoder reranking is enabled, but "
                    "sentence-transformers is not installed. "
                    "Install it with: "
                    "python -m pip install sentence-transformers"
                ) from exc

            try:
                self._model = CrossEncoder(self.model_name)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not load reranker model "
                    f"'{self.model_name}'. Check your internet "
                    f"connection and model configuration."
                ) from exc

            return self._model

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Score query-document pairs using the cross-encoder."""

        if not texts:
            return []

        model = self._load_model()

        pairs = [(query, text) for text in texts]

        scores = model.predict(
            pairs,
            show_progress_bar=False,
        )

        return [float(score) for score in scores]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense_score: Optional[float] = None
    dense_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    bm25_rank: Optional[int] = None
    rerank_score: Optional[float] = None

    def to_dict(self, idx: int) -> dict:
        return {
            "n": idx,
            "source": self.chunk.doc_name,
            "page": self.chunk.page,
            "text": self.chunk.text,
            "score": round(self.score, 4),
            "dense_rank": self.dense_rank,
            "bm25_rank": self.bm25_rank,
            "rerank_score": (
                round(self.rerank_score, 4)
                if self.rerank_score is not None
                else None
            ),
        }


class HybridRetriever:
    def __init__(
        self,
        store: VectorStore,
        client,
        settings: Settings,
        reranker=None,
    ):
        self.store = store
        self.client = client
        self.s = settings

        # An injected reranker is useful for offline tests.
        self._reranker = reranker

        self._bm25: Optional[BM25Okapi] = None
        self._bm25_ids: list[int] = []
        self._sig: Optional[tuple[int, int]] = None
        self._lock = threading.Lock()

    # --------------------------------------------------
    # BM25 lifecycle
    # --------------------------------------------------
    def _ensure_bm25(self) -> None:
        with self._lock:
            sig = self.store.signature()

            if sig == self._sig:
                return

            rows = self.store.all_texts()

            self._bm25_ids = [row[0] for row in rows]

            self._bm25 = (
                BM25Okapi(
                    [tokenize(text) or ["_"] for _, text in rows]
                )
                if rows
                else None
            )

            self._sig = sig

    def _sparse(self, query: str, k: int) -> list[tuple[int, float]]:
        self._ensure_bm25()

        tokens = tokenize(query)

        if self._bm25 is None or not tokens:
            return []

        scores = self._bm25.get_scores(tokens)
        order = np.argsort(-scores)[:k]

        return [
            (self._bm25_ids[i], float(scores[i]))
            for i in order
            if scores[i] > 0
        ]

    # --------------------------------------------------
    # Dense retrieval
    # --------------------------------------------------
    def _dense(self, query: str, k: int) -> list[tuple[int, float]]:
        if self.store.stats()["vectors"] == 0:
            return []

        qvec = self.client.embed(
            [query],
            "RETRIEVAL_QUERY",
        )[0]

        return self.store.search(qvec, k)

    # --------------------------------------------------
    # Reranker lifecycle
    # --------------------------------------------------
    def _get_reranker(self):
        if self._reranker is None:
            self._reranker = CrossEncoderReranker(
                self.s.reranker_model
            )

        return self._reranker

    # --------------------------------------------------
    # Public retrieval
    # --------------------------------------------------
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        alpha: Optional[float] = None,
        fusion: Optional[str] = None,
        rerank: Optional[bool] = None,
    ) -> list[Hit]:

        top_k = top_k or self.s.top_k
        alpha = self.s.alpha if alpha is None else alpha
        fusion = fusion or self.s.fusion

        use_reranker = (
            self.s.reranker_enabled
            if rerank is None
            else rerank
        )

        # Retrieve enough candidates for reranking.
        fetch_k = max(
            top_k * self.s.candidate_multiplier,
            20,
        )

        if use_reranker:
            fetch_k = max(
                fetch_k,
                self.s.reranker_top_n,
            )

        dense = self._dense(query, fetch_k) if alpha > 0 else []
        sparse = self._sparse(query, fetch_k) if alpha < 1 else []

        d_rank = {
            cid: rank
            for rank, (cid, _) in enumerate(dense, 1)
        }

        s_rank = {
            cid: rank
            for rank, (cid, _) in enumerate(sparse, 1)
        }

        d_score = dict(dense)
        s_score = dict(sparse)

        candidates = set(d_rank) | set(s_rank)

        fused: dict[int, float] = {}

        # Weighted score fusion
        if fusion == "weighted":

            def norm(scores: dict[int, float]) -> dict[int, float]:
                if not scores:
                    return {}

                lo = min(scores.values())
                hi = max(scores.values())

                return {
                    cid: (
                        (score - lo) / (hi - lo)
                        if hi > lo
                        else 1.0
                    )
                    for cid, score in scores.items()
                }

            dn = norm(d_score)
            sn = norm(s_score)

            for cid in candidates:
                fused[cid] = (
                    alpha * dn.get(cid, 0.0)
                    + (1 - alpha) * sn.get(cid, 0.0)
                )

        # Reciprocal Rank Fusion
        else:
            k_rrf = self.s.rrf_k

            for cid in candidates:
                fused[cid] = (
                    alpha * (
                        1 / (k_rrf + d_rank[cid])
                        if cid in d_rank
                        else 0.0
                    )
                    + (1 - alpha) * (
                        1 / (k_rrf + s_rank[cid])
                        if cid in s_rank
                        else 0.0
                    )
                )

        # Sort by hybrid fusion score.
        ranked_candidates = sorted(
            fused.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        if not use_reranker:
            top = ranked_candidates[:top_k]

            chunks = self.store.get_chunks(
                [cid for cid, _ in top]
            )

            return [
                Hit(
                    chunk=chunks[cid],
                    score=score,
                    dense_score=d_score.get(cid),
                    dense_rank=d_rank.get(cid),
                    bm25_score=s_score.get(cid),
                    bm25_rank=s_rank.get(cid),
                )
                for cid, score in top
                if cid in chunks
            ]

        # --------------------------------------------------
        # Cross-encoder reranking
        # --------------------------------------------------
        candidate_limit = max(
            top_k,
            self.s.reranker_top_n,
        )

        candidate_pool = ranked_candidates[:candidate_limit]

        chunks = self.store.get_chunks(
            [cid for cid, _ in candidate_pool]
        )

        valid_candidates = [
            (cid, score)
            for cid, score in candidate_pool
            if cid in chunks
        ]

        if not valid_candidates:
            return []

        reranker = self._get_reranker()

        candidate_texts = [
            chunks[cid].text
            for cid, _ in valid_candidates
        ]

        rerank_scores = reranker.score(
            query,
            candidate_texts,
        )

        if len(rerank_scores) != len(valid_candidates):
            raise ValueError(
                "Reranker returned a different number of scores "
                "than candidate documents."
            )

        reranked = []

        for (cid, fusion_score), rerank_score in zip(
            valid_candidates,
            rerank_scores,
        ):
            reranked.append(
                (
                    cid,
                    fusion_score,
                    float(rerank_score),
                )
            )

        # Sort by cross-encoder score, highest first.
        reranked.sort(
            key=lambda item: item[2],
            reverse=True,
        )

        return [
            Hit(
                chunk=chunks[cid],
                score=fusion_score,
                dense_score=d_score.get(cid),
                dense_rank=d_rank.get(cid),
                bm25_score=s_score.get(cid),
                bm25_rank=s_rank.get(cid),
                rerank_score=rerank_score,
            )
            for cid, fusion_score, rerank_score in reranked[:top_k]
        ]
