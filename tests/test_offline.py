"""Offline smoke tests (no API key needed): uses a deterministic fake embedder.
Run:  python tests/test_offline.py     (or: pytest tests)"""
import hashlib
import re
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.chunking import SemanticChunker  # noqa: E402
from rag.config import Settings  # noqa: E402
from rag.pipeline import IngestionPipeline, RAGPipeline  # noqa: E402
from rag.retrieval import HybridRetriever  # noqa: E402
from rag.store import VectorStore  # noqa: E402
from benchmark import evaluate_retrieval  # noqa: E402
from types import SimpleNamespace
DIM = 128


class FakeClient:
    """Hashed bag-of-words embeddings: similar vocab -> similar vectors."""
    dim = DIM

    def embed(self, texts, task_type="RETRIEVAL_DOCUMENT", progress=None):
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        n[n == 0] = 1
        return out / n

    def generate(self, prompt, system=None, temperature=0.0):
        return "fake"

    def generate_stream(self, prompt, system=None, temperature=0.2):
        yield "fake answer [1]"


def make_settings(tmp: Path) -> Settings:
    return replace(Settings.from_env(), data_dir=tmp, embed_dim=DIM, min_chunk_chars=100, max_chunk_chars=600)


def test_chunker_splits_on_topic_shift():
    cats = " ".join(["Cats purr and meow. Kittens chase yarn and cats sleep. A cat grooms its fur."] * 3)
    cars = " ".join(["Engines burn fuel. Cars need tyres and fuel. A car engine has pistons."] * 3)
    ch = SemanticChunker(FakeClient().embed, breakpoint_percentile=85, min_chunk_chars=50, max_chunk_chars=2000, overlap_sentences=0)
    chunks = ch.split(cats + " " + cars)
    assert len(chunks) >= 2, chunks
    assert all(len(c) <= 2000 for c in chunks)



def test_end_to_end_persistence_and_hybrid():
    with tempfile.TemporaryDirectory() as d:
        s = make_settings(Path(d))
        client = FakeClient()

        stores = []
        try:
            store = VectorStore(s.index_dir, DIM)
            stores.append(store)
            ing = IngestionPipeline(store, client, s)

            res = ing.ingest_path(
                Path(__file__).resolve().parent.parent
                / "data/sample/rag_overview.md",
                progress=lambda *_: None,
            )
            assert res.status == "ingested" and res.n_chunks >= 2

            assert (
                ing.ingest_path(
                    Path(__file__).resolve().parent.parent
                    / "data/sample/rag_overview.md"
                ).status
                == "skipped"
            )

            n = store.stats()["chunks"]

            store2 = VectorStore(s.index_dir, DIM)
            stores.append(store2)
            assert store2.stats() == store.stats()
            assert store2.index.ntotal == n

            store2.index_path.unlink()

            store3 = VectorStore(s.index_dir, DIM)
            stores.append(store3)
            assert store3.index.ntotal == n

            rag = RAGPipeline(store3, client, s)
            hits = rag.retrieve("Reciprocal Rank Fusion", top_k=3)

            assert hits and any(
                "Reciprocal Rank Fusion" in h.chunk.text for h in hits
            )
            assert any(h.bm25_rank for h in hits)
            assert any(h.dense_rank for h in hits)

            for fusion in ("rrf", "weighted"):
                for alpha in (0.0, 0.5, 1.0):
                    assert rag.retrieve(
                        "FAISS index on disk",
                        top_k=3,
                        alpha=alpha,
                        fusion=fusion,
                    )

            assert "".join(rag.stream_answer("q", hits)).startswith("fake")

            assert store3.delete_document("rag_overview.md")
            assert store3.stats()["chunks"] == 0
            assert store3.index.ntotal == 0
            assert rag.retrieve("anything") == []

        finally:
            for store in reversed(stores):
                store.close()

def test_all_chunking_strategies_ingest_offline():
    """Verify all five chunking strategies through the ingestion pipeline."""

    strategies = ("fixed", "recursive", "token", "markdown", "semantic")

    sample_text = """# Getting Started

Python is a programming language. Developers use Python to build applications.
Python supports functions, classes, and modules. It is widely used for automation.

## Machine Learning

Machine learning uses data to train predictive models.
Models learn patterns from training examples.
Neural networks are used in deep learning applications.
Training requires suitable datasets and evaluation.

## Database Systems

Databases store and organize information.
SQLite is a lightweight relational database.
FAISS supports efficient similarity search over vectors.
Hybrid retrieval combines dense and sparse search methods.
"""

    for strategy in strategies:
        with tempfile.TemporaryDirectory() as d:
            temp_path = Path(d)
            document = temp_path / "test_document.md"
            document.write_text(sample_text, encoding="utf-8")

            settings = replace(
                make_settings(temp_path),
                chunking_strategy=strategy,
                chunk_size=300,
                chunk_overlap=40,
            )

            store = VectorStore(settings.index_dir, DIM)

            try:
                client = FakeClient()
                pipeline = IngestionPipeline(store, client, settings)

                result = pipeline.ingest_path(
                    document,
                    progress=lambda *_: None,
                )

                assert result.status == "ingested", strategy
                assert result.n_chunks > 0, strategy
                assert store.stats()["chunks"] == result.n_chunks
                assert store.index.ntotal == result.n_chunks

                stored_texts = [
                    text for _, text in store.all_texts()
                ]

                if strategy == "markdown":
                    assert any(
                        "Section: Getting Started" in text
                        for text in stored_texts
                    )

                print(
                    f"{strategy.capitalize()} chunking: "
                    f"{result.n_chunks} chunks - PASSED"
                )

            finally:
                store.close()

def make_hit(text: str):
    """Create a lightweight fake retrieval hit for metric testing."""
    return SimpleNamespace(
        chunk=SimpleNamespace(text=text)
    )


def test_precision_recall_mrr_perfect_retrieval():
    """All five results are not required; the relevant result ranks first."""
    hits = [
        make_hit(
            "FAISS is a library for efficient similarity search."
        ),
        make_hit("Python supports functions and classes."),
        make_hit("Machine learning uses training datasets."),
        make_hit("Applications use different programming languages."),
        make_hit("SQLite stores relational database information."),
    ]

    metrics = evaluate_retrieval(hits, ["faiss"])

    assert metrics["precision_at_5"] == 0.2
    assert metrics["recall_at_5"] == 1.0
    assert metrics["mrr_at_5"] == 1.0


def test_precision_recall_mrr_relevant_result_at_rank_three():
    """Verify that MRR reflects the rank of the first relevant result."""
    hits = [
        make_hit("Python supports functions and classes."),
        make_hit("Machine learning uses training datasets."),
        make_hit(
            "FAISS is a library for efficient similarity search."
        ),
        make_hit("SQLite stores relational database information."),
        make_hit("Applications use different programming languages."),
    ]

    metrics = evaluate_retrieval(hits, ["faiss"])

    assert metrics["precision_at_5"] == 0.2
    assert metrics["recall_at_5"] == 1.0
    assert metrics["mrr_at_5"] == round(1 / 3, 4)


def test_precision_recall_mrr_no_relevant_results():
    """All metrics should be zero when no relevant section is retrieved."""
    hits = [
        make_hit("Python supports functions and classes."),
        make_hit("Machine learning uses training datasets."),
    ]

    metrics = evaluate_retrieval(hits, ["faiss"])

    assert metrics["precision_at_5"] == 0.0
    assert metrics["recall_at_5"] == 0.0
    assert metrics["mrr_at_5"] == 0.0

def test_cross_encoder_reranking_changes_order_and_preserves_scores():
    """Verify reranking changes result order without losing fusion scores."""

    class FakeReranker:
        def __init__(self):
            self.calls = 0

        def score(self, query, texts):
            self.calls += 1

            # Give later candidates higher scores.
            return [float(i) for i in range(len(texts))]

    with tempfile.TemporaryDirectory() as d:
        settings = replace(
            make_settings(Path(d)),
            reranker_top_n=20,
        )

        store = VectorStore(settings.index_dir, DIM)

        try:
            client = FakeClient()
            ingestion = IngestionPipeline(store, client, settings)

            sample_file = (
                Path(__file__).resolve().parent.parent
                / "data/sample/rag_overview.md"
            )

            result = ingestion.ingest_path(
                sample_file,
                progress=lambda *_: None,
            )

            assert result.status == "ingested"

            fake_reranker = FakeReranker()

            retriever = HybridRetriever(
                store,
                client,
                settings,
                reranker=fake_reranker,
            )

            top_k = store.stats()["chunks"]

            # First retrieve without reranking.
            original_hits = retriever.retrieve(
                "FAISS hybrid retrieval and ranking",
                top_k=top_k,
                rerank=False,
            )

            assert len(original_hits) >= 2
            assert fake_reranker.calls == 0

            original_scores = {
                hit.chunk.id: hit.score
                for hit in original_hits
            }

            # Retrieve with reranking.
            reranked_hits = retriever.retrieve(
                "FAISS hybrid retrieval and ranking",
                top_k=top_k,
                rerank=True,
            )

            assert fake_reranker.calls == 1
            assert len(reranked_hits) == len(original_hits)

            # The order should change.
            assert (
                reranked_hits[0].chunk.id
                != original_hits[0].chunk.id
            )

            # Reranking scores should be present.
            assert all(
                hit.rerank_score is not None
                for hit in reranked_hits
            )

            # Results should be sorted by reranking score.
            rerank_scores = [
                hit.rerank_score
                for hit in reranked_hits
            ]

            assert rerank_scores == sorted(
                rerank_scores,
                reverse=True,
            )

            # Original fusion scores must remain unchanged.
            for hit in reranked_hits:
                assert hit.score == original_scores[hit.chunk.id]

            # Serialized results should expose rerank_score.
            serialized = reranked_hits[0].to_dict(1)

            assert "rerank_score" in serialized

        finally:
            store.close()


def test_cross_encoder_disabled_does_not_call_reranker():
    """Verify disabled reranking never invokes the Cross-Encoder."""

    class FakeReranker:
        def __init__(self):
            self.calls = 0

        def score(self, query, texts):
            self.calls += 1
            return [1.0] * len(texts)

    with tempfile.TemporaryDirectory() as d:
        settings = make_settings(Path(d))

        store = VectorStore(settings.index_dir, DIM)

        try:
            client = FakeClient()
            ingestion = IngestionPipeline(store, client, settings)

            sample_file = (
                Path(__file__).resolve().parent.parent
                / "data/sample/rag_overview.md"
            )

            result = ingestion.ingest_path(
                sample_file,
                progress=lambda *_: None,
            )

            assert result.status == "ingested"

            fake_reranker = FakeReranker()

            retriever = HybridRetriever(
                store,
                client,
                settings,
                reranker=fake_reranker,
            )

            hits = retriever.retrieve(
                "FAISS vector search",
                top_k=3,
                rerank=False,
            )

            assert hits
            assert fake_reranker.calls == 0

            assert all(
                hit.rerank_score is None
                for hit in hits
            )

        finally:
            store.close()



if __name__ == "__main__":
    test_chunker_splits_on_topic_shift()
    test_end_to_end_persistence_and_hybrid()
    print("All offline tests passed ✅")
