
# Gemini + FAISS Hybrid RAG

A local-first Retrieval-Augmented Generation (RAG) application built with Python, Google Gemini, FAISS, BM25, and Streamlit.

The application allows users to upload documents, process them using configurable chunking strategies, retrieve relevant information through hybrid search, and generate grounded answers with source citations.

## Project Overview

Traditional language models can generate incorrect or unsupported answers when they lack access to relevant external information.

This project addresses that limitation through Retrieval-Augmented Generation:

1. Upload documents.
2. Extract and split document content into chunks.
3. Generate document embeddings using Gemini.
4. Store vectors in FAISS and document metadata in SQLite.
5. Retrieve relevant chunks using dense and sparse search.
6. Optionally rerank retrieved candidates using a Cross-Encoder.
7. Generate grounded responses using Gemini with source citations.

## Key Features

- PDF, DOCX, TXT, and Markdown document ingestion.
- Five configurable chunking strategies:
  - Fixed-size chunking
  - Recursive chunking
  - Token-based chunking
  - Markdown-aware chunking
  - Semantic chunking
- Gemini embedding generation.
- FAISS vector search using cosine similarity.
- BM25 sparse keyword retrieval.
- Hybrid retrieval using:
  - Reciprocal Rank Fusion (RRF)
  - Weighted score fusion
- Optional local Cross-Encoder reranking.
- Gemini answer generation with streaming.
- Source references and expandable retrieved context.
- Optional follow-up question rewriting.
- Persistent FAISS and SQLite storage.
- Automatic FAISS index reconstruction from stored vectors.
- Offline tests using a deterministic fake embedding client.
- Benchmarking across chunking strategies and retrieval configurations.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Frontend | Streamlit |
| LLM | Google Gemini |
| Generation model | gemini-3.5-flash-lite |
| Embedding model | gemini-embedding-001 |
| Vector database | FAISS |
| Metadata and persistence | SQLite |
| Sparse retrieval | BM25 |
| Hybrid fusion | RRF / Weighted fusion |
| Optional reranking | Sentence Transformers Cross-Encoder |
| Testing | Pytest |

## System Architecture

### 1. Document ingestion

```text
Uploaded Document
       |
       v
 Document Loader
       |
       v
 Text Extraction
       |
       v
 Chunking Strategy
       |
       v
 Gemini Embeddings
       |
       +--------------------+
       |                    |
       v                    v
   FAISS Index           SQLite
   Vector Search         Text + Metadata
```

### 2. Query and retrieval

```text
User Question
      |
      v
Optional Follow-up Rewriting
      |
      v
+--------------------------+
|     Hybrid Retrieval     |
|                          |
|  Dense Search (FAISS)    |
|  Sparse Search (BM25)    |
+--------------------------+
      |
      v
  Score Fusion
  (RRF / Weighted)
      |
      v
Optional Cross-Encoder Reranking
      |
      v
  Top-K Relevant Chunks
      |
      v
 Gemini Answer Generation
      |
      v
 Grounded Answer + Citations
```

## Chunking Strategies

The application supports five chunking approaches.

| Strategy | Description |
|---|---|
| Fixed | Splits text into fixed-size chunks with overlap. |
| Recursive | Uses preferred separators to split text while preserving boundaries where possible. |
| Token | Splits content based on token limits, with a fallback approximation when the optional tokenizer is unavailable. |
| Markdown | Preserves Markdown heading hierarchy and section context. |
| Semantic | Uses embedding similarity between sentences to identify topic changes. |

Chunking parameters can be configured through the application and environment settings.

## Hybrid Retrieval

The retrieval system combines two complementary search approaches.

### Dense retrieval

- Uses Gemini document and query embeddings.
- Stores normalized vectors in FAISS.
- Uses inner-product similarity to approximate cosine similarity.

### Sparse retrieval

- Uses BM25 keyword matching.
- Helps retrieve content containing important terms and exact terminology.

### Score fusion

The two result lists are combined using either:

- Reciprocal Rank Fusion (RRF)
- Weighted score fusion

This helps combine semantic relevance with keyword relevance.

## Optional Cross-Encoder Reranking

The project supports an optional second-stage reranking component.

Model:

`cross-encoder/ms-marco-MiniLM-L-6-v2`

Workflow:

1. Retrieve candidate chunks using hybrid search.
2. Select a candidate pool.
3. Score query-document pairs using the Cross-Encoder.
4. Sort candidates by reranking score.
5. Return the final top-K results.

The reranker runs locally after model download and does not require an additional Gemini generation request.

Reranking is disabled by default.

Enable it in `.env`:

```env
RERANKER_ENABLED=true
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
RERANKER_TOP_N=20
```

Install the optional dependency:

```powershell
python -m pip install -r requirements-reranker.txt
```

The first model use downloads the model if it is not already cached.

## Installation and Setup

### Prerequisites

- Python 3.10 or later
- Google Gemini API key
- Internet connection for Gemini API access
- Windows, Linux, or macOS

### 1. Clone the repository

```powershell
git clone https://github.com/Medharametla-keerthana/rag-gemini-faiss.git
cd rag-gemini-faiss
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file using `.env.example` as a reference.

Configure your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_GEN_MODEL=gemini-3.5-flash-lite
GEMINI_EMBED_MODEL=gemini-embedding-001
```

Do not commit your `.env` file or expose your API key.

### 5. Run the application

```powershell
streamlit run app.py
```

Streamlit will provide a local URL to open the application in your browser.

## Running Tests

Run the offline test suite:

```powershell
python -m pytest -q
```

The tests cover chunking, ingestion, persistence, hybrid retrieval, evaluation metrics, and optional reranking behavior.

The offline tests use a deterministic fake embedding client, so they do not require a Gemini API key.

## Benchmarking

The project includes a benchmark script to compare the supported chunking strategies.

Run:

```powershell
python benchmark.py
```

The benchmark evaluates:

| Metric | Description |
|---|---|
| Chunk count | Number of chunks generated |
| Average chunk size | Average chunk length |
| Ingestion time | Time taken for document processing |
| Retrieval latency | Average retrieval time |
| Keyword Coverage Hit@5 | Project-specific query-term coverage measure |
| Precision@5 | Precision using the benchmark's section-relevance labels |
| Recall@5 | Coverage of expected relevant sections |
| MRR@5 | Reciprocal rank of the first relevant result |

### Experimental results

The following results were obtained using the project's sample document and 10 benchmark questions per strategy.

| Chunking Strategy | Chunks | Precision@5 | Recall@5 | MRR@5 |
|---|---:|---:|---:|---:|
| Fixed | 5 | 0.34 | 1.00 | 1.00 |
| Recursive | 6 | 0.32 | 1.00 | 1.00 |
| Token | 2 | 0.22 | 1.00 | 0.95 |
| Markdown | 6 | 0.42 | 1.00 | 1.00 |
| Semantic | 2 | 0.20 | 1.00 | 0.95 |

**Observation:** Markdown chunking achieved the highest Precision@5 in this particular sample benchmark. Recursive and Markdown chunking also achieved an MRR@5 of 1.00.

These are preliminary results, not a universal ranking of chunking strategies. The small sample document, section-level relevance labels, and differences in chunk counts limit generalization.

### Cross-Encoder comparison

A separate experiment compared hybrid retrieval before and after enabling Cross-Encoder reranking.

| Measurement | Before reranking | After reranking |
|---|---:|---:|
| Questions compared | 50 | 50 |
| Rankings changed | — | 29 (58%) |
| Average retrieval latency | 1147.91 ms | 1413.15 ms |
| Median retrieval latency | 1122.74 ms | 1213.92 ms |

The experiment showed that reranking changed the order of retrieved chunks for 58% of the compared questions.

The additional latency is a trade-off. A changed ranking does not necessarily indicate improved relevance, so precision, recall, and MRR should also be considered.

The first reranking request may include model initialization time. Larger datasets and manually verified relevance labels are needed for stronger conclusions.

Detailed benchmark outputs are generated locally and are not required to run the application.

## Project Structure

```text
rag-gemini-faiss/
│
├── app.py
├── ingest.py
├── query.py
├── benchmark.py
├── benchmark_questions.json
│
├── rag/
│   ├── config.py
│   ├── gemini_client.py
│   ├── loaders.py
│   ├── chunking.py
│   ├── store.py
│   ├── retrieval.py
│   └── pipeline.py
│
├── data/
│   └── sample/
│       └── rag_overview.md
│
├── tests/
│   └── test_offline.py
│
├── requirements.txt
├── requirements-reranker.txt
├── .env.example
├── .gitignore
└── README.md
```

Runtime-generated indexes, uploaded documents, and local environment files are stored separately and should not be committed.

## Future Improvements

- Evaluate on larger and more diverse document collections.
- Use manually verified relevance judgments for retrieval evaluation.
- Compare additional embedding models.
- Explore advanced retrieval methods such as query expansion and metadata filtering.
- Evaluate reranking quality against latency and resource usage.
- Add more comprehensive end-to-end integration tests.

## Author

**Keerthana Medharametla**

GitHub: [Medharametla-keerthana](https://github.com/Medharametla-keerthana)

---

Built as a practical implementation of hybrid Retrieval-Augmented Generation using Gemini, FAISS, and BM25.
