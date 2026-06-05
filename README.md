# ArchyRAG — Retrieval-Augmented Generation Pipeline

A production-ready RAG system that indexes a PDF document into a persistent vector database and exposes a **FastAPI `POST /ask` endpoint** for grounded question-answering. Answers are always backed by retrieved passages from the document — the model never hallucinates beyond what the context contains.

---

## Project Overview

ArchyRAG implements a **Parent–Child RAG** architecture:

1. **Indexing** — A PDF is split into large *parent* chunks (for rich context) and small *child* chunks (for precise retrieval). Child embeddings are stored in FAISS; parent text is stored in a local file-based docstore.
2. **Retrieval** — At query time, child chunks are semantically matched via cosine similarity, but their full parent chunks are returned to the LLM, giving it more context per retrieved document.
3. **Generation** — Retrieved parent chunks are injected into a prompt and sent to a Groq-hosted LLM (`llama-3.1-8b-instant`) which generates a grounded answer.
4. **Evaluation** — An offline evaluation script (`eval_metrics.py`) measures five RAG quality metrics using LLM-as-a-judge and embedding cosine similarity.

```
PDF → Chunking → FAISS (child vectors) + LocalFileStore (parent text)
                          ↓  (at query time)
            Question → Child Retrieval → Parent Fetch → LLM → Answer
```

---

## Tech Stack

| Layer | Tool / Library | Version |
|---|---|---|
| **Language** | Python | ≥ 3.14 |
| **API Framework** | FastAPI + Uvicorn | ≥ 0.136 / 0.49 |
| **LLM Orchestration** | LangChain | ≥ 1.3.4 |
| **LLM Provider** | Groq Cloud (`langchain-groq`) | ≥ 1.1.2 |
| **LLM Model** | `llama-3.1-8b-instant` (Meta, via Groq) | — |
| **Embeddings** | `all-MiniLM-L6-v2` (HuggingFace, local) | sentence-transformers ≥ 5.5 |
| **Vector Store** | FAISS (CPU) | ≥ 1.14.2 |
| **Docstore** | `langchain-classic` `LocalFileStore` | — |
| **Retriever** | `ParentDocumentRetriever` (langchain-classic) | — |
| **PDF Loader** | PyMuPDF | ≥ 1.27 |
| **Data Validation** | Pydantic v2 | ≥ 2.13 |
| **Env Management** | python-dotenv | ≥ 1.2.2 |
| **Observability** | LangSmith | cloud (free tier) |
| **Package Manager** | uv | — |

---

## Setup Instructions

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd ArchyRAG
```

### 2. Create and activate the virtual environment

```bash
# Using uv (recommended)
uv venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# Or using standard Python
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
uv pip install -r requirements.txt
# or
pip install -r requirements.txt
```

### 4. Configure your Groq API key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=gsk_your_groq_api_key_here
```

> Get a free API key at [console.groq.com](https://console.groq.com).

### 5. Add your PDF

Place your PDF in `RAG/Document.pdf`. The project ships with a RAG survey paper by default.

### 6. Build the vector database

Run this **once** to index the PDF into FAISS + the local docstore:

```bash
python RAG/rebuild_db.py
```

This creates:
```
RAG/
└── RAG/
    ├── faiss_db/       ← FAISS vector index
    └── parent_store/   ← Parent document text store
```

---

## LangSmith Tracing

[LangSmith](https://smith.langchain.com) gives you full observability into every step of the RAG pipeline — retrieval, prompt construction, LLM call, and output parsing — with zero code changes. All LangChain components are auto-instrumented.

### What gets traced

Every `POST /ask` request creates a **trace** in LangSmith showing:

| Step | What you see |
|---|---|
| `ParentDocumentRetriever` | Query, number of docs retrieved, latency |
| `ChatPromptTemplate` | Full formatted prompt sent to the LLM |
| `ChatGroq` | Token counts (input / output), cost estimate, latency, raw response |
| `StrOutputParser` | Final string output |

Evaluation runs (`eval_metrics.py`) produce one trace per test question, letting you compare retrieval quality across runs.

### Setup

**Step 1 — Create a LangSmith account**

Sign up for free at [smith.langchain.com](https://smith.langchain.com). Navigate to **Settings → API Keys** and create a new key.

**Step 2 — Add your key to `.env`**

```env
# Groq
GROQ_API_KEY=gsk_your_groq_api_key_here

# LangSmith
LANGCHAIN_TRACING_V2 = "true"
LANGCHAIN_API_KEY    = "ls__your_langsmith_key_here"
LANGCHAIN_PROJECT    = "ArchyRAG"
LANGCHAIN_ENDPOINT   = "https://api.smith.langchain.com"
```

**Step 3 — Run as normal**

```bash
python -m uvicorn RAG.App:app --host 127.0.0.1 --port 8080 --reload
```

When the key is detected, you will see:

```
[LangSmith] Tracing enabled → project: ArchyRAG
```

**Step 4 — View traces**

Open [smith.langchain.com](https://smith.langchain.com) → select the **ArchyRAG** project. Each API call appears as a run tree you can expand step-by-step.

### Disabling tracing

Leave `LANGCHAIN_API_KEY` unset (or set it to the placeholder value) — the app will print:

```
[LangSmith] Tracing disabled (no LANGCHAIN_API_KEY set)
```

and run normally without sending any data to LangSmith.

---

## Running the FastAPI Server


```bash
# From the project root (d:\ArchyRAG)
python -m uvicorn RAG.App:app --host 127.0.0.1 --port 8080 --reload
```

You should see:

```
[Startup] Loading embeddings...
[Startup] Loading FAISS index...
[Startup] Connecting to Groq LLM...
[Startup] RAG API ready.
INFO:     Uvicorn running on http://127.0.0.1:8080
```

> **Interactive API docs** are available at `http://127.0.0.1:8080/docs` (Swagger UI).

You can also run directly with Python:

```bash
python RAG/App.py
```

---

## API Endpoint Details

### `POST /ask`

Accepts a natural-language question and returns a grounded answer with source citations.

**URL:** `http://127.0.0.1:8080/ask`

**Request**

| Field | Type | Required | Description |
|---|---|---|---|
| `question` | `string` | ✅ | The question to ask about the PDF content |

```json
{
  "question": "What is Retrieval-Augmented Generation?"
}
```

**Response**

| Field | Type | Description |
|---|---|---|
| `answer` | `string` | The generated answer grounded in the document |
| `sources` | `list[string]` | Deduplicated list of source PDF pages used |

```json
{
  "answer": "Retrieval-Augmented Generation (RAG) is a technique that ...",
  "sources": [
    "Document.pdf (Page 1)",
    "Document.pdf (Page 3)"
  ]
}
```

**Error Response**

```json
{
  "detail": "An error occurred during generation: <error message>"
}
```

**cURL example:**

```bash
curl -X POST "http://127.0.0.1:8080/ask" \
     -H "Content-Type: application/json" \
     -d '{"question": "What is Retrieval-Augmented Generation?"}'
```

**PowerShell example:**

```powershell
Invoke-RestMethod -Method POST `
  -Uri "http://127.0.0.1:8080/ask" `
  -ContentType "application/json" `
  -Body '{"question": "What is Retrieval-Augmented Generation?"}'
```

---

## Example Questions & Responses

### Example 1

**Request:**
```json
{ "question": "What is Retrieval-Augmented Generation?" }
```

**Response:**
```json
{
  "answer": "Retrieval-Augmented Generation (RAG) is a technique that incorporates knowledge from external databases to enhance the accuracy and credibility of large language models (LLMs), particularly for knowledge-intensive tasks. It combines LLMs' intrinsic knowledge with dynamic external repositories, allowing the model to retrieve relevant information before generating a response.",
  "sources": ["Document.pdf (Page 1)", "Document.pdf (Page 2)"]
}
```

---

### Example 2

**Request:**
```json
{ "question": "What is Advanced RAG?" }
```

**Response:**
```json
{
  "answer": "Advanced RAG introduces specific improvements over Naive RAG through pre-retrieval and post-retrieval strategies. It uses optimised indexing techniques such as sliding window chunking, metadata enrichment, and fine-grained splits. It also applies re-ranking and context compression after retrieval to overcome the precision and recall limitations of Naive RAG.",
  "sources": ["Document.pdf (Page 5)", "Document.pdf (Page 6)"]
}
```

---

### Example 3

**Request:**
```json
{ "question": "What are the three paradigms of RAG?" }
```

**Response:**
```json
{
  "answer": "The three paradigms of RAG research are: (1) Naive RAG — the basic retrieve-then-read pipeline; (2) Advanced RAG — which adds pre- and post-retrieval optimisations; and (3) Modular RAG — a flexible framework that composes specialised modules for retrieval, re-ranking, fusion, and generation.",
  "sources": ["Document.pdf (Page 3)", "Document.pdf (Page 4)"]
}
```

---

## Model Choices and Reasons

### Embedding Model — `all-MiniLM-L6-v2`

| Property | Detail |
|---|---|
| **Source** | HuggingFace / sentence-transformers |
| **Runs** | Fully locally — no API calls, no cost |
| **Dimension** | 384 |
| **Speed** | Very fast on CPU (< 1s for typical chunks) |
| **Why chosen** | Excellent semantic similarity performance for its size; widely benchmarked; zero latency after initial download; keeps the system self-contained and offline-capable for embedding |

### LLM — `llama-3.1-8b-instant` via Groq

| Property | Detail |
|---|---|
| **Provider** | Groq Cloud (free tier available) |
| **Model** | Meta Llama 3.1 8B Instruct |
| **Context window** | 128 k tokens |
| **Latency** | Typically < 1 s (Groq's LPU hardware) |
| **Why chosen** | Best-in-class speed on Groq's LPU inference hardware; strong instruction-following for RAG prompts; free tier is sufficient for development and evaluation; `temperature=0.1` keeps answers factual and deterministic |

### Vector Store — FAISS (CPU)

Chosen for its **zero-infrastructure overhead** — no server to run, no Docker required. The entire index is a folder of files that loads in milliseconds and persists across restarts.

### Retrieval Strategy — Parent–Child (`ParentDocumentRetriever`)

Small child chunks (400 chars) are embedded for **precise semantic matching**. When a child chunk is retrieved, its large parent chunk (2 000 chars) is returned to the LLM. This gives the LLM **rich, coherent context** without degrading embedding precision — the best of both worlds.

---

## Running the Evaluation

To measure the quality of your RAG pipeline against benchmark questions:

```bash
python RAG/eval_metrics.py
```

**Metrics computed:**

| Metric | Method | What it measures |
|---|---|---|
| Context Relevance | LLM-as-judge | How relevant the retrieved context is to the question |
| Answer Faithfulness | LLM-as-judge | Whether the answer is fully supported by the context |
| Answer Relevance | LLM-as-judge | How directly the answer addresses the question |
| Semantic Correctness | Cosine similarity | Embedding-level similarity between answer and ground truth |
| Retrieval Cosine Sim | Cosine similarity | Embedding-level overlap between question and context |

**Benchmark results (RAG survey paper):**

```
Average Context Relevance (LLM Judge)  : 0.92 / 1.00
Average Retrieval Cosine Similarity    : 0.59 / 1.00
Average Answer Faithfulness (LLM Judge): 0.97 / 1.00
Average Answer Relevance (LLM Judge)   : 0.93 / 1.00
Average Semantic Correctness (vs GT)   : 0.85 / 1.00
```

---

## Project Structure

```
ArchyRAG/
├── .env                        ← Groq API key (not committed)
├── .gitignore
├── pyproject.toml              ← Project metadata & pinned dependencies
├── requirements.txt            ← Pip-installable dependency list
├── README.md
└── RAG/
    ├── Document.pdf            ← Source PDF document
    ├── Rag_pipeline.ipynb      ← Part 1: Exploration notebook (indexing)
    ├── Rag_pipeline_Pt_2.py    ← Part 2: Interactive CLI with chat memory
    ├── rebuild_db.py           ← Rebuilds FAISS + docstore from scratch
    ├── App.py                  ← FastAPI server (POST /ask)
    ├── eval_metrics.py         ← Offline RAG evaluation script
    └── RAG/
        ├── faiss_db/           ← Persisted FAISS index (auto-generated)
        └── parent_store/       ← Persisted parent docstore (auto-generated)
```

---

## Limitations

| # | Limitation | Detail |
|---|---|---|
| 1 | **Single document** | The pipeline indexes one PDF at a time. Multi-document support would require metadata filtering or a separate index per document. |
| 2 | **No chat memory in API** | `POST /ask` is stateless — each request is independent. Conversational context is only available in the CLI (`Rag_pipeline_Pt_2.py`). |
| 3 | **Groq rate limits** | The free Groq tier enforces token-per-minute limits. Heavy use or long documents may trigger `429 Rate Limit` errors. |
| 4 | **English only** | The embedding model (`all-MiniLM-L6-v2`) and the LLM prompts are optimised for English content. |
| 5 | **Static index** | The vector database must be rebuilt manually (via `rebuild_db.py`) when the source PDF changes — there is no live re-indexing. |
| 6 | **CPU-only embeddings** | Embedding runs on CPU, which is fast enough for this scale but would become a bottleneck for very large corpora (> 10 000 pages). |
| 7 | **Context window ceiling** | Each query retrieves 8 parent chunks (≈ 16 000 characters). For very broad questions this may not cover all relevant sections of a large document. |
| 8 | **Retrieval Cosine Similarity gap** | The evaluation shows a retrieval cosine similarity of ~0.59, which is expected when comparing a short question embedding against a long, mixed-content parent chunk. This is a known trade-off of the parent-child strategy. |
