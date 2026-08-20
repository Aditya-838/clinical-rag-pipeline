# Clinical RAG Pipeline

A retrieval-augmented generation (RAG) pipeline for answering clinical questions using the WHO IMAI Acute Care clinical document.

## Overview

The system retrieves relevant clinical passages from the WHO IMAI Acute Care document and uses the Gemini API to generate answers grounded in the retrieved context.

The project demonstrates:

- RAG pipeline development
- Embedding-based semantic retrieval
- FAISS vector search
- Retrieval evaluation and optimization
- Gemini API integration
- Prompt-based generation
- Lightweight workflow orchestration
- Basic grounding validation
- Retrieval and generation evaluation

## Setup

## Data

The pipeline was developed and evaluated using the WHO IMAI Acute Care document.

The source PDF is not included in this repository. Place the document at:

`data/WHO_CDS_IMAI_2004.1.pdf`

before running the pipeline.

### Requirements

- Python 3.10+
- Google Gemini API key

### Installation

Clone the repository and create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```text
GEMINI_API_KEY=your_api_key_here
```

Do not commit the `.env` file or expose the API key.

## Architecture

```text
User Question
      ↓
Qwen3-Embedding-0.6B
      ↓
FAISS Vector Search
      ↓
Top-k Clinical Chunks
      ↓
Context Construction
      ↓
Gemini API
      ↓
Generated Answer
      ↓
Grounding Check
      ↓
Answer + Sources
```

## RAG Pipeline

### 1. Document Loading

The WHO IMAI Acute Care PDF is loaded using PyPDF.

The initial retrieval corpus uses pages 6–113. Introductory/navigation pages and non-clinical recording material are excluded from the retrieval corpus.

### 2. Chunking

The document is split using paragraph-aware chunking.

The final baseline uses:

- Chunk size: 1,000 characters
- Overlap: 200 characters
- Source page metadata
- Clinical section metadata

Each chunk retains its source page information so retrieved content can be traced back to the original document.

### 3. Embeddings

`Qwen3-Embedding-0.6B` is used to create embeddings for document chunks and user queries.

Query embeddings use the model's query-specific retrieval format.

### 4. Vector Search

FAISS `IndexFlatIP` is used for local vector similarity search.

Embeddings are L2-normalized before inner-product search, making the retrieval score equivalent to cosine similarity.

## Retrieval Evaluation

A 10-question evaluation set was created using questions covering different clinical sections of the WHO document.

The baseline achieved:

- Top-5 expected-page coverage: **10/10**
- Rank-1 expected-page retrieval: **8/10**

Two controlled retrieval experiments were performed:

1. Increasing retrieval depth from `k=5` to `k=7`
2. Stopping chunks at clinical section boundaries

Neither experiment improved the Rank-1 result, so both changes were reverted.

The final retrieval configuration therefore retains the simpler 1,000-character / 200-character chunking strategy.

## GenAI Workflow

Gemini is used through its API for answer generation.

The generation prompt instructs the model to:

- Use only the retrieved clinical context
- Avoid outside medical knowledge
- State when the provided context is insufficient
- Answer the user's question using the retrieved document

## Orchestration

A lightweight `orchestrator.py` coordinates the workflow:

```text
Question
   ↓
Retrieve context
   ↓
Generate answer
   ↓
Grounding check
   ↓
Return answer and sources
```

No external orchestration framework is used.

The grounding check provides a basic lexical-overlap validation signal between the generated answer and retrieved context.

## Generation Evaluation

The same 10-question evaluation set was used to evaluate generated answers.

The 10 generated answers were manually reviewed for:

- Relevance
- Completeness
- Grounding

Results:

- Relevant: **10/10 (100%)**
- Complete: **9/10 (90%)**
- Grounding: **10/10 (100%)** based on qualitative review of retrieved source pages

This is a manual evaluation and is not presented as an automated factual-accuracy benchmark.

## Usage

### Test RAG generation

```bash
python -m src.test_rag_generation
```

### Test the orchestrator

```bash
python -m src.test_orchestrator
```

### Evaluate retrieval

```bash
python -m src.evaluate_retrieval
```

### Evaluate generation

```bash
python -m src.evaluate_generation
```

The generation evaluation saves progress after each successful API request and can resume without regenerating completed questions.

## Project Structure

```text
clinical-rag-pipeline/
│
├── data/
│   ├── WHO_CDS_IMAI_2004.1.pdf
│   ├── evaluation.json
│   ├── generation_evaluation.json
│   └── generation_results.json
│
├── src/
│   ├── pdf_loader.py
│   ├── chunker.py
│   ├── sections.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── rag_pipeline.py
│   ├── generator.py
│   ├── orchestrator.py
│   ├── test_rag_generation.py
│   ├── test_orchestrator.py
│   ├── evaluate_retrieval.py
│   └── evaluate_generation.py
│
├── DECISIONS.md
├── README.md
└── requirements.txt
```

## Key Technologies

- Python
- PyPDF
- Qwen3-Embedding-0.6B
- FAISS
- Google Gemini API
- NumPy
- python-dotenv

## Current Results

The project currently demonstrates:

| Capability | Evidence |
|---|---|
| RAG pipeline | PDF → chunks → embeddings → FAISS → generation |
| Vector database/search | FAISS `IndexFlatIP` |
| Embedding model | Qwen3-Embedding-0.6B |
| Retrieval optimization | Controlled `k` and chunk-boundary experiments |
| GenAI API | Gemini API |
| Prompt workflow | Retrieved context → context-constrained generation |
| Orchestration | `orchestrator.py` |
| Grounding validation | Basic lexical-overlap check |
| Retrieval evaluation | 10-question evaluation |
| Generation evaluation | 10-question manual evaluation |

## Limitations

The retrieval evaluation measures expected-page coverage rather than exact semantic relevance of every retrieved chunk.

The generation evaluation is manual and does not establish factual accuracy through an independent automated benchmark.

The grounding check is a simple lexical-overlap heuristic and should not be interpreted as a semantic factuality evaluator.
