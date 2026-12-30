# RAG Intelligence Lab

Professional, reproducible RAG experimentation laboratory demonstrating practical knowledge of retrieval-augmented generation, information retrieval, LLM architectures, and systematic evaluation.

## Overview

RAG Intelligence Lab is a comprehensive toolkit for building, evaluating, and benchmarking RAG systems without paid APIs, cloud resources, or external model calls.

## Features

- **Modular Architecture**: Clean separation of ingestion, indexing, retrieval, generation, and evaluation
- **Multiple Retrieval Methods**: Semantic (vector), lexical (BM25), and hybrid (RRF fusion)
- **Local-First**: Uses sentence-transformers for embeddings locally
- **Comprehensive Evaluation**: Recall@K, Precision@K, MRR, nDCG, latency metrics
- **Adversarial Testing**: Prompt injection detection, negation handling, distraction filtering
- **Web Interface**: Local FastAPI server with interactive UI
- **Deterministic Behavior**: Reproducible results with fixed seeds

## Installation

```bash
cd rag-intelligence-lab
python -m venv .venv312
.venv312\Scripts\activate  # Windows
# or source .venv312/bin/activate  # Unix
pip install -e .
```

## Quick Start

### CLI Usage

```bash
# View configuration
raglab config

# Health check
raglab doctor

# Ingest documents
raglab ingest ./data/documents

# Search
raglab search "What is RAG?" -m hybrid -k 5

# Ask a question
raglab ask "How does transformer architecture work?" --top-k 3

# Run benchmarks
raglab benchmark -s all

# Compare methods
raglab compare "Explain RAG" -m lexical -m semantic -m hybrid
```

### Python API

```python
from raglab import RAGPipeline

# Initialize
pipeline = RAGPipeline(db_path="my_index.db")
pipeline.initialize()

# Ingest documents
result = pipeline.ingest(Path("./documents"))
pipeline.index_documents([result])

# Query
result = pipeline.query("What is machine learning?", top_k=5)
print(result["answer"])

# Close
pipeline.close()
```

### Web Interface

```python
from raglab.interface import create_app
import uvicorn

app = create_app()
uvicorn.run(app, host="127.0.0.1", port=8000)
```

Navigate to `http://localhost:8000`

## Architecture

```
raglab/
├── core/           # Types, exceptions, configuration
├── ingestion/      # Document loaders, chunking, provenance
├── index/          # Vector index (NumPy/FAISS), BM25, store
├── retrieval/      # Hybrid retriever, RRF fusion
├── generation/     # Embedding provider, LLM providers
├── evaluation/     # Benchmark suite, adversarial tests, corpus
├── interface/      # Web interface (FastAPI)
└── pipeline.py     # Main RAG pipeline orchestration
```

## Evaluation Results

Based on benchmark results with the evaluation corpus:

| Method | Recall@10 | Precision@10 | MRR | nDCG@10 | Latency |
|--------|-----------|--------------|-----|---------|---------|
| Semantic | ~0.62 | ~0.95 | 1.0 | ~0.96 | ~0 ms |
| Lexical | ~0.62 | ~0.95 | 1.0 | ~0.96 | ~0 ms |
| Hybrid | ~0.67 | 1.0 | 1.0 | 1.0 | ~0 ms |

## Adversarial Testing

The system includes built-in adversarial testing:

- **Prompt Injection Detection**: Identifies and redacts malicious prompts
- **Unanswerable Query Handling**: Properly abstains when context is insufficient
- **Negation Testing**: Correctly handles negative questions
- **Distraction Filtering**: Maintains focus on relevant information

## Security Considerations

- No external API calls without explicit authorization
- All processing happens locally
- Deterministic chunk IDs using SHA-256 hashing
- Provenance tracking for all ingested documents

## Requirements

- Python 3.12+
- Windows 11 / Linux / macOS
- No paid APIs or cloud services required

## License

Original/licensed datasets only. No external model calls without authorization.