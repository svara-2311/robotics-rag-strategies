# robotics-rag-strategies

RAG over 62 robotics research papers. Built by comparing chunking and retrieval
strategies against a 43-question eval set, one change at a time.

## Architecture

```mermaid
flowchart TD
    A["62 robotics papers (PDF)"]
    B["prep.py<br/>clean · unwrap · drop TOC + references"]
    C["hierarchical chunking<br/>section-bounded, max 1000 chars"]
    D["BAAI/bge-small-en-v1.5<br/>384-dim, local"]
    E[("Chroma")]
    F["hybrid search<br/>dense + BM25, fused by RRF → top 30"]
    G["Cohere rerank-v5.0-pro<br/>→ top 10"]
    H["eval<br/>hit@k · MRR · recall@k"]

    A --> B --> C --> D --> E --> F --> G --> H
```

## Methodology

Three stages, each adding one component and re-running the same eval.

**1. Compare chunking, dense retrieval only.**
Three strategies behind one interface — fixed-size, semantic (embedding-distance
breakpoints), and hierarchical (section-bounded). All share `prep.py`, so none wins on a
cleaner corpus. Result: statistically tied, hit@1 within one question of each other.
Semantic cost 2.3× more to ingest for no gain and was dropped.

**2. Add Cohere reranking on top of dense retrieval.**
Over-fetch 30 candidates, let a cross-encoder reorder to 10. This reversed the ranking:
hierarchical gained 2.5× more than fixed (hit@1 +0.161 vs +0.065) and took the lead.
Dense similarity compares two independently-made vectors; a cross-encoder reads the
question and chunk together, which rewards hierarchical's more topically coherent chunks.
**The best chunking strategy depends on the retrieval stack.**

**3. Add hybrid search as the retrieval stage.**
Dense and BM25 run in parallel and fuse by reciprocal rank — rank-based, because
L2 distances and BM25 scores are not on a comparable scale. Gains are not additive with
reranking: both fix the same failure mode (right chunk retrieved, ranked too low), so
hybrid adds little once reranking is present, but it does lift hit@3 and hit@5 to 1.000.

## Results

Final configuration — hybrid retrieval + Cohere reranking, 31 single-paper questions:

| chunking | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| **hierarchical** | **0.935** | 1.000 | 1.000 | **0.962** |
| fixed | 0.903 | 1.000 | 1.000 | 0.946 |

`hit@k` — a chunk from the correct paper appeared in the top k.
`MRR` — `1/rank` of the correct paper, averaged. Rank 1 → 1.0, rank 2 → 0.5.

Hierarchical chunking is used, ahead by one question on hit@1 and carrying section labels
that let answers cite the section they came from.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install langchain langgraph langchain-chroma chromadb langchain-cohere cohere \
            ragas pypdf arxiv python-dotenv langchain-huggingface \
            sentence-transformers langchain-google-genai rank-bm25

cp .env.example .env     # add COHERE_API_KEY and GOOGLE_API_KEY
python download_papers.py
```

Embeddings run locally and need no key.

## Running

```bash
python ingest.py hierarchical --reset           # chunk → embed → store
python compare.py --hybrid --rerank             # score retrieval
python compare.py --hybrid --rerank --detail    # per-question dump
```

`ingest.py --limit 3` smoke-tests on three papers. `chunking/preview_chunks.py hierarchical`
dumps one paper's chunks to read by eye. `inspect_db.py` shows the Chroma internals.

## Layout

```
prep.py                   corpus definition + shared text cleaning
chunking/chunk_*.py       three strategies, one interface: chunk(pages) -> list[Document]
ingest.py                 one Chroma collection per strategy
compare.py                retrieval + scoring, with --hybrid and --rerank
config.py                 embeddings, model names, lazy Gemini client
eval_set.csv              43 questions keyed to arXiv ids
data/manifest.csv         paper → arxiv_id → filename
```

Corpus PDFs are not tracked; `download_papers.py` rebuilds them from `data/manifest.csv`.
