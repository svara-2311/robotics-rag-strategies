# robotics-rag-strategies

An empirical comparison of **chunking** and **retrieval** strategies for RAG over 62 robotics
research papers — measured, not assumed.

The headline finding: **the best chunking strategy depends on the retrieval stack.** With plain
dense search, fixed-size chunking wins. Add a cross-encoder reranker and the ranking *reverses* —
hierarchical chunking takes the lead by a wider margin than it lost by.

---

## Results

31 single-paper questions, 8 multi-paper, 4 deliberately unanswerable. Retrieval held identical
across strategies so differences are attributable to chunking alone.

### Dense retrieval only

| strategy | chunks | hit@1 | hit@3 | hit@5 | MRR | recall@10 | ingest |
|---|---|---|---|---|---|---|---|
| **fixed** | 7,359 | **0.806** | **0.968** | 0.968 | **0.882** | **0.575** | 194s |
| hierarchical | 6,983 | 0.774 | 0.968 | 0.968 | 0.866 | 0.508 | 185s |
| semantic | 7,052 | 0.774 | 0.935 | 0.968 | 0.858 | 0.540 | 443s |

All gaps are within noise — hit@1 is 25 vs 24 vs 24 correct out of 31.

### + Cohere cross-encoder rerank (`rerank-v5.0-pro`)

| strategy | hit@1 | hit@3 | hit@5 | MRR | recall@10 |
|---|---|---|---|---|---|
| fixed | 0.871 | **1.000** | 1.000 | 0.925 | 0.579 |
| **hierarchical** | **0.935** | 0.968 | 1.000 | **0.954** | **0.600** |

### Who gained from reranking

| strategy | hit@1 | MRR | recall@10 |
|---|---|---|---|
| fixed | +0.065 | +0.043 | +0.004 |
| **hierarchical** | **+0.161** | **+0.088** | **+0.092** |

Hierarchical gained ~2.5× more. Its section-bounded chunks are more topically coherent but rank
lower under single-vector similarity; a cross-encoder reads the (query, chunk) pair jointly and
promotes exactly that. Reranking also lifted `hit@5` to **1.000** for both — including the one
question (`q12`, an exact product name) that every chunker missed on dense search alone.

**Current recommendation: hierarchical chunking + Cohere rerank.**

---

## Architecture

```mermaid
flowchart TD
    A[66 PDFs in data/] -->|paper_paths&#40;&#41;<br/>62 papers, textbooks + monograph excluded| B
    B[prep.py<br/>load → clean → unwrap → drop TOC → drop references] --> C{chunking strategy}
    C -->|chunk_fixed| D1[RecursiveCharacterTextSplitter<br/>1000 chars / 150 overlap]
    C -->|chunk_hierarchical| D2[section-aware<br/>spans page breaks]
    C -->|chunk_semantic| D3[embedding-distance breakpoints<br/>95th percentile]
    D1 --> E
    D2 --> E
    D3 --> E
    E[BAAI/bge-small-en-v1.5<br/>384-dim, L2-normalised, local] --> F
    F[(Chroma<br/>robo_fixed / robo_hier / robo_semantic)]
    F --> G[dense ANN search<br/>fetch_k = 30]
    G --> H[Cohere rerank-v5.0-pro<br/>→ top k = 10]
    H --> I[compare.py<br/>hit@k · MRR · recall@k]
```

### Pipeline stages

| stage | file | what it does | needs embeddings? |
|---|---|---|---|
| corpus definition | `prep.paper_paths()` | single source of truth — 62 papers, excludes textbooks and one monograph | no |
| text prep | `prep.py` | NFKC, dehyphenation, sentence-aware unwrapping, TOC removal, reference stripping | no |
| chunking | `chunking/chunk_*.py` | three strategies behind one contract: `chunk(pages) -> list[Document]` | semantic only |
| embedding + storage | `ingest.py` | one Chroma collection per strategy, deterministic chunk IDs | yes |
| retrieval | `compare.py` | dense ANN, optional over-fetch + rerank | yes |
| scoring | `compare.py` | paper-level hit@k, MRR, recall@k; no LLM calls | no |

Cleaning lives in `prep.py` on purpose. If only one chunker stripped references or repaired
text, it would win on a cleaner corpus rather than on better boundaries — a confound, not a result.

---

## Repo layout

```
config.py                 embeddings (eager) + Gemini (lazy) + model names
prep.py                   corpus definition and all shared text cleaning
ingest.py                 chunk → embed → store, one collection per strategy
compare.py                retrieval scoring, with and without rerank
inspect_db.py             Chroma internals: disk layout, schema, raw vectors
download_papers.py        rebuilds data/ from arXiv
chunking/
  chunk_fixed.py          size-budgeted, separator-aware
  chunk_semantic.py       embedding-distance breakpoints
  chunk_hierarchical.py   section-aware, parent section in metadata
  preview_chunks.py       dump one paper's chunks to read by eye
eval_set.csv              43 questions with expected_arxiv_id join keys
data/manifest.csv         paper → arxiv_id → filename (authoritative)
papers.csv                the original wishlist (provenance only)
```

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install langchain langgraph langchain-chroma chromadb langchain-cohere cohere \
            ragas pypdf arxiv python-dotenv langchain-huggingface sentence-transformers \
            langchain-google-genai streamlit

cp .env.example .env     # then fill in your keys
python download_papers.py
```

`.env`:

```
COHERE_API_KEY=
GOOGLE_API_KEY=
GEMINI_MODEL=gemini-3.8-flash
COHERE_RERANK_MODEL=rerank-v5.0-pro
```

Embeddings are local and free — no key needed. Keys are only for reranking (Cohere) and
generation (Gemini).

## Running it

```bash
# chunk, embed, store — one collection per strategy
python ingest.py fixed --reset
python ingest.py hierarchical --reset
python ingest.py semantic --reset          # ~2.3x slower

# score retrieval
python compare.py                                        # dense only
python compare.py --rerank --only fixed,hierarchical     # + cross-encoder
python compare.py --rerank --detail                      # per-question in/out dump

# look at one paper's chunks, or inside the database
python chunking/preview_chunks.py hierarchical
python inspect_db.py
```

`ingest.py --limit 3` smoke-tests on three papers first.

---

## Metrics

| metric | meaning |
|---|---|
| **hit@k** | did a chunk from the correct paper appear in the top k? |
| **MRR** | `1 / rank` of the correct paper, averaged. Rank 1 → 1.0, rank 2 → 0.5, not found → 0. Separates "found it, buried" from "nailed it". |
| **recall@k** | for multi-paper questions expecting 2–5 papers: what fraction appeared? |
| **papers/q** | distinct papers among the top-k chunks. Low values cap `recall@k`. |
| **chars/q** | text retrieved per question. A fairness check, not a quality score. |
| **abstention gap** | distance for answerable vs unanswerable questions. Positive means a threshold could trigger refusal. |

Scoring is paper-level and needs **no LLM calls** — free, deterministic, repeatable. The 4
`not_in_corpus` questions are excluded from retrieval scoring; they test refusal behaviour, a
property of the generation stage.

---

## Findings worth keeping

**BGE-small truncates past 512 tokens, silently.** This single constraint sets `max_chars=1000`
(~250 tokens, safely inside) for every strategy. A larger chunk is not a richer chunk — it's a
chunk whose tail is invisible to search, with no error raised.

**Cleaning measurably changes chunking.** PDF text has zero `\n\n` paragraph breaks, so the
splitter was cutting at render-width line breaks. Sentence-aware unwrapping gave it ~12 real
sentence boundaries per page; mean chunk size dropped 906 → 701 as chunks began ending at
sentences instead of packing to the ceiling.

**Tables of contents look exactly like section headings.** One book-length survey produced 367
false "sections" from its TOC. Dot leaders (`. . .`) are the giveaway. Fixing that plus tightening
the ALL-CAPS heading rule cut detected headings from ~2,990 to 1,639 and the median per paper from
30 to 20.

**Reference lists are retrieval poison** — ~20–25% of each paper's text, dense with titles and
author names that match queries textually while containing no answers.

**Survey papers systematically outrank primary papers under dense search.** Surveys discuss
everything, so they compete with every query. Dense similarity cannot distinguish "a survey that
mentions Diffusion Policy" from "the Diffusion Policy paper"; a cross-encoder can.

**Paper-level metrics saturate.** At k≥3 every strategy found the right paper for 30/31 questions,
so `hit@3` and `hit@5` carried no signal. Only `hit@1` and `MRR` discriminated — worth knowing
before trusting a flat-looking comparison.

---

## Known limitations

- **`papers/q = 2.5`** — only ~2.5 distinct papers appear among 10 retrieved chunks, so slots go
  to duplicates. This structurally caps `recall@10`; MMR or a per-paper cap is the obvious next fix.
- **`eval_set.csv` is `verified: no`** — reference answers are unvetted. The `expected_arxiv_id`
  labels are trustworthy; the prose answers are directional.
- **n = 31** for single-paper questions. A 2-question difference is not statistically strong.
- **Dehyphenation welds real compounds.** `model-based` → `modelbased` in ~50 cases per 200 pages,
  accepted as the better trade against ~1,130 correctly repaired line-break hyphens.
- **References aren't always found.** The back-half search guard misses papers whose references
  start before the halfway mark (appendix-heavy papers). Affects all strategies equally.
- **Figures are discarded.** Robotics papers are diagram-dense; no multimodal handling exists.
- **Semantic chunking is under-tuned.** Its breakpoint threshold is a per-page 95th percentile over
  ~11 distances, which always fires about once per page by construction. A corpus-wide threshold
  would give the idea a fairer test.

## Not yet built

Generation (Gemini answering from retrieved chunks), Ragas scoring of faithfulness and answer
correctness, threshold-based refusal for out-of-corpus questions, MMR diversity, hybrid
dense + BM25 search (Chroma already maintains an unused FTS5 index), and a Streamlit UI for
ad-hoc query inspection.
