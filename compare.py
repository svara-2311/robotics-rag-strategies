"""Score each chunking strategy on retrieval, using eval_set.csv.

    python compare.py                       # dense only
    python compare.py --rerank              # dense -> Cohere cross-encoder rerank
    python compare.py --rerank --detail     # also dump every question's in/out
    python compare.py --query-prefix        # BGE's asymmetric query instruction

No generation, so no Gemini calls: the metric is whether the expected paper's
chunks surface, which is what chunking and retrieval change.

Retrieval is identical for every strategy, so differences are attributable.
With --rerank we over-retrieve (fetch_k) densely and let the cross-encoder
reorder down to k -- a reranker can only reorder what dense search found, so
fetch_k must exceed k for it to have anything to work with.
"""
import argparse
import csv
import re
import time

from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from config import CHROMA_DIR, COHERE_API_KEY, RERANK_MODEL, embeddings

COLLECTIONS = {"fixed": "robo_fixed", "hierarchical": "robo_hier", "semantic": "robo_semantic"}
# BGE v1.5 is trained with this prefix on queries and none on documents.
BGE_PREFIX = "Represent this sentence for searching relevant passages: "

GLOSSARY = """\
WHAT THE METRICS MEAN
=====================
Each eval question has a known correct paper. We retrieve the top-k chunks,
look at which PAPER each chunk came from, and ask whether the right one showed
up and how high.

  hit@1    did the #1 result come from the right paper?
           fraction of questions where yes. 0.80 = 80% of the time.
  hit@3    was the right paper anywhere in the top 3 results?
  hit@5    was the right paper anywhere in the top 5?
           hit@5 >= hit@3 >= hit@1 always -- a bigger net catches more.

  MRR      Mean Reciprocal Rank = 1 / (rank the right paper appeared at),
           averaged over questions:
             rank 1 -> 1.000   rank 2 -> 0.500   rank 3 -> 0.333
             rank 5 -> 0.200   not found -> 0.000
           MRR 0.88 ~ "the right paper is usually #1". This is the metric that
           separates 'found it, buried' from 'nailed it'.

  recall@k only for multi_paper questions, which expect 2-5 papers.
           fraction of the expected papers found in the top k.

  papers/q distinct papers among the top-k chunks. If this is small, slots are
           being spent on duplicates of the same paper, which caps recall@k.

  chars/q  characters of text retrieved per question. NOT quality -- a
           fairness check, so no strategy wins by simply showing more text.

  distance dense embedding distance. LOWER = more similar. Chroma uses squared
           L2; vectors are normalised, so distance = 2 x (1 - cosine).

  abstention gap
           4 questions (not_in_corpus) have NO correct paper -- they test
           whether the system knows it doesn't know. Reported on dense
           distance regardless of --rerank, so it stays comparable.
"""

_co = None
_last_call = 0.0
# Measured: a Cohere trial key allows ~10 rerank calls/min. Without pacing,
# a run of 39 questions trips TooManyRequestsError around the 10th call.
MIN_INTERVAL = 6.5


def rerank(query, docs, top_n):
    """Cohere cross-encoder: reads (query, chunk) jointly, unlike two
    independently-made embeddings. Paced to respect the trial rate limit."""
    global _co, _last_call
    if _co is None:
        import cohere
        _co = cohere.ClientV2(api_key=COHERE_API_KEY)
    texts = [d.page_content for d in docs]
    last_exc = None
    for attempt in range(4):
        wait = MIN_INTERVAL - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        try:
            _last_call = time.time()
            res = _co.rerank(model=RERANK_MODEL, query=query,
                             documents=texts, top_n=min(top_n, len(texts)))
            return [docs[r.index] for r in res.results]
        except Exception as exc:
            last_exc = exc
            name = type(exc).__name__
            # 429 means the window is full; a timeout or dropped connection
            # means the request never landed. Both are worth retrying, and a
            # sweep of hundreds of paced calls will meet the second sooner or
            # later -- re-raising it throws away everything measured since.
            if "TooManyRequests" in name or "429" in str(exc):
                time.sleep(20 * (attempt + 1))      # back off and let the window reset
                continue
            if any(w in name for w in ("Timeout", "Connection", "Remote",
                                       "Protocol", "ServiceUnavailable")):
                time.sleep(5 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"Cohere rerank rate-limited after 4 attempts: "
                       f"{type(last_exc).__name__}: {str(last_exc)[:200]}")


# --- hybrid search ---------------------------------------------------------
# Dense and BM25 produce incompatible scores: dense gives squared-L2 distances
# (~0.2-0.7, lower better), BM25 gives unbounded positive scores. Normalising
# them into one weighted sum needs arbitrary choices, so we fuse by RANK only:
# Reciprocal Rank Fusion, score = sum over rankers of 1/(RRF_K + rank).
RRF_K = 60
_bm25_cache = {}

# --- corpus scope ----------------------------------------------------------
# 'papers' is the default because every eval_set.csv answer is an arXiv paper:
# the books can never be a correct answer, only a distractor, so scoring the
# published numbers against them would measure something nobody asked for.
SCOPES = {"papers": {"kind": "paper"}, "all": None}
DEFAULT_SCOPE = "papers"


def scope_filter(scope):
    """Chroma where-clause for a corpus scope; None means no filter.

    Relies on EVERY chunk carrying kind=, because Chroma matches a filter on
    presence: a chunk without the field is invisible to kind='paper'. That is
    what ingest.backfill_kind() exists to guarantee.
    """
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {sorted(SCOPES)}, got {scope!r}")
    return SCOPES[scope]


class EmptyCollection(RuntimeError):
    """Raised when a collection has no chunks, which means it was never
    ingested. Carries the collection name so a caller can name the command
    that would fill it."""

    def __init__(self, name):
        self.name = name
        super().__init__(f"collection {name!r} has no chunks: run ingest.py")


def _tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def get_bm25(store, name, scope=DEFAULT_SCOPE):
    """Build a BM25 index over this collection's own chunks (once).

    Keyed by (collection, scope): BM25 scores depend on corpus statistics --
    document frequency and average length -- so an index built over papers +
    books would rank the papers-only slice differently than an index built
    over the papers alone. Two scopes, two indexes.
    """
    key = (name, scope)
    if key not in _bm25_cache:
        got = store._collection.get(where=scope_filter(scope),
                                    include=["documents", "metadatas"])
        ids, docs, metas = got["ids"], got["documents"], got["metadatas"]
        # BM25Okapi divides by its corpus size, so an empty collection raises
        # ZeroDivisionError from inside the library. An un-ingested collection
        # is the normal state of a fresh clone, not a bug, so it is reported
        # as having nothing to search rather than crashing three frames down.
        if not docs:
            raise EmptyCollection(name)
        bm25 = BM25Okapi([_tokenize(d) for d in docs])
        by_id = {i: Document(d, metadata=m) for i, d, m in zip(ids, docs, metas)}
        _bm25_cache[key] = (bm25, ids, by_id)
    return _bm25_cache[key]


def hybrid_search(store, name, query, fetch_k, scope=DEFAULT_SCOPE):
    """Dense top-n fused with BM25 top-n by reciprocal rank."""
    bm25, all_ids, by_id = get_bm25(store, name, scope)

    # dense -- use the raw collection so we get chunk ids back
    qv = embeddings.embed_query(query)
    dense = store._collection.query(query_embeddings=[qv], n_results=fetch_k,
                                    where=scope_filter(scope),
                                    include=[])["ids"][0]

    # lexical
    scores = bm25.get_scores(_tokenize(query))
    top = sorted(range(len(scores)), key=lambda i: -scores[i])[:fetch_k]
    lexical = [all_ids[i] for i in top]

    fused = {}
    for ranking in (dense, lexical):
        for rank, cid in enumerate(ranking, 1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
    best = sorted(fused, key=lambda c: -fused[c])[:fetch_k]
    return [by_id[c] for c in best if c in by_id]


def retrieve(store, query, k, fetch_k, use_rerank, use_hybrid=False, name="",
             scope=DEFAULT_SCOPE):
    pool = (hybrid_search(store, name, query, fetch_k, scope) if use_hybrid
            else store.similarity_search(query, k=fetch_k if use_rerank else k,
                                         filter=scope_filter(scope)))
    if use_rerank:
        return rerank(query, pool, k)
    return pool[:k]


def load_eval():
    with open("eval_set.csv", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def ranked_papers(docs):
    """Paper ids in rank order, first occurrence only."""
    seen, order = set(), []
    for d in docs:
        pid = d.metadata.get("arxiv_id")
        if pid and pid not in seen:
            seen.add(pid)
            order.append(pid)
    return order


def score(store, rows, k, fetch_k, prefix, use_rerank, use_hybrid=False, name="",
          scope=DEFAULT_SCOPE):
    single = [r for r in rows if r["type"] == "single_paper"]
    multi = [r for r in rows if r["type"] == "multi_paper"]
    absent = [r for r in rows if r["type"] == "not_in_corpus"]

    hits = {1: 0, 3: 0, 5: 0}
    rr_total = chars = papers_seen = 0.0
    misses = []

    for r in single:
        want = r["expected_arxiv_id"]
        docs = retrieve(store, (prefix or "") + r["question"], k, fetch_k,
                        use_rerank, use_hybrid, name, scope)
        chars += sum(len(d.page_content) for d in docs)
        papers = ranked_papers(docs)
        papers_seen += len(papers)
        for n in hits:
            if want in papers[:n]:
                hits[n] += 1
        rr_total += 1.0 / (papers.index(want) + 1) if want in papers else 0.0
        if want not in papers[:5]:
            misses.append((r["id"], r["expected_paper"], papers[:3]))

    recall_sum = 0.0
    for r in multi:
        want = {x for x in r["expected_arxiv_id"].split("|") if x}
        docs = retrieve(store, (prefix or "") + r["question"], k, fetch_k,
                        use_rerank, use_hybrid, name, scope)
        recall_sum += len(want & set(ranked_papers(docs))) / len(want)

    def best_dist(rs):   # always dense, so it stays comparable across modes
        ds = [store.similarity_search_with_score((prefix or "") + r["question"], k=1,
                                                 filter=scope_filter(scope))[0][1]
              for r in rs]
        return sum(ds) / len(ds) if ds else float("nan")

    n = len(single)
    return {
        "hit@1": hits[1] / n, "hit@3": hits[3] / n, "hit@5": hits[5] / n,
        "mrr": rr_total / n, "n_single": n,
        "chars_per_query": chars / n, "papers_per_query": papers_seen / n,
        "recall": recall_sum / len(multi) if multi else float("nan"),
        "dist_answerable": best_dist(single[:10]),
        "dist_not_in_corpus": best_dist(absent),
        "misses": misses,
    }


def detail_report(stores, rows, k, fetch_k, prefix, use_rerank, use_hybrid=False,
                  scope=DEFAULT_SCOPE):
    """Per-question dump: the input, the expected answer, and what came back."""
    out = [GLOSSARY, "=" * 78,
           f"PER-QUESTION DETAIL   hybrid={use_hybrid}  rerank={use_rerank}  k={k}  fetch_k={fetch_k}",
           "=" * 78]
    for r in rows:
        want = {x for x in r["expected_arxiv_id"].split("|") if x}
        out += ["", "-" * 78,
                f"{r['id']}   type={r['type']}   difficulty={r['difficulty']}",
                f"INPUT    : {r['question']}",
                f"EXPECTED : {r['expected_paper'] or '(nothing -- not in corpus)'}"]
        if want:
            out.append(f"           ids: {', '.join(sorted(want))}")

        for name, store in stores.items():
            docs = retrieve(store, (prefix or "") + r["question"], k, fetch_k,
                        use_rerank, use_hybrid, name, scope)
            papers = ranked_papers(docs)
            if want:
                found = [p for p in papers if p in want]
                rank = papers.index(found[0]) + 1 if found else None
                verdict = (f"HIT at paper-rank {rank} (MRR {1 / rank:.3f})" if rank
                           else f"MISS -- no expected paper in top {k}")
            else:
                verdict = "(not in corpus -- nothing should match well)"
            out += ["", f"  OUTPUT [{name}]  {verdict}"]
            for i, d in enumerate(docs[:5], 1):
                mark = "<<<" if d.metadata.get("arxiv_id") in want else "   "
                sec = d.metadata.get("section")
                out.append(f"    {i}. {mark} {d.metadata['arxiv_id']}  p{d.metadata['page']}"
                           + (f"  section={sec[:34]!r}" if sec else ""))
                out.append(f"       {d.metadata['title'][:66]}")
                out.append(f"       {d.page_content[:150].strip()!r}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--fetch-k", type=int, default=30,
                    help="dense candidates to fetch before reranking")
    ap.add_argument("--rerank", action="store_true", help="Cohere cross-encoder rerank")
    ap.add_argument("--hybrid", action="store_true",
                    help="fuse dense + BM25 keyword search by reciprocal rank")
    ap.add_argument("--query-prefix", action="store_true")
    ap.add_argument("--detail", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated strategies, e.g. fixed,hierarchical")
    ap.add_argument("--scope", choices=sorted(SCOPES), default=DEFAULT_SCOPE,
                    help="papers = arXiv only (default); all = papers + books")
    args = ap.parse_args()
    prefix = BGE_PREFIX if args.query_prefix else ""

    wanted = [s.strip() for s in args.only.split(",") if s.strip()] or list(COLLECTIONS)
    rows = load_eval()
    results, stores = {}, {}
    for name, coll in ((n, c) for n, c in COLLECTIONS.items() if n in wanted):
        store = Chroma(collection_name=coll, embedding_function=embeddings,
                       persist_directory=CHROMA_DIR)
        if store._collection.count() == 0:
            continue
        stores[name] = store
        print(f"scoring {name}...", flush=True)
        results[name] = score(store, rows, args.k, args.fetch_k, prefix,
                              args.rerank, args.hybrid, name, args.scope)
        # chunks actually searchable at this scope, not the whole collection
        results[name]["chunks"] = len(store._collection.get(
            where=scope_filter(args.scope), include=[])["ids"])

    if args.detail:
        text = detail_report(stores, rows, args.k, args.fetch_k, prefix,
                             args.rerank, args.hybrid, args.scope)
        open("compare_detail_report.txt", "w", encoding="utf-8").write(text + "\n")
        print("wrote compare_detail_report.txt")

    out = [GLOSSARY,
           f"k={args.k}  fetch_k={args.fetch_k}  hybrid={args.hybrid}  rerank={args.rerank}  "
           f"query_prefix={bool(prefix)}  model={RERANK_MODEL if args.rerank else '-'}",
           ""]
    head = (f"{'strategy':<14}{'chunks':>8}{'hit@1':>8}{'hit@3':>8}{'hit@5':>8}"
            f"{'MRR':>8}{'recall':>8}{'papers/q':>10}{'chars/q':>9}")
    out += [head, "-" * len(head)]
    for name, r in results.items():
        out.append(f"{name:<14}{r['chunks']:>8}{r['hit@1']:>8.3f}{r['hit@3']:>8.3f}"
                   f"{r['hit@5']:>8.3f}{r['mrr']:>8.3f}{r['recall']:>8.3f}"
                   f"{r['papers_per_query']:>10.1f}{r['chars_per_query']:>9.0f}")

    out += ["", "abstention signal (dense distance of best chunk):"]
    for name, r in results.items():
        out.append(f"  {name:<14} answerable={r['dist_answerable']:.4f}  "
                   f"not_in_corpus={r['dist_not_in_corpus']:.4f}  "
                   f"gap={r['dist_not_in_corpus'] - r['dist_answerable']:+.4f}")

    for name, r in results.items():
        out += ["", f"{name}: expected paper absent from top-5 "
                    f"({len(r['misses'])} of {r['n_single']})"]
        for qid, want, got in r["misses"]:
            out.append(f"  {qid}  wanted {want[:40]:<40} got {got}")

    text = "\n".join(out)
    suffix = ("_hybrid" if args.hybrid else "") + ("_rerank" if args.rerank else "")
    open(f"compare{suffix}_report.txt", "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
