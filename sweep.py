"""Precompute eval metrics for every configuration the console can select.

    python sweep.py                 # the free half: everything without rerank
    python sweep.py --rerank        # add the Cohere half (slow, see below)
    python sweep.py --rerank --pool 30 --no-prefix   # a chosen slice of it

Writes results/eval_grid.json, which server.py serves and the console loads at startup.
Selecting a configuration is then a lookup, not a 39-question run.

Two equivalences keep this from being 300 separate measurements:

  k truncates.  Every strategy returns a ranked list and then keeps the top k,
  so one run at k=10 contains the k=3 and k=6 answers already. Scoring all
  three from one retrieval is exact, not an approximation -- the ranking a
  shorter k would produce is a prefix of the longer one. This divides the work
  by three, and for the rerank half it divides the Cohere bill by three.

  pool is inert for dense without rerank.  compare.retrieve() fetches exactly
  k in that case and never consults the pool size, so those configurations are
  one measurement wearing three labels.

  the cross encoder scores pairs, not lists.  rerank gives each (query, chunk)
  a score on its own, so the ranking of a subset is the full ranking filtered
  down to that subset. Candidate sets also nest: pool 10 is contained in 30 is
  contained in 60, checked over every question here. Together those let ONE
  call per question rank the union of every scope, mode and pool at once, and
  each configuration read back as a filter of that one ranking. 2,340 calls
  become 234, which is what makes the rerank half possible on a trial key at
  all: Cohere allows 1,000 calls a month, counted per request and not per
  document, and recommends up to 1,000 documents in a request. The widest
  union here is 156.
"""
import argparse
import hashlib
import json
import pathlib
import time

from langchain_chroma import Chroma

from compare import (BGE_PREFIX, COLLECTIONS, hybrid_search, ranked_papers,
                     rerank, scope_filter)
from compare import load_eval
from config import CHROMA_DIR, embeddings

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "results" / "eval_grid.json"
# What Cohere said, kept so it never has to be asked twice. A ranking is a
# function of (query, candidate set) and nothing here is random, so a cached
# one is as good as a fresh one -- and every metric added later, on data
# already paid for, costs nothing. Delete the file to force a re-measurement.
CACHE = HERE / "results" / "rerank_cache.json"
DOC_ID = lambda text: hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]

# Mirrors the toggles in web/app.js. If a control gains an option there, it
# belongs here too, or the console will show a blank for a selectable config.
POOLS = [10, 30, 60]
KS = [3, 6, 10]
MODES = ["hybrid", "dense"]
PREFIXES = [False, True]
KMAX = max(KS)


def corpus_counts(store):
    """{'paper': n, 'book': m} -- part of the cache key, so a re-ingest
    retires rows measured against a corpus that no longer exists."""
    got = store._collection.get(include=["metadatas"])
    out = {}
    for m in got["metadatas"]:
        kind = m.get("kind", "paper")
        out[kind] = out.get(kind, 0) + 1
    return out


def row_key(c, tag):
    return "|".join([
        c["strategy"], c["scope"], c["mode"], f"pool{c['pool']}", f"k{c['k']}",
        "rerank" if c["rerank"] else "norerank",
        "prefix" if c["prefix"] else "plain", tag,
    ])


def row_label(c):
    bits = [c["strategy"], "papers + books" if c["scope"] == "all" else "papers",
            c["mode"], "rerank" if c["rerank"] else "no rerank",
            f"k{c['k']}", f"pool{c['pool']}"]
    if c["prefix"]:
        bits.append("prefix")
    return " · ".join(bits)


def retrieve_max(store, collection, query, pool, mode, use_rerank, scope):
    """The top KMAX documents, exactly as compare.retrieve() would order them.

    Split out so one retrieval can serve every k: the caller truncates.
    """
    if mode == "hybrid":
        cands = hybrid_search(store, collection, query, pool, scope)
    else:
        cands = store.similarity_search(
            query, k=pool if use_rerank else KMAX, filter=scope_filter(scope))
    if use_rerank:
        return rerank(query, cands, KMAX)
    return cands[:KMAX]


def candidates(store, collection, query, pool, mode, scope):
    """The pool handed to the reranker, before any reordering."""
    if mode == "hybrid":
        return hybrid_search(store, collection, query, pool, scope)
    return store.similarity_search(query, k=pool, filter=scope_filter(scope))


def metrics_from_docs(single, multi, got_single, got_multi, scope):
    """Metrics for every k in KS from already-retrieved ranked lists."""
    out = {}
    for k in KS:
        hits = {1: 0, 3: 0, 5: 0}
        rr_total = papers_seen = 0.0
        # paper-level metrics cannot see a reorder inside the right paper: the
        # chunk list is collapsed to distinct ids first, so promoting the right
        # chunk from 5th to 1st scores identically. These two read the chunk
        # list itself, which is what the generator is actually handed.
        chunk_rr = chunk_prec = 0.0
        for r, docs in zip(single, got_single):
            papers = ranked_papers(docs[:k])
            papers_seen += len(papers)
            want = r["expected_arxiv_id"]
            for n in hits:
                if want in papers[:n]:
                    hits[n] += 1
            rr_total += 1.0 / (papers.index(want) + 1) if want in papers else 0.0

            kept = docs[:k]
            at = [i for i, d in enumerate(kept)
                  if d.metadata.get("arxiv_id") == want]
            chunk_rr += 1.0 / (at[0] + 1) if at else 0.0
            chunk_prec += len(at) / len(kept) if kept else 0.0

        recall_sum = 0.0
        for r, docs in zip(multi, got_multi):
            want = {x for x in r["expected_arxiv_id"].split("|") if x}
            recall_sum += len(want & set(ranked_papers(docs[:k]))) / len(want) if want else 0.0

        n = len(single)
        out[k] = {
            "hit1": hits[1] / n, "hit3": hits[3] / n, "hit5": hits[5] / n,
            "mrr": rr_total / n,
            "recall": recall_sum / len(multi) if multi else None,
            "papers_per_q": papers_seen / n,
            "chunk_mrr": chunk_rr / n, "chunk_prec": chunk_prec / n,
            "n_single": n, "n_multi": len(multi), "scope": scope,
        }
    return out


def score_all_k(store, collection, rows, cfg, scope):
    """Metrics for every k in KS, from one pass over the eval set."""
    single = [r for r in rows if r["type"] == "single_paper"]
    multi = [r for r in rows if r["type"] == "multi_paper"]
    prefix = BGE_PREFIX if cfg["prefix"] else ""

    # per question, the ranked docs once -- the expensive part
    got_single, got_multi = [], []
    for bucket, src in ((got_single, single), (got_multi, multi)):
        for r in src:
            bucket.append(retrieve_max(store, collection, prefix + r["question"],
                                       cfg["pool"], cfg["mode"], cfg["rerank"], scope))
    return metrics_from_docs(single, multi, got_single, got_multi, scope)


def rerank_all(store, collection, rows, scopes, prefix, pools, on_call=None,
               cache=None, cache_tag=""):
    """Every rerank configuration for one (strategy, prefix), one call a question.

    The union of the widest candidate set from each scope and mode is ranked
    once; every configuration then reads its own answer out of that ranking by
    keeping the documents it would have fetched, in the order the cross encoder
    put them. Exact, not sampled: see the third equivalence at the top.

    Returns {(scope, mode, pool): {k: metrics}}.
    """
    single = [r for r in rows if r["type"] == "single_paper"]
    multi = [r for r in rows if r["type"] == "multi_paper"]
    pfx = BGE_PREFIX if prefix else ""
    widest = max(pools)

    configs = [(sc, md, pl) for sc in scopes for md in MODES for pl in pools]
    got = {c: {"single": [], "multi": []} for c in configs}

    for bucket, src in (("single", single), ("multi", multi)):
        for r in src:
            query = pfx + r["question"]
            per = {c: candidates(store, collection, query, c[2], c[1], c[0])
                   for c in configs}

            union = {}                      # by text: the reranker sees only text
            for (sc, md, pl), docs in per.items():
                if pl == widest:
                    for d in docs:
                        union.setdefault(d.page_content, d)

            ck = f"{cache_tag}|{r['id']}"
            hit = cache.get(ck) if cache is not None else None
            if hit and set(hit) >= {DOC_ID(t) for t in union}:
                order = {doc_id: i for i, doc_id in enumerate(hit)}
                at = {t: order[DOC_ID(t)] for t in union}
            else:
                ranked = rerank(query, list(union.values()), len(union))
                if on_call:
                    on_call(len(union))
                at = {d.page_content: i for i, d in enumerate(ranked)}
                if cache is not None:
                    cache[ck] = [DOC_ID(d.page_content) for d in ranked]

            for c, docs in per.items():
                # a stable sort keeps same-text chunks together and keeps each
                # configuration's own Document objects, so metadata stays right
                if any(d.page_content not in at for d in docs):
                    ordered = rerank(query, docs, KMAX)      # guard, should not fire
                else:
                    ordered = sorted(docs, key=lambda d: at[d.page_content])
                got[c][bucket].append(ordered[:KMAX])

    return {c: metrics_from_docs(single, multi, got[c]["single"],
                                 got[c]["multi"], c[0]) for c in configs}


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerank", action="store_true",
                    help="also measure the Cohere rerank half (slow, paced)")
    ap.add_argument("--pool", type=int, action="append",
                    help="restrict pool sizes, repeatable (default: all)")
    ap.add_argument("--no-prefix", action="store_true",
                    help="skip the BGE query-prefix variants")
    ap.add_argument("--strategy", action="append",
                    help="restrict strategies, repeatable (default: all ingested)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the plan and the Cohere cost, call nothing")
    args = ap.parse_args()

    pools = args.pool or POOLS
    prefixes = [False] if args.no_prefix else PREFIXES

    rows = load_eval()
    stores, tags, scopes_for = {}, {}, {}
    for name, coll in COLLECTIONS.items():
        if args.strategy and name not in args.strategy:
            continue
        store = Chroma(collection_name=coll, embedding_function=embeddings,
                       persist_directory=CHROMA_DIR)
        counts = corpus_counts(store)
        if not counts.get("paper"):
            print(f"skip {name}: nothing ingested")
            continue
        stores[name] = store
        tags[name] = f"{counts.get('paper', 0)}+{counts.get('book', 0)}"
        # a scope with no books would return the papers again under a second label
        scopes_for[name] = ["papers", "all"] if counts.get("book") else ["papers"]

    grid = {}
    if OUT.exists():                       # keep anything measured earlier
        grid = {r["key"]: r for r in json.loads(OUT.read_text())}
    before = len(grid)

    # The corpus tag is part of every key, so re-ingesting a collection leaves
    # its old rows unreachable: the console builds keys from the live counts and
    # never asks for them again. Retire them here rather than letting the grid
    # accumulate measurements of a corpus that no longer exists. Only strategies
    # measured in this run are touched, so --strategy stays safe.
    stale = [k for k, r in grid.items()
             if k.split("|")[0] in tags and k.split("|")[-1] != tags[k.split("|")[0]]]
    recorpused = {k.split("|")[0] for k in stale}
    for k in stale:
        del grid[k]
    if stale:
        retired = sorted({k.split("|")[0] + " @ " + k.split("|")[-1] for k in stale})
        print(f"retired {len(stale)} rows measured against an older corpus: "
              + ", ".join(retired))

    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    cached_before = len(cache)

    plan = []
    for name in stores:
        for scope in scopes_for[name]:
            for mode in MODES:
                for prefix in prefixes:
                    # pool is only consulted when a pool is fused or over-fetched
                    pl = [None] if mode == "dense" else pools
                    for pool in pl:
                        plan.append({"strategy": name, "scope": scope,
                                     "mode": mode, "rerank": False,
                                     "prefix": prefix, "pool": pool})

    # one batch per (strategy, prefix, question) covers every scope, mode and pool
    batches = [(name, prefix) for name in stores for prefix in prefixes]
    n_scored = len([r for r in rows if r["type"] in ("single_paper", "multi_paper")])
    calls = len(batches) * n_scored if args.rerank else 0
    rr_rows = sum(len(scopes_for[n]) for n, _ in batches) * len(MODES) \
        * len(pools) * len(KS) if args.rerank else 0

    free_rows = sum(len(POOLS if c["pool"] is None else [c["pool"]]) * len(KS)
                    for c in plan)
    print(f"{len(plan)} free measurements -> {free_rows} grid rows")
    if args.rerank:
        # A cached ranking is only reusable while it still covers the candidate
        # set, and a re-ingested collection widens that set, so its entries will
        # miss at run time however present they look here. Counting them as
        # reusable would promise a free run and then spend the calls anyway.
        tags_wanted = {f"{name}|{prefix}|{r['id']}"
                       for name, prefix in batches
                       for r in rows
                       if r["type"] in ("single_paper", "multi_paper")
                       and name not in recorpused}
        reused = len(tags_wanted & set(cache))
        todo = calls - reused
        print(f"{len(batches)} rerank batches x {n_scored} questions -> "
              f"{rr_rows} grid rows, {calls:,} rankings needed")
        print(f"   {reused:,} already cached, {todo:,} Cohere calls to make, "
              f"~{todo * 6.5 / 60:.0f} min at 6.5s pacing")
        print(f"   trial keys allow 1,000 calls a month: this is "
              f"{todo / 10:.0f}% of one month's allowance")
    if args.dry_run:
        print("\ndry run, nothing called")
        return

    t0 = time.time()
    for i, cfg in enumerate(plan, 1):
        label_pool = cfg["pool"] if cfg["pool"] is not None else "n/a"
        t1 = time.time()
        try:
            per_k = score_all_k(stores[cfg["strategy"]],
                                COLLECTIONS[cfg["strategy"]], rows, cfg, cfg["scope"])
        except Exception as exc:
            print(f"  [{i}/{len(plan)}] FAILED {cfg}: {type(exc).__name__}: {exc}",
                  flush=True)
            continue

        # one measurement can be the answer for several pool labels
        pool_labels = POOLS if cfg["pool"] is None else [cfg["pool"]]
        for k, metrics in per_k.items():
            for pool in pool_labels:
                c = {**cfg, "pool": pool, "k": k}
                key = row_key(c, tags[cfg["strategy"]])
                grid[key] = {"key": key, "label": row_label(c),
                             "metrics": {**metrics, "seconds": round(time.time() - t1)}}

        print(f"  [{i}/{len(plan)}] {time.time() - t1:>5.1f}s  {cfg['strategy']}"
              f" · {cfg['scope']} · {cfg['mode']}"
              f" · {'rerank' if cfg['rerank'] else 'no rerank'}"
              f" · pool {label_pool}{' · prefix' if cfg['prefix'] else ''}"
              f"   hit@1 {per_k[6]['hit1']:.3f}", flush=True)

    # ---- the Cohere half, one batched call per (strategy, prefix, question) --
    if args.rerank:
        done = [0]

        def tick(n_docs):
            done[0] += 1
            if done[0] % 10 == 0 or done[0] == calls:
                left = (calls - done[0]) * 6.5 / 60
                print(f"      {done[0]}/{calls} calls, {n_docs} docs last, "
                      f"~{left:.0f} min left", flush=True)

        for bi, (name, prefix) in enumerate(batches, 1):
            t1 = time.time()
            print(f"  [batch {bi}/{len(batches)}] {name}"
                  f"{' · prefix' if prefix else ''}", flush=True)
            try:
                per_cfg = rerank_all(stores[name], COLLECTIONS[name], rows,
                                     scopes_for[name], prefix, pools,
                                     on_call=tick, cache=cache,
                                     cache_tag=f"{name}|{prefix}")
            except Exception as exc:
                print(f"      FAILED: {type(exc).__name__}: {exc}", flush=True)
                print(f"      {len(cache) - cached_before} new rankings cached, "
                      f"re-run to carry on from here", flush=True)
                CACHE.write_text(json.dumps(cache))
                break
            secs = round(time.time() - t1)
            for (scope, mode, pool), per_k in per_cfg.items():
                for k, metrics in per_k.items():
                    c = {"strategy": name, "scope": scope, "mode": mode,
                         "rerank": True, "prefix": prefix, "pool": pool, "k": k}
                    key = row_key(c, tags[name])
                    grid[key] = {"key": key, "label": row_label(c),
                                 "metrics": {**metrics, "seconds": secs}}
            shown = per_cfg.get((scopes_for[name][0], "hybrid", 30))
            if shown:
                print(f"      {secs}s  hit@1 {shown[6]['hit1']:.3f}"
                      f"  (papers · hybrid · pool 30 · k6)", flush=True)
            CACHE.write_text(json.dumps(cache))
            OUT.write_text(json.dumps(sorted(grid.values(),
                                             key=lambda r: r["key"]), indent=1))

    OUT.write_text(json.dumps(sorted(grid.values(), key=lambda r: r["key"]), indent=1))
    if args.rerank:
        CACHE.write_text(json.dumps(cache))
        print(f"{len(cache)} rankings cached ({len(cache) - cached_before} new)")
    print(f"\n{len(grid)} rows in {OUT.name} ({len(grid) - before} new) "
          f"in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
