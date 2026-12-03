"""HTTP server behind the pipeline console.

    python server.py            # http://localhost:8000

Starlette + uvicorn only -- both already present as Streamlit dependencies, so
nothing new to install. The frontend lives in web/ and talks to two endpoints:

    GET /api/meta               collections, chunk counts, model names
    GET /api/run?...            server-sent events, one per pipeline stage

A run streams rather than returning a single blob so the canvas can light each
node as that stage actually finishes, with its real measured time.

The stages here call exactly what compare.retrieve() calls, in the same order
and with the same arguments -- they are split apart only so each half can be
timed separately. Anything scored by the eval is reproduced here verbatim.
"""
import json
import pathlib
import time

import uvicorn
from langchain_chroma import Chroma
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

import providers
from compare import (BGE_PREFIX, COLLECTIONS, DEFAULT_SCOPE, SCOPES,
                     EmptyCollection, hybrid_search, ranked_papers, rerank,
                     retrieve, scope_filter)
from config import (CHROMA_DIR, EMBED_MODEL, GEMINI_MODEL, RERANK_MODEL,
                    embeddings)

HERE = pathlib.Path(__file__).resolve().parent
WEB = HERE / "web"

# Starlette sends ETag and Last-Modified but no Cache-Control. With no
# explicit directive a browser is free to guess a freshness lifetime and serve
# the old file without asking, which it does -- an edited stylesheet silently
# did not reach the page. 'no-cache' means revalidate every time, which with
# the ETag is a 304 and costs nothing on localhost.
NO_CACHE = "no-cache, must-revalidate"


class DevStatic(StaticFiles):
    """StaticFiles that always lets the browser revalidate."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = NO_CACHE
        return response

_stores = {}
_rows = None


def eval_rows():
    """eval_set.csv, read by absolute path so the server is cwd-independent."""
    global _rows
    if _rows is None:
        import csv
        with open(HERE / "eval_set.csv", encoding="utf-8") as fh:
            _rows = list(csv.DictReader(fh))
    return _rows


def eval_lookup():
    """question text -> row, so a typed query can be graded if it is in the set."""
    return {r["question"].strip().lower(): r for r in eval_rows()}


def get_store(collection):
    if collection not in _stores:
        _stores[collection] = Chroma(collection_name=collection,
                                     embedding_function=embeddings,
                                     persist_directory=CHROMA_DIR)
    return _stores[collection]


# Fallbacks for a request that leaves them out. The console always sends every
# control, so these only matter to a bare curl -- but they should still name the
# configuration eval_grid.json ranks first, not an older favourite.
DEFAULT_STRATEGY = "semantic"
DEFAULT_K = 10

# The refusal rule used to be all-or-nothing, which made the model answer
# "the sources do not state this" to any question whose FRAMING the papers do
# not match, even when they covered the substance. A question asking which
# methods are "most popular" is the common case: research papers describe
# methods without ranking them, so the honest answer is to drop the ranking and
# report what is there, not to refuse. Hedged so it still cannot invent.
# The STRUCTURE block below is a contract with renderAnswer() in web/app.js:
# it reads "- " bullets and a bare "Formula:" line and nothing else, so the
# markers have to be literal. Loosen one side and the other shows raw syntax.
PROMPT = """You are answering questions about robotics research papers.

Use ONLY the numbered sources below. Cite them inline as [1], [2] etc.
Never state anything the sources do not support, and never invent a source.

If the sources do not support the question exactly as asked, do not refuse.
Say in one clause which part they do not support, then answer the part they do.
For example, if asked which methods are most popular and the sources rank
nothing, say they do not rank popularity and then name the methods that appear.
Only when the sources cover none of the question, say so plainly.

STRUCTURE
Open with one or two sentences that answer the question directly. When asked
to explain simply, make that opening plain language with no jargon.

Then, when the answer has distinct parts, use "- " bullets. One idea per
bullet, each carrying its own citation, each under two lines. Do not bullet a
single-idea answer and never write a list of one item.

Use **bold** only for the name of a method, model or term being defined.
Never bold a whole sentence, and never use a heading.

Keep each bullet self-contained. Do not let a formula split one bullet into
a second bullet and a loose paragraph.

Put equations and notation last, after the prose, under a line reading
exactly "Formula:". Write the maths as LaTeX, in either $...$ or \\( \\)
delimiters. Never open with a formula and never put one mid-sentence.
Include only equations the answer itself refers to. When the answer needs no
maths, leave the "Formula:" line out altogether rather than saying there is
none.

SOURCES
{context}

QUESTION: {question}

ANSWER:"""


def build_prompt(question, docs):
    parts = []
    for i, d in enumerate(docs, 1):
        m = d.metadata
        head = f"[{i}] {m.get('title', '?')} (p.{m.get('page', '?')}"
        head += f", {m['section']})" if m.get("section") else ")"
        parts.append(f"{head}\n{d.page_content}")
    return PROMPT.format(context="\n\n".join(parts), question=question)


def generate(question, docs, on_attempt=None):
    """First usable answer from any configured provider.

    The chain used to be tried strictly in series, which meant a congested
    model cost its whole timeout before the next was reached. providers.race
    overlaps them instead and orders them by measured latency.
    """
    return providers.race(build_prompt(question, docs), on_attempt=on_attempt)


# ---------------------------------------------------------------- endpoints
def sse(event, payload):
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def versioned_index():
    """index.html with ?v=<mtime> stamped onto its own css and js.

    no-cache fixes future fetches, but a copy a browser cached BEFORE that
    header existed is still considered fresh and is served without asking.
    Changing the URL is the only thing that reliably defeats that, and it
    keeps working for every later edit.
    """
    html = (WEB / "index.html").read_text(encoding="utf-8")
    for name in ("styles.css", "app.js"):
        stamp = int((WEB / name).stat().st_mtime)
        html = html.replace(f"/static/{name}", f"/static/{name}?v={stamp}")
    return html


async def index(request):
    return HTMLResponse(versioned_index(), headers={"Cache-Control": NO_CACHE})


def scope_counts(store):
    """{'paper': n, 'book': m} for one collection, so the UI can grey out the
    books option on a strategy they were never ingested into."""
    got = store._collection.get(include=["metadatas"])
    out = {}
    for m in got["metadatas"]:
        kind = m.get("kind", "paper")
        out[kind] = out.get(kind, 0) + 1
    return out


def meta_payload():
    """Everything the page needs to describe the pipeline. Split from the
    endpoint so build_demo.py can write the same object to a file."""
    counts, by_kind = {}, {}
    for label, collection in COLLECTIONS.items():
        try:
            store = get_store(collection)
            counts[label] = store._collection.count()
            by_kind[label] = scope_counts(store)
        except Exception:
            counts[label] = None
            by_kind[label] = {}
    rows = eval_rows()
    return {
        "collections": COLLECTIONS,
        "counts": counts,
        "by_kind": by_kind,
        "embed_model": EMBED_MODEL.split("/")[-1],
        "rerank_model": RERANK_MODEL,
        "gemini_model": GEMINI_MODEL,
        # what the router has learned so far, so the latency ordering can be
        # inspected rather than taken on faith
        "providers": providers.latencies(),
        "eval": {
            "total": len(rows),
            "single": sum(1 for r in rows if r["type"] == "single_paper"),
            "multi": sum(1 for r in rows if r["type"] == "multi_paper"),
            "absent": sum(1 for r in rows if r["type"] == "not_in_corpus"),
        },
    }


async def meta(request):
    return JSONResponse(meta_payload(), headers={"Cache-Control": NO_CACHE})


def grid_payload():
    """The precomputed eval grid, or an empty list before sweep.py has run.

    Read from disk on every call, so a sweep finishing while the console is
    open only needs a reload, not a restart.
    """
    path = HERE / "results" / "eval_grid.json"
    try:
        return {"rows": json.loads(path.read_text(encoding="utf-8"))}
    except FileNotFoundError:
        return {"rows": []}
    except (ValueError, OSError) as exc:
        return {"rows": [], "error": f"{type(exc).__name__}: {exc}"}


async def grid(request):
    return JSONResponse(grid_payload(), headers={"Cache-Control": NO_CACHE})


def run_stream(p):
    """Blocking generator; Starlette iterates it in a worker thread."""
    try:
        question = p.get("q", "").strip()
        if not question:
            yield sse("error", {"message": "empty question"})
            return

        strategy = p.get("strategy", DEFAULT_STRATEGY)
        collection = COLLECTIONS.get(strategy, COLLECTIONS["hierarchical"])
        use_prefix = p.get("prefix") == "1"
        hybrid = p.get("mode", "hybrid") == "hybrid"
        pool_n = int(p.get("pool", 30))
        k = int(p.get("k", DEFAULT_K))
        use_rerank = p.get("rerank", "1") == "1"
        do_gen = p.get("gen", "1") == "1"
        scope = p.get("scope", DEFAULT_SCOPE)
        if scope not in SCOPES:
            scope = DEFAULT_SCOPE
        query = (BGE_PREFIX if use_prefix else "") + question

        # ---- 01 chunk: nothing computed, this stage happened at ingest time
        yield sse("stage", {"id": "chunk", "state": "running"})
        store = get_store(collection)
        # chunks the scope can actually reach, not the collection total
        n = len(store._collection.get(where=scope_filter(scope), include=[])["ids"])
        label = "papers + books" if scope == "all" else "papers"
        # A clone has the code and the measurements but not the index, which
        # is 288MB and rebuilt rather than shipped. Nothing below can run on
        # an empty collection, so say which command fills it instead of
        # failing somewhere deeper with a library's own error.
        if not n:
            yield sse("stage", {"id": "chunk", "state": "failed"})
            hint = f"python ingest.py {strategy} --reset"
            if scope == "all":
                hint += f"  then  python ingest.py {strategy} --books"
            yield sse("error", {"message":
                                f"{collection} has no chunks yet. Build it with: "
                                f"{hint}"})
            return
        yield sse("stage", {"id": "chunk", "state": "done", "ms": 0,
                            "detail": f"{n:,} chunks · {label}"})

        # ---- 02 embed. The searches below re-embed internally; this measures
        # the same operation so the stage reports a real number, and the extra
        # ~15ms is not part of the pipeline's own cost.
        yield sse("stage", {"id": "embed", "state": "running"})
        t0 = time.time()
        vec = embeddings.embed_query(query)
        yield sse("stage", {"id": "embed", "state": "done",
                            "ms": int((time.time() - t0) * 1000),
                            "detail": f"{len(vec)} dims"})

        # ---- 03 retrieve: exactly compare.retrieve()'s first half
        yield sse("stage", {"id": "retrieve", "state": "running"})
        t0 = time.time()
        if hybrid:
            pool = hybrid_search(store, collection, query, pool_n, scope)
        else:
            pool = store.similarity_search(query, k=pool_n if use_rerank else k,
                                           filter=scope_filter(scope))
        t_retrieve = int((time.time() - t0) * 1000)
        yield sse("stage", {"id": "retrieve", "state": "done", "ms": t_retrieve,
                            "detail": f"{len(pool)} candidates"})

        # ---- 04 rerank: exactly compare.retrieve()'s second half
        if use_rerank:
            yield sse("stage", {"id": "rerank", "state": "running"})
            t0 = time.time()
            docs = rerank(query, pool, k)
            yield sse("stage", {"id": "rerank", "state": "done",
                                "ms": int((time.time() - t0) * 1000),
                                "detail": f"top {len(docs)}"})
        else:
            docs = pool[:k]
            yield sse("stage", {"id": "rerank", "state": "skipped"})

        chunks = [{
            "rank": i,
            "title": d.metadata.get("title") or "?",
            "page": d.metadata.get("page"),
            "section": d.metadata.get("section") or "",
            "arxiv_id": d.metadata.get("arxiv_id") or "",
            "kind": d.metadata.get("kind", "paper"),
            "text": d.page_content[:460].strip(),
        } for i, d in enumerate(docs, 1)]
        yield sse("chunks", {
            "chunks": chunks,
            "papers": len({c["arxiv_id"] for c in chunks}),
            "chars": sum(len(d.page_content) for d in docs),
        })

        # If this question is in eval_set.csv we know the right answer, so the
        # run can be graded on the spot -- same rule the eval uses.
        row = eval_lookup().get(question.lower())
        if row:
            order = ranked_papers(docs)
            if row["type"] == "not_in_corpus":
                yield sse("graded", {"kind": "absent", "id": row["id"]})
            else:
                want = [x for x in row["expected_arxiv_id"].split("|") if x]
                found = [w for w in want if w in order]
                rank = (order.index(found[0]) + 1) if found else None
                yield sse("graded", {
                    "kind": row["type"], "id": row["id"],
                    "paper": row["expected_paper"], "rank": rank,
                    "recall": len(found) / len(want) if want else None,
                })

        # ---- 05 answer
        if do_gen:
            yield sse("stage", {"id": "answer", "state": "running"})
            t0 = time.time()
            tried = []
            try:
                text, model = generate(question, docs, on_attempt=tried.append)
                ms = int((time.time() - t0) * 1000)
                # name the providers it had to reach for, so a slow answer
                # explains itself instead of just looking slow
                detail = model if len(tried) < 2 else f"{model} (raced {len(tried)})"
                yield sse("stage", {"id": "answer", "state": "done", "ms": ms,
                                    "detail": detail})
                yield sse("answer", {"text": text, "model": model, "ms": ms,
                                     "tried": tried})
            except Exception as exc:
                yield sse("stage", {"id": "answer", "state": "failed"})
                yield sse("answer", {"text": f"Generation failed. "
                                             f"{type(exc).__name__}: {exc}",
                                     "model": "", "ms": 0, "failed": True})
        else:
            yield sse("stage", {"id": "answer", "state": "skipped"})

        yield sse("done", {})
    except Exception as exc:                       # never hang the EventSource
        yield sse("error", {"message": f"{type(exc).__name__}: {exc}"})


def judged_payload():
    """The judged scores, keyed exactly as the grid is.

    ragas_eval.py writes one row per configuration it judged, under the same
    key sweep.py uses, so the console looks both up with one key. Only the
    aggregates are sent: the per-question detail is large and the band shows
    averages.
    """
    path = HERE / "results" / "ragas_report.json"
    if not path.exists():
        return {"rows": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"rows": [], "error": f"{type(exc).__name__}: {exc}"}
    rows = [{"key": key, "judge": row.get("judge"),
             "generator": row.get("generator"),
             "questions": row.get("aggregate_over") or row.get("questions"),
             "refusals": row.get("refusals_over", 0),
             "measured": row.get("measured"),
             "metrics": row.get("aggregate") or {}}
            for key, row in data.items()]
    return {"rows": rows}


async def judged(request):
    return JSONResponse(judged_payload(), headers={"Cache-Control": NO_CACHE})


def retrieve_for(question, strategy, use_rerank, opts):
    """The documents one configuration retrieves, outside the event stream.

    build_demo.py needs the documents to generate an answer against, and
    run_stream yields trimmed previews rather than the documents themselves.
    """
    collection = COLLECTIONS[strategy]
    store = get_store(collection)
    scope = opts.get("scope", DEFAULT_SCOPE)
    query = (BGE_PREFIX if opts.get("prefix") == "1" else "") + question
    pool_n = int(opts.get("pool", 30))
    k = int(opts.get("k", DEFAULT_K))
    if opts.get("mode", "hybrid") == "hybrid":
        pool = hybrid_search(store, collection, query, pool_n, scope)
    else:
        pool = store.similarity_search(query, k=pool_n if use_rerank else k,
                                       filter=scope_filter(scope))
    return rerank(query, pool, k) if use_rerank else pool[:k]


async def run(request):
    return StreamingResponse(
        run_stream(dict(request.query_params)),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


app = Starlette(routes=[
    Route("/", index),
    Route("/api/meta", meta),
    Route("/api/grid", grid),
    Route("/api/judged", judged),
    Route("/api/run", run),
    Mount("/static", DevStatic(directory=WEB), name="static"),
])

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
