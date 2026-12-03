"""Freeze the console into a folder that any static host can serve.

The console is already almost static: three of its four requests are JSON
files this repo commits, and only a live query needs Python. So the demo is
not a rewrite, it is a recording. Every run below goes through
server.run_stream, the same generator the live server iterates, and the
events it yields are stored verbatim. A recorded run and a live one are the
same bytes, which is why web/app.js can replay one through the code path that
renders the other.

What gets recorded is the axis the project is about: the three chunking
strategies, with and without the reranker. Everything else stays at the
defaults the grid chose. Recording all 432 configurations is not a size
problem, it is an API one.

    python build_demo.py                 # retrieval only, no generation
    python build_demo.py --generate      # also write answers, costs calls
    python build_demo.py --limit 5       # first five questions, to smoke test

Answers already produced by ragas_eval.py are reused rather than regenerated,
and anything this script does generate is cached in results/demo_answers.json
so a second run costs nothing.
"""
import argparse
import hashlib
import json
import pathlib
import shutil
import time

import compare
import server
from compare import COLLECTIONS

HERE = pathlib.Path(__file__).resolve().parent
WEB = HERE / "web"
DOCS = HERE / "docs"
DATA = DOCS / "data"
RUNS = DATA / "runs"
RESULTS = HERE / "results"
ANSWER_CACHE = RESULTS / "demo_answers.json"

# the recorded axis. Scope, pooling, k and the query prefix stay at the
# winning configuration: those knobs move the numbers in the eval band, which
# is already complete for all 432, not what a single query looks like.
STRATEGIES = ("semantic", "hierarchical", "fixed")
RERANK = (True, False)
# Eight questions rather than all 43. A demo is watched, not worked through,
# and these were picked to show different behaviour rather than more of the
# same: a paper answered cleanly, a question that spans several papers, one
# whose answer is mostly equations, and one the corpus cannot answer at all,
# where the right result is a refusal.
DEMO_QUESTIONS = ("q01", "q05", "q22", "q32", "q34", "q35", "q37", "q41")
DEFAULTS = {"scope": "papers", "mode": "hybrid", "pool": "30", "k": "10",
            "prefix": "0"}
PACE = 2.0           # seconds between generated answers, free tiers are slow


def load_json(path, default):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def corpus_tag(strategy):
    """The same suffix web/app.js builds, so a recording is found by the key
    the browser already computes rather than by a second naming scheme."""
    store = server.get_store(COLLECTIONS[strategy])
    got = store._collection.get(include=["metadatas"])
    kinds = {}
    for m in got["metadatas"]:
        kind = m.get("kind", "paper")
        kinds[kind] = kinds.get(kind, 0) + 1
    return f"{kinds.get('paper', 0)}+{kinds.get('book', 0)}"


def config_key(strategy, use_rerank, tag):
    return "|".join([strategy, DEFAULTS["scope"], DEFAULTS["mode"],
                     f"pool{DEFAULTS['pool']}", f"k{DEFAULTS['k']}",
                     "rerank" if use_rerank else "norerank", "plain", tag])


def run_key(cfg_key, question):
    digest = hashlib.sha256(f"{cfg_key}|{question}".encode()).hexdigest()[:16]
    return digest


def parse_sse(chunk):
    """server.run_stream yields wire-format text; turn it back into events."""
    event, data = None, None
    for line in chunk.splitlines():
        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: "):
            data = json.loads(line[6:])
    return {"event": event, "data": data} if event else None


def record(question, strategy, use_rerank, generate):
    params = dict(DEFAULTS)
    params.update({"q": question, "strategy": strategy,
                   "rerank": "1" if use_rerank else "0",
                   "gen": "1" if generate else "0"})
    events = []
    for raw in server.run_stream(params):
        ev = parse_sse(raw)
        if ev:
            events.append(ev)
    # Recorded with generation off, the stream still closes itself: an answer
    # stage marked skipped, then done. Both are dropped so the answer this
    # script supplies lands inside the stream rather than after it ended.
    return [e for e in events
            if e["event"] != "done"
            and not (e["event"] == "stage" and e["data"].get("id") == "answer")]


def cached_ragas_answers():
    """Answers ragas_eval.py already produced, keyed by question id. They were
    generated at the winning configuration, so they are only reused there."""
    raw = load_json(RESULTS / "ragas_answers.json", {})
    out = {}
    for key, val in raw.items():
        parts = key.split("|")
        qid = parts[-2]                      # ...|{provider}|{qid}|{hash}
        cfg = "|".join(parts[:8])
        out.setdefault(cfg, {})[qid] = val
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generate", action="store_true",
                    help="also record written answers (costs API calls)")
    ap.add_argument("--limit", type=int, help="only the first N questions")
    ap.add_argument("--strategies", nargs="*", default=list(STRATEGIES))
    ap.add_argument("--questions", nargs="*", default=list(DEMO_QUESTIONS),
                    help="eval ids to record; 'all' records the whole set")
    args = ap.parse_args()

    rows = compare.load_eval()
    if args.questions != ["all"]:
        wanted = set(args.questions)
        rows = [r for r in rows if r["id"] in wanted]
        missing = wanted - {r["id"] for r in rows}
        if missing:
            ap.error(f"no such eval ids: {sorted(missing)}")
    if args.limit:
        rows = rows[:args.limit]
    questions = [(r["id"], r["question"]) for r in rows]

    DOCS.mkdir(exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)

    # ---- the three JSON files the page fetches -------------------------
    print("writing the static API...")
    meta = server.meta_payload()
    save_json(DATA / "meta.json", meta)
    save_json(DATA / "grid.json", server.grid_payload())
    save_json(DATA / "judged.json", server.judged_payload())
    print(f"  meta, grid ({len(server.grid_payload()['rows'])} rows), judged")

    tags = {s: corpus_tag(s) for s in args.strategies}
    reuse = cached_ragas_answers()
    gen_cache = load_json(ANSWER_CACHE, {})

    index = {}
    total = len(questions) * len(args.strategies) * len(RERANK)
    done = 0
    t_start = time.time()
    for strategy in args.strategies:
        for use_rerank in RERANK:
            cfg = config_key(strategy, use_rerank, tags[strategy])
            for qid, question in questions:
                done += 1
                rk = run_key(cfg, question)
                path = RUNS / f"{rk}.json"
                if path.exists():
                    index[f"{cfg}||{question.lower()}"] = rk
                    continue

                events = record(question, strategy, use_rerank, generate=False)
                # A run that hit a transient API error recorded that error.
                # Saving it would replay someone else's bad minute forever,
                # so a run without retrieved chunks is dropped and retried on
                # the next invocation rather than written.
                if not any(e["event"] == "chunks" for e in events):
                    why = next((e["data"].get("message") for e in events
                                if e["event"] == "error"), "no chunks")
                    print(f"  {qid} {strategy} "
                          f"{'rerank' if use_rerank else 'norerank'} "
                          f"not recorded: {str(why)[:70]}")
                    continue

                # an answer, if one exists for free or was asked for
                answer = None
                if cfg in reuse and qid in reuse[cfg]:
                    answer = reuse[cfg][qid]          # from ragas_eval.py
                elif gen_cache.get(rk):
                    answer = gen_cache[rk]
                elif args.generate:
                    time.sleep(PACE)
                    try:
                        docs = server.retrieve_for(question, strategy,
                                                   use_rerank, DEFAULTS)
                        text, model = server.generate(question, docs)
                        answer = {"text": text, "model": model}
                        gen_cache[rk] = answer
                        save_json(ANSWER_CACHE, gen_cache)
                    except Exception as exc:
                        print(f"  {qid} {strategy} gen failed: "
                              f"{type(exc).__name__}: {str(exc)[:80]}")

                if answer:
                    # no ms: a replay has no generation time of its own, and
                    # the one this machine happened to take is not the
                    # visitor's. The console renders the absence, not a zero.
                    events.append({"event": "stage",
                                   "data": {"id": "answer", "state": "done",
                                            "ms": None,
                                            "detail": answer.get("model", "")}})
                    events.append({"event": "answer",
                                   "data": {"text": answer["text"],
                                            "model": answer.get("model"),
                                            "ms": None}})
                else:
                    events.append({"event": "stage",
                                   "data": {"id": "answer", "state": "skipped"}})
                events.append({"event": "done", "data": {}})

                save_json(path, {"question": question, "qid": qid,
                                 "config": cfg, "events": events})
                index[f"{cfg}||{question.lower()}"] = rk
                if done % 20 == 0 or done == total:
                    el = time.time() - t_start
                    print(f"  {done}/{total} runs  {el:5.0f}s")

    # The index and the question list describe docs/, not this invocation.
    # Recording one strategy to fill a gap must not retire the other two, so
    # both are rebuilt by reading back what is actually on disk.
    index, found = {}, {}
    for path in sorted(RUNS.glob("*.json")):
        if path.name == "index.json":
            continue
        rec = json.loads(path.read_text(encoding="utf-8"))
        index[f"{rec['config']}||{rec['question'].lower()}"] = path.stem
        found[rec["qid"]] = rec["question"]
    order = {r["id"]: i for i, r in enumerate(compare.load_eval())}
    save_json(DATA / "runs/index.json", index)
    save_json(DATA / "questions.json",
              [{"id": q, "text": found[q]}
               for q in sorted(found, key=lambda q: order.get(q, 999))])
    print(f"{len(index)} runs on disk, {len(found)} distinct questions")

    # ---- the page itself ------------------------------------------------
    for name in ("app.js", "styles.css"):
        shutil.copy2(WEB / name, DOCS / name)
    html = (WEB / "index.html").read_text(encoding="utf-8")
    stamp = int(time.time())
    html = html.replace("/static/styles.css", f"styles.css?v={stamp}")
    html = html.replace("/static/app.js", f"app.js?v={stamp}")
    # the one line that tells the page there is no server behind it
    html = html.replace("<script ", '<script>window.DEMO = true;</script>\n  <script ', 1)
    (DOCS / "index.html").write_text(html, encoding="utf-8")
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")

    size = sum(f.stat().st_size for f in DOCS.rglob("*") if f.is_file())
    print(f"docs/ is {size/1e6:.1f} MB over "
          f"{sum(1 for f in DOCS.rglob('*') if f.is_file())} files")


if __name__ == "__main__":
    main()
