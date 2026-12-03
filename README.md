# robotics-rag-strategies

RAG over 62 robotics research papers, built to answer one question: which
chunking and retrieval choices actually matter? Every combination is measured
against a 43-question eval set, so the configuration the console ships with is
the one the numbers chose rather than the one that sounded reasonable.

```
 corpus      62 arXiv papers, plus 4 textbooks as a separate queryable scope
 measured    432 configurations, retrieval scored exactly and for free
 judged      25 questions scored by an LLM on the answers themselves
 console     one set of toggles drives both halves
```

**[Open the console](https://svara-2311.github.io/robotics-rag-strategies/)**
. No install. Every knob moves and all 432 measured configurations respond.
Eight questions are recorded as real runs through the pipeline below, each one
across all three chunking strategies, so the retrieved chunks genuinely change
as you switch. To ask a question nobody has asked yet, clone it and run it.

## Findings

- **Reranking does not improve a ranking so much as invert it.** Without a cross
  encoder, fixed-size chunking beats hierarchical. With one, the order flips. The
  best chunking strategy is a property of the retrieval stack, not of the corpus.
- **The strategy dropped early was the one that won.** Semantic chunking was set
  aside for costing 2.3x more to ingest with no gain, judged before reranking
  existed. It ends up matching the best configuration question for question and
  finding more of the right papers when a question spans several.
- **More candidates is not better.** Every strategy peaks at a pool of 30 and
  falls back at 60.
- **hit@1 is finished at 0.935.** No strategy answers the last two questions, and
  both turn out to be label ambiguity rather than retrieval failure.
- **Retrieval is no longer the weak half.** Judge the answers and the generator
  refuses two questions whose paper it ranked first, and answers one about a
  paper the corpus does not contain, citing chunks for it.

## Architecture

```mermaid
flowchart TD
    A["62 arXiv papers (PDF)"]
    A2["4 textbooks (PDF)<br/>1,942 pages"]
    B["prep.py<br/>clean · unwrap · drop TOC"]
    B2["drop references<br/>papers only"]
    C["semantic chunking<br/>embedding-distance breakpoints"]
    D["BAAI/bge-small-en-v1.5<br/>384-dim, local"]
    E[("Chroma<br/>kind=paper · kind=book")]
    F["hybrid search<br/>dense + BM25, fused by RRF → top 30<br/>scoped by kind"]
    G["Cohere rerank-v5.0-pro<br/>→ top 10"]
    H["eval<br/>hit@k · MRR · recall@k"]

    A --> B --> B2 --> C
    A2 --> B
    B --> C --> D --> E --> F --> G --> H
```

A book has a bibliography per chapter, so the references cut that is right for a
paper would discard everything after the halfway point. Scope is a metadata
filter, not a second index: `--scope papers` is the default everywhere, and it
reproduces the numbers below unchanged.

## Results

Winner over all 432 measured configurations: **semantic chunking, papers scope, hybrid
retrieval, Cohere reranking, pool 30, k 10, no query prefix**. Fifteen configurations tie
at the best hit@1 of 0.935, six of those also at MRR 0.962, and recall decides between
them. All fifteen rerank, and all fifteen go without the query prefix: the best prefixed
configuration reaches 0.903. Adding the books ties on hit@1 and falls away on MRR.

hit@k and MRR over 31 single-paper questions, recall over 8 multi-paper ones.

```
                   hit@1   hit@3     MRR   recall
 semantic          0.935   1.000   0.962    0.715    <- ships
 hierarchical      0.935   1.000   0.962    0.544
 fixed             0.903   1.000   0.946    0.690

 hit@k    a chunk from the correct paper appeared in the top k
 MRR      1/rank of the correct paper, averaged; rank 2 scores 0.50
 recall   expected papers found over expected, where several are right
```

Semantic and hierarchical are not merely tied on single-paper ranking, they are identical:
all 31 questions agree, which is why their hit@1 and MRR match to three decimals at every
pool size. They separate only where a question has several right answers, and there
semantic wins three and loses none:

```
 q33   hierarchical 0.50   semantic 1.00
 q34   hierarchical 0.33   semantic 1.00
 q37   hierarchical 0.60   semantic 0.80
```

hit@1 has nothing left to give. No strategy answers q02 or q04, so an oracle picking the
best of all three would still score 29 of 31. Neither is a retrieval failure: the expected
paper is fetched and ranked second or third, beaten by another paper that also answers the
question. q02 asks about action chunking in ACT and Mobile ALOHA takes it; q04 asks about
RT-1 and a vision-language-action review takes it. Recall is where the headroom is.

The console defaults to this configuration rather than to a hand-picked favourite, and
`sweep.py` is what decides it. The cost of choosing semantic over hierarchical is the
section label: hierarchical chunks are cut on detected headings and carry one, so an
answer can cite the section it came from, where a semantic answer cites the page. That
buys 0.171 of recall and gives up nothing on ranking.

All three collections hold the books, so the papers-plus-books scope is selectable for
any of them. It never wins: adding the books ties hit@1 at best and costs MRR, which is
what you would expect of a corpus whose extra documents can never be a correct answer.

## What a judge sees

`sweep.py` scores retrieval against paper labels, which is exact and free and
cannot see whether the answer was any good. `ragas_eval.py` puts an LLM judge on
the same pipeline and scores the content instead. Twenty-five questions, every
multi-paper and not-in-corpus one kept and single-paper thinned.

```
 faithfulness        0.939    every claim in the answer supported by the context
 answer_relevancy    0.818    the answer addresses the question asked
 context_precision   0.705    the useful chunks are the ones ranked high
 context_recall      0.841    every claim of the reference present in the context
 answer_correctness  0.680    the answer is right, against eval_set's reference
 refusal             0.750    declines the four questions the corpus cannot answer
```

Three things here are invisible to every retrieval metric in this project.

**The generator refuses questions it retrieved correctly.** q12 and q17 score
hit@1 = 1 and answer_relevancy 0.000. On q17 the context was perfect, recall
1.000, and the answer opens "The sources do not provide details on how that
specific paper achieved sim-to-real transfer" before describing the method
anyway. The retrieval metrics call both of these successes.

**One answer is confidently wrong about a paper that is not in the corpus.**
q42 asks what RT-H adds. RT-H is not in the 62 papers, and the right answer is
to say so, which the pipeline does on three of the four such questions. On this
one it produced a specific hierarchical-policy description and cited `[1, 2]`
for it. Reranking cannot see this, hit@k cannot see this, and a reader cannot
see it either, because it looks exactly like the answers that are right.

**Content recall splits on question type where label recall only hinted at it.**

```
                    single-paper   multi-paper
 context_recall            0.964         0.646
 context_precision         0.760         0.626
 faithfulness              0.948         0.931
```

Stage 4 found recall@k the weakest number and multi-paper questions the place
with headroom. This says the same thing about the text rather than the labels:
on a single-paper question the retrieved chunks already contain essentially
everything the reference answer needs, and on a multi-paper question a third of
it is missing. The ranking is not the problem; the coverage is.

Judged metrics cost what exact ones do not. One question is 19 judge calls and
about 26,000 tokens, because a metric is not one call: faithfulness extracts the
answer's claims and then verifies each, answer_relevancy generates three
questions back from the answer, and context_precision asks about every retrieved
chunk separately, which is 10 calls at k=10 and half the bill on its own. So
this runs over one configuration rather than all 432.

```bash
python ragas_eval.py --dry-run     # the plan and its cost, calls nothing
python ragas_eval.py --sample 25   # 25 questions keeping the type mix
python ragas_eval.py --judge gemini-3.5-flash-lite --metrics faithfulness
```

The judge is always a different vendor from the generator, so no model grades
its own work. Verdicts are cached by metric, judge and inputs, and a run stops
cleanly when a provider's allowance is spent rather than grinding into it, so a
pass resumes where it stopped instead of restarting.

## Methodology

Four stages. The first three each add one component and re-run the same eval.
The fourth stops walking a path and measures the whole space, which is what
corrects stage 1.

**1. Compare chunking, dense retrieval only.**
Three strategies behind one interface: fixed-size, semantic (embedding-distance
breakpoints), and hierarchical (section-bounded). All share `prep.py`, so none wins on a
cleaner corpus. Result: statistically tied, hit@1 within one question of each other.
Semantic cost 2.3x more to ingest for no gain, so it was set aside here.
Stage 4 overturns that: it was judged with no reranker in the stack, which is the one
condition under which it has nothing to show.

**2. Add Cohere reranking on top of dense retrieval.**
Over-fetch 30 candidates, let a cross-encoder reorder to 10. This reversed the ranking:
hierarchical gained 2.5× more than fixed (hit@1 +0.161 vs +0.065) and took the lead.
Dense similarity compares two independently-made vectors; a cross-encoder reads the
question and chunk together, which rewards hierarchical's more topically coherent chunks.
**The best chunking strategy depends on the retrieval stack.**

**3. Add hybrid search as the retrieval stage.**
Dense and BM25 run in parallel and fuse by reciprocal rank, rank-based because
L2 distances and BM25 scores are not on a comparable scale. Gains are not additive with
reranking: both fix the same failure mode (right chunk retrieved, ranked too low), so
hybrid adds little once reranking is present, but it does lift hit@3 and hit@5 to 1.000.

**4. Measure every combination instead of one path through them.**
Stages 1 to 3 each changed one thing and kept the winner, which means every conclusion
rests on the stack as it stood at the time. `sweep.py` scores all 432 configurations, so
a claim can be read off at matched settings rather than across two different stacks.
Three results follow, and the first two were invisible to the staged walk.

Reranking does not improve a ranking so much as invert it. Held at hybrid, pool 30, k 6,
the order of the chunking strategies flips:

```
 rerank off     fixed 0.839   ahead of   hierarchical 0.806
 rerank on      fixed 0.903   behind     hierarchical 0.935
```

Semantic chunking is not the also-ran stage 1 made it look. With a cross encoder in the
stack it matches hierarchical exactly on hit@1 and MRR at every pool size, and finds more
of the expected papers on multi-paper questions. Replaying the cached rankings question by
question shows the match is literal: the two agree on all 31 single-paper questions, the
same ones right and the same ones wrong.

And more candidates is not better. Every strategy peaks at pool 30 and falls back at 60,
so the reranker is not simply improving with more to read:

```
 pool 10   hit@1 0.871
 pool 30   hit@1 0.935     best
 pool 60   hit@1 0.903
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env     # then fill in the keys
python server.py         # works now: every measurement, no queries yet
```

The index is 288MB and is rebuilt rather than shipped, so a clone has the
code and all 432 measurements but nothing to retrieve from. The console runs
anyway: every toggle moves and every measured configuration reads, and the
eval band says there is no local index. Only a query needs one.

```bash
python download_papers.py                  # 63 papers, 689MB, paced for arXiv
python ingest.py semantic --reset          # ~13,000 chunks embedded locally
python ingest.py hierarchical --reset      # the other two, to compare them
python ingest.py fixed --reset
```

Embedding runs on the CPU at roughly 50 chunks a second, so all three
strategies take about 13 minutes after the download. A strategy you have not
ingested stays visible in the console, greyed, with the command that fills it.

Embeddings run locally on `BAAI/bge-small-en-v1.5` and need no key, so retrieval
works with nothing configured and the console runs with generation switched off.

```
 COHERE_API_KEY       reranking only
 GOOGLE_API_KEY       generation
 GROQ_API_KEY         generation, raced against Gemini; the faster one answers
 OPENROUTER_API_KEY   the judge in ragas_eval.py, about $0.12 for a full pass
```

## Running

```bash
python ingest.py semantic --reset               # chunk → embed → store
python ingest.py semantic --books               # add the textbooks as kind=book
python compare.py --hybrid --rerank             # score retrieval
python compare.py --hybrid --rerank --scope all # ...against papers + books
python compare.py --hybrid --rerank --detail    # per-question dump
python sweep.py --rerank                        # score all 432, writes results/
python ragas_eval.py --sample 25                # judge the answers, writes results/
python server.py                                # UI at localhost:8000
```

`ingest.py --limit 3` smoke-tests on three papers. `chunking/preview_chunks.py hierarchical`
dumps one paper's chunks to read by eye. `inspect_db.py` shows the Chroma internals.
`--retitle` rewrites book titles from `prep.BOOKS` without re-embedding.

## Console

The console runs two ways from one codebase.

```
  hosted, nothing to install        local, everything live
  ────────────────────────────      ────────────────────────────
  every toggle                      every toggle
  all 432 measured configs          all 432 measured configs
  the judged scores                 the judged scores
  8 questions, really run,          any question you can type
    replayed from a recording
```

`build_demo.py` writes the hosted version into `docs/`. It is not a second
implementation: each recorded query is captured from `server.run_stream`, the
same generator the live server iterates, and `web/app.js` replays those events
through the handlers that render a live one.

Eight questions are recorded, not all 43, because a demo is watched rather
than worked through. They were chosen to show different behaviour rather than
more of the same: a paper answered cleanly, a question spanning several
papers, one whose answer is mostly equations, and one the corpus cannot answer
at all, where the right result is a refusal. Each is recorded across the three
chunking strategies with the reranker on and off, which is the axis the
project is about. Any other configuration says it was not recorded rather than
showing a near miss as though it belonged there.

```bash
python build_demo.py             # retrieval, reusing answers already produced
python build_demo.py --generate  # also generate missing answers, costs calls
```


`server.py` serves a browser console for the same pipeline: pick a chunking strategy,
corpus scope, retrieval mode, reranking and generation, then ask a question and watch each
stage report its own time as it completes.

Generation is raced across two providers rather than ordered by preference. One vendor is
a single point of failure, and a free tier fails in the worst way: it accepts the request
and answers two minutes later, or not at all. A second Gemini model does not help, because
the congestion belongs to the vendor, so the second provider is Groq, on different hardware
at a different company.

```
 ask provider 1
     answers within 2.5s   ->  done, one call
     silent after 2.5s     ->  start provider 2 as well, take the first reply
```

A healthy query costs one call, and only the slow tail costs two. The order is learned, not
configured: each provider keeps a moving average of its own latency and the chain sorts by
it, so a provider having a bad minute drifts to the back within a few queries and returns
when it recovers. No health probes, which would spend a call to learn something already
stale. Without `GROQ_API_KEY` the chain falls back to Gemini alone.

One set of toggles drives both halves, because that coupling is the lesson: the same
control that changes what a query returns also changes what the eval measures. The lower
region switches between the two readings.

```
              toggles  ──  one configuration
                 │
    ┌────────────┼────────────┐
    ▼            ▼            ▼
 a query     eval_grid     ragas_report
 answer +    43 questions  25 questions
 retrieved   hit@k · MRR   faithfulness
 context     recall        relevancy · correctness
    │            │            │
 what this   whether the   whether the
 config did  retrieval     answer was
 on one      was right     any good
 question
```

A query is judged by eye and is one data point. The scored bands judge the
configuration instead: the arithmetic never touches what you typed, so the same
toggles always produce the same numbers. Both are precomputed and only read by
the browser, which runs no eval of its own.

The two sets are not the same kind of number. **Retrieval** is exact, free and
present for all 432 configurations. **Judge** costs API calls per question, so
it exists for exactly one: the configuration the grid chose.

The band says so by what it shows rather than in words. On the winning
configuration the eval row grows a blue switch with a trophy on it; everywhere
else there is no switch at all, only the retrieval cards. A judge view is never
offered for a configuration no judge ever read, and moving a knob off the
winner takes the control away and returns the band to retrieval.

```bash
python sweep.py                      # every configuration without rerank, ~2 min, no API calls
python sweep.py --rerank             # adds the Cohere half: 234 calls, ~25 min
python sweep.py --rerank --dry-run   # the plan and its cost, calls nothing
```

Measured naively the rerank half is 2,340 calls, which a trial key cannot run: Cohere
allows 10 rerank requests a minute and 1,000 calls a month. Three equivalences bring it
to 234.

```
 k truncates                 one run at k=10 contains k=3 and k=6        / 3
 candidate sets nest         pool 10 inside 30 inside 60                 / 3
 the cross encoder scores    ranking a subset is the full ranking        / 4
 pairs, not lists            filtered down to that subset
```

The third does the heavy lifting. Since each (query, chunk) pair is scored on its own, one
call ranks the union of the candidate sets from every scope and mode, and each
configuration reads its answer back as a filter of that ranking. The limit counts requests
rather than documents, and Cohere takes 1,000 per request, so the widest union here, 156
documents, still costs one call.

Both claims were checked on this corpus, not assumed: nesting held over 860 retrievals,
and with a deterministic stand-in for the reranker the batched path reproduced the
per-configuration path exactly. Rankings are cached in `rerank_cache.json`, so a new
metric costs nothing to add.

## Layout

Source at the root, measurements in `results/`, nothing generated in between.

```
 building the index
   prep.py              corpus definition (papers + books) + shared text cleaning
   chunking/chunk_*.py  three strategies, one interface: chunk(pages) -> [Document]
   ingest.py            one Chroma collection per strategy

 measuring it
   compare.py           retrieval + scoring, with --hybrid, --rerank and --scope
   sweep.py             every configuration, scored exactly -> eval_grid.json
   ragas_eval.py        the answers, scored by a judge -> ragas_report.json
   eval_set.csv         43 questions, keyed to arXiv ids, with reference answers

 the console
   server.py            HTTP + server-sent events
   providers.py         generation providers, raced and ordered by latency
   web/                 index.html, styles.css, app.js
   config.py            embeddings, model names, lazy Gemini client

 results/               what the two evals wrote, and their caches
 data/manifest.csv      paper -> arxiv_id -> filename
```

Corpus PDFs are not tracked; `download_papers.py` rebuilds them from
`data/manifest.csv`. Both evals cache their expensive half, `rerank_cache.json`
for Cohere and `ragas_verdicts.json` for the judge, so re-running costs only
what has actually changed.
