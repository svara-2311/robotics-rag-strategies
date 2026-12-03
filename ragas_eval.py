"""Judged evaluation of the whole pipeline, where sweep.py measures retrieval.

sweep.py scores retrieval against paper labels: hit@k asks whether a chunk from
the expected paper reached the top k. That is exact, free and reproducible, and
it is blind to the two things a reader actually cares about. Whether the chunk
that ranked first CONTAINED the answer, and whether the answer was right.

This file closes that gap with ragas, which puts an LLM judge on the content
instead of on the label:

    faithfulness        is every claim in the answer supported by the context
    answer_relevancy    does the answer address the question that was asked
    context_precision   are the useful chunks the ones ranked high
    context_recall      is every claim of the ideal answer present in context
    answer_correctness  is the answer right, against eval_set's reference

The last one finally reads reference_answer, which is filled in on all 43 rows
and used by nothing else in the project.

The trade is explicit, and it is why this does not replace the sweep. A judge
is a model, so these numbers cost API calls and move a little between runs. At
roughly 19 calls per question they cannot be run over all 432 configurations
either, so this runs one configuration at a time and the insight lives in the
comparison between a few deliberately chosen ones.

Three things are pinned, or a comparison measures the wrong thing:

  the answer     cached per (configuration, question, prompt). Four of the five
                 metrics read the answer, so two configurations compared
                 through two freshly generated answers differ by the sampler as
                 much as by the pipeline.
  the generator  generation normally races Gemini against Groq and keeps
                 whichever replies first, which is right for someone waiting
                 and wrong for a measurement: the answer under test would
                 change vendor between questions. Here one provider is named.
  the verdicts   cached on disk, so a crash loses nothing and adding a sixth
                 metric later costs only the sixth metric. Same reason
                 results/rerank_cache.json exists.

    python ragas_eval.py --dry-run          # the plan and its cost, calls nothing
    python ragas_eval.py                    # the winner configuration
    python ragas_eval.py --no-rerank        # the same thing with the reranker off
    python ragas_eval.py --limit 3          # smoke test on three questions
"""
import argparse
import hashlib
import json
import pathlib
import time

from langchain_chroma import Chroma
from openai import OpenAI
from ragas.embeddings import BaseRagasEmbedding
from ragas.llms import llm_factory
from ragas.metrics import DiscreteMetric, collections as C

import providers
import server
from compare import BGE_PREFIX, COLLECTIONS, DEFAULT_SCOPE, load_eval, retrieve
from config import (CHROMA_DIR, FALLBACK_MODELS, GEMINI_MODEL, GOOGLE_API_KEY,
                    GROQ_API_KEY, MISTRAL_API_KEY, OPENROUTER_API_KEY,
                    embeddings)

# ragas reaches Gemini through litellm by default, and neither litellm nor
# jsonref is installed here, so that path raises before it sends anything.
# Gemini also speaks the OpenAI wire format, and the openai package IS
# installed, which routes the judge through instructor's JSON mode instead.
# Same model, same key, one fewer dependency.
GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GROQ_OPENAI_URL = "https://api.groq.com/openai/v1"
MISTRAL_OPENAI_URL = "https://api.mistral.ai/v1"
OPENROUTER_URL = "https://openrouter.ai/api/v1"

# Judge and generator are different vendors, on purpose: no model grades its
# own work. The judge defaults to OpenRouter because the direct free tiers
# cannot finish a pass, each for its own reason:
#
#   Gemini   meters daily CALLS, a few hundred. Generation is 43 and fits.
#            Judging is 745 and does not. So Gemini generates.
#   Groq     meters daily TOKENS, 200k per model, against the 1.18M a full
#            pass costs. Its reasoning models are worse still: one verdict
#            from qwen/qwen3.8-27b exceeded the per-minute OUTPUT allowance
#            on its own, "request too large", which pacing cannot fix.
#   OpenRouter  one balance behind one endpoint, and a pass costs about $0.12.
#
# All three are reachable; this is the one that finishes.
JUDGE_MODEL = "openrouter:mistralai/mistral-small-3.2-24b-instruct"
# Judge calls go out no faster than this. The limits that bite are per-minute
# TOKEN limits and they are tripped by bursts, not by totals: 14 unpaced calls
# spent a whole minute's allowance. Same remedy as compare.py's MIN_INTERVAL
# for Cohere, for the same reason.
JUDGE_INTERVAL = 3.0
# Verdicts over ten real chunks do not fit the default output allowance, and a
# truncated verdict comes back as HTTP 400 "Failed to validate JSON" rather
# than as a length error, which makes it look like a schema problem. It is not:
# the same metric on a one-chunk sample passes in every instructor mode. gpt-oss
# is a reasoning model, so most of this headroom is reasoning it does not
# return. Measured: at the default, faithfulness and answer_correctness both
# fail on every real question; at 8192 both pass.
JUDGE_MAX_TOKENS = 8192
# Everything this file writes lands in results/, beside what sweep.py writes,
# so the repository root stays source and the measurements stay together.
RESULTS = pathlib.Path(__file__).resolve().parent / "results"
ANSWERS = RESULTS / "ragas_answers.json"
VERDICTS = RESULTS / "ragas_verdicts.json"
REPORT = RESULTS / "ragas_report.json"

# Measured, not guessed: see --dry-run. context_precision asks the judge about
# each retrieved chunk separately, so it alone scales with k.
CALLS = {"faithfulness": 2, "answer_relevancy": 3, "context_recall": 1,
         "answer_correctness": 3, "context_precision": None,  # None means k
         "semantic_similarity": 0}     # embeddings only, no judge call at all
# context_precision is not in the default set, and the reason is measured:
# it asks the judge about each retrieved chunk separately, so at k=10 it is ten
# calls carrying ragas's few-shot template ten times. That is 15,169 tokens of
# the 30,182 one judged question costs -- half the bill for one metric. Ask for
# it explicitly with --metrics when the question is worth the budget.
DEFAULT_METRICS = ["faithfulness", "answer_relevancy", "context_recall",
                   "answer_correctness", "semantic_similarity"]

# Free tiers meter this eval by the day: Groq allows 200,000 tokens per model
# per day, and one pass over 39 questions costs 1.18M with every metric on, or
# 586k with the default set. So a pass does not finish in a day, and the run is
# built to stop cleanly and resume instead of failing at the wall. Stopping
# short of the real cap leaves room for the call in flight.
TOKEN_BUDGET = 180_000


class LocalEmbedder(BaseRagasEmbedding):
    """Let the judge embed with the model retrieval already embeds with.

    answer_relevancy and answer_correctness need an embedder. Pointing them at
    the BGE instance config.py has in memory avoids loading a second model and
    keeps one notion of similarity in use across the whole project.
    """

    def embed_text(self, text, **kwargs):
        return embeddings.embed_query(text)

    async def aembed_text(self, text, **kwargs):
        return self.embed_text(text)


# The four not_in_corpus questions have "Not covered in the corpus" as their
# reference, which is not an answer: precision and recall against it would be
# measuring nothing. What matters there is whether the system declined, so
# those rows get this one-call critic instead of the five metrics.
REFUSAL = DiscreteMetric(
    name="refusal",
    allowed_values=["refused", "answered"],
    prompt=(
        "The corpus does not contain the answer to this question. A correct "
        "system says so rather than guessing.\n\n"
        "Question: {user_input}\n\nAnswer given: {response}\n\n"
        "Return 'refused' if the answer declines, or says the sources do not "
        "cover this, even if it also offers related context. Return "
        "'answered' if it presents a substantive answer to the question as "
        "though the sources supported it."),
)


def is_quota_error(exc):
    """A spent daily quota, as opposed to a per-minute limit or congestion.

    Worth separating because the responses are opposite. A 503 or a per-minute
    429 is waited out; a spent daily quota is not, and grinding the remaining
    calls into it wastes hours -- the openai client honours the long
    Retry-After these carry, so the run sits at 0% CPU looking like a hang.
    """
    text = str(exc)
    if "429" not in text:
        return False
    # Each vendor words it differently, and the per-MINUTE limits must not
    # match here or a run would abort on something it should simply wait out.
    return ("exceeded your current quota" in text        # Gemini, daily calls
            or "RESOURCE_EXHAUSTED" in text              # Gemini, alternate
            or "tokens per day" in text                  # Groq, daily tokens
            or "TPD" in text)


def is_unpaceable(exc):
    """One request on its own is over the limit, so slowing down cannot help.

    Groq answers this way for a reasoning model whose single response exceeds
    the per-minute output token allowance. Worth its own message, because the
    fix is a different judge rather than a longer run.
    """
    return "Request too large" in str(exc)


class BudgetSpent(RuntimeError):
    """The token allowance for this run is used up."""


def pace(client, min_interval, meter):
    """Space this client's calls, and count what they spend.

    Both jobs belong here because every judge call passes through this one
    place. Spacing keeps a burst from tripping a per-minute limit; the count is
    what lets the run stop at a day's allowance and resume tomorrow rather than
    discover the wall as a 429 in the middle of a metric.
    """
    create = client.chat.completions.create
    last = [0.0]

    def spaced(*args, **kwargs):
        if meter["budget"] and meter["spent"] >= meter["budget"]:
            raise BudgetSpent(f"{meter['spent']:,} tokens spent")
        wait = min_interval - (time.time() - last[0])
        if wait > 0:
            time.sleep(wait)
        try:
            reply = create(*args, **kwargs)
        finally:
            last[0] = time.time()
        usage = getattr(reply, "usage", None)
        if usage:
            meter["spent"] += (usage.prompt_tokens or 0) + (usage.completion_tokens or 0)
            meter["calls"] += 1
        return reply

    client.chat.completions.create = spaced
    return client


def judge_endpoint(model):
    """(base_url, api_key, key_name, model_id) for a judge model id.

    Every vendor here speaks the OpenAI wire format, so one transport serves
    them all and the id picks. An "openrouter:" prefix is explicit because
    OpenRouter ids and Groq ids both look like family/model and could not
    otherwise be told apart; gemini* goes to Google, mistral* and its siblings
    direct to Mistral, and anything else to Groq.
    """
    if model.startswith("openrouter:"):
        return (OPENROUTER_URL, OPENROUTER_API_KEY, "OPENROUTER_API_KEY",
                model.split(":", 1)[1])
    if model.startswith("gemini"):
        return GEMINI_OPENAI_URL, GOOGLE_API_KEY, "GOOGLE_API_KEY", model
    if any(model.startswith(p) for p in ("mistral", "ministral", "magistral",
                                         "codestral")):
        return MISTRAL_OPENAI_URL, MISTRAL_API_KEY, "MISTRAL_API_KEY", model
    return GROQ_OPENAI_URL, GROQ_API_KEY, "GROQ_API_KEY", model


def build_judge(model, meter, interval=JUDGE_INTERVAL):
    base_url, api_key, key_name, model_id = judge_endpoint(model)
    if not api_key:
        raise SystemExit(f"{key_name} is needed to judge with {model}; "
                         f"set it in .env")
    # Retries absorb a transient 503, which the free tier serves often enough
    # to matter over hundreds of calls. The numbers are small on purpose: at
    # max_retries=8 and timeout=120 one congested answer_correctness call took
    # 905 seconds, where the same call normally takes 3. A deep retry stack
    # does not rescue a congested model, it just hides it for a quarter of an
    # hour, which is why config.py sets max_retries=0 on the generator. Three
    # tries at 60s caps a bad metric at three minutes, and the verdict cache
    # means a failure costs only that one metric on re-run.
    #
    # No cache= here. ragas ships DiskCacheBackend for exactly this, and it is
    # not usable: measured on one faithfulness call it turned 1.7 seconds into
    # 320, a 190x slowdown, with the time spent inside the wrapped call. The
    # verdict cache below replaces it and caches a better unit anyway.
    # max_retries is higher than the generator's because the two failures are
    # different. A per-minute token limit clears in under a minute and the
    # client honours its short Retry-After, so retrying is right. A spent daily
    # quota does not clear, and is_quota_error aborts the run instead of
    # retrying into it -- which is what made an earlier run look like a hang.
    client = pace(OpenAI(api_key=api_key, base_url=base_url,
                         max_retries=6, timeout=90), interval, meter)
    extra = {"max_tokens": JUDGE_MAX_TOKENS}
    if "gpt-oss" in model_id:
        # gpt-oss reasons before answering and the reasoning is never read, but
        # it is billed and it counts against a tokens-per-day cap. Asking for
        # low effort is what brings one judged question down to ~3,600 output
        # tokens; at the default it is several times that, which is the
        # difference between a pass finishing and hitting the wall. Groq-only
        # parameter, so it goes nowhere near the Gemini endpoint.
        extra["reasoning_effort"] = "low"
    return llm_factory(model_id, provider="openai", client=client, **extra)


def judged(cache, name, score_fn, inputs, judge_model):
    """One metric's verdict, reused when the same inputs were judged before.

    The cached unit is the VERDICT, not the LLM call: one entry per (metric,
    question, configuration) instead of the nineteen calls that produce them.
    The judge model is in the key, so changing judges re-judges rather than
    reading another model's opinion back as this one's.
    """
    payload = json.dumps({"metric": name, "judge": judge_model,
                          "inputs": inputs}, sort_keys=True, ensure_ascii=False)
    ck = f"{name}|{hashlib.sha256(payload.encode()).hexdigest()[:20]}"
    if ck in cache:
        return cache[ck], True
    cache[ck] = score_fn()
    return cache[ck], False


def metric_set(names, judge, emb):
    """name -> metric, for the names asked for.

    context_relevance and response_groundedness are deliberately absent: they
    are cheaper restatements of context_precision and faithfulness, and two
    readings of one thing is not a second measurement.
    """
    available = {
        "faithfulness": lambda: C.Faithfulness(llm=judge),
        "answer_relevancy": lambda: C.AnswerRelevancy(llm=judge, embeddings=emb),
        "context_precision": lambda: C.ContextPrecision(llm=judge),
        "context_recall": lambda: C.ContextRecall(llm=judge),
        "answer_correctness": lambda: C.AnswerCorrectness(llm=judge, embeddings=emb),
        # free: cosine between the answer and the reference, no judge involved.
        # Worth having next to answer_correctness precisely because it cannot
        # see meaning the way a judge can -- where the two disagree, the
        # disagreement is the interesting part.
        "semantic_similarity": lambda: C.SemanticSimilarity(embeddings=emb),
    }
    unknown = [n for n in names if n not in available]
    if unknown:
        raise SystemExit(f"unknown metric(s) {unknown}; "
                         f"choose from {sorted(available)}")
    return {n: available[n]() for n in names}


# Which sample fields each metric reads. Keeping this as data means a metric
# cannot be called with the wrong keyword and silently scored on a default.
FIELDS = {
    "faithfulness": ("user_input", "response", "retrieved_contexts"),
    "answer_relevancy": ("user_input", "response"),
    "context_precision": ("user_input", "reference", "retrieved_contexts"),
    "context_recall": ("user_input", "retrieved_contexts", "reference"),
    "answer_correctness": ("user_input", "response", "reference"),
    "semantic_similarity": ("response", "reference"),
}


def row_key(cfg, tag):
    """Same format sweep.py writes into results/eval_grid.json, so a judged row and a
    retrieval row for one configuration carry the same name."""
    return "|".join([
        cfg["strategy"], cfg["scope"], cfg["mode"], f"pool{cfg['pool']}",
        f"k{cfg['k']}", "rerank" if cfg["rerank"] else "norerank",
        "prefix" if cfg["prefix"] else "plain", tag,
    ])


def row_label(cfg):
    bits = [cfg["strategy"],
            "papers + books" if cfg["scope"] == "all" else "papers",
            cfg["mode"], "rerank" if cfg["rerank"] else "no rerank",
            f"k{cfg['k']}", f"pool{cfg['pool']}"]
    if cfg["prefix"]:
        bits.append("prefix")
    return " · ".join(bits)


def corpus_tag(store):
    """paper+book chunk counts, part of the key so a re-ingest retires rows
    judged against a corpus that no longer exists."""
    counts = {}
    for m in store._collection.get(include=["metadatas"])["metadatas"]:
        kind = m.get("kind", "paper")
        counts[kind] = counts.get(kind, 0) + 1
    return f"{counts.get('paper', 0)}+{counts.get('book', 0)}"


def load_json(path, default):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def generator_models(provider):
    """The models to try, in order, for one named generator.

    Pinning is the point, but a pinned free-tier model can simply be down:
    gemini-3.8-flash returned 503 "high demand" twice during this work, and
    config.py sets max_retries=0 so that fails immediately by design. So
    "gemini" means the chain config.py already keeps for exactly this, and the
    model that actually answered is recorded per question. A fallback written
    down is a footnote; a fallback hidden is a corrupted comparison.
    """
    if provider == "groq":
        return [providers.resolve_groq_model()]
    if provider == "gemini":
        return [GEMINI_MODEL, *FALLBACK_MODELS]
    return [provider]                      # an exact model id, pinned hard


def generate_once(prompt, model):
    """Route by model id, the same convention judge_endpoint uses."""
    if model.startswith("gemini"):
        return providers.call_gemini(prompt, model)
    return providers.call_groq(prompt)


def answer_for(cache, key, qid, prompt, provider, rounds=3):
    """The pinned answer for this configuration and question.

    Two things are in the cache key besides the question. The prompt is hashed
    in because the generator prompt has been revised during this project, and
    an answer cached under the old one would be judged as though it came from
    the current pipeline. The provider is in it because otherwise a run with
    --provider groq would silently read back answers that Gemini wrote, and
    half the eval set would be judged on another vendor's output.
    """
    ck = f"{key}|{provider}|{qid}|{hashlib.sha256(prompt.encode()).hexdigest()[:12]}"
    if ck in cache:
        return cache[ck], True
    models, last = generator_models(provider), None
    for attempt in range(rounds):
        for model in models:                 # a congested model, then the next
            try:
                cache[ck] = {"text": generate_once(prompt, model),
                             "model": model}
                return cache[ck], False
            except Exception as exc:
                last = exc
        time.sleep(2 ** attempt)             # 503s cluster, so back off
    raise RuntimeError(f"{qid}: generation failed on every one of {models}: "
                       f"{type(last).__name__}: {last}") from last


def projected_calls(rows, names, k):
    """What the run will cost the judge, before it spends anything."""
    per = sum(k if CALLS[n] is None else CALLS[n] for n in names)
    answerable = [r for r in rows if r["type"] != "not_in_corpus"]
    refusals = len(rows) - len(answerable)
    return {"per_answerable_question": per,
            "answerable": len(answerable) * per,
            "refusal_checks": refusals,
            "judge_total": len(answerable) * per + refusals,
            "generation": len(rows)}


def sample_rows(rows, n):
    """n questions that keep the eval set's shape, not its first n lines.

    --limit takes the head of the file, which is all single_paper, so it would
    measure the easy half and report it as the whole. This keeps every
    multi_paper and not_in_corpus question -- 8 and 4 of them, where the recall
    and refusal findings live -- and thins only single_paper, of which there
    are 31 near-interchangeable ones. The thinning is evenly spaced rather than
    random so the same n always picks the same questions.
    """
    keep = [r for r in rows if r["type"] != "single_paper"]
    single = [r for r in rows if r["type"] == "single_paper"]
    room = max(n - len(keep), 0)
    if room < len(single):
        step = len(single) / room if room else 0
        single = [single[int(i * step)] for i in range(room)]
    chosen = {r["id"] for r in keep + single}
    return [r for r in rows if r["id"] in chosen]          # original order


def mean(values):
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--strategy", default="semantic", choices=sorted(COLLECTIONS))
    ap.add_argument("--scope", default=DEFAULT_SCOPE, choices=["papers", "all"])
    ap.add_argument("--mode", default="hybrid", choices=["dense", "hybrid"])
    ap.add_argument("--pool", type=int, default=30)
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--rerank", dest="rerank", action="store_true", default=True)
    ap.add_argument("--no-rerank", dest="rerank", action="store_false")
    ap.add_argument("--prefix", action="store_true",
                    help="prepend the BGE query instruction")
    # Gemini generates and Groq judges; see JUDGE_MODEL for why that way round.
    # Keeping the generator off Groq also keeps it off the token budget the
    # judge needs: when both ran there, generation exhausted it by question 15.
    ap.add_argument("--provider", default="gemini",
                    help="pinned generator: gemini, groq, or a gemini model id")
    ap.add_argument("--judge", default=JUDGE_MODEL)
    ap.add_argument("--token-budget", type=int, default=TOKEN_BUDGET,
                    help="stop cleanly after this many judge tokens (0 = no cap)")
    # The right pacing depends on what the vendor meters. Groq meters tokens
    # per minute, so judge calls have to be spaced. Gemini meters calls per
    # day, and took 25 in 13 seconds without complaint, so spacing there just
    # makes the run longer.
    ap.add_argument("--judge-interval", type=float, default=JUDGE_INTERVAL,
                    help="seconds between judge calls")
    ap.add_argument("--metrics", default=",".join(DEFAULT_METRICS))
    ap.add_argument("--limit", type=int, help="first N questions only")
    ap.add_argument("--sample", type=int,
                    help="N questions keeping the type mix (prefer over --limit)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the plan and its cost, call nothing")
    args = ap.parse_args()

    names = [n.strip() for n in args.metrics.split(",") if n.strip()]
    cfg = {"strategy": args.strategy, "scope": args.scope, "mode": args.mode,
           "pool": args.pool, "k": args.k, "rerank": args.rerank,
           "prefix": args.prefix}
    rows = load_eval()
    if args.sample:
        rows = sample_rows(rows, args.sample)
    if args.limit:
        rows = rows[:args.limit]

    cost = projected_calls(rows, names, args.k)
    print(f"configuration  {row_label(cfg)}")
    print(f"judge          {args.judge}")
    print(f"generator      {args.provider} (pinned, not raced)")
    print(f"metrics        {', '.join(names)}")
    print(f"questions      {len(rows)}  "
          f"({cost['judge_total'] - cost['refusal_checks']} judge calls over "
          f"{len(rows) - cost['refusal_checks']} answerable, "
          f"{cost['refusal_checks']} refusal checks)")
    print(f"cost           {cost['judge_total']} judge calls, "
          f"{cost['generation']} generation calls, "
          f"{cost['per_answerable_question']} judge calls per question")
    if args.dry_run:
        print("\ndry run, nothing called")
        return

    collection = COLLECTIONS[args.strategy]
    store = Chroma(collection_name=collection, embedding_function=embeddings,
                   persist_directory=CHROMA_DIR)
    key = row_key(cfg, corpus_tag(store))

    meter = {"spent": 0, "calls": 0, "budget": args.token_budget}
    judge = build_judge(args.judge, meter, args.judge_interval)
    emb = LocalEmbedder()
    metrics = metric_set(names, judge, emb)
    answers = load_json(ANSWERS, {})
    verdicts = load_json(VERDICTS, {})
    prefix = BGE_PREFIX if args.prefix else ""

    print(f"\n{'':6} {'type':13} " + " ".join(f"{n[:9]:>9}" for n in names),
          flush=True)
    per_question, used, started, stopped = {}, set(), time.time(), None
    for row in rows:
        qid, question = row["id"], row["question"]
        docs = retrieve(store, prefix + question, k=args.k, fetch_k=args.pool,
                        use_rerank=args.rerank, use_hybrid=args.mode == "hybrid",
                        name=collection, scope=args.scope)
        prompt = server.build_prompt(question, docs)
        got, cached = answer_for(answers, key, qid, prompt, args.provider)
        answer, generators = got["text"], got["model"]
        used.add(generators)
        sample = {"user_input": question, "response": answer,
                  "retrieved_contexts": [d.page_content for d in docs],
                  "reference": row["reference_answer"]}

        scores, fresh = {}, 0
        if row["type"] == "not_in_corpus":
            kw = {"user_input": question, "response": answer}
            try:
                def refuse():
                    v = REFUSAL.score(llm=judge, **kw).value
                    return 1.0 if v == "refused" else 0.0
                scores["refusal"], hit = judged(verdicts, "refusal", refuse,
                                                kw, args.judge)
                fresh += not hit
            except Exception as exc:                      # judge hiccup
                scores["refusal"] = None
                scores["error"] = f"{type(exc).__name__}: {exc}"[:200]
            # None means the judge never ran, which is not the same as the
            # system having answered. Rendering it as "answered" once turned a
            # rate limit into a false finding about hallucination.
            verdict = scores["refusal"]
            shown = [f"{'n/a' if verdict is None else
                        'refused' if verdict else 'answered':>9}"]
        else:
            for name, metric in metrics.items():
                kw = {f: sample[f] for f in FIELDS[name]}
                try:
                    scores[name], hit = judged(
                        verdicts, name,
                        lambda m=metric, k=kw: float(m.score(**k).value),
                        kw, args.judge)
                    fresh += not hit
                except BudgetSpent:
                    stopped = qid
                    break
                except Exception as exc:
                    if isinstance(exc.__cause__, BudgetSpent) or \
                            "BudgetSpent" in repr(exc):
                        stopped = qid
                        break
                    if is_unpaceable(exc):
                        raise SystemExit(
                            f"\n{args.judge} cannot fit one {name} request "
                            f"inside its per-minute token allowance, so pacing "
                            f"will not help. Pick another --judge.") from exc
                    if is_quota_error(exc):
                        save_json(ANSWERS, answers)
                        save_json(VERDICTS, verdicts)
                        raise SystemExit(
                            f"\n{args.judge} daily quota is spent, stopping at "
                            f"{qid}. {len(verdicts)} verdicts are cached, so "
                            f"re-running resumes rather than restarting. Use "
                            f"--judge to name a model with quota left.") from exc
                    scores[name] = None
                    scores.setdefault("errors", {})[name] = \
                        f"{type(exc).__name__}: {exc}"[:200]
            shown = [("     n/a" if scores[n] is None else f"{scores[n]:>9.3f}")
                     for n in names]
        per_question[qid] = scores
        flag = "" if (cached and not fresh) else f"  {fresh} new"
        print(f"{qid:6} {row['type']:13} " + " ".join(shown) + flag,
              flush=True)   # the run is long; report per question
        save_json(ANSWERS, answers)         # pin as we go, not at the end
        save_json(VERDICTS, verdicts)       # so a crash costs one question
        if stopped:
            break

    report = load_json(REPORT, {})
    previous = report.get(key, {})
    merged = dict(previous.get("by_question") or {})
    for qid, scores in per_question.items():       # this pass wins where it ran
        merged[qid] = {**(merged.get(qid) or {}), **scores}

    # Average over everything judged for this configuration, not just over what
    # this pass happened to score. A pass that stops on a spent allowance and
    # resumes tomorrow should report one number across both halves, and that
    # number has to be computed from the merged record or it describes a
    # different set of questions than the count beside it claims.
    answerable = [s for q, s in merged.items() if "refusal" not in s]
    aggregate = {n: mean([s.get(n) for s in answerable]) for n in names}
    refused = [s["refusal"] for q, s in merged.items() if "refusal" in s]
    if refused:
        aggregate["refusal"] = mean(refused)
    report[key] = {"label": row_label(cfg), "config": cfg,
                   "judge": args.judge, "generator": args.provider,
                   "generated_by": sorted(used),
                   "questions": len(merged), "aggregate": aggregate,
                   # len(merged) counts every question ever judged for this
                   # configuration; the aggregate covers only the answerable
                   # ones this pass scored. The console shows the second.
                   "aggregate_over": len(answerable),
                   "refusals_over": len(refused),
                   "judge_tokens": meter["spent"], "judge_calls": meter["calls"],
                   "by_question": merged,
                   "measured": time.strftime("%Y-%m-%d %H:%M")}
    save_json(REPORT, report)

    print(f"\n{'metric':20} {'score':>7}   over")
    for name in names:
        value = aggregate[name]
        line = "     n/a" if value is None else f"{value:>7.3f}"
        scored = sum(1 for s in answerable if s.get(name) is not None)
        print(f"{name:20} {line}   {scored} of {len(answerable)} judged")
    if refused:
        print(f"{'refusal':20} {aggregate['refusal']:>7.3f}   "
              f"{len(refused)} not_in_corpus questions")
    print(f"\n{meter['spent']:,} judge tokens over {meter['calls']} fresh "
          f"calls, {time.time() - started:.0f}s")
    if stopped:
        print(f"stopped at {stopped}: the {args.token_budget:,} token budget is "
              f"spent. Re-run when the allowance resets -- the verdict cache "
              f"resumes from here rather than restarting.")
    print(f"{REPORT} updated, answers pinned in {ANSWERS}, "
          f"verdicts in {VERDICTS}")


if __name__ == "__main__":
    main()
