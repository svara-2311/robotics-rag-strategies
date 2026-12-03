"""Shared configuration for the robotics-papers RAG project.

Importing this module is side-effect-free apart from loading the local
embedding model. The Gemini client is built lazily by get_llm(), so the
chunkers -- which embed but never generate -- do not need GOOGLE_API_KEY.
"""

import os

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

# --- constants -------------------------------------------------------------

CHROMA_DIR = "chroma_bge_small"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# gemini-2.5-* was retired by Google; 3.x flash is the current free-tier line.
GEMINI_MODEL = os.getenv("GEMINI_MODEL") or "gemini-3.8-flash"
RERANK_MODEL = os.getenv("COHERE_RERANK_MODEL") or "rerank-v5.0-pro"

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
COHERE_API_KEY = os.getenv("COHERE_API_KEY")

# --- embeddings ------------------------------------------------------------
# Local, free, no API key. normalize_embeddings=True so cosine == dot product,
# which is what BGE expects and what chunk_semantic relies on.

embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    encode_kwargs={"normalize_embeddings": True},
)

# --- LLM (lazy) ------------------------------------------------------------

_llm = None


# Tried in order when the primary model is unavailable. Free-tier models
# return 503 "high demand" intermittently, so generation needs a fallback.
#
# The lite tier is the fallback, not another full flash model: when flash is
# congested the lite models usually still have capacity, and they answer this
# corpus in about 2.5s against 40s of timeout on a congested one. Measured
# during an outage of the whole flash tier, lite answered while
# gemini-3.6-flash and gemini-3.7-flash both timed out.
#
# One alias is kept in the chain on purpose. Numbered models get retired, which
# is how gemini-2.5-* broke this project before: it is still listed by
# ListModels yet returns NotFound when called. An alias follows whatever Google
# currently points it at, so the chain cannot rot into a dead end.
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-flash-lite-latest",
                   "gemini-3.1-flash-lite"]
REQUEST_TIMEOUT = 45     # seconds; a congested model should fail, not hang
# How long one provider gets alone before a second is started in parallel. Set
# below the latency of a healthy answer so a normal query never costs two calls,
# and well under REQUEST_TIMEOUT so a hang is covered long before it gives up.
HEDGE_DELAY = 2.5
TOTAL_BUDGET = 50        # seconds for the whole race, however many providers

GROQ_API_KEY = os.getenv("GROQ_API_KEY")   # value lives in .env, never in code
# Judge credentials for ragas_eval.py. OpenRouter fronts many vendors behind
# one OpenAI-compatible endpoint and one balance, which is what lets a full
# judged pass run at all: the direct free tiers meter it into the ground.
OPENROUTER_API_KEY = (os.getenv("OPENROUTER_API_KEY")
                      or os.getenv("MISTRAL_API_KEY"))
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")


def get_llm(temperature=0, model=None, **kwargs):
    """Build the Gemini chat model on first use, then reuse it.

    Lazy on purpose: ChatGoogleGenerativeAI validates the API key in its
    constructor, so building it at import time made every importer of this
    module -- including the chunkers -- fail without a key they never use.
    """
    global _llm
    # max_retries=0: the client retries 503s internally for minutes, which
    # makes FALLBACK_MODELS useless -- fail fast so the fallback can engage.
    # kwargs wins over the defaults: passing timeout= used to raise TypeError,
    # got multiple values for keyword argument, which made a per-call deadline
    # impossible to set.
    opts = dict(google_api_key=GOOGLE_API_KEY, timeout=REQUEST_TIMEOUT,
                max_retries=0)
    opts.update(kwargs)
    if model or kwargs or temperature != 0:
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(          # one-off config, not cached
            model=model or GEMINI_MODEL, temperature=temperature, **opts)
    if _llm is None:
        from langchain_google_genai import ChatGoogleGenerativeAI
        _llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0, **opts)
    return _llm
