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


def get_llm(temperature=0, **kwargs):
    """Build the Gemini chat model on first use, then reuse it.

    Lazy on purpose: ChatGoogleGenerativeAI validates the API key in its
    constructor, so building it at import time made every importer of this
    module -- including the chunkers -- fail without a key they never use.
    """
    global _llm
    if _llm is None or kwargs or temperature != 0:
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            temperature=temperature,
            google_api_key=GOOGLE_API_KEY,
            **kwargs,
        )
        if kwargs or temperature != 0:
            return llm          # one-off config, not cached
        _llm = llm
    return _llm
