"""Semantic chunking: cut where the meaning shifts, not at a fixed size.

Sentences come from prep.unwrap(), which made '\\n' mean 'sentence boundary'.
Each sentence is embedded; a large cosine distance between neighbours is read
as a topic change and becomes a candidate chunk boundary.

Two size guards bound the result:
  max_chars - a hard ceiling (BGE-small truncates past ~512 tokens)
  min_chars - a floor; a semantic cut is ignored while the chunk is still small
"""
import numpy as np
from langchain_core.documents import Document

from config import embeddings
from prep import hard_split

MAX_CHARS = 1000
MIN_CHARS = 200


def _boundaries(sents, percentile):
    """Indices where a new chunk should start."""
    vecs = np.array(embeddings.embed_documents(sents))
    # config sets normalize_embeddings=True, so dot product IS cosine similarity
    sim = (vecs[:-1] * vecs[1:]).sum(axis=1)
    dist = 1.0 - sim
    cutoff = np.percentile(dist, percentile)
    return {i + 1 for i, d in enumerate(dist) if d > cutoff}


def _merge_small(docs, min_chars, max_chars):
    """Safety net: fold a leftover fragment into its neighbour when it fits.

    Only merges within the same page of the same file -- otherwise the merged
    chunk would carry the earlier chunk's page number while containing text
    from the next one, producing wrong citations.
    """
    out = []
    for d in docs:
        prev = out[-1] if out else None
        same_place = prev is not None and (
            prev.metadata.get("source") == d.metadata.get("source")
            and prev.metadata.get("page") == d.metadata.get("page")
        )
        if same_place and len(d.page_content) < min_chars and \
                len(prev.page_content) + 1 + len(d.page_content) <= max_chars:
            out[-1] = Document(prev.page_content + " " + d.page_content,
                               metadata=prev.metadata)
        else:
            out.append(d)
    return out


def chunk(pages, percentile=95, min_chars=MIN_CHARS, max_chars=MAX_CHARS):
    docs = []
    for page in pages:
        raw = [s.strip() for s in page.page_content.split("\n") if s.strip()]
        sents = [piece for s in raw for piece in hard_split(s, max_chars)]
        if len(sents) < 3:                      # too short to measure a shift
            docs.append(Document(page.page_content, metadata=dict(page.metadata)))
            continue

        cuts = _boundaries(sents, percentile)
        buf, size = [], 0
        for i, s in enumerate(sents):
            oversize = buf and size + 1 + len(s) > max_chars
            # honour a topic shift only once the chunk is worth keeping
            at_shift = i in cuts and size >= min_chars
            if buf and (at_shift or oversize):
                docs.append(Document(" ".join(buf), metadata=dict(page.metadata)))
                buf, size = [], 0
            buf.append(s)
            size += len(s) + 1
        if buf:
            docs.append(Document(" ".join(buf), metadata=dict(page.metadata)))

    return _merge_small(docs, min_chars, max_chars)
