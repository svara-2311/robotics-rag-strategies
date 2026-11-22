"""Look inside the Chroma database: on-disk layout, schema, and raw vectors.

Writes db_preview.txt. Read-only.
"""
import pathlib
import sqlite3

import numpy as np
from langchain_chroma import Chroma

from config import CHROMA_DIR, embeddings

COLLECTIONS = ["robo_fixed", "robo_hier"]
ROOT = pathlib.Path(CHROMA_DIR)
out = []


def w(line=""):
    out.append(str(line))


# ---------------------------------------------------------------- disk layout
w("=" * 78)
w("1. ON-DISK LAYOUT")
w("=" * 78)
for p in sorted(ROOT.rglob("*")):
    size = p.stat().st_size if p.is_file() else 0
    kind = "dir " if p.is_dir() else "file"
    w(f"  {kind}  {size / 1e6:>9.2f} MB  {p.relative_to(ROOT)}")

# ------------------------------------------------------------- sqlite schema
w()
w("=" * 78)
w("2. SQLITE SCHEMA  (metadata + documents live here; vectors do not)")
w("=" * 78)
con = sqlite3.connect(ROOT / "chroma.sqlite3")
tables = [r[0] for r in con.execute(
    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
for t in tables:
    n = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    w(f"  {t:<28} {n:>8} rows")

w()
w("  collections table:")
for row in con.execute("SELECT id, name, dimension FROM collections"):
    w(f"    name={row[1]:<12} dim={row[2]}  id={row[0]}")
con.close()

# ----------------------------------------------------------------- vectors
for name in COLLECTIONS:
    store = Chroma(collection_name=name, embedding_function=embeddings,
                   persist_directory=CHROMA_DIR)
    col = store._collection
    w()
    w("=" * 78)
    w(f"3. COLLECTION {name!r}  --  {col.count()} chunks")
    w("=" * 78)

    peek = col.peek(limit=2)
    for i, cid in enumerate(peek["ids"]):
        vec = np.array(peek["embeddings"][i], dtype=float)
        doc = peek["documents"][i]
        w()
        w(f"  id        : {cid}")
        w(f"  metadata  : {peek['metadatas'][i]}")
        w(f"  text      : {doc[:160]!r}")
        w(f"  dim       : {vec.shape[0]}")
        w(f"  L2 norm   : {np.linalg.norm(vec):.6f}   (1.0 => normalize_embeddings worked)")
        w(f"  min / max : {vec.min():+.5f} / {vec.max():+.5f}")
        w(f"  first 12  : {np.round(vec[:12], 5).tolist()}")

    # normalisation check over a larger sample
    sample = col.get(limit=200, include=["embeddings"])
    norms = np.linalg.norm(np.array(sample["embeddings"], dtype=float), axis=1)
    w()
    w(f"  norms over {len(norms)} vectors: min={norms.min():.6f} max={norms.max():.6f}")
    w(f"  bytes per vector: {vec.shape[0]} dims x 4 bytes (float32) = {vec.shape[0] * 4}")
    w(f"  est. vector payload: {col.count() * vec.shape[0] * 4 / 1e6:.1f} MB")

# --------------------------------------------- what the query actually does
w()
w("=" * 78)
w("4. WHAT A QUERY COMPARES")
w("=" * 78)
q = "how does DAgger avoid distribution shift"
qv = np.array(embeddings.embed_query(q), dtype=float)
w(f"  query            : {q!r}")
w(f"  query vector dim : {qv.shape[0]}  norm={np.linalg.norm(qv):.6f}")
w(f"  first 12         : {np.round(qv[:12], 5).tolist()}")
for name in COLLECTIONS:
    store = Chroma(collection_name=name, embedding_function=embeddings,
                   persist_directory=CHROMA_DIR)
    w()
    w(f"  -- {name} top 3 by distance --")
    for doc, score in store.similarity_search_with_score(q, k=3):
        dv = np.array(embeddings.embed_query(doc.page_content), dtype=float)
        w(f"    chroma_distance={score:.5f}  cosine={float(qv @ dv):+.5f}  "
          f"{doc.metadata['arxiv_id']} p{doc.metadata['page']}")
        w(f"      section={doc.metadata.get('section', '(none)')!r}")

pathlib.Path("db_preview.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out[:4]))
print(f"... wrote {len(out)} lines to db_preview.txt")
