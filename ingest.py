"""Chunk the corpus with one strategy and store it in its own Chroma collection.

    python ingest.py fixed --limit 3      # smoke test on 3 papers
    python ingest.py fixed                # full run
    python ingest.py hierarchical --reset # rebuild from scratch

Each strategy gets its own collection inside one Chroma directory, so several
can coexist and compare.py can query them back to back without re-ingesting.
"""
import argparse
import csv
import importlib
import time

from langchain_chroma import Chroma

from config import CHROMA_DIR, embeddings
from prep import DATA_DIR, load_and_clean, paper_paths

COLLECTIONS = {
    "fixed": "robo_fixed",
    "hierarchical": "robo_hier",
    "semantic": "robo_semantic",   # written but not ingested by default
}
BATCH = 256          # Chroma rejects very large single batches
KEEP = ("title", "arxiv_id", "year", "tier", "vertical")
# Whitelist, not a merge: PyPDFLoader sets title='' from the PDF's own empty
# metadata, which would overwrite the manifest's real title, and it also adds
# producer/creator/ptex.fullbanner plus an absolute local path in 'source'.
CHUNK_KEEP = ("page", "section", "section_idx")


def load_manifest():
    """filename -> manifest row. The manifest is the authoritative mapping
    from PDF to arxiv_id, which is the join key eval_set.csv uses."""
    with open(DATA_DIR / "manifest.csv", encoding="utf-8") as fh:
        return {r["file"]: r for r in csv.DictReader(fh)}


def clean_meta(meta):
    """Chroma rejects None metadata values, so drop them and coerce the rest."""
    out = {}
    for k, v in meta.items():
        if v is None or v == "":
            continue
        out[k] = v if isinstance(v, (str, int, float, bool)) else str(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("strategy", choices=sorted(COLLECTIONS))
    ap.add_argument("--limit", type=int, help="only the first N papers (smoke test)")
    ap.add_argument("--reset", action="store_true",
                    help="drop this strategy's collection first (other strategies untouched)")
    args = ap.parse_args()

    collection = COLLECTIONS[args.strategy]
    chunk = importlib.import_module(f"chunking.chunk_{args.strategy}").chunk
    manifest = load_manifest()

    papers = paper_paths()
    if args.limit:
        papers = papers[: args.limit]

    store = Chroma(collection_name=collection, embedding_function=embeddings,
                   persist_directory=CHROMA_DIR)
    if args.reset:
        store.delete_collection()          # only this collection, not the directory
        store = Chroma(collection_name=collection, embedding_function=embeddings,
                       persist_directory=CHROMA_DIR)
        print(f"reset collection {collection!r}")

    print(f"strategy={args.strategy}  collection={collection}  papers={len(papers)}")
    total, skipped, t0 = 0, [], time.time()

    for n, path in enumerate(papers, 1):
        row = manifest.get(path.name)
        if not row:
            skipped.append((path.name, "not in manifest"))
            continue
        t1 = time.time()
        try:
            pages = load_and_clean(path)
            chunks = chunk(pages)
            if not chunks:
                skipped.append((path.name, "no chunks"))
                continue

            base = {k: row[k] for k in KEEP if row.get(k)}
            base["file"] = path.name
            if str(base.get("year", "")).isdigit():
                base["year"] = int(base["year"])      # int, so numeric filters work
            ids = []
            for i, c in enumerate(chunks):
                from_chunk = {k: c.metadata.get(k) for k in CHUNK_KEEP}
                c.metadata = clean_meta({**from_chunk, **base})   # manifest wins
                ids.append(f"{row['arxiv_id']}-{i}")      # deterministic: re-runs overwrite

            for s in range(0, len(chunks), BATCH):
                store.add_documents(chunks[s:s + BATCH], ids=ids[s:s + BATCH])

            total += len(chunks)
            print(f"  [{n}/{len(papers)}] {len(chunks):>4} chunks  "
                  f"{time.time() - t1:>5.1f}s  {row['title'][:48]}")
        except Exception as exc:
            skipped.append((path.name, f"{type(exc).__name__}: {exc}"))
            print(f"  [{n}/{len(papers)}] FAILED {path.name}: {exc}")

    print(f"\n{total} chunks in collection {collection!r} "
          f"({CHROMA_DIR}/) in {time.time() - t0:.0f}s")
    print(f"collection now holds: {store._collection.count()} chunks")
    if skipped:
        print(f"skipped {len(skipped)}:")
        for name, why in skipped:
            print(f"  {name}: {why}")


if __name__ == "__main__":
    main()
