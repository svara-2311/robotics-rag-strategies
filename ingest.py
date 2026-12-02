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
import re
import time

from langchain_chroma import Chroma

from config import CHROMA_DIR, embeddings
from prep import BOOKS, DATA_DIR, book_paths, load_and_clean, paper_paths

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


def backfill_kind(store, value="paper", batch=2000):
    """Stamp kind= on chunks that predate the field.

    A metadata-only update, so nothing is re-embedded. Needed because Chroma's
    where-filter matches on presence: chunks with no 'kind' would be invisible
    to kind='paper' and the papers-only scope would return nothing.
    """
    got = store._collection.get(include=["metadatas"])
    ids = [i for i, m in zip(got["ids"], got["metadatas"]) if "kind" not in m]
    metas = [m for m in got["metadatas"] if "kind" not in m]
    for m in metas:
        m["kind"] = value
    for s in range(0, len(ids), batch):
        store._collection.update(ids=ids[s:s + batch], metadatas=metas[s:s + batch])
    return len(ids)


def restamp_titles(store, batch=2000):
    """Rewrite book chunk titles from BOOKS, matching on the 'file' field.

    Metadata only, so nothing is re-embedded -- a title is what gets cited in
    an answer, not part of the vector. Lets BOOKS be corrected without a
    12-minute re-ingest.
    """
    got = store._collection.get(where={"kind": "book"}, include=["metadatas"])
    ids, metas = [], []
    for cid, m in zip(got["ids"], got["metadatas"]):
        want = BOOKS.get(m.get("file"))
        if want and m.get("title") != want:
            m["title"] = want
            ids.append(cid)
            metas.append(m)
    for s in range(0, len(ids), batch):
        store._collection.update(ids=ids[s:s + batch], metadatas=metas[s:s + batch])
    return len(ids)


def ingest_books(store, chunk, collection):
    """Add the long-form sources under kind='book'."""
    total, t0 = 0, time.time()
    for n, path in enumerate(book_paths(), 1):
        t1 = time.time()
        try:
            # books keep their references: see load_and_clean's docstring
            pages = load_and_clean(path, drop_refs=False)
            chunks = chunk(pages)
            if not chunks:
                print(f"  [{n}] no chunks from {path.name}")
                continue
            slug = re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")
            base = {"title": BOOKS.get(path.name, path.stem),
                    "file": path.name, "kind": "book", "arxiv_id": f"book:{slug}"}
            ids = []
            for i, c in enumerate(chunks):
                from_chunk = {k: c.metadata.get(k) for k in CHUNK_KEEP}
                c.metadata = clean_meta({**from_chunk, **base})
                ids.append(f"{slug}-{i}")
            for s in range(0, len(chunks), BATCH):
                store.add_documents(chunks[s:s + BATCH], ids=ids[s:s + BATCH])
            total += len(chunks)
            print(f"  [{n}] {len(chunks):>5} chunks  {time.time() - t1:>6.1f}s  "
                  f"{base['title'][:44]}", flush=True)
        except Exception as exc:
            print(f"  [{n}] FAILED {path.name}: {type(exc).__name__}: {exc}", flush=True)
    print(f"\n{total} book chunks added to {collection!r} in {time.time() - t0:.0f}s")
    print(f"collection now holds: {store._collection.count()} chunks")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("strategy", choices=sorted(COLLECTIONS))
    ap.add_argument("--limit", type=int, help="only the first N papers (smoke test)")
    ap.add_argument("--reset", action="store_true",
                    help="drop this strategy's collection first (other strategies untouched)")
    ap.add_argument("--books", action="store_true",
                    help="add the long-form sources under kind='book' and stop")
    ap.add_argument("--retitle", action="store_true",
                    help="rewrite book titles from prep.BOOKS, no re-embedding")
    args = ap.parse_args()

    if args.retitle:
        collection = COLLECTIONS[args.strategy]
        store = Chroma(collection_name=collection, embedding_function=embeddings,
                       persist_directory=CHROMA_DIR)
        print(f"collection={collection}  retitled {restamp_titles(store)} chunks")
        return

    if args.books:
        collection = COLLECTIONS[args.strategy]
        store = Chroma(collection_name=collection, embedding_function=embeddings,
                       persist_directory=CHROMA_DIR)
        stamped = backfill_kind(store)
        print(f"collection={collection}  stamped kind=paper on {stamped} chunks",
              flush=True)
        ingest_books(store, importlib.import_module(
            f"chunking.chunk_{args.strategy}").chunk, collection)
        return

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
            base["kind"] = "paper"        # so the scope filter can exclude books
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
