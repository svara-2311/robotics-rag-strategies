"""Dump one paper's chunks to chunking/<strategy>_preview.txt so you can read them.

    python chunking/preview_chunks.py fixed
    python chunking/preview_chunks.py semantic
    python chunking/preview_chunks.py hierarchical

Paths resolve against the project root, so it runs from any directory.
"""
import importlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT)]   # chunk_* live here; prep/config live in ROOT

from prep import load_and_clean  # noqa: E402  (import needs the path above)

PDF = ROOT / "data" / "1011.0686v3.pdf"
name = sys.argv[1] if len(sys.argv) > 1 else "fixed"

chunk = importlib.import_module(f"chunk_{name}").chunk
pages = load_and_clean(str(PDF))
chunks = chunk(pages)
sizes = [len(c.page_content) for c in chunks]

out = HERE / f"{name}_preview.txt"
with open(out, "w", encoding="utf-8") as f:
    f.write(f"strategy={name}  pdf={PDF.name}\n")
    f.write(f"{len(pages)} pages -> {len(chunks)} chunks\n")
    f.write(f"sizes: min={min(sizes)} max={max(sizes)} mean={sum(sizes) // len(sizes)}\n")
    f.write(f"chunks within 50 chars of the 1000 cap: {sum(s > 950 for s in sizes)}\n")
    for i, c in enumerate(chunks):
        section = c.metadata.get("section")
        label = f"   section={section[:40]}" if section else ""
        f.write(f"\n{'=' * 78}\nCHUNK {i}   page={c.metadata['page']}   "
                f"chars={len(c.page_content)}{label}\n{'=' * 78}\n")
        f.write(c.page_content + "\n")

print(f"{name}: {len(chunks)} chunks  min={min(sizes)} max={max(sizes)} "
      f"mean={sum(sizes) // len(sizes)}  near_cap={sum(s > 950 for s in sizes)}  -> {out.name}")
