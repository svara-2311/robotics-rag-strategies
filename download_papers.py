"""Download the corpus PDFs listed in papers.csv into data/.
Run from this folder, inside your venv:  pip install arxiv  &&  python download_papers.py
Writes data/manifest.csv with the matched arXiv ID, matched title and a match score.
Rows marked CHECK (score < 0.8) or NOT_FOUND need a manual look."""
import csv, difflib, os, re, time
import arxiv
import requests

os.makedirs("data", exist_ok=True)
client = arxiv.Client(page_size=5, delay_seconds=3, num_retries=3)

def download(url, path, tries=3):
    """Download a PDF with retries; write to a temp file first so partial files are never kept."""
    last = None
    for _ in range(tries):
        try:
            resp = requests.get(url, timeout=60, headers={"User-Agent": "robo-rag-corpus/1.0"})
            resp.raise_for_status()
            if not resp.content.startswith(b"%PDF"):
                raise ValueError("response was not a PDF")
            with open(path + ".part", "wb") as f:
                f.write(resp.content)
            os.replace(path + ".part", path)
            return
        except Exception as e:
            last = e
            time.sleep(5)
    raise last

def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower())

def best_match(title):
    # try exact title field first, then a looser all-fields search
    for q in (f'ti:"{title}"', title):
        try:
            results = list(client.results(arxiv.Search(query=q, max_results=5)))
        except Exception as e:
            print("   search error:", e); results = []
        if results:
            scored = [(difflib.SequenceMatcher(None, norm(title), norm(r.title)).ratio(), r) for r in results]
            scored.sort(key=lambda x: -x[0])
            if scored[0][0] >= 0.6 or q == title:
                return scored[0]
    return None, None

rows = list(csv.DictReader(open("papers.csv", encoding="utf-8")))
manifest = []
for i, row in enumerate(rows, 1):
    title = row["title"]
    score, r = best_match(title)
    if r is None:
        print(f"[{i}/{len(rows)}] NOT_FOUND  {title}")
        manifest.append({**row, "arxiv_id": "", "matched_title": "", "score": 0, "status": "NOT_FOUND", "file": ""})
        continue
    sid = r.get_short_id()
    fname = f"{sid.replace('/', '_')}.pdf"
    path = os.path.join("data", fname)
    status = "OK" if score >= 0.8 else "CHECK"
    if not os.path.exists(path):
        try:
            download(r.pdf_url or f"https://arxiv.org/pdf/{sid}", path)
            time.sleep(3)
        except Exception as e:
            status = "DOWNLOAD_FAILED"; print("   download error:", e)
    print(f"[{i}/{len(rows)}] {status:<6} {score:.2f}  {title[:60]}  ->  {r.title[:60]} ({sid})")
    manifest.append({**row, "arxiv_id": sid, "matched_title": r.title, "score": round(score, 2), "status": status, "file": fname})

fields = list(rows[0].keys()) + ["arxiv_id", "matched_title", "score", "status", "file"]
with open("data/manifest.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(manifest)

ok = sum(m["status"] == "OK" for m in manifest)
print(f"\nDone: {ok} OK, {len(manifest) - ok} need a look. See data/manifest.csv")
