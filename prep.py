"""Shared text prep. Every chunker consumes load_and_clean() so that
differences between chunking strategies are not confounded by cleaning.
"""
import pathlib
import re
import unicodedata

from langchain_community.document_loaders import PyPDFLoader

DATA_DIR = pathlib.Path(__file__).resolve().parent / "data"

# Book-length monographs that happen to carry an arXiv id. Excluded along with
# the textbooks: one 100+ page document would contribute a disproportionate
# share of chunks to every collection, and neither is an expected answer in
# eval_set.csv, so they would only ever act as oversized distractors.
EXCLUDE = {"1811.06711v1.pdf"}


def paper_paths():
    """The corpus: arXiv papers only -- no textbooks, no monographs."""
    return sorted(p for p in DATA_DIR.glob("*.pdf")
                  if p.name[0].isdigit() and p.name not in EXCLUDE)


# Long-form sources, ingested under kind='book' so a query can include or
# exclude them. Titles are hand-written: unlike the papers these have no
# manifest row, because they are not on arXiv.
# Titles read off each PDF's own title page, not guessed from the filename:
# three of these four files are named nothing like their contents, and a wrong
# title here would be cited verbatim in generated answers.
BOOKS = {
    "MR (1).pdf": "Modern Robotics: Mechanics, Planning, and Control (Lynch & Park)",
    "Tedrake-Aug09.pdf": "Underactuated Robotics (Tedrake, MIT 6.832)",
    "bookbig.pdf": "Planning Algorithms (LaValle)",
    "1811.06711v1.pdf": "An Algorithmic Perspective on Imitation Learning (Osa et al.)",
}


def book_paths():
    """The long-form sources, in a stable order."""
    return [DATA_DIR / name for name in sorted(BOOKS) if (DATA_DIR / name).exists()]


# --- line classification ---------------------------------------------------

HYPHEN_BREAK = re.compile(r"-\n(?=[a-z])")
SENTENCE_END = re.compile(r"[.?!:][\"')\]]?$")

# '. . .' leaders mark a table-of-contents entry. TOC lines are formatted
# exactly like headings (number, title, capital), so without this they are
# indistinguishable -- a survey's TOC alone produced 367 false "sections".
DOT_LEADER = re.compile(r"\.\s*\.\s*\.")

HEADING_NUM = re.compile(r"^\d+(?:\.\d+)*\.?\s+[A-Z]")      # 3 Method / 4.1 Experiments
HEADING_ROMAN = re.compile(r"^[IVXLC]+\.\s+[A-Z]")          # IEEE style: V. CONCLUSION
# End-anchored on purpose: matches a line that IS the heading, so the sentence
# 'Results show that the policy improves.' is not mistaken for 'Results'.
HEADING_WORD = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s*)?"
    r"(?:abstract|introduction|related work|background|method|methods|methodology"
    r"|approach|experiment|experiments|experimental setup|result|results|evaluation"
    r"|discussion|conclusion|conclusions|future work|limitations"
    r"|references|bibliography|acknowledgment|acknowledgments"
    r"|acknowledgement|acknowledgements|appendix)"
    r"\s*:?$", re.I)
HEADING_MAX_LEN = 80   # real headings are short; guards against false positives


def is_heading(line):
    """Numbered, roman, named, or ALL-CAPS headings.

    The ALL-CAPS branch needs two or more words: it exists for 'RELATED WORK'
    and 'EXPERIMENTAL SETUP', but a bare acronym on its own line ('POMDP') or
    a metadata line ('DOI: 10.1561/2300000053') is not a section heading.
    Single-word named headings ('REFERENCES') come through HEADING_WORD, which
    is case-insensitive but end-anchored.
    """
    if not line or len(line) > HEADING_MAX_LEN or DOT_LEADER.search(line):
        return False
    if HEADING_WORD.match(line) or HEADING_NUM.match(line) or HEADING_ROMAN.match(line):
        return True
    letters = [c for c in line if c.isalpha()]
    if not letters or not all(c.isupper() for c in letters):
        return False
    return len(re.findall(r"[A-Za-z]{2,}", line)) >= 2


# --- cleaning --------------------------------------------------------------

def drop_toc_lines(text):
    """Remove table-of-contents entries, identified by their dot leaders."""
    return "\n".join(ln for ln in text.split("\n") if not DOT_LEADER.search(ln))


# A contents list with no dot leaders: a short heading-like line ending in a
# page number ('9.3.2 Computing the gradient w/ RTRL 70'). Papers rarely carry
# one, books always do, and left in they become bogus section headings.
# Book-only, so paper preprocessing stays exactly as it was when the published
# numbers were measured.
TOC_TRAILING_PAGE = re.compile(r"^.{0,78}?\s+\d{1,4}$")


def drop_numbered_toc(text):
    out = []
    for ln in text.split("\n"):
        s = ln.strip()
        if (s and len(s) <= HEADING_MAX_LEN and TOC_TRAILING_PAGE.match(s)
                and len(re.findall(r"[A-Za-z]{2,}", s)) >= 2):
            continue
        out.append(ln)
    return "\n".join(out)


def unwrap(text):
    """Join lines that were wrapped by PDF layout; keep the newline where a
    sentence actually ends, so '\\n' comes to mean 'sentence boundary'."""
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        # a heading always starts its own line, and always ends one
        complete = lines and (SENTENCE_END.search(lines[-1]) or is_heading(lines[-1]))
        if lines and not is_heading(line) and not complete:
            lines[-1] += " " + line
        else:
            lines.append(line)
    return "\n".join(lines)


def clean(text, book=False):
    text = unicodedata.normalize("NFKC", text)   # ligature: classiﬁer -> classifier
    # NOTE: welds every line-break hyphen. Repairs ~1130 broken words per 200
    # pages at the cost of mangling ~50 real compounds (model-based ->
    # modelbased). Measured as the better trade; revisit with a corpus
    # vocabulary only if the comparison shows misses that trace back to it.
    text = HYPHEN_BREAK.sub("", text)            # ob-\nservations -> observations
    text = drop_toc_lines(text)                  # strip table-of-contents entries
    if book:
        text = drop_numbered_toc(text)           # ...and the dot-leader-less kind
    text = unwrap(text)                          # sentence-aware line joining
    return re.sub(r"[ \t]+", " ", text).strip()  # collapse space runs


REFERENCES = re.compile(r"^(?:References|Bibliography)\b", re.I)
REFS_SEARCH_FROM = 0.5   # only look in the back half of the document


def drop_references(pages):
    """Cut everything from the References heading onward.

    Reference lists are retrieval poison: dense with paper titles and author
    names that match a query textually while containing no answers. Applied
    here in prep so all three chunking strategies get the same corpus -- if
    only the hierarchical chunker dropped them it would win the comparison on
    a cleaner corpus rather than on better boundaries.
    """
    for i in range(int(len(pages) * REFS_SEARCH_FROM), len(pages)):
        lines = pages[i].page_content.split("\n")
        for j, line in enumerate(lines):
            if is_heading(line) and REFERENCES.match(line):
                kept = pages[:i]
                if j:                                  # keep this page's content above it
                    pages[i].page_content = "\n".join(lines[:j])
                    kept = kept + [pages[i]]
                return kept
    return pages


def hard_split(s, max_chars):
    """Split an over-long segment at word boundaries.

    Shared by the chunkers: anything above the embedding model's token limit
    is silently truncated, so no strategy may emit a segment larger than this.
    """
    if len(s) <= max_chars:
        return [s]
    out, cur = [], ""
    for word in s.split(" "):
        if cur and len(cur) + 1 + len(word) > max_chars:
            out.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    if cur:
        out.append(cur)
    return out


def load_and_clean(path, drop_refs=True):
    """One Document per page, text cleaned, empty pages dropped.

    drop_refs=False for books. drop_references() cuts from the FIRST
    'References' heading in the back half onward, which is right for a paper
    with one bibliography at the end and catastrophic for a book with one per
    chapter -- it would silently discard everything after chapter N/2.
    """
    pages = PyPDFLoader(str(path)).load()
    for p in pages:
        p.page_content = clean(p.page_content, book=not drop_refs)
    # clean() first: drop_references needs headings on their own lines
    pages = [p for p in pages if p.page_content]
    return drop_references(pages) if drop_refs else pages
