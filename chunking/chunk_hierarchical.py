"""Hierarchical chunking: respect the paper's own section structure.

Unlike the other two strategies this one needs no embeddings -- it reads the
document's headings, which prep.is_heading() preserved for it.

Two things it can do that fixed and semantic cannot:
  * sections span page breaks, so a sentence split across pages stays whole
  * every chunk knows which section it came from, which is a retrieval handle
    ('answer from the Method section') and a citation improvement
"""
from langchain_core.documents import Document

from prep import hard_split, is_heading

MAX_CHARS = 1000
MIN_CHARS = 200
FRONT = "(front matter)"


def sections(pages):
    """[(heading, [(page_no, sentence), ...]), ...], spanning page boundaries."""
    out = [(FRONT, [])]
    for page in pages:
        page_no = page.metadata.get("page")
        for line in page.page_content.split("\n"):
            line = line.strip()
            if not line:
                continue
            if is_heading(line):
                out.append((line, []))
            else:
                out[-1][1].append((page_no, line))
    return [(head, body) for head, body in out if body]


def _emit(buf, meta):
    return Document(" ".join(buf), metadata=meta)


def chunk(pages, max_chars=MAX_CHARS, min_chars=MIN_CHARS):
    source = pages[0].metadata.get("source", "") if pages else ""
    docs = []

    for idx, (heading, body) in enumerate(sections(pages)):
        buf, size, start = [], 0, body[0][0]
        section_docs = []

        for page_no, sent in body:
            for piece in hard_split(sent, max_chars):
                if buf and size + len(piece) + 1 > max_chars:
                    section_docs.append(_emit(buf, dict(
                        source=source, page=start, section=heading, section_idx=idx)))
                    buf, size, start = [], 0, page_no
                buf.append(piece)
                size += len(piece) + 1
        if buf:
            section_docs.append(_emit(buf, dict(
                source=source, page=start, section=heading, section_idx=idx)))

        # fold a small tail into its sibling -- safe here, same section and file
        if len(section_docs) > 1 and len(section_docs[-1].page_content) < min_chars:
            tail = section_docs.pop()
            prev = section_docs[-1]
            if len(prev.page_content) + 1 + len(tail.page_content) <= max_chars:
                section_docs[-1] = Document(
                    prev.page_content + " " + tail.page_content, metadata=prev.metadata)
            else:
                section_docs.append(tail)

        docs.extend(section_docs)

    return docs
