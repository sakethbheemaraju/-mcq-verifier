"""Step 2: PDF -> pages -> sentences -> passages (with page number + character span)."""

import re

import pdfplumber

from core.models import Page, Passage

SENTENCES_PER_PASSAGE = 3
OVERLAP = 1          # sentences shared between neighbouring passages
MIN_PAGE_CHARS = 40  # less text than this = probably a picture or a scanned page


# Lines that are page furniture, not content: printer footers, running headers, lone page numbers.
_JUNK_LINE = re.compile(
    r"\.indd\b"                    # printer footer: "Chapter-05.indd 72 28-04-2026 15:23:48"
    r"|^\s*\d{1,4}\s*$"            # a lone page number: "74"
    r"|^\s*[\w ]+\|\s*Grade \d+\s*$",  # running header: "Exploration|Grade 9"
    re.IGNORECASE,
)


def clean_text(text: str) -> str:
    """Fix the usual PDF noise so sentences come out whole."""
    text = "\n".join(line for line in text.split("\n") if not _JUNK_LINE.search(line))
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)   # "mito-\nchondria" -> "mitochondria"
    text = text.replace("\n", " ")                  # line breaks inside a paragraph -> space
    text = re.sub(r"\s+", " ", text)                # many spaces -> one
    return text.strip()


def read_pages(pdf_path) -> list[Page]:
    """Read every page's text. pdf_path can be a file path or an uploaded file object."""
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            # dedupe_chars: bold text is often drawn twice ("CChhaapptteerr") -> keep one copy.
            # use_text_flow: follow the PDF's own reading order, so a side box is not mixed
            # line-by-line into the main column.
            raw = page.dedupe_chars().extract_text(use_text_flow=True) or ""
            pages.append(Page(number=i, text=clean_text(raw)))
    return pages


# A sentence ends with . ! or ? followed by a space and then a capital letter, digit or quote.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Return (start, end) character spans of each sentence in text."""
    spans = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        spans.append((start, match.start()))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def make_passages(pages: list[Page]) -> list[Passage]:
    """Group sentences into overlapping passages. A passage never crosses a page."""
    passages = []
    step = SENTENCES_PER_PASSAGE - OVERLAP
    for page in pages:
        if len(page.text) < MIN_PAGE_CHARS:
            continue
        sentences = split_sentences(page.text)
        for i in range(0, len(sentences), step):
            group = sentences[i : i + SENTENCES_PER_PASSAGE]
            start, end = group[0][0], group[-1][1]
            passages.append(
                Passage(
                    id=f"p{len(passages) + 1}",
                    page=page.number,
                    start=start,
                    end=end,
                    text=page.text[start:end],
                )
            )
            if i + SENTENCES_PER_PASSAGE >= len(sentences):
                break   # last group already reached the end of the page
    return passages


def ingest(pdf_path) -> tuple[list[Page], list[Passage]]:
    """One PDF -> pages + passages."""
    pages = read_pages(pdf_path)
    return pages, make_passages(pages)


def ingest_many(files: list[tuple[str, object]]) -> tuple[list[Page], list[Passage]]:
    """Several PDFs [(file name, path or file object), ...] -> ONE source to check quizzes against.
    Pages are numbered on across the files (file 1: pages 1-22, file 2: pages 23-...), so everything that works
    with page numbers keeps working; each page remembers its file and its own page number for display."""
    pages: list[Page] = []
    for name, pdf in files:
        for p in read_pages(pdf):
            pages.append(Page(number=len(pages) + 1, text=p.text, source=name if len(files) > 1 else "",
                              source_page=p.number))
    return pages, make_passages(pages)


if __name__ == "__main__":
    # Quick test:  python -m core.ingest data/samples/chapter.pdf
    import sys

    pages, passages = ingest(sys.argv[1])
    empty = [p.number for p in pages if len(p.text) < MIN_PAGE_CHARS]
    print(f"Pages: {len(pages)}   Passages: {len(passages)}   Pages with no text: {empty}")
    for p in passages[:3]:
        print(f"\n[{p.id}] page {p.page}, chars {p.start}-{p.end}\n{p.text}")
