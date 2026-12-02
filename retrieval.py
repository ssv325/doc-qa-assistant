"""Load a document, split it into chunks, and find the chunks most relevant to a question.

No AI model is used here. Ranking is plain TF-IDF keyword scoring:
a chunk scores higher when it contains the question's words, and words that are
rare across the document count for more than common ones.
"""

import math
import re
from collections import Counter
from pathlib import Path

# Very common words that say nothing about the topic of a question.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "how", "i", "if", "in", "is", "it", "me", "my", "of", "on", "or", "the", "to", "we",
    "what", "when", "where", "which", "who", "will", "with", "you", "your",
}


def load_document(path):
    """Read a .txt, .md or .pdf file and return its text."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        from pypdf import PdfReader  # imported here so .txt files work without pypdf

        pages = [page.extract_text() or "" for page in PdfReader(str(path)).pages]
        return "\n\n".join(pages)
    raise ValueError(f"Unsupported file type '{suffix}'. Use .txt, .md or .pdf")


def looks_like_heading(paragraph):
    """A short line with no sentence punctuation at the end, e.g. 'Late fees'."""
    return len(paragraph) <= 60 and not paragraph.endswith((".", "!", "?", ":"))


def split_into_chunks(text, max_chars=600):
    """Split text into chunks, one per paragraph.

    A heading is attached to the paragraph that follows it ("Late fees: The late fee is ...")
    so each chunk is about one topic and carries its topic name. A paragraph longer than
    max_chars is split at sentence boundaries, and every piece keeps the heading.
    """
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text) if p.strip()]

    sections = []  # list of (heading, body)
    heading = ""
    for paragraph in paragraphs:
        if looks_like_heading(paragraph):
            if heading:  # two headings in a row: keep the earlier one as its own chunk
                sections.append(("", heading))
            heading = paragraph
        else:
            sections.append((heading, paragraph))
            heading = ""
    if heading:
        sections.append(("", heading))

    chunks = []
    for heading, body in sections:
        prefix = f"{heading}: " if heading else ""
        if len(prefix) + len(body) <= max_chars:
            chunks.append(prefix + body)
            continue
        current = ""
        for sentence in re.split(r"(?<=[.!?])\s+", body):
            if current and len(prefix) + len(current) + len(sentence) + 1 > max_chars:
                chunks.append(prefix + current)
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            chunks.append(prefix + current)
    return chunks


def stem(word):
    """Very small stemmer so 'borrowed', 'borrowing' and 'borrows' all match 'borrow'."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def tokenize(text):
    """Lowercase the text, split it into words, drop stopwords and stem the rest."""
    words = re.findall(r"\w+", text.lower())
    return [stem(w) for w in words if w not in STOPWORDS]


def rank_chunks(question, chunks, top_k=3):
    """Return up to top_k (chunk, score) pairs, best first. Chunks with score 0 are left out."""
    query_terms = set(tokenize(question))
    chunk_tokens = [Counter(tokenize(c)) for c in chunks]
    n = len(chunks)

    scored = []
    for chunk, counts in zip(chunks, chunk_tokens):
        score = 0.0
        for term in query_terms:
            if counts[term] == 0:
                continue
            docs_with_term = sum(1 for other in chunk_tokens if other[term] > 0)
            idf = math.log((n + 1) / (docs_with_term + 1)) + 1  # rarer word -> higher weight
            score += (1 + math.log(counts[term])) * idf
        if score > 0:
            scored.append((chunk, score))

    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:top_k]
