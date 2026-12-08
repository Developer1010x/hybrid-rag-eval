"""Two chunking strategies.

* ``fixed``      — a sliding window of ``size`` words that advances by ``size - overlap``.
                   Ignores document structure; headings and sentences may be cut.
* ``structured`` — never crosses a ``##`` section boundary, packs whole sentences up to
                   ``size`` words, and prefixes each chunk with ``Title > Heading`` so the
                   chunk carries its context into BM25 and the embedding model.

Every chunk keeps the character span (``start``, ``end``) it came from, which is what
makes evaluation independent of the chunking strategy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from .corpus import Document

Strategy = Literal["fixed", "structured"]
_WORD = re.compile(r"\S+")
_HEADING_LINE = re.compile(r"^#{1,6}\s+.*$", re.MULTILINE)
_SENTENCE_END = re.compile(r"[.!?]\s+|\n\s*\n")


@dataclass(frozen=True)
class ChunkConfig:
    strategy: Strategy = "structured"
    size: int = 120  # target words per chunk
    overlap: int = 30  # words shared by consecutive chunks (fixed strategy only)

    def __post_init__(self) -> None:
        if self.strategy not in ("fixed", "structured"):
            raise ValueError(f"unknown chunking strategy: {self.strategy!r}")
        if self.size <= 0:
            raise ValueError("size must be positive")
        if self.strategy == "fixed" and not 0 <= self.overlap < self.size:
            raise ValueError("overlap must satisfy 0 <= overlap < size")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str  # exact slice of the source document
    start: int
    end: int
    context: str = ""  # optional header prepended at index time

    @property
    def indexed_text(self) -> str:
        return f"{self.context}\n{self.text}" if self.context else self.text


def fixed_size_chunks(doc: Document, size: int, overlap: int) -> list[Chunk]:
    words = [(m.start(), m.end()) for m in _WORD.finditer(doc.text)]
    step = size - overlap
    chunks: list[Chunk] = []
    for i in range(0, len(words), step):
        window = words[i : i + size]
        start, end = window[0][0], window[-1][1]
        chunks.append(Chunk(f"{doc.doc_id}::{len(chunks):03d}", doc.doc_id, doc.text[start:end], start, end))
        if i + size >= len(words):
            break
    return chunks


def sentence_spans(text: str, offset: int = 0) -> list[tuple[int, int]]:
    """Split ``text`` into (start, end) sentence spans, skipping heading lines.

    A boundary is a ``.``/``!``/``?`` followed by whitespace, or a blank line. Decimals
    such as ``1.3`` are not split because the dot is not followed by whitespace.
    """
    body = _HEADING_LINE.sub(lambda m: " " * len(m.group(0)), text)
    spans: list[tuple[int, int]] = []
    cursor = 0
    for match in _SENTENCE_END.finditer(body):
        _append_stripped(body, cursor, match.start() + 1, offset, spans)
        cursor = match.end()
    _append_stripped(body, cursor, len(body), offset, spans)
    return spans


def _append_stripped(body: str, start: int, end: int, offset: int, out: list) -> None:
    piece = body[start:end]
    if piece.strip():
        lead = len(piece) - len(piece.lstrip())
        trail = len(piece) - len(piece.rstrip())
        out.append((offset + start + lead, offset + end - trail))


def structured_chunks(doc: Document, size: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in doc.sections:
        context = doc.title if section.section_id == "intro" else f"{doc.title} > {section.heading}"
        spans = sentence_spans(doc.text[section.start : section.end], offset=section.start)
        group: list[tuple[int, int]] = []
        words = 0
        for span in spans:
            n = len(doc.text[span[0] : span[1]].split())
            if group and words + n > size:
                chunks.append(_make(doc, chunks, group, context))
                group, words = [], 0
            group.append(span)
            words += n
        if group:
            chunks.append(_make(doc, chunks, group, context))
    return chunks


def _make(doc: Document, chunks: list[Chunk], group: list[tuple[int, int]], context: str) -> Chunk:
    start, end = group[0][0], group[-1][1]
    return Chunk(f"{doc.doc_id}::{len(chunks):03d}", doc.doc_id, doc.text[start:end], start, end, context)


def chunk_document(doc: Document, config: ChunkConfig) -> list[Chunk]:
    if config.strategy == "fixed":
        return fixed_size_chunks(doc, config.size, config.overlap)
    return structured_chunks(doc, config.size)


def chunk_corpus(docs: list[Document], config: ChunkConfig) -> list[Chunk]:
    return [chunk for doc in docs for chunk in chunk_document(doc, config)]
