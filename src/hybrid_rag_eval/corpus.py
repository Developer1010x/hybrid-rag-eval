"""Load a directory of Markdown/text documents and record their section spans.

Sections are delimited by level-2 headings (``## Heading``). Everything before the
first ``##`` (title line plus lead paragraph) is the ``intro`` section. Section spans
are character offsets into the document text; the evaluation uses them to decide
which chunks are relevant to a gold label like ``raft-consensus#leader-election``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_H1 = re.compile(r"^#\s+(.+)$", re.MULTILINE)
_H2 = re.compile(r"^##\s+(.+)$", re.MULTILINE)
SUPPORTED_SUFFIXES = (".md", ".txt")


@dataclass(frozen=True)
class Section:
    section_id: str
    heading: str
    start: int
    end: int


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    sections: tuple[Section, ...]

    def section_label(self, section_id: str) -> str:
        return f"{self.doc_id}#{section_id}"


def slugify(heading: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")


def parse_document(doc_id: str, text: str) -> Document:
    h1 = _H1.search(text)
    title = h1.group(1).strip() if h1 else doc_id
    headings = list(_H2.finditer(text))
    sections: list[Section] = []
    first_start = headings[0].start() if headings else len(text)
    if first_start > 0:
        sections.append(Section("intro", title, 0, first_start))
    for i, match in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        heading = match.group(1).strip()
        sections.append(Section(slugify(heading), heading, match.start(), end))
    return Document(doc_id=doc_id, title=title, text=text, sections=tuple(sections))


def load_corpus(directory: str | Path) -> list[Document]:
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"corpus directory not found: {root}")
    paths = sorted(p for p in root.iterdir() if p.suffix in SUPPORTED_SUFFIXES and p.is_file())
    if not paths:
        raise ValueError(f"no {SUPPORTED_SUFFIXES} files in {root}")
    return [parse_document(p.stem, p.read_text(encoding="utf-8")) for p in paths]
