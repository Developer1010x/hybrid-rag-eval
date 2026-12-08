import pytest

from hybrid_rag_eval.chunking import ChunkConfig, chunk_document, sentence_spans
from hybrid_rag_eval.corpus import parse_document, slugify

DOC = parse_document(
    "demo",
    "# Demo Title\n\nIntro sentence one. Intro sentence two.\n\n"
    "## First Part\n\nAlpha beta gamma. Version 1.3 is fine! Is it?\n\n"
    "## Second, Part\n\nDelta epsilon. Zeta eta theta.\n",
)


def test_sections_and_slugs():
    assert [s.section_id for s in DOC.sections] == ["intro", "first-part", "second-part"]
    assert slugify("TLS 1.3 Handshake Flow") == "tls-1-3-handshake-flow"
    # Sections tile the document with no gaps.
    assert DOC.sections[0].start == 0 and DOC.sections[-1].end == len(DOC.text)
    for a, b in zip(DOC.sections, DOC.sections[1:], strict=False):
        assert a.end == b.start


def test_sentence_spans_skip_headings_and_keep_decimals():
    sec = DOC.sections[1]
    spans = sentence_spans(DOC.text[sec.start : sec.end], offset=sec.start)
    sentences = [DOC.text[s:e] for s, e in spans]
    assert sentences == ["Alpha beta gamma.", "Version 1.3 is fine!", "Is it?"]


def test_fixed_chunks_have_requested_size_and_overlap():
    text = " ".join(f"w{i}" for i in range(25))
    doc = parse_document("fx", text)
    chunks = chunk_document(doc, ChunkConfig("fixed", size=10, overlap=3))
    words = [c.text.split() for c in chunks]
    assert words[0] == [f"w{i}" for i in range(10)]
    assert words[1][:3] == words[0][-3:]  # overlap
    assert words[-1][-1] == "w24"  # tail is covered
    assert all(len(w) <= 10 for w in words)
    # Spans are faithful slices of the source.
    assert all(doc.text[c.start : c.end] == c.text for c in chunks)


def test_structured_chunks_respect_sections_and_add_context():
    chunks = chunk_document(DOC, ChunkConfig("structured", size=4))
    for c in chunks:
        assert DOC.text[c.start : c.end] == c.text
        owners = [s for s in DOC.sections if s.start <= c.start and c.end <= s.end]
        assert len(owners) == 1, "chunk crosses a section boundary"
        assert "#" not in c.text
    assert chunks[0].context == "Demo Title"
    assert any(c.context == "Demo Title > First Part" for c in chunks)
    assert chunks[0].indexed_text.startswith("Demo Title\n")


def test_structured_size_limits_packing():
    big = chunk_document(DOC, ChunkConfig("structured", size=100))
    small = chunk_document(DOC, ChunkConfig("structured", size=3))
    assert len(big) == len(DOC.sections)  # one chunk per section when everything fits
    assert len(small) > len(big)


@pytest.mark.parametrize(
    "kwargs", [{"size": 0}, {"strategy": "fixed", "size": 5, "overlap": 5}, {"strategy": "x"}]
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        ChunkConfig(**kwargs)
