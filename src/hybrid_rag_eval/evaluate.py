"""Retrieval evaluation: compare the four retrieval modes on a labelled question set.

Gold labels are ``doc_id#section_id``. A chunk counts as relevant to a label when it
overlaps that section by at least ``MIN_OVERLAP`` characters (or covers the whole
section if it is shorter). This makes the same labels usable for any chunking strategy.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from .chunking import Chunk
from .corpus import Document
from .metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from .retriever import MODES, Mode, Retriever

MIN_OVERLAP = 100
RECALL_KS = (1, 3, 5)
RANK_K = 10


@dataclass(frozen=True)
class Question:
    qid: str
    question: str
    gold: frozenset[str]
    style: str


def load_questions(path: str | Path, docs: list[Document]) -> list[Question]:
    valid = {d.section_label(s.section_id) for d in docs for s in d.sections}
    questions = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        unknown = set(row["gold"]) - valid
        if unknown:
            raise ValueError(f"{path}:{line_no}: unknown gold labels {sorted(unknown)}")
        questions.append(Question(row["id"], row["question"], frozenset(row["gold"]), row.get("style", "")))
    return questions


def chunk_labels(chunk: Chunk, doc: Document, min_overlap: int = MIN_OVERLAP) -> set[str]:
    labels = set()
    for s in doc.sections:
        overlap = min(chunk.end, s.end) - max(chunk.start, s.start)
        if overlap >= min(min_overlap, s.end - s.start):
            labels.add(doc.section_label(s.section_id))
    return labels


def evaluate(
    retriever: Retriever,
    questions: list[Question],
    docs: list[Document],
    modes: tuple[Mode, ...] = MODES,
) -> dict:
    docs_by_id = {d.doc_id: d for d in docs}
    labels = {c.chunk_id: chunk_labels(c, docs_by_id[c.doc_id]) for c in retriever.store.chunks}
    retriever.search("warm up", k=1, mode="dense")  # exclude model load from timings
    k = max(max(RECALL_KS), RANK_K)
    results: dict = {"n_questions": len(questions), "n_chunks": len(labels), "modes": {}}
    for mode in modes:
        per_q = []
        for q in questions:
            t0 = time.perf_counter()
            hits = retriever.search(q.question, k=k, mode=mode)
            ms = (time.perf_counter() - t0) * 1000
            hit_labels = [labels[h.chunk.chunk_id] & q.gold for h in hits]
            rels = [bool(h) for h in hit_labels]
            n_rel = sum(1 for ls in labels.values() if ls & q.gold)
            row = {f"recall@{kk}": recall_at_k(hit_labels, set(q.gold), kk) for kk in RECALL_KS}
            row[f"mrr@{RANK_K}"] = reciprocal_rank(rels, RANK_K)
            row[f"ndcg@{RANK_K}"] = ndcg_at_k(rels, n_rel, RANK_K)
            row["ms"] = ms
            per_q.append({"id": q.qid, "style": q.style, **row, "top": [h.chunk.chunk_id for h in hits[:3]]})
        metric_names = [m for m in per_q[0] if m not in ("id", "style", "top")]
        summary = {m: statistics.fmean(r[m] for r in per_q) for m in metric_names}
        summary["ms_p50"] = statistics.median(r["ms"] for r in per_q)
        by_style = {}
        for style in sorted({r["style"] for r in per_q}):
            rows = [r for r in per_q if r["style"] == style]
            by_style[style] = {
                "n": len(rows),
                f"mrr@{RANK_K}": statistics.fmean(r[f"mrr@{RANK_K}"] for r in rows),
                "recall@5": statistics.fmean(r["recall@5"] for r in rows),
            }
        results["modes"][mode] = {"summary": summary, "by_style": by_style, "per_question": per_q}
    return results


def to_markdown(results: dict, title: str) -> str:
    cols = [f"recall@{k}" for k in RECALL_KS] + [f"mrr@{RANK_K}", f"ndcg@{RANK_K}"]
    lines = [
        f"### {title}",
        "",
        f"{results['n_questions']} questions, {results['n_chunks']} chunks.",
        "",
        "| mode | " + " | ".join(cols) + " | p50 ms/query |",
        "|---" * (len(cols) + 2) + "|",
    ]
    for mode, r in results["modes"].items():
        s = r["summary"]
        lines.append(f"| {mode} | " + " | ".join(f"{s[c]:.3f}" for c in cols) + f" | {s['ms_p50']:.1f} |")
    styles = sorted(next(iter(results["modes"].values()))["by_style"])
    lines += ["", "| mode | " + " | ".join(f"MRR@{RANK_K} {s}" for s in styles) + " |"]
    lines.append("|---" * (len(styles) + 1) + "|")
    for mode, r in results["modes"].items():
        cells = [f"{r['by_style'][s][f'mrr@{RANK_K}']:.3f} (n={r['by_style'][s]['n']})" for s in styles]
        lines.append(f"| {mode} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
