"""Command-line interface: ``ingest``, ``query`` and ``eval``."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .chunking import ChunkConfig
from .corpus import load_corpus
from .generate import DEFAULT_OLLAMA_MODEL, answer
from .models import DEFAULT_EMBED_MODEL, DEFAULT_RERANK_MODEL, Embedder, Reranker
from .retriever import MODES, Retriever

DEFAULT_CORPUS = "data/corpus"
DEFAULT_INDEX = ".index"


def _chunk_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--size", type=int, default=120, help="target words per chunk")
    p.add_argument("--overlap", type=int, default=30, help="word overlap (fixed strategy)")
    p.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)


def cmd_ingest(args: argparse.Namespace) -> int:
    from .store import IndexStore

    docs = load_corpus(args.corpus)
    config = ChunkConfig(args.strategy, args.size, args.overlap)
    store = IndexStore.build(docs, config, Embedder(args.embed_model))
    out = store.save(args.index)
    print(f"indexed {len(docs)} documents -> {len(store.chunks)} chunks ({config.strategy}) at {out}")
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    from .store import IndexStore

    store = IndexStore.load(args.index)
    reranker = Reranker(args.rerank_model) if args.mode == "hybrid_rerank" else None
    retriever = Retriever(store, Embedder(store.embed_model), reranker)
    hits = retriever.search(args.question, k=args.k, mode=args.mode)
    print(f"Top {len(hits)} chunks ({args.mode}):")
    for h in hits:
        preview = " ".join(h.chunk.text.split())[:110]
        print(f"  [{h.chunk.chunk_id}] {h.score:.4f}  {preview}...")
    result = answer(args.question, hits, llm=args.llm, model=args.ollama_model)
    print(f"\nAnswer ({result.method}):\n{result.text}")
    if result.invalid_citations:
        print(f"\nWARNING: cited ids not in retrieved context: {result.invalid_citations}")
    elif not result.cited:
        print("\nWARNING: answer contains no chunk citations")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from .evaluate import evaluate, load_questions, to_markdown
    from .store import IndexStore

    docs = load_corpus(args.corpus)
    questions = load_questions(args.questions, docs)
    embedder = Embedder(args.embed_model)
    reranker = Reranker(args.rerank_model)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = []
    for strategy in args.strategies:
        config = ChunkConfig(strategy, args.size, args.overlap)
        store = IndexStore.build(docs, config, embedder)
        results = evaluate(Retriever(store, embedder, reranker), questions, docs)
        results["chunk_config"] = asdict(config)
        results["embed_model"] = embedder.model_name
        results["rerank_model"] = reranker.model_name
        (out_dir / f"eval_{strategy}.json").write_text(json.dumps(results, indent=2))
        title = f"Chunking: {strategy} (size={config.size}" + (
            f", overlap={config.overlap})" if strategy == "fixed" else ")"
        )
        report.append(to_markdown(results, title))
    text = "\n".join(report)
    (out_dir / "results.md").write_text(text)
    print(text)
    print(f"wrote {out_dir}/results.md and per-strategy JSON")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hrag", description="Hybrid retrieval RAG with evaluation")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="chunk + index a corpus directory")
    p.add_argument("--corpus", default=DEFAULT_CORPUS)
    p.add_argument("--index", default=DEFAULT_INDEX)
    p.add_argument("--strategy", choices=["fixed", "structured"], default="structured")
    _chunk_args(p)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("query", help="retrieve and answer a question")
    p.add_argument("question")
    p.add_argument("--index", default=DEFAULT_INDEX)
    p.add_argument("--mode", choices=MODES, default="hybrid")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--llm", choices=["auto", "ollama", "none"], default="auto")
    p.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL)
    p.add_argument("--rerank-model", default=DEFAULT_RERANK_MODEL)
    p.set_defaults(func=cmd_query)

    p = sub.add_parser("eval", help="compare retrieval modes on the labelled question set")
    p.add_argument("--corpus", default=DEFAULT_CORPUS)
    p.add_argument("--questions", default="data/eval/questions.jsonl")
    p.add_argument(
        "--strategies", nargs="+", choices=["fixed", "structured"], default=["fixed", "structured"]
    )
    p.add_argument("--rerank-model", default=DEFAULT_RERANK_MODEL)
    p.add_argument("--out", default="results")
    _chunk_args(p)
    p.set_defaults(func=cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
