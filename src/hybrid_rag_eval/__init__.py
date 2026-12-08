"""Hybrid (BM25 + dense) retrieval-augmented generation with an evaluation harness."""


def main() -> int:
    from .cli import main as cli_main

    return cli_main()
