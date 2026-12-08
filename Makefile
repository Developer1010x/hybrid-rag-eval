# Model weights are cached inside the repo (gitignored) so nothing lands in ~/.cache.
export HF_HOME := $(CURDIR)/.cache/huggingface
export TOKENIZERS_PARALLELISM := false
UV ?= uv

.PHONY: setup test lint eval ingest query clean

setup:
	$(UV) sync

test:
	$(UV) run pytest -q

lint:
	$(UV) run ruff check src tests
	$(UV) run ruff format --check src tests

eval:
	$(UV) run hrag eval

ingest:
	$(UV) run hrag ingest

query:
	$(UV) run hrag query "$(Q)"

clean:
	rm -rf .index results/*.json .pytest_cache .ruff_cache
