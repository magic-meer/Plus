.PHONY: check test lint

check:
	bash scripts/check.sh

test:
	pytest -q

lint:
	ruff check src tests scripts
