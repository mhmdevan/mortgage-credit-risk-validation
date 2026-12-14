.PHONY: sync lint test demo validate-data report-data-quality

sync:
	uv sync --locked

lint:
	uv run --locked ruff check .
	uv run --locked ruff format --check .

test:
	uv run --locked pytest

demo:
	uv run --locked credit-risk demo

validate-data:
	uv run --locked credit-risk validate-data

report-data-quality:
	uv run --locked credit-risk report-data-quality
