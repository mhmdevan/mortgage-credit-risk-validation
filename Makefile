.PHONY: sync lint test demo

sync:
	uv sync --locked

lint:
	uv run --locked ruff check .
	uv run --locked ruff format --check .

test:
	uv run --locked pytest

demo:
	uv run --locked credit-risk demo
