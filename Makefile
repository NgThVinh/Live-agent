.PHONY: install dev test test-fast smoke run fmt lint clean

install:
	uv sync --all-groups --extra redis

dev:
	uv run clinical-scribe

test:
	uv run pytest -q

test-fast:
	uv run pytest -q -x --no-header

smoke:
	uv run python -m src.scripts.tail_insights --session smoke-$(shell date +%s) & \
	uv run python -m src.scripts.push_audio --session smoke-$(shell date +%s) --turns 8

run:
	uv run clinical-scribe

fmt:
	uv run ruff format .

lint:
	uv run ruff check .

clean:
	rm -rf .pytest_cache .ruff_cache __pycache__
