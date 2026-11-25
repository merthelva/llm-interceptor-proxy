.PHONY: dev test lint typecheck check lock fixtures report
dev:        ; uv run uvicorn llm_interceptor_proxy.main:app --host 127.0.0.1 --port 8000 --reload
test:       ; uv run pytest -q
lint:       ; uv run ruff check . && uv run ruff format --check .
typecheck:  ; uv run pyright
check: lint typecheck test
lock:
	uv lock
	uv export --no-dev --no-hashes --no-emit-project -o requirements.txt
	uv export --no-hashes --no-emit-project -o requirements-dev.txt
fixtures:   ; uv run python scripts/make_fixtures.py
report:     ; uv run python scripts/build_report.py
