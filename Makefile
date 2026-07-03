NODE_BIN ?= $(HOME)/code/node-v22.13.1-linux-x64/bin
PYTHON ?= $(HOME)/.pyenv/shims/python
export PATH := $(HOME)/.pyenv/bin:$(HOME)/.pyenv/shims:$(NODE_BIN):$(PATH)

install:
	cd apps/api && $(PYTHON) -m pip install -e ".[dev]"
	cd apps/web && npm install

test:
	$(MAKE) test-api
	$(MAKE) test-web

test-api:
	cd apps/api && pytest

test-web:
	cd apps/web && npm test -- --run

lint:
	cd apps/api && ruff check src tests || true
	cd apps/web && npm run lint || true

demo-data:
	cd apps/api && $(PYTHON) ../../scripts/generate_demo_data.py

reset-db:
	cd apps/api && $(PYTHON) ../../scripts/reset_demo_db.py

run-api:
	cd apps/api && uvicorn src.main:app --reload --host 0.0.0.0 --port 8000

run-web:
	cd apps/web && npm run dev -- --hostname 0.0.0.0

check:
	$(MAKE) test
	$(MAKE) lint
