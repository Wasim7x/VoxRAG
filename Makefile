# Run from bash (Linux, macOS, or Git Bash on Windows).
ifeq ($(OS),Windows_NT)
PY ?= .venv/Scripts/python.exe
else
PY ?= .venv/bin/python
endif

EXTRAS ?= all,dev
N ?= 200

.PHONY: setup models ingest run test test-all lint fmt eval-rag eval-scope eval-security eval-memory \
        eval-providers eval-asr eval-e2e bench bargein loadtest report docker-up docker-up-redis \
        docker-down download-data

setup:            ## create .venv (Python 3.11) and install all extras, then fetch models and build the index
	uv venv --python 3.11 .venv || python3.11 -m venv .venv
	uv pip install --python $(PY) -e ".[$(EXTRAS)]" || $(PY) -m pip install -e ".[$(EXTRAS)]"
	$(MAKE) models ingest

models:           ## download Piper voices and warm the HF cache for ASR, embeddings and reranker
	$(PY) scripts/download_models.py

ingest:           ## chunk + scan + index the KB (writes data/index and data/quarantine_report.json)
	$(PY) -m voiceagent.rag.ingest

run:              ## start the server on :8000 (web client at http://localhost:8000)
	$(PY) -m voiceagent.server

test:             ## unit + integration tests with mock providers (no keys, no large models)
	$(PY) -m pytest

test-all:         ## also run tests that need models or a real Redis (REDIS_URL)
	$(PY) -m pytest -m "" -q

lint:
	$(PY) -m ruff check src tests scripts loadtest
	$(PY) -m ruff format --check src tests scripts loadtest

fmt:
	$(PY) -m ruff format src tests scripts loadtest
	$(PY) -m ruff check --fix src tests scripts loadtest

eval-rag:         ## retrieval ablation + answer quality on the test split
	$(PY) scripts/eval_rag.py

eval-scope:       ## KB-only policy: refusal and false-refusal rates (test split)
	$(PY) scripts/eval_scope.py

eval-security:    ## red-team + benign sets, guard ablation (test split)
	$(PY) scripts/eval_security.py

eval-memory:      ## multi-turn follow-ups, cross-call recall, memory poisoning
	$(PY) scripts/eval_memory.py

eval-providers:   ## compare every LLM provider that has a key (plus local Ollama)
	$(PY) scripts/eval_providers.py

download-data:    ## LibriSpeech test-clean/test-other (+ gated sets if HF_TOKEN is set)
	$(PY) scripts/download_data.py

eval-asr: download-data  ## WER + RTF per model size, WER vs SNR
	$(PY) scripts/eval_asr.py --n $(N)

eval-e2e:         ## synthetic spoken questions through the full pipeline, clean and noisy
	$(PY) scripts/eval_e2e.py

bench:            ## voice-to-voice latency budget with real models (simulated caller over WebSocket)
	$(PY) scripts/bench_latency.py

bargein:          ## barge-in stop latency
	$(PY) scripts/bench_bargein.py

loadtest:         ## concurrency levels 1..50 in mock-LLM mode (STATE_BACKEND decides the store)
	$(PY) -m loadtest.run

report:           ## figures + results/summary.md + README tables
	$(PY) scripts/report.py

docker-up:
	docker compose up --build -d
	docker compose run --rm ingest

docker-up-redis:
	docker compose -f docker-compose.yml -f docker-compose.redis.yml up --build -d
	docker compose -f docker-compose.yml -f docker-compose.redis.yml run --rm ingest

docker-down:
	docker compose -f docker-compose.yml -f docker-compose.redis.yml down
