# Decisions log

This is the only tracking file for the project. The Status section says where work stands; the
entries below record each decision in order. Evidence lines point only to files or runs that exist.

## Status

Hardware for all measurements: Intel Core i9-13980HX (24 cores, 32 threads), 32 GB RAM,
NVIDIA RTX 4060 Laptop GPU (8 GB), Windows 11, Python 3.11.15. Date: 2026-12-16 onward.

Phases:

- [x] 1. Setup (repo, tooling, config loader, this file) -- `make lint test` passes
- [ ] 2. KB, RAG and LLM providers (text only)
- [ ] 3. State and memory
- [ ] 4. Routing and guardrails (text only)
- [ ] 5. Audio core
- [ ] 6. Client and behaviours
- [ ] 7. Latency
- [ ] 8. ASR evaluation and noise
- [ ] 9. Provider comparison, metrics and report
- [ ] 10. Load test
- [ ] 11. Docker and CI
- [ ] 12. README and final review

Next: phase 2 (KB, RAG, LLM providers).

Known problems: none yet.

Environment facts that shape the plan:

- No cloud LLM keys (OpenAI, Gemini, xAI, Anthropic) on this machine. Those providers are built and
  contract-tested with mocked HTTP only. Ollama is running locally with `qwen3:1.7b` and `qwen3.5` (9.7B).
- Docker Desktop is installed; the daemon was not running at start.
- `make` was not installed; GNU make 4.4.1 was installed with winget (`ezwinports.make`).
- Download speed from openslr.org measured at about 2 MB/s.

## Entries

### D-001 | Phase 1 | Repo layout at the repository root
- Decision: the brief's `voice-rag-agent/` tree lives directly at the root of this repo (VoxRAG).
- Options considered: a nested `voice-rag-agent/` folder.
- Reason: the repo already exists for this project; nesting adds a path level with no benefit.
- Trade-off / revisit if: the repo later hosts more than one project.

### D-002 | Phase 1 | Python 3.11 with uv, setuptools build, optional extras
- Decision: `.venv` created by uv with CPython 3.11.15; heavy libraries sit in extras (`audio`, `ml`,
  `kokoro`, `eval`, `webrtc`), so CI installs only core + `dev` and never downloads large models.
- Options considered: poetry; a single flat dependency list.
- Reason: uv was already installed and is fast; extras keep CI small (no torch in CI).
- Trade-off / revisit if: a lock file becomes necessary for reproducible deploys (`uv pip compile`).

### D-003 | Phase 1 | Configuration as YAML plus a fixed set of env overrides
- Decision: `configs/default.yaml` holds every default; `config.py` validates it with pydantic and
  applies a short, explicit table of env overrides (`ENV_OVERRIDES`). `.env` is loaded if present.
- Options considered: pydantic-settings with automatic env mapping for every field.
- Reason: an explicit table is easy to read and matches `.env.example` one to one.
- Trade-off / revisit if: many more settings need env control.

### D-004 | Phase 1 | Model ids only from env or config
- Decision: cloud model ids (`OPENAI_MODEL`, `GEMINI_MODEL`, `XAI_MODEL`, `ANTHROPIC_MODEL`) have no
  default. A provider with no key or no model id is "unavailable" and skipped in the chain.
- Reason: web searches on 2026-12-16 could not confirm current OpenAI, Gemini or xAI model ids; the
  brief forbids hardcoding unverified ids. Ollama gets a default (`qwen3:1.7b`) because its presence
  was verified locally with `GET /api/tags`.
- Trade-off / revisit if: never; this is the safe behaviour.
