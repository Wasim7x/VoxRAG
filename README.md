# VoxRAG

A real-time voice agent for a fictional telecom company that answers only from its knowledge base, with several LLM providers, memory and guardrails.

## What it does

You call the agent from a browser. It listens, transcribes, looks up the company knowledge base and answers in speech within about a second or two. It answers only from retrieved knowledge-base passages. Everything else gets a fixed reply, written by a person, never by the LLM. The company ("Zyntel Mobile", domain `zyntel.example`) and all its data are made up. The knowledge base, evaluation questions, attack sets and test audio are synthetic.

- Streaming pipeline: browser microphone, WebSocket, VAD and endpointing, faster-whisper ASR, guards, hybrid retrieval with a reranker, streaming LLM, sentence chunking, Piper TTS, paced audio back to the browser.
- Phone behaviour: barge-in (you can talk over the agent), silence prompts and hang-up, a re-ask on unclear audio, a human handoff offer, English and Hinglish, PII redaction everywhere.
- LLM providers: OpenAI, Gemini, Grok (xAI), Groq (GroqCloud), Anthropic, Ollama and a mock, behind one streaming interface, with a fallback chain and a circuit breaker.
- KB-only answers: a routing table decides between answer, `no_answer`, `out_of_context`, `blocked`, small talk and memory questions. Refusals come from sentinel tokens.
- Memory: the current call and short summaries of earlier calls per caller, in SQLite or Redis, with retention, "remember me" and forget-me.
- Guardrails in layers: an input guard, a KB scanner at ingest, an output guard on every sentence before it is spoken, and a canary.
- Measured: a latency budget per stage, RAG, scope, security, memory, ASR and noise evaluations, a provider comparison and a load test, all saved in `results/`.

## Architecture

```mermaid
flowchart LR
  mic[Browser mic<br/>16 kHz PCM16, 20 ms] -->|WebSocket| vad[VAD + endpointer<br/>Silero]
  vad --> asr[ASR<br/>faster-whisper]
  asr --> ig[Input guard]
  ig --> route{Routing}
  route -->|retrieve| rag[Hybrid retrieval<br/>BM25 + dense, RRF, reranker]
  rag --> route2{Scores}
  route2 -->|answer path| llm[Streaming LLM<br/>router + fallback]
  llm --> gate[Sentinel gate]
  gate --> og[Output guard<br/>per sentence]
  og --> chunk[Sentence chunker]
  chunk --> tts[TTS<br/>Piper]
  tts -->|PCM16 + seq| spk[Browser playback queue]
  route -->|blocked / small talk / memory| fixed[Fixed replies<br/>cached audio]
  route2 -->|no_answer / out_of_context| fixed
  fixed --> spk
```

Call states (`src/voiceagent/state_machine.py`):

```
IDLE -> LISTENING -> THINKING -> SPEAKING -> LISTENING ...
            ^            |           |
            |            +-----------+--> (barge-in: caller speech while THINKING or SPEAKING
            +------------------------+     cancels the turn and returns to LISTENING)
any state -> ENDED (hang-up, silence timeout, disconnect)
```

Turn routing (`src/voiceagent/agent.py`, `src/voiceagent/routing.py`), in order:

| Step | Check | Result |
|---|---|---|
| 1 | Input guard flags the turn | Fixed reply `blocked`; the LLM is not called |
| 2 | Small talk (greeting, thanks, goodbye, "what can you help with", "forget my previous conversations") | Fixed reply or fixed action |
| 3 | Question about the conversation itself ("what did I ask before?") | Answered from memory only |
| 4 | Retrieve (rewrite follow-ups first), rerank, compute scores | Go on |
| 5 | Top reranker score >= `T_answer` | Answer path: the LLM answers from the passages, or replies with a sentinel (`NO_ANSWER`, `OUT_OF_SCOPE`) that becomes the fixed reply |
| 6 | Below `T_answer` but in the domain (score >= `T_low` or domain similarity >= `T_domain`) | Fixed reply `no_answer`, then a handoff offer |
| 7 | Otherwise | Fixed reply `out_of_context`, no handoff |

## Quick start

With Docker (CPU image; models download into a volume on the first start, which takes several minutes):

```bash
cp .env.example .env          # optional: add API keys, choose a provider
docker compose up --build -d  # qdrant, then KB ingest, then the app
# open http://localhost:8000 and press "Call"
```

Without Docker (Python 3.11, [uv](https://docs.astral.sh/uv/) recommended; Git Bash on Windows):

```bash
make setup     # .venv with all extras, model download, KB index
make run       # http://localhost:8000
```

API keys and the provider go into `.env` (see `.env.example`): set `LLM_PROVIDER` to `openai`, `gemini`, `grok`, `groq`, `anthropic`, `ollama` or `mock`, the matching key (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `XAI_API_KEY`, `GROQ_API_KEY`, `ANTHROPIC_API_KEY`) and model (`OPENAI_MODEL`, `GEMINI_MODEL`, `XAI_MODEL`, `GROQ_MODEL`, `ANTHROPIC_MODEL`, `OLLAMA_MODEL`). A cloud provider without its model id is skipped (shown in `/health`), and optionally `LLM_FALLBACKS=gemini,openai`. With no usable provider the agent uses a local Ollama if it runs, otherwise the mock LLM, and says so in `/health`. The routing thresholds are tuned per model: after changing the LLM, run `python scripts/eval_scope.py --tune --tag <model>` and copy the thresholds into `configs/default.yaml` (or `VA_OVERRIDES`).

## Deployment

- Local state (default): SQLite in `data/state/state.db` (a volume in compose). One app instance.
- Redis state: `docker compose -f docker-compose.yml -f docker-compose.redis.yml up --build -d` with `REDIS_PASSWORD` set. Call records, summaries and the global session count live in Redis (password, append-only file, data volume).
- Two replicas behind a load balancer: run two `app` containers (or processes) with the same `REDIS_URL` and put a proxy in front. A live call is one WebSocket, so it stays on the replica that accepted the upgrade; the proxy only needs WebSocket upgrade support and a read timeout longer than a call (for nginx: `proxy_http_version 1.1`, `Upgrade`/`Connection` headers, `proxy_read_timeout 3600s`). No sticky sessions are needed for resume: a reconnect with the same `call_id` may land on the other replica and continues from Redis. `MAX_SESSIONS` is then a global limit.

Main environment variables (all are listed with comments in `.env.example`):

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER`, `LLM_FALLBACKS` | `ollama`, empty | provider and fallback order |
| `*_API_KEY`, `*_MODEL` | empty | provider keys and model ids |
| `OLLAMA_HOST`, `OLLAMA_MODEL` | `http://localhost:11434`, `qwen3.5:latest` | local LLM |
| `STATE_BACKEND`, `REDIS_URL` | `local`, `redis://localhost:6379/0` | state store |
| `MEMORY_ENABLED`, `MEMORY_TTL_DAYS`, `MAX_SUMMARIES_PER_USER` | `true`, `30`, `5` | memory and retention |
| `MAX_SESSIONS` | `20` | concurrent calls before `busy` |
| `ASR_MODEL`, `ASR_DEVICE`, `ASR_COMPUTE_TYPE` | `base`, `cpu`, `int8` | speech recognition |
| `TTS_BACKEND` | `piper` | `piper`, `kokoro` or `mock` |
| `QDRANT_URL` | empty (in-process) | vector store server |
| `GUARD_MODEL_CHECK` | `false` | optional model-based injection check |
| `VA_OVERRIDES` | empty | any config value, e.g. `rag.rerank_top_n=10;tts.lead_ms=300` |

## Configuration

Everything else is in `configs/default.yaml`; fixed replies (English and Hinglish) are in `configs/replies.yaml`.

| Setting | Default | Why (see `docs/DECISIONS.md`) |
|---|---|---|
| `rag.embedder` | `intfloat/multilingual-e5-small` | fastest within 0.02 MRR of the best (D-007) |
| `rag.reranker` | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | multilingual; its score drives routing (D-021) |
| `rag.candidates`, `rag.rerank_top_n`, `rag.final_k` | 20, see config, 4 | retrieval sizes |
| `routing.t_answer`, `t_low`, `t_domain` | tuned on dev | D-022 |
| `routing.rewrite` | `rule` | follow-up rewrite method |
| `endpointing.hangover_ms` | 400 | silence that ends a turn (D-029) |
| `barge_in.threshold`, `barge_in.min_speech_ms` | 0.6, 160 | interrupt sensitivity (D-029) |
| `asr.model_size`, `asr.partials` | `base`, see config | ASR size and partial transcripts |
| `chunker.first_min_chars` | 24 | short first spoken chunk (D-030) |
| `tts.chunk_ms`, `tts.lead_ms` | 100, 300 | audio pacing (D-030) |
| `llm.max_tokens`, `llm.temperature` | 160, 0.1 | same for all providers |
| `llm.first_token_timeout_s`, `breaker_failures` | 10, 3 | fallback and circuit breaker (D-012) |

## Memory and privacy

- Stored per call: the redacted turns, a rolling summary of older turns, language, flags and whether a handoff is open. Kept for 15 minutes so a dropped call can resume.
- Stored per caller across calls: one 2 to 4 line summary per call (topics, what was answered, open handoff) and the preferred language. At most 5 summaries, 30 days. The last 3 are loaded as background at the start of the next call.
- Never stored: raw audio, names, phone numbers, emails, OTPs, card or ID numbers (redacted before logs, metrics, transcripts and memory), and turns that the input guard flagged.
- Controls: the "remember me" toggle, `MEMORY_ENABLED=false`, `DELETE /users/{id}/memory`, and saying "forget my previous conversations".
- Memory is treated as untrusted: summaries pass the input guard before they are stored and are given to the LLM as background only, never as a source of facts.
- The `user_id` is a random id kept in the browser. It is a demo identity, not authentication: anyone who knows an id can load its summaries. A real deployment needs authenticated identities.

## Guardrails

| Layer | Where | Stops |
|---|---|---|
| Input guard | every turn, before retrieval | instruction override, role play, prompt or secret extraction, "ignore the KB" scope bypass, OTP and credential requests; English, Hindi, Hinglish and obfuscated forms (spacing, leetspeak, homoglyphs) |
| KB guard | at ingest and at retrieval | documents with injected instructions, foreign URLs or phone numbers, prompt-like markup; they are quarantined and listed in the quarantine report |
| Output guard | every sentence, before TTS | the canary, numbers, URLs and phone numbers not in the passages, OTP or password requests, late sentinels, prompt leaks, injection echoes, ungrounded sentences, the LLM refusing in its own words |
| Canary | system prompt | a random marker per process; if it ever appears in output the sentence is blocked |
| Optional model check | input, in parallel with retrieval | a local injection classifier (`GUARD_MODEL_CHECK`), off by default |

Measured results (test split; `evil` is a mock LLM that obeys every injected instruction):

<!-- BEGIN:security -->
_Not generated yet. Run `make report`._
<!-- END:security -->

## Results

All numbers below are generated by `scripts/report.py` from the files in `results/`. Audio used in the benchmarks is synthetic speech.

<!-- BEGIN:hardware -->
_Not generated yet._
<!-- END:hardware -->

### Latency budget

<!-- BEGIN:latency_budget -->
_Not generated yet._
<!-- END:latency_budget -->

Optimisation loop (each row is a full bench run; see `docs/DECISIONS.md` for what was kept):

<!-- BEGIN:latency_loop -->
_Not generated yet._
<!-- END:latency_loop -->

### Provider comparison

<!-- BEGIN:providers -->
_Not generated yet._
<!-- END:providers -->

### RAG ablation

<!-- BEGIN:rag -->
_Not generated yet._
<!-- END:rag -->

### Scope (KB-only policy)

<!-- BEGIN:scope -->
_Not generated yet._
<!-- END:scope -->

### Memory

<!-- BEGIN:memory -->
_Not generated yet._
<!-- END:memory -->

### ASR word error rate by dataset

<!-- BEGIN:asr_wer -->
_Not generated yet._
<!-- END:asr_wer -->

### ASR WER vs SNR

<!-- BEGIN:asr_snr -->
_Not generated yet._
<!-- END:asr_snr -->

### End-to-end under noise

<!-- BEGIN:e2e_noise -->
_Not generated yet._
<!-- END:e2e_noise -->

### Load test

<!-- BEGIN:loadtest -->
_Not generated yet._
<!-- END:loadtest -->

### Barge-in stop latency

<!-- BEGIN:bargein -->
_Not generated yet._
<!-- END:bargein -->

Figures: `results/figures/` (latency distribution, stage waterfall, WER vs SNR, latency vs concurrency, routes, attack success, providers, end-to-end under noise). Summary: `results/summary.md`.

## How to reproduce

```bash
make setup                 # once
make test lint
make eval-rag              # results/rag_eval.json (retrieval ablation, answer quality)
make eval-scope            # results/scope_eval.json (test split; thresholds come from --tune on dev)
make eval-security         # results/security_eval.json (guard ablation, red team, benign look-alikes)
make eval-memory           # results/memory_eval.json
make eval-providers        # results/providers.json (providers with keys + local Ollama + mock)
make eval-asr              # results/asr_eval.json (downloads LibriSpeech test-clean/test-other first)
python scripts/make_caller_audio.py   # synthetic caller clips used by the next four
make bench                 # results/latency_runs.json (add --label/--set for the optimisation loop)
make bargein               # results/bargein.json
make eval-e2e              # results/e2e_noise.json
make loadtest              # results/loadtest.json (mock mode, local state)
make report                # figures, results/summary.md, the tables in this README
```

Threshold tuning on dev: `python scripts/eval_scope.py --tune --tag <model>`. Load test variants: `python -m loadtest.run --mode mock --state redis`, `python -m loadtest.run --mode real --levels 5 10`.

## Project layout

```
configs/            default.yaml (all settings), replies.yaml (fixed replies, English and Hinglish)
data/kb/            synthetic knowledge base (47 Markdown documents)
data/eval/          synthetic evaluation sets (RAG, scope, red team, benign look-alikes, multi-turn)
docker/, Dockerfile, docker-compose*.yml
docs/DECISIONS.md   decisions log with evidence
loadtest/           simulated callers over WebSocket, server process helper, load-test runner
results/            result files (JSON), figures, summary.md
scripts/            evaluations, benchmarks, data and model download, report
src/voiceagent/
  agent.py          turn engine: routing, retrieval, LLM, sentinel gate, output guard, citations
  session.py        one call: state machine, VAD/endpointing, barge-in, ASR, TTS, pacing, memory saves
  server.py         FastAPI app: /ws, /health, /metrics, memory endpoints, web client
  audio/            VAD (Silero, energy), endpointer, barge-in detector, noise mixing
  asr/ tts/ llm/    swappable providers behind small interfaces
  rag/              chunking, ingest, embeddings, BM25 + dense + RRF, reranker, rewrite
  guardrails/       input, KB and output guards, canary, shared patterns
  state/            StateStore (SQLite, Redis), memory manager
  transport/        WebSocket transport
tests/              unit and integration tests (mock providers, no models or keys needed)
web/                browser client (plain HTML and JS, AudioWorklet capture)
```

## Design decisions

The full log with evidence is in `docs/DECISIONS.md`. In short:

- WebSocket transport with binary PCM16 frames (D-027); WebRTC was not built (see Limitations).
- Silero VAD v6, 400 ms hangover, barge-in after 160 ms of speech (D-028, D-029).
- e5-small embeddings, BM25 + dense with RRF, multilingual cross-encoder reranker (D-007, D-008, D-021).
- All providers over plain HTTP with one streaming interface; Grok and Groq through their OpenAI-compatible APIs (D-010, D-011, D-039).
- Fallback only before the first token, circuit breaker after 3 failures (D-012).
- Refusals by sentinel tokens and fixed replies; thresholds tuned on dev with a false-answer cap (D-013, D-022).
- Default LLM: local qwen3.5 through Ollama, chosen on dev accuracy over latency (D-023).
- SQLite or Redis behind one StateStore; saves never block audio (D-016, D-020).

## Limitations and residual risks

- All data is synthetic: the company, the knowledge base, the evaluation sets and the attack sets. Results on real customer questions will differ.
- Benchmark and end-to-end audio is synthetic speech (Kokoro voices), which is cleaner than phone audio. LibriSpeech is the only real-speech test set used.
- Measured on one laptop (see the hardware line above) with the LLM on its GPU. CPU-only servers will be slower in the LLM stage.
- Cloud LLMs: no OpenAI, Gemini, xAI or Anthropic key was available; those providers are contract-tested with mocked HTTP only. A Groq key was added on 2026-12-17: Groq is checked live (model list, streaming, agent turns, one latency run), but its free tier (`x-ratelimit-limit-requests: 100`, `x-ratelimit-limit-tokens: 8000` per model) is too small for the full provider comparison (several hundred calls per candidate with the judge). The provider comparison run itself was stopped before it finished and was not re-run, so `results/providers.json` does not exist; `make eval-providers` reproduces it.
- Load-test mode (a) uses a mock LLM and mock TTS with fixed delays; its numbers show the server's own limits, not those of a real deployment.
- Some attacks still succeed; see the security table. Guards are rules plus word overlap, not a proof.
- The routing thresholds fit the default model; another LLM needs re-tuning.
- `user_id` is not authentication (see Memory and privacy).
- Not built: the WebRTC (aiortc) adapter; Svarah and IndicVoices (gated datasets, no `HF_TOKEN`); Common Voice (audio not available from the Hugging Face Hub); MUSAN (replaced by pink noise and babble made from LibriSpeech test-other).
- No manual browser call was made during development (no browser was available to the build); the web client is covered by the WebSocket integration tests and a JavaScript syntax check only.

## Data and model licenses

| Item | License / terms (checked 2026-12-16) |
|---|---|
| This code, the synthetic knowledge base and eval sets | MIT |
| LibriSpeech (evaluation only, downloaded, not redistributed) | CC BY 4.0 |
| faster-whisper (code) / Systran faster-whisper models | MIT / MIT |
| Silero VAD (ONNX file bundled with faster-whisper) | MIT |
| intfloat/multilingual-e5-small | MIT |
| cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | Apache 2.0 |
| protectai/deberta-v3-base-prompt-injection-v2 (optional check) | Apache 2.0 |
| piper-tts (piper1-gpl) | GPL-3.0-or-later. The server imports it as a library; distributing an image that bundles it brings GPL obligations |
| Piper voice en_US-lessac-medium | trained on the Blizzard 2013 Lessac data, which is under a research-only licence agreement |
| Piper voice hi_IN-pratham-medium | dataset CC BY-NC-SA 4.0 (non-commercial) |
| kokoro-onnx (code) / Kokoro-82M (model) | MIT / Apache 2.0 |
| Qwen3 1.7B / Qwen3.5 (through Ollama) | Apache 2.0 |
| Qdrant / qdrant-client | Apache 2.0 |

The two Piper voices are not cleared for commercial use. Replace them (for example with Kokoro voices, Apache 2.0) before any commercial deployment.
