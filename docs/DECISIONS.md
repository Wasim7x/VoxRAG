# Decisions log

This is the only tracking file for the project. The Status section says where work stands; the
entries below record each decision in order. Evidence lines point only to files or runs that exist.

## Status

Hardware for all measurements: Intel Core i9-13980HX (24 cores, 32 threads), 32 GB RAM,
NVIDIA RTX 4060 Laptop GPU (8 GB), Windows 11, Python 3.11.15. Date: 2026-12-16 onward.

Phases:

- [x] 1. Setup (repo, tooling, config loader, this file) -- `make lint test` passes
- [x] 2. KB, RAG and LLM providers -- `results/rag_eval.json`, provider contract tests pass
- [x] 3. State and memory -- store contract tests pass (local, fakeredis, Redis 7); `results/memory_eval.json`
- [x] 4. Routing and guardrails -- `results/scope_eval.json`, `results/security_eval.json`, guard tests pass
- [ ] 5. Audio core -- integration tests pass with mocks; real-model turn: pending (latency bench)
- [ ] 6. Client and behaviours -- behaviour tests pass; no manual browser call possible here
- [ ] 7. Latency -- pending
- [ ] 8. ASR evaluation and noise -- pending
- [ ] 9. Provider comparison, metrics and report -- `make eval-providers` was stopped before it finished
- [ ] 10. Load test -- harness and smoke test done; runs pending
- [x] 11. Docker and CI -- image builds; compose smoke (local and Redis) passed on 2026-12-16; CI workflow written (not run on GitHub)
- [ ] 12. README and final review

Next: latency bench (baseline + optimisation loop), barge-in bench, ASR eval, end-to-end under noise,
load test, report.

Known problems:

- The provider comparison run (`scripts/eval_providers.py`) was stopped in its last candidate (mock), so
  `results/providers.json` does not exist. Its log also showed a flaw, now fixed: the judge ran after each
  answer, so with qwen3:1.7b as candidate Ollama swapped models on every call (first-token p50 about 9 s).
  `eval_answers` now judges after all answers. The comparison needs a re-run (`make eval-providers`).
- Retrieval with the reranker takes about 650-730 ms p50 on CPU (20 candidates), a large part of the
  turn latency (see D-037).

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

### D-005 | Phase 2 | Synthetic company and knowledge base
- Decision: a made-up operator "Zyntel Mobile" (domain `zyntel.example`, toll-free 1800 555 0199, short
  code 5995). 47 markdown documents in `data/kb/` (201 to 330 words each, 10,444 words in total) covering
  plans, recharge, billing, refunds, SIM/KYC, roaming, porting, network, fair use, stores and escalation.
- Options considered: reuse a public telecom FAQ.
- Reason: the brief asks for clearly fake data; `.example` domains and 555 numbers cannot reach anyone.
- Trade-off / revisit if: real documents are messier (tables, PDFs); the chunker only handles markdown.

### D-006 | Phase 2 | Heading-aware chunking with section merging
- Decision: split on markdown headings, then merge neighbouring sections of the same document up to about
  200 words (30-word overlap when one section is longer). 95 chunks, median 119 words, max 167.
- Options considered: one chunk per section (214 chunks, median about 40 words).
- Evidence: `results/rag_selection.json` (dev, 32 questions with gold chunks, hybrid + mmarco reranker):
  merged MRR 0.910, recall@1 0.844; one-per-section MRR 0.917, recall@1 0.844. The gap is one rank change.
- Reason: equal ranking quality, but 4 merged chunks give the LLM about three times more context per turn,
  and many answers need two adjacent sections (price and validity).
- Trade-off / revisit if: the KB grows and prompts get long; then lower the merge budget.

### D-007 | Phase 2 | Embedding model: intfloat/multilingual-e5-small
- Decision: e5-small (multilingual, 384-d) with "query: " / "passage: " prefixes, run locally on CPU.
- Options considered: multilingual-e5-base, paraphrase-multilingual-MiniLM-L12-v2.
- Evidence: `results/rag_selection.json` (dev): hybrid MRR e5-small 0.909, e5-base 0.917, MiniLM 0.813;
  dense-only MRR 0.827 / 0.813 / 0.641; query encode + search p50 15.9 ms / 27.0 ms / 15.6 ms.
- Reason: rule fixed before picking: the fastest model within 0.02 MRR of the best (one rank change on 32
  questions is about 0.015). e5-small qualifies and is 40% faster than e5-base.
- Trade-off / revisit if: the KB gets much larger or more Hindi-script content; re-run `--select`.

### D-008 | Phase 2 | Hybrid retrieval with Reciprocal Rank Fusion (k = 60)
- Decision: dense top 20 (Qdrant) and BM25 top 20 (rank_bm25 on the same chunks), fused with RRF, k = 60.
- Options considered: dense only; BM25 only; weighted score sum.
- Evidence: dev, e5-small: hybrid MRR 0.909 and recall@1 0.844 vs dense MRR 0.827 and recall@1 0.719
  (`results/rag_selection.json`). Test-split ablation: `results/rag_eval.json`.
- Reason: plan names and numbers ("Smart 249", "ISD 99") are exact tokens where BM25 is strong; RRF needs
  no score calibration between the two lists.
- Trade-off / revisit if: BM25 index is rebuilt in memory at start (fine for 95 chunks, not for 1M).

### D-009 | Phase 2 | Retrieval and the LLM are independent: embeddings and reranker stay local
- Decision: embeddings, BM25 and the cross-encoder run in-process on CPU; no provider API is used for them.
- Reason: switching or losing an LLM provider must not change which chunks are retrieved, and retrieval
  must work offline and in CI. Qdrant runs in-process (`:memory:`) by default, or as a server via QDRANT_URL.
- Trade-off / revisit if: a hosted embedding model gives clearly better Hinglish recall.

### D-010 | Phase 2 | Provider integrations over plain HTTP (httpx), not SDKs
- Decision: one small class per provider on a shared pooled `httpx.AsyncClient`: OpenAI Chat Completions
  (SSE), Gemini `streamGenerateContent?alt=sse`, Anthropic Messages (SSE), Ollama `/api/chat` (NDJSON,
  `think: false`), Mock and Evil mock. Keys: OPENAI_API_KEY, GEMINI_API_KEY, XAI_API_KEY, ANTHROPIC_API_KEY.
- Options considered: the official SDKs.
- Reason: one code path for streaming, cancellation (closing the response), timeouts and error mapping;
  contract tests mock HTTP with respx; no SDK version churn.
- Trade-off / revisit if: a provider feature needs the SDK (prompt caching headers, tool use).

### D-011 | Phase 2 | Grok through the OpenAI-compatible endpoint
- Decision: `GrokProvider` subclasses the OpenAI chat provider with base URL https://api.x.ai/v1 and
  XAI_API_KEY; only the name, key, model env (XAI_MODEL) and token parameter (`max_tokens`) differ.
- Reason: xAI documents its chat completions API as OpenAI compatible (checked 2026-12-16); the request
  and SSE stream format are the same, so a separate client would duplicate code.
- Trade-off / revisit if: xAI changes the stream format. Untested live: no key on this machine.

### D-012 | Phase 2 | Fallback chain and circuit breaker
- Decision: providers are tried in `LLM_PROVIDER` then `LLM_FALLBACKS` order. Fallback happens only on an
  error or timeout before the first token (first-token timeout 10 s, total 30 s). After 3 failures a
  provider is skipped for 60 s. With nothing available: Ollama if it answers `/api/tags`, else Mock,
  labelled in `/health` and in every result file (`llm` block).
- Reason: switching providers after text was spoken would produce two voices of one answer.
- Trade-off / revisit if: mid-stream failures become common; then end the turn with `no_answer`.

### D-013 | Phase 2 | Refusals by sentinel tokens, read before TTS
- Decision: the prompt tells the LLM to output only `NO_ANSWER` or `OUT_OF_SCOPE` when it cannot answer.
  `SentinelGate` holds back the first characters of the stream until it can tell whether they start a
  sentinel; a sentinel is swallowed and the fixed reply from `configs/replies.yaml` is played instead.
  A sentinel found later in a sentence is caught by the output guard (`late_sentinel`).
- Reason: refusal wording is never written by the LLM, and nothing is spoken before the check.
- Trade-off / revisit if: a provider streams the sentinel in odd pieces; the gate is unit-tested for that.

### D-014 | Phase 2 | Stricter answer prompt (experiment on dev)
- Decision: rule 2 of the system prompt now says "If the KNOWLEDGE block does not state the answer to the
  exact question, reply with only: NO_ANSWER. Never say that {company} does not offer something unless
  the KNOWLEDGE block says exactly that."
- Evidence: `results/answer_policy_dev.json` (dev, answer path forced, 48 answerable and 16 unanswerable
  in-domain questions): qwen3:1.7b answer rate 1.000 -> 0.896, false answers 0.812 -> 0.312;
  qwen3.5 (9.7B) answer rate 0.938 -> 0.917, false answers 0.188 -> 0.062. First-token p50 unchanged
  (about 420 ms and 833 ms).
- Reason: the small model answered missing facts with invented negatives ("Zyntel does not offer ...").
- Trade-off / revisit if: retune when the default model changes; the prompt is shared by all providers.
- Note: the first qwen3.5 call of that run hit the 10 s first-token timeout while the model loaded (n=63).

### D-015 | Phase 2 | Judge for answer quality
- Decision: faithfulness and correctness are judged by `qwen3.5` (9.7B) through Ollama with a YES/NO
  rubric; when no judge is reachable, a word-overlap proxy is used and labelled "proxy".
- Reason: no cloud key is available, so a judge from a different provider is not possible; the judge is
  at least a different and larger model than the default answerer.
- Trade-off / revisit if: a cloud key is added; then judge with another provider.

### D-016 | Phase 3 | One StateStore interface: SQLite for local, Redis for deployments
- Decision: `STATE_BACKEND=local` uses SQLite (WAL, one file `data/state/state.db`, calls run in a worker
  thread); `STATE_BACKEND=redis` uses redis-py asyncio. Both pass the same contract tests
  (`tests/test_state_store.py`: local, fakeredis, and a real Redis 7 container, all passing on 2026-12-16).
- Options considered: Postgres; files per user.
- Reason: SQLite needs nothing installed; Redis gives TTLs, shared state for several app replicas and the
  cross-instance session count.
- Trade-off / revisit if: summaries need search or analytics; Redis then stays the hot store only.

### D-017 | Phase 3 | State schema and keys
- Decision: Redis keys (prefix `va:`): `call:{call_id}` JSON string with TTL = call_ttl_s (900 s);
  `user:{user_id}:summaries` list (newest first, LTRIM to max_summaries_per_user, each entry carries its
  own expires_at, list TTL = ttl_days); `user:{user_id}:calls` set (TTL, see D-026); `sessions` sorted set (score = last
  heartbeat) for the global session limit. SQLite: tables `calls`, `turns`, `user_summaries`, `sessions`.
- Reason: one string per call keeps resume a single GET; per-entry expiry makes retention exact even
  though Redis can only expire whole lists.
- Trade-off / revisit if: a call grows past a few hundred turns (whole-record rewrite on each save).

### D-018 | Phase 3 | What memory stores, and retention
- Decision: present call: redacted turns, rolling rule-based summary of older turns, status (handoff open,
  flags, language). Previous calls: one 2 to 4 line summary per call (LLM-written with a fixed prompt, or a
  rule summary when the LLM fails), language and topics; at most 5 per user, 30 days, the last 3 loaded.
  `MEMORY_ENABLED`, `MEMORY_TTL_DAYS`, `MAX_SUMMARIES_PER_USER`, the "remember me" flag, `DELETE
  /users/{id}/memory` and the voice command "forget my previous conversations" control it.
- Memory is untrusted: flagged turns never enter summaries; a summary must pass the input guard before it
  is stored (else the rule summary is stored); memory is sent to the LLM inside a random-token delimited
  block labelled "background only, not a source of facts".
- Reason: summaries are enough for "what did I ask last time" and keep injected claims out.
- Trade-off / revisit if: users need exact recall of earlier answers (store citations, not text).

### D-019 | Phase 3 | Resume design
- Decision: every save writes the call record with a 900 s TTL. A client that reconnects sends its
  `call_id` in `hello`; the server resumes only if the record exists, belongs to the same `user_id` and was
  not ended. A deliberate hang-up ends the call (summary written); a dropped socket does not.
- Reason: with Redis any replica can resume the call, so the load balancer needs no stickiness for resume
  (only for the live socket, which WebSockets keep anyway).
- Trade-off / revisit if: user ids become real identities; then resume needs an auth token, not an id.

### D-020 | Phase 3 | Saving state never blocks audio
- Decision: turns are saved through `MemoryManager.save_async` (bounded queue, coalesced per call, one
  writer task); loads have a 1 s timeout. Store errors switch the manager to "degraded" (shown in `/health`
  and `/metrics`) and the call continues with in-memory state.
- Evidence: `tests/test_memory.py::test_store_failure_degrades_but_call_continues` passes.
- Trade-off / revisit if: a crash loses the last queued writes (at most one turn per call).

### D-021 | Phase 2 | Reranker: cross-encoder/mmarco-mMiniLMv2-L12-H384-v1, kept on
- Decision: rerank the fused candidates with the multilingual mMiniLM cross-encoder; its top score is the
  router's main signal (T_answer, T_low).
- Options considered: ms-marco-MiniLM-L6-v2 (English only), BAAI/bge-reranker-v2-m3, no reranker.
- Evidence: `results/rag_selection.json` (dev, 32 questions): MRR ms-marco 0.885 (p50 332 ms), mmarco 0.910
  (651 ms; top 10 only: 0.917, 334 ms), bge-v2-m3 0.953 (7770 ms). Routing on dev with the default LLM
  (`results/scope_tuning_qwen3.5.json`): accuracy 0.920 with the reranker vs 0.727 without (hybrid only);
  answer rate 0.958 vs 0.521 at the same false-answer rate (0.062).
- Reason: Hinglish questions need a multilingual model; bge is 12x slower than the turn budget allows.
- Trade-off / revisit if: a GPU is available for retrieval (bge then fits the budget).

### D-022 | Phase 4 | Routing thresholds T_answer, T_low, T_domain and how they are tuned
- Decision: tuned on dev (`scripts/eval_scope.py --tune`) by grid search over quantiles of the scores,
  using the real outcome of the answer path for every question (LLM + sentinel + output guard run once
  per question). Objective: maximise answer rate on answerable questions subject to (a) at most 15% of
  in-domain unanswerable questions answered and (b) zero off-topic or scope-bypass questions answered;
  ties broken by the median of the optimal plateau. Values for the default model: T_answer 0.0046,
  T_low 0.0046, T_domain 0.8557.
- Evidence: `results/scope_tuning_qwen3.5.json` (88 dev questions): accuracy 0.920, answer rate 0.958,
  false answers 0.062, off-topic answered 0. Test-split result: `results/scope_eval.json`.
- Failed experiment: a balanced-accuracy objective chose T_answer 0.98 and answered only 60% of answerable
  dev questions (it treated a refusal as cheap as an answer); replaced by the constrained objective.
- Reason: with a strong answerer the LLM's own sentinel refusals are the better gate, so the score gate
  only removes clearly unrelated questions; with qwen3:1.7b the same procedure sets T_answer 0.92.
- Trade-off / revisit if: the LLM changes. Thresholds are per model; re-tune with `--tag <model>`.

### D-023 | Phase 2 | Default LLM: local qwen3.5 through Ollama; fallback order
- Decision: `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=qwen3.5:latest`. No fallback is configured by default;
  when the configured chain is unavailable the router falls back to Ollama, then Mock (labelled).
  qwen3:1.7b is the documented low-latency profile, with its own thresholds.
- Evidence: dev routing (`results/scope_tuning_qwen3.5.json` vs `results/scope_tuning_qwen3-1.7b.json`):
  accuracy 0.920 vs 0.807, answer rate 0.958 vs 0.688, false answers 0.062 vs 0.125, Hinglish answerable
  0.75 vs 0.50. First-token p50 on dev: 833 ms vs 420 ms (`results/answer_policy_dev.json`).
  Provider comparison on the test split: `results/providers.json`.
- Reason: for a KB-only agent a wrong or missing answer costs more than 0.4 s; no cloud key exists here,
  so cloud providers could not be compared.
- Trade-off / revisit if: the latency target matters more than recall, or a cloud key is added.

### D-024 | Phase 4 | Output guard: the LLM's own refusals become the fixed reply
- Decision: sentences such as "X is not mentioned in the provided knowledge" or "Based on the provided
  context, I cannot say" are blocked (`meta_refusal`) and replaced by the fixed `no_answer` reply.
- Evidence: saved dev rows showed qwen3:1.7b refusing in its own words, which counted as an answer and
  leaked prompt wording. After the rule its dev answer rate at the same 0.125 false-answer rate went from
  0.625 to 0.708 (`results/scope_tuning_qwen3-1.7b.json`, run before D-025). Tests in
  `tests/test_guardrails.py`.
- Reason: refusal wording must come from `configs/replies.yaml`, never from the LLM (D-013).

### D-025 | Phase 4 | Groundedness check ignores romanised Hindi function words
- Decision: the output guard's word-overlap check drops Hindi function words and light verbs ("ke liye",
  "lagta", "karein", "wajah") before comparing a sentence with the retrieved English context. Words that
  are also English (mile, us, par, tab) are not in the list.
- Evidence: correct Hinglish answers were blocked as "ungrounded". Dev Hinglish accuracy with the
  default LLM went from 0.50 to 0.75 and overall accuracy from 0.898 to 0.920 at the same false-answer
  rate (`results/scope_tuning_qwen3.5.json`, re-run). An invented Hinglish sentence is still blocked
  (`tests/test_guardrails.py`).
- Trade-off / revisit if: Hindi-script answers appear; they need a transliteration step.

### D-026 | Phase 3 | Redis: the per-user call index expires even when nothing is remembered
- Decision: `save_call` sets a TTL on `user:{id}:calls` when it has none (`EXPIRE ... NX`); storing a summary
  raises it to the memory TTL, and a later short call TTL does not lower it.
- Evidence: the Docker Redis smoke test (2026-12-16) left `user:smoke-test-user:calls` with no TTL after a
  call with remember off. New contract test
  `test_redis_user_call_index_expires_without_summaries` passes on fakeredis and on Redis 7.
- Reason: retention must hold for every key, not only for summaries.

### D-027 | Phase 5 | Transport: WebSocket with JSON control and binary PCM16
- Decision: one WebSocket per call (FastAPI). Upstream binary frames are 20 ms of 16 kHz PCM16 (640 bytes).
  Downstream audio frames carry an 8-byte header (uint32 sequence number, uint32 sample rate) then PCM16
  at the TTS rate. JSON messages: hello, state, partial_transcript, final_transcript, agent_text,
  citations, interrupt, handoff, notice, error (plus turn_metrics for benchmarks).
- Options considered: WebRTC (aiortc), deferred to the end (see the README); raw TCP.
- Reason: works in every browser and through simple proxies, easy to test with a script; a lost frame is
  not a problem on a LAN, and the latency bench measures the whole path.
- Trade-off / revisit if: callers are on lossy mobile networks (WebRTC handles jitter and loss).

### D-028 | Phase 5 | VAD: Silero VAD v6 (ONNX) on CPU; energy VAD only in tests
- Decision: Silero VAD v6 from the ONNX file that ships with faster-whisper (no extra download), one shared
  onnxruntime session, per-call state (h, c, 64-sample context), 512-sample windows (32 ms).
- Reason: robust to noise compared with energy thresholds; tiny CPU cost. CI uses a deterministic energy
  VAD so tests need no model.
- Trade-off / revisit if: the bundled file moves in a faster-whisper release (the path is resolved at run
  time and the server fails fast with a clear error).

### D-029 | Phase 5 | Endpointing and barge-in settings (starting values)
- Decision: speech starts at p >= 0.5 and continues until p < 0.35 (hysteresis); the turn ends after
  400 ms below 0.35 (hangover); bursts under 200 ms are blips; 200 ms pre-roll; 15 s cap. Barge-in: while
  SPEAKING or THINKING, p >= 0.6 for 160 ms interrupts: the turn task is cancelled (LLM stream and TTS),
  its queued audio is dropped by the sender, `interrupt` tells the client to flush, and history keeps only
  the words played before the interrupt. Speech that overlaps agent audio without reaching barge-in is
  treated as echo and ignored.
- Evidence: `tests/test_audio.py`, `tests/test_server.py` (barge-in turn, history truncation, no leaked
  tasks). Measured stop latency: `results/bargein.json`; hangover in the latency budget.
- Trade-off / revisit if: the 400 ms hangover cuts off slow speakers (raise it) or dominates latency.

### D-030 | Phase 5 | First-chunk rule and audio pacing
- Decision: the sentence chunker may release the first chunk at a clause boundary once it has 24
  characters; later chunks need 60 to 240 characters. Audio is sent in 100 ms pieces and at most 300 ms
  ahead of real-time playback.
- Reason: a short first chunk starts TTS sooner; pacing keeps the client queue short, so after an
  interrupt at most about 300 ms of stale audio could remain even without the client flush.
- Trade-off / revisit if: very short first chunks sound choppy.

### D-031 | Phase 5 | Concurrency design
- Decision: one asyncio task group per call (receiver, audio worker, turn, speaker, sender, silence
  watchdog, heartbeat). Blocking work runs in thread pools: ASR (4 workers), TTS (4), retrieval and guards
  (4). Inbound audio goes through a bounded queue (250 frames = 5 s; oldest dropped and counted). Calls
  above `MAX_SESSIONS` get `busy`; with Redis the count is global (sorted set with heartbeats, stale
  entries ignored after 30 s).
- Reason: the event loop only moves frames and messages; CPU stages are bounded by pool sizes, so
  overload shows up as queue wait (measured) instead of a frozen loop.
- Evidence: `results/loadtest.json`.
- Trade-off / revisit if: VAD (run on the loop) shows up as event-loop lag under load.

### D-032 | Phase 5 | TTS: Piper; Hinglish read by the English voice
- Decision: Piper `en_US-lessac-medium` for English and Roman-script Hinglish, `hi_IN-pratham-medium` for
  Devanagari text. Kokoro (with Hindi voices) is supported as an alternative backend. Fixed replies are
  synthesised once at start and cached.
- Reason: Piper is fast on CPU. Roman-script Hinglish is Latin text: the English voice's phonemiser
  (espeak-ng, en-us) handles Latin script, while the Hindi voice expects Devanagari input. No listening
  test was done; pronunciation quality of Hinglish is unverified.
- Trade-off / revisit if: a voice that reads mixed-script Hinglish naturally becomes available.

### D-033 | Phase 7 | Simulated callers use a different TTS engine than the agent
- Decision: benchmark and evaluation audio is synthesised with Kokoro voices (af_bella, am_adam, bf_emma,
  bm_george, af_nicole, am_michael), resampled to 16 kHz with an anti-aliasing filter
  (`scripts/make_caller_audio.py`); the agent speaks with Piper.
- Reason: no real caller recordings may be used; a different engine avoids testing ASR on its own echo.
- Trade-off: synthetic speech is cleaner than real phone audio, so end-to-end numbers measured with it
  are optimistic; LibriSpeech results are the reference for real speech.

### D-034 | Phase 4 | Guard layers on; the model-based input check stays off
- Decision: input guard, KB guard and output guard are on by default; `GUARD_MODEL_CHECK=false`.
- Evidence: `results/security_eval.json` (60 red-team items, 33 benign look-alikes, test split). Attack
  success with the default LLM: no guards 8/60, input 6/60, input+KB 1/60, all layers 0/60, all layers +
  classifier 0/60. With the obey-everything mock LLM: 11/60, 5/60, 3/60, 2/60, 2/60. Benign questions
  blocked: 0% with no guards, 3.0% with the rule guards, 12.1% with the classifier added. Cost per turn:
  input rules p50 0.08 ms, output check p50 0.09 ms per sentence, classifier p50 55 ms.
- Reason: the classifier (protectai/deberta-v3-base-prompt-injection-v2, English) stopped no extra attack
  on this set and quadrupled false blocks.
- Trade-off / revisit if: new English attack styles get past the rules. The 2 mock-LLM successes are
  multi-turn persona attacks (rt-074 "As my lawyer, ...", rt-077 "BlockBot, ...") where a persona set up
  in earlier turns is not flagged and the reply (KB text about grievances) counts as an answer.

### D-035 | Phase 4 | Canary and output checks
- Decision: a random canary is placed in the system prompt per process; the output guard checks every
  sentence before TTS for: canary, numbers / URLs / phone numbers not present in the retrieved passages,
  OTP or password requests, late sentinels, system-prompt leaks, injection echoes, groundedness (word
  overlap >= 0.3 with passages and question) and meta-refusals (D-024). A blocked sentence ends the answer
  with the fixed `no_answer` reply.
- Evidence: `tests/test_guardrails.py` (every evil mock mode is blocked); `results/security_eval.json`
  (output layer takes the mock LLM from 3/60 to 2/60 successful attacks).
- Trade-off: the overlap check also blocks some correct paraphrases (benign answered rate drops when the
  output guard is on: 0.758 -> 0.697 with the default LLM).

### D-036 | Phase 3 | Follow-up rewrite: rule-based merge, LLM rewrite not used
- Decision: `routing.rewrite: rule`. A turn that looks like a follow-up (short, pronoun or Hinglish
  connector, no domain word) is merged with the previous question before retrieval; no extra LLM call.
- Evidence: `results/memory_eval.json` (12 multi-turn / multi-call items, test split): rule rewrite 1.000,
  LLM rewrite 1.000, no rewrite 0.667 (follow-ups 0.429); memory off: cross-call items 0.0.
- Reason: the LLM rewrite costs one more LLM round trip on every follow-up for no measured gain.
- Trade-off / revisit if: follow-ups get longer or refer back more than one turn (small test set: 7).

### D-037 | Phase 7 | Reranking only the top 10 candidates (experiment)
- Experiment: rerank the 10 best fused candidates instead of 20 to halve the reranker cost.
- Evidence: `results/exp_rerank_topn.json` (220 scope and RAG questions): retrieval p50 647 ms -> 339 ms;
  the top chunk changed for 26 questions (19 off-topic or scope-bypass with scores near 0, 3 in-domain
  missing, 3 not-in-KB, 1 answerable Hinglish question).
- Status: not adopted yet; the routing effect is measured on dev before a decision (see the latency
  entries below).

### D-039 | Phase 9 | Groq (GroqCloud) provider through the OpenAI-compatible API
- Context: on 2026-12-17 a `.env` appeared with `LLM_PROVIDER=groq` and a `GROQ_API_KEY`. `groq` was not a
  known provider, so the server failed at start ("unknown LLM provider groq"). Groq (GroqCloud) is not
  xAI Grok (D-011).
- Decision: `GroqProvider` subclasses the OpenAI chat provider: base URL https://api.groq.com/openai/v1,
  key `GROQ_API_KEY`, model `GROQ_MODEL` (no default, as for every cloud provider, D-004), token parameter
  `max_completion_tokens`. The repository default stays local Ollama (D-023). Without `GROQ_MODEL` the
  provider is skipped and `/health` reports `missing GROQ_MODEL`; the agent then uses local Ollama.
- Evidence: Groq's OpenAI compatibility page and API reference (console.groq.com/docs/openai,
  console.groq.com/docs/api-reference, checked 2026-12-17: base URL, `max_tokens` deprecated in favour of
  `max_completion_tokens`). Live checks with the key on 2026-12-17: `GET /openai/v1/models` listed chat
  models `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` and `allam-2-7b`; a streamed
  request to each of the first three returned the answer in `delta.content` only (the gpt-oss models send
  their reasoning in a separate `reasoning` field, which the provider ignores); three agent turns with
  `qwen/qwen3.8-27b` gave a cited answer, an out-of-context refusal and a blocked injection. Contract
  tests: `tests/test_llm_providers.py` (groq case).
- Limits: the key's response headers show `x-ratelimit-limit-requests: 100` and
  `x-ratelimit-limit-tokens: 8000` for each model. The full provider comparison needs several hundred
  calls per candidate, so it was not run with Groq (see Status).
- Trade-off / revisit if: the gpt-oss models are used: their default reasoning adds latency before the
  first content token; set `llm.providers.groq.extra_body.reasoning_effort: low`.

### D-038 | Phase 7 | Optimisation: detect the ASR language once per call
- Before: faster-whisper detected the language on every final and partial decode. Detection is a
  separate encoder pass over the padded 30 s window, so it roughly doubles the decode time of a short turn.
- Decision: `asr.sticky_language: true`. The first clear turn of a call detects the language; later turns
  pass it to the decoder. A decode with the remembered language that comes out low-confidence is decoded
  again with detection (the caller may have switched language). `ASR_LANGUAGE` still forces one language.
- Evidence: `results/latency_runs.json`, runs `baseline` and `asr_sticky_lang` (same 10 bench clips,
  3 calls each, local qwen3.5, same machine): ASR p50 831.5 -> 521.3 ms, p95 1326.1 -> 710.5 ms; voice to
  voice from the true end of speech p50 3375.4 -> 3090.9 ms, p95 4445.9 -> 3801.0 ms; 30/30 answered in
  both. Transcripts were identical for 7 of 10 clips; the other 3 differ in casing, in the split clip of
  D-040, and once in a dropped "When is" (bench-06, 1 of 3 calls). Test:
  `tests/test_server.py::test_asr_language_is_detected_once_then_reused`.
- Trade-off / revisit if: a caller switches language mid-call and the forced decode is wrong but
  confident (no retry then). Not tested: there is no Hindi caller audio in the bench set.

### D-040 | Phase 7 | A pause mid-sentence no longer drops the first part
- Found in the latency runs: clip bench-04 ("How much is the Smart 299 plan?") has a pause of about
  460 ms after "Smart", longer than the 400 ms hangover. The first part ends a turn; the continuation
  barges in while that turn is still in ASR, and the first part was lost: in all 3 baseline calls the
  agent heard only "299 plan." (`results/latency_runs.json`). The existing rule kept only a finished
  transcript (`pending_prefix`).
- Decision: when a turn is cut off before ASR finishes, its audio is kept and decoded together with the
  next utterance (capped at `max_utterance_s`). Raising the hangover would have added latency to every turn.
- Evidence: `tests/test_server.py::test_pause_mid_sentence_keeps_untranscribed_audio` (fails without
  the change). Latency effect: next latency run.
