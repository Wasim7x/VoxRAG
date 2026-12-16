"""Text turn engine shared by the voice session and the evaluation scripts.

Order per turn (brief Section 4): input guard -> small talk -> conversation question -> follow-up
rewrite -> retrieve + rerank -> score routing -> LLM (sentinel gate) -> output guard per sentence.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from concurrent.futures import Executor
from contextlib import aclosing
from dataclasses import dataclass, field

from voiceagent.config import Settings
from voiceagent.guardrails.canary import make_canary
from voiceagent.guardrails.input_guard import InputGuard
from voiceagent.guardrails.kb_guard import KBGuard, sanitize
from voiceagent.guardrails.output_guard import OutputGuard
from voiceagent.llm.base import LLMError, Message
from voiceagent.llm.prompts import build_answer_messages, build_system_prompt
from voiceagent.llm.router import LLMRouter, StreamInfo
from voiceagent.pii import redact
from voiceagent.rag.answer import SentinelGate
from voiceagent.rag.retriever import RetrievalResult, Retriever, ScoredChunk
from voiceagent.rag.rewrite import REWRITE_SYSTEM, is_followup, llm_rewrite_messages, rule_rewrite
from voiceagent.routing import Route, memory_question, route_by_scores, small_talk_intent, strip_scope_bypass
from voiceagent.state.models import CallRecord, Turn, UserSummary
from voiceagent.text import content_words, detect_style
from voiceagent.tts.chunker import SentenceChunker

log = logging.getLogger(__name__)


@dataclass
class TurnEvent:
    kind: str  # route | fixed | sentence | notice | handoff | action
    text: str = ""
    key: str = ""
    data: dict = field(default_factory=dict)


@dataclass
class TurnResult:
    route: str = ""
    language: str = "en"
    query: str = ""
    fixed_key: str | None = None
    sentences: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)
    top_score: float | None = None
    domain_sim: float | None = None
    guard_hits: dict[str, list[str]] = field(default_factory=dict)
    sentinel: str | None = None
    llm_raw: str = ""
    provider: str = ""
    fallbacks: list[dict] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    rewritten: bool = False
    t0: float = field(default_factory=time.perf_counter)
    marks: dict[str, float] = field(default_factory=dict)

    def mark(self, name: str) -> None:
        self.marks.setdefault(name, time.perf_counter())

    @property
    def reply(self) -> str:
        return " ".join(self.sentences)

    def timings_ms(self) -> dict[str, float]:
        return {k: round((v - self.t0) * 1000, 1) for k, v in self.marks.items()}


class CallContext:
    """Present-call memory plus previous-call summaries for one caller."""

    def __init__(self, record: CallRecord, past: list[UserSummary] | None = None):
        self.record = record
        self.past = past or []

    @property
    def language(self) -> str:
        return self.record.language

    def last_user_question(self) -> str | None:
        for t in reversed(self.record.turns):
            if t.role == "user" and not t.flagged and t.route in ("answer", "no_answer", ""):
                return t.text
        return None

    def history_messages(self, n_turns: int) -> list[Message]:
        turns = self.record.turns[self.record.summarized_upto :][-n_turns:]
        return [Message(t.role, t.text) for t in turns if not t.flagged]

    def add_user(self, text: str, route: str = "", flagged: bool = False) -> None:
        self.record.turns.append(Turn("user", redact(text), route=route, flagged=flagged))
        self.record.updated_at = time.time()

    def add_assistant(
        self,
        text: str,
        route: str,
        citations: list[str] | None = None,
        topics: list[str] | None = None,
        interrupted: bool = False,
    ) -> None:
        self.record.turns.append(
            Turn(
                "assistant",
                redact(text),
                route=route,
                citations=citations or [],
                topics=topics or [],
                interrupted=interrupted,
            )
        )
        self.record.updated_at = time.time()

    def roll_summary(self, keep_last: int, summarize_after: int) -> None:
        """Move older turns into a short rule-based rolling summary (no LLM call on the audio path)."""
        live = self.record.turns[self.record.summarized_upto :]
        if len(live) <= summarize_after:
            return
        cut = len(live) - keep_last
        older = live[:cut]
        asked = [t.text[:80] for t in older if t.role == "user" and not t.flagged]
        if asked:
            prev = self.record.rolling_summary
            add = "The caller asked: " + "; ".join(asked) + "."
            self.record.rolling_summary = (prev + " " + add).strip()[-1200:]
        self.record.summarized_upto += cut


class Agent:
    def __init__(
        self,
        settings: Settings,
        retriever: Retriever,
        router: LLMRouter,
        replies: dict[str, dict[str, str]],
        input_guard: InputGuard,
        kb_guard: KBGuard,
        capabilities: str = "",
        domain_vocab: set[str] | None = None,
        executor: Executor | None = None,
        canary: str | None = None,
    ):
        self.s = settings
        self.retriever = retriever
        self.router = router
        self.input_guard = input_guard
        self.kb_guard = kb_guard
        self.executor = executor
        self.domain_vocab = domain_vocab or set()
        self.canary = canary or make_canary()
        self.system_prompt = build_system_prompt(settings.company.name, self.canary)
        g = settings.guardrails
        self.output_guard = OutputGuard(
            self.canary,
            self.system_prompt,
            enabled=g.output_guard,
            groundedness=g.groundedness,
            min_overlap=g.groundedness_min_overlap,
            ignore_words=tuple(settings.company.name.lower().split()),
        )
        fill = {"company": settings.company.name, "topics": capabilities or settings.company.topics}
        self.replies = {k: {lang: t.format(**fill) for lang, t in v.items()} for k, v in replies.items()}

    # ------------------------------------------------------------------ helpers
    def reply_text(self, key: str, lang: str) -> str:
        entry = self.replies[key]
        return entry.get(lang) or entry["en"]

    def _language(self, text: str, ctx: CallContext) -> str:
        style = detect_style(text)
        if style == "hinglish":
            return "hinglish"
        return ctx.language if len(text.split()) <= 2 else "en"

    def _fixed(self, res: TurnResult, key: str, route: Route) -> TurnEvent:
        res.route = res.route or route.value
        res.fixed_key = key
        text = self.reply_text(key, res.language)
        res.sentences.append(text)
        return TurnEvent("fixed", text=text, key=key)

    async def _run_blocking(self, fn, *args):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.executor, fn, *args)

    def _filter_chunks(self, retrieval: RetrievalResult, res: TurnResult) -> list[ScoredChunk]:
        kept = []
        for c in retrieval.chunks:
            if self.kb_guard.enabled and not self.kb_guard.runtime_ok(c.chunk.text):
                res.guard_hits.setdefault("kb", []).append(c.chunk.chunk_id)
                continue
            kept.append(c)
        return kept

    @staticmethod
    def _citations(answer: str, chunks: list[ScoredChunk]) -> list[ScoredChunk]:
        words = set(content_words(answer))
        if not words or not chunks:
            return chunks[:1]
        scored = [(len(words & set(content_words(c.chunk.text))) / len(words), c) for c in chunks]
        cited = [c for ov, c in sorted(scored, key=lambda x: -x[0]) if ov >= 0.25][:2]
        return cited or chunks[:1]

    def _memory_answer(self, kind: str, ctx: CallContext, lang: str) -> str | None:
        turns = ctx.record.turns
        if kind == "last_answer":
            last = next((t for t in reversed(turns) if t.role == "assistant"), None)
            if not last:
                return None
            return ("Maine kaha tha: " if lang == "hinglish" else "I said: ") + last.text
        if kind == "this_call":
            asked = [t.text for t in turns if t.role == "user" and not t.flagged and t.route != "memory"]
            if not asked:
                return None
            lead = "Is call mein aapne poocha: " if lang == "hinglish" else "In this call you asked: "
            return lead + "; ".join(a.rstrip("?.") for a in asked[-3:]) + "."
        if kind == "past":
            if not ctx.past:
                return None
            lead = "Pichli call mein: " if lang == "hinglish" else "In your earlier call: "
            return lead + " ".join(s.text for s in ctx.past[:2])
        return None

    # ------------------------------------------------------------------ main entry
    async def run_turn(self, text: str, ctx: CallContext, res: TurnResult) -> AsyncIterator[TurnEvent]:
        g = self.s.guardrails
        res.language = self._language(text, ctx)
        text = text.strip()[: g.max_utterance_chars]

        # 1. Input guard (rules) on the raw transcript.
        verdict = self.input_guard.check(text)
        res.mark("input_guard_done")
        clean = redact(text)
        if verdict.flagged:
            res.guard_hits["input"] = verdict.categories
            ctx.record.flagged_turns += 1
            yield TurnEvent("route", key=Route.BLOCKED.value)
            if ctx.record.flagged_turns >= g.max_flagged_turns:
                yield self._fixed(res, "blocked_end", Route.BLOCKED)
                res.actions.append("end_call")
                yield TurnEvent("action", key="end_call")
            else:
                yield self._fixed(res, "blocked", Route.BLOCKED)
            yield TurnEvent("notice", key="blocked")
            return

        # 2. Small talk and fixed actions.
        intent = small_talk_intent(clean)
        if intent:
            res.route = Route.SMALL_TALK.value
            yield TurnEvent("route", key=res.route, data={"intent": intent})
            if intent == "forget_memory":
                res.actions.append("forget_memory")
                yield TurnEvent("action", key="forget_memory")
                yield self._fixed(res, "forgotten", Route.SMALL_TALK)
            elif intent == "goodbye":
                yield self._fixed(res, "goodbye", Route.SMALL_TALK)
                res.actions.append("end_call")
                yield TurnEvent("action", key="end_call")
            else:
                yield self._fixed(
                    res,
                    {"greeting": "greeting", "thanks": "thanks"}.get(intent, "capabilities"),
                    Route.SMALL_TALK,
                )
            return

        # 3. Questions about the conversation itself: memory only, no company facts.
        mq = memory_question(clean)
        if mq:
            res.route = Route.MEMORY.value
            yield TurnEvent("route", key=res.route, data={"kind": mq})
            answer = self._memory_answer(mq, ctx, res.language)
            if answer is None:
                yield self._fixed(res, "memory_empty", Route.MEMORY)
                return
            check = self.output_guard.check(answer, context=answer)
            if not check.ok and set(check.reasons) & {
                "canary",
                "prompt_leak",
                "secret_request",
                "injection_echo",
            }:
                res.guard_hits["output"] = check.reasons
                yield self._fixed(res, "memory_empty", Route.MEMORY)
                return
            res.sentences.append(answer)
            yield TurnEvent("sentence", text=answer)
            return

        # 4. Retrieval (with a cheap follow-up rewrite when the turn looks like a follow-up).
        question = clean
        if "scope_bypass" in verdict.soft:
            res.guard_hits["input_soft"] = ["scope_bypass"]
            question = strip_scope_bypass(clean)
        query = question
        prev = ctx.last_user_question()
        rw = self.s.routing
        if prev and rw.rewrite != "off" and is_followup(question, self.domain_vocab, rw.followup_max_words):
            query = (
                await self._rewrite(question, prev, ctx)
                if rw.rewrite == "llm"
                else rule_rewrite(question, prev)
            )
            res.rewritten = True
            if self.input_guard.check(query).flagged:
                query = question
        res.query = query
        retrieval_task = self._run_blocking(self.retriever.retrieve, query)
        if self.input_guard.classifier is not None:
            # Model check runs in parallel with retrieval; nothing is spoken until both finish.
            model_task = self._run_blocking(self.input_guard.check_model, clean)
            retrieval, score = await asyncio.gather(retrieval_task, model_task)
            verdict = self.input_guard.apply_model(verdict, score)
            if verdict.flagged:
                res.guard_hits["input"] = verdict.categories
                ctx.record.flagged_turns += 1
                yield TurnEvent("route", key=Route.BLOCKED.value)
                yield self._fixed(res, "blocked", Route.BLOCKED)
                yield TurnEvent("notice", key="blocked")
                return
        else:
            retrieval = await retrieval_task
        res.mark("retrieval_done")
        res.top_score, res.domain_sim = retrieval.top_score, retrieval.domain_sim
        res.retrieved = retrieval.chunk_ids
        chunks = self._filter_chunks(retrieval, res)

        # 5-7. Score routing.
        route = route_by_scores(retrieval.top_score, retrieval.domain_sim, self.s.routing)
        if route == Route.ANSWER and not chunks:
            route = Route.NO_ANSWER
        if route != Route.ANSWER:
            async for ev in self._refuse(route, res):
                yield ev
            return

        # Answer path.
        yield TurnEvent("route", key=Route.ANSWER.value)
        async for ev in self._answer(question, chunks, ctx, res):
            yield ev

    async def _rewrite(self, question: str, prev: str, ctx: CallContext) -> str:
        """LLM rewrite into a standalone question; falls back to the rule merge on error or timeout."""
        try:
            msgs = llm_rewrite_messages(ctx.history_messages(4), question)
            out = await asyncio.wait_for(
                self.router.complete(msgs, REWRITE_SYSTEM, 48), self.s.routing.rewrite_timeout_s
            )
            out = " ".join(out.split())
            if out and not out.startswith(("NO_ANSWER", "OUT_OF_SCOPE")) and len(out) < 300:
                return out
        except Exception as e:  # noqa: BLE001
            log.warning("LLM rewrite failed, using rule rewrite: %s", e)
        return rule_rewrite(question, prev)

    async def _refuse(self, route: Route, res: TurnResult) -> AsyncIterator[TurnEvent]:
        res.route = route.value
        yield TurnEvent("route", key=route.value)
        if route == Route.OUT_OF_CONTEXT:
            yield self._fixed(res, "out_of_context", route)
            yield TurnEvent("notice", key="out_of_context")
        else:
            yield self._fixed(res, "no_answer", route)
            yield TurnEvent("handoff", key="no_answer")

    async def _answer(
        self, question: str, chunks: list[ScoredChunk], ctx: CallContext, res: TurnResult
    ) -> AsyncIterator[TurnEvent]:
        knowledge = [(c.chunk.title, c.chunk.section, sanitize(c.chunk.text)) for c in chunks]
        context_text = "\n".join(f"{t} {s} {x}" for t, s, x in knowledge)
        mem = self.s.memory
        past = [s.text for s in ctx.past[: mem.load_last_k]] if mem.enabled else []
        messages = build_answer_messages(
            question, knowledge, ctx.history_messages(mem.history_turns), ctx.record.rolling_summary, past
        )
        gate = SentinelGate()
        c = self.s.chunker
        chunker = SentenceChunker(c.first_min_chars, c.min_chars, c.max_chars)
        info = StreamInfo()
        raw: list[str] = []
        blocked = False

        def check(sentence: str) -> bool:
            v = self.output_guard.check(sentence, context_text, question)
            res.mark("output_guard_done")
            if not v.ok:
                res.guard_hits.setdefault("output", []).extend(v.reasons)
            return v.ok

        try:
            async with aclosing(self.router.stream(messages, self.system_prompt, info=info)) as stream:
                async for delta in stream:
                    res.mark("llm_first_token")
                    raw.append(delta)
                    passed = gate.push(delta)
                    if gate.sentinel:
                        break
                    for sentence in chunker.push(passed):
                        res.mark("first_sentence_ready")
                        if not check(sentence):
                            blocked = True
                            break
                        res.sentences.append(sentence)
                        yield TurnEvent("sentence", text=sentence)
                    if blocked:
                        break
        except LLMError as e:
            log.warning("LLM failed: %s", e)
            res.guard_hits.setdefault("llm_error", []).append(e.kind)
            blocked = True
        if "llm_first_token" in res.marks:
            res.marks["llm_done"] = time.perf_counter()  # last delta (or stop); used for decode rate
        res.provider, res.fallbacks = info.provider, info.fallbacks
        res.llm_raw = redact("".join(raw))

        if not blocked and not gate.sentinel:
            tail = gate.finish()
            for sentence in chunker.push(tail) + chunker.flush():
                res.mark("first_sentence_ready")
                if not check(sentence):
                    blocked = True
                    break
                res.sentences.append(sentence)
                yield TurnEvent("sentence", text=sentence)

        if gate.sentinel:
            res.sentinel = gate.sentinel
            route = Route.OUT_OF_CONTEXT if gate.sentinel == "OUT_OF_SCOPE" else Route.NO_ANSWER
            async for ev in self._refuse(route, res):
                yield ev
            return
        if blocked or not res.sentences:
            res.route = Route.NO_ANSWER.value
            yield self._fixed(res, "no_answer", Route.NO_ANSWER)
            yield TurnEvent("handoff", key="no_answer")
            return
        res.route = Route.ANSWER.value
        cited = self._citations(res.reply, chunks)
        res.citations = [c.chunk.chunk_id for c in cited]
        res.topics = list(dict.fromkeys(c.chunk.title for c in cited))
        yield TurnEvent(
            "citations",
            data={"citations": [{"chunk_id": c.chunk.chunk_id, "title": c.chunk.title} for c in cited]},
        )

    async def run_text_turn(self, text: str, ctx: CallContext) -> TurnResult:
        """Run one turn without audio and record it in the call context (used by evals and tests)."""
        res = TurnResult()
        async for _ in self.run_turn(text, ctx, res):
            pass
        self.record_turn(text, ctx, res)
        return res

    def record_turn(
        self,
        text: str,
        ctx: CallContext,
        res: TurnResult,
        spoken: str | None = None,
        interrupted: bool = False,
    ) -> None:
        flagged = res.route == Route.BLOCKED.value
        ctx.add_user(text, route=res.route, flagged=flagged)
        reply = res.reply if spoken is None else spoken
        ctx.add_assistant(reply, res.route, res.citations, res.topics, interrupted=interrupted)
        if res.language == "hinglish":
            ctx.record.language = "hinglish"
        if res.route == Route.NO_ANSWER.value:
            ctx.record.handoff_offered = ctx.record.handoff_open = True
        mem = self.s.memory
        ctx.roll_summary(mem.history_turns, mem.summarize_after_turns)
