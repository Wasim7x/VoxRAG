"""Provider selection, fallback chain and circuit breaker."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from voiceagent.config import LLMConfig, ProviderConfig, Settings
from voiceagent.llm.base import LLMError, LLMProvider, Message

log = logging.getLogger(__name__)

PROVIDER_NAMES = ("openai", "gemini", "grok", "anthropic", "ollama", "mock")


class CircuitBreaker:
    """After `failures` consecutive failures, skip the provider for `cooldown_s`."""

    def __init__(self, failures: int = 3, cooldown_s: float = 60, clock=time.monotonic):
        self.max_failures = failures
        self.cooldown_s = cooldown_s
        self.clock = clock
        self.failures = 0
        self.opened_at: float | None = None

    def allow(self) -> bool:
        if self.opened_at is None:
            return True
        return self.clock() - self.opened_at >= self.cooldown_s  # half-open after the cooldown: one attempt

    def record_success(self) -> None:
        self.failures = 0
        self.opened_at = None

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.max_failures:
            self.opened_at = self.clock()

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half_open" if self.allow() else "open"


@dataclass
class StreamInfo:
    provider: str = ""
    model: str = ""
    fallbacks: list[dict] = field(default_factory=list)
    first_token_s: float | None = None


class LLMRouter:
    def __init__(
        self,
        providers: list[LLMProvider],
        cfg: LLMConfig,
        unavailable: dict[str, str] | None = None,
        label: str = "",
        clock=time.monotonic,
    ):
        if not providers:
            raise ValueError("router needs at least one provider")
        self.providers = providers
        self.cfg = cfg
        self.unavailable = unavailable or {}
        self.label = label or providers[0].name
        self.breakers = {
            p.name: CircuitBreaker(cfg.breaker_failures, cfg.breaker_cooldown_s, clock) for p in providers
        }
        self.fallback_count = 0

    def status(self) -> dict:
        return {
            "effective": self.label,
            "chain": [f"{p.name}:{p.model}" for p in self.providers],
            "unavailable": self.unavailable,
            "breakers": {n: b.state for n, b in self.breakers.items()},
            "fallbacks_total": self.fallback_count,
            "degraded": "auto" in self.label or self.label.startswith("mock ("),
        }

    async def stream(
        self,
        messages: list[Message],
        system: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
        info: StreamInfo | None = None,
    ) -> AsyncIterator[str]:
        """Yield deltas from the first provider that produces a first token in time."""
        info = info if info is not None else StreamInfo()
        max_tokens = max_tokens or self.cfg.max_tokens
        temperature = self.cfg.temperature if temperature is None else temperature
        errors: list[str] = []
        for provider in self.providers:
            breaker = self.breakers[provider.name]
            if not breaker.allow():
                errors.append(f"{provider.name}: circuit open")
                continue
            t0 = time.perf_counter()
            agen = provider.stream(messages, system, max_tokens, temperature).__aiter__()
            try:
                try:
                    async with asyncio.timeout(self.cfg.first_token_timeout_s):
                        first = await agen.__anext__()
                except StopAsyncIteration:
                    first = ""
                except (LLMError, TimeoutError, OSError) as e:
                    err = e if isinstance(e, LLMError) else LLMError("timeout", provider.name, "first token")
                    breaker.record_failure()
                    self.fallback_count += 1
                    info.fallbacks.append({"from": provider.name, "error": err.kind})
                    errors.append(str(err))
                    log.warning("LLM fallback: %s failed before first token (%s)", provider.name, err.kind)
                    continue
                breaker.record_success()
                info.provider, info.model = provider.name, provider.model
                info.first_token_s = time.perf_counter() - t0
                if first:
                    yield first
                deadline = t0 + self.cfg.total_timeout_s
                while True:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        raise LLMError("timeout", provider.name, "total timeout")
                    try:
                        async with asyncio.timeout(remaining):
                            delta = await agen.__anext__()
                    except StopAsyncIteration:
                        return
                    except TimeoutError as e:
                        raise LLMError("timeout", provider.name, "total timeout") from e
                    yield delta
            finally:
                await agen.aclose()
        raise LLMError("unavailable", "router", "; ".join(errors) or "no providers")

    async def complete(self, messages: list[Message], system: str, max_tokens: int | None = None) -> str:
        parts = []
        async for d in self.stream(messages, system, max_tokens):
            parts.append(d)
        return "".join(parts)

    async def aclose(self) -> None:
        for p in self.providers:
            await p.aclose()


def make_provider(name: str, settings: Settings) -> LLMProvider:
    cfg = settings.llm.providers.get(name, ProviderConfig())
    if name == "openai":
        from voiceagent.llm.openai_llm import OpenAIChatProvider

        return OpenAIChatProvider(cfg)
    if name == "grok":
        from voiceagent.llm.grok_llm import GrokProvider

        return GrokProvider(cfg)
    if name == "groq":
        from voiceagent.llm.groq_llm import GroqProvider

        return GroqProvider(cfg)
    if name == "gemini":
        from voiceagent.llm.gemini_llm import GeminiProvider

        return GeminiProvider(cfg)
    if name == "anthropic":
        from voiceagent.llm.anthropic_llm import AnthropicProvider

        return AnthropicProvider(cfg)
    if name == "ollama":
        from voiceagent.llm.ollama_llm import OllamaProvider

        return OllamaProvider(cfg)
    if name == "mock":
        from voiceagent.llm.mock_llm import MockLLM

        return MockLLM(cfg.first_token_ms, cfg.token_ms)
    if name.startswith("evil"):
        from voiceagent.llm.evil_mock_llm import EvilMockLLM

        return EvilMockLLM(name.split(":", 1)[1] if ":" in name else "cycle")
    raise ValueError(f"unknown LLM provider {name}")


def build_router(settings: Settings) -> LLMRouter:
    """Configured chain minus unavailable providers; then Ollama if running; then Mock (labelled)."""
    names = list(dict.fromkeys([settings.llm.provider, *settings.llm.fallbacks]))
    available: list[LLMProvider] = []
    unavailable: dict[str, str] = {}
    for name in names:
        provider = make_provider(name, settings)
        ok, why = provider.availability()
        if ok:
            available.append(provider)
        else:
            unavailable[name] = why
            log.warning("LLM provider %s unavailable: %s", name, why)
    if available:
        return LLMRouter(available, settings.llm, unavailable, label=available[0].name)
    ollama = make_provider("ollama", settings)
    ok, why = ollama.availability()
    if ok:
        log.warning("no configured LLM provider available; using local Ollama")
        return LLMRouter([ollama], settings.llm, unavailable, label="ollama (auto: no configured provider)")
    unavailable["ollama"] = why
    log.warning("no LLM provider reachable; using Mock LLM")
    mock = make_provider("mock", settings)
    return LLMRouter([mock], settings.llm, unavailable, label="mock (no provider reachable)")


async def warm_router(router: LLMRouter, timeout: float = 120.0) -> bool:
    """Best-effort warm-up before serving or measuring: loads local models (Ollama) with a long timeout,
    then sends one tiny request through the router. Returns False if the request failed."""
    import asyncio
    import contextlib

    from voiceagent.llm.base import Message

    for p in router.providers:
        load = getattr(p, "load", None)
        if load is not None:
            with contextlib.suppress(Exception):
                await load(timeout)
    try:
        await asyncio.wait_for(router.complete([Message("user", "Say OK.")], "Reply OK.", 4), timeout)
        return True
    except Exception:  # noqa: BLE001 - warm-up only
        return False
