"""Provider contract tests with mocked HTTP: streaming, errors, timeout, cancellation, fallback, breaker."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
import respx

from voiceagent.config import LLMConfig, ProviderConfig
from voiceagent.llm.anthropic_llm import AnthropicProvider
from voiceagent.llm.base import LLMError, LLMProvider, Message
from voiceagent.llm.gemini_llm import GeminiProvider
from voiceagent.llm.grok_llm import GrokProvider
from voiceagent.llm.groq_llm import GroqProvider
from voiceagent.llm.ollama_llm import OllamaProvider
from voiceagent.llm.openai_llm import OpenAIChatProvider
from voiceagent.llm.router import CircuitBreaker, LLMRouter, StreamInfo, build_router

MSGS = [Message("user", "hello")]


def sse(events: list[dict], done: bool = True) -> bytes:
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
    return (body + ("data: [DONE]\n\n" if done else "")).encode()


def cfg(**kw) -> ProviderConfig:
    base = {"key_env": "TEST_KEY", "model_env": "TEST_MODEL", "base_url": "https://llm.test/v1"}
    base.update(kw)
    return ProviderConfig(**base)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "k")
    monkeypatch.setenv("TEST_MODEL", "m")


async def collect(provider: LLMProvider) -> str:
    return "".join([d async for d in provider.stream(MSGS, "sys", 50, 0.1)])


OPENAI_BODY = sse([{"choices": [{"delta": {"content": "Hel"}}]}, {"choices": [{"delta": {"content": "lo"}}]}])
GEMINI_BODY = sse(
    [
        {"candidates": [{"content": {"parts": [{"text": "Hel"}]}}]},
        {"candidates": [{"content": {"parts": [{"text": "lo"}]}}]},
    ],
    done=False,
)
ANTHROPIC_BODY = (
    b'event: message_start\ndata: {"type":"message_start"}\n\n'
    b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hel"}}\n\n'
    b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"lo"}}\n\n'
    b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
)
OLLAMA_BODY = (
    json.dumps({"message": {"content": "Hel"}, "done": False})
    + "\n"
    + json.dumps({"message": {"content": "lo"}, "done": False})
    + "\n"
    + json.dumps({"message": {"content": ""}, "done": True})
    + "\n"
).encode()

CASES = [
    ("openai", lambda: OpenAIChatProvider(cfg()), "https://llm.test/v1/chat/completions", OPENAI_BODY),
    ("grok", lambda: GrokProvider(cfg()), "https://llm.test/v1/chat/completions", OPENAI_BODY),
    ("groq", lambda: GroqProvider(cfg()), "https://llm.test/v1/chat/completions", OPENAI_BODY),
    (
        "gemini",
        lambda: GeminiProvider(cfg()),
        "https://llm.test/v1/models/m:streamGenerateContent?alt=sse",
        GEMINI_BODY,
    ),
    ("anthropic", lambda: AnthropicProvider(cfg()), "https://llm.test/v1/messages", ANTHROPIC_BODY),
    (
        "ollama",
        lambda: OllamaProvider(cfg(key_env="", base_url="https://llm.test")),
        "https://llm.test/api/chat",
        OLLAMA_BODY,
    ),
]


@pytest.mark.parametrize("name,make,url,body", CASES, ids=[c[0] for c in CASES])
@respx.mock
async def test_streaming_contract(name, make, url, body):
    route = respx.post(url).mock(return_value=httpx.Response(200, content=body))
    assert await collect(make()) == "Hello"
    sent = json.loads(route.calls.last.request.content)
    assert json.dumps(sent).count("sys") >= 1, "system prompt must be sent"


@pytest.mark.parametrize("name,make,url,body", CASES, ids=[c[0] for c in CASES])
@pytest.mark.parametrize(
    "status,kind", [(429, "rate_limit"), (401, "auth"), (500, "server"), (400, "bad_request")]
)
@respx.mock
async def test_http_errors_are_normalised(name, make, url, body, status, kind):
    respx.post(url).mock(return_value=httpx.Response(status, json={"error": "x"}))
    with pytest.raises(LLMError) as e:
        await collect(make())
    assert e.value.kind == kind and e.value.provider == name


@pytest.mark.parametrize("name,make,url,body", CASES, ids=[c[0] for c in CASES])
@respx.mock
async def test_timeout_is_normalised(name, make, url, body):
    respx.post(url).mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(LLMError) as e:
        await collect(make())
    assert e.value.kind == "timeout"


class SlowStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], delay: float):
        self.chunks, self.delay, self.closed = chunks, delay, False

    async def __aiter__(self):
        for c in self.chunks:
            yield c
            await asyncio.sleep(self.delay)

    async def aclose(self) -> None:
        self.closed = True


@respx.mock
async def test_cancellation_closes_http_stream():
    stream = SlowStream([OPENAI_BODY[: OPENAI_BODY.index(b"\n\n") + 2]] * 50, delay=0.05)
    respx.post("https://llm.test/v1/chat/completions").mock(return_value=httpx.Response(200, stream=stream))
    provider = OpenAIChatProvider(cfg())
    got_first = asyncio.Event()

    async def consume():
        async for _ in provider.stream(MSGS, "sys", 50, 0.1):
            got_first.set()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(got_first.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stream.closed, "cancelling the consumer must close the HTTP response"


def test_openai_payload_options():
    p = OpenAIChatProvider(
        cfg(
            max_tokens_param="max_completion_tokens",
            send_temperature=False,
            extra_body={"reasoning_effort": "low"},
        )
    )
    body = p.build_payload(MSGS, "sys", 33, 0.2)
    assert body["max_completion_tokens"] == 33 and "temperature" not in body
    assert body["reasoning_effort"] == "low" and body["messages"][0] == {"role": "system", "content": "sys"}


def test_anthropic_merges_roles_and_starts_with_user():
    msgs = [Message("assistant", "hi"), Message("user", "a"), Message("user", "b")]
    body = AnthropicProvider(cfg()).build_payload(msgs, "sys", 10, 0.1)
    roles = [m["role"] for m in body["messages"]]
    assert roles[0] == "user" and all(a != b for a, b in zip(roles, roles[1:], strict=False))
    assert body["system"] == "sys"


def test_gemini_maps_roles_and_system():
    body = GeminiProvider(cfg()).build_payload(
        [Message("user", "a"), Message("assistant", "b")], "sys", 10, 0.1
    )
    assert [c["role"] for c in body["contents"]] == ["user", "model"]
    assert body["systemInstruction"]["parts"][0]["text"] == "sys"


def test_availability_requires_key_and_model(monkeypatch):
    monkeypatch.delenv("TEST_KEY")
    ok, why = OpenAIChatProvider(cfg()).availability()
    assert not ok and "TEST_KEY" in why


# ----------------------------------------------------------------------------- router
class FakeProvider(LLMProvider):
    def __init__(self, name, text="ok", fail=None, delay=0.0, fail_after_first=False):
        self.name, self.model, self.text, self.fail = name, "fake", text, fail
        self.delay, self.fail_after_first, self.calls = delay, fail_after_first, 0

    async def stream(self, messages, system, max_tokens, temperature):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise LLMError(self.fail, self.name)
        yield self.text
        if self.fail_after_first:
            raise LLMError("server", self.name, "mid-stream")


def router(*providers, **kw) -> LLMRouter:
    c = LLMConfig(
        first_token_timeout_s=kw.pop("ftt", 1.0),
        breaker_failures=kw.pop("bf", 2),
        breaker_cooldown_s=kw.pop("cd", 30),
    )
    return LLMRouter(list(providers), c, **kw)


async def run(r: LLMRouter, info: StreamInfo | None = None) -> str:
    return "".join([d async for d in r.stream(MSGS, "sys", info=info)])


async def test_fallback_order_on_rate_limit():
    a, b, c = FakeProvider("a", fail="rate_limit"), FakeProvider("b", "from-b"), FakeProvider("c", "from-c")
    info = StreamInfo()
    assert await run(router(a, b, c), info) == "from-b"
    assert info.provider == "b" and info.fallbacks == [{"from": "a", "error": "rate_limit"}]
    assert c.calls == 0


async def test_first_token_timeout_falls_back():
    slow, fast = FakeProvider("slow", delay=0.5), FakeProvider("fast", "quick")
    assert await run(router(slow, fast, ftt=0.05)) == "quick"


async def test_error_after_first_token_does_not_fall_back():
    a, b = FakeProvider("a", "partial", fail_after_first=True), FakeProvider("b", "other")
    with pytest.raises(LLMError):
        await run(router(a, b))
    assert b.calls == 0


async def test_all_fail_raises_unavailable():
    with pytest.raises(LLMError) as e:
        await run(router(FakeProvider("a", fail="server"), FakeProvider("b", fail="auth")))
    assert e.value.kind == "unavailable"


async def test_circuit_breaker_skips_then_recovers():
    now = [0.0]
    a, b = FakeProvider("a", fail="server"), FakeProvider("b", "b-ok")
    r = router(a, b, bf=2, cd=30, clock=lambda: now[0])
    for _ in range(2):
        assert await run(r) == "b-ok"
    assert r.breakers["a"].state == "open"
    await run(r)
    assert a.calls == 2, "open breaker must skip the provider"
    now[0] = 31
    a.fail = None
    assert await run(r) == "ok"
    assert r.breakers["a"].state == "closed"


def test_breaker_unit():
    t = [0.0]
    br = CircuitBreaker(failures=1, cooldown_s=10, clock=lambda: t[0])
    br.record_failure()
    assert not br.allow()
    t[0] = 10
    assert br.allow()


def test_build_router_without_keys_uses_ollama_or_labelled_mock(monkeypatch):
    from tests.conftest import make_settings

    monkeypatch.setattr(OllamaProvider, "availability", lambda self: (False, "not running"))
    s = make_settings(**{"llm.provider": "openai", "llm.fallbacks": ["gemini"]})
    r = build_router(s)
    st = r.status()
    assert st["effective"].startswith("mock") and st["degraded"]
    assert "openai" in st["unavailable"] and "gemini" in st["unavailable"]
    monkeypatch.setattr(OllamaProvider, "availability", lambda self: (True, "ok"))
    assert build_router(s).status()["effective"].startswith("ollama (auto")
