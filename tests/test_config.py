from voiceagent.config import load_replies, load_settings


def test_defaults_load():
    s = load_settings(env={})
    assert s.llm.provider == "ollama"
    assert s.state.backend == "local"
    assert s.guardrails.input_guard and s.guardrails.kb_guard and s.guardrails.output_guard
    assert s.memory.enabled


def test_env_overrides_apply():
    env = {
        "LLM_PROVIDER": "gemini",
        "LLM_FALLBACKS": "openai, anthropic",
        "STATE_BACKEND": "redis",
        "MEMORY_ENABLED": "false",
        "MAX_SESSIONS": "7",
    }
    s = load_settings(env=env)
    assert s.llm.provider == "gemini"
    assert s.llm.fallbacks == ["openai", "anthropic"]
    assert s.state.backend == "redis"
    assert s.memory.enabled is False
    assert s.server.max_sessions == 7


def test_explicit_overrides_win():
    s = load_settings(env={"LLM_PROVIDER": "gemini"}, overrides={"llm.provider": "mock"})
    assert s.llm.provider == "mock"


def test_replies_have_both_languages():
    replies = load_replies()
    required = [
        "greeting",
        "goodbye",
        "blocked",
        "out_of_context",
        "no_answer",
        "reask",
        "still_there",
        "busy",
        "memory_empty",
        "forgotten",
    ]
    for key in required:
        assert key in replies, key
        assert replies[key]["en"].strip()
        assert replies[key]["hinglish"].strip()
