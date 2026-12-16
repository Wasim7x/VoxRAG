"""Configuration: YAML defaults plus environment overrides, validated with pydantic."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

# Repo root (configs/, data/, models/). VOICEAGENT_ROOT overrides it for a non-editable install (Docker).
ROOT = Path(os.environ.get("VOICEAGENT_ROOT") or Path(__file__).resolve().parents[2])
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"
DEFAULT_REPLIES = ROOT / "configs" / "replies.yaml"


class CompanyConfig(BaseModel):
    name: str
    domain: str
    topics: str


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    max_sessions: int = 20
    session_stale_s: float = 30
    inbound_queue_frames: int = 250
    asr_workers: int = 4
    tts_workers: int = 4


class AudioConfig(BaseModel):
    sample_rate: int = 16000
    frame_ms: int = 20


class VADConfig(BaseModel):
    backend: str = "silero"
    model_path: str = "auto"
    threshold: float = 0.5
    neg_threshold: float = 0.35


class EndpointingConfig(BaseModel):
    hangover_ms: int = 400
    min_speech_ms: int = 200
    max_utterance_s: float = 15
    preroll_ms: int = 200


class BargeInConfig(BaseModel):
    enabled: bool = True
    min_speech_ms: int = 160
    threshold: float = 0.6


class SilenceConfig(BaseModel):
    still_there_s: float = 8
    hangup_s: float = 8


class ASRConfig(BaseModel):
    backend: str = "faster_whisper"
    model_size: str = "base"
    device: str = "cpu"
    compute_type: str = "int8"
    cpu_threads: int = 4
    beam_size: int = 1
    language: str | None = None
    partials: bool = True
    partial_interval_ms: int = 400
    min_avg_logprob: float = -1.0
    max_no_speech_prob: float = 0.6
    sticky_language: bool = True
    max_reasks: int = 2
    languages: list[str] = Field(default_factory=lambda: ["en", "hi"])
    mock_delay_ms: int = 0


class TTSConfig(BaseModel):
    backend: str = "piper"
    voices_dir: str = "models/piper"
    piper_voice_en: str = "en_US-lessac-medium"
    piper_voice_hi: str = "hi_IN-pratham-medium"
    hinglish_voice: str = "en"
    kokoro_model: str = "models/kokoro/kokoro-v1.0.onnx"
    kokoro_voices: str = "models/kokoro/voices-v1.0.bin"
    kokoro_voice_en: str = "af_heart"
    kokoro_voice_hi: str = "hf_alpha"
    chunk_ms: int = 100
    lead_ms: int = 300
    mock_delay_ms: int = 0
    mock_ms_per_char: float = 60.0


class ChunkerConfig(BaseModel):
    first_min_chars: int = 24
    min_chars: int = 60
    max_chars: int = 240


class ProviderConfig(BaseModel):
    base_url: str = ""
    key_env: str = ""
    model_env: str = ""
    default_model: str = ""
    max_tokens_param: str = "max_tokens"
    send_temperature: bool = True
    keep_alive: str = "30m"
    extra_body: dict[str, Any] = Field(default_factory=dict)
    first_token_ms: int = 0
    token_ms: int = 0


class LLMConfig(BaseModel):
    provider: str = "ollama"
    fallbacks: list[str] = Field(default_factory=list)
    max_tokens: int = 160
    temperature: float = 0.1
    first_token_timeout_s: float = 10
    total_timeout_s: float = 30
    breaker_failures: int = 3
    breaker_cooldown_s: float = 60
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)


class RAGConfig(BaseModel):
    kb_dir: str = "data/kb"
    index_dir: str = "data/index"
    quarantine_report: str = "data/quarantine_report.json"
    qdrant_url: str = ""
    collection: str = "zyntel_kb"
    embedder: str = "intfloat/multilingual-e5-small"
    reranker: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    chunk_tokens: int = 200
    chunk_overlap_tokens: int = 30
    merge_sections: bool = True
    candidates: int = 20
    rerank_top_n: int = 20
    final_k: int = 4
    rrf_k: int = 60
    mode: str = "hybrid_rerank"


class RoutingConfig(BaseModel):
    t_answer: float = 0.5
    t_low: float = 0.1
    t_domain: float = 0.82
    followup_max_words: int = 7
    rewrite: str = "rule"  # rule | llm | off
    rewrite_timeout_s: float = 3.0


class MemoryConfig(BaseModel):
    enabled: bool = True
    ttl_days: float = 30
    max_summaries_per_user: int = 5
    load_last_k: int = 3
    history_turns: int = 6
    summarize_after_turns: int = 10
    context_char_budget: int = 6000
    call_ttl_s: float = 900
    save_queue_size: int = 256
    load_timeout_s: float = 1.0


class StateConfig(BaseModel):
    backend: str = "local"
    sqlite_path: str = "data/state/state.db"
    redis_url: str = "redis://localhost:6379/0"
    key_prefix: str = "va:"
    redis_timeout_s: float = 0.5
    redis_retries: int = 3
    cleanup_interval_s: float = 600


class GuardrailsConfig(BaseModel):
    input_guard: bool = True
    kb_guard: bool = True
    output_guard: bool = True
    model_check: bool = False
    model_check_name: str = "protectai/deberta-v3-base-prompt-injection-v2"
    model_check_threshold: float = 0.9
    max_flagged_turns: int = 3
    max_utterance_chars: int = 600
    groundedness: bool = True
    groundedness_min_overlap: float = 0.3
    allowed_url_domains: list[str] = Field(default_factory=list)
    allowed_phone_numbers: list[str] = Field(default_factory=list)


class MetricsConfig(BaseModel):
    turn_log: str = "data/logs/turns.jsonl"
    call_log: str = "data/logs/calls.jsonl"


class Settings(BaseModel):
    company: CompanyConfig
    server: ServerConfig = Field(default_factory=ServerConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    vad: VADConfig = Field(default_factory=VADConfig)
    endpointing: EndpointingConfig = Field(default_factory=EndpointingConfig)
    barge_in: BargeInConfig = Field(default_factory=BargeInConfig)
    silence: SilenceConfig = Field(default_factory=SilenceConfig)
    asr: ASRConfig = Field(default_factory=ASRConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    chunker: ChunkerConfig = Field(default_factory=ChunkerConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    state: StateConfig = Field(default_factory=StateConfig)
    guardrails: GuardrailsConfig = Field(default_factory=GuardrailsConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)

    def path(self, value: str) -> Path:
        """Resolve a config path relative to the repo root."""
        p = Path(value)
        return p if p.is_absolute() else ROOT / p


# env var -> (dotted path, type). Provider model and key env names live in the YAML.
ENV_OVERRIDES: dict[str, tuple[str, type]] = {
    "LLM_PROVIDER": ("llm.provider", str),
    "LLM_FALLBACKS": ("llm.fallbacks", list),
    "LLM_MAX_TOKENS": ("llm.max_tokens", int),
    "LLM_TEMPERATURE": ("llm.temperature", float),
    "OLLAMA_HOST": ("llm.providers.ollama.base_url", str),
    "STATE_BACKEND": ("state.backend", str),
    "REDIS_URL": ("state.redis_url", str),
    "STATE_SQLITE_PATH": ("state.sqlite_path", str),
    "MEMORY_ENABLED": ("memory.enabled", bool),
    "MEMORY_TTL_DAYS": ("memory.ttl_days", float),
    "MAX_SUMMARIES_PER_USER": ("memory.max_summaries_per_user", int),
    "MAX_SESSIONS": ("server.max_sessions", int),
    "ASR_BACKEND": ("asr.backend", str),
    "ASR_MODEL": ("asr.model_size", str),
    "ASR_DEVICE": ("asr.device", str),
    "ASR_COMPUTE_TYPE": ("asr.compute_type", str),
    "ASR_PARTIALS": ("asr.partials", bool),
    "TTS_BACKEND": ("tts.backend", str),
    "VAD_BACKEND": ("vad.backend", str),
    "QDRANT_URL": ("rag.qdrant_url", str),
    "QUARANTINE_REPORT": ("rag.quarantine_report", str),
    "EMBEDDER": ("rag.embedder", str),
    "RERANKER": ("rag.reranker", str),
    "RAG_MODE": ("rag.mode", str),
    "GUARD_MODEL_CHECK": ("guardrails.model_check", bool),
    "PORT": ("server.port", int),
}


def _convert(raw: str, typ: type) -> Any:
    if typ is bool:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if typ is list:
        return [x.strip() for x in raw.split(",") if x.strip()]
    return typ(raw)


def _set_dotted(data: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = data
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def load_dotenv_file(path: Path | None = None) -> None:
    """Load .env from the repo root if present. Existing env vars win."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover
        return
    load_dotenv(path or ROOT / ".env", override=False)


def load_settings(
    path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    env: dict[str, str] | None = None,
) -> Settings:
    """Load YAML, apply env overrides, then explicit overrides (dotted keys)."""
    cfg_path = Path(path or os.environ.get("VOICEAGENT_CONFIG", DEFAULT_CONFIG))
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    environ = os.environ if env is None else env
    for var, (dotted, typ) in ENV_OVERRIDES.items():
        raw = environ.get(var)
        if raw is not None and raw != "":
            _set_dotted(data, dotted, _convert(raw, typ))
    # VA_OVERRIDES="tts.mock_delay_ms=150;rag.rerank_top_n=10" sets any value (benchmarks, load tests).
    for item in (environ.get("VA_OVERRIDES") or "").split(";"):
        if "=" in item:
            dotted, raw = item.split("=", 1)
            _set_dotted(data, dotted.strip(), yaml.safe_load(raw))
    for dotted, value in (overrides or {}).items():
        _set_dotted(data, dotted, value)
    return Settings.model_validate(data)


def load_replies(path: str | Path | None = None) -> dict[str, dict[str, str]]:
    """Fixed replies: {key: {"en": text, "hinglish": text}}."""
    data = yaml.safe_load(Path(path or DEFAULT_REPLIES).read_text(encoding="utf-8"))
    return {k: dict(v) for k, v in data.items()}
