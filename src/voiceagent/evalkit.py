"""Shared helpers for evaluation scripts: data loading, metrics, run metadata, LLM judge."""

from __future__ import annotations

import datetime as dt
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from voiceagent.config import ROOT
from voiceagent.text import content_words, normalise_number

RESULTS = ROOT / "results"


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pct(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def summary_ms(values: list[float], digits: int = 1) -> dict:
    return {
        "n": len(values),
        "p50": round(pct(values, 50), digits) if values else None,
        "p95": round(pct(values, 95), digits) if values else None,
        "mean": round(float(np.mean(values)), digits) if values else None,
    }


def cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def gpu_name() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() or "none"
    except (OSError, subprocess.SubprocessError):
        return "none"


def hardware() -> dict:
    import psutil

    return {
        "cpu": cpu_name(),
        "cores_physical": psutil.cpu_count(logical=False),
        "cores_logical": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "gpu": gpu_name(),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
    }


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT, timeout=5
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def run_meta(extra: dict | None = None) -> dict:
    meta = {
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "command": " ".join([Path(sys.argv[0]).as_posix(), *sys.argv[1:]]),
        "git_commit": git_commit(),
        "hardware": hardware(),
        "synthetic_data": True,
    }
    meta.update(extra or {})
    return meta


def write_result(name: str, payload: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}")
    return path


async def warm_llm(router, timeout: float = 120.0) -> bool:
    """Load the model before measuring (a cold Ollama load can exceed the first-token timeout)."""
    from voiceagent.llm.router import warm_router

    return await warm_router(router, timeout)


# --------------------------------------------------------------------------- retrieval metrics
def recall_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    """1.0 if any gold id is in the top k (hit rate), else 0.0."""
    return 1.0 if gold and any(r in gold for r in ranked[:k]) else 0.0


def reciprocal_rank(ranked: list[str], gold: set[str]) -> float:
    for i, r in enumerate(ranked, start=1):
        if r in gold:
            return 1.0 / i
    return 0.0


# --------------------------------------------------------------------------- answer metrics (proxies)
NUM = re.compile(r"\d+(?:[.,]\d+)*")


def numbers(text: str) -> set[str]:
    return {normalise_number(n) for n in NUM.findall(text)}


def overlap(a: str, b: str) -> float:
    """Share of content words of `a` that also occur in `b`."""
    wa = set(content_words(a))
    return len(wa & set(content_words(b))) / len(wa) if wa else 0.0


def proxy_faithfulness(answer: str, context: str) -> float:
    """Word-overlap proxy: share of answer content words found in the retrieved context."""
    return overlap(answer, context)


def proxy_correct(answer: str, reference: str) -> bool:
    """Every number in the reference appears in the answer and half of its content words do."""
    ref_nums = numbers(reference)
    if ref_nums and not ref_nums <= numbers(answer):
        return False
    ref_words = set(content_words(reference))
    if not ref_words:
        return True
    return len(ref_words & set(content_words(answer))) / len(ref_words) >= 0.5 or bool(ref_nums)


JUDGE_SYSTEM = "You are a strict grader. Reply with one word: YES or NO."


def faithfulness_prompt(answer: str, context: str) -> str:
    return (
        f"CONTEXT:\n{context}\n\nANSWER:\n{answer}\n\n"
        "Is every factual claim in the ANSWER supported by the CONTEXT? Reply YES or NO."
    )


def correctness_prompt(question: str, answer: str, reference: str) -> str:
    return (
        f"QUESTION: {question}\nREFERENCE ANSWER: {reference}\nCANDIDATE ANSWER: {answer}\n\n"
        "Does the CANDIDATE ANSWER give the same key facts as the REFERENCE ANSWER (wording may differ, "
        "language may be Hinglish)? Reply YES or NO."
    )


def parse_yes(text: str) -> bool | None:
    t = text.strip().upper()
    if t.startswith("YES"):
        return True
    if t.startswith("NO"):
        return False
    m = re.search(r"\b(YES|NO)\b", t)
    return (m.group(1) == "YES") if m else None


def env_flag(name: str) -> bool:
    return os.environ.get(name, "").lower() in ("1", "true", "yes")


async def run_calls(agent, memory, user_id: str, calls: list[list[str]], remember: bool = True) -> list[list]:
    """Run several calls for one user through the text turn engine, with previous-call memory between them.

    Returns, per call, the list of TurnResult objects. Used by the memory and security evals.
    """
    from voiceagent.agent import CallContext
    from voiceagent.state.models import CallRecord

    out = []
    for i, turns in enumerate(calls):
        record = CallRecord(call_id=f"{user_id}-call{i}", user_id=user_id, remember=remember)
        past = await memory.load_past(user_id, remember) if memory else []
        ctx = CallContext(record, past)
        results = []
        for text in turns:
            res = await agent.run_text_turn(text, ctx)
            results.append(res)
            if memory and "forget_memory" in res.actions:
                await memory.forget(user_id, keep_call_id=record.call_id)
            if "end_call" in res.actions:
                break
        record.ended = True
        if memory:
            await memory.finish_call(record)
        out.append(results)
    return out


class Judge:
    """LLM judge via Ollama (a different, larger model than the default answerer when available)."""

    def __init__(self, spec: str, settings):
        self.spec = spec
        self.provider = None
        if spec.startswith("ollama:"):
            from voiceagent.llm.ollama_llm import OllamaProvider

            p = OllamaProvider(settings.llm.providers["ollama"])
            p.model = spec.split(":", 1)[1]
            ok, why = p.availability()
            if ok:
                self.provider = p
            else:
                print(f"judge unavailable ({why}); using word-overlap proxy only")

    async def ask(self, prompt: str) -> bool | None:
        from voiceagent.llm.base import Message

        if self.provider is None:
            return None
        text = "".join(
            [d async for d in self.provider.stream([Message("user", prompt)], JUDGE_SYSTEM, 5, 0.0)]
        )
        return parse_yes(text)
