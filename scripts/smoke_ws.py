"""Smoke test against a running server: /health, then one call with a typed question over WebSocket.

python scripts/smoke_ws.py --url http://localhost:8000
Exits non-zero if the server is unhealthy, the call is not accepted, or no answer arrives.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import urllib.request


async def call(ws_url: str, question: str, timeout: float) -> dict:
    from websockets.asyncio.client import connect

    out = {"hello": None, "agent_text": [], "states": [], "audio_frames": 0, "turn_metrics": None}
    async with connect(ws_url, max_size=None) as ws:
        await ws.send(json.dumps({"type": "hello", "user_id": "smoke-test-user", "remember": False}))
        t0 = time.monotonic()
        asked = False
        while time.monotonic() - t0 < timeout:
            msg = await asyncio.wait_for(ws.recv(), timeout)
            if isinstance(msg, bytes):
                out["audio_frames"] += 1
                continue
            d = json.loads(msg)
            kind = d.get("type")
            if kind == "hello":
                out["hello"] = d
            elif kind == "state":
                out["states"].append(d["state"])
                if d["state"] == "listening" and not asked and out["agent_text"]:
                    await ws.send(json.dumps({"type": "text", "text": question}))
                    asked = True
            elif kind == "agent_text":
                out["agent_text"].append(d.get("text", ""))
            elif kind == "turn_metrics":
                out["turn_metrics"] = d
                break
            elif kind in ("error", "notice") and d.get("kind") == "busy":
                raise SystemExit(f"server busy: {d}")
        await ws.send(json.dumps({"type": "end"}))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--question", default="How much does a replacement SIM cost?")
    ap.add_argument("--wait", type=float, default=600, help="seconds to wait for /health")
    ap.add_argument("--timeout", type=float, default=120)
    args = ap.parse_args()
    t0 = time.time()
    health = None
    while time.time() - t0 < args.wait:
        try:
            with urllib.request.urlopen(args.url + "/health", timeout=5) as r:  # noqa: S310 - given URL
                health = json.loads(r.read())
                break
        except OSError:
            time.sleep(2)
    if health is None:
        sys.exit("server not healthy")
    print("health:", json.dumps({k: health.get(k) for k in ("status", "degraded", "llm", "models")}))
    ws_url = args.url.replace("http", "ws", 1) + "/ws"
    out = asyncio.run(call(ws_url, args.question, args.timeout))
    tm = out["turn_metrics"] or {}
    print(f"route={tm.get('route')} audio_frames={out['audio_frames']} reply={out['agent_text'][1:]}")
    if not out["hello"] or not tm or tm.get("route") not in ("answer", "no_answer", "out_of_context"):
        sys.exit("smoke failed")
    print("smoke ok")


if __name__ == "__main__":
    main()
