"""FastAPI / Starlette WebSocket transport."""

from __future__ import annotations

import json

from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState

from voiceagent.transport.base import Incoming, Transport, pack_audio


class WebSocketTransport(Transport):
    name = "websocket"

    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.closed = False

    async def receive(self) -> Incoming:
        if self.closed:
            return Incoming(closed=True)
        try:
            msg = await self.ws.receive()
        except (WebSocketDisconnect, RuntimeError):
            self.closed = True
            return Incoming(closed=True)
        if msg.get("type") == "websocket.disconnect":
            self.closed = True
            return Incoming(closed=True)
        if msg.get("bytes") is not None:
            return Incoming(audio=msg["bytes"])
        text = msg.get("text")
        if text is None:
            return Incoming()
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return Incoming(message={"type": "invalid"})
        return Incoming(message=data if isinstance(data, dict) else {"type": "invalid"})

    async def send_json(self, message: dict) -> None:
        if self.closed or self.ws.application_state != WebSocketState.CONNECTED:
            return
        try:
            await self.ws.send_text(json.dumps(message, ensure_ascii=False))
        except (WebSocketDisconnect, RuntimeError):
            self.closed = True

    async def send_audio(self, seq: int, sample_rate: int, pcm: bytes) -> None:
        if self.closed or self.ws.application_state != WebSocketState.CONNECTED:
            return
        try:
            await self.ws.send_bytes(pack_audio(seq, sample_rate, pcm))
        except (WebSocketDisconnect, RuntimeError):
            self.closed = True

    async def close(self, code: int = 1000) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            await self.ws.close(code)
        except RuntimeError:
            pass
