// Browser client: microphone -> AudioWorklet (16 kHz PCM16, 20 ms frames) -> WebSocket;
// agent audio frames -> a playback queue that can be flushed instantly on "interrupt".
"use strict";

const $ = (id) => document.getElementById(id);
const log = $("log");

function userId() {
  let id = localStorage.getItem("va_user_id");
  if (!id) {
    const bytes = new Uint8Array(12);
    crypto.getRandomValues(bytes);
    id = "web-" + Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
    localStorage.setItem("va_user_id", id);
  }
  return id;
}

$("userid").textContent = userId();
$("remember").checked = localStorage.getItem("va_remember") !== "false";

let ws = null;
let ctx = null;
let micStream = null;
let micNode = null;
let partialEl = null;
let lastAgentEl = null;
let lastEndpointAt = null;

// ---------------------------------------------------------------- playback queue
const player = {
  sources: new Set(),
  nextTime: 0,
  play(pcm16, sampleRate) {
    const f32 = new Float32Array(pcm16.length);
    for (let i = 0; i < pcm16.length; i++) f32[i] = pcm16[i] / 32768;
    const buf = ctx.createBuffer(1, f32.length, sampleRate); // the context resamples
    buf.copyToChannel(f32, 0);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    const start = Math.max(ctx.currentTime + 0.02, this.nextTime);
    src.start(start);
    this.nextTime = start + buf.duration;
    this.sources.add(src);
    src.onended = () => this.sources.delete(src);
  },
  flush() {
    for (const s of this.sources) {
      try { s.stop(); } catch (e) { /* already stopped */ }
    }
    this.sources.clear();
    this.nextTime = 0;
  },
};

// ---------------------------------------------------------------- UI helpers
function add(cls, text) {
  const el = document.createElement("div");
  el.className = "msg " + cls;
  el.textContent = text;
  log.appendChild(el);
  el.scrollIntoView({ block: "end" });
  return el;
}

function setState(s) {
  const el = $("state");
  el.textContent = s;
  el.className = "state " + s;
}

// ---------------------------------------------------------------- call
async function startCall() {
  $("call").disabled = true;
  ctx = new AudioContext();
  await ctx.audioWorklet.addModule("/web/capture-worklet.js");
  micStream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
  });
  const src = ctx.createMediaStreamSource(micStream);
  micNode = new AudioWorkletNode(ctx, "capture-processor");
  src.connect(micNode);

  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => {
    const hello = { type: "hello", user_id: userId(), remember: $("remember").checked };
    const resume = sessionStorage.getItem("va_call_id");
    if (resume) hello.call_id = resume;
    ws.send(JSON.stringify(hello));
    micNode.port.onmessage = (e) => { if (ws && ws.readyState === 1) ws.send(e.data); };
    $("hangup").disabled = false;
    $("text").disabled = false;
  };
  ws.onmessage = (e) => (typeof e.data === "string" ? onJson(JSON.parse(e.data)) : onAudio(e.data));
  ws.onclose = () => endCall(false);
}

function onAudio(buf) {
  const view = new DataView(buf);
  const sampleRate = view.getUint32(4, true);
  const pcm = new Int16Array(buf, 8);
  if (lastEndpointAt !== null) {
    $("latency").textContent = Math.round(performance.now() - lastEndpointAt) + " ms (client clock)";
    lastEndpointAt = null;
  }
  player.play(pcm, sampleRate);
}

function onJson(m) {
  switch (m.type) {
    case "hello":
      $("provider").textContent = m.provider;
      $("callid").textContent = m.call_id + (m.resumed ? " (resumed)" : "");
      sessionStorage.setItem("va_call_id", m.call_id);
      break;
    case "state":
      setState(m.state);
      if (m.state === "thinking") lastEndpointAt = performance.now();
      break;
    case "partial_transcript":
      if (!partialEl) partialEl = add("partial", "");
      partialEl.textContent = m.text;
      break;
    case "final_transcript":
      if (partialEl) { partialEl.remove(); partialEl = null; }
      add("user", m.text);
      lastAgentEl = null;
      break;
    case "agent_text":
      if (lastAgentEl && lastAgentEl.dataset.turn === String(m.turn)) {
        lastAgentEl.firstChild.textContent += " " + m.text;
      } else {
        lastAgentEl = add("agent", m.text);
        lastAgentEl.dataset.turn = String(m.turn);
      }
      break;
    case "citations":
      if (lastAgentEl && m.citations.length) {
        const c = document.createElement("div");
        c.className = "cites";
        c.textContent = "Sources: " + m.citations.map((x) => `${x.title} [${x.chunk_id}]`).join(", ");
        lastAgentEl.appendChild(c);
      }
      break;
    case "interrupt":
      player.flush();
      break;
    case "handoff":
      add("notice", "A human agent can take over this call (demo: no real transfer).");
      break;
    case "notice":
      if (m.kind === "forgotten") add("notice", "Previous call summaries deleted.");
      else if (m.kind === "busy") add("notice", m.text || "The service is busy.");
      else if (m.kind === "out_of_context") add("notice", "Outside what this assistant covers.");
      else if (m.kind === "blocked") add("notice", "This request was blocked.");
      break;
    case "error":
      add("notice", "Error: " + m.code);
      break;
  }
}

function endCall(sendEnd = true) {
  if (ws && sendEnd && ws.readyState === 1) {
    ws.send(JSON.stringify({ type: "end" }));
    sessionStorage.removeItem("va_call_id"); // a deliberate hang-up ends the call; no resume
  }
  if (micStream) micStream.getTracks().forEach((t) => t.stop());
  if (ctx) ctx.close();
  player.flush();
  ws = ctx = micStream = micNode = null;
  setState("idle");
  $("call").disabled = false;
  $("hangup").disabled = true;
  $("text").disabled = true;
}

$("call").onclick = () => startCall().catch((e) => { add("notice", "Could not start: " + e.message); endCall(false); });
$("hangup").onclick = () => endCall(true);
$("remember").onchange = () => {
  localStorage.setItem("va_remember", String($("remember").checked));
  if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: "remember", value: $("remember").checked }));
};
$("forget").onclick = async () => {
  const r = await fetch(`/users/${userId()}/memory`, { method: "DELETE" });
  add("notice", r.ok ? "Previous call summaries deleted." : "Could not delete memory.");
};
$("text").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && e.target.value.trim() && ws) {
    // the server echoes the text back as final_transcript
    ws.send(JSON.stringify({ type: "text", text: e.target.value.trim() }));
    e.target.value = "";
  }
});
