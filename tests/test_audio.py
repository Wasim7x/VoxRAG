"""VAD, endpointer, barge-in detector, noise mixing and the call state machine on synthetic audio."""

from __future__ import annotations

import numpy as np
import pytest

from tests.audio_utils import concat, silence, speech
from voiceagent.audio.endpointing import BargeInDetector, Endpointer
from voiceagent.audio.noise import NOISE_KINDS, make_noise, measured_snr, mix_at_snr
from voiceagent.audio.vad import EnergyVAD
from voiceagent.state_machine import CallState, InvalidTransition, StateMachine


def run(audio: np.ndarray, **kw) -> list:
    ep = Endpointer(EnergyVAD(), **kw)
    events = []
    for i in range(0, len(audio), 320):  # 20 ms frames like the browser
        events += ep.push(audio[i : i + 320])
    return events


def test_energy_vad_separates_speech_and_silence():
    v = EnergyVAD()
    assert v.prob(speech(32)[:512]) > 0.9
    assert v.prob(silence(32)[:512]) < 0.1


def test_single_utterance_start_and_end():
    ev = run(concat(silence(500), speech(1200), silence(1000)), hangover_ms=400, min_speech_ms=200)
    assert [e.kind for e in ev] == ["start", "end"]
    end = ev[1]
    assert abs(end.speech_start - 0.5) < 0.05
    assert abs(end.speech_end - 1.7) < 0.05  # true end as the VAD saw it
    assert 0.38 <= end.t - end.speech_end <= 0.45  # decided one hangover later
    assert len(end.audio) / 16000 >= 1.2  # pre-roll keeps the onset


@pytest.mark.parametrize("pause_ms,expected_utterances", [(150, 1), (300, 1), (600, 2), (1000, 2)])
def test_pauses_shorter_than_hangover_do_not_split(pause_ms, expected_utterances):
    audio = concat(silence(300), speech(800), silence(pause_ms), speech(800), silence(1000))
    ev = run(audio, hangover_ms=400, min_speech_ms=200)
    assert sum(e.kind == "end" for e in ev) == expected_utterances


@pytest.mark.parametrize("blip_ms", [32, 64, 128])
def test_short_blips_and_clicks_are_ignored(blip_ms):
    audio = concat(silence(300), speech(blip_ms), silence(800))
    assert run(audio, min_speech_ms=200) == []


def test_click_impulse_is_ignored():
    audio = silence(1000)
    audio[8000:8010] = 0.9
    assert run(audio) == []


def test_max_utterance_forces_end():
    ev = run(concat(speech(3000), silence(200)), max_utterance_s=1.0)
    ends = [e for e in ev if e.kind == "end"]
    assert ends and ends[0].forced


def test_barge_in_detector_needs_minimum_duration():
    d = BargeInDetector(threshold=0.6, min_speech_ms=160)
    fired = [d.push(0.9, i * 0.032) for i in range(4)]
    assert fired == [None, None, None, None]
    assert d.push(0.9, 4 * 0.032) == 0.0  # fifth window (160 ms) fires with the onset time
    d.reset()
    assert [d.push(p, 0) for p in (0.9, 0.9, 0.2, 0.9, 0.9)] == [None] * 5


@pytest.mark.parametrize("kind", NOISE_KINDS)
@pytest.mark.parametrize("snr", [20, 10, 5, 0])
def test_mix_at_snr_hits_target(kind, snr):
    rng = np.random.default_rng(1)
    clean = speech(2000, amp=0.1)
    noise = make_noise(kind, len(clean), rng, speech=[speech(700, 300), speech(900, 180)])
    mixed = mix_at_snr(clean, noise, snr)
    assert abs(measured_snr(clean, mixed) - snr) < 0.2


def test_state_machine_cycle_and_invalid():
    seen = []
    sm = StateMachine(on_change=lambda a, b: seen.append(b))
    for s in (CallState.LISTENING, CallState.THINKING, CallState.SPEAKING, CallState.LISTENING):
        sm.to(s)
    assert seen == [CallState.LISTENING, CallState.THINKING, CallState.SPEAKING, CallState.LISTENING]
    sm.to(CallState.ENDED)
    with pytest.raises(InvalidTransition):
        sm.to(CallState.LISTENING)
