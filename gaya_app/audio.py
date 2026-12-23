"""
audio.py
========
Generates a simple metronome (click-track) WAV at a chosen tempo.

The paper used three remixes of one real musical piece. We do not have those
recordings, so the interface plays a click track at the same BPM instead. It
reproduces the *tempo* variable only, not melody or timbre.
"""

from __future__ import annotations

import io
import wave

import numpy as np

SAMPLE_RATE = 22050


def _click(freq: float, duration: float = 0.06, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """A short decaying sine burst used as one metronome click."""
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    envelope = np.exp(-t * 60)
    return np.sin(2 * np.pi * freq * t) * envelope


def make_click_track(
    bpm: float,
    seconds: float = 30.0,
    beats_per_bar: int = 4,
    sample_rate: int = SAMPLE_RATE,
) -> bytes:
    """Return WAV bytes of a metronome at `bpm` lasting about `seconds`.

    The first beat of every bar is accented (higher pitch).

    Raises:
        ValueError: if bpm or seconds are not positive.
    """
    if bpm <= 0 or seconds <= 0:
        raise ValueError("bpm and seconds must be positive")

    total = int(seconds * sample_rate)
    signal = np.zeros(total, dtype=np.float64)
    beat_interval = 60.0 / bpm  # seconds between beats

    beat = 0
    while True:
        start = int(round(beat * beat_interval * sample_rate))
        if start >= total:
            break
        freq = 1500.0 if beat % beats_per_bar == 0 else 1000.0
        click = _click(freq, sample_rate=sample_rate)
        end = min(start + len(click), total)
        signal[start:end] += click[: end - start]
        beat += 1

    pcm = (np.clip(signal, -1, 1) * 0.6 * 32767).astype(np.int16)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return buffer.getvalue()


def count_beats(bpm: float, seconds: float) -> int:
    """Number of beats that fit in `seconds` (used for sanity checks)."""
    return int(np.ceil(seconds * bpm / 60.0))
