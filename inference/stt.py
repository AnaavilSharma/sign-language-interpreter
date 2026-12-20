"""Offline speech-to-text for the hearing side (faster-whisper, MIT; model weights MIT).

Usage: python -m inference.stt [--seconds 5] [--wav FILE] [--model small] [--lang en]
Install: uv sync --extra speech. The model downloads once (base: ~145 MB) and runs on CPU int8.
Audio stays on the device.
"""

from __future__ import annotations

import argparse
import time
from functools import lru_cache

import numpy as np

RATE = 16000


@lru_cache(maxsize=2)
def _model(size: str):  # type: ignore[no-untyped-def]
    from faster_whisper import WhisperModel

    return WhisperModel(size, device="cpu", compute_type="int8")


def transcribe(audio: np.ndarray | str, size: str = "base", lang: str | None = "en") -> str:
    """audio: 16 kHz mono float32 samples, or a path to an audio file. lang None = auto (en/hi)."""
    segs, _ = _model(size).transcribe(audio, language=lang, beam_size=1, vad_filter=True)
    return " ".join(s.text.strip() for s in segs).strip()


def record(seconds: float) -> np.ndarray:
    import sounddevice as sd

    audio = sd.rec(int(seconds * RATE), samplerate=RATE, channels=1, dtype="float32")
    sd.wait()
    return np.asarray(audio[:, 0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--wav", help="transcribe a file instead of the microphone")
    ap.add_argument("--model", default="base", help="tiny, base, small (larger = better, slower)")
    ap.add_argument("--lang", default="en", help="en, hi, or auto")
    a = ap.parse_args()
    lang = None if a.lang == "auto" else a.lang
    _model(a.model)  # load before recording so the timing below is transcription only
    src: np.ndarray | str = a.wav or record(a.seconds)
    t = time.perf_counter()
    text = transcribe(src, a.model, lang)
    print(f"{text!r}  ({(time.perf_counter() - t) * 1000:.0f} ms)")


if __name__ == "__main__":
    main()
