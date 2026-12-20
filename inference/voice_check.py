"""End-to-end check of the voice path without a camera, with timings.

Signs (as the recogniser would report them) -> vocabulary check -> LLM sentence -> Piper speech
-> whisper transcription of that speech (a loop-back test that the audio is intelligible).
Usage: python -m inference.voice_check
Needs: Ollama running, scripts/get_voices.sh, uv sync --extra speech.
"""

from __future__ import annotations

import tempfile
import time

from inference.sentence import SentenceBuilder
from inference.stt import transcribe
from inference.tts import synthesize
from inference.vocab_check import VocabChecker

CASES = [
    [[("where", 0.9)], [("towel", 0.45), ("toilet", 0.40)]],  # close call: context fixes it
    [[("you", 0.8)], [("name", 0.7)], [("what", 0.9)]],
    [[("hello", 0.9)], [("doctor", 0.1)]],  # unsure sign is dropped
    [[("tomorrow", 0.9)], [("come", 0.8)], [("again", 0.8)]],  # LLM may not invent content
]


def main() -> None:
    vc = VocabChecker(
        {
            "where",
            "toilet",
            "towel",
            "you",
            "name",
            "what",
            "hello",
            "doctor",
            "tomorrow",
            "come",
            "again",
        },
        phrases=["where | toilet", "you | name | what"],
    )
    b = SentenceBuilder()
    b.warm_up()
    for case in CASES:
        vc.reset()
        t0 = time.perf_counter()
        words = [c.word for c in (vc.check(cands) for cands in case) if c]
        t1 = time.perf_counter()
        s = b.build(words)
        t2 = time.perf_counter()
        with tempfile.TemporaryDirectory() as d:
            ok = synthesize(s.english, f"{d}/s.wav")
            t3 = time.perf_counter()
            heard = transcribe(f"{d}/s.wav") if ok else "(no voice)"
        print(
            f"{' '.join(c[0][0] for c in case):24} -> checked {words} -> {s.english!r} [{s.source}]"
            f" -> heard {heard!r}\n    check {(t1 - t0) * 1e3:.2f} ms,"
            f" sentence {(t2 - t1) * 1e3:.0f} ms, speech {(t3 - t2) * 1e3:.0f} ms"
        )


if __name__ == "__main__":
    main()
