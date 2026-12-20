"""Offline text-to-speech that never blocks the caller.

Piper (natural voices) when a voice file is present, otherwise the system voice (macOS `say`,
Linux `espeak-ng`). Piper 1.9 is GPL-3.0, so it runs as a separate program through `uvx`, never
imported into this MIT code base (docs/DECISIONS.md D24). About 0.4 s to synthesise a sentence.
Voices: scripts/get_voices.sh (English voice: LJSpeech, public domain).
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

VOICES = {
    "en": Path("assets/voices/en_US-ljspeech-medium.onnx"),
    "hi": Path("assets/voices/hi_IN-pratham-medium.onnx"),  # opt-in, CC BY-NC-SA
}
_PLAY = "afplay" if platform.system() == "Darwin" else "aplay"
_lock = threading.Lock()  # one sentence at a time, in order


def _piper_cmd(voice: Path, wav: str) -> list[str]:
    return ["uvx", "-q", "-p", "3.12", "--from", "piper-tts", "piper", "-m", str(voice), "-f", wav]


def _say(text: str, lang: str) -> None:
    voice = VOICES.get(lang)
    with _lock:
        if voice and voice.exists() and shutil.which("uvx") and shutil.which(_PLAY):
            with tempfile.TemporaryDirectory() as d:
                wav = f"{d}/s.wav"
                r = subprocess.run(_piper_cmd(voice, wav), input=text.encode(), capture_output=True)
                if r.returncode == 0:
                    subprocess.run([_PLAY, wav], capture_output=True)
                    return
        cmd = "say" if platform.system() == "Darwin" else "espeak-ng"
        if shutil.which(cmd):
            subprocess.run([cmd, text], capture_output=True)


def speak(text: str, lang: str = "en") -> threading.Thread | None:
    """Speak in the background; returns the thread (join it only in tests or scripts)."""
    text = text.strip()
    if not text:
        return None
    t = threading.Thread(target=_say, args=(text[:300], lang), daemon=True)
    t.start()
    return t


def synthesize(text: str, wav: str | Path, lang: str = "en") -> bool:
    """Write speech to a wav file with Piper (used by tests and the reverse-channel check)."""
    voice = VOICES.get(lang)
    if not (voice and voice.exists() and shutil.which("uvx")):
        return False
    r = subprocess.run(_piper_cmd(voice, str(wav)), input=text.encode(), capture_output=True)
    return r.returncode == 0
