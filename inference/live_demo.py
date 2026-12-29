"""Live webcam demo (Python/OpenCV desktop version; the browser app arrives in Phase 6).

Usage: python -m inference.live_demo [--lang isl] [--model DIR] [--camera 0] [--fp32]
Languages come from configs/lang/*.yaml (those whose model is exported); --model adds one more.
Keys: q quit, t switch language, l landmarks, d debug (FPS, latency), c clear,
v talk for 4 s (the reply is shown as signs in the corner).
Signer pauses -> sentence (local LLM, checked) -> spoken. --hindi shows the Hindi sentence.
Video stays on this machine; only landmarks reach the model.
"""

from __future__ import annotations

import argparse
import logging
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import yaml

from data import layout as L
from data.extract import HolisticExtractor
from inference.languages import Language, load_languages, load_recognizers
from inference.reverse import Reverse
from inference.sentence import SentenceBuilder
from inference.tts import speak
from inference.vocab_check import from_language_config

log = logging.getLogger("live_demo")
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GREEN, YELLOW, RED = (255, 255, 255), (80, 220, 80), (0, 215, 255), (60, 60, 255)


def guidance(bgr: np.ndarray, raw: np.ndarray) -> str | None:
    if float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean()) < 50:
        return "Too dark: add light in front of you"
    if np.isnan(raw[[L.POSE0 + 11, L.POSE0 + 12], 0]).any():
        return "Move back: both shoulders should be visible"
    if np.isnan(raw[L.LHAND0 : L.LHAND0 + 21, 0]).all() and np.isnan(raw[L.RHAND0 :, 0]).all():
        return "Hands not visible: raise your hands into the frame"
    return None


def draw_landmarks(img: np.ndarray, raw: np.ndarray) -> None:
    h, w = img.shape[:2]
    for i in L.SELECTED:
        x, y = raw[i, :2]
        if np.isfinite(x):
            # The display is mirrored, so mirror x when drawing.
            cv2.circle(
                img, (int((1 - x) * w), int(y * h)), 2, GREEN if i >= L.LHAND0 else YELLOW, -1
            )


def text(img: np.ndarray, s: str, org: tuple[int, int], scale: float = 0.7, color=WHITE) -> None:
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, 2, cv2.LINE_AA)


def open_camera(index: int) -> cv2.VideoCapture | None:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def _lang_cfg(code: str) -> dict:
    p = Path("configs/lang") / f"{code}.yaml"
    return yaml.safe_load(p.read_text()) if p.exists() else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="isl", help="language to start in")
    ap.add_argument("--model", help="extra model folder (model*.onnx, labels.json, card.json)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--no-speech", action="store_true", help="do not speak checked sentences")
    ap.add_argument(
        "--pause", type=float, default=1.5, help="seconds without a sign = sentence end"
    )
    ap.add_argument("--llm", default="qwen2.5:1.5b", help="Ollama model for sentences")
    ap.add_argument("--hindi", action="store_true", help="show the (experimental) Hindi sentence")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    langs = load_languages()
    if a.model:
        langs.append(Language("custom", a.model, Path(a.model)))
    recs, errors = load_recognizers(langs, int8=not a.fp32, threshold=a.threshold)
    names = {lang.code: lang.name for lang in langs}
    codes = list(recs)
    lang = a.lang if a.lang in recs else (codes[0] if codes else "")
    # Without any model, the camera and landmarks keep running so the failure is visible.
    banner = "" if recs else "No model loaded; showing landmarks only"
    if errors and recs:
        banner = "Not loaded: " + ", ".join(errors)
    checkers = {code: from_language_config(_lang_cfg(code), recs[code].clf.labels) for code in recs}
    sentence: list[str] = []
    builder = SentenceBuilder(model=a.llm, hindi=a.hindi)
    threading.Thread(target=builder.warm_up, daemon=True).start()
    shown = {"sign": "", "hear": ""}  # written by worker threads, drawn by the video loop
    reply: list[np.ndarray] = []  # sign frames answering the hearing person, shown in a corner
    rev = {code: Reverse(code) for code in recs}

    def finish(words: list[str]) -> None:  # runs off the video thread: LLM + speech
        s = builder.build(words)
        shown["sign"] = s.english + (f"  |  {s.hindi}" if s.hindi else "")
        log.info("glosses=%s sentence=%r source=%s hindi=%r", words, s.english, s.source, s.hindi)
        if not a.no_speech:
            speak(s.english)

    def listen(seconds: float = 4.0) -> None:  # hearing person's turn (push to talk: v)
        try:
            from inference.stt import record, transcribe
        except ImportError:
            shown["hear"] = "Speech input needs: uv sync --extra speech"
            return
        shown["hear"] = "Listening..."
        try:
            heard = transcribe(record(seconds))
            shown["hear"] = "Heard: " + (heard or "(nothing)")
            if heard and lang in rev and rev[lang].library:
                plan, frames = rev[lang](heard)
                shown["hear"] += "  ->  " + " ".join(plan)
                reply[:] = frames
        except Exception as e:  # no microphone permission, no device
            shown["hear"] = f"Microphone error: {type(e).__name__}"
        log.info("%s", shown["hear"])

    last_sign = time.time()
    extractor = HolisticExtractor()

    cap = open_camera(a.camera)
    history: deque[str] = deque(maxlen=8)
    show_lm, debug = True, False
    fps, t_prev, last_try, model_ms, lm_ms = 0.0, time.perf_counter(), 0.0, 0.0, 0.0
    while True:
        ok, frame = cap.read() if cap is not None else (False, None)
        if not ok or frame is None:
            img: np.ndarray = np.zeros((480, 640, 3), np.uint8)
            text(img, "Camera not available: reconnecting...", (20, 240), color=RED)
            if time.time() - last_try > 1.0:  # retry without crashing on disconnect
                last_try = time.time()
                if cap is not None:
                    cap.release()
                cap = open_camera(a.camera)
            cv2.imshow("Sign Language Interpreter", img)
            if cv2.waitKey(30) & 0xFF == ord("q"):
                break
            continue

        t0 = time.perf_counter()
        raw = extractor(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))  # unmirrored, as in training data
        lm_ms = (time.perf_counter() - t0) * 1000
        img = cv2.flip(frame, 1)
        if show_lm:
            draw_landmarks(img, raw)

        top3: list[tuple[str, float]] = []
        signing = False
        if lang:
            res = recs[lang].push(raw)
            top3, signing = res.top3, res.signing
            if res.model_ms:
                model_ms = res.model_ms
            checked = checkers[lang].check(res.top3) if res.accepted else None
            if res.accepted:
                last_sign = time.time()
                log.info(
                    "sign=%s conf=%.2f model_ms=%.1f checked=%s",
                    res.accepted.label,
                    res.accepted.confidence,
                    res.model_ms,
                    checked.word if checked else "(dropped: unsure)",
                )
            if checked:
                history.append(checked.word + ("*" if checked.changed else ""))
                sentence.append(checked.word)
            if sentence and time.time() - last_sign > a.pause:  # signer paused: say it
                threading.Thread(target=finish, args=(list(sentence),), daemon=True).start()
                sentence.clear()
                checkers[lang].reset()

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now

        hint = guidance(frame, raw)
        if banner:
            text(img, banner, (10, 25), 0.55, RED)
        if hint:
            text(img, hint, (10, 55), 0.6, YELLOW)
        if lang:
            text(img, names[lang], (10, 300), 0.6, YELLOW)
        if signing:
            cv2.circle(img, (620, 20), 10, RED, -1)
        for k, (lab, p) in enumerate(top3):
            y = 330 + k * 34
            cv2.rectangle(img, (10, y - 20), (10 + int(200 * p), y + 6), GREEN, -1)
            text(img, f"{lab}  {p:.0%}", (16, y), 0.65)
        text(img, " ".join(history), (10, 460), 0.8)
        if shown["sign"]:
            text(img, shown["sign"], (10, 430), 0.7, GREEN)
        if shown["hear"]:
            text(img, shown["hear"], (10, 115), 0.6, YELLOW)
        if reply:  # play the signed answer, one frame per loop, top-right corner
            small = cv2.resize(reply.pop(0), (200, 200))
            img[130:330, img.shape[1] - 210 : img.shape[1] - 10] = small
        if debug:
            text(
                img,
                f"FPS {fps:4.1f}  landmarks {lm_ms:4.1f} ms  model {model_ms:4.1f} ms",
                (10, 85),
                0.55,
                GREEN,
            )
        cv2.imshow("Sign Language Interpreter", img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("l"):
            show_lm = not show_lm
        if key == ord("d"):
            debug = not debug
        if key == ord("c"):
            history.clear()
            shown["sign"] = shown["hear"] = ""
        if key == ord("v") and shown["hear"] != "Listening...":
            threading.Thread(target=listen, daemon=True).start()
        if key == ord("t") and len(codes) > 1:
            lang = codes[(codes.index(lang) + 1) % len(codes)]
            recs[lang].segmenter.reset()
            log.info("language=%s", lang)

    if cap is not None:
        cap.release()
    extractor.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
