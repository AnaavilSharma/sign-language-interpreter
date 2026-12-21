"""Sign Language Interpreter local server: the browser sends landmarks (never video), gets
signs, sentences, speech, transcriptions and reverse-channel sign animations back.

Run: uv run uvicorn server.app:app --port 8000      (then open http://localhost:8000)
Settings (environment, see .env.example): SIGNBRIDGE_SECRET, SIGNBRIDGE_DB, OLLAMA_URL, LLM_MODEL.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import yaml
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile, WebSocket
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.websockets import WebSocketDisconnect

from data import layout as L
from data.manifest import Sample, append_samples, read_manifest, save_landmarks
from data.preprocess import normalize
from inference.languages import Language, load_languages
from inference.pipeline import LiveRecognizer, OnnxClassifier, Resampler
from inference.reverse import Reverse
from inference.sentence import SentenceBuilder
from inference.tts import synthesize
from inference.vocab_check import from_language_config
from server.auth import check_password, make_token, read_token
from server.db import connect, now

N_PTS = L.N_SEL * 2  # the browser sends only the 73 points the model uses, x and y


class SentenceIn(BaseModel):
    lang: str = Field(max_length=16)
    words: list[Annotated[str, Field(max_length=40)]] = Field(max_length=20)


class TextIn(BaseModel):
    lang: str = Field(default="isl", max_length=16)
    text: str = Field(max_length=300)


class LoginIn(BaseModel):
    username: str = Field(max_length=64)
    password: str = Field(max_length=256)


class FeedbackIn(BaseModel):
    lang: str = Field(max_length=16)
    predicted: str = Field(max_length=40)
    correct: str = Field(max_length=40)
    top3: list[Annotated[str, Field(max_length=40)]] = Field(default=[], max_length=3)


class RecordingIn(BaseModel):
    lang: str = Field(max_length=16)
    signer_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,32}$")
    gloss: str = Field(min_length=1, max_length=40)
    consent: bool
    consent_statement: str = Field(min_length=10, max_length=500)
    frames: list[list[float | None]] = Field(min_length=8, max_length=300)


def _lang_cfg(code: str) -> dict[str, Any]:
    p = Path(f"configs/lang/{code}.yaml")
    return yaml.safe_load(p.read_text()) if p.exists() else {}


def to_raw(pts: list[float | None]) -> np.ndarray:
    if len(pts) != N_PTS:
        raise ValueError(f"expected {N_PTS} numbers")
    raw = np.full((L.N_RAW, 3), np.nan, np.float32)
    a = np.array([np.nan if v is None else v for v in pts], np.float32).reshape(L.N_SEL, 2)
    raw[L.SELECTED, :2] = a
    return raw


def create_app(
    db_path: str = os.environ.get("SIGNBRIDGE_DB", "cache/signbridge.db"),
    languages: list[Language] | None = None,
    web_dir: str = "web/dist",
    recordings_dir: str = "cache/landmarks/recorded",
) -> FastAPI:
    app = FastAPI(title="Sign Language Interpreter", docs_url=None, redoc_url=None)
    db = connect(db_path)
    classifiers: dict[str, OnnxClassifier] = {}
    names: dict[str, str] = {}
    for lang in languages if languages is not None else load_languages():
        try:
            clf = OnnxClassifier(lang.artifact)
            clf.warm_up()
            classifiers[lang.code], names[lang.code] = clf, lang.name
        except Exception:  # a language without an exported model is simply not offered
            pass
    llm = SentenceBuilder(
        model=os.environ.get("LLM_MODEL", "qwen2.5:1.5b"),
        url=os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/chat",
    )
    reverses: dict[str, Reverse] = {}

    def user(authorization: str = Header(default="")) -> dict:
        tok = read_token(authorization.removeprefix("Bearer "))
        if tok is None:
            raise HTTPException(401, "log in again")
        return tok

    def admin(u: dict = Depends(user)) -> dict:  # noqa: B008
        if u["r"] != "admin":
            raise HTTPException(403, "admins only")
        return u

    @app.get("/api/languages")
    def languages_() -> list[dict]:
        out = []
        for code, clf in classifiers.items():
            cfg = _lang_cfg(code)
            out.append({"code": code, "name": names[code], "signs": clf.labels,
                        "vocabulary": cfg.get("demo_vocabulary", [])})  # fmt: skip
        return out

    @app.websocket("/ws/recognize/{lang}")
    async def recognize(ws: WebSocket, lang: str) -> None:
        await ws.accept()
        if lang not in classifiers:
            await ws.close(code=4404)
            return
        rec = LiveRecognizer(classifiers[lang])
        resample = Resampler(25.0)  # INCLUDE and the Kaggle ASL data are 25-30 FPS
        last_t, fps = None, 0.0
        check = from_language_config(_lang_cfg(lang), classifiers[lang].labels)
        try:
            while True:
                msg = json.loads(await ws.receive_text())
                if msg.get("reset"):
                    rec.segmenter.reset()
                    check.reset()
                    continue
                try:
                    raw = to_raw(msg["pts"])
                    t = float(msg["t"]) if "t" in msg else None
                except (KeyError, ValueError, TypeError):
                    await ws.send_json({"error": "bad frame"})
                    continue
                if t is not None and last_t is not None and 0 < t - last_t < 1000:
                    fps = 0.9 * fps + 0.1 * 1000 / (t - last_t) if fps else 1000 / (t - last_t)
                last_t = t
                out: dict[str, Any] = {"signing": rec.segmenter.active, "top3": rec.top3,
                                       "fps": round(fps)}  # fmt: skip
                # Without a timestamp, assume the client already sends at the native rate.
                for frame in resample.push(t, raw) if t is not None else [raw]:
                    res = rec.push(frame, time.time())
                    out.update(signing=res.signing, top3=res.top3)
                    if res.accepted:
                        c = check.check(res.top3)
                        out["model_ms"] = round(res.model_ms, 2)
                        out["word"] = c.word if c else None
                        out["changed"] = bool(c and c.changed)
                await ws.send_json(out)
        except WebSocketDisconnect:
            return

    @app.post("/api/sentence")
    def sentence(body: SentenceIn) -> dict:
        s = llm.build(body.words)
        return {"english": s.english, "hindi": s.hindi, "source": s.source}

    @app.post("/api/speak")
    def speak(body: TextIn) -> Response:
        with tempfile.TemporaryDirectory() as d:
            wav = Path(d) / "s.wav"
            if not synthesize(body.text, wav):
                return Response(status_code=204)  # browser falls back to its own voice
            return Response(wav.read_bytes(), media_type="audio/wav")

    @app.post("/api/transcribe")
    def transcribe_(audio: UploadFile = File(...)) -> dict:  # noqa: B008
        try:
            from inference.stt import transcribe
        except ImportError:
            raise HTTPException(501, "speech input needs: uv sync --extra speech") from None
        data = audio.file.read(10_000_000)  # 10 MB cap; audio is processed, never stored
        with tempfile.NamedTemporaryFile(suffix=".webm") as f:
            f.write(data)
            f.flush()
            return {"text": transcribe(f.name)}

    @app.post("/api/reverse")
    def reverse(body: TextIn) -> dict:
        if body.lang not in reverses:
            reverses[body.lang] = Reverse(body.lang)
        r = reverses[body.lang]
        plan, _ = r.t2g.convert(body.text)
        items: list[dict[str, Any]] = []
        for it in plan:
            if it.startswith("#"):
                items.append({"spell": it[1:]})
            elif it in r.library:
                f = normalize(r.library[it]).reshape(len(r.library[it]), -1)
                frames = [[None if np.isnan(v) else round(float(v), 3) for v in fr] for fr in f]
                items.append({"sign": it, "frames": frames})  # 146 numbers a frame; None = hidden
        return {"plan": plan, "items": items}

    @app.post("/api/feedback")
    def feedback(body: FeedbackIn) -> dict:
        db.execute(
            "INSERT INTO feedback (ts, lang, predicted, correct, top3) VALUES (?, ?, ?, ?, ?)",
            (now(), body.lang, body.predicted, body.correct, json.dumps(body.top3)),
        )
        db.commit()
        return {"ok": True}

    @app.post("/api/login")
    def login(body: LoginIn) -> dict:
        row = db.execute("SELECT * FROM users WHERE username = ?", (body.username,)).fetchone()
        if row is None or not check_password(body.password, row["pw_hash"]):
            raise HTTPException(401, "wrong username or password")
        return {"token": make_token(row["username"], row["role"]), "role": row["role"]}

    @app.post("/api/recordings")
    def record(body: RecordingIn, u: dict = Depends(user)) -> dict:  # noqa: B008
        if not body.consent:
            raise HTTPException(400, "consent is required before recording")
        try:
            arr = np.stack([to_raw(f) for f in body.frames])
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        if (
            db.execute(
                "SELECT 1 FROM consent WHERE signer_id = ? AND withdrawn IS NULL", (body.signer_id,)
            ).fetchone()
            is None
        ):
            db.execute(
                "INSERT INTO consent (ts, signer_id, lang, recorded_by, statement) "
                "VALUES (?, ?, ?, ?, ?)",
                (now(), body.signer_id, body.lang, u["u"], body.consent_statement),
            )
        out = Path(recordings_dir) / body.lang
        rel = f"{body.signer_id}/{body.gloss.replace(' ', '_')}_{int(now() * 1000)}.npz"
        save_landmarks(out, rel, arr)  # landmarks only: no video ever reaches the server
        row = Sample(rel.replace("/", "__"), rel, body.lang, body.gloss.lower(),
                     body.signer_id, "recorder", "consented", len(arr))  # fmt: skip
        append_samples(out / "manifest.csv", [row])
        db.execute(
            "INSERT INTO recordings (ts, signer_id, lang, gloss, path) VALUES (?, ?, ?, ?, ?)",
            (now(), body.signer_id, body.lang, body.gloss, str(out / rel)),
        )
        db.commit()
        return {"saved": rel}

    @app.get("/api/admin/summary")
    def summary(_: dict = Depends(admin)) -> dict:  # noqa: B008
        fb = db.execute(
            "SELECT lang, predicted, correct, COUNT(*) n FROM feedback WHERE predicted != correct "
            "GROUP BY lang, predicted, correct ORDER BY n DESC LIMIT 20"
        ).fetchall()
        rec = db.execute(
            "SELECT signer_id, lang, COUNT(*) n FROM recordings GROUP BY signer_id, lang"
        ).fetchall()
        total = db.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
        return {"feedback_total": total, "confusions": [dict(r) for r in fb],
                "recordings": [dict(r) for r in rec]}  # fmt: skip

    @app.delete("/api/admin/signers/{signer_id}")
    def delete_signer(signer_id: str, _: dict = Depends(admin)) -> dict:  # noqa: B008
        """Deletion on request: removes the signer's landmark files and marks consent withdrawn."""
        rows = db.execute(
            "SELECT path FROM recordings WHERE signer_id = ?", (signer_id,)
        ).fetchall()
        for r in rows:
            Path(r["path"]).unlink(missing_ok=True)
        db.execute("DELETE FROM recordings WHERE signer_id = ?", (signer_id,))
        db.execute("UPDATE consent SET withdrawn = ? WHERE signer_id = ?", (now(), signer_id))
        db.commit()
        for m in Path(recordings_dir).glob("*/manifest.csv"):  # drop them from training data too
            keep = [x for x in read_manifest(m) if x.signer_id != signer_id]
            m.unlink()
            append_samples(m, keep)
        return {"deleted_files": len(rows)}

    mp_task = Path("assets/mediapipe/holistic_landmarker.task")

    @app.get("/models/holistic_landmarker.task")
    def holistic() -> FileResponse:
        return FileResponse(mp_task)

    if Path(web_dir).exists():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    return app


app = create_app() if os.environ.get("SIGNBRIDGE_NO_APP") != "1" else FastAPI()
