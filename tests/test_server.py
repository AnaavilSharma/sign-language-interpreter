import json
import os
from pathlib import Path

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

os.environ["SIGNBRIDGE_NO_APP"] = "1"

from data import layout as L  # noqa: E402
from data.manifest import read_manifest  # noqa: E402
from data.splits import make_split  # noqa: E402
from data.synthetic import generate_clip, make_signers, write_dataset  # noqa: E402
from inference.languages import Language  # noqa: E402
from models.export import export  # noqa: E402
from models.train import train  # noqa: E402
from server.app import create_app  # noqa: E402
from server.auth import hash_password, make_token, read_token  # noqa: E402
from server.db import connect  # noqa: E402


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory) -> Path:
    tmp = tmp_path_factory.mktemp("m")
    manifest = write_dataset(tmp / "lm", classes=3, signers=5, reps=4)
    split = tmp / "split.json"
    split.write_text(json.dumps(make_split(read_manifest(manifest), seed=0)))
    mcfg = tmp / "model.yaml"
    mcfg.write_text(yaml.safe_dump({"encoder": {"d_model": 32, "n_layers": 1, "n_heads": 2}}))
    run = train({"name": "t", "seed": 0, "manifest": str(manifest), "split": str(split),
                 "model": str(mcfg), "head": "syn", "max_len": 32, "batch_size": 16,
                 "epochs": 2, "lr": 3e-3, "weight_decay": 0.01, "warmup_epochs": 1,
                 "augment": False}, str(tmp / "runs"))  # fmt: skip
    export(run, tmp / "art")
    return tmp / "art"


@pytest.fixture()
def client(tmp_path, model_dir) -> TestClient:
    db = tmp_path / "t.db"
    c = connect(db)
    c.execute("INSERT INTO users VALUES ('ad', ?, 'admin')", (hash_password("correct horse 1"),))
    c.execute("INSERT INTO users VALUES ('rec', ?, 'recorder')", (hash_password("battery st 22"),))
    c.commit()
    app = create_app(str(db), [Language("syn", "Synthetic", model_dir)], str(tmp_path / "noweb"),
                     str(tmp_path / "rec"))  # fmt: skip
    return TestClient(app)


def _frames(n: int = 40) -> list[list[float | None]]:
    clip = generate_clip(0, make_signers(1)[0], np.random.default_rng(0))
    sel = clip[:, L.SELECTED, :2].reshape(len(clip), -1)
    return [[None if np.isnan(v) else float(v) for v in f] for f in sel[:n]]


def test_tokens_expire_and_reject_tampering() -> None:
    t = make_token("a", "admin")
    assert read_token(t)["u"] == "a"
    assert read_token(t[:-2] + "xx") is None
    assert read_token(make_token("a", "admin", ttl=-1)) is None


def test_languages_and_websocket_recognition(client) -> None:
    assert client.get("/api/languages").json()[0]["code"] == "syn"
    with client.websocket_connect("/ws/recognize/syn") as ws:
        ws.send_text(json.dumps({"pts": [0.0] * 3}))
        assert ws.receive_json() == {"error": "bad frame"}
        replies = []
        for f in _frames(60) + [[None] * (L.N_SEL * 2)] * 12:
            ws.send_text(json.dumps({"pts": f}))
            replies.append(ws.receive_json())
        assert any(r["signing"] for r in replies)
        assert any("top3" in r and r["top3"] for r in replies)


def test_sentence_falls_back_without_llm(client) -> None:
    r = client.post("/api/sentence", json={"lang": "syn", "words": ["where", "toilet"]}).json()
    assert r["english"] and r["source"] in ("llm", "fallback")
    too_many = client.post("/api/sentence", json={"lang": "syn", "words": ["x"] * 21})
    assert too_many.status_code == 422


def test_recording_needs_login_and_consent_and_can_be_deleted(client, tmp_path) -> None:
    body = {"lang": "syn", "signer_id": "S01", "gloss": "hello", "consent": True,
            "consent_statement": "I agree to my landmarks being stored.",
            "frames": _frames()}  # fmt: skip
    assert client.post("/api/recordings", json=body).status_code == 401
    tok = client.post("/api/login", json={"username": "rec", "password": "battery st 22"}).json()
    h = {"Authorization": f"Bearer {tok['token']}"}
    assert (
        client.post("/api/recordings", json={**body, "consent": False}, headers=h).status_code
        == 400
    )
    assert client.post("/api/recordings", json=body, headers=h).status_code == 200
    man = tmp_path / "rec" / "syn" / "manifest.csv"
    assert [s.signer_id for s in read_manifest(man)] == ["S01"]
    assert client.get("/api/admin/summary", headers=h).status_code == 403
    assert client.post("/api/login", json={"username": "ad", "password": "nope"}).status_code == 401
    at = client.post("/api/login", json={"username": "ad", "password": "correct horse 1"}).json()
    ha = {"Authorization": f"Bearer {at['token']}"}
    assert client.get("/api/admin/summary", headers=ha).json()["recordings"][0]["n"] == 1
    assert client.delete("/api/admin/signers/S01", headers=ha).json() == {"deleted_files": 1}
    assert read_manifest(man) == []
    assert not list((tmp_path / "rec" / "syn").rglob("*.npz"))


def test_feedback(client) -> None:
    fb = {"lang": "syn", "predicted": "a", "correct": "b", "top3": ["a", "b"]}
    assert client.post("/api/feedback", json=fb).json() == {"ok": True}


def test_websocket_works_on_a_real_uvicorn_server(tmp_path, model_dir) -> None:
    """TestClient fakes WebSockets; a real server needs a WebSocket library installed."""
    import socket
    import threading
    import time

    import uvicorn
    from websockets.sync.client import connect

    app = create_app(str(tmp_path / "t.db"), [Language("syn", "Synthetic", model_dir)],
                     str(tmp_path / "noweb"), str(tmp_path / "rec"))  # fmt: skip
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    try:
        with connect(f"ws://127.0.0.1:{port}/ws/recognize/syn") as ws:
            ws.send(json.dumps({"pts": _frames(1)[0]}))
            assert "signing" in json.loads(ws.recv())
    finally:
        server.should_exit = True


def test_websocket_resamples_timestamped_frames(client) -> None:
    with client.websocket_connect("/ws/recognize/syn") as ws:
        replies = []
        frames = _frames(60)[::2] + [[None] * (L.N_SEL * 2)] * 10  # a 12.5 FPS browser
        for i, f in enumerate(frames):
            ws.send_text(json.dumps({"pts": f, "t": i * 80.0}))
            replies.append(ws.receive_json())
        assert any(r["signing"] for r in replies)
        assert replies[-1]["fps"] == 12
