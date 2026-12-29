import socket
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import data.download_kaggle_asl_subset as dl
from data import layout as L
from data.manifest import load_landmarks


def test_choose_signs_by_count_or_name() -> None:
    rows = [{"sign": s} for s in ["tv"] * 3 + ["dog"] * 3 + ["cat"] * 2 + ["zoo"]]
    assert dl.choose_signs(rows, 2) == {"dog", "tv"}
    assert dl.choose_signs(rows, 9, ["zoo"]) == {"zoo"}
    with pytest.raises(ValueError):
        dl.choose_signs(rows, 1, ["hello"])


def test_job_keeps_only_model_points_and_cleans_up(tmp_path: Path, monkeypatch) -> None:
    def fake_fetch(member: str, tmp: Path) -> Path:
        d = tmp / "dl"
        d.mkdir()
        rows = {
            "frame": [0, 0],
            "type": ["face", "right_hand"],
            "landmark_index": [1, 0],
            "x": [0.1, 0.5],
            "y": [0.1, 0.5],
            "z": [0.0, 0.0],
        }
        pq.write_table(pa.table(rows), d / "1.parquet")
        return d / "1.parquet"

    monkeypatch.setattr(dl, "fetch", fake_fetch)
    n = dl._job("train_landmark_files/7/1.parquet", tmp_path / "out", "7/1.npz", tmp_path)
    arr = load_landmarks(tmp_path / "out", "7/1.npz")
    assert n == 1
    assert arr[0, L.RHAND0, 0] == pytest.approx(0.5)
    assert np.isnan(arr[0, L.FACE0 + 1, 0])  # face point 1 is not one the model uses
    assert not (tmp_path / "dl").exists()


def test_fetch_retries_network_errors_but_not_refusals(tmp_path: Path, monkeypatch) -> None:
    calls = []

    class Api:
        def competition_download_file(self, comp, member, path, quiet, unzip):
            calls.append(member)
            if member == "refused":
                err = OSError("403")
                err.response = type("R", (), {"status_code": 403})()  # type: ignore[attr-defined]
                raise err
            if len(calls) < 3:
                raise ConnectionError("dns down")
            (Path(path) / "x.parquet").write_bytes(b"")

    monkeypatch.setattr(dl, "_api", lambda: Api())
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)
    assert dl.fetch("ok", tmp_path).name == "x.parquet"
    assert len(calls) == 3
    with pytest.raises(OSError):
        dl.fetch("refused", tmp_path)
    assert calls.count("refused") == 1


def test_fetch_waits_through_rate_limiting(tmp_path: Path, monkeypatch) -> None:
    calls = []

    class Api:
        def competition_download_file(self, comp, member, path, quiet, unzip):
            calls.append(member)
            if len(calls) < 3:
                err = OSError("429")
                err.response = type("R", (), {"status_code": 429 if len(calls) == 1 else 404})()  # type: ignore[attr-defined]
                raise err
            (Path(path) / "x.parquet").write_bytes(b"")

    monkeypatch.setattr(dl, "_api", lambda: Api())
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)
    assert dl.fetch("ok", tmp_path).name == "x.parquet"
    assert len(calls) == 3


def test_a_silent_server_times_out_instead_of_hanging(monkeypatch) -> None:
    requests = pytest.importorskip("requests")  # comes with the kaggle client, not our own deps
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", requests.adapters.HTTPAdapter.send)
    dl.limit_waits(0.2)
    with socket.create_server(("127.0.0.1", 0)) as s, pytest.raises(requests.ReadTimeout):
        requests.Session().get(f"http://127.0.0.1:{s.getsockname()[1]}", timeout=None)
