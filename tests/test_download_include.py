import io

from data import download_include as d


class FakeResp(io.BytesIO):
    def __init__(self, data: bytes, status: int, fail_after: int | None = None) -> None:
        super().__init__(data)
        self.status, self.fail_after, self.sent = status, fail_after, 0

    def read(self, n: int = -1) -> bytes:  # type: ignore[override]
        if self.fail_after is not None and self.sent >= self.fail_after:
            raise TimeoutError("read timed out")
        chunk = super().read(min(n, 4))
        self.sent += len(chunk)
        return chunk

    def __exit__(self, *a: object) -> None:
        pass


def test_fetch_resumes_after_a_dropped_connection(tmp_path, monkeypatch) -> None:
    data = b"0123456789abcdef"
    calls = []

    def urlopen(req, timeout):
        rng = req.get_header("Range")
        calls.append(rng)
        if rng is None:
            return FakeResp(data, 200, fail_after=8)  # connection drops after 8 bytes
        start = int(rng.split("=")[1].rstrip("-"))
        return FakeResp(data[start:], 206)

    monkeypatch.setattr(d.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(d.time, "sleep", lambda s: None)
    dst = tmp_path / "x.zip"
    d.fetch("http://example.invalid/x.zip", dst, len(data))
    assert dst.read_bytes() == data
    assert calls == [None, "bytes=8-"]


def test_fetch_restarts_if_server_ignores_range(tmp_path, monkeypatch) -> None:
    data = b"abcdefgh"
    dst = tmp_path / "x.zip"
    dst.write_bytes(b"abXX")  # stale partial file
    monkeypatch.setattr(d.urllib.request, "urlopen", lambda req, timeout: FakeResp(data, 200))
    d.fetch("http://example.invalid/x.zip", dst, len(data))
    assert dst.read_bytes() == data
