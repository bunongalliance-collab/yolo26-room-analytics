import os
import native_worker
from native_worker import replace_with_retry

def test_retries_then_succeeds(tmp_path, monkeypatch):
    src, dst = tmp_path / "a.tmp", tmp_path / "a.jpg"
    src.write_bytes(b"x")
    real = os.replace
    calls = {"n": 0}
    def flaky(a, b):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError("file in use")
        return real(a, b)
    monkeypatch.setattr(native_worker.os, "replace", flaky)
    assert replace_with_retry(src, dst, delay=0) is True
    assert dst.read_bytes() == b"x" and calls["n"] == 3

def test_gives_up_without_raising(tmp_path, monkeypatch):
    src, dst = tmp_path / "b.tmp", tmp_path / "b.jpg"
    src.write_bytes(b"y")
    def always(a, b):
        raise PermissionError("file in use")
    monkeypatch.setattr(native_worker.os, "replace", always)
    assert replace_with_retry(src, dst, attempts=3, delay=0) is False
