"""scripts/download_models.py aborts downloads larger than the pinned size + small margin."""

from __future__ import annotations

import importlib.util
import io

import pytest

from app.vision.paths import REPO_ROOT


def _dm():
    spec = importlib.util.spec_from_file_location("ctd_download_models_cap", REPO_ROOT / "scripts" / "download_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Resp(io.BytesIO):
    def __init__(self, body: bytes, length: str | None):
        super().__init__(body)
        self.headers = {} if length is None else {"Content-Length": length}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.read_upto = self.tell()
        self.close()


def _spec(dm, size=1000):
    return dm.ModelSpec("tiny.onnx", "https://example.invalid/tiny.onnx", size, "0" * 64, "x", True, "tiny", "1")


@pytest.mark.parametrize("declared", [True, False], ids=["content-length", "streamed"])
def test_oversized_download_aborted_and_nothing_written(tmp_path, monkeypatch, declared):
    dm = _dm()
    spec = _spec(dm)
    cap = dm.max_download_bytes(spec)
    assert spec.size < cap <= spec.size + 64 * 1024
    body = b"\0" * (cap + 10_000)
    served = _Resp(body, str(len(body)) if declared else None)
    monkeypatch.setattr(dm.urllib.request, "urlopen", lambda req, timeout: served)
    with pytest.raises(RuntimeError, match="aborted|Aborted"):
        dm.download(spec, tmp_path, allow_unpinned=True)
    assert not any(tmp_path.iterdir())  # no .part, no model
    if not declared:
        assert served.read_upto <= cap + 1  # stopped reading at the cap, not at EOF


def test_download_within_cap_still_verified(tmp_path, monkeypatch):
    dm = _dm()
    spec = _spec(dm)
    monkeypatch.setattr(dm.urllib.request, "urlopen", lambda req, timeout: _Resp(b"a" * spec.size, str(spec.size)))
    with pytest.raises(RuntimeError, match="failed verification"):  # right size, wrong hash
        dm.download(spec, tmp_path)
    assert not any(tmp_path.iterdir())
