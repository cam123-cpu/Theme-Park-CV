"""Regression tests for the round-2 API hardening review (DNS rebinding on HTTP, CSRF via
simple requests, body caps, blocking verify, upload filename decoding, 500 headers, unbounded
query ints, X-Forwarded-For spoofing, YAML robustness, misc).

The review's repro scripts (wb_api/scripts/0*.py, 1*.py) are replayed here against TestClient.
"""

from __future__ import annotations

import asyncio
import os
import re
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.api import routes_runs
from app.api.routes_video import _canonical, content_disposition, uploads_in_use
from app.api.security import (
    MAX_JSON_BODY_BYTES,
    client_key,
    csp_for,
    default_rules,
    host_name,
    origin_allowed_for,
)
from app.config.loader import ConfigError, load_ride_config, safe_yaml_load
from app.main import AppSettings, create_app
from app.runtime import factories
from tests.api.fakes import FakeFactory

JSON = {"content-type": "application/json"}
EVIL = "http://evil.example"


def _app(tmp_path, factory=None, dist=None, **kw):
    settings = AppSettings(
        db_path=":memory:",
        autostart=False,
        loop_enabled=False,
        factory=factory or FakeFactory(),
        upload_dir=tmp_path / "uploads",
        frontend_dist=dist or tmp_path / "nodist",
        **kw,
    )
    return create_app(settings)


def _client(tmp_path, base_url="http://localhost:8000", **kw) -> TestClient:
    return TestClient(_app(tmp_path, **kw), base_url=base_url, raise_server_exceptions=False)


def _err(resp, status: int, code: str | None = None) -> dict:
    assert resp.status_code == status, resp.text
    body = resp.json()
    if code:
        assert body["error"]["code"] == code, body
    return body["error"]


def _sim(c: TestClient) -> str:
    r = c.post("/api/runs", json={"mode": "SIMULATOR"})
    assert r.status_code == 201, r.text
    return r.json()["run_id"]


def _multipart(disposition: bytes, data: bytes = b"\1" * 100) -> tuple[bytes, dict[str, str]]:
    b = b"XbOuNdArYx"
    body = (
        b"--" + b + b"\r\nContent-Disposition: " + disposition + b"\r\nContent-Type: video/mp4\r\n\r\n"
        + data + b"\r\n--" + b + b"--\r\n"
    )
    return body, {"content-type": "multipart/form-data; boundary=XbOuNdArYx"}


# ===================================================== 1 HIGH: Host allow-list (DNS rebinding)
def test_host_header_allow_list_http(tmp_path):
    with _client(tmp_path, allowed_hosts=[]) as c:
        for host in ("localhost:8000", "LocalHost:8000", "127.0.0.1:8112", "[::1]:8000", "localhost", "127.0.0.1"):
            assert c.get("/api/health", headers={"host": host}).status_code == 200, host
        for host in (
            "evil.example:8000", "localhost.evil.example:8000", "127.0.0.1.nip.io", "localhost.:8000",
            "127.0.0.2:8000", "0.0.0.0:8000", "2130706433:8000", "[0:0:0:0:0:0:0:1]:8000",
            "user@localhost:8000", "testserver", "",
        ):
            r = c.get("/api/health", headers={"host": host})
            _err(r, 421, "HOST_NOT_ALLOWED")
            assert "content-security-policy" in r.headers and r.headers["x-frame-options"] == "DENY"
        # Writes too (before any CORS / rate-limit processing).
        _err(c.post("/api/runs", json={"mode": "SIMULATOR"}, headers={"host": "evil.example:8000"}), 421)
        assert c.app.state.ctx.manager.run is None


def test_host_allow_list_defaults_exclude_testserver(tmp_path, monkeypatch):
    """Production defaults stay loopback-only; tests opt "testserver" in via CTD_ALLOWED_HOSTS."""
    monkeypatch.delenv("CTD_ALLOWED_HOSTS", raising=False)
    with TestClient(_app(tmp_path), raise_server_exceptions=False) as c:  # Host: testserver
        _err(c.get("/api/health"), 421, "HOST_NOT_ALLOWED")
    monkeypatch.setenv("CTD_ALLOWED_HOSTS", "ctd.lan, other.lan")
    with _client(tmp_path, base_url="http://ctd.lan:8000") as c:
        assert c.get("/api/health").status_code == 200
        assert c.get("/api/health", headers={"host": "other.lan"}).status_code == 200
        _err(c.get("/api/health", headers={"host": "third.lan"}), 421)


def test_host_allow_list_websocket(tmp_path):
    with _client(tmp_path, allowed_hosts=[]) as c:
        with pytest.raises(WebSocketDisconnect) as ei:
            with c.websocket_connect("/ws/stream", headers={"host": "evil.example:8000"}) as ws:
                ws.receive_json()
        assert ei.value.code == 1008
        with c.websocket_connect("/ws/stream", headers={"host": "127.0.0.1:8000"}) as ws:
            assert ws.receive_json()["type"] in ("snapshot", "idle")


def test_host_name_parsing():
    assert host_name("LOCALHOST:80") == "localhost"
    assert host_name("[::1]:8000") == "::1"
    assert host_name("[::1]") == "::1"
    for bad in (None, "", "user@localhost", "a b", "localhost:8000:1", "evil.example; script-src *"):
        assert host_name(bad) is None, bad


# ================================================================== 2 MED: CSRF via simple requests
def test_cross_origin_writes_refused(tmp_path):
    with _client(tmp_path, factory=FakeFactory(vision_available=True)) as c:
        _sim(c)
        for origin in (EVIL, "null", "http://localhost:9999", "http://127.0.0.1:8000"):  # last: other host
            r = c.post("/api/runs/current/control", json={"action": "pause"}, headers={"origin": origin})
            _err(r, 403, "CROSS_ORIGIN_REFUSED")
        _err(c.delete("/api/runs/current", headers={"origin": EVIL}), 403, "CROSS_ORIGIN_REFUSED")
        assert c.app.state.ctx.manager.run is not None
        # Sec-Fetch-Site: cross-site without an Origin (belt and braces).
        r = c.post("/api/runs/current/control", json={"action": "pause"}, headers={"sec-fetch-site": "cross-site"})
        _err(r, 403, "CROSS_ORIGIN_REFUSED")
        # Same-origin page, the Vite dev origin and non-browser clients (no Origin) are fine.
        for headers in (
            {"origin": "http://localhost:8000", "sec-fetch-site": "same-origin"},
            {"origin": "http://localhost:5173", "sec-fetch-site": "same-site"},
            {},
        ):
            r = c.post("/api/runs/current/control", json={"action": "pause"}, headers=headers)
            assert r.status_code == 200, (headers, r.text)


def test_cross_origin_multipart_upload_refused(tmp_path):
    with _client(tmp_path) as c:
        r = c.post(
            "/api/video/upload", files={"file": ("x.mp4", b"\1" * 100, "video/mp4")}, headers={"origin": EVIL}
        )
        _err(r, 403, "CROSS_ORIGIN_REFUSED")
        assert not (tmp_path / "uploads").exists() or not any((tmp_path / "uploads").iterdir())
        ok = c.post(
            "/api/video/upload",
            files={"file": ("x.mp4", b"\1" * 100, "video/mp4")},
            headers={"origin": "http://localhost:8000"},
        )
        assert ok.status_code == 201, ok.text


def test_json_routes_require_json_content_type(tmp_path):
    with _client(tmp_path) as c:
        _sim(c)
        for ctype in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=x", None):
            headers = {"content-type": ctype} if ctype else {}
            r = c.post("/api/runs/current/control", content=b'{"action":"pause"}', headers=headers)
            _err(r, 415, "JSON_REQUIRED")
        r = c.post("/api/runs/current/control", content=b'{"action":"pause"}', headers=JSON)
        assert r.status_code == 200
        r = c.post(
            "/api/runs/current/control",
            content=b'{"action":"pause"}',
            headers={"content-type": "application/json; charset=utf-8"},
        )
        assert r.status_code == 200


def test_refused_cross_site_requests_do_not_spend_dashboard_tokens(tmp_path):
    with _client(tmp_path, rate_limit=True, rate_limits={"action_rate": 0.001, "action_burst": 5}) as c:
        for _ in range(50):
            r = c.post(
                "/api/runs/current/control", content=b"{}", headers={"origin": EVIL, "content-type": "text/plain"}
            )
            assert r.status_code == 403
        assert c.post("/api/runs", json={"mode": "SIMULATOR"}).status_code == 201


def test_origin_allowed_for_rules():
    hosts = frozenset({"localhost", "127.0.0.1", "::1"})
    assert origin_allowed_for(None, "localhost:8000", [], hosts)
    assert origin_allowed_for("http://localhost:8000", "localhost:8000", [], hosts)
    assert origin_allowed_for("http://[::1]:8000", "[::1]:8000", [], hosts)
    assert not origin_allowed_for("http://evil.example:8000", "evil.example:8000", [], hosts)
    assert not origin_allowed_for("http://localhost:8000", "127.0.0.1:8000", [], hosts)
    assert not origin_allowed_for("null", "localhost:8000", [], hosts)
    assert origin_allowed_for("http://localhost:5173", "localhost:8000", ["http://localhost:5173"], hosts)


# ============================================================================= 3 MED: body caps
def test_json_body_cap(tmp_path):
    with _client(tmp_path) as c:
        _sim(c)
        big = b'{"action":"speed","value":[' + b"1," * (MAX_JSON_BODY_BYTES // 2) + b"1]}"
        _err(c.post("/api/runs/current/control", content=big, headers=JSON), 413, "REQUEST_TOO_LARGE")

        def chunks():  # no Content-Length: Transfer-Encoding: chunked
            yield b'{"action":"speed","value":['
            for _ in range(100):
                yield b"1," * 1000
            yield b"1]}"

        r = c.post("/api/runs/current/control", content=chunks(), headers=JSON)
        _err(r, 413, "REQUEST_TOO_LARGE")
        assert c.get("/api/health").status_code == 200


def test_value_node_cap_and_truncated_echo(tmp_path):
    with _client(tmp_path) as c:
        _sim(c)
        many = {"command": {"type": "command", "action": "set_belt", "params": {"x": [1] * 3000}}}
        _err(c.post("/api/runs/current/faults", json=many), 422, "VALIDATION_ERROR")
        err = _err(c.post("/api/runs/current/control", json={"action": "speed", "value": [1] * 1500}), 422)
        assert err["code"] in ("INVALID_SPEED", "VALIDATION_ERROR")
        if err["code"] == "INVALID_SPEED":
            assert len(err["detail"]["value"]) <= 100
        err = _err(c.post("/api/runs/current/control", json={"action": "speed", "value": "9" * 900}), 422)
        assert len(str(err["detail"])) < 300
        # Messages naming a client value echo at most ~100 characters of it.
        long = "x" * 5000
        for path, body in (
            ("/api/runs/current/faults", {"command": {"type": long}}),
            ("/api/runs/current/faults", {"command": {"type": "command", "action": long}}),
            ("/api/runs/current/faults", {"preset_id": "y" * 119 + "z"}),
            ("/api/runs/current/faults", {"command": {"type": "inject", "preset_id": 1, **{f"k{i}": 1 for i in range(500)}}}),
        ):
            r = c.post(path, json=body)
            assert 400 <= r.status_code < 500 and len(r.content) < 3000, (path, r.status_code, len(r.content))


# ===================================================================== 4 MED: verify off the loop
def test_verify_runs_in_worker_thread_and_is_not_stale(tmp_path, monkeypatch):
    seen: list[int] = []
    real = routes_runs.verify_run

    def spy(*a, **kw):
        seen.append(threading.get_ident())
        return real(*a, **kw)

    monkeypatch.setattr(routes_runs, "verify_run", spy)
    with _client(tmp_path) as c:
        rid = _sim(c)
        c.delete("/api/runs/current")
        assert c.get(f"/api/runs/{rid}/verify").json()["ok"] is True
        assert c.get(f"/api/runs/{rid}/verify").json()["ok"] is True
        assert len(seen) == 2  # no cross-request cache: a later DB edit is always noticed
        assert all(t != threading.get_ident() for t in seen)


def test_verify_concurrent_requests_coalesce(tmp_path, monkeypatch):
    calls = []
    gate = threading.Event()
    real = routes_runs.verify_run

    def slow(*a, **kw):
        calls.append(1)
        gate.wait(5)
        return real(*a, **kw)

    monkeypatch.setattr(routes_runs, "verify_run", slow)
    app = _app(tmp_path)
    with TestClient(app, base_url="http://localhost:8000") as c:
        rid = _sim(c)
        c.delete("/api/runs/current")
        ctx = app.state.ctx

        async def go():
            tasks = [asyncio.create_task(routes_runs.verify(rid, ctx)) for _ in range(5)]
            await asyncio.sleep(0.2)
            gate.set()
            return await asyncio.gather(*tasks)

        results = asyncio.run(go())
    assert len(calls) == 1 and all(r["run_id"] == rid for r in results)
    assert ctx.extra["verify_inflight"] == {}


def test_rate_rules_for_verify_and_integrity(tmp_path):
    rules = {r.name: r for r in default_rules()}
    deep = rules["integrity_deep"]
    assert deep.rate <= 0.1 and deep.match("GET", "/api/audit/integrity")
    assert deep.query("deep=true") and deep.query("deep=1") and deep.query("limit=5&deep=On")
    assert not deep.query("deep=false") and not deep.query("")
    assert rules["verify"].match("GET", "/api/runs/run-1/verify")
    assert rules["verify"].match("GET", "/api/audit/integrity")
    with _client(tmp_path, rate_limit=True, rate_limits={"deep_burst": 2}) as c:
        codes = [c.get("/api/audit/integrity?deep=true").status_code for _ in range(4)]
        assert codes[:2] == [200, 200] and codes[2:] == [429, 429]
        # The shallow check has its own (larger) budget.
        assert c.get("/api/audit/integrity").status_code == 200


# ============================================================ 5 MED: upload filename decoding
@pytest.mark.parametrize("name", ["видео.mp4", "動画.mp4", "clip🙂.mp4", "café.mp4", "plain.mp4"])
def test_upload_utf8_filenames(tmp_path, name):
    with _client(tmp_path) as c:
        r = c.post("/api/video/upload", files={"file": (name, b"\1" * 100, "video/mp4")})
        assert r.status_code == 201, r.text
        body = r.json()
        assert body["original_filename"] == name
        assert (tmp_path / "uploads" / body["filename"]).is_file()
        assert body["filename"].isascii()


def test_upload_raw_utf8_and_rfc5987_headers(tmp_path):
    with _client(tmp_path) as c:
        body, headers = _multipart('form-data; name="file"; filename="видео.mp4"'.encode())
        r = c.post("/api/video/upload", content=body, headers=headers)
        assert r.status_code == 201 and r.json()["original_filename"] == "видео.mp4", r.text
        body, headers = _multipart(b"form-data; name=\"file\"; filename=\"fallback.mp4\"; filename*=UTF-8''%E2%82%AC.mp4")
        r = c.post("/api/video/upload", content=body, headers=headers)
        assert r.status_code == 201 and r.json()["original_filename"] == "€.mp4", r.text
        body, headers = _multipart(b'form-data; name="file"; filename="caf\xe9.mp4"')  # Latin-1 bytes
        r = c.post("/api/video/upload", content=body, headers=headers)
        assert r.status_code == 201 and r.json()["original_filename"] == "café.mp4", r.text


@pytest.mark.parametrize(
    "name", ["a\u202egpm.mp4", "soft\u00adhyphen.mp4", "nel\x85x.mp4", "zw\u200bj.mp4", "x" * 300 + ".mp4"]
)
def test_upload_rejects_invisible_or_long_filenames(tmp_path, name):
    with _client(tmp_path) as c:
        r = c.post("/api/video/upload", files={"file": (name, b"\1" * 100, "video/mp4")})
        _err(r, 422, "INVALID_FILENAME")
        assert "content-security-policy" in r.headers
        assert c.app.state.ctx.uploads_reserved == {}
        assert not any((tmp_path / "uploads").glob("*")) if (tmp_path / "uploads").exists() else True


def test_upload_parser_errors_are_400(tmp_path):
    with _client(tmp_path) as c:
        body, headers = _multipart(b'form-data; name="file"; filename="a.mp4"\r\nX-Pad: ' + b"A" * 20000)
        _err(c.post("/api/video/upload", content=body, headers=headers), 400, "BAD_MULTIPART")


def test_content_disposition_parser():
    assert content_disposition(b'form-data; name="file"; filename="a.mp4"') == ("file", "a.mp4")
    assert content_disposition(b'form-data; name="file"; filename="C:\\\\x\\\\b.mp4"')[1] == "b.mp4"
    assert content_disposition(b"form-data; name=\"f\"; filename*=utf-8''%F0%9F%99%82.mp4") == ("f", "🙂.mp4")
    assert content_disposition(b'form-data; name="text"') == ("text", None)


# ============================================================ 6 LOW-MED: 500s carry headers
def test_500_has_security_and_cors_headers(tmp_path):
    app = _app(tmp_path)

    async def boom() -> None:
        raise RuntimeError("kaboom")

    app.add_api_route("/api/boom", boom)
    with TestClient(app, base_url="http://localhost:8000", raise_server_exceptions=False) as c:
        r = c.get("/api/boom", headers={"origin": "http://localhost:5173"})
        _err(r, 500, "INTERNAL_ERROR")
        assert "kaboom" not in r.text
        assert r.headers["content-security-policy"].startswith("default-src 'none'")
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["access-control-allow-origin"] == "http://localhost:5173"


# ================================================================ 7 LOW: unbounded query ints
def test_after_seq_bounded(tmp_path):
    with _client(tmp_path) as c:
        rid = _sim(c)
        assert c.get(f"/api/runs/{rid}/events?after_seq={2**63 - 1}").status_code == 200
        _err(c.get(f"/api/runs/{rid}/events?after_seq={2**63}"), 422, "VALIDATION_ERROR")
        _err(c.get(f"/api/runs/{rid}/events?after_seq=999999999999999999999999999999"), 422)
        _err(c.get("/api/video/stream.mjpg?max_frames=99999999999999999999"), 422)


# =========================================================== 8 LOW: X-Forwarded-For spoofing
def test_forwarded_headers_share_one_bucket(tmp_path):
    with _client(tmp_path, rate_limit=True, rate_limits={"action_rate": 0.001, "action_burst": 5}) as c:
        _sim(c)
        codes = [
            c.post(
                "/api/runs/current/control", json={"action": "pause"}, headers={"x-forwarded-for": f"10.0.0.{i}"}
            ).status_code
            for i in range(10)
        ]
        assert codes.count(429) >= 5, codes
    scope = {"client": ("127.0.0.1", 5), "headers": [(b"x-forwarded-for", b"1.2.3.4")]}
    assert client_key(scope) == "forwarded"
    assert client_key({"client": ("127.0.0.1", 5), "headers": []}) == "127.0.0.1"


def test_scripts_disable_proxy_headers():
    root = Path(__file__).resolve().parents[3]
    for rel in ("scripts/run_demo.sh", "scripts/run_demo.ps1", "scripts/dev.sh", "Dockerfile"):
        text = (root / rel).read_text(encoding="utf-8")
        assert "uvicorn" in text and "--no-proxy-headers" in text, rel


def test_the_development_server_passes_on_the_address_that_the_browser_used():
    """With changeOrigin, Vite tells the app "localhost" for everybody. Started with --host, it then showed the camera
    picture to the whole network, and the app's own Host check could not see it."""
    root = Path(__file__).resolve().parents[3]
    settings = re.sub(r"//.*", "", (root / "frontend" / "vite.config.ts").read_text(encoding="utf-8"))
    assert "proxy:" in settings and "changeOrigin" not in settings
    assert "--host)" not in (root / "scripts" / "dev.sh").read_text(encoding="utf-8")


# ===================================================================== 9 LOW: YAML / env flags
@pytest.mark.parametrize(
    "text",
    [
        "a: " + "[" * 5000 + "]" * 5000,
        "a: " + "9" * 5000,
        "a: 1\na: 2\n",
        "a: {x: 1}\nb:\n  <<: {y: 2}\n",
        "".join("  " * i + f"k{i}:\n" for i in range(100)) + "  " * 100 + "x: 1\n",
    ],
    ids=["deep_flow", "huge_int", "dup_keys", "merge_key", "deep_block"],
)
def test_yaml_refusals_are_config_errors(tmp_path, text):
    f = tmp_path / "bad.yaml"
    f.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        safe_yaml_load(f)
    with pytest.raises(ConfigError):
        load_ride_config(f)


def test_duplicate_key_cannot_flip_safety_toggle(tmp_path):
    from app.config.loader import default_config_path

    src = default_config_path().read_text(encoding="utf-8")
    f = tmp_path / "dup.yaml"
    f.write_text(src + "\naudit:\n  hash_chain: false\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="duplicate mapping key"):
        load_ride_config(f)


def test_env_flag_allow_list(monkeypatch):
    for value, expected in (("1", True), ("true", True), (" YES ", True), ("on", True),
                            ("maybe", False), ("enable", False), ("0", False), ("", False), ("2", False)):
        monkeypatch.setenv("CTD_TEST_FLAG", value)
        assert factories._env_flag("CTD_TEST_FLAG", False) is expected, value


# ============================================================================== 10 INFO
def test_run_request_forbids_extra_fields(tmp_path):
    with _client(tmp_path) as c:
        _err(c.post("/api/runs", json={"mode": "SIMULATOR", "evil": 1}), 422, "VALIDATION_ERROR")


def test_docs_csp_exact_paths():
    assert "cdn.jsdelivr.net" in csp_for("/docs", None)
    assert "cdn.jsdelivr.net" in csp_for("/redoc", None)
    for path in ("/docsx", "/docs/../x", "/redocly", "/documents"):
        assert "cdn.jsdelivr.net" not in csp_for(path, None), path


def test_head_root_200(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><title>t</title>", encoding="utf-8")
    with _client(tmp_path, dist=dist) as c:
        r = c.head("/")
        assert r.status_code == 200 and r.content == b""
        assert "content-security-policy" in r.headers


def test_websocket_per_ip_cap(tmp_path):
    app = _app(tmp_path)
    app.state.ctx.ws_max_per_ip = 2
    with TestClient(app, base_url="http://localhost:8000") as c:
        with c.websocket_connect("/ws/stream") as a, c.websocket_connect("/ws/stream") as b:
            a.receive_json()
            b.receive_json()
            with pytest.raises(WebSocketDisconnect) as ei:
                with c.websocket_connect("/ws/stream") as third:
                    third.receive_json()
            assert ei.value.code == 1013
        # Slots are released on disconnect.
        with c.websocket_connect("/ws/stream") as again:
            again.receive_json()
        assert app.state.ctx.ws_per_ip == {} and app.state.ctx.ws_active == 0


def test_upload_in_use_uses_canonical_name(tmp_path):
    with _client(tmp_path, factory=FakeFactory(vision_available=True)) as c:
        up = c.post("/api/video/upload", files={"file": ("clip.mp4", b"\1" * 100, "video/mp4")}).json()
        assert c.post("/api/runs", json={"mode": "VIDEO", "video_source": up["video_source"]}).status_code == 201
        ctx = c.app.state.ctx
        stored = tmp_path / "uploads" / up["filename"]
        assert _canonical(stored) in uploads_in_use(ctx)
        # A second name for the same file. On Windows and most Macs the upper-case name already is one.
        upper = stored.with_name(stored.name.upper())
        if not upper.exists():
            os.link(stored, upper)
        assert _canonical(upper) == _canonical(stored)
        other = stored.with_name("other.mp4")
        other.write_bytes(stored.read_bytes())  # same content, different file
        assert _canonical(other) != _canonical(stored)
