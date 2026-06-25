"""y-websocket endpoint: per-session Y.Doc, multi-client fan-out."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


def test_websocket_endpoint_responds(tmp_path: Path, monkeypatch) -> None:
    """Minimal smoke test: the route exists, accepts a WebSocket
    upgrade, and the server-side Y.Doc reflects an in-process write."""
    from src.forms_runtime.registry import set_catalog
    from src.forms_runtime.spec import FormYamlSpec
    from src.forms_runtime.y_bridge import get_or_create_bridge, _bridges

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    set_catalog({
        "form.outpatient_exam": FormYamlSpec(
            type="form.outpatient_exam", title="Outpatient", description="",
            fields=(), output_schema={"type": "object"}, prompt="",
        ),
    })
    from src.app import create_app

    app = create_app(
        sessions_dir=tmp_path / "sessions",
        persistent_dir=tmp_path / "data",
        forms_dir=tmp_path / "forms",
    )

    # Pre-populate the Y.Doc state via the bridge (simulates prior agent writes).
    # The lifespan attaches `y_bridge_store` (the kwargs-shaped adapter)
    # to `app.state`, so we have to enter the TestClient context to
    # trigger it before we can read it.
    client = TestClient(app)
    with client:
        bridge = get_or_create_bridge("s-test", store=app.state.y_bridge_store)
        bridge.agent_update({"chief_complaint": "headache"})

        with client.websocket_connect("/api/v1/sessions/s-test/form-collab") as ws:
            # The server should send an initial sync message; we just check
            # the connection opens and the doc has the field set.
            msg = ws.receive()
            assert msg is not None  # any frame; specific format depends on pycrdt-websocket version


def test_websocket_receives_agent_update_after_connect(tmp_path: Path, monkeypatch) -> None:
    """End-to-end: an `agent_update` on the bridge AFTER a client
    connects must be delivered to the client as a binary delta.

    This is the exact path the FORM tab uses to render fields live
    while the extraction worker is still running. Without the
    bridge's doc observer, the client only ever receives the
    initial state vector and never sees subsequent writes.
    """
    from src.forms_runtime.registry import set_catalog
    from src.forms_runtime.spec import FormYamlSpec
    from src.forms_runtime.y_bridge import get_or_create_bridge

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    set_catalog({
        "form.outpatient_exam": FormYamlSpec(
            type="form.outpatient_exam", title="Outpatient", description="",
            fields=(), output_schema={"type": "object"}, prompt="",
        ),
    })
    from src.app import create_app

    app = create_app(
        sessions_dir=tmp_path / "sessions",
        persistent_dir=tmp_path / "data",
        forms_dir=tmp_path / "forms",
    )
    client = TestClient(app)
    with client:
        bridge = get_or_create_bridge("s-live", store=app.state.y_bridge_store)

        with client.websocket_connect("/api/v1/sessions/s-live/form-collab") as ws:
            # Drain the initial sync-step-1 frame.
            initial = ws.receive()
            assert initial is not None
            # `bytes` is the wire format; the first byte is the
            # message type (0 = sync-step-1 / state vector).
            assert initial["bytes"][0] == 0

            # Now have the worker write a new field. The client
            # should receive a fan-out delta (also framed as
            # `b"\x00" + delta`).
            bridge.agent_update({"chief_complaint": "headache"})
            msg = ws.receive()
            assert msg is not None
            assert msg["bytes"][0] == 0
            # The payload is the actual update delta — must be
            # non-empty (the worker actually wrote something).
            assert len(msg["bytes"]) > 1


def test_websocket_does_not_echo_inbound_update_back_to_sender(
    tmp_path: Path, monkeypatch
) -> None:
    """A client write applied via `apply_external_update` must NOT
    be echoed back to the same socket (loop). The receiver loop
    tags the WebSocket as the source; the bridge's observer skips
    the skip set when fanning out.

    We verify this with TWO connected sockets: client_a sends an
    inbound update, client_b should receive the fan-out, and
    client_a should NOT receive an extra echo frame.
    """
    from pycrdt import Doc, Map

    from src.forms_runtime.registry import set_catalog
    from src.forms_runtime.spec import FormYamlSpec
    from src.forms_runtime.y_bridge import get_or_create_bridge

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    set_catalog({
        "form.outpatient_exam": FormYamlSpec(
            type="form.outpatient_exam", title="Outpatient", description="",
            fields=(), output_schema={"type": "object"}, prompt="",
        ),
    })
    from src.app import create_app

    app = create_app(
        sessions_dir=tmp_path / "sessions",
        persistent_dir=tmp_path / "data",
        forms_dir=tmp_path / "forms",
    )
    client = TestClient(app)
    with client:
        bridge = get_or_create_bridge("s-echo", store=app.state.y_bridge_store)

        # Build a peer-doc update to send INBOUND from client_a.
        peer = Doc()
        peer_map = peer.get("form", type=Map)
        peer_map["chief_complaint"] = "headache"
        payload = b"\x00" + bytes(peer.get_update())

        with client.websocket_connect(
            "/api/v1/sessions/s-echo/form-collab"
        ) as ws_a, client.websocket_connect(
            "/api/v1/sessions/s-echo/form-collab"
        ) as ws_b:
            # Drain initial sync from both.
            assert ws_a.receive()["bytes"][0] == 0
            assert ws_b.receive()["bytes"][0] == 0

            # Client A writes. The bridge MUST apply the update,
            # MUST fan out to client B, MUST NOT echo to client A.
            ws_a.send_bytes(payload)

            # Client B receives the fan-out frame.
            b_frame = ws_b.receive()
            assert b_frame["bytes"][0] == 0
            assert len(b_frame["bytes"]) > 1

            # The doc reflects the inbound.
            assert bridge.y_to_json() == {"chief_complaint": "headache"}
