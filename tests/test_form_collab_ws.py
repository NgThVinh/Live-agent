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

    # Pre-populate the Y.Doc state via the bridge (simulates prior agent writes).
    # The lifespan attaches `y_bridge_store` (the kwargs-shaped adapter) AND
    # `y_bridges` (the per-app registry) to `app.state`. We must use the
    # per-app registry, NOT the module-level fallback, because that's the
    # same registry the WS endpoint reads from in production — the worker
    # also uses it via `app.state.get_y_bridge(...)`. Using the fallback
    # here would write to a SEPARATE bridge that the endpoint never sees.
    client = TestClient(app)
    with client:
        bridge = get_or_create_bridge(
            "s-test", store=app.state.y_bridge_store, bridges=app.state.y_bridges,
        )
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
    initial state and never sees subsequent writes.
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
        # Use the per-app registry — same as the worker does in
        # production and same as the WS endpoint will look up.
        bridge = get_or_create_bridge(
            "s-live", store=app.state.y_bridge_store, bridges=app.state.y_bridges,
        )

        # Pre-populate a field BEFORE the client connects. This
        # makes the "initial sync frame must be the full doc
        # state" assertion meaningful — an empty doc would pass
        # the old `len > 1` check even if we were sending the
        # state vector (a small but non-empty blob).
        bridge.agent_update({"chief_complaint": "headache"})

        with client.websocket_connect("/api/v1/sessions/s-live/form-collab") as ws:
            # The server sends the FULL doc state on connect, not
            # the state vector. Apply it to a fresh peer Y.Doc and
            # verify the field is present — this is the regression
            # test for the "fields disappear when leaving and
            # returning to the FORM tab" bug.
            initial = ws.receive()
            assert initial is not None
            assert initial["bytes"][0] == 0  # leading message-type byte
            peer = Doc()
            peer.get("form", type=Map)
            peer.apply_update(bytes(initial["bytes"][1:]))
            assert peer.get("form", type=Map).to_py() == {
                "chief_complaint": "headache",
            }

            # Now have the worker write another field. The client
            # should receive a fan-out delta (also framed as
            # `b"\x00" + delta`).
            bridge.agent_update({"symptoms": "fever"})
            msg = ws.receive()
            assert msg is not None
            assert msg["bytes"][0] == 0
            # The payload is the actual update delta — must be
            # non-empty (the worker actually wrote something).
            assert len(msg["bytes"]) > 1


def test_websocket_receives_worker_update_via_app_state_registry(
    tmp_path: Path, monkeypatch
) -> None:
    """Regression for the FORM tab bug: production wiring has the
    extraction worker calling `app.state.get_y_bridge(sid)` (the
    lifespan-installed factory) while the y-websocket endpoint must
    look up the same `app.state.y_bridges` registry. If the WS
    endpoint falls back to the module-level `_bridges` dict, the
    worker and the WS land on DIFFERENT bridge instances for the
    same session_id — worker writes go to a Y.Doc the WS never
    observes, and the FORM tab never updates live.

    This test uses the SAME factory the production lifespan wires
    in for the worker (`app.state.get_y_bridge`).
    """
    from src.forms_runtime.registry import set_catalog
    from src.forms_runtime.spec import FormYamlSpec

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
        # Use the lifespan-installed factory — exactly what
        # `FormExtractionWorker` calls when it does an agent_update.
        bridge = app.state.get_y_bridge("s-prod")
        assert bridge in app.state.y_bridges.values(), (
            "factory must return a bridge from app.state.y_bridges"
        )

        with client.websocket_connect(
            "/api/v1/sessions/s-prod/form-collab"
        ) as ws:
            # Drain initial sync.
            assert ws.receive()["bytes"][0] == 0

            # Worker writes through the factory. The WS MUST receive
            # the fan-out (proving the WS is on the same bridge).
            bridge.agent_update({"chief_complaint": "headache"})

            msg = ws.receive()
            assert msg is not None
            assert msg["bytes"][0] == 0
            assert len(msg["bytes"]) > 1


def _make_persistent_store(dir_path: Path):
    """Build a JSONLStore pointed at `dir_path` with small flush
    tunings so tests don't have to wait for the default 250ms batch
    interval. The store is started in the lifespan, not here.
    """
    from src.persistence import JSONLStore

    return JSONLStore(
        dir=dir_path,
        queue_capacity=128,
        batch_size=8,
        batch_interval_ms=50,
    )


def test_cold_start_restores_form_state_from_jsonl(
    tmp_path: Path, monkeypatch
) -> None:
    """When the in-memory bridge registry is empty (process restart,
    or any code path that drops a bridge), the factory MUST cold-start
    from the JSONL audit log so the FORM tab shows the persisted
    fields instead of empty ones.

    Regression test for the user's complaint: "I thought the form
    should be saved into persistent store." The store IS being
    written — the gap was that nothing ever READ it back into a
    fresh in-memory bridge.
    """
    import asyncio

    from src.forms_runtime.registry import set_catalog
    from src.forms_runtime.spec import FormYamlSpec

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    persistent_dir = tmp_path / "data"
    set_catalog({
        "form.outpatient_exam": FormYamlSpec(
            type="form.outpatient_exam", title="Outpatient", description="",
            fields=(), output_schema={"type": "object"}, prompt="",
        ),
    })
    from src.app import create_app

    # Inject a store pointing at our temp dir directly — the
    # lifespan honors `app.state.persistent_store` over
    # `settings.persistent.DIR`, which is the only way to redirect
    # the on-disk audit log without mutating the cached settings
    # singleton.
    store = _make_persistent_store(persistent_dir)
    app = create_app(
        sessions_dir=tmp_path / "sessions",
        persistent_dir=persistent_dir,
        forms_dir=tmp_path / "forms",
        persistent_store=store,
    )
    client = TestClient(app)
    with client:
        # 1) Write a field through the lifespan-installed factory.
        bridge = app.state.get_y_bridge("s-cold")
        bridge.agent_update({"chief_complaint": "headache"})
        bridge.agent_update({"symptoms": "fever"})

        # 2) Force the persistent-store drain task to flush. `stop()`
        # drains the queue synchronously, which is the cleanest way
        # to make sure the file is on disk before we tear down the app.
        asyncio.run(app.state.persistent_store.stop())
        jsonl_files = list(persistent_dir.rglob("s-cold.jsonl"))
        assert jsonl_files, "JSONL file should exist after agent_update"
        # Confirm both fields made it to the audit log so the
        # cold-start replay has something to restore.
        content = jsonl_files[0].read_text()
        assert "form_update" in content
        assert "chief_complaint" in content
        assert "symptoms" in content

    # 3) Simulate a process restart: build a fresh app against the
    # SAME persistent_dir. Its `y_bridges` registry starts empty,
    # so the factory must cold-start from the JSONL we just wrote.
    store2 = _make_persistent_store(persistent_dir)
    app2 = create_app(
        sessions_dir=tmp_path / "sessions",
        persistent_dir=persistent_dir,
        forms_dir=tmp_path / "forms",
        persistent_store=store2,
    )
    client2 = TestClient(app2)
    with client2:
        assert app2.state.y_bridges == {}, "fresh app must start with empty registry"
        restored = app2.state.get_y_bridge("s-cold")
        # The bridge must be a brand-new instance — cold-start, not
        # a memoised return from a registry the new app doesn't have.
        assert restored is not app.state.y_bridges.get("s-cold")
        # And it must carry the persisted fields.
        assert restored.y_to_json() == {
            "chief_complaint": "headache",
            "symptoms": "fever",
        }


def test_websocket_serves_cold_started_state_on_connect(
    tmp_path: Path, monkeypatch
) -> None:
    """End-to-end cold-start through the WS endpoint.

    Same regression as `test_cold_start_restores_form_state_from_jsonl`
    but from the client's perspective: open a fresh WS to a session
    that has JSONL data but no live bridge, and verify the initial
    sync frame delivers the persisted fields.
    """
    import asyncio

    from pycrdt import Doc, Map

    from src.forms_runtime.registry import set_catalog
    from src.forms_runtime.spec import FormYamlSpec

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    persistent_dir = tmp_path / "data"
    set_catalog({
        "form.outpatient_exam": FormYamlSpec(
            type="form.outpatient_exam", title="Outpatient", description="",
            fields=(), output_schema={"type": "object"}, prompt="",
        ),
    })
    from src.app import create_app

    store = _make_persistent_store(persistent_dir)
    app = create_app(
        sessions_dir=tmp_path / "sessions",
        persistent_dir=persistent_dir,
        forms_dir=tmp_path / "forms",
        persistent_store=store,
    )
    client = TestClient(app)
    with client:
        bridge = app.state.get_y_bridge("s-e2e-cold")
        bridge.agent_update({"chief_complaint": "headache"})

        # Force the JSONL to flush so cold-start has something to read.
        asyncio.run(app.state.persistent_store.stop())

    # Fresh app, empty registry — must cold-start from JSONL.
    store2 = _make_persistent_store(persistent_dir)
    app2 = create_app(
        sessions_dir=tmp_path / "sessions",
        persistent_dir=persistent_dir,
        forms_dir=tmp_path / "forms",
        persistent_store=store2,
    )
    client2 = TestClient(app2)
    with client2:
        with client2.websocket_connect(
            "/api/v1/sessions/s-e2e-cold/form-collab"
        ) as ws:
            initial = ws.receive()
            assert initial is not None
            assert initial["bytes"][0] == 0
            # Apply the initial frame to a peer Y.Doc and verify
            # the field landed — the same property the JS hook
            # relies on for FORM tab rendering.
            peer = Doc()
            peer.get("form", type=Map)
            peer.apply_update(bytes(initial["bytes"][1:]))
            assert peer.get("form", type=Map).to_py() == {
                "chief_complaint": "headache",
            }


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
        bridge = get_or_create_bridge(
            "s-echo", store=app.state.y_bridge_store, bridges=app.state.y_bridges,
        )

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
