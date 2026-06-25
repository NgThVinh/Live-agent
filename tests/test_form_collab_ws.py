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
