"""Push a fake audio stream into the scribe ingress over WebSocket.

Used to smoke-test the pipeline end-to-end without any real audio input.
Generates a synthetic sequence of `AudioChunk` messages that mimics
two-channel (agent + patient) audio at a steady cadence and POSTs them
to `ws://<host>:<port>/api/v1/sessions/<id>/audio`.

Usage:
    uv run clinical-scribe-push \\
        --host localhost --port 8000 \\
        --session demo-001 \\
        --turns 12
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import random
import time
from typing import Literal

import typer
import websockets
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from src.schemas.audio import AudioChunk

console = Console()
app = typer.Typer(add_completion=False)

Speaker = Literal["agent", "patient"]


def _make_chunk(session_id: str, speaker: Speaker, seq: int, is_final: bool) -> AudioChunk:
    # Tiny synthetic "audio" payload. 320 bytes is a typical 10 ms
    # PCM16 mono @ 16 kHz. We don't actually decode it.
    raw = bytes(random.getrandbits(8) for _ in range(320))
    return AudioChunk(
        session_id=session_id,
        speaker=speaker,
        seq=seq,
        audio_b64=base64.b64encode(raw).decode("ascii"),
        sample_rate=16000,
        is_final=is_final,
    )


async def push(
    host: str,
    port: int,
    session_id: str,
    turns: int,
    chunks_per_turn: int,
    chunk_interval_ms: int,
) -> None:
    url = f"ws://{host}:{port}/api/v1/sessions/{session_id}/audio"
    console.print(f"[bold green]Connecting to {url}[/bold green]")

    async with websockets.connect(url, max_size=4 * 1024 * 1024) as ws:
        console.print(f"[green]Connected. Pushing {turns} turns × {chunks_per_turn} chunks[/green]")
        seq = 0
        for turn_idx in range(turns):
            speaker: Speaker = "agent" if turn_idx % 2 == 0 else "patient"
            for j in range(chunks_per_turn):
                is_final = j == chunks_per_turn - 1
                chunk = _make_chunk(session_id, speaker, seq, is_final)
                await ws.send(chunk.model_dump_json())
                # Read the ack (consume)
                ack = await ws.recv()
                if is_final:
                    console.print(
                        f"  [cyan]turn {turn_idx + 1}/{turns}[/cyan] "
                        f"speaker={speaker} seq={seq} ack={ack!r}"
                    )
                seq += 1
                await asyncio.sleep(chunk_interval_ms / 1000.0)
        # Half-second grace so the server can drain its last chunk.
        await asyncio.sleep(0.5)
        console.print("[bold green]Done. Closing socket.[/bold green]")


@app.command()
def main(
    host: str = typer.Option("localhost", help="Scribe ingress host"),
    port: int = typer.Option(8000, help="Scribe ingress port"),
    session_id: str = typer.Option("demo-001", help="Session id to send audio for"),
    turns: int = typer.Option(20, help="Number of speaker turns to simulate"),
    chunks_per_turn: int = typer.Option(2, help="Chunks per turn (the last is `is_final`)"),
    chunk_interval_ms: int = typer.Option(150, help="Delay between chunks, ms"),
) -> None:
    """Push a fake audio stream to a running scribe server."""
    asyncio.run(
        push(
            host=host,
            port=port,
            session_id=session_id,
            turns=turns,
            chunks_per_turn=chunks_per_turn,
            chunk_interval_ms=chunk_interval_ms,
        )
    )


def run() -> None:
    """Entrypoint wired to the `clinical-scribe-push` script."""
    typer.run(main)


if __name__ == "__main__":
    run()
