"""Tail insights and transcript from the egress WebSocket.

Usage:
    uv run python -m src.scripts.tail_insights --session demo-001
"""

from __future__ import annotations

import asyncio
import json

import typer
import websockets
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.text import Text

console = Console()
app = typer.Typer(add_completion=False)


def _render(payload: dict[str, object]) -> Panel:
    stream = payload.get("stream")
    body = payload.get("payload", {})
    if stream == "insight":
        title = str(body.get("title", ""))
        text = Text()
        text.append(f"[{body.get('type', '?')}/{body.get('urgency', '?')}] ", style="bold magenta")
        text.append(title, style="bold")
        if body.get("body"):
            text.append("\n")
            text.append(str(body.get("body")), style="white")
        if body.get("rationale"):
            text.append("\n— ")
            text.append(str(body.get("rationale")), style="dim")
        return Panel(text, border_style="magenta", title="insight")
    if stream == "transcript":
        kind = body.get("kind", "final")
        speaker = body.get("speaker", "?")
        text = Text()
        text.append(f"[{kind}] ", style="dim cyan" if kind == "partial" else "cyan")
        text.append(f"{speaker}: ", style="bold")
        text.append(str(body.get("text", "")), style="white")
        return Panel(text, border_style="cyan")
    return Panel(json.dumps(payload, indent=2), title="unknown")


async def tail(host: str, port: int, session_id: str, timeout_s: float) -> None:
    url = f"ws://{host}:{port}/api/v1/sessions/{session_id}/insights"
    console.print(f"[bold green]Connecting to {url}[/bold green]")
    try:
        async with websockets.connect(url) as ws:
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=timeout_s)
                payload = json.loads(raw)
                console.print(_render(payload))
    except asyncio.TimeoutError:
        console.print(f"[yellow]No message in {timeout_s}s — exiting.[/yellow]")
    except websockets.ConnectionClosed:
        console.print("[red]Socket closed by server.[/red]")


@app.command()
def main(
    host: str = typer.Option("localhost"),
    port: int = typer.Option(8000),
    session_id: str = typer.Option("demo-001"),
    timeout_s: float = typer.Option(60.0, help="Exit if no message in this many seconds"),
) -> None:
    asyncio.run(tail(host, port, session_id, timeout_s))


def run() -> None:
    typer.run(main)


if __name__ == "__main__":
    run()
