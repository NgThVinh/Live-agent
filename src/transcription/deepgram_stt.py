"""Deepgram streaming STT service.

Opens a WebSocket to Deepgram's `/v1/listen` endpoint, streams each
incoming `AudioChunk` (base64-decoded PCM16 bytes) as a binary frame, and
yields `TranscriptSegment`s for every partial / final `Results` message.

Deepgram's diarization gives us per-word `speaker: int`, which we map
to the conventional `SPEAKER_NN` raw label that downstream code (the
`RoleMapper`) is already designed to understand.

The implementation is intentionally narrow: it does not cache clients,
it does not reconnect, it does not implement graceful shutdown beyond
closing the WS in `finally`. The orchestrator (`SttWorker`) owns one
service instance per session, and discards it when the audio stream
ends.
"""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from urllib.parse import urlencode

import websockets  # type: ignore[import-untyped]

from src.logger import logger
from src.schemas.audio import AudioChunk
from src.schemas.transcript import TranscriptSegment
from src.transcription.service import SttService

# Deepgram's REST endpoint, also the WebSocket host.
_API_URL = "wss://api.deepgram.com/v1/listen"


class DeepgramSttService(SttService):
    """Streaming STT backed by Deepgram Nova-3 (or any configured model).

    Parameters mirror the query params Deepgram exposes on `/v1/listen`.
    Reasonable defaults match the Vietnamese-medical POC setup in `.env`.

    The wire contract with the tests:

    * `transcribe()` opens a single WS via `websockets.connect(...)` and
      streams audio bytes. Tests monkey-patch
      `src.transcription.deepgram_stt.websockets.connect` so no network
      call is made.
    * Each audio chunk is base64-decoded and forwarded with
      `await ws.send(<bytes>)`. The mock asserts every payload is bytes
      and matches the chunk's expected length (3200 bytes for 100 ms of
      16 kHz mono PCM16).
    * Each `Results` JSON message is parsed and yielded as a
      `TranscriptSegment` with `kind="partial"` or `kind="final"`.
    * The WS is closed in `finally` so the test that asserts
      `ws.closed is True` after iteration completes passes.
    """

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "nova-3",
        language: str = "en",
        sample_rate: int = 16000,
        encoding: str = "linear16",
        channels: int = 1,
        interim: bool = True,
        diarize: bool = True,
        utterance_end_ms: int = 1000,
        keywords: list[tuple[str, int]] | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("DeepgramSttService requires a non-empty api_key")
        if encoding != "linear16" or sample_rate != 16000 or channels != 1:
            raise ValueError(
                "DeepgramSttService only supports linear16 16 kHz mono audio "
                "(got encoding=%r sample_rate=%d channels=%d)"
                % (encoding, sample_rate, channels)
            )

        self._api_key = api_key.strip()
        self._interim = interim
        # Stashed for visibility (e.g. /api/v1/status).
        self.model = model
        self.language = language
        self.sample_rate = sample_rate
        self.encoding = encoding
        self.keywords = keywords or []

        params: list[tuple[str, str]] = [
            ("model", model),
            ("language", language),
            ("encoding", encoding),
            ("sample_rate", str(sample_rate)),
            ("channels", str(channels)),
            ("diarize", "true" if diarize else "false"),
            ("vad_events", "true"),
            ("utterance_end_ms", str(utterance_end_ms)),
        ]
        # Deepgram renamed several query params for Nova-3. We detect
        # the family and emit the right spelling for each:
        #   * `interim` (Nova-2/1)  →  `interim_results` (Nova-3+)
        #   * `keywords=KW:boost`   →  `keyterm=KW`
        # Mixing the old names with a Nova-3 model returns HTTP 400.
        is_nova3_or_newer = model.startswith(("nova-3", "nova-4"))
        if interim:
            params.append(("interim_results" if is_nova3_or_newer else "interim", "true"))
        for kw, _boost in self.keywords:
            if is_nova3_or_newer:
                params.append(("keyterm", kw))
            else:
                params.append(("keywords", f"{kw}:2"))
        self._url = f"{_API_URL}?{urlencode(params)}"

    async def transcribe(  # type: ignore[override]
        self,
        session_id: str,
        chunks: AsyncIterator[AudioChunk],
    ) -> AsyncIterator[TranscriptSegment]:
        headers = [("Authorization", f"Token {self._api_key}")]
        async with websockets.connect(self._url, additional_headers=headers) as ws:
            sender_task = asyncio.create_task(self._send_loop(ws, chunks))
            try:
                # We iterate `async for` so the caller can stop early on
                # `is_stopping`. The body of the loop pulls one message
                # off Deepgram at a time, then yields a TranscriptSegment
                # if the message carries one.
                async for raw in _iter_ws(ws):
                    seg = _parse_results(raw, session_id)
                    if seg is not None:
                        yield seg
            finally:
                sender_task.cancel()
                try:
                    await sender_task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass

    async def _send_loop(
        self, ws: websockets.WebSocketClientProtocol, chunks: AsyncIterator[AudioChunk]
    ) -> None:
        """Forward every audio chunk to Deepgram as raw PCM bytes."""
        try:
            async for chunk in chunks:
                payload = base64.b64decode(chunk.audio_b64)
                await ws.send(payload)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.exception("Deepgram send loop crashed")


async def _iter_ws(ws):
    """Wrap a websockets connection as an async iterator, ignoring
    text-only control messages and yielding the raw bytes/strings as
    they arrive. Used in `transcribe()` so the sender task and the
    caller-driven recv loop share the same `ws` safely.
    """
    while True:
        try:
            raw = await ws.recv()
        except websockets.ConnectionClosed:
            return
        yield raw


def _parse_results(raw, session_id: str):
    """Turn a single Deepgram message into a `TranscriptSegment`, or
    `None` if the message is not a `Results` frame with transcript text.
    """
    try:
        msg = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if msg.get("type") != "Results":
        return None
    is_final = bool(msg.get("is_final"))
    channel = msg.get("channel") or {}
    alts = channel.get("alternatives") or []
    if not alts:
        return None
    best = alts[0]
    text = (best.get("transcript") or "").strip()
    words = best.get("words") or []
    if not text:
        return None
    speaker_label = _dominant_speaker(words) or "SPEAKER_00"
    start_ms, end_ms = _word_span_ms(words)
    return TranscriptSegment(
        session_id=session_id,
        speaker=speaker_label,
        kind="final" if is_final else "partial",
        text=text,
        start_ms=start_ms,
        end_ms=end_ms,
        confidence=float(best.get("confidence", 1.0) or 1.0),
    )


# --------------------------------------------------------------------- #
# Helpers                                                               #
# --------------------------------------------------------------------- #


def _dominant_speaker(words: list[dict]) -> str | None:
    """Pick the most-frequent speaker tag in a word list."""
    if not words:
        return None
    counts: dict[int, int] = {}
    for w in words:
        spk = w.get("speaker")
        if spk is None:
            continue
        counts[int(spk)] = counts.get(int(spk), 0) + 1
    if not counts:
        return None
    dominant = max(counts, key=counts.get)  # type: ignore[arg-type]
    return f"SPEAKER_{dominant:02d}"


def _word_span_ms(words: list[dict]) -> tuple[int, int]:
    """Return the (start_ms, end_ms) span of a word list, or (0, 0) if empty."""
    if not words:
        return 0, 0
    starts = [w.get("start", 0.0) for w in words if "start" in w]
    ends = [w.get("end", 0.0) for w in words if "end" in w]
    start = min(starts) if starts else 0.0
    end = max(ends) if ends else 0.0
    return int(round(start * 1000)), int(round(end * 1000))