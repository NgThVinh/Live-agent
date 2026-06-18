"""Deepgram streaming STT service.

Wraps the official `deepgram-sdk` (≥7.3) async client
(`AsyncDeepgramClient.listen.v1.connect`) and yields
`TranscriptSegment`s for every `Results` message the API pushes back.

Deepgram's diarization gives us per-word `speaker: int`, which we map to
the conventional `SPEAKER_NN` raw label that downstream code (the
`RoleMapper`) is already designed to understand.

Why `deepgram-sdk` instead of a hand-rolled WebSocket?
-----------------------------------------------------
The SDK handles the wire-level quirks we previously had to encode by
hand: Nova-2 vs Nova-3 query-param spelling (`interim` vs
`interim_results`, `keywords=KW:boost` vs `keyterm=KW`), typed Pydantic
message parsing (`ListenV1Results.channel.alternatives[].words[]`),
and the open / close / keepalive lifecycle. The lifetime model is the
same as the hand-rolled one — one connection per `transcribe()` call,
closed by the `async with` block — so the orchestrator (`SttWorker`)
and the rest of the pipeline are unchanged.

The wire contract with the tests:

* `transcribe()` opens a single WS via
  `AsyncDeepgramClient.listen.v1.connect(...)`. Tests monkey-patch
  `src.transcription.deepgram_stt.AsyncDeepgramClient` (or the
  sync `DeepgramClient`) so no network call is made.
* Each audio chunk is base64-decoded and forwarded with
  `await conn.send_media(<bytes>)`. The mock asserts every payload is
  bytes and matches the chunk's expected length (3200 bytes for 100 ms
  of 16 kHz mono PCM16).
* Each `ListenV1Results` is filtered for `type == "Results"` and
  yielded as a `TranscriptSegment` with `kind="partial"` or
  `kind="final"`.
* The WS is closed by `__aexit__` so the test that asserts
  `conn._closed is True` after iteration completes passes.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator
from typing import Any

from deepgram.client import AsyncDeepgramClient
from deepgram.core.events import EventType
from deepgram.listen.v1.socket_client import AsyncV1SocketClient

from src.logger import logger
from src.schemas.audio import AudioChunk
from src.schemas.transcript import TranscriptSegment
from src.transcription.service import SttService


class DeepgramSttService(SttService):
    """Streaming STT backed by Deepgram Nova-3 (or any configured model).

    Parameters mirror the query params Deepgram exposes on `/v1/listen`.
    Reasonable defaults match the Vietnamese-medical POC setup in `.env`.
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
        keywords: list[str] | None = None,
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

        # SDK connection kwargs. `keyterm` is the Nova-3 spelling for
        # keyword boosting; for older Nova-2 models use `keywords` with a
        # `:boost` suffix. The SDK picks the right spelling per model
        # family; we only set the Nova-3 one.
        self._connect_kwargs: dict[str, Any] = dict(
            model=model,
            language=language,
            encoding=encoding,
            sample_rate=sample_rate,
            channels=channels,
            diarize=diarize,
            vad_events=True,
            utterance_end_ms=utterance_end_ms,
            interim_results=interim,
        )
        if self.keywords:
            self._connect_kwargs["keyterm"] = list(self.keywords)

    async def transcribe(  # type: ignore[override]
        self,
        session_id: str,
        chunks: AsyncIterator[AudioChunk],
    ) -> AsyncIterator[TranscriptSegment]:
        client = AsyncDeepgramClient(api_key=self._api_key)
        async with client.listen.v1.connect(**self._connect_kwargs) as conn:
            sender_task = asyncio.create_task(self._send_loop(conn, chunks))
            try:
                # The async iterator yields Pydantic `ListenV1Results`
                # objects directly — no JSON parsing in our hot path.
                async for msg in conn:
                    seg = _to_segment(msg, session_id)
                    if seg is not None:
                        yield seg
            finally:
                sender_task.cancel()
                try:
                    await sender_task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass

    async def _send_loop(
        self, conn: AsyncV1SocketClient, chunks: AsyncIterator[AudioChunk]
    ) -> None:
        """Forward every audio chunk to Deepgram as raw PCM bytes."""
        try:
            async for chunk in chunks:
                payload = base64.b64decode(chunk.audio_b64)
                await conn.send_media(payload)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.exception("Deepgram send loop crashed")


# --------------------------------------------------------------------- #
# Helpers                                                               #
# --------------------------------------------------------------------- #


def _to_segment(msg: Any, session_id: str) -> TranscriptSegment | None:
    """Turn a Deepgram SDK message into a `TranscriptSegment`, or
    `None` if the message isn't a `Results` frame with transcript text.

    Accepts any of the union members returned by `AsyncV1SocketClient`'s
    async iterator (`ListenV1Results`, `ListenV1Metadata`,
    `ListenV1UtteranceEnd`, `ListenV1SpeechStarted`) — we only build a
    segment when `type == "Results"`.
    """
    # The SDK uses Literal["Results", ...] discriminators; the
    # `EventType.MESSAGE` callback path passes the parsed object too.
    if not hasattr(msg, "type") or msg.type != "Results":
        return None
    if not getattr(msg, "channel", None):
        return None
    alts = msg.channel.alternatives or []
    if not alts:
        return None
    best = alts[0]
    text = (best.transcript or "").strip()
    if not text:
        return None
    words = best.words or []
    speaker_label = _dominant_speaker(words) or "SPEAKER_00"
    start_ms, end_ms = _word_span_ms(words)
    is_final = bool(getattr(msg, "is_final", False))
    return TranscriptSegment(
        session_id=session_id,
        speaker=speaker_label,
        kind="final" if is_final else "partial",
        text=text,
        start_ms=start_ms,
        end_ms=end_ms,
        confidence=float(getattr(best, "confidence", 1.0) or 1.0),
    )


def _dominant_speaker(words: list[Any]) -> str | None:
    """Pick the most-frequent speaker tag in a word list."""
    if not words:
        return None
    counts: dict[int, int] = {}
    for w in words:
        spk = getattr(w, "speaker", None)
        if spk is None:
            continue
        counts[int(spk)] = counts.get(int(spk), 0) + 1
    if not counts:
        return None
    dominant = max(counts, key=counts.get)  # type: ignore[arg-type]
    return f"SPEAKER_{dominant:02d}"


def _word_span_ms(words: list[Any]) -> tuple[int, int]:
    """Return the (start_ms, end_ms) span of a word list, or (0, 0) if empty."""
    if not words:
        return 0, 0
    starts = [getattr(w, "start", 0.0) for w in words if getattr(w, "start", None) is not None]
    ends = [getattr(w, "end", 0.0) for w in words if getattr(w, "end", None) is not None]
    start = min(starts) if starts else 0.0
    end = max(ends) if ends else 0.0
    return int(round(start * 1000)), int(round(end * 1000))


__all__ = ["DeepgramSttService", "EventType"]