"""Gemini streaming STT service (Live API).

Opens a bidirectional session to the Gemini Live API, streams each
incoming `AudioChunk` (base64-decoded PCM16 bytes) as realtime audio,
and yields `TranscriptSegment`s built from the API's
`input_transcription` stream.

Why the Live API and not `generateContent`?
-------------------------------------------
The pipeline is streaming: audio chunks flow in continuously and we
want transcript segments to flow out as the doctor speaks, with
utterance boundaries detected by VAD. The Live API gives us all three
for free:

  * realtime PCM input (`send_realtime_input(audio=...)`)
  * automatic voice-activity detection (server-side)
  * incremental input transcription (`server_content.input_transcription`)
    plus a `turn_complete` signal when the speaker pauses.

We map that onto our `TranscriptSegment` contract:

  * each `input_transcription.text` delta extends a per-turn buffer and
    is emitted as a `kind="partial"` segment.
  * when `turn_complete` arrives we emit the accumulated buffer as a
    `kind="final"` segment and reset.

Limitations (POC):
  * No diarization. The Live API input transcription does not separate
    speakers, so every segment is labelled `SPEAKER_00`. The
    `RoleMapper` override path (set-speaker) still works.
  * No word-level timestamps. We approximate `start_ms`/`end_ms` from a
    running counter of audio bytes streamed so far.
  * The model still produces a (text) turn we don't use; the system
    instruction asks it to stay silent to keep that cheap.

Like `DeepgramSttService`, this is intentionally narrow: one session
per `transcribe()` call, no reconnect, WS closed by the `async with`.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator

from google import genai
from google.genai import types

from src.logger import logger
from src.schemas.audio import AudioChunk
from src.schemas.transcript import TranscriptSegment
from src.transcription.service import SttService


class GeminiSttService(SttService):
    """Streaming STT backed by the Gemini Live API.

    The wire contract with the tests mirrors `DeepgramSttService`:

    * `transcribe()` opens one Live session via
      `genai.Client(...).aio.live.connect(...)`. Tests monkey-patch
      `src.transcription.gemini_stt.genai.Client` to avoid a network
      call.
    * Each audio chunk is base64-decoded and forwarded with
      `session.send_realtime_input(audio=Blob(data=<bytes>, ...))`.
    * Each `input_transcription` delta and each `turn_complete` is
      turned into a `TranscriptSegment` (partial / final respectively).
    """

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "gemini-2.5-flash-native-audio-latest",
        language: str = "en",
        sample_rate: int = 16000,
        system_instruction: str | None = None,
        response_modality: str = "AUDIO",
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("GeminiSttService requires a non-empty api_key")
        if sample_rate != 16000:
            # The Live API expects 16 kHz PCM input.
            raise ValueError(
                f"GeminiSttService only supports 16 kHz PCM input (got {sample_rate})"
            )

        self._api_key = api_key.strip()
        self.model = model
        self.language = language
        self.sample_rate = sample_rate
        self._system_instruction = system_instruction
        self._response_modality = response_modality
        self._mime_type = f"audio/pcm;rate={sample_rate}"

    def _build_config(self) -> types.LiveConnectConfig:
        # The Live API requires a response modality. The native-audio
        # models only support AUDIO; the older half-cascade models also
        # support TEXT. We default to AUDIO (broadest support) and never
        # read the model turn — we only consume `input_transcription`,
        # the transcription of what the *speaker* said. The system
        # instruction asks the model to stay silent to keep that cheap.
        return types.LiveConnectConfig(
            response_modalities=[self._response_modality],
            input_audio_transcription=types.AudioTranscriptionConfig(),
            system_instruction=self._system_instruction or None,
        )

    async def transcribe(  # type: ignore[override]
        self,
        session_id: str,
        chunks: AsyncIterator[AudioChunk],
    ) -> AsyncIterator[TranscriptSegment]:
        client = genai.Client(api_key=self._api_key)
        # Mutable running counter (ms of audio streamed) shared with the
        # send loop so finals get an approximate time span.
        clock = {"sent_ms": 0, "turn_start_ms": 0}

        async with client.aio.live.connect(
            model=self.model, config=self._build_config()
        ) as session:
            sender_task = asyncio.create_task(
                self._send_loop(session, chunks, clock)
            )
            try:
                buffer = ""
                async for message in session.receive():
                    if self._is_stop_sentinel(message):
                        continue
                    sc = message.server_content
                    if sc is None:
                        continue

                    it = sc.input_transcription
                    if it is not None and it.text:
                        buffer += it.text
                        yield TranscriptSegment(
                            session_id=session_id,
                            speaker="SPEAKER_00",
                            kind="partial",
                            text=buffer.strip(),
                            start_ms=clock["turn_start_ms"],
                            end_ms=clock["sent_ms"],
                        )

                    if sc.turn_complete and buffer.strip():
                        text = buffer.strip()
                        yield TranscriptSegment(
                            session_id=session_id,
                            speaker="SPEAKER_00",
                            kind="final",
                            text=text,
                            start_ms=clock["turn_start_ms"],
                            end_ms=clock["sent_ms"],
                            confidence=1.0,
                        )
                        logger.debug(
                            "Gemini STT final session={} text={!r}",
                            session_id,
                            text[:60],
                        )
                        buffer = ""
                        clock["turn_start_ms"] = clock["sent_ms"]
            finally:
                sender_task.cancel()
                try:
                    await sender_task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass

    async def _send_loop(
        self,
        session: "genai.live.AsyncSession",
        chunks: AsyncIterator[AudioChunk],
        clock: dict[str, int],
    ) -> None:
        """Forward every audio chunk to Gemini as realtime PCM."""
        try:
            async for chunk in chunks:
                payload = base64.b64decode(chunk.audio_b64)
                await session.send_realtime_input(
                    audio=types.Blob(data=payload, mime_type=self._mime_type)
                )
                # 16-bit mono → 2 bytes/sample.
                clock["sent_ms"] += int(
                    len(payload) / 2 / self.sample_rate * 1000
                )
            # Tell the server the audio stream has ended so it can flush
            # the final transcription.
            await session.send_realtime_input(audio_stream_end=True)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.exception("Gemini send loop crashed")

    @staticmethod
    def _is_stop_sentinel(message: object) -> bool:
        """Defensive: some SDK builds surface a None/empty keepalive."""
        return message is None