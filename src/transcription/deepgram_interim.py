"""Deepgram STT subclass that keeps `speaker_id` on interim transcripts.

The upstream `livekit.plugins.deepgram.SpeechStream._process_stream_event`
deliberately drops speaker info from interim results (see
`live_transcription_to_speech_data` in stt.py:776-780 — the comment is
"interim result doesn't have correct speaker information?"). For the
clinical scribe we *want* speaker info on interim so the role resolver
can tag segments as PATIENT / PRACTITIONER mid-utterance rather than
waiting for an endpoint.

Deepgram's interim WebSocket frames DO carry word-level `speaker` tags,
just less stable than finals. We accept that instability: the worst case
is that a single interim transcript carries the wrong speaker tag for a
few hundred milliseconds before a final flushes and corrects it.

How this fits in
----------------
- `DeepgramInterimSTT` subclasses `livekit.plugins.deepgram.STT` and only
  swaps the `SpeechStream` class returned by `stream()`.
- `InterimDiarizedSpeechStream` subclasses the plugin's `SpeechStream`
  and overrides `_process_stream_event` to extract the dominant speaker
  on interim too. Everything else (WebSocket lifecycle, keepalive,
  reconnect, frame chunking) inherits from the plugin — we don't
  reimplement the I/O.
- `MultiSpeakerAdapter.on_stt_event()` (livekit/agents/stt/multi_speaker_adapter.py:236)
  already sets `is_primary_speaker` on interim results when `speaker_id`
  is present, so the rest of the pipeline gets diarization for free.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from livekit.agents.language import LanguageCode
from livekit.agents.stt import SpeechData, SpeechEvent, SpeechEventType
from livekit.agents.types import (
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.voice.io import TimedString
from livekit.plugins.deepgram.stt import STT, SpeechStream

from src.logger import logger


class InterimDiarizedSpeechStream(SpeechStream):
    """SpeechStream that retains `speaker_id` on interim transcripts."""

    def _process_stream_event(self, data: dict[str, Any]) -> None:
        """Re-implementation of plugin's `_process_stream_event`.

        Only difference: `live_transcription_to_speech_data_with_interim_speaker`
        extracts the dominant word-level speaker on BOTH final and interim
        results. The plugin version deliberately sets `speaker = None` on
        interim.
        """
        assert self._opts.language is not None

        if data["type"] == "SpeechStarted":
            # Mirrors plugin behaviour.
            if self._speaking:
                return
            self._speaking = True
            self._event_ch.send_nowait(SpeechEvent(type=SpeechEventType.START_OF_SPEECH))
            return

        if data["type"] != "Results":
            # Metadata + unknown types — plugin ignores them, so do we.
            if data["type"] != "Metadata":
                logger.warning("received unexpected message from deepgram %s", data)
            return

        metadata = data["metadata"]
        request_id = metadata["request_id"]
        is_final_transcript = data["is_final"]
        is_endpoint = data["speech_final"]
        self._request_id = request_id

        alts = _live_transcription_to_speech_data_with_interim_speaker(
            self._opts.language,
            data,
            is_final=is_final_transcript,
            start_time_offset=self.start_time_offset,
        )

        # The remainder mirrors the plugin's `_process_stream_event`.
        if len(alts) > 0 and alts[0].text:
            if not self._speaking:
                self._speaking = True
                self._event_ch.send_nowait(SpeechEvent(type=SpeechEventType.START_OF_SPEECH))

            if is_final_transcript:
                self._event_ch.send_nowait(
                    SpeechEvent(
                        type=SpeechEventType.FINAL_TRANSCRIPT,
                        request_id=request_id,
                        alternatives=alts,
                    )
                )
            else:
                self._event_ch.send_nowait(
                    SpeechEvent(
                        type=SpeechEventType.INTERIM_TRANSCRIPT,
                        request_id=request_id,
                        alternatives=alts,
                    )
                )

        if is_endpoint and self._speaking:
            self._speaking = False
            self._event_ch.send_nowait(SpeechEvent(type=SpeechEventType.END_OF_SPEECH))


class DeepgramInterimSTT(STT):
    """Deepgram STT that emits `speaker_id` on interim transcripts.

    Drop-in replacement for `livekit.plugins.deepgram.STT` — accepts the
    same constructor args (everything is forwarded via `*args, **kwargs`).
    The only behavioural change is the `SpeechStream` subclass returned
    by `stream()`.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

    def stream(  # type: ignore[override]
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = ...,
    ) -> InterimDiarizedSpeechStream:
        config = self._sanitize_options(language=language)
        stream = InterimDiarizedSpeechStream(
            stt=self,
            conn_options=conn_options,
            opts=config,
            api_key=self._api_key,
            http_session=self._ensure_session(),
            base_url=self._opts.endpoint_url,
        )
        # Plugin maintains a WeakSet of streams for `update_options` fan-out.
        self._streams.add(stream)  # type: ignore[arg-type]
        return stream


def _live_transcription_to_speech_data_with_interim_speaker(
    language: str,
    data: dict[str, Any],
    *,
    is_final: bool,
    start_time_offset: float,
) -> list[SpeechData]:
    """Same shape as the plugin's helper, but extracts `speaker_id`
    from interim results too.

    Plugin source (`livekit/plugins/deepgram/stt.py:776-780`):

        if is_final:
            speakers = [word["speaker"] for word in alt["words"] if "speaker" in word]
            speaker = Counter(speakers).most_common(1)[0][0] if speakers else None
        else:
            # interim result doesn't have correct speaker information?
            speaker = None

    We do the same Counter dance on interim. The dominant speaker across
    the interim words is the best guess we have at the segment's role
    before the endpoint confirms it.
    """
    dg_alts = data["channel"]["alternatives"]
    speech_data: list[SpeechData] = []
    for alt in dg_alts:
        speakers = [word["speaker"] for word in alt["words"] if "speaker" in word]
        speaker = Counter(speakers).most_common(1)[0][0] if speakers else None

        sd = SpeechData(
            language=LanguageCode(language),
            start_time=next((word.get("start", 0) for word in alt["words"]), 0) + start_time_offset,
            end_time=next((word.get("end", 0) for word in alt["words"]), 0) + start_time_offset,
            confidence=alt["confidence"],
            text=alt["transcript"],
            speaker_id=f"S{speaker}" if speaker is not None else None,
            words=[
                TimedString(
                    text=word.get("word", ""),
                    start_time=word.get("start", 0) + start_time_offset,
                    end_time=word.get("end", 0) + start_time_offset,
                    start_time_offset=start_time_offset,
                )
                for word in alt["words"]
            ]
            if alt["words"]
            else None,
        )
        if language == "multi" and "languages" in alt:
            sd.language = LanguageCode(alt["languages"][0])  # TODO: multi-lang
        speech_data.append(sd)
    return speech_data
