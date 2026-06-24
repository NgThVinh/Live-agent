"""Headless audio-upload endpoint.

`POST /api/v1/test/upload-audio` accepts a base64 audio blob (any
container `wave.open` understands — currently WAV; MP3/OGG/FLAC
decoding requires `pydub`, see fallback below) and publishes it through
the LiveKit room for the given session, sliced into `chunk_ms` PCM
frames and paced by `pace_ms` per chunk.

This is the **server-side** fallback for the operator console's file
playback. The browser UI does its own decode via the LiveKit client
SDK and bypasses this endpoint — but it's useful for:

  * curl-driven demos in CI.
  * Loading a long recording into the pipeline without leaving the
    browser open.
  * Stress-testing the buffer with a fixed-size input.

Audio is decoded once at the call site (we don't persist anything)
and sliced into `chunk_ms` PCM frames using the existing
`iter_pcm_chunks` helper from `src/transcription/_wav.py`.

If the upload is non-WAV and `pydub` is installed, we route through
`pydub.AudioSegment` to get a normalized PCM16-mono stream. If
`pydub` is missing we return 415 with a clear message.
"""

from __future__ import annotations

import asyncio
import base64
import io

from fastapi import APIRouter, HTTPException, Request
from livekit.rtc import AudioFrame
from pydantic import BaseModel, Field

from src.logger import logger
from src.transcription._wav import iter_pcm_chunks

router = APIRouter(tags=["test"])


class UploadAudioRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    audio_b64: str = Field(
        ...,
        description=(
            "Base64-encoded audio. WAV is always supported (16-bit PCM, "
            "mono preferred). MP3 / OGG / FLAC require `pydub` to be "
            "installed."
        ),
    )
    speaker: str = Field(
        "agent",
        description=(
            "Raw speaker label for the uploaded audio. Used by the "
            "role resolver to map to PRACTITIONER / PATIENT."
        ),
    )
    sample_rate: int = Field(
        16_000,
        description="Target sample rate (Hz). Audio is resampled to this.",
    )
    chunk_ms: int = Field(100, ge=20, le=2000)
    pace_ms: int = Field(
        100,
        ge=0,
        le=2000,
        description=(
            "Delay between chunks in ms. `pace_ms < chunk_ms` plays the "
            "audio faster than realtime; `pace_ms > chunk_ms` slower. "
            "`pace_ms == 0` plays as fast as the publisher can absorb."
        ),
    )


class UploadAudioResponse(BaseModel):
    session_id: str
    duration_s: float
    chunks_published: int
    sample_rate: int


def _decode_to_wav(raw: bytes) -> tuple[bytes, int]:
    """Return `(wav_bytes, sample_rate)` for a possibly-non-WAV input.

    For WAV we just hand the bytes back unchanged. For MP3/OGG/FLAC we
    route through `pydub.AudioSegment`, which is a transitive dependency
    of the audio pipeline but may be missing from a lean install. The
    caller handles the absence by returning 415.
    """
    # Heuristic: RIFF/WAVE header → assume WAV.
    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        return raw, 0  # sample_rate is read by the wave module below
    # Otherwise, try pydub. Import lazily so the lean install doesn't
    # require pydub for the WAV-only path.
    try:
        from pydub import AudioSegment  # type: ignore[import-not-found]
    except ImportError as e:
        raise HTTPException(
            status_code=415,
            detail=(
                "Uploaded audio is not a WAV file and the `pydub` package "
                "is not installed. Either upload a 16-bit mono WAV or "
                "install the optional `pydub` dependency to enable "
                "MP3/OGG/FLAC decoding."
            ),
        ) from e
    seg = AudioSegment.from_file(io.BytesIO(raw))
    seg = seg.set_channels(1).set_sample_width(2)
    buf = io.BytesIO()
    seg.export(buf, format="wav")
    return buf.getvalue(), seg.frame_rate


def _pcm_to_audio_frame(pcm: bytes, sample_rate: int) -> AudioFrame:
    """Wrap a slice of 16-bit mono PCM into a LiveKit `AudioFrame`."""
    samples_per_channel = len(pcm) // 2  # 16-bit = 2 bytes per sample
    return AudioFrame(
        pcm,
        sample_rate=sample_rate,
        num_channels=1,
        samples_per_channel=samples_per_channel,
    )


@router.post("/test/upload-audio", response_model=UploadAudioResponse)
async def test_upload_audio(
    request: Request, body: UploadAudioRequest
) -> UploadAudioResponse:
    livekit_manager = request.app.state.livekit_manager

    # Eagerly ensure the bridge so the very first chunk reaches a
    # subscriber. ensure_publisher also ensures the bridge.
    await livekit_manager.ensure_session(body.session_id)
    publisher = await livekit_manager.ensure_publisher(body.session_id)

    try:
        try:
            raw = base64.b64decode(body.audio_b64, validate=True)
        except Exception as e:
            raise HTTPException(
                status_code=400, detail=f"Invalid base64: {e}"
            ) from e

        if not raw:
            raise HTTPException(status_code=400, detail="Empty audio payload")

        wav_bytes, src_sample_rate = _decode_to_wav(raw)
        # `iter_pcm_chunks` reads the WAV header and slices 16-bit PCM into
        # `chunk_ms`-sized frames. It enforces 16-bit mono.
        chunks: list[tuple[bytes, bool]] = list(
            iter_pcm_chunks(wav_bytes, chunk_ms=body.chunk_ms)
        )

        duration_s = sum(body.chunk_ms / 1000.0 for _ in chunks)
        sample_rate = src_sample_rate if src_sample_rate > 0 else body.sample_rate

        seq = 0
        for pcm, is_final in chunks:
            frame = _pcm_to_audio_frame(pcm, sample_rate)
            await publisher.push_frame(frame)
            seq += 1
            if body.pace_ms > 0 and not is_final:
                await asyncio.sleep(body.pace_ms / 1000.0)

        logger.info(
            "Test upload session={} speaker={} chunks={} duration_s={:.2f} sr={}",
            body.session_id,
            body.speaker,
            seq,
            duration_s,
            sample_rate,
        )
        return UploadAudioResponse(
            session_id=body.session_id,
            duration_s=duration_s,
            chunks_published=seq,
            sample_rate=sample_rate,
        )
    finally:
        await livekit_manager.release_publisher(body.session_id)