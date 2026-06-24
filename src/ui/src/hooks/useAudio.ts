// Audio recording & playback — talks to LiveKit via the JS client SDK.
// Mirrors the original HTML logic:
//  - mic mode: getUserMedia → publish to LiveKit → meter RMS via WebAudio
//  - file mode: decode → resample to 16kHz mono PCM16 → publish to LiveKit
//  - synthetic mode: POST /api/v1/test/push

import { useEffect, useRef } from 'react';
import {
  useStore,
  getState,
  logEvent,
  pushIngressLog,
  pushRms,
  setVuLevel,
  clearRms,
  setFile,
  setFileUi,
  setRecMode,
  showToast,
} from './useTelemetryStore';
import { fmtTime, esc } from '../utils/format';
import { toMono16k, floatToPCM16 } from '../components/RecOverlay';
import type { FilePlaybackState } from './useTelemetryStore';

declare global {
  interface Window {
    LivekitClient?: any;
  }
}

let _lkRoom: any = null;
let _lkMicMeter: any = null;
let _lkMeterCtx: AudioContext | null = null;
let _lkMeterSrc: MediaStreamAudioSourceNode | null = null;
let _lkMeterAnalyser: AnalyserNode | null = null;
let _lkMeterBuf: Float32Array | null = null;
let _fileLkRoom: any = null;
let _fileLkTrack: any = null;
let _fileAudioCtx: AudioContext | null = null;
let _fileAudioSource: AudioBufferSourceNode | null = null;
let _filePlayAbort = false;
let _filePaused = false;

export function useAudio() {
  // Re-render trigger to call lifecycle hooks when recMode changes.
  const recMode = useStore((s) => s.recMode);
  const sessionId = useStore((s) => s.sessionId);
  const recModeRef = useRef(recMode);
  const sessionIdRef = useRef(sessionId);

  useEffect(() => { recModeRef.current = recMode; }, [recMode]);
  useEffect(() => { sessionIdRef.current = sessionId; }, [sessionId]);

  // Whenever recMode changes, start/stop the right source.
  useEffect(() => {
    if (recMode === 'mic') {
      startMic();
    } else if (recMode === 'synthetic') {
      pushSynthetic();
    } else if (recMode === null) {
      stopMic();
      stopFilePlayback();
      // Don't clear the loaded file — user may want to re-play.
    }
  }, [recMode]);

  // On sessionId change, reconnect.
  useEffect(() => {
    if (_lkRoom) {
      stopMic();
      if (recModeRef.current === 'mic') startMic();
    }
    if (_fileLkRoom) {
      stopFilePlayback();
    }
  }, [sessionId]);
}

async function startMic() {
  try {
    if (!window.LivekitClient?.Room) {
      showToast('LiveKit client SDK not loaded');
      setRecMode(null);
      return;
    }
    const LiveKitRoom = window.LivekitClient.Room;
    const sid = getState().sessionId;
    const identity = 'browser-' + Math.random().toString(36).slice(2, 10);

    const tokenResp = await fetch(`/api/v1/sessions/${encodeURIComponent(sid)}/token`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ identity, ttl_seconds: 3600 }),
    });
    if (!tokenResp.ok) throw new Error('token mint failed: HTTP ' + tokenResp.status);
    const { token, url } = await tokenResp.json();

    const lkRoom = new LiveKitRoom({
      adaptiveStream: true,
      dynacast: true,
      publishDefaults: { audioPreset: { maxBitrate: 32000 } },
    });
    await lkRoom.connect(url, token);
    _lkRoom = lkRoom;
    logEvent({ type: 'audio', stage: 'ai', msg: 'LiveKit room connected · ' + identity });

    await lkRoom.localParticipant.setMicrophoneEnabled(true);
    logEvent({ type: 'audio', stage: 'ai', msg: 'mic published to LiveKit' });

    let micChunkSeq = 0;
    _lkMicMeter = setInterval(() => {
      try {
        const pubs = lkRoom.localParticipant.trackPublications;
        for (const pub of pubs.values()) {
          if (pub.kind === 'audio' && pub.track && pub.track.mediaStreamTrack) {
            const mst: MediaStreamTrack = pub.track.mediaStreamTrack;
            if (!_lkMeterCtx) {
              _lkMeterCtx = new AudioContext();
              _lkMeterSrc = _lkMeterCtx.createMediaStreamSource(new MediaStream([mst]));
              _lkMeterAnalyser = _lkMeterCtx.createAnalyser();
              _lkMeterAnalyser.fftSize = 1024;
              _lkMeterSrc.connect(_lkMeterAnalyser);
              _lkMeterBuf = new Float32Array(new ArrayBuffer(_lkMeterAnalyser.fftSize * 4));
            }
            _lkMeterAnalyser!.getFloatTimeDomainData(_lkMeterBuf! as Float32Array<ArrayBuffer>);
            let sumSq = 0;
            for (let k = 0; k < _lkMeterBuf!.length; k++) {
              const v = _lkMeterBuf![k]; sumSq += v * v;
            }
            const rms = Math.sqrt(sumSq / _lkMeterBuf!.length);
            setVuLevel(Math.min(100, Math.round(rms * 200)));
            pushRms(rms);
            micChunkSeq += 1;
            pushIngressLog({ source: 'mic', seq: micChunkSeq, bytes: 0 });
            return;
          }
        }
      } catch (_) { /* ignore transient metric errors */ }
    }, 250);
  } catch (e: any) {
    showToast('mic error: ' + e.message);
    logEvent({ type: 'audio', stage: 'ai', msg: 'mic error · ' + e.message });
    if (_lkRoom) { try { await _lkRoom.disconnect(); } catch (_) {} _lkRoom = null; }
    setRecMode(null);
  }
}

function stopMic() {
  if (_lkMicMeter) { clearInterval(_lkMicMeter); _lkMicMeter = null; }
  if (_lkMeterCtx) {
    try { _lkMeterCtx.close(); } catch (_) {}
    _lkMeterCtx = null;
    _lkMeterSrc = null;
    _lkMeterAnalyser = null;
    _lkMeterBuf = null;
  }
  if (_lkRoom) {
    try {
      _lkRoom.localParticipant.setMicrophoneEnabled(false).catch(() => {});
    } catch (_) {}
    _lkRoom.disconnect().catch(() => {});
    _lkRoom = null;
  }
  setVuLevel(0);
}

async function pushSynthetic() {
  const speakers = ['SPEAKER_00', 'SPEAKER_01'];
  const turns = 6;
  const sid = getState().sessionId;
  try {
    const r = await fetch('/api/v1/test/push', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sid, turns, chunks_per_turn: 3, speakers }),
    });
    if (!r.ok) {
      showToast('synthetic push failed: ' + r.status);
      setRecMode(null);
      return;
    }
    const data = await r.json();
    logEvent({ type: 'audio', stage: 'ai', msg: 'synthetic push · ' + turns + ' turns · ' + (data.chunks_published || '?') + ' chunks', payload: data });
    const pushed = data.chunks_published || 0;
    for (let k = 0; k < pushed; k++) {
      pushIngressLog({ source: 'synthetic', seq: k + 1, bytes: 1600 });
    }
    showToast('synthetic: ' + turns + ' turns pushed');
    setTimeout(() => setRecMode(null), 2000);
  } catch (e: any) {
    showToast('synthetic error: ' + e.message);
    setRecMode(null);
  }
}

export async function startFilePlayback(file: File) {
  logEvent({ type: 'audio', stage: 'ai', msg: 'file selected · ' + file.name + ' · ' + (file.size / 1024).toFixed(1) + 'kb · ' + (file.type || 'unknown') });
  try {
    const buf = await file.arrayBuffer();
    const probeCtx = new (window.AudioContext || (window as any).webkitAudioContext)();
    let decoded: AudioBuffer;
    try {
      decoded = await probeCtx.decodeAudioData(buf.slice(0));
    } catch (decodeErr: any) {
      probeCtx.close().catch(() => {});
      throw new Error('decode failed — try WAV, MP3, OGG, FLAC, or M4A. (' + decodeErr.message + ')');
    }
    probeCtx.close().catch(() => {});

    const mono = await toMono16k(decoded);
    const pcm = floatToPCM16(mono);

    const fstate: FilePlaybackState = {
      name: file.name,
      size: file.size,
      type: file.type || 'audio/*',
      duration_s: mono.length / 16000,
      sample_rate: 16000,
      channels: 1,
      pcm,
      chunkCount: Math.ceil(pcm.length / 1600),
    };
    setFile(fstate);
    setFileUi({ status: 'ready', statusText: 'ready', pct: 0, now: 0, chunks: 0 });
    await playFileFromState(fstate);
  } catch (e: any) {
    showToast('file error: ' + e.message);
    logEvent({ type: 'audio', stage: 'ai', msg: 'file error · ' + e.message });
    setFileUi({ status: 'error', statusText: 'error' });
  }
}

async function playFileFromState(f: FilePlaybackState) {
  if (_fileLkRoom) {
    logEvent({ type: 'audio', stage: 'ai', msg: 'playFileFromState refused · already connected' });
    return;
  }

  if (!window.LivekitClient?.Room) {
    showToast('LiveKit client SDK not loaded');
    return;
  }
  const LiveKitRoom = window.LivekitClient.Room;
  const sid = getState().sessionId;
  const identity = 'browser-file-' + Math.random().toString(36).slice(2, 10);

  let tokenInfo;
  try {
    const tokenResp = await fetch(`/api/v1/sessions/${encodeURIComponent(sid)}/token`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ identity, ttl_seconds: 3600 }),
    });
    if (!tokenResp.ok) throw new Error('token mint failed: HTTP ' + tokenResp.status);
    tokenInfo = await tokenResp.json();
  } catch (e: any) {
    showToast('LiveKit token error: ' + e.message);
    setFileUi({ status: 'error', statusText: 'token failed' });
    return;
  }

  let lkRoom;
  try {
    lkRoom = new LiveKitRoom({
      adaptiveStream: true,
      dynacast: true,
      publishDefaults: { audioPreset: { maxBitrate: 32000 } },
    });
    await lkRoom.connect(tokenInfo.url, tokenInfo.token);
    _fileLkRoom = lkRoom;
    logEvent({ type: 'audio', stage: 'ai', msg: 'file LiveKit room connected · ' + identity });
  } catch (e: any) {
    showToast('LiveKit connect error: ' + e.message);
    setFileUi({ status: 'error', statusText: 'connect failed' });
    return;
  }

  let audioCtx: AudioContext | null = null;
  let destination: MediaStreamAudioDestinationNode | null = null;
  let bufSource: AudioBufferSourceNode | null = null;
  let mediaTrack: MediaStreamTrack | null = null;
  let track: any = null;
  try {
    audioCtx = new (window.AudioContext || (window as any).webkitAudioContext)({
      sampleRate: f.sample_rate,
    });
    destination = audioCtx.createMediaStreamDestination();

    const float32 = new Float32Array(f.pcm.length);
    for (let i = 0; i < f.pcm.length; i++) float32[i] = f.pcm[i] / 32768;

    const buffer = audioCtx.createBuffer(1, float32.length, f.sample_rate);
    buffer.copyToChannel(float32 as Float32Array<ArrayBuffer>, 0);

    bufSource = audioCtx.createBufferSource();
    bufSource.buffer = buffer;
    bufSource.connect(destination);

    bufSource.start();
    await audioCtx.resume();

    mediaTrack = destination.stream.getAudioTracks()[0];
    if (!mediaTrack) throw new Error('MediaStreamAudioDestinationNode produced no audio track');

    const pub = await lkRoom.localParticipant.publishTrack(mediaTrack, {
      audioPreset: { maxBitrate: 32000 },
    });
    track = pub.track;
  } catch (e: any) {
    showToast('publish error: ' + e.message);
    setFileUi({ status: 'error', statusText: 'publish failed' });
    try { if (bufSource) bufSource.stop(); } catch (_) {}
    try { if (audioCtx) await audioCtx.close(); } catch (_) {}
    try { await lkRoom.disconnect(); } catch (_) {}
    _fileLkRoom = null;
    return;
  }

  _filePlayAbort = false;
  _filePaused = false;
  _fileLkTrack = track;
  _fileAudioCtx = audioCtx;
  _fileAudioSource = bufSource;
  setFileUi({ status: 'streaming', statusText: 'streaming' });
  logEvent({ type: 'audio', stage: 'ai', msg: 'file LiveKit track published · streaming ' + f.name });

  const durationSamples = f.pcm.length;
  const sampleRate = f.sample_rate;

  runFilePlaybackUI(f, durationSamples, sampleRate).then(() => {
    setFileUi({ status: 'done', statusText: 'done', pct: 100 });
    logEvent({ type: 'audio', stage: 'ai', msg: 'file playback complete · ' + fmtTime(durationSamples / sampleRate) });
    cleanupAfterPlayback();
  }).catch(() => {
    setFileUi({ status: 'paused', statusText: 'aborted' });
    cleanupAfterPlayback();
  });
}

function runFilePlaybackUI(f: FilePlaybackState, durationSamples: number, sampleRate: number): Promise<void> {
  return new Promise((resolve, reject) => {
    if (!_fileAudioCtx) { reject(new Error('no audio ctx')); return; }
    const startTime = _fileAudioCtx.currentTime;
    const tickMs = 33;
    let chunkSeq = 0;

    const tick = () => {
      if (_filePlayAbort) {
        logEvent({ type: 'audio', stage: 'ai', msg: 'file playback aborted at chunk #' + chunkSeq });
        setFileUi({ status: 'paused', statusText: 'aborted' });
        reject(new Error('aborted'));
        return;
      }
      if (!_fileAudioCtx) { reject(new Error('audio ctx gone')); return; }
      const elapsedS = _fileAudioCtx.currentTime - startTime;
      const samplePos = Math.min(durationSamples, Math.floor(elapsedS * sampleRate));
      const pct = Math.min(100, (samplePos / durationSamples) * 100);
      setFileUi({ pct, now: elapsedS });

      const seq = Math.floor(elapsedS * 10);
      if (seq > chunkSeq) {
        chunkSeq = seq;
        setFileUi({ chunks: seq });
        const isFinal = samplePos >= durationSamples;
        pushIngressLog({ source: 'file', seq, bytes: 0, final: isFinal });
        if (seq === 1 || seq % 10 === 0 || isFinal) {
          logEvent({
            type: 'audio',
            stage: 'ai',
            msg: 'file chunk #' + seq + ' · ' + (samplePos / sampleRate).toFixed(2) + 's' + (isFinal ? ' · FINAL' : ''),
          });
        }
      }

      const win = Math.min(sampleRate / 10, samplePos);
      if (win > 0) {
        const start = Math.max(0, samplePos - win);
        let sumSq = 0;
        for (let i = start; i < samplePos; i++) {
          const v = f.pcm[i] / 32768;
          sumSq += v * v;
        }
        const rms = Math.sqrt(sumSq / win);
        setVuLevel(Math.min(100, Math.round(rms * 200)));
        pushRms(rms);
      }

      if (samplePos >= durationSamples) {
        resolve();
        return;
      }
      setTimeout(tick, tickMs);
    };
    setTimeout(tick, tickMs);
  });
}

function cleanupAfterPlayback() {
  if (_fileLkTrack) { try { _fileLkTrack.stop(); } catch (_) {} _fileLkTrack = null; }
  if (_fileLkRoom) {
    try { _fileLkRoom.disconnect(); } catch (_) {}
    _fileLkRoom = null;
  }
  if (_fileAudioCtx) {
    _fileAudioCtx.close().catch(() => {});
    _fileAudioCtx = null;
  }
  _fileAudioSource = null;
}

export function stopFilePlayback() {
  _filePlayAbort = true;
  _filePaused = false;
  if (_fileAudioSource) {
    try { _fileAudioSource.stop(); } catch (_) {}
    _fileAudioSource = null;
  }
  if (_fileAudioCtx) {
    _fileAudioCtx.close().catch(() => {});
    _fileAudioCtx = null;
  }
  if (_fileLkTrack) { try { _fileLkTrack.stop(); } catch (_) {} _fileLkTrack = null; }
  if (_fileLkRoom) {
    try { _fileLkRoom.disconnect(); } catch (_) {}
    _fileLkRoom = null;
  }
}

export function pauseFilePlayback() {
  _filePaused = !_filePaused;
  setFileUi({
    status: _filePaused ? 'paused' : 'streaming',
    statusText: _filePaused ? 'paused' : 'streaming',
  });
  if (_fileAudioCtx) {
    if (_filePaused) _fileAudioCtx.suspend().catch(() => {});
    else _fileAudioCtx.resume().catch(() => {});
  }
}

export function playLoadedFile() {
  const f = getState().file;
  if (!f) return;
  playFileFromState(f);
}

export function cancelFilePlayback() {
  stopFilePlayback();
  setRecMode(null);
  setFile(null);
  clearRms();
}
