// REC overlay — file drop zone (idle) and file preview / playback (busy).
// Drag-drop is handled globally in the App component.

import { useRef, useState, useEffect } from 'react';
import {
  useStore,
  setRecMode,
  setFile,
  setFileUi,
  clearRms,
  setVuLevel,
  showToast,
  logEvent,
  pushIngressLog,
} from '../hooks/useTelemetryStore';
import { fmtTime } from '../utils/format';
import type { RecMode } from '../types';

declare global {
  interface Window {
    LivekitClient?: any;
  }
}

function isAudioFile(f: File): boolean {
  if (f.type && f.type.startsWith('audio/')) return true;
  return /\.(wav|mp3|ogg|flac|m4a|aac|opus|webm)$/i.test(f.name);
}

function mixToMono(audio: AudioBuffer): Float32Array {
  const len = audio.length;
  const out = new Float32Array(len);
  for (let ch = 0; ch < audio.numberOfChannels; ch++) {
    const data = audio.getChannelData(ch);
    for (let i = 0; i < len; i++) out[i] += data[i];
  }
  for (let i = 0; i < len; i++) out[i] /= audio.numberOfChannels;
  return out;
}

function floatToPCM16(float32: Float32Array): Int16Array {
  const len = float32.length;
  const out = new Int16Array(len);
  for (let i = 0; i < len; i++) {
    const s = Math.max(-1, Math.min(1, float32[i]));
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return out;
}

async function toMono16k(decoded: AudioBuffer): Promise<Float32Array> {
  const targetRate = 16000;
  if (decoded.sampleRate === targetRate) {
    return decoded.numberOfChannels > 1 ? mixToMono(decoded) : decoded.getChannelData(0);
  }
  const targetLen = Math.max(1, Math.ceil(decoded.duration * targetRate));
  const offline = new OfflineAudioContext(1, targetLen, targetRate);
  const src = offline.createBufferSource();
  src.buffer = decoded;
  src.connect(offline.destination);
  src.start(0);
  const rendered = await offline.startRendering();
  return rendered.getChannelData(0);
}

interface RecOverlayProps {
  onCancel: () => void;
  onFileSelected: (file: File) => void;
  onPlay: () => void;
  onPause: () => void;
}

export function RecOverlay({ onCancel, onFileSelected, onPlay, onPause }: RecOverlayProps) {
  const recMode = useStore((s) => s.recMode);
  const file = useStore((s) => s.file);
  const fileUi = useStore((s) => s.fileUi);
  const [dragging, setDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const isCompact = file != null;
  const isVisible = recMode === 'file' || dragging;
  const showClass = isVisible ? 'show' : '';
  const compactClass = isCompact ? 'compact' : '';
  const dragClass = dragging ? 'drag' : '';

  const onBrowse = () => {
    fileInputRef.current?.click();
  };

  const onPickFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    e.target.value = '';
    if (!f) return;
    if (!isAudioFile(f)) {
      showToast('not an audio file: ' + f.name);
      return;
    }
    if (recMode !== 'file') setRecMode('file');
    onFileSelected(f);
  };

  const onDropClick = () => {
    fileInputRef.current?.click();
  };

  if (!isVisible) return null;

  return (
    <div className={`rec-overlay ${showClass} ${compactClass} ${dragClass}`} id="recOverlay" data-state={isCompact ? 'busy' : 'idle'}>
      {!isCompact && (
        <div className="overlay-card" id="overlayDrop" onClick={onDropClick}>
          <div className="drop-head">
            <div className="drop-icon">↓</div>
            <div className="drop-title">
              Drop audio file
              <small>or click anywhere in this panel to browse</small>
            </div>
          </div>
          <div className="drop-body">
            <div className="drop-arrow">⤓</div>
            <div className="drop-hint">drag a clip from your desktop</div>
            <button className="browse-btn" id="browseBtn" type="button" onClick={(e) => { e.stopPropagation(); onBrowse(); }}>
              <span>⊟</span><span>Browse files</span>
            </button>
            <div className="drop-formats">supported · wav · mp3 · ogg · flac · m4a</div>
          </div>
        </div>
      )}

      {isCompact && file && (
        <div className="overlay-card file-preview" id="overlayBusy">
          <div className="fp-head">
            <div className="fp-icon">♪</div>
            <div style={{ flex: 1, minWidth: 0 }}>
              <div className="fp-name" id="fpName">{file.name}</div>
              <div className="fp-meta">
                <span><span className="k">size</span>{(file.size > 1024 * 1024 ? (file.size / (1024 * 1024)).toFixed(1) + ' MB' : (file.size / 1024).toFixed(0) + ' KB')}</span>
                <span><span className="k">duration</span>{fmtTime(file.duration_s)}</span>
                <span><span className="k">rate</span>{(file.sample_rate / 1000).toFixed(1)}kHz</span>
                <span><span className="k">channels</span>{file.channels}</span>
                <span><span className="k">chunks</span>{file.chunkCount}</span>
              </div>
            </div>
          </div>
          <div className="fp-progress">
            <div className="fp-bar">
              <div className={`fp-bar-fill ${fileUi.status === 'done' ? 'done' : ''}`} style={{ width: fileUi.pct + '%' }} />
            </div>
            <div className="fp-times">
              <span><span className="now">{fmtTime(fileUi.now)}</span> / {fmtTime(file.duration_s)}</span>
              <span><span>{fileUi.chunks}</span> chunks</span>
            </div>
          </div>
          <div className="fp-controls">
            <button className="fp-btn primary" disabled={fileUi.status === 'streaming'} onClick={onPlay}>
              ▶ {fileUi.status === 'paused' ? 'Resume' : 'Play'}
            </button>
            <button className="fp-btn" disabled={fileUi.status !== 'streaming' && fileUi.status !== 'paused'} onClick={onPause}>
              ⏸ Pause
            </button>
            <span className="fp-spacer" />
            <span className={`fp-status ${fileUi.status === 'streaming' ? 'streaming' : fileUi.status === 'paused' ? 'paused' : fileUi.status === 'done' ? 'done' : fileUi.status === 'error' ? 'error' : ''}`}>
              <span className="led-tiny" />
              <span>{fileUi.statusText}</span>
            </span>
            <button className="fp-btn danger" onClick={onCancel}>✕ Close</button>
          </div>
        </div>
      )}

      <input
        ref={fileInputRef}
        type="file"
        accept="audio/*,.wav,.mp3,.ogg,.flac,.m4a"
        style={{ display: 'none' }}
        onChange={onPickFile}
      />
    </div>
  );
}

// Export the helpers so the parent can use them.
export { isAudioFile, toMono16k, floatToPCM16 };
