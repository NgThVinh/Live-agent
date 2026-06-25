// App shell — the four-pane grid with the trace log collapsed-able.
// Hosts the global drag/drop listener for audio files.

import { useEffect, useRef } from 'react';
import { CommandBar } from './components/CommandBar';
import { PipelineRails } from './components/PipelineRails';
import { MainStage } from './components/MainStage';
import { ProbeInspector } from './components/ProbeInspector';
import { TraceLog } from './components/TraceLog';
import { ModalLayer } from './components/ModalLayer';
import { RecOverlay } from './components/RecOverlay';
import { Toast } from './components/Toast';
import {
  useStore,
  setRecMode,
  showToast,
  getState,
} from './hooks/useTelemetryStore';
import { useTelemetry, useAguiFollow } from './hooks/useTelemetry';
import {
  useAudio,
  startFilePlayback,
  playLoadedFile,
  pauseFilePlayback,
  cancelFilePlayback,
} from './hooks/useAudio';
import { isAudioFile } from './components/RecOverlay';

interface Props {
  baseUrl: string;
}

function App(props: Props) {
  const traceCollapsed = useStore((s) => s.traceCollapsed);
  useTelemetry();
  useAguiFollow();
  useAudio();
  // baseUrl is part of the component contract; downstream consumers
  // (e.g. the AG-UI session hook) consume it via props. Keeping a
  // reference here honors the type so a future tightening of the
  // contract catches a missing wiring.
  const baseUrlRef = useRef(props.baseUrl);
  useEffect(() => {
    baseUrlRef.current = props.baseUrl;
  }, [props.baseUrl]);

  // Stagger fade-in on first mount.
  useEffect(() => {
    const selectors = ['.command-bar', '.pipeline-rails', '.main-stage', '.probe-inspector', '.trace-log'];
    selectors.forEach((sel, i) => {
      const el = document.querySelector(sel) as HTMLElement | null;
      if (!el) return;
      el.style.opacity = '0';
      el.style.transform = 'translateY(4px)';
      setTimeout(() => {
        el.style.transition = 'opacity 280ms ease, transform 280ms ease';
        el.style.opacity = '1';
        el.style.transform = 'translateY(0)';
      }, 60 + i * 40);
    });
  }, []);

  // Global drag/drop for audio files.
  useEffect(() => {
    let dragDepth = 0;
    const onDragEnter = (e: DragEvent) => {
      if (!e.dataTransfer || !Array.from(e.dataTransfer.types || []).includes('Files')) return;
      dragDepth += 1;
      if (getState().recMode !== 'file') setRecMode('file');
    };
    const onDragOver = (e: DragEvent) => {
      if (!e.dataTransfer || !Array.from(e.dataTransfer.types || []).includes('Files')) return;
      e.preventDefault();
    };
    const onDragLeave = (e: DragEvent) => {
      if (!e.dataTransfer || !Array.from(e.dataTransfer.types || []).includes('Files')) return;
      dragDepth = Math.max(0, dragDepth - 1);
    };
    const onDrop = (e: DragEvent) => {
      if (!e.dataTransfer || !e.dataTransfer.files.length) return;
      e.preventDefault();
      dragDepth = 0;
      const f = e.dataTransfer.files[0];
      if (!isAudioFile(f)) {
        showToast('not an audio file: ' + f.name);
        return;
      }
      if (getState().recMode !== 'file') setRecMode('file');
      startFilePlayback(f);
    };
    document.addEventListener('dragenter', onDragEnter);
    document.addEventListener('dragover', onDragOver);
    document.addEventListener('dragleave', onDragLeave);
    document.addEventListener('drop', onDrop);
    return () => {
      document.removeEventListener('dragenter', onDragEnter);
      document.removeEventListener('dragover', onDragOver);
      document.removeEventListener('dragleave', onDragLeave);
      document.removeEventListener('drop', onDrop);
    };
  }, []);

  return (
    <div className={`app ${traceCollapsed ? 'trace-collapsed' : ''}`} id="app">
      <CommandBar />
      <PipelineRails />
      <MainStage />
      <ProbeInspector />
      <TraceLog />
      <RecOverlay
        onCancel={cancelFilePlayback}
        onFileSelected={(f) => startFilePlayback(f)}
        onPlay={playLoadedFile}
        onPause={pauseFilePlayback}
      />
      <ModalLayer />
      <Toast />
    </div>
  );
}

export default App;
