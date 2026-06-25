// Top command bar — brand, session id, throughput sparklines, REC mode, clock.

import { useEffect, useRef, useState } from 'react';
import { Sparkline } from './Sparkline';
import { useStore, setSessionId, setRecMode, showToast } from '../hooks/useTelemetryStore';
import { loadSession, mintSession, refreshSessionsList } from '../hooks/useTelemetry';
import { fmtClock } from '../utils/format';
import type { RecMode } from '../types';
import type { FormSummary } from '../types/forms';

function shortDate(iso?: string | null): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const mm = String(d.getMonth() + 1).padStart(2, '0');
  const dd = String(d.getDate()).padStart(2, '0');
  const hh = String(d.getHours()).padStart(2, '0');
  const mi = String(d.getMinutes()).padStart(2, '0');
  return `${mm}-${dd} ${hh}:${mi}`;
}

export function CommandBar() {
  const throughput = useStore((s) => s.throughput);
  const sessionId = useStore((s) => s.sessionId);
  const recMode = useStore((s) => s.recMode);
  const startTime = useStore((s) => s.startTime);
  const status = useStore((s) => s.status);
  const vuLevel = useStore((s) => s.vuLevel);
  const wsOpen = useStore((s) => s.wsOpen);
  const sessions = useStore((s) => s.sessions);
  const sessionsLoading = useStore((s) => s.sessionsLoading);

  const [menuOpen, setMenuOpen] = useState(false);
  const [sessionsOpen, setSessionsOpen] = useState(false);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [pickerCatalog, setPickerCatalog] = useState<FormSummary[]>([]);
  const [pickerLoading, setPickerLoading] = useState(false);
  const [clock, setClock] = useState(fmtClock(Date.now() - startTime));
  const [draftSession, setDraftSession] = useState(sessionId);
  const recRef = useRef<HTMLDivElement | null>(null);
  const sessionsRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const id = setInterval(() => setClock(fmtClock(Date.now() - startTime)), 1000);
    return () => clearInterval(id);
  }, [startTime]);

  useEffect(() => {
    setDraftSession(sessionId);
  }, [sessionId]);

  useEffect(() => {
    if (!menuOpen) return;
    const onClick = (e: MouseEvent) => {
      if (!recRef.current?.contains(e.target as Node)) setMenuOpen(false);
    };
    document.addEventListener('click', onClick);
    return () => document.removeEventListener('click', onClick);
  }, [menuOpen]);

  // Close sessions dropdown on outside click; refresh the list lazily
  // every time it opens so the user always sees the latest.
  useEffect(() => {
    if (!sessionsOpen) return;
    void refreshSessionsList();
    const onClick = (e: MouseEvent) => {
      if (!sessionsRef.current?.contains(e.target as Node)) setSessionsOpen(false);
    };
    document.addEventListener('click', onClick);
    return () => document.removeEventListener('click', onClick);
  }, [sessionsOpen]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (recMode != null) setRecMode(null);
        if (sessionsOpen) setSessionsOpen(false);
      }
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [recMode, sessionsOpen]);

  const handleRecClick = (e: React.MouseEvent) => {
    e.stopPropagation();
    setMenuOpen((o) => !o);
  };

  const handlePickMode = (mode: 'stop' | RecMode) => {
    setMenuOpen(false);
    if (mode === 'stop') {
      setRecMode(null);
    } else {
      setRecMode(mode);
    }
  };

  // Commit the typed session id — only loads (replays history, reconnects
  // WS, refreshes memory) if the value actually changed. Without this,
  // switching tabs back into the input would re-fetch on every blur.
  const commitSession = () => {
    const next = draftSession.trim() || 'abc-12345';
    if (next === sessionId) return;
    void loadSession(next);
  };

  const handlePickSession = (sid: string) => {
    setSessionsOpen(false);
    if (sid === sessionId) return;
    void loadSession(sid);
  };

  const handleMintNew = async () => {
    setSessionsOpen(false);
    setPickerOpen(true);
    setPickerLoading(true);
    try {
      const r = await fetch('/api/v1/forms');
      if (r.ok) {
        const data = await r.json();
        setPickerCatalog(data.forms ?? []);
      }
    } catch {
      /* keep empty */
    } finally {
      setPickerLoading(false);
    }
  };

  const handlePickForm = async (formType: string) => {
    setPickerOpen(false);
    // For now the form_sha is empty — the backend doesn't return it on
    // the catalog summary; the detail endpoint also doesn't include it
    // today. Future: surface a /forms/{type}/sha endpoint or include it
    // on FormSummary.
    const sid = await mintSession({ form_type: formType, form_sha: '' });
    if (!sid) {
      showToast('failed to mint session');
      return;
    }
    await loadSession(sid);
  };

  const meta = (() => {
    if (!status?.service) return 'uptime · recording';
    const prefix = status.service.env === 'development' ? 'dev · ' : 'prod · ';
    return prefix + 'uptime ' + fmtClock((status.service.uptime_s ?? 0) * 1000);
  })();

  const recLabel =
    recMode === 'mic' ? 'MIC LIVE'
    : recMode === 'file' ? 'FILE PLAYING'
    : recMode === 'synthetic' ? 'SYNTH'
    : 'IDLE';

  const modeClass =
    recMode === 'mic' ? 'mode-mic'
    : recMode === 'file' ? 'mode-file'
    : recMode === 'synthetic' ? 'mode-synthetic'
    : '';

  // Sort sessions most-recently-active first so the top of the dropdown
  // is the most useful entry.
  const sortedSessions = [...sessions].sort((a, b) => {
    const aT = a.last_event_at || a.created_at || '';
    const bT = b.last_event_at || b.created_at || '';
    return bT.localeCompare(aT);
  });

  return (
    <header className="command-bar" id="commandBar">
      <div className="cb-brand">
        <span className="dim">Live Transcription</span>Telemetry Lab
      </div>

      <div className="cb-session">
        <span className="label">session</span>
        <input
          id="sessionId"
          type="text"
          value={draftSession}
          spellCheck={false}
          onChange={(e) => setDraftSession(e.target.value)}
          onBlur={commitSession}
          onKeyDown={(e) => { if (e.key === 'Enter') commitSession(); }}
        />
      </div>

      <div className="cb-sessions" ref={sessionsRef}>
        <button
          className={`sessions-btn ${sessionsOpen ? 'active' : ''}`}
          id="sessionsBtn"
          aria-expanded={sessionsOpen}
          title="Load or mint a session"
          onClick={(e) => {
            e.stopPropagation();
            setSessionsOpen((o) => !o);
          }}
        >
          <span className="dot" />
          <span className="label">Sessions · {sessions.length}</span>
          <span className="caret">▾</span>
        </button>
        <div className={`sessions-menu ${sessionsOpen ? 'open' : ''}`} id="sessionsMenu">
          <button
            type="button"
            className="sessions-mint"
            data-testid="mint-session"
            onClick={handleMintNew}
          >
            <span className="item-left">
              <div className="item-title">+ New session</div>
              <div className="item-sub">mint a fresh encounter id</div>
            </span>
            <span className="kbd">⌘N</span>
          </button>
          <div className="divider-row" />
          {sessionsLoading && sessions.length === 0 ? (
            <div className="sessions-empty">loading…</div>
          ) : sortedSessions.length === 0 ? (
            <div className="sessions-empty">no sessions yet</div>
          ) : (
            sortedSessions.map((s) => (
              <button
                key={s.session_id}
                type="button"
                className={`sessions-row ${s.session_id === sessionId ? 'active' : ''}`}
                data-testid={`session-row-${s.session_id}`}
                onClick={() => handlePickSession(s.session_id)}
              >
                <span className="item-left">
                  <div className="row-top">
                    <span className="sid">{s.session_id}</span>
                    <span className={`status status-${s.status}`}>{s.status}</span>
                  </div>
                  <div className="row-sub">
                    <span>{s.form_type.replace(/^form\./, '').replace(/_/g, ' ')}</span>
                    <span className="dot-sep">·</span>
                    <span>{s.event_count ?? 0} events</span>
                    {s.form_sha && (
                      <>
                        <span className="dot-sep">·</span>
                        <span className="form-sha" title={s.form_sha}>sha:{s.form_sha.slice(0, 7)}</span>
                      </>
                    )}
                  </div>
                </span>
                <span className="ts">{shortDate(s.last_event_at ?? s.created_at)}</span>
              </button>
            ))
          )}
        </div>
        {pickerOpen && (
          <div className="form-picker" id="formPicker">
            <div className="form-picker-head">
              <span>Pick a form type</span>
              <button
                type="button"
                aria-label="Close form picker"
                onClick={() => setPickerOpen(false)}
              >
                ✕
              </button>
            </div>
            <div className="form-picker-body">
              {pickerLoading ? (
                <div>loading…</div>
              ) : pickerCatalog.length === 0 ? (
                <div>no forms in catalog</div>
              ) : (
                pickerCatalog.map((f) => (
                  <button
                    key={f.type}
                    type="button"
                    className="form-picker-row"
                    data-testid={`picker-${f.type}`}
                    onClick={() => handlePickForm(f.type)}
                  >
                    <div className="picker-title">{f.title}</div>
                    <div className="picker-sub">{f.type} · {f.field_count} fields</div>
                  </button>
                ))
              )}
            </div>
          </div>
        )}
      </div>

      <div className="cb-throughput">
        <div className="thr-cell">
          <span className="thr-label">audio</span>
          <Sparkline values={throughput.audio} color="#1565c0" height={20} />
        </div>
        <div className="thr-cell">
          <span className="thr-label">transcript</span>
          <Sparkline values={throughput.transcript} color="#d62828" height={20} />
        </div>
        <div className="thr-cell">
          <span className="thr-label">insight</span>
          <Sparkline values={throughput.insight} color="#1a8754" height={20} />
        </div>
        <div className="thr-cell">
          <span className="thr-label">form</span>
          <Sparkline values={throughput.form} color="#6b46c1" height={20} />
        </div>
        <div className="thr-cell">
          <span className="thr-label">mic</span>
          <div className="cb-vu">
            <div className="fill" id="vuFill" style={{ width: vuLevel + '%' }} />
          </div>
        </div>
      </div>

      <div className="cb-rec" ref={recRef}>
        <button
          className={`rec-btn ${modeClass} ${recMode ? 'active' : ''}`}
          id="recBtn"
          aria-expanded={menuOpen}
          title="Recording mode"
          onClick={handleRecClick}
        >
          <span className="dot" />
          <span className="label" id="recLabel">{recLabel}</span>
          <span className="caret">▾</span>
        </button>
        <div className={`rec-menu ${menuOpen ? 'open' : ''}`} id="recMenu">
          <button
            data-mode="stop"
            className="stop-opt"
            disabled={!recMode}
            onClick={() => handlePickMode('stop')}
          >
            <span className="item-left">
              <div className="item-title">■ Stop recording</div>
              <div className="item-sub">halt the current source</div>
            </span>
            <span className="kbd">esc</span>
          </button>
          <div className="divider-row" />
          <button data-mode="mic" onClick={() => handlePickMode('mic')}>
            <span className="item-left">
              <div className="item-title">Live microphone</div>
              <div className="item-sub">LiveKit client SDK</div>
            </span>
            <span className="kbd">⌘M</span>
          </button>
          <button data-mode="file" onClick={() => handlePickMode('file')}>
            <span className="item-left">
              <div className="item-title">File playback</div>
              <div className="item-sub">drop WAV / MP3 / OGG / FLAC</div>
            </span>
            <span className="kbd">⌘F</span>
          </button>
          <button data-mode="synthetic" onClick={() => handlePickMode('synthetic')}>
            <span className="item-left">
              <div className="item-title">Synthetic push</div>
              <div className="item-sub">fake audio over /test/push</div>
            </span>
            <span className="kbd">⌘S</span>
          </button>
        </div>
      </div>

      <div className="cb-clock">
        <div className="time" id="clockTime">{clock}</div>
        <div className="meta" id="clockMeta">
          {wsOpen ? meta.replace('uptime', 'uptime · ws open') : meta}
        </div>
      </div>
    </header>
  );
}
