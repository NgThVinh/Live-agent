// Utility helpers.

export const SP_COLORS = ['#d62828', '#1565c0', '#c47b00', '#6b46c1', '#1a8754', '#d97706'];

export function speakerColor(speaker: string | undefined | null): string {
  if (!speaker) return SP_COLORS[0];
  let h = 0;
  for (let i = 0; i < speaker.length; i++) {
    h = ((h << 5) - h) + speaker.charCodeAt(i);
    h |= 0;
  }
  return SP_COLORS[Math.abs(h) % SP_COLORS.length];
}

export function pad2(n: number): string {
  return n < 10 ? '0' + n : '' + n;
}

export function fmtClock(ms: number): string {
  const total = Math.floor(ms / 1000);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  return pad2(h) + ':' + pad2(m) + ':' + pad2(s);
}

export function fmtTs(t: number): string {
  const d = new Date(t);
  return pad2(d.getHours()) + ':' + pad2(d.getMinutes()) + ':' + pad2(d.getSeconds()) + '.' +
    String(d.getMilliseconds()).padStart(3, '0');
}

export function fmtAge(seconds: number | null | undefined): string {
  if (seconds == null) return 'no traffic';
  if (seconds < 1) return 'just now';
  if (seconds < 60) return seconds.toFixed(1) + 's ago';
  if (seconds < 3600) return Math.floor(seconds / 60) + 'm ago';
  return Math.floor(seconds / 3600) + 'h ago';
}

export function fmtTime(s: number): string {
  s = Math.max(0, Math.floor(s));
  const m = Math.floor(s / 60);
  const ss = String(s % 60).padStart(2, '0');
  return m + ':' + ss;
}

export function shortId(): string {
  return Math.random().toString(36).slice(2, 10);
}

export function hexToRgba(hex: string, alpha: number): string {
  const h = hex.replace('#', '');
  if (h.length !== 6) return hex;
  const r = parseInt(h.substr(0, 2), 16);
  const g = parseInt(h.substr(2, 2), 16);
  const b = parseInt(h.substr(4, 2), 16);
  return 'rgba(' + r + ',' + g + ',' + b + ',' + alpha + ')';
}

export function hexToCanvasAlpha(hex: string, alpha: number): string {
  return hexToRgba(hex, alpha);
}

export function syntaxHighlight(json: string): string {
  const escaped = json
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
  return escaped.replace(
    /("(\\u[a-zA-Z0-9]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?)/g,
    (match) => {
      let cls = 'json-num';
      if (/^"/.test(match)) {
        cls = /:$/.test(match) ? 'json-key' : 'json-str';
      } else if (/true|false/.test(match)) {
        cls = 'json-bool';
      } else if (/null/.test(match)) {
        cls = 'json-null';
      }
      return '<span class="' + cls + '">' + match + '</span>';
    }
  );
}

export function esc(s: any): string {
  return String(s == null ? '' : s).replace(/[&<>]/g, c =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c] as string));
}
