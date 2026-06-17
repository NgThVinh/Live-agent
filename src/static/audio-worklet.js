// AudioWorkletProcessor that captures the mic, downsamples to 16 kHz
// mono PCM16, and posts ~100 ms chunks back to the main thread.
//
// Loaded via `audioContext.audioWorklet.addModule('/ui/audio-worklet.js')`
// then instantiated as `new AudioWorkletNode(ctx, 'mic-capture')`.
//
// Wire protocol — `port.onmessage` from the main thread:
//   { type: 'config', sampleRate: 16000, frameSamples: 1600 }
// where `frameSamples` is the worklet's internal render quantum at
// the AudioContext's native rate (typically 128 samples).
//
// Wire protocol — `port.postMessage` to the main thread:
//   { type: 'audio', pcm: ArrayBuffer (Int16), rms: number }
// `rms` is the 0..1 root-mean-square of the most recent frame so the
// main thread can drive a VU meter without re-computing.
//
// The downsampler is intentionally simple — a windowed decimate by
// the integer ratio between the context rate and 16 kHz. We're not
// aiming for audiophile quality; we want a clean 16 kHz signal for
// Deepgram. Anti-aliasing is provided by averaging the input samples
// that fall into each output bucket.

class MicCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._targetRate = 16000;
    this._frameSamples = 128;
    this._outBuf = [];      // int16 samples waiting to be flushed
    this._chunkSize = 1600; // ~100 ms at 16 kHz
    this._seq = 0;

    this.port.onmessage = (ev) => {
      const msg = ev.data || {};
      if (msg.type === 'config') {
        if (typeof msg.targetRate === 'number') this._targetRate = msg.targetRate;
        if (typeof msg.chunkSize === 'number') this._chunkSize = msg.chunkSize;
      } else if (msg.type === 'flush') {
        this._flush(true);
      } else if (msg.type === 'stop') {
        this._running = false;
      }
    };
    this._running = true;
  }

  process(inputs) {
    if (!this._running) return false;
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const channel = input[0];
    if (!channel || channel.length === 0) return true;

    // Compute RMS over the input frame for the VU meter.
    let sum = 0;
    for (let i = 0; i < channel.length; i++) {
      const v = channel[i];
      sum += v * v;
    }
    const rms = Math.sqrt(sum / channel.length);

    // Downsample: average samples in each output bucket, then convert
    // to int16. We use the ratio between the context's sampleRate and
    // the target 16 kHz to size the averaging window.
    const ratio = Math.max(1, Math.round(sampleRate / this._targetRate));
    for (let i = 0; i + ratio <= channel.length; i += ratio) {
      let acc = 0;
      for (let j = 0; j < ratio; j++) acc += channel[i + j];
      const sample = acc / ratio;
      const clipped = Math.max(-1, Math.min(1, sample));
      this._outBuf.push(clipped < 0 ? clipped * 0x8000 : clipped * 0x7fff);
    }

    this._flush(false, rms);
    return true;
  }

  _flush(force, rmsHint) {
    if (this._outBuf.length >= this._chunkSize || (force && this._outBuf.length > 0)) {
      const samples = this._outBuf.splice(0, this._chunkSize);
      const pcm = new Int16Array(samples);
      this.port.postMessage(
        { type: 'audio', pcm: pcm.buffer, rms: typeof rmsHint === 'number' ? rmsHint : 0 },
        [pcm.buffer],
      );
      this._seq++;
    } else if (force && this._outBuf.length > 0) {
      const pcm = new Int16Array(this._outBuf);
      this._outBuf = [];
      this.port.postMessage({ type: 'audio', pcm: pcm.buffer, rms: 0 }, [pcm.buffer]);
      this._seq++;
    }
  }
}

registerProcessor('mic-capture', MicCaptureProcessor);