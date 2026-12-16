/**
 * Client-side 16 kHz audio capture, adaptive VAD, and Moonshine ONNX Web Worker
 * controller so Speech-to-Text works across Edge, Chrome, Firefox, and Safari.
 */

export const TARGET_SAMPLE_RATE = 16000;
export const PRE_ROLL_SAMPLES = 5600;
export const MIN_SPEECH_SAMPLES = 6400;
export const MAX_UTTERANCE_SAMPLES = 64000;
export const SILENCE_FLUSH_MS = 550;
export const LIVE_DECODE_INTERVAL_MS = 650;

const WORKLET_PROCESSOR_CODE = `
class PcmCaptureProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (input && input[0] && input[0].length > 0) {
      const copy = new Float32Array(input[0]);
      this.port.postMessage(copy, [copy.buffer]);
    }
    return true;
  }
}
registerProcessor("stm-pcm-capture", PcmCaptureProcessor);
`;

export function resampleTo16k(samples, inputSampleRate) {
  const src = samples instanceof Float32Array ? samples : new Float32Array(samples);
  if (!inputSampleRate || inputSampleRate === TARGET_SAMPLE_RATE || src.length === 0) {
    return src;
  }

  const ratio = inputSampleRate / TARGET_SAMPLE_RATE;
  const outLen = Math.max(1, Math.round(src.length / ratio));
  const out = new Float32Array(outLen);
  const lastIdx = src.length - 1;

  for (let i = 0; i < outLen; i += 1) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = src[idx <= lastIdx ? idx : lastIdx];
    const b = src[idx + 1 <= lastIdx ? idx + 1 : lastIdx];
    out[i] = a + (b - a) * frac;
  }

  return out;
}

function concatFloat32(chunks, totalLength) {
  const out = new Float32Array(totalLength);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.length;
  }
  return out;
}

function sanitizeTranscript(raw) {
  const stripped = String(raw || "")
    .replace(/\[[^\]]*\]|\([^)]*\)/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  return stripped;
}

export class UniversalBrowserStt {
  constructor({ onStatus, onProgress, onTranscript, onLevel, onError } = {}) {
    this._onStatus = onStatus || (() => {});
    this._onProgress = onProgress || (() => {});
    this._onTranscript = onTranscript || (() => {});
    this._onLevel = onLevel || (() => {});
    this._onError = onError || (() => {});

    this._worker = null;
    this._ready = false;
    this._initPromise = null;
    this._initResolve = null;
    this._initReject = null;

    this._active = false;
    this._audioCtx = null;
    this._sourceNode = null;
    this._captureNode = null;
    this._muteNode = null;

    this._workerBusy = false;
    this._jobSeq = 0;
    this._pendingFinalAudio = null;

    this._resetVadState();
  }

  _resetVadState() {
    this._preRoll = [];
    this._preRollLen = 0;
    this._speechChunks = [];
    this._speechLen = 0;
    this._inSpeech = false;
    this._noiseFloor = 0.006;
    this._lastVoiceAt = 0;
    this._lastLiveDecodeAt = 0;
  }

  _ensureWorker() {
    if (this._worker) {
      return this._worker;
    }

    const worker = new Worker(new URL("./stt_worker.js", import.meta.url), {
      type: "module",
    });

    worker.addEventListener("message", (event) => {
      const msg = event.data;
      if (!msg || !msg.type) return;

      if (msg.type === "progress") {
        this._onProgress(msg.percent);
        return;
      }

      if (msg.type === "ready") {
        this._ready = true;
        if (this._initResolve) {
          const resolve = this._initResolve;
          this._initResolve = null;
          this._initReject = null;
          resolve();
        }
        return;
      }

      if (msg.type === "result") {
        this._workerBusy = false;
        const clean = sanitizeTranscript(msg.text);
        if (this._active && clean) {
          this._onTranscript(clean, Boolean(msg.isFinal));
        }
        this._flushPendingFinal();
        return;
      }

      if (msg.type === "error") {
        this._workerBusy = false;
        if (this._initReject && typeof msg.id === "undefined") {
          const reject = this._initReject;
          this._initResolve = null;
          this._initReject = null;
          this._initPromise = null;
          reject(new Error(msg.message || "Gagal memuat model STT."));
          return;
        }
        this._onError(new Error(msg.message || "Gagal memproses audio STT."));
        this._flushPendingFinal();
      }
    });

    worker.addEventListener("error", (event) => {
      this._workerBusy = false;
      const err = new Error(event.message || "Worker STT mengalami error.");
      if (this._initReject) {
        const reject = this._initReject;
        this._initResolve = null;
        this._initReject = null;
        this._initPromise = null;
        reject(err);
      } else {
        this._onError(err);
      }
    });

    this._worker = worker;
    return worker;
  }

  preload() {
    if (this._ready) {
      return Promise.resolve();
    }
    if (this._initPromise) {
      return this._initPromise;
    }

    const worker = this._ensureWorker();
    this._onStatus("Memuat model Moonshine AI di browser (unduhan pertama ~27 MB, tersimpan otomatis)...");

    this._initPromise = new Promise((resolve, reject) => {
      this._initResolve = resolve;
      this._initReject = reject;
      worker.postMessage({ type: "init" });
    });

    return this._initPromise;
  }

  _dispatchDecode(audio16k, isFinal) {
    if (!this._active || !this._worker || audio16k.length < MIN_SPEECH_SAMPLES) {
      return;
    }

    if (this._workerBusy) {
      if (isFinal) {
        this._pendingFinalAudio = audio16k;
      }
      return;
    }

    this._workerBusy = true;
    const id = ++this._jobSeq;
    const copy = new Float32Array(audio16k);
    this._worker.postMessage(
      { type: "transcribe", id, audio: copy, isFinal },
      [copy.buffer]
    );
  }

  _flushPendingFinal() {
    if (!this._active || this._workerBusy || !this._pendingFinalAudio) {
      return;
    }
    const audio = this._pendingFinalAudio;
    this._pendingFinalAudio = null;
    this._dispatchDecode(audio, true);
  }

  _pushPreRoll(samples16k) {
    this._preRoll.push(samples16k);
    this._preRollLen += samples16k.length;
    while (this._preRollLen > PRE_ROLL_SAMPLES && this._preRoll.length > 1) {
      const removed = this._preRoll.shift();
      this._preRollLen -= removed.length;
    }
  }

  _handlePcmChunk(samples, sampleRate) {
    if (!this._active || !samples || samples.length === 0) {
      return;
    }

    const samples16k = resampleTo16k(samples, sampleRate);
    let sumSq = 0;
    for (let i = 0; i < samples16k.length; i += 1) {
      const v = samples16k[i];
      sumSq += v * v;
    }
    const rms = Math.sqrt(sumSq / samples16k.length);
    const pct = Math.min(100, Math.round(rms * 280));
    this._onLevel(pct);

    const now = performance.now();
    const speechThreshold = Math.max(0.014, this._noiseFloor * 2.6);
    const hasSpeech = rms > speechThreshold;

    if (hasSpeech) {
      this._lastVoiceAt = now;
      if (!this._inSpeech) {
        this._inSpeech = true;
        this._speechChunks = [...this._preRoll, samples16k];
        this._speechLen = this._preRollLen + samples16k.length;
        this._preRoll = [];
        this._preRollLen = 0;
        this._lastLiveDecodeAt = 0;
      } else {
        this._speechChunks.push(samples16k);
        this._speechLen += samples16k.length;
      }

      if (this._speechLen >= MAX_UTTERANCE_SAMPLES) {
        const audio = concatFloat32(this._speechChunks, this._speechLen);
        this._speechChunks = [];
        this._speechLen = 0;
        this._inSpeech = false;
        this._dispatchDecode(audio, true);
        return;
      }

      if (
        this._speechLen >= MIN_SPEECH_SAMPLES &&
        !this._workerBusy &&
        now - this._lastLiveDecodeAt >= LIVE_DECODE_INTERVAL_MS
      ) {
        this._lastLiveDecodeAt = now;
        const audio = concatFloat32(this._speechChunks, this._speechLen);
        this._dispatchDecode(audio, false);
      }
      return;
    }

    this._noiseFloor = this._noiseFloor * 0.96 + rms * 0.04;

    if (this._inSpeech) {
      this._speechChunks.push(samples16k);
      this._speechLen += samples16k.length;
      if (now - this._lastVoiceAt >= SILENCE_FLUSH_MS) {
        const audio = concatFloat32(this._speechChunks, this._speechLen);
        this._speechChunks = [];
        this._speechLen = 0;
        this._inSpeech = false;
        this._dispatchDecode(audio, true);
      }
    } else {
      this._pushPreRoll(samples16k);
    }
  }

  async start(mediaStream) {
    if (!mediaStream || mediaStream.getAudioTracks().length === 0) {
      throw new Error("Stream mikrofon tidak memiliki track audio.");
    }

    this.stop();
    await this.preload();

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) {
      throw new Error("Browser tidak mendukung Web Audio API.");
    }

    const ctx = new AudioCtx();
    if (ctx.state === "suspended" && typeof ctx.resume === "function") {
      await ctx.resume();
    }

    const source = ctx.createMediaStreamSource(mediaStream);
    const mute = ctx.createGain();
    mute.gain.value = 0;

    let captureNode = null;
    if (ctx.audioWorklet && typeof AudioWorkletNode !== "undefined") {
      const blob = new Blob([WORKLET_PROCESSOR_CODE], {
        type: "application/javascript",
      });
      const blobUrl = URL.createObjectURL(blob);
      try {
        await ctx.audioWorklet.addModule(blobUrl);
        const workletNode = new AudioWorkletNode(ctx, "stm-pcm-capture");
        workletNode.port.onmessage = (event) => {
          this._handlePcmChunk(event.data, ctx.sampleRate);
        };
        captureNode = workletNode;
      } catch {
        captureNode = null;
      } finally {
        URL.revokeObjectURL(blobUrl);
      }
    }

    if (!captureNode) {
      const scriptNode = ctx.createScriptProcessor(4096, 1, 1);
      scriptNode.onaudioprocess = (event) => {
        const input = event.inputBuffer.getChannelData(0);
        this._handlePcmChunk(new Float32Array(input), ctx.sampleRate);
      };
      captureNode = scriptNode;
    }

    source.connect(captureNode);
    captureNode.connect(mute);
    mute.connect(ctx.destination);

    this._audioCtx = ctx;
    this._sourceNode = source;
    this._captureNode = captureNode;
    this._muteNode = mute;
    this._resetVadState();
    this._pendingFinalAudio = null;
    this._active = true;
  }

  stop() {
    this._active = false;
    this._pendingFinalAudio = null;
    this._resetVadState();

    if (this._captureNode) {
      try {
        if (this._captureNode.port) {
          this._captureNode.port.onmessage = null;
        }
        this._captureNode.onaudioprocess = null;
        this._captureNode.disconnect();
      } catch {
        // Ignore disconnect errors.
      }
      this._captureNode = null;
    }

    if (this._sourceNode) {
      try {
        this._sourceNode.disconnect();
      } catch {
        // Ignore disconnect errors.
      }
      this._sourceNode = null;
    }

    if (this._muteNode) {
      try {
        this._muteNode.disconnect();
      } catch {
        // Ignore disconnect errors.
      }
      this._muteNode = null;
    }

    if (this._audioCtx) {
      const ctx = this._audioCtx;
      this._audioCtx = null;
      if (typeof ctx.close === "function" && ctx.state !== "closed") {
        ctx.close().catch(() => {
          // Ignore close errors.
        });
      }
    }
  }

  dispose() {
    this.stop();
    if (this._worker) {
      this._worker.terminate();
      this._worker = null;
    }
    this._ready = false;
    this._initPromise = null;
  }
}
