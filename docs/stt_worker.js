/**
 * Web Worker running Moonshine Tiny ONNX (WASM) via Transformers.js for
 * cross-browser Speech-to-Text without relying on browser-vendor cloud services.
 */

import {
  env,
  pipeline,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3";

const MODEL_ID = "onnx-community/moonshine-tiny-ONNX";

env.allowLocalModels = false;
env.useBrowserCache = true;
if (env.backends && env.backends.onnx && env.backends.onnx.wasm) {
  // Single-threaded WASM works on static hosts without COOP/COEP headers.
  env.backends.onnx.wasm.numThreads = 1;
}

let transcriber = null;
let initPromise = null;
const fileProgress = new Map();

function reportAggregateProgress() {
  if (fileProgress.size === 0) return;
  let loaded = 0;
  let total = 0;
  for (const entry of fileProgress.values()) {
    loaded += entry.loaded;
    total += entry.total;
  }
  const percent =
    total > 0 ? Math.min(100, Math.round((loaded / total) * 100)) : 0;
  self.postMessage({ type: "progress", percent });
}

async function ensureTranscriber() {
  if (transcriber) {
    return transcriber;
  }
  if (initPromise) {
    return initPromise;
  }

  initPromise = pipeline("automatic-speech-recognition", MODEL_ID, {
    dtype: "q8",
    device: "wasm",
    progress_callback: (info) => {
      if (!info || !info.file) return;
      if (info.status === "progress" && typeof info.progress === "number") {
        const total = typeof info.total === "number" && info.total > 0 ? info.total : 100;
        const loaded =
          typeof info.loaded === "number"
            ? info.loaded
            : (info.progress / 100) * total;
        fileProgress.set(info.file, { loaded, total });
        reportAggregateProgress();
      } else if (info.status === "done") {
        const prev = fileProgress.get(info.file);
        const total = prev && prev.total > 0 ? prev.total : 100;
        fileProgress.set(info.file, { loaded: total, total });
        reportAggregateProgress();
      }
    },
  })
    .then((pipe) => {
      transcriber = pipe;
      return pipe;
    })
    .catch((err) => {
      initPromise = null;
      throw err;
    });

  return initPromise;
}

self.addEventListener("message", async (event) => {
  const msg = event.data;
  if (!msg || !msg.type) return;

  if (msg.type === "init") {
    try {
      await ensureTranscriber();
      self.postMessage({ type: "ready" });
    } catch (err) {
      self.postMessage({
        type: "error",
        message: err && err.message ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === "transcribe") {
    const { id, audio, isFinal } = msg;
    try {
      const pipe = await ensureTranscriber();
      const out = await pipe(audio);
      const rawText = Array.isArray(out)
        ? (out[0] && out[0].text) || ""
        : (out && out.text) || "";
      self.postMessage({
        type: "result",
        id,
        text: String(rawText).trim(),
        isFinal: Boolean(isFinal),
      });
    } catch (err) {
      self.postMessage({
        type: "error",
        id,
        message: err && err.message ? err.message : String(err),
      });
    }
  }
});
