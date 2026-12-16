/**
 * Main UI controller for STM Penyihir static JS app (Vercel / GitHub Pages).
 */

import { BrowserHandDetector, OUTPUT_HEIGHT, OUTPUT_WIDTH } from "./hand_gesture.js";
import { CameraVfxOverlay } from "./vfx_overlay.js";
import { UniversalBrowserStt } from "./stt_engine.js";
import {
  GESTURE_GRACE_MS,
  GESTURE_META,
  SPELLS,
  collectSpellMatches,
} from "./spells.js";

const cameraBtn = document.getElementById("camera-toggle-btn");
const micBtn = document.getElementById("mic-toggle-btn");
const sttEngineSelectEl = document.getElementById("stt-engine-select");
const micSelectEl = document.getElementById("mic-select");
const micRefreshBtn = document.getElementById("mic-refresh-btn");
const micLevelLabelEl = document.getElementById("mic-level-label");
const micLevelFillEl = document.getElementById("mic-level-fill");
const resetBtn = document.getElementById("reset-btn");
const testFireballBtn = document.getElementById("test-fireball-btn");
const testThunderBtn = document.getElementById("test-thunderbolt-btn");
const testWindBtn = document.getElementById("test-wind-btn");

const videoEl = document.getElementById("webcam-video");
const canvasEl = document.getElementById("camera-canvas");
const cameraOverlay = document.getElementById("camera-overlay-state");
const cameraOverlayText = document.getElementById("camera-overlay-text");
const gestureStatusEl = document.getElementById("gesture-status");
const micStatusEl = document.getElementById("mic-status");
const transcriptEl = document.getElementById("transcript-output");
const historyListEl = document.getElementById("history-list");

const arenaEl = document.getElementById("spell-arena");
const arenaFxEl = document.getElementById("spell-fx-layer");
const arenaTitleEl = document.getElementById("arena-title");
const arenaSubtitleEl = document.getElementById("arena-subtitle");
const countEls = {
  fireball: document.getElementById("count-fireball"),
  thunderbolt: document.getElementById("count-thunderbolt"),
  wind_cutter: document.getElementById("count-wind_cutter"),
};

const detector = new BrowserHandDetector();
const vfxOverlay = new CameraVfxOverlay();

let mediaStream = null;
let cameraActive = false;
let rafId = 0;

const MIC_STORAGE_KEY = "stm_penyihir_mic_device_id";
const STT_ENGINE_STORAGE_KEY = "stm_penyihir_stt_engine";

function readSavedMicId() {
  try {
    return localStorage.getItem(MIC_STORAGE_KEY) || "";
  } catch {
    return "";
  }
}

function saveMicId(deviceId) {
  try {
    if (deviceId) {
      localStorage.setItem(MIC_STORAGE_KEY, deviceId);
    } else {
      localStorage.removeItem(MIC_STORAGE_KEY);
    }
  } catch {
    // Ignore storage errors in restricted contexts.
  }
}

function readSavedSttEngine() {
  try {
    const val = localStorage.getItem(STT_ENGINE_STORAGE_KEY);
    return val === "webspeech" ? "webspeech" : "universal";
  } catch {
    return "universal";
  }
}

function saveSttEngine(mode) {
  try {
    localStorage.setItem(STT_ENGINE_STORAGE_KEY, mode === "webspeech" ? "webspeech" : "universal");
  } catch {
    // Ignore storage errors in restricted contexts.
  }
}

let recognition = null;
let micActive = false;
let micIntentionalStop = false;
let seenUtteranceTriggers = 0;
let selectedMicId = readSavedMicId();
let selectedSttEngine = readSavedSttEngine();
let micStream = null;
let recognitionTrack = null;
let micAudioCtx = null;
let micAnalyser = null;
let micMeterRafId = 0;
let usedSelectedTrack = false;

if (sttEngineSelectEl) {
  sttEngineSelectEl.value = selectedSttEngine;
}

const gestureState = {
  spell: null,
  updatedAt: 0,
  lastValidSpell: null,
  lastValidAt: 0,
};

const sessionState = {
  castCount: 0,
  spellCounts: { fireball: 0, thunderbolt: 0, wind_cutter: 0 },
  history: [],
};

function getActiveGestureSpell() {
  const now = performance.now();
  if (gestureState.spell && now - gestureState.updatedAt <= GESTURE_GRACE_MS) {
    return gestureState.spell;
  }
  if (
    gestureState.lastValidSpell &&
    now - gestureState.lastValidAt <= GESTURE_GRACE_MS
  ) {
    return gestureState.lastValidSpell;
  }
  return null;
}

function renderCounters() {
  for (const [spellId, el] of Object.entries(countEls)) {
    if (el) {
      el.textContent = String(sessionState.spellCounts[spellId] || 0);
    }
  }
}

function renderHistory() {
  historyListEl.innerHTML = "";
  if (sessionState.history.length === 0) {
    const emptyLi = document.createElement("li");
    emptyLi.className = "history-empty";
    emptyLi.textContent = "Belum ada ucapan atau mantra yang tercatat.";
    historyListEl.appendChild(emptyLi);
    return;
  }

  const recent = sessionState.history.slice(-8).reverse();
  for (const entry of recent) {
    const li = document.createElement("li");
    li.className = "history-item";

    const badge = document.createElement("span");
    badge.className = "history-tag";
    badge.dataset.status = entry.status;
    if (entry.status === "cast" && entry.spellId && SPELLS[entry.spellId]) {
      badge.textContent = SPELLS[entry.spellId].title;
    } else if (entry.status === "mismatch" && entry.spellId && SPELLS[entry.spellId]) {
      badge.textContent = `${SPELLS[entry.spellId].title} (gestur belum cocok)`;
    } else {
      badge.textContent = "Ucapan";
    }

    const txt = document.createElement("span");
    txt.textContent = entry.text;

    li.appendChild(badge);
    li.appendChild(txt);
    historyListEl.appendChild(li);
  }
}

function renderSpellFx(spellId, triggerWord, spokenText) {
  const meta = SPELLS[spellId] || SPELLS.fireball;
  arenaEl.dataset.state = "active";
  arenaEl.dataset.spell = spellId;
  arenaTitleEl.textContent = `${meta.title} (#${sessionState.castCount})`;
  arenaSubtitleEl.textContent = triggerWord
    ? `Pemicu: ${triggerWord.toUpperCase()} | Ucapan: "${spokenText}"`
    : meta.castFallback;

  let fxMarkup = "";
  if (spellId === "thunderbolt") {
    fxMarkup = `
      <div class="fx-flash" style="background: radial-gradient(circle at 80% 46%, rgba(56, 189, 248, 0.55), transparent 62%);"></div>
      <div class="fx-shockwave" style="color: #67e8f9;"></div>
      <div class="fx-bolt">
        <svg viewBox="0 0 520 120" width="100%" height="96" preserveAspectRatio="none">
          <polyline points="0,60 72,38 122,78 196,24 256,70 330,20 390,76 456,42 520,60" fill="none" stroke="#38bdf8" stroke-width="10" stroke-linecap="round" stroke-linejoin="round" opacity="0.65" />
          <polyline points="0,60 72,38 122,78 196,24 256,70 330,20 390,76 456,42 520,60" fill="none" stroke="#fef08a" stroke-width="4" stroke-linecap="round" stroke-linejoin="round" />
        </svg>
      </div>
    `;
  } else if (spellId === "wind_cutter") {
    fxMarkup = `
      <div class="fx-flash" style="background: radial-gradient(circle at 80% 46%, rgba(52, 211, 153, 0.5), transparent 62%);"></div>
      <div class="fx-shockwave" style="color: #6ee7b7;"></div>
      <div class="fx-projectile">
        <svg viewBox="0 0 120 120" width="96" height="72">
          <path d="M24,14 C78,12 108,42 104,64 C100,90 70,108 24,104 C56,92 74,76 74,60 C74,42 56,26 24,14 Z" fill="#6ee7b7" />
        </svg>
      </div>
    `;
  } else {
    fxMarkup = `
      <div class="fx-flash" style="background: radial-gradient(circle at 80% 46%, rgba(255, 145, 0, 0.55), transparent 62%);"></div>
      <div class="fx-shockwave" style="color: #ffb74d;"></div>
      <div class="fx-projectile">
        <svg viewBox="0 0 180 100" width="136" height="72">
          <path d="M8,50 C38,24 85,14 128,22 C145,26 158,36 160,50 C158,64 145,74 128,78 C85,86 38,76 8,50 Z" fill="#ff6d00" opacity="0.88" />
          <circle cx="128" cy="50" r="28" fill="#ffb74d" />
          <circle cx="134" cy="50" r="14" fill="#fffde7" />
        </svg>
      </div>
    `;
  }

  // Replace node cleanly to guarantee CSS animations replay on every cast.
  arenaFxEl.innerHTML = "";
  const wrap = document.createElement("div");
  wrap.className = "fx-instance";
  wrap.innerHTML = fxMarkup;
  arenaFxEl.appendChild(wrap);
}

function castSpell(spellId, triggerWord, spokenText) {
  sessionState.castCount += 1;
  sessionState.spellCounts[spellId] = (sessionState.spellCounts[spellId] || 0) + 1;
  sessionState.history.push({ text: spokenText, spellId, status: "cast" });
  renderCounters();
  renderHistory();
  renderSpellFx(spellId, triggerWord, spokenText);
  vfxOverlay.trigger(spellId);
}

function setCameraOverlay(visible, message, isError = false) {
  cameraOverlay.dataset.visible = visible ? "true" : "false";
  cameraOverlay.dataset.error = isError ? "true" : "false";
  cameraOverlayText.textContent = message;
}

function clearCanvasIdle() {
  const ctx = canvasEl.getContext("2d");
  ctx.fillStyle = "#090c12";
  ctx.fillRect(0, 0, OUTPUT_WIDTH, OUTPUT_HEIGHT);
}

function videoLoop() {
  if (!cameraActive) return;
  if (videoEl.readyState >= 2) {
    const res = detector.processVideoFrame(videoEl, canvasEl, () =>
      vfxOverlay.draw(canvasEl)
    );
    const now = performance.now();
    gestureState.spell = res.spellId;
    gestureState.updatedAt = now;
    if (res.spellId) {
      gestureState.lastValidSpell = res.spellId;
      gestureState.lastValidAt = now;
      gestureStatusEl.dataset.tone = "ready";
    } else {
      gestureStatusEl.dataset.tone = "idle";
    }
    gestureStatusEl.textContent = res.statusText;
  }
  rafId = requestAnimationFrame(videoLoop);
}

async function startCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setCameraOverlay(true, "Browser ini tidak mendukung akses kamera getUserMedia.", true);
    gestureStatusEl.dataset.tone = "error";
    gestureStatusEl.textContent = "Kamera tidak didukung di browser ini.";
    return;
  }

  cameraBtn.disabled = true;
  cameraBtn.textContent = "Memuat MediaPipe...";
  setCameraOverlay(true, "Meminta izin kamera dan memuat model MediaPipe HandLandmarker...");
  gestureStatusEl.dataset.tone = "idle";
  gestureStatusEl.textContent = "Memuat model MediaPipe...";

  try {
    const [stream] = await Promise.all([
      navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: OUTPUT_WIDTH },
          height: { ideal: OUTPUT_HEIGHT },
          frameRate: { ideal: 30 },
          facingMode: "user",
        },
        audio: false,
      }),
      detector.init(),
    ]);

    mediaStream = stream;
    videoEl.srcObject = stream;
    await videoEl.play();

    detector.resetTracking();
    cameraActive = true;
    setCameraOverlay(false, "");
    cameraBtn.textContent = "Matikan Kamera";
    cameraBtn.disabled = false;
    rafId = requestAnimationFrame(videoLoop);
  } catch (err) {
    stopCamera();
    const detail = err && err.message ? err.message : String(err);
    setCameraOverlay(true, `Gagal membuka kamera: ${detail}`, true);
    gestureStatusEl.dataset.tone = "error";
    gestureStatusEl.textContent = `Gagal mengaktifkan kamera: ${detail}`;
    cameraBtn.disabled = false;
  }
}

function stopCamera() {
  cameraActive = false;
  if (rafId) {
    cancelAnimationFrame(rafId);
    rafId = 0;
  }
  if (mediaStream) {
    for (const track of mediaStream.getTracks()) {
      track.stop();
    }
    mediaStream = null;
  }
  videoEl.srcObject = null;
  detector.resetTracking();
  vfxOverlay.stop();
  clearCanvasIdle();
  cameraBtn.textContent = "Aktifkan Kamera";
  setCameraOverlay(true, 'Kamera nonaktif. Klik "Aktifkan Kamera" untuk mulai melacak 1 tangan.');
  gestureStatusEl.dataset.tone = "idle";
  gestureStatusEl.textContent = "Status gestur: kamera dimatikan.";
}

function handleRecognizedText(text, isFinal) {
  const clean = String(text || "").trim();
  if (!clean) return;

  transcriptEl.value = isFinal ? clean : `[Live] ${clean}`;
  const activeGesture = getActiveGestureSpell();
  const matches = collectSpellMatches(clean, activeGesture);

  if (matches.length > seenUtteranceTriggers) {
    const newMatches = matches.slice(seenUtteranceTriggers);
    seenUtteranceTriggers = matches.length;

    const matchedCast = [...newMatches]
      .reverse()
      .find((m) => m.spellId === activeGesture);

    if (matchedCast) {
      castSpell(matchedCast.spellId, matchedCast.word, clean);
      micStatusEl.dataset.tone = "ready";
      micStatusEl.textContent = `Mantra ${SPELLS[matchedCast.spellId].title} dirapalkan (${matchedCast.word}).`;
    } else {
      const last = newMatches[newMatches.length - 1];
      const meta = SPELLS[last.spellId];
      const detectedLabel =
        activeGesture && GESTURE_META[activeGesture]
          ? GESTURE_META[activeGesture].label
          : "Belum ada gestur mantra";
      micStatusEl.dataset.tone = "idle";
      micStatusEl.textContent = `Mantra ${meta.title} terdengar ("${clean}"), butuh ${meta.gestureHint}. Terdeteksi: ${detectedLabel}.`;
      if (isFinal) {
        sessionState.history.push({ text: clean, spellId: last.spellId, status: "mismatch" });
        renderHistory();
      }
    }
  } else if (isFinal) {
    sessionState.history.push({ text: clean, spellId: null, status: "speech" });
    renderHistory();
  }

  if (isFinal) {
    seenUtteranceTriggers = 0;
  }
}

function getSelectedMicLabel() {
  if (!micSelectEl || micSelectEl.selectedIndex < 0) {
    return "Default Browser / Sistem";
  }
  const opt = micSelectEl.options[micSelectEl.selectedIndex];
  return opt ? opt.textContent : "Default Browser / Sistem";
}

function updateMicLevelUi(pct) {
  if (micLevelFillEl) {
    micLevelFillEl.style.width = `${pct}%`;
  }
  if (micLevelLabelEl) {
    micLevelLabelEl.textContent = `${pct}%`;
  }
}

function resetMicMeterUi() {
  updateMicLevelUi(0);
}

function stopAnalyserOnly() {
  if (micMeterRafId) {
    cancelAnimationFrame(micMeterRafId);
    micMeterRafId = 0;
  }
  micAnalyser = null;
  if (micAudioCtx) {
    const ctx = micAudioCtx;
    micAudioCtx = null;
    if (typeof ctx.close === "function" && ctx.state !== "closed") {
      ctx.close().catch(() => {
        // Ignore close errors.
      });
    }
  }
}

function stopMicMonitor() {
  stopAnalyserOnly();
  resetMicMeterUi();

  if (recognitionTrack) {
    try {
      recognitionTrack.stop();
    } catch {
      // Ignore already stopped track.
    }
    recognitionTrack = null;
  }

  if (micStream) {
    for (const track of micStream.getTracks()) {
      track.stop();
    }
    micStream = null;
  }
}

const universalStt = new UniversalBrowserStt({
  onStatus: (msg) => {
    if (!micActive && !micIntentionalStop) {
      micStatusEl.dataset.tone = "idle";
      micStatusEl.textContent = msg;
    }
  },
  onProgress: (percent) => {
    if (!micActive && !micIntentionalStop) {
      micStatusEl.dataset.tone = "idle";
      micStatusEl.textContent = `Mengunduh model Moonshine AI (${percent}%) — hanya sekali di browser ini...`;
    }
  },
  onTranscript: (text, isFinal) => {
    if (micActive) {
      handleRecognizedText(text, isFinal);
    }
  },
  onLevel: (pct) => {
    updateMicLevelUi(pct);
  },
  onError: (err) => {
    if (micActive) {
      micStatusEl.dataset.tone = "error";
      micStatusEl.textContent = `STT error: ${err && err.message ? err.message : err}`;
    }
  },
});

function startMicMeter(stream) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx || !stream || stream.getAudioTracks().length === 0) {
    return;
  }

  const ctx = new AudioCtx();
  micAudioCtx = ctx;
  if (ctx.state === "suspended" && typeof ctx.resume === "function") {
    ctx.resume().catch(() => {
      // Ignore resume errors.
    });
  }

  const source = ctx.createMediaStreamSource(stream);
  const analyser = ctx.createAnalyser();
  analyser.fftSize = 256;
  analyser.smoothingTimeConstant = 0.6;
  source.connect(analyser);
  micAnalyser = analyser;

  const data = new Uint8Array(analyser.fftSize);
  const updateMeter = () => {
    if (!micAnalyser || micAudioCtx !== ctx) {
      return;
    }
    micAnalyser.getByteTimeDomainData(data);
    let sumSq = 0;
    for (let i = 0; i < data.length; i += 1) {
      const sample = (data[i] - 128) / 128;
      sumSq += sample * sample;
    }
    const rms = Math.sqrt(sumSq / data.length);
    const pct = Math.min(100, Math.round(rms * 280));
    updateMicLevelUi(pct);
    micMeterRafId = requestAnimationFrame(updateMeter);
  };
  micMeterRafId = requestAnimationFrame(updateMeter);
}

async function refreshMicrophoneList(requestPermission = false) {
  if (!micSelectEl || !navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
    return [];
  }

  if (requestPermission && !micStream && navigator.mediaDevices.getUserMedia) {
    const tempStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    for (const track of tempStream.getTracks()) {
      track.stop();
    }
  }

  const devices = await navigator.mediaDevices.enumerateDevices();
  const audioInputs = devices.filter((device) => device.kind === "audioinput");

  const defaultEntry = audioInputs.find((d) => d.deviceId === "default");
  const defaultLabel =
    defaultEntry && defaultEntry.label
      ? `Default (${defaultEntry.label})`
      : "Default Browser / Sistem";

  micSelectEl.innerHTML = "";
  const defaultOpt = document.createElement("option");
  defaultOpt.value = "";
  defaultOpt.textContent = defaultLabel;
  micSelectEl.appendChild(defaultOpt);

  let idx = 1;
  let hasSavedOption = selectedMicId === "";
  for (const device of audioInputs) {
    if (!device.deviceId || device.deviceId === "default") {
      continue;
    }
    const opt = document.createElement("option");
    opt.value = device.deviceId;
    opt.textContent = device.label || `Mikrofon ${idx}`;
    micSelectEl.appendChild(opt);
    if (device.deviceId === selectedMicId) {
      hasSavedOption = true;
    }
    idx += 1;
  }

  if (hasSavedOption) {
    micSelectEl.value = selectedMicId;
  } else {
    selectedMicId = "";
    saveMicId("");
    micSelectEl.value = "";
  }

  return audioInputs;
}

async function openSelectedMicStream(deviceId, { withMeter = true } = {}) {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw new Error("Browser tidak mendukung akses mikrofon getUserMedia.");
  }

  stopMicMonitor();

  const buildConstraints = (targetId) => ({
    audio: targetId
      ? {
          deviceId: { exact: targetId },
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        }
      : {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
  });

  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia(buildConstraints(deviceId));
  } catch (err) {
    const isDeviceError =
      deviceId &&
      err &&
      (err.name === "OverconstrainedError" || err.name === "NotFoundError");
    if (!isDeviceError) {
      throw err;
    }
    selectedMicId = "";
    saveMicId("");
    if (micSelectEl) {
      micSelectEl.value = "";
    }
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  }

  micStream = stream;
  if (withMeter) {
    startMicMeter(stream);
  }
  return stream;
}

function clearWebSpeechInstance() {
  if (!recognition) {
    return;
  }
  const prevRec = recognition;
  recognition = null;
  prevRec.onstart = null;
  prevRec.onresult = null;
  prevRec.onerror = null;
  prevRec.onend = null;
  try {
    prevRec.stop();
  } catch {
    // Ignore already stopped state.
  }
}

async function startMic() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  let activeMode = selectedSttEngine;
  let fallbackNotice = "";

  if (activeMode === "webspeech" && !SpeechRec) {
    activeMode = "universal";
    selectedSttEngine = "universal";
    saveSttEngine("universal");
    if (sttEngineSelectEl) {
      sttEngineSelectEl.value = "universal";
    }
    fallbackNotice = "Web Speech API tidak tersedia di browser ini; otomatis beralih ke Universal Moonshine AI. ";
  }

  micBtn.disabled = true;
  micBtn.textContent = "Menghubungkan...";
  micIntentionalStop = false;
  seenUtteranceTriggers = 0;

  try {
    await openSelectedMicStream(selectedMicId, {
      withMeter: activeMode === "webspeech",
    });
    await refreshMicrophoneList(false);
  } catch (err) {
    stopMicMonitor();
    micBtn.disabled = false;
    micBtn.textContent = "Mulai Mikrofon";
    micStatusEl.dataset.tone = "error";
    const detail = err && err.message ? err.message : String(err);
    micStatusEl.textContent = `Gagal mengakses mikrofon: ${detail}. Pastikan izin mikrofon diizinkan atau klik Refresh.`;
    return;
  }

  const startUniversalMode = async (prefixNotice = "") => {
    clearWebSpeechInstance();
    stopAnalyserOnly();
    if (recognitionTrack) {
      try {
        recognitionTrack.stop();
      } catch {
        // Ignore cleanup failure.
      }
      recognitionTrack = null;
    }
    await universalStt.start(micStream);
    if (micIntentionalStop) {
      universalStt.stop();
      return;
    }
    micActive = true;
    micBtn.disabled = false;
    micBtn.textContent = "Hentikan Mikrofon";
    micStatusEl.dataset.tone = "ready";
    micStatusEl.textContent = `${prefixNotice}Mikrofon aktif (${getSelectedMicLabel()} • Moonshine AI). Ucapkan fire, thunder, atau wind sambil membentuk gestur.`;
  };

  if (activeMode === "universal") {
    try {
      await startUniversalMode(fallbackNotice);
    } catch (err) {
      stopMic();
      micStatusEl.dataset.tone = "error";
      micStatusEl.textContent = `Gagal memuat model STT: ${err && err.message ? err.message : err}`;
    }
    return;
  }

  const rec = new SpeechRec();
  recognition = rec;
  rec.lang = "en-US";
  rec.continuous = true;
  rec.interimResults = true;

  const startRecognitionWithSelectedTrack = async () => {
    if (recognition !== rec || micIntentionalStop) {
      return;
    }

    if (recognitionTrack) {
      try {
        recognitionTrack.stop();
      } catch {
        // Ignore already stopped track.
      }
      recognitionTrack = null;
    }

    let baseTrack = micStream ? micStream.getAudioTracks()[0] : null;
    if (!baseTrack || baseTrack.readyState === "ended") {
      try {
        await openSelectedMicStream(selectedMicId, { withMeter: true });
        baseTrack = micStream ? micStream.getAudioTracks()[0] : null;
      } catch {
        baseTrack = null;
      }
    }

    if (selectedMicId && baseTrack && baseTrack.readyState === "live") {
      try {
        recognitionTrack = baseTrack.clone();
        usedSelectedTrack = true;
        rec.start(recognitionTrack);
        return;
      } catch {
        if (recognitionTrack) {
          try {
            recognitionTrack.stop();
          } catch {
            // Ignore cleanup failure.
          }
          recognitionTrack = null;
        }
        usedSelectedTrack = false;
      }
    } else {
      usedSelectedTrack = !selectedMicId;
    }

    rec.start();
  };

  rec.onstart = () => {
    if (recognition !== rec) return;
    micActive = true;
    micBtn.disabled = false;
    micBtn.textContent = "Hentikan Mikrofon";
    micStatusEl.dataset.tone = "ready";
    const micLabel = getSelectedMicLabel();
    if (selectedMicId && !usedSelectedTrack) {
      micStatusEl.textContent = `Mikrofon aktif (level meter: ${micLabel}). Browser ini memakai mic default sistem untuk Web Speech API — atur mic default di ikon kamera/mic address bar jika perlu.`;
    } else {
      micStatusEl.textContent = `Mikrofon aktif (${micLabel} • Web Speech API). Ucapkan fire, thunder, atau wind sambil membentuk gestur.`;
    }
  };

  rec.onresult = (event) => {
    const idx = event.resultIndex;
    const res = event.results[idx];
    if (!res || !res[0]) return;
    handleRecognizedText(res[0].transcript, res.isFinal);
  };

  rec.onerror = (event) => {
    if (recognition !== rec) return;
    if (event.error === "network" || event.error === "service-not-allowed") {
      selectedSttEngine = "universal";
      saveSttEngine("universal");
      if (sttEngineSelectEl) {
        sttEngineSelectEl.value = "universal";
      }
      micBtn.disabled = true;
      micBtn.textContent = "Beralih ke AI...";
      startUniversalMode(
        `Web Speech API gagal (${event.error}); otomatis beralih ke Moonshine AI. `
      ).catch((err) => {
        stopMic();
        micStatusEl.dataset.tone = "error";
        micStatusEl.textContent = `Gagal fallback STT: ${err && err.message ? err.message : err}`;
      });
      return;
    }

    micStatusEl.dataset.tone = "error";
    if (event.error === "audio-capture") {
      micStatusEl.textContent =
        "Perangkat audio tidak tertangkap (audio-capture). Pilih mikrofon lain di dropdown Input Mikrofon lalu klik Mulai Mikrofon.";
    } else if (event.error === "no-speech") {
      micStatusEl.textContent =
        "Tidak ada suara terdeteksi (no-speech). Cek Level Input Mikrofon atau beralih ke Universal Moonshine AI.";
    } else {
      micStatusEl.textContent = `Kesalahan mikrofon (${event.error}). Pastikan izin mikrofon aktif.`;
    }

    if (event.error === "not-allowed") {
      micIntentionalStop = true;
      stopMic();
    }
  };

  rec.onend = () => {
    if (recognition !== rec) return;
    if (micActive && !micIntentionalStop) {
      startRecognitionWithSelectedTrack().catch(() => {
        if (recognition === rec) {
          stopMic();
        }
      });
      return;
    }
    micActive = false;
    micBtn.disabled = false;
    micBtn.textContent = "Mulai Mikrofon";
  };

  try {
    await startRecognitionWithSelectedTrack();
  } catch (err) {
    stopMic();
    micStatusEl.dataset.tone = "error";
    micStatusEl.textContent = `Gagal memulai mikrofon: ${err.message || err}`;
  }
}

function stopMic() {
  micIntentionalStop = true;
  micActive = false;
  clearWebSpeechInstance();
  universalStt.stop();
  stopMicMonitor();
  micBtn.disabled = false;
  micBtn.textContent = "Mulai Mikrofon";
  micStatusEl.dataset.tone = "idle";
  micStatusEl.textContent = 'Mikrofon dihentikan. Klik "Mulai Mikrofon" untuk mendengar lagi.';
}

function resetAll() {
  sessionState.castCount = 0;
  sessionState.spellCounts = { fireball: 0, thunderbolt: 0, wind_cutter: 0 };
  sessionState.history = [];
  seenUtteranceTriggers = 0;
  gestureState.spell = null;
  gestureState.lastValidSpell = null;
  detector.resetTracking();
  vfxOverlay.stop();

  arenaEl.dataset.state = "idle";
  delete arenaEl.dataset.spell;
  arenaFxEl.innerHTML = "";
  arenaTitleEl.textContent = "Siapkan Gestur Tangan dan Ucapkan Mantra";
  arenaSubtitleEl.textContent =
    "Menembak + Fireball | Metal + Thunderbolt | Lima Jari Terbuka + Wind Cutter";
  transcriptEl.value = "Menunggu suara...";
  renderCounters();
  renderHistory();
}

cameraBtn.addEventListener("click", () => {
  if (cameraActive) {
    stopCamera();
  } else {
    startCamera();
  }
});

micBtn.addEventListener("click", () => {
  if (micActive) {
    stopMic();
  } else {
    startMic();
  }
});

if (sttEngineSelectEl) {
  sttEngineSelectEl.addEventListener("change", () => {
    selectedSttEngine = sttEngineSelectEl.value === "webspeech" ? "webspeech" : "universal";
    saveSttEngine(selectedSttEngine);
    if (micActive) {
      stopMic();
      startMic();
    } else {
      micStatusEl.dataset.tone = "idle";
      const modeName =
        selectedSttEngine === "universal" ? "Universal Moonshine AI" : "Web Speech API";
      micStatusEl.textContent = `Mode STT dipilih: ${modeName}. Klik "Mulai Mikrofon" untuk mulai.`;
    }
  });
}

if (micSelectEl) {
  micSelectEl.addEventListener("change", () => {
    selectedMicId = micSelectEl.value;
    saveMicId(selectedMicId);
    if (micActive) {
      stopMic();
      startMic();
    } else {
      micStatusEl.dataset.tone = "idle";
      micStatusEl.textContent = `Input mikrofon dipilih: ${getSelectedMicLabel()}. Klik "Mulai Mikrofon" untuk mulai.`;
    }
  });
}

if (micRefreshBtn) {
  micRefreshBtn.addEventListener("click", async () => {
    micRefreshBtn.disabled = true;
    try {
      const inputs = await refreshMicrophoneList(true);
      micStatusEl.dataset.tone = inputs.length > 0 ? "ready" : "error";
      micStatusEl.textContent =
        inputs.length > 0
          ? `Terdeteksi ${inputs.length} input mikrofon. Pilih perangkat lalu klik "Mulai Mikrofon".`
          : "Tidak ada perangkat mikrofon yang terdeteksi oleh browser.";
    } catch (err) {
      micStatusEl.dataset.tone = "error";
      micStatusEl.textContent = `Gagal mendeteksi mikrofon: ${err && err.message ? err.message : err}`;
    } finally {
      micRefreshBtn.disabled = false;
    }
  });
}

if (navigator.mediaDevices && typeof navigator.mediaDevices.addEventListener === "function") {
  navigator.mediaDevices.addEventListener("devicechange", () => {
    refreshMicrophoneList(false).catch(() => {
      // Ignore transient device enumeration failures.
    });
  });
}

refreshMicrophoneList(false).catch(() => {
  // Ignore initial enumeration failures before permission is granted.
});

testFireballBtn.addEventListener("click", () => {
  castSpell("fireball", "fireball", "fireball (tes manual)");
  transcriptEl.value = "fireball (tes manual)";
});

testThunderBtn.addEventListener("click", () => {
  castSpell("thunderbolt", "thunderbolt", "thunderbolt (tes manual)");
  transcriptEl.value = "thunderbolt (tes manual)";
});

testWindBtn.addEventListener("click", () => {
  castSpell("wind_cutter", "wind cutter", "wind cutter (tes manual)");
  transcriptEl.value = "wind cutter (tes manual)";
});

resetBtn.addEventListener("click", resetAll);

clearCanvasIdle();
renderCounters();
renderHistory();
