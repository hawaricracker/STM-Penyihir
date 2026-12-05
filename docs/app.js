/**
 * Main UI controller for STM Penyihir static JS app (Vercel / GitHub Pages).
 */

import { BrowserHandDetector, OUTPUT_HEIGHT, OUTPUT_WIDTH } from "./hand_gesture.js";
import { CameraVfxOverlay } from "./vfx_overlay.js";
import {
  GESTURE_GRACE_MS,
  GESTURE_META,
  SPELLS,
  collectSpellMatches,
} from "./spells.js";

const cameraBtn = document.getElementById("camera-toggle-btn");
const micBtn = document.getElementById("mic-toggle-btn");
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

let recognition = null;
let micActive = false;
let micIntentionalStop = false;
let seenUtteranceTriggers = 0;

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

function startMic() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {
    micStatusEl.dataset.tone = "error";
    micStatusEl.textContent =
      "Web Speech API tidak tersedia di browser ini. Gunakan Chrome atau Edge terbaru untuk input suara, atau pakai tombol Tes Mantra.";
    return;
  }

  micIntentionalStop = false;
  seenUtteranceTriggers = 0;
  recognition = new SpeechRec();
  recognition.lang = "en-US";
  recognition.continuous = true;
  recognition.interimResults = true;

  recognition.onstart = () => {
    micActive = true;
    micBtn.textContent = "Hentikan Mikrofon";
    micStatusEl.dataset.tone = "ready";
    micStatusEl.textContent = "Mikrofon aktif. Ucapkan fire, thunder, atau wind sambil membentuk gestur.";
  };

  recognition.onresult = (event) => {
    const idx = event.resultIndex;
    const res = event.results[idx];
    if (!res || !res[0]) return;
    handleRecognizedText(res[0].transcript, res.isFinal);
  };

  recognition.onerror = (event) => {
    micStatusEl.dataset.tone = "error";
    micStatusEl.textContent = `Kesalahan mikrofon (${event.error}). Pastikan izin mikrofon aktif.`;
    if (event.error === "not-allowed" || event.error === "service-not-allowed") {
      micIntentionalStop = true;
      stopMic();
    }
  };

  recognition.onend = () => {
    if (micActive && !micIntentionalStop) {
      try {
        recognition.start();
      } catch {
        stopMic();
      }
      return;
    }
    micActive = false;
    micBtn.textContent = "Mulai Mikrofon";
  };

  try {
    recognition.start();
  } catch (err) {
    micStatusEl.dataset.tone = "error";
    micStatusEl.textContent = `Gagal memulai mikrofon: ${err.message || err}`;
  }
}

function stopMic() {
  micIntentionalStop = true;
  micActive = false;
  if (recognition) {
    try {
      recognition.stop();
    } catch {
      // Ignore already stopped state.
    }
    recognition = null;
  }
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
