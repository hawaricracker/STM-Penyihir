/**
 * Browser-side MediaPipe HandLandmarker (1 hand, 10-frame schedule + RECOVER on lost track)
 * paired with a 2-level Lucas-Kanade optical-flow tracker on 224x224 grayscale frames.
 */

import {
  DETECT_EVERY_N_FRAMES,
  FrameScheduleTracker,
  GESTURE_META,
  HAND_CONNECTIONS,
  classifySpellGesture,
  detectFingerStates,
  formatFingerSummary,
} from "./spells.js";

export const MEDIAPIPE_INPUT_SIZE = 224;
export const OUTPUT_WIDTH = 480;
export const OUTPUT_HEIGHT = 360;
const MIN_TRACKED_LANDMARKS = 16;
const FPS_WINDOW_MS = 1000;

const TASKS_VISION_ESM =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs";
const TASKS_VISION_WASM =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm";
const HAND_LANDMARKER_MODEL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

function prepareLetterbox(videoEl, letterboxCanvas, letterboxCtx) {
  const vw = videoEl.videoWidth || OUTPUT_WIDTH;
  const vh = videoEl.videoHeight || OUTPUT_HEIGHT;
  const scale = Math.min(MEDIAPIPE_INPUT_SIZE / vw, MEDIAPIPE_INPUT_SIZE / vh);
  const newW = Math.max(1, Math.round(vw * scale));
  const newH = Math.max(1, Math.round(vh * scale));
  const padX = Math.floor((MEDIAPIPE_INPUT_SIZE - newW) / 2);
  const padY = Math.floor((MEDIAPIPE_INPUT_SIZE - newH) / 2);

  letterboxCtx.fillStyle = "#000000";
  letterboxCtx.fillRect(0, 0, MEDIAPIPE_INPUT_SIZE, MEDIAPIPE_INPUT_SIZE);
  letterboxCtx.save();
  // Mirror horizontally to match the preview canvas.
  letterboxCtx.translate(padX + newW, padY);
  letterboxCtx.scale(-1, 1);
  letterboxCtx.drawImage(videoEl, 0, 0, newW, newH);
  letterboxCtx.restore();

  const imgData = letterboxCtx.getImageData(
    0,
    0,
    MEDIAPIPE_INPUT_SIZE,
    MEDIAPIPE_INPUT_SIZE
  );
  return { imgData, vw, vh, scale, padX, padY };
}

function rgbaToGray(rgba, width, height) {
  const gray = new Float32Array(width * height);
  for (let i = 0, p = 0; i < gray.length; i += 1, p += 4) {
    gray[i] = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
  }
  return gray;
}

function downsampleHalf(src, width, height) {
  const hw = width >> 1;
  const hh = height >> 1;
  const dst = new Float32Array(hw * hh);
  for (let y = 0; y < hh; y += 1) {
    const sy = y << 1;
    const row0 = sy * width;
    const row1 = (sy + 1) * width;
    const dstRow = y * hw;
    for (let x = 0; x < hw; x += 1) {
      const sx = x << 1;
      dst[dstRow + x] =
        0.25 *
        (src[row0 + sx] +
          src[row0 + sx + 1] +
          src[row1 + sx] +
          src[row1 + sx + 1]);
    }
  }
  return dst;
}

function buildPyramid(gray224) {
  const half = downsampleHalf(gray224, MEDIAPIPE_INPUT_SIZE, MEDIAPIPE_INPUT_SIZE);
  return [
    { data: gray224, width: MEDIAPIPE_INPUT_SIZE, height: MEDIAPIPE_INPUT_SIZE },
    { data: half, width: MEDIAPIPE_INPUT_SIZE >> 1, height: MEDIAPIPE_INPUT_SIZE >> 1 },
  ];
}

function sampleBilinear(img, w, h, x, y) {
  const cx = Math.max(0, Math.min(w - 1.001, x));
  const cy = Math.max(0, Math.min(h - 1.001, y));
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const fx = cx - x0;
  const fy = cy - y0;
  const idx = y0 * w + x0;
  const a = img[idx];
  const b = img[idx + 1];
  const c = img[idx + w];
  const d = img[idx + w + 1];
  return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy;
}

function trackPointLKLevel(prevImg, currImg, w, h, px, py, initDx, initDy, radius, maxIter) {
  if (px < radius + 1 || px >= w - radius - 1 || py < radius + 1 || py >= h - radius - 1) {
    return null;
  }

  let gxx = 0;
  let gxy = 0;
  let gyy = 0;
  const patchLen = (radius * 2 + 1) * (radius * 2 + 1);
  const patchI = new Float32Array(patchLen);
  const patchIx = new Float32Array(patchLen);
  const patchIy = new Float32Array(patchLen);

  let k = 0;
  for (let dy = -radius; dy <= radius; dy += 1) {
    const row = (Math.round(py) + dy) * w;
    for (let dx = -radius; dx <= radius; dx += 1) {
      const idx = row + Math.round(px) + dx;
      const val = prevImg[idx];
      const ix = 0.5 * (prevImg[idx + 1] - prevImg[idx - 1]);
      const iy = 0.5 * (prevImg[idx + w] - prevImg[idx - w]);
      patchI[k] = val;
      patchIx[k] = ix;
      patchIy[k] = iy;
      gxx += ix * ix;
      gxy += ix * iy;
      gyy += iy * iy;
      k += 1;
    }
  }

  const det = gxx * gyy - gxy * gxy;
  if (det < 1e-3) {
    return null;
  }
  const invDet = 1.0 / det;

  let vx = initDx;
  let vy = initDy;

  for (let iter = 0; iter < maxIter; iter += 1) {
    let bx = 0;
    let by = 0;
    let idx = 0;
    for (let dy = -radius; dy <= radius; dy += 1) {
      for (let dx = -radius; dx <= radius; dx += 1) {
        const jVal = sampleBilinear(currImg, w, h, px + dx + vx, py + dy + vy);
        const diff = patchI[idx] - jVal;
        bx += diff * patchIx[idx];
        by += diff * patchIy[idx];
        idx += 1;
      }
    }

    const stepX = invDet * (gyy * bx - gxy * by);
    const stepY = invDet * (-gxy * bx + gxx * by);
    vx += stepX;
    vy += stepY;

    if (Math.hypot(stepX, stepY) < 0.03) {
      break;
    }
    if (Math.abs(vx) > 28 || Math.abs(vy) > 28) {
      return null;
    }
  }

  return { dx: vx, dy: vy };
}

function trackHandLK(prevPyr, currPyr, prevPts) {
  if (!prevPts || prevPts.length === 0) return null;

  const tracked = [];
  const goodMask = [];
  const shiftX = [];
  const shiftY = [];

  for (let i = 0; i < prevPts.length; i += 1) {
    const pt = prevPts[i];
    const coarse = trackPointLKLevel(
      prevPyr[1].data,
      currPyr[1].data,
      prevPyr[1].width,
      prevPyr[1].height,
      pt.x * 0.5,
      pt.y * 0.5,
      0,
      0,
      4,
      6
    );
    const initDx = coarse ? coarse.dx * 2 : 0;
    const initDy = coarse ? coarse.dy * 2 : 0;
    const fine = trackPointLKLevel(
      prevPyr[0].data,
      currPyr[0].data,
      prevPyr[0].width,
      prevPyr[0].height,
      pt.x,
      pt.y,
      initDx,
      initDy,
      5,
      8
    );

    if (fine) {
      const nx = pt.x + fine.dx;
      const ny = pt.y + fine.dy;
      if (nx >= -10 && nx <= 234 && ny >= -10 && ny <= 234) {
        tracked.push({ x: nx, y: ny });
        goodMask.push(true);
        shiftX.push(fine.dx);
        shiftY.push(fine.dy);
        continue;
      }
    }

    tracked.push({ x: pt.x, y: pt.y });
    goodMask.push(false);
  }

  if (shiftX.length < MIN_TRACKED_LANDMARKS) {
    return null;
  }

  if (shiftX.length < prevPts.length) {
    const sortedX = [...shiftX].sort((a, b) => a - b);
    const sortedY = [...shiftY].sort((a, b) => a - b);
    const medX = sortedX[sortedX.length >> 1];
    const medY = sortedY[sortedY.length >> 1];
    for (let i = 0; i < tracked.length; i += 1) {
      if (!goodMask[i]) {
        tracked[i] = {
          x: prevPts[i].x + medX,
          y: prevPts[i].y + medY,
        };
      }
    }
  }

  return tracked.map((p) => ({
    x: Math.max(0, Math.min(MEDIAPIPE_INPUT_SIZE - 1, p.x)),
    y: Math.max(0, Math.min(MEDIAPIPE_INPUT_SIZE - 1, p.y)),
  }));
}

function unpadPoints224(pts224, origW, origH, scale, padX, padY) {
  const denomW = Math.max(scale * origW, 1e-6);
  const denomH = Math.max(scale * origH, 1e-6);
  return pts224.map((pt) => ({
    x: (pt.x - padX) / denomW,
    y: (pt.y - padY) / denomH,
  }));
}

function drawHandOverlay(ctx, normPoints, width, height, colorRgb) {
  const pxPoints = normPoints.map((lm) => ({
    x: lm.x * width,
    y: lm.y * height,
  }));

  ctx.save();
  ctx.strokeStyle = colorRgb;
  ctx.lineWidth = 2.2;
  ctx.lineCap = "round";

  for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
    const a = pxPoints[startIdx];
    const b = pxPoints[endIdx];
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }

  for (let i = 0; i < pxPoints.length; i += 1) {
    const pt = pxPoints[i];
    const isTip = i === 4 || i === 8 || i === 12 || i === 16 || i === 20;
    const radius = isTip ? 5 : 3;
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, radius, 0, Math.PI * 2);
    ctx.fillStyle = colorRgb;
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#0c0f16";
    ctx.stroke();
  }
  ctx.restore();
}

function drawHudBanner(ctx, width, leftText, accentColor, rightText) {
  const bannerH = 34;
  ctx.save();
  ctx.fillStyle = "rgba(12, 15, 22, 0.78)";
  ctx.fillRect(0, 0, width, bannerH);
  ctx.fillStyle = accentColor;
  ctx.fillRect(0, bannerH - 2, width, 2);

  ctx.font = "600 13px system-ui, -apple-system, sans-serif";
  ctx.textBaseline = "middle";
  ctx.fillStyle = accentColor;
  ctx.textAlign = "left";
  ctx.fillText(leftText, 12, bannerH / 2);

  ctx.fillStyle = "#cbd5e1";
  ctx.textAlign = "right";
  ctx.font = "600 12px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillText(rightText, width - 12, bannerH / 2);
  ctx.restore();
}

export class BrowserHandDetector {
  constructor() {
    this._handLandmarker = null;
    this._scheduler = new FrameScheduleTracker(DETECT_EVERY_N_FRAMES);
    this._prevPyramid = null;
    this._trackedPts224 = null;
    this._lastTimestampMs = 0;
    this._frameTimes = [];
    this._detectTimes = [];

    this._letterboxCanvas = document.createElement("canvas");
    this._letterboxCanvas.width = MEDIAPIPE_INPUT_SIZE;
    this._letterboxCanvas.height = MEDIAPIPE_INPUT_SIZE;
    this._letterboxCtx = this._letterboxCanvas.getContext("2d", {
      willReadFrequently: true,
    });
  }

  async init() {
    if (this._handLandmarker) return;
    const visionModule = await import(TASKS_VISION_ESM);
    const { FilesetResolver, HandLandmarker } = visionModule;
    const filesetResolver = await FilesetResolver.forVisionTasks(TASKS_VISION_WASM);

    const baseOptions = { modelAssetPath: HAND_LANDMARKER_MODEL };
    try {
      this._handLandmarker = await HandLandmarker.createFromOptions(filesetResolver, {
        baseOptions: { ...baseOptions, delegate: "GPU" },
        runningMode: "VIDEO",
        numHands: 1,
        minHandDetectionConfidence: 0.6,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
    } catch {
      this._handLandmarker = await HandLandmarker.createFromOptions(filesetResolver, {
        baseOptions: { ...baseOptions, delegate: "CPU" },
        runningMode: "VIDEO",
        numHands: 1,
        minHandDetectionConfidence: 0.6,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
    }
  }

  resetTracking() {
    this._scheduler.reset();
    this._prevPyramid = null;
    this._trackedPts224 = null;
    this._frameTimes = [];
    this._detectTimes = [];
  }

  _updateRates(nowMs) {
    const cutoff = nowMs - FPS_WINDOW_MS;
    while (this._frameTimes.length > 0 && this._frameTimes[0] < cutoff) {
      this._frameTimes.shift();
    }
    while (this._detectTimes.length > 0 && this._detectTimes[0] < cutoff) {
      this._detectTimes.shift();
    }
    const ft = this._frameTimes;
    const fps =
      ft.length >= 2
        ? (ft.length - 1) / Math.max((ft[ft.length - 1] - ft[0]) / 1000, 1e-3)
        : ft.length;
    return { fps, detectHz: this._detectTimes.length };
  }

  _detectMediaPipe(nowMs) {
    if (!this._handLandmarker) return null;
    let tsMs = Math.floor(nowMs);
    if (tsMs <= this._lastTimestampMs) {
      tsMs = this._lastTimestampMs + 1;
    }
    this._lastTimestampMs = tsMs;
    this._detectTimes.push(nowMs);

    const res = this._handLandmarker.detectForVideo(this._letterboxCanvas, tsMs);
    if (!res.landmarks || res.landmarks.length === 0) {
      return null;
    }
    return res.landmarks[0].map((lm) => ({
      x: lm.x * MEDIAPIPE_INPUT_SIZE,
      y: lm.y * MEDIAPIPE_INPUT_SIZE,
    }));
  }

  processVideoFrame(videoEl, outCanvas, beforeHud = null) {
    const outW = outCanvas.width || OUTPUT_WIDTH;
    const outH = outCanvas.height || OUTPUT_HEIGHT;
    const outCtx = outCanvas.getContext("2d");

    outCtx.save();
    outCtx.translate(outW, 0);
    outCtx.scale(-1, 1);
    outCtx.drawImage(videoEl, 0, 0, outW, outH);
    outCtx.restore();

    const { imgData, vw, vh, scale, padX, padY } = prepareLetterbox(
      videoEl,
      this._letterboxCanvas,
      this._letterboxCtx
    );
    const currGray = rgbaToGray(
      imgData.data,
      MEDIAPIPE_INPUT_SIZE,
      MEDIAPIPE_INPUT_SIZE
    );
    const currPyr = buildPyramid(currGray);
    const nowMs = performance.now();
    this._frameTimes.push(nowMs);

    const stepResult = this._scheduler.step({
      trackFn: () =>
        this._prevPyramid
          ? trackHandLK(this._prevPyramid, currPyr, this._trackedPts224)
          : null,
      detectFn: () => this._detectMediaPipe(nowMs),
    });

    this._trackedPts224 = stepResult.hand;
    this._prevPyramid = currPyr;

    const { fps, detectHz } = this._updateRates(nowMs);
    const mode = stepResult.mode;
    const rightHud = `FPS: ${fps.toFixed(1)} | MP: 1/${DETECT_EVERY_N_FRAMES}f [${mode}]`;

    if (!stepResult.hand) {
      if (typeof beforeHud === "function") {
        beforeHud(outCtx, outW, outH);
      }
      drawHudBanner(outCtx, outW, "Tangan tidak terdeteksi", "#cbd5e1", rightHud);
      return {
        spellId: null,
        fingers: null,
        handsDetected: 0,
        fps,
        detectHz,
        mode,
        inputSize: `${vw}x${vh}`,
        statusText: `Belum ada tangan terdeteksi di kamera. | FPS: ${fps.toFixed(1)} | MediaPipe: setiap ${DETECT_EVERY_N_FRAMES} frame (${mode})`,
      };
    }

    const normHand = unpadPoints224(stepResult.hand, vw, vh, scale, padX, padY);
    const fingers = detectFingerStates(normHand, vw / Math.max(vh, 1));
    const spellId = classifySpellGesture(fingers);
    const summary = formatFingerSummary(fingers);

    if (spellId && GESTURE_META[spellId]) {
      const meta = GESTURE_META[spellId];
      drawHandOverlay(outCtx, normHand, outW, outH, meta.colorRgb);
      if (typeof beforeHud === "function") {
        beforeHud(outCtx, outW, outH);
      }
      drawHudBanner(outCtx, outW, meta.shortLabel, meta.colorRgb, rightHud);
      return {
        spellId,
        fingers,
        handsDetected: 1,
        fps,
        detectHz,
        mode,
        inputSize: `${vw}x${vh}`,
        statusText: `Gestur Siap: ${meta.label} (Jari terbuka: ${summary}) | FPS: ${fps.toFixed(1)} | Mode: ${mode}`,
      };
    }

    drawHandOverlay(outCtx, normHand, outW, outH, "#cbd5e1");
    if (typeof beforeHud === "function") {
      beforeHud(outCtx, outW, outH);
    }
    drawHudBanner(outCtx, outW, `Gestur belum cocok (${summary})`, "#cbd5e1", rightHud);
    return {
      spellId: null,
      fingers,
      handsDetected: 1,
      fps,
      detectHz,
      mode,
      inputSize: `${vw}x${vh}`,
      statusText: `Tangan terdeteksi, jari terbuka: ${summary} | FPS: ${fps.toFixed(1)} | Mode: ${mode}`,
    };
  }
}
