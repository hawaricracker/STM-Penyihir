/**
 * Browser-side spell VFX video overlay with real-time green-screen chroma-keying.
 */

const VFX_KEY_WIDTH = 320;
const VFX_KEY_HEIGHT = 240;

const VFX_SPECS = {
  fireball: {
    src: "./vfx/Fireball.mp4",
    startSec: 0.95,
    endSec: 3.45,
    yAnchor: 0.5,
    fadeIn: 0.05,
    fadeOut: 0.25,
  },
  thunderbolt: {
    src: "./vfx/Thunderbolt.mp4",
    startSec: 0.25,
    endSec: 3.45,
    yAnchor: 0.16,
    fadeIn: 0.12,
    fadeOut: 0.35,
  },
  wind_cutter: {
    src: "./vfx/WindCutter.mp4",
    startSec: 0.0,
    endSec: 2.6,
    yAnchor: 0.5,
    fadeIn: 0.18,
    fadeOut: 0.45,
  },
};

function smoothstep(x) {
  const c = Math.max(0, Math.min(1, x));
  return c * c * (3 - 2 * c);
}

export class CameraVfxOverlay {
  constructor() {
    this._videos = new Map();
    this._activeSpell = null;
    this._playToken = 0;
    this._triggeredAt = 0;
    this._waitingForSeek = false;

    this._canvas = document.createElement("canvas");
    this._canvas.width = VFX_KEY_WIDTH;
    this._canvas.height = VFX_KEY_HEIGHT;
    this._ctx = this._canvas.getContext("2d", { willReadFrequently: true });

    for (const [spellId, spec] of Object.entries(VFX_SPECS)) {
      const video = document.createElement("video");
      video.src = spec.src;
      video.muted = true;
      video.playsInline = true;
      video.preload = "auto";
      this._videos.set(spellId, video);
    }
  }

  trigger(spellId) {
    const spec = VFX_SPECS[spellId];
    const video = this._videos.get(spellId);
    if (!spec || !video) {
      return false;
    }

    if (this._activeSpell && this._activeSpell !== spellId) {
      const prev = this._videos.get(this._activeSpell);
      if (prev) {
        prev.pause();
      }
    }

    this._activeSpell = spellId;
    const token = ++this._playToken;
    this._triggeredAt = performance.now();

    const playVideo = () => {
      const playPromise = video.play();
      if (playPromise && typeof playPromise.catch === "function") {
        playPromise.catch(() => {
          // Ignore browser autoplay interruptions.
        });
      }
    };

    const startFromSpec = () => {
      if (token !== this._playToken) {
        return;
      }
      if (Math.abs(video.currentTime - spec.startSec) > 0.03) {
        this._waitingForSeek = true;
        const onSeeked = () => {
          video.removeEventListener("seeked", onSeeked);
          if (token !== this._playToken) {
            return;
          }
          this._waitingForSeek = false;
          playVideo();
        };
        video.addEventListener("seeked", onSeeked, { once: true });
        try {
          video.currentTime = spec.startSec;
        } catch {
          video.removeEventListener("seeked", onSeeked);
          this._waitingForSeek = false;
        }
      } else {
        this._waitingForSeek = false;
      }
      playVideo();
    };

    if (video.readyState >= 1) {
      startFromSpec();
    } else {
      this._waitingForSeek = true;
      const onMetadata = () => {
        video.removeEventListener("loadedmetadata", onMetadata);
        if (token !== this._playToken) {
          return;
        }
        startFromSpec();
      };
      video.addEventListener("loadedmetadata", onMetadata, { once: true });
      video.load();
    }

    return true;
  }

  stop() {
    this._playToken += 1;
    this._waitingForSeek = false;
    if (this._activeSpell) {
      const video = this._videos.get(this._activeSpell);
      if (video) {
        video.pause();
      }
      this._activeSpell = null;
    }
  }

  _keyCurrentFrame(video, spellId, spec, fade) {
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (!vw || !vh) {
      return false;
    }

    const targetAr = VFX_KEY_WIDTH / VFX_KEY_HEIGHT;
    const srcAr = vw / vh;
    let sx = 0;
    let sy = 0;
    let sw = vw;
    let sh = vh;

    if (srcAr > targetAr) {
      sw = Math.max(1, Math.round(vh * targetAr));
      sx = Math.floor((vw - sw) / 2);
    } else {
      sh = Math.max(1, Math.round(vw / targetAr));
      sy = Math.max(0, Math.min(vh - sh, Math.round((vh - sh) * spec.yAnchor)));
    }

    this._ctx.clearRect(0, 0, VFX_KEY_WIDTH, VFX_KEY_HEIGHT);
    this._ctx.drawImage(
      video,
      sx,
      sy,
      sw,
      sh,
      0,
      0,
      VFX_KEY_WIDTH,
      VFX_KEY_HEIGHT
    );

    const imgData = this._ctx.getImageData(0, 0, VFX_KEY_WIDTH, VFX_KEY_HEIGHT);
    const data = imgData.data;

    for (let i = 0; i < data.length; i += 4) {
      const r = data[i];
      const g = data[i + 1];
      const b = data[i + 2];
      const maxRb = r > b ? r : b;
      const excess = g > maxRb ? g - maxRb : 0;

      if (spellId === "wind_cutter") {
        const whiteness = r < b ? r : b;
        const alpha = smoothstep((whiteness - 18) / 110) * 0.88 * fade;
        data[i] = 225;
        data[i + 1] = 255;
        data[i + 2] = 245;
        data[i + 3] = Math.round(Math.max(0, Math.min(255, alpha * 255)));
      } else if (spellId === "fireball") {
        let alpha = Math.max(0, Math.min(1, 1 - (excess - 4) / 105));
        const olive = Math.max(0, Math.min(1, (g - 0.8 * r - 12) / 70));
        alpha = smoothstep(alpha * (1 - 0.85 * olive));
        const gLimit = (0.7 * r + 0.3 * b) * (1 - alpha) + maxRb * alpha;
        data[i + 1] = g < gLimit ? g : Math.round(gLimit);
        data[i + 3] = Math.round(Math.max(0, Math.min(255, alpha * fade * 255)));
      } else {
        let alpha = Math.max(0, Math.min(1, 1 - (excess - 8) / 165));
        if (g > 55 && g > maxRb * 1.18 && excess > 18) {
          const darkAlpha = Math.max(0, Math.min(1, 1 - excess / 85));
          if (darkAlpha < alpha) {
            alpha = darkAlpha;
          }
        }
        alpha = smoothstep(alpha);
        if (excess > 4) {
          const avgRb = 0.5 * (r + b);
          const limit = avgRb + 0.35 * (maxRb - avgRb);
          if (g > limit) {
            data[i + 1] = Math.round(limit);
          }
        }
        data[i + 3] = Math.round(Math.max(0, Math.min(255, alpha * fade * 255)));
      }
    }

    this._ctx.putImageData(imgData, 0, 0);
    return true;
  }

  draw(outCanvas) {
    if (!this._activeSpell) {
      return;
    }

    const spellId = this._activeSpell;
    const spec = VFX_SPECS[spellId];
    const video = this._videos.get(spellId);
    if (!spec || !video) {
      this.stop();
      return;
    }

    const elapsedWallMs = performance.now() - this._triggeredAt;
    const maxWallMs = (spec.endSec - spec.startSec + 2.5) * 1000;
    if (elapsedWallMs > maxWallMs) {
      this.stop();
      return;
    }

    if (video.readyState < 2 || video.seeking || this._waitingForSeek) {
      return;
    }

    const t = video.currentTime;
    if (t < spec.startSec - 0.15) {
      return;
    }

    if ((video.ended || t >= spec.endSec) && elapsedWallMs > 150) {
      this.stop();
      return;
    }

    const elapsed = Math.max(0, t - spec.startSec);
    const duration = Math.max(0.1, spec.endSec - spec.startSec);
    let fade = 1;
    if (spec.fadeIn > 0 && elapsed < spec.fadeIn) {
      fade *= elapsed / spec.fadeIn;
    }
    const remaining = duration - elapsed;
    if (spec.fadeOut > 0 && remaining < spec.fadeOut) {
      fade *= remaining / spec.fadeOut;
    }
    fade = Math.max(0, Math.min(1, fade));

    if (this._keyCurrentFrame(video, spellId, spec, fade)) {
      const outCtx = outCanvas.getContext("2d");
      outCtx.save();
      outCtx.imageSmoothingEnabled = true;
      outCtx.drawImage(this._canvas, 0, 0, outCanvas.width, outCanvas.height);
      outCtx.restore();
    }
  }
}
