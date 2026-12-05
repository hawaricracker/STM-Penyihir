/**
 * Shared spell matching, gesture classification, and 10-frame + lost-tracking
 * recovery scheduler for the static JS deployment of STM Penyihir.
 */

export const DETECT_EVERY_N_FRAMES = 10;
export const GESTURE_GRACE_MS = 2000;
export const FUZZY_MATCH_THRESHOLD = 0.72;

export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

export const GESTURE_META = {
  fireball: {
    label: "Gestur Menembak (Jempol + Telunjuk)",
    shortLabel: "MENEMBAK -> FIREBALL",
    colorRgb: "rgb(255, 132, 43)",
  },
  thunderbolt: {
    label: "Tangan Metal (Telunjuk + Kelingking)",
    shortLabel: "METAL -> THUNDERBOLT",
    colorRgb: "rgb(56, 217, 255)",
  },
  wind_cutter: {
    label: "Semua Jari Terbuka",
    shortLabel: "TERBUKA -> WIND CUTTER",
    colorRgb: "rgb(52, 235, 168)",
  },
};

export const SPELLS = {
  fireball: {
    id: "fireball",
    title: "FIREBALL",
    gestureHint: "Gestur Menembak (Jempol + Telunjuk)",
    voiceHint: "fire / ball / fireball",
    accentColor: "#ffb74d",
    castFallback: "Bola api diluncurkan.",
    pattern: /\b(?:fire\s*balls?|fire\s+walls?|firewalls?|fire\s+bowls?|fire|fayers?|faya|fyre|balls?)\b/g,
  },
  thunderbolt: {
    id: "thunderbolt",
    title: "THUNDERBOLT",
    gestureHint: "Tangan Metal (Telunjuk + Kelingking)",
    voiceHint: "thunder / bolt / thunderbolt",
    accentColor: "#67e8f9",
    castFallback: "Sambaran petir menyambar target.",
    pattern: /\b(?:thunder\s*bolts?|thunder\s+bold|thunder\s+boards?|thunder|tunder|tander|sander|bolts?|bold)\b/g,
  },
  wind_cutter: {
    id: "wind_cutter",
    title: "WIND CUTTER",
    gestureHint: "Semua Jari Terbuka",
    voiceHint: "wind / cutter / wind cutter",
    accentColor: "#6ee7b7",
    castFallback: "Tebasan angin melesat tajam.",
    pattern: /\b(?:wind\s*cutters?|win\s+cutters?|wind\s+carters?|wind|cutters?|katers?|carters?)\b/g,
  },
};

export const SPELL_FUZZY_TARGETS = {
  fireball: ["fireball", "fire ball", "fire", "ball"],
  thunderbolt: ["thunderbolt", "thunder bolt", "thunder", "bolt"],
  wind_cutter: ["wind cutter", "wind", "cutter"],
};

const COMBINED_PATTERNS = [
  { spellId: "fireball", source: SPELLS.fireball.pattern.source },
  { spellId: "thunderbolt", source: SPELLS.thunderbolt.pattern.source },
  { spellId: "wind_cutter", source: SPELLS.wind_cutter.pattern.source },
];

export function findSpellMatches(text) {
  if (!text) return [];
  const cleaned = String(text).toLowerCase().replace(/[^\w\s]/g, " ");
  const found = [];

  for (const { spellId, source } of COMBINED_PATTERNS) {
    const re = new RegExp(source, "g");
    let m;
    while ((m = re.exec(cleaned)) !== null) {
      found.push({
        index: m.index,
        spellId,
        word: m[0].trim(),
      });
    }
  }

  found.sort((a, b) => a.index - b.index);
  return found.map(({ spellId, word }) => ({ spellId, word }));
}

function longestCommonSubstring(a, b) {
  let bestLen = 0;
  let bestStartA = 0;
  let bestStartB = 0;
  const dp = new Uint16Array(b.length + 1);

  for (let i = 1; i <= a.length; i += 1) {
    for (let j = b.length; j >= 1; j -= 1) {
      if (a[i - 1] === b[j - 1]) {
        const len = dp[j - 1] + 1;
        dp[j] = len;
        if (len > bestLen) {
          bestLen = len;
          bestStartA = i - len;
          bestStartB = j - len;
        }
      } else {
        dp[j] = 0;
      }
    }
  }
  return { len: bestLen, startA: bestStartA, startB: bestStartB };
}

function matchedCharsCount(a, b) {
  if (!a.length || !b.length) return 0;
  const { len, startA, startB } = longestCommonSubstring(a, b);
  if (len === 0) return 0;
  return (
    len +
    matchedCharsCount(a.slice(0, startA), b.slice(0, startB)) +
    matchedCharsCount(a.slice(startA + len), b.slice(startB + len))
  );
}

export function sequenceMatcherRatio(a, b) {
  const total = a.length + b.length;
  if (total === 0) return 1.0;
  return (2.0 * matchedCharsCount(a, b)) / total;
}

export function fuzzyMatchForGesture(
  text,
  activeGesture,
  threshold = FUZZY_MATCH_THRESHOLD
) {
  if (!activeGesture || !SPELL_FUZZY_TARGETS[activeGesture] || !text) {
    return [];
  }

  const words = String(text)
    .toLowerCase()
    .replace(/[^\w\s]/g, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean);

  if (words.length === 0) return [];

  const targets = SPELL_FUZZY_TARGETS[activeGesture];
  const matches = [];
  let idx = 0;

  while (idx < words.length) {
    let matchedSpan = false;
    if (
      idx + 1 < words.length &&
      words[idx].length >= 3 &&
      words[idx + 1].length >= 3
    ) {
      const bigram = `${words[idx]} ${words[idx + 1]}`;
      if (targets.some((t) => sequenceMatcherRatio(bigram, t) >= threshold)) {
        matches.push({ spellId: activeGesture, word: bigram });
        idx += 2;
        matchedSpan = true;
      }
    }
    if (matchedSpan) continue;

    const word = words[idx];
    if (
      word.length >= 3 &&
      targets.some((t) => sequenceMatcherRatio(word, t) >= threshold)
    ) {
      matches.push({ spellId: activeGesture, word });
    }
    idx += 1;
  }

  return matches;
}

export function collectSpellMatches(text, activeGesture) {
  const matches = findSpellMatches(text);
  if (matches.length === 0 && activeGesture && SPELLS[activeGesture]) {
    return fuzzyMatchForGesture(text, activeGesture);
  }
  return matches;
}

function dist2d(a, b, aspectRatio = 1.0) {
  return Math.hypot((a.x - b.x) * aspectRatio, a.y - b.y);
}

export function detectFingerStates(landmarks, aspectRatio = 1.0) {
  const wrist = landmarks[0];
  const thumbCmc = landmarks[1];
  const thumbMcp = landmarks[2];
  const thumbIp = landmarks[3];
  const thumbTip = landmarks[4];
  const indexMcp = landmarks[5];
  const pinkyMcp = landmarks[17];

  const thumbFarFromPinky =
    dist2d(pinkyMcp, thumbTip, aspectRatio) >
    dist2d(pinkyMcp, thumbMcp, aspectRatio) * 1.12;
  const thumbStraight =
    dist2d(thumbCmc, thumbTip, aspectRatio) >
    dist2d(thumbCmc, thumbIp, aspectRatio) * 1.12;
  const thumbAwayFromIndex =
    dist2d(indexMcp, thumbTip, aspectRatio) >
    dist2d(indexMcp, thumbIp, aspectRatio) * 1.05;
  const thumb = thumbFarFromPinky && thumbStraight && thumbAwayFromIndex;

  const isFingerOpen = (mcpIdx, pipIdx, tipIdx) => {
    const mcp = landmarks[mcpIdx];
    const pip = landmarks[pipIdx];
    const tip = landmarks[tipIdx];
    return (
      dist2d(wrist, tip, aspectRatio) > dist2d(wrist, pip, aspectRatio) * 1.12 &&
      dist2d(mcp, tip, aspectRatio) > dist2d(mcp, pip, aspectRatio) * 1.25
    );
  };

  return {
    thumb,
    index: isFingerOpen(5, 6, 8),
    middle: isFingerOpen(9, 10, 12),
    ring: isFingerOpen(13, 14, 16),
    pinky: isFingerOpen(17, 18, 20),
  };
}

export function formatFingerSummary(fingers) {
  if (!fingers) return "-";
  const labels = [
    ["Jempol", fingers.thumb],
    ["Telunjuk", fingers.index],
    ["Tengah", fingers.middle],
    ["Manis", fingers.ring],
    ["Kelingking", fingers.pinky],
  ]
    .filter(([, open]) => open)
    .map(([name]) => name);
  return labels.length > 0 ? labels.join(", ") : "Mengepal";
}

export function classifySpellGesture(fingers) {
  if (!fingers) return null;
  if (
    fingers.thumb &&
    fingers.index &&
    !fingers.middle &&
    !fingers.ring &&
    !fingers.pinky
  ) {
    return "fireball";
  }
  if (fingers.index && fingers.pinky && !fingers.middle && !fingers.ring) {
    return "thunderbolt";
  }
  if (
    fingers.thumb &&
    fingers.index &&
    fingers.middle &&
    fingers.ring &&
    fingers.pinky
  ) {
    return "wind_cutter";
  }
  return null;
}

export class FrameScheduleTracker {
  constructor(everyNFrames = DETECT_EVERY_N_FRAMES) {
    this.everyNFrames = Math.max(1, Math.floor(everyNFrames));
    this.frameCount = 0;
    this.hasActiveTrack = false;
  }

  reset() {
    this.frameCount = 0;
    this.hasActiveTrack = false;
  }

  step({ trackFn, detectFn }) {
    this.frameCount += 1;
    const scheduled = this.frameCount % this.everyNFrames === 0;
    if (scheduled) {
      const hand = detectFn();
      this.hasActiveTrack = Boolean(hand);
      return { mode: "DETECT", hand, detected: true };
    }

    if (this.hasActiveTrack) {
      const tracked = trackFn();
      if (tracked) {
        this.hasActiveTrack = true;
        return { mode: "TRACK", hand: tracked, detected: false };
      }
      const recovered = detectFn();
      this.hasActiveTrack = Boolean(recovered);
      return { mode: "RECOVER", hand: recovered, detected: true };
    }

    return { mode: "TRACK", hand: null, detected: false };
  }
}
