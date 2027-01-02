/**
 * Rerun Worker Mode HUD formatting & banner/button RGBA tile rendering.
 *
 * Mirrors `paxini_grip/rerun_ui.py` (`WorkerHudSnapshot`,
 * `format_worker_instruction_markdown`, `format_worker_status_markdown`,
 * `format_worker_language_bar_markdown`, `render_worker_banner`,
 * `render_worker_control_tile`).
 */

import { t, type LanguageCode } from "../i18n";
import { humanizeSlug, type CollectorTask } from "../collector/labels";

/**
 * Direct-select language bar order matching desktop `paxini_grip/rerun_ui.py`:
 * Indonesian first (`id-ID`), then English, Chinese, Bahasa Melayu.
 */
export const DESKTOP_LANGUAGE_ORDER: readonly LanguageCode[] = [
  "id",
  "en",
  "zh",
  "ms",
] as const;

export type InstructionKind = "success" | "error" | "warning" | "action" | "info";
export type GloveBadgeStatus = "connected" | "reconnecting" | "disconnected";
export type CalBadgeStatus = "ready" | "calibrating" | "drift_warning" | "required";
export type SyncBadgeStatus =
  | "synced"
  | "syncing"
  | "queued_offline"
  | "error"
  | "disabled";

export interface LiveFingerMetricRow {
  name: string;
  fzN: number;
  shearN: number;
  areaMm2: number;
  peakKpa: number;
}

export interface LastPinchHudSummary {
  kind: "accepted" | "rejected" | "interrupted";
  specimenId?: string;
  peakFzN?: number;
  crackleDrops?: number;
  maxShearN?: number;
  maxAreaMm2?: number;
  maxPeakKpa?: number;
  contactDurationS?: number;
  reasonKey?: string | null;
}

export interface WorkerHudSnapshot {
  lang: LanguageCode;
  mode: "real" | "demo";
  instructionKey: string;
  instructionParams?: Record<string, string | number>;
  instructionKind: InstructionKind;
  feedbackKind: "" | "success" | "error" | "warning" | "info";
  feedbackKey: string | null;
  feedbackParams?: Record<string, string | number>;
  guidanceKey: string | null;
  guidanceParams?: Record<string, string | number>;
  alerts: string[];
  gloveStatus: GloveBadgeStatus;
  calibrationStatus: CalBadgeStatus;
  firmware: string;
  measuredHz: number;
  task: CollectorTask;
  productIdentity: string;
  batchId: string;
  operatorId: string;
  verifiedCondition: string;
  nextSpecimenId: string | null;
  accepted: number;
  rejected: number;
  syncStatus: SyncBadgeStatus;
  syncPending: number;
  demoCount: number;
  recordingArmed: boolean;
  pinchPhase: string;
  labelProblems: string[];
  liveMetrics: LiveFingerMetricRow[];
  lastPinch: LastPinchHudSummary | null;
  shiftId: string;
  languageSelection?: boolean;
}

const GLOVE_BADGES: Record<GloveBadgeStatus, string> = {
  connected: "🟢",
  reconnecting: "🟡",
  disconnected: "🔴",
};
const CAL_BADGES: Record<CalBadgeStatus, string> = {
  ready: "🟢",
  calibrating: "🔵",
  drift_warning: "🟡",
  required: "🔴",
};
const SYNC_BADGES: Record<SyncBadgeStatus, string> = {
  synced: "🟢",
  syncing: "🔵",
  queued_offline: "🟡",
  error: "🔴",
  disabled: "⚪",
};
const FEEDBACK_BADGES: Record<string, string> = {
  success: "✅",
  error: "❌",
  warning: "⚠️",
  info: "ℹ️",
  "": "",
};
const INSTRUCTION_BADGES: Record<InstructionKind, string> = {
  success: "🟢",
  error: "🔴",
  warning: "🟡",
  action: "🔵",
  info: "⚪",
};

const BANNER_BG_RGB: Record<InstructionKind, [number, number, number]> = {
  success: [32, 158, 104],
  error: [176, 52, 58],
  warning: [196, 132, 24],
  action: [28, 96, 150],
  info: [40, 64, 72],
};

const INK_BG: [number, number, number] = [16, 38, 44];

export function formatWorkerLanguageBarMarkdown(lang: LanguageCode): string {
  const parts = DESKTOP_LANGUAGE_ORDER.map((code, idx) => {
    const name = t("language_name", code);
    return code === lang
      ? `\`${idx + 1}\` 🟢 **${name}**`
      : `\`${idx + 1}\` ${name}`;
  });
  return `🌐 ${parts.join(" · ")}`;
}

export function formatWorkerPilotBannerMarkdown(lang: LanguageCode): string {
  return [
    `> ### ${t("pilot_banner_title", lang)}`,
    ">",
    `> 🎯 ${t("pilot_banner_objective", lang)}`,
    ">",
    `> ⚠️ **${t("pilot_banner_disclaimer", lang)}**`,
  ].join("\n");
}

export function workerBannerText(s: WorkerHudSnapshot): {
  headline: string;
  subParts: string[];
} {
  if (s.languageSelection) {
    const others = DESKTOP_LANGUAGE_ORDER.filter((c) => c !== s.lang).map((c) =>
      t("choose_language", c),
    );
    return {
      headline: t("choose_language", s.lang),
      subParts: [others.join(" · "), t("choose_language_hint", s.lang)],
    };
  }
  const headline = t(s.instructionKey, s.lang, s.instructionParams);
  const subParts: string[] = [];
  if (s.feedbackKey) {
    subParts.push(t(s.feedbackKey, s.lang, s.feedbackParams));
  }
  if (s.guidanceKey) {
    subParts.push(t(s.guidanceKey, s.lang, s.guidanceParams));
  }
  for (const key of s.alerts) {
    subParts.push(t(key, s.lang));
  }
  return { headline, subParts };
}

export function formatWorkerInstructionMarkdown(s: WorkerHudSnapshot): string {
  if (s.languageSelection) {
    const order = [s.lang, ...DESKTOP_LANGUAGE_ORDER.filter((c) => c !== s.lang)];
    const lines = [
      `# 🌐 ${order.map((c) => t("choose_language", c)).join(" · ")}`,
      `## ${t("choose_language_hint", s.lang)}`,
    ];
    DESKTOP_LANGUAGE_ORDER.forEach((code, idx) => {
      const mark = code === s.lang ? "🟢 " : "";
      lines.push(`### ${mark}${idx + 1} · ${t("language_name", code)}`);
    });
    return lines.join("\n\n");
  }
  const badge = INSTRUCTION_BADGES[s.instructionKind] ?? "🔵";
  const lines = [`# ${badge} ${t(s.instructionKey, s.lang, s.instructionParams)}`];
  if (s.feedbackKey) {
    const fb = FEEDBACK_BADGES[s.feedbackKind] ?? "";
    lines.push(
      `## ${fb} ${t(s.feedbackKey, s.lang, s.feedbackParams)}`.trim(),
    );
  }
  if (s.guidanceKey) {
    lines.push(`### ⚠️ ${t(s.guidanceKey, s.lang, s.guidanceParams)}`);
  }
  for (const key of s.alerts) {
    lines.push(`### 🟡 ${t(key, s.lang)}`);
  }
  return lines.join("\n\n");
}

export function formatWorkerStatusMarkdown(s: WorkerHudSnapshot): string {
  const { lang } = s;
  const none = t("value_none", lang);

  const glove =
    s.mode === "demo"
      ? `🧪 ${t("web_demo_badge", lang)} · ${t("status_glove_" + s.gloveStatus, lang)}`
      : `${GLOVE_BADGES[s.gloveStatus]} ${t("status_glove_" + s.gloveStatus, lang)}${
          s.gloveStatus === "connected" && s.measuredHz > 0
            ? ` · \`${Math.round(s.measuredHz)} Hz\``
            : ""
        }`;
  const cal = `${CAL_BADGES[s.calibrationStatus]} ${t("status_cal_" + s.calibrationStatus, lang)}`;
  const syncTxt =
    s.mode === "demo"
      ? t("web_demo_upload_disabled", lang)
      : t("status_sync_" + s.syncStatus, lang, { count: s.syncPending });
  const sync =
    s.mode === "demo"
      ? `🧪 ${syncTxt}`
      : `${SYNC_BADGES[s.syncStatus]} ${syncTxt}`;
  const cond = s.verifiedCondition
    ? t("condition_" + s.verifiedCondition, lang)
    : s.task === "freshness"
      ? `🔴 ${t("web_choose", lang)}`
      : t("web_freshness_not_verified", lang);
  const product = s.productIdentity
    ? humanizeSlug(s.productIdentity)
    : `🔴 ${t("web_choose", lang)}`;
  const taskLabel = t(`web_task_${s.task}`, lang);

  const rows: Array<[string, string, string]> = [
    ["🧤", t("hud_glove_status", lang), glove],
    ["🎯", t("hud_calibration_status", lang), cal],
    ["📋", t("hud_task", lang), taskLabel],
    ["🔬", t("hud_condition", lang), cond],
    ["🍞", t("hud_product", lang), product],
    [
      "📦",
      t("hud_batch", lang),
      s.batchId.trim() ? `\`${s.batchId.trim()}\`` : `🔴 ${t("batch_none_selected", lang)}`,
    ],
    [
      "🔢",
      t("hud_specimen", lang),
      s.nextSpecimenId ? `\`${s.nextSpecimenId}\`` : none,
    ],
    ["✅", t("hud_accepted", lang), `**${s.accepted}**`],
    ["❌", t("hud_rejected", lang), `**${s.rejected}**`],
    ["☁️", t("hud_sync", lang), sync],
  ];

  const out: string[] = [`## ${t("app_title", lang)}`];
  out.push("", formatWorkerPilotBannerMarkdown(lang), "");
  if (s.mode === "demo") {
    out.push(`> 🧪 **${t("web_demo_banner", lang)}**`, "");
  }
  if (!s.recordingArmed) {
    out.push(`### ⏸️ ${t("status_paused", lang)}`);
  } else {
    out.push(`### 🔴 ${t("web_recording_on", lang)}`);
  }

  out.push("", "| | | |", "| :---: | :--- | :--- |");
  for (const [icon, label, value] of rows) {
    out.push(`| ${icon} | **${label}** | ${value} |`);
  }

  if (s.labelProblems.length > 0) {
    out.push(
      "",
      `⚠️ **${t("web_labels_incomplete", lang)}:** ${s.labelProblems
        .map((k) => t(k, lang))
        .join(" · ")}`,
    );
  }

  // Live 85-taxel contact & texture summary (Fz, Shear, Area, Peak kPa, L/R imbalance)
  if (s.liveMetrics.length > 0) {
    const fzs = s.liveMetrics.map((m) => m.fzN);
    const maxFz = Math.max(...fzs, 0);
    let imbalance = "—";
    if (fzs.length >= 2 && maxFz >= 0.1) {
      imbalance = `${Math.round((100 * Math.abs(fzs[0] - fzs[1])) / maxFz)}%`;
    }
    out.push(
      "",
      `### 🖐️ ${t("view_tactile", lang)}`,
      "| Finger | Fz (N) | Fxy (N) | Area (mm²) | Peak (kPa) |",
      "| :--- | :---: | :---: | :---: | :---: |",
    );
    for (const m of s.liveMetrics) {
      out.push(
        `| **${m.name.split("-")[0]}** | \`${m.fzN.toFixed(2)}\` | \`${m.shearN.toFixed(2)}\` | \`${Math.round(m.areaMm2)}\` | \`${Math.round(m.peakKpa)}\` |`,
      );
    }
    out.push(`**L/R Imbalance:** \`${imbalance}\``);
  }

  // Last pinch result (91 Hz crust crackle drops, peak force, area, contact duration)
  if (s.lastPinch) {
    out.push("", `### ${t("hud_last_result", lang)}`);
    if (s.lastPinch.kind === "accepted") {
      out.push(
        `✅ **${t("sample_recorded", lang)}** — ${t("web_last_result_accepted", lang, {
          specimen_id: s.lastPinch.specimenId ?? "—",
          peak: (s.lastPinch.peakFzN ?? 0).toFixed(1),
          drops: s.lastPinch.crackleDrops ?? 0,
          area: Math.round(s.lastPinch.maxAreaMm2 ?? 0),
          seconds: (s.lastPinch.contactDurationS ?? 0).toFixed(1),
        })}`,
      );
    } else if (s.lastPinch.kind === "rejected") {
      const reason = s.lastPinch.reasonKey
        ? t(s.lastPinch.reasonKey, lang)
        : t("try_again", lang);
      out.push(`❌ **${t("sample_rejected", lang)}** — ${reason}`);
    } else {
      out.push(`⚠️ ${t("web_pinch_interrupted", lang)}`);
    }
  }

  out.push(
    "",
    `*${t("hud_shortcuts", lang)}: ${t("shortcuts_help", lang)}*`,
    `*${t("hud_language", lang)}: ${t("language_name", lang)}*`,
    "",
    formatWorkerLanguageBarMarkdown(lang),
  );
  return out.join("\n");
}

// ---------------------------------------------------------------------------
// RGBA image tile rendering (browser Canvas2D + deterministic Node fallback)
// ---------------------------------------------------------------------------

export interface RenderedRgbaImage {
  width: number;
  height: number;
  rgba: Uint8Array;
}

function getCanvas2d(
  width: number,
  height: number,
): CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D | null {
  if (typeof document !== "undefined") {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (ctx) return ctx;
  }
  if (typeof OffscreenCanvas !== "undefined") {
    const oc = new OffscreenCanvas(width, height);
    const ctx = oc.getContext("2d", { willReadFrequently: true });
    if (ctx) return ctx;
  }
  return null;
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function fillSolidRgba(
  width: number,
  height: number,
  outerRgb: readonly [number, number, number],
  innerRgb: readonly [number, number, number],
  pad: number,
): Uint8Array {
  const out = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const inside =
        x >= pad && x < width - pad && y >= pad && y < height - pad;
      const rgb = inside ? innerRgb : outerRgb;
      const idx = (y * width + x) * 4;
      out[idx] = rgb[0];
      out[idx + 1] = rgb[1];
      out[idx + 2] = rgb[2];
      out[idx + 3] = 255;
    }
  }
  return out;
}

function wrapCanvasText(
  ctx: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D,
  text: string,
  maxWidth: number,
): string[] {
  const words = text.split(" ");
  const units = words.length === 1 ? Array.from(text) : words;
  const joiner = words.length === 1 ? "" : " ";
  const lines: string[] = [];
  let cur = "";
  for (const u of units) {
    const cand = cur ? `${cur}${joiner}${u}` : u;
    if (ctx.measureText(cand).width <= maxWidth || !cur) {
      cur = cand;
    } else {
      lines.push(cur);
      cur = u;
    }
  }
  if (cur) lines.push(cur);
  return lines;
}

/**
 * Render the large high-contrast Worker Mode instruction banner as RGBA pixels
 * matching `paxini_grip/rerun_ui.py::render_worker_banner`.
 */
export function renderWorkerBannerRgba(
  s: WorkerHudSnapshot,
  width = 1400,
  height = 190,
): RenderedRgbaImage {
  const kind: InstructionKind =
    s.feedbackKind === "success" ||
    s.feedbackKind === "error" ||
    s.feedbackKind === "warning"
      ? s.feedbackKind
      : s.instructionKind;
  const bg = BANNER_BG_RGB[kind] ?? BANNER_BG_RGB.action;

  const ctx = getCanvas2d(width, height);
  if (!ctx) {
    return {
      width,
      height,
      rgba: fillSolidRgba(width, height, INK_BG, bg, 8),
    };
  }

  ctx.fillStyle = `rgb(${INK_BG[0]}, ${INK_BG[1]}, ${INK_BG[2]})`;
  ctx.fillRect(0, 0, width, height);

  ctx.fillStyle = `rgb(${bg[0]}, ${bg[1]}, ${bg[2]})`;
  drawRoundedRect(ctx, 8, 8, width - 16, height - 16, 22);
  ctx.fill();

  const { headline, subParts } = workerBannerText(s);
  const sub = subParts.filter((p) => p && p !== headline).join("  ·  ");

  const fontStack =
    '"PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC", system-ui, -apple-system, sans-serif';
  const textMaxW = width - 80;
  // Vertical budget inside the rounded rect (8 px inset + 14 px breathing room).
  const budgetH = height - 16 - 28;

  // Fit headline (<= 2 lines) + sub-line (<= 2 lines) entirely inside the banner,
  // shrinking the headline first and then the sub-line so text never overflows.
  let size = 58;
  let subSize = 26;
  let lines: string[] = [headline];
  let subLines: string[] = [];
  const measure = () => {
    ctx.font = `700 ${size}px ${fontStack}`;
    lines = wrapCanvasText(ctx, headline, textMaxW);
    subLines = [];
    if (sub) {
      ctx.font = `500 ${subSize}px ${fontStack}`;
      subLines = wrapCanvasText(ctx, sub, textMaxW);
    }
    const headH = Math.min(lines.length, 2) * Math.round(size * 1.16);
    const subH = sub ? 6 + Math.min(subLines.length, 2) * Math.round(subSize * 1.25) : 0;
    return lines.length <= 2 && subLines.length <= 2 && headH + subH <= budgetH;
  };
  while (!measure()) {
    if (size > 32) size -= 2;
    else if (subSize > 18) subSize -= 1;
    else break;
  }
  lines = lines.slice(0, 2);
  if (subLines.length > 2) {
    subLines = subLines.slice(0, 2);
    subLines[1] = `${subLines[1].replace(/\s*\S{0,3}$/, "")}…`;
  }

  const lineStep = Math.round(size * 1.16);
  const subStep = Math.round(subSize * 1.25);
  const blockH = lines.length * lineStep + (subLines.length ? 6 + subLines.length * subStep : 0);
  let y = Math.max(8 + 10, Math.round((height - blockH) / 2));

  ctx.textBaseline = "top";
  ctx.fillStyle = "#ffffff";
  ctx.font = `700 ${size}px ${fontStack}`;
  for (const line of lines) {
    ctx.fillText(line, 40, y);
    y += lineStep;
  }
  if (subLines.length) {
    y += 6;
    ctx.font = `500 ${subSize}px ${fontStack}`;
    ctx.fillStyle = "#f0f6f4";
    for (const line of subLines) {
      ctx.fillText(line, 40, y);
      y += subStep;
    }
  }

  const data = ctx.getImageData(0, 0, width, height).data;
  return { width, height, rgba: new Uint8Array(data.buffer, data.byteOffset, data.byteLength) };
}

export interface TileStyleOptions {
  primary?: boolean;
  accent?: "mint" | "amber" | "red" | "slate" | "disabled";
  subtitle?: string;
  width?: number;
  height?: number;
}

const TILE_ACCENT_RGB: Record<
  NonNullable<TileStyleOptions["accent"]>,
  { fill: [number, number, number]; ink: string }
> = {
  mint: { fill: [112, 232, 190], ink: "#10262c" },
  amber: { fill: [212, 146, 36], ink: "#10262c" },
  red: { fill: [164, 58, 64], ink: "#ffffff" },
  slate: { fill: [49, 82, 99], ink: "#ffffff" },
  disabled: { fill: [35, 63, 67], ink: "#86a2a8" },
};

/**
 * Render one clickable Rerun Worker Mode control or language tile as RGBA pixels
 * matching `paxini_grip/rerun_ui.py::render_worker_control_tile`.
 */
export function renderWorkerControlTileRgba(
  label: string,
  opts?: TileStyleOptions,
): RenderedRgbaImage {
  const width = opts?.width ?? 320;
  const height = opts?.height ?? 96;
  const accent: NonNullable<TileStyleOptions["accent"]> = opts?.accent
    ? opts.accent
    : opts?.primary
      ? "mint"
      : "slate";
  const palette = TILE_ACCENT_RGB[accent];

  const ctx = getCanvas2d(width, height);
  if (!ctx) {
    return {
      width,
      height,
      rgba: fillSolidRgba(width, height, INK_BG, palette.fill, 5),
    };
  }

  ctx.fillStyle = `rgb(${INK_BG[0]}, ${INK_BG[1]}, ${INK_BG[2]})`;
  ctx.fillRect(0, 0, width, height);

  ctx.fillStyle = `rgb(${palette.fill[0]}, ${palette.fill[1]}, ${palette.fill[2]})`;
  drawRoundedRect(ctx, 5, 5, width - 10, height - 10, 16);
  ctx.fill();

  const fontStack =
    '"PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC", system-ui, -apple-system, sans-serif';
  let size = opts?.subtitle ? 26 : 32;
  ctx.font = `700 ${size}px ${fontStack}`;
  while (size > 15 && ctx.measureText(label).width > width - 30) {
    size -= 2;
    ctx.font = `700 ${size}px ${fontStack}`;
  }

  ctx.fillStyle = palette.ink;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  if (opts?.subtitle) {
    ctx.fillText(label, width / 2, height * 0.38);
    let subSize = 18;
    ctx.font = `500 ${subSize}px ${fontStack}`;
    while (subSize > 12 && ctx.measureText(opts.subtitle).width > width - 28) {
      subSize -= 1;
      ctx.font = `500 ${subSize}px ${fontStack}`;
    }
    ctx.globalAlpha = 0.88;
    ctx.fillText(opts.subtitle, width / 2, height * 0.72);
    ctx.globalAlpha = 1.0;
  } else {
    ctx.fillText(label, width / 2, height / 2);
  }

  const data = ctx.getImageData(0, 0, width, height).data;
  return { width, height, rgba: new Uint8Array(data.buffer, data.byteOffset, data.byteLength) };
}
