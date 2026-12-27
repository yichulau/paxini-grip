/**
 * Clickable Rerun Worker Mode tile definitions, `selection_change` parser,
 * and pure cycling helpers for in-Rerun controls.
 *
 * Matches desktop `paxini_grip/rerun_ui.py::WorkerRerunHud`:
 * each tile lives at `worker/controls/<actionKey>/<token>`. When clicked,
 * Rerun emits a `selection_change` event with `entityPath = "/worker/controls/<actionKey>/<token>"`.
 * The controller immediately clears the old token path and logs a fresh
 * `worker/controls/<actionKey>/<token+1>` image so repeated clicks on the
 * same tile always register as a fresh entity selection.
 */

import { FRESHNESS_LABELS, KNOWN_PRODUCT_IDENTITIES, type FreshnessLabel } from "../archive/schema";
import { humanizeSlug, type CollectorTask } from "../collector/labels";
import { t, type LanguageCode } from "../i18n";
import { DESKTOP_LANGUAGE_ORDER, type TileStyleOptions } from "./hudRenderer";

export const WORKER_ACTION_KEYS = [
  "calibrate",
  "record",
  "undo",
  "task",
  "condition",
  "product",
] as const;

export const DEMO_ACTION_KEYS = ["sim_soft", "sim_firm"] as const;

export const WORKER_LANGUAGE_CONTROL_KEYS = [
  "lang_id",
  "lang_en",
  "lang_zh",
  "lang_ms",
] as const;

export type WorkerActionKey =
  | (typeof WORKER_ACTION_KEYS)[number]
  | (typeof DEMO_ACTION_KEYS)[number]
  | (typeof WORKER_LANGUAGE_CONTROL_KEYS)[number];

export interface SelectionItemLike {
  type: string;
  entityPath?: string;
  entity_path?: string;
}

/**
 * Parse a Rerun `selection_change` event's items into a `WorkerActionKey`,
 * matching ONLY currently-active tile entity paths so stale/cleared paths
 * or repeated notifications for the same token never double-trigger.
 */
export function parseWorkerControlSelection(
  items: readonly SelectionItemLike[],
  activePathsByKey: ReadonlyMap<string, string>,
): WorkerActionKey | null {
  if (items.length !== 1) return null;
  const item = items[0];
  if (item.type !== "entity") return null;
  const rawPath = (item.entityPath ?? item.entity_path ?? "").replace(/^\/+|\/+$/g, "");
  if (!rawPath.startsWith("worker/controls/")) return null;
  const parts = rawPath.split("/");
  if (parts.length < 3) return null;
  const key = parts[2];
  const expected = activePathsByKey.get(key);
  if (!expected || expected.replace(/^\/+|\/+$/g, "") !== rawPath) {
    return null;
  }
  return key as WorkerActionKey;
}

export function languageCodeForControlKey(key: WorkerActionKey): LanguageCode | null {
  switch (key) {
    case "lang_id":
      return "id";
    case "lang_en":
      return "en";
    case "lang_zh":
      return "zh";
    case "lang_ms":
      return "ms";
    default:
      return null;
  }
}

export function nextCollectorTask(current: CollectorTask): CollectorTask {
  return current === "freshness" ? "product_identity" : "freshness";
}

export function nextFreshnessLabel(
  current: FreshnessLabel | "",
  task: CollectorTask,
): FreshnessLabel | "" {
  const list: readonly (FreshnessLabel | "")[] =
    task === "freshness"
      ? FRESHNESS_LABELS
      : (["", ...FRESHNESS_LABELS] as const);
  const idx = list.indexOf(current);
  return list[(idx + 1) % list.length];
}

export function nextProductIdentity(current: string): string {
  const idx = KNOWN_PRODUCT_IDENTITIES.indexOf(
    current as (typeof KNOWN_PRODUCT_IDENTITIES)[number],
  );
  return KNOWN_PRODUCT_IDENTITIES[(idx + 1) % KNOWN_PRODUCT_IDENTITIES.length];
}

export interface ControlTileSpec {
  key: WorkerActionKey;
  label: string;
  subtitle?: string;
  accent: NonNullable<TileStyleOptions["accent"]>;
}

export interface ControlTilesState {
  lang: LanguageCode;
  mode: "real" | "demo";
  connected: boolean;
  calibrationReady: boolean;
  calibrating: boolean;
  canRecord: boolean;
  recordingArmed: boolean;
  canUndo: boolean;
  pinchActive: boolean;
  task: CollectorTask;
  freshness: FreshnessLabel | "";
  productIdentity: string;
}

/**
 * Compute visible control keys for the Worker Mode blueprint.
 */
export function visibleControlKeys(mode: "real" | "demo"): WorkerActionKey[] {
  return mode === "demo"
    ? [...WORKER_ACTION_KEYS, ...DEMO_ACTION_KEYS]
    : [...WORKER_ACTION_KEYS];
}

/**
 * Compute localized labels & visual accents for all Worker Mode clickable Rerun tiles.
 */
export function buildControlTileSpecs(state: ControlTilesState): ControlTileSpec[] {
  const { lang } = state;
  const specs: ControlTileSpec[] = [];

  // 1. Calibrate / Recalibrate
  specs.push({
    key: "calibrate",
    label: state.calibrationReady
      ? t("button_recalibrate", lang)
      : t("web_step_calibrate", lang),
    subtitle: state.calibrating
      ? t("status_cal_calibrating", lang)
      : state.calibrationReady
        ? t("status_cal_ready", lang)
        : t("status_cal_required", lang),
    accent:
      !state.connected || state.calibrating || state.pinchActive
        ? "disabled"
        : state.calibrationReady
          ? "slate"
          : "mint",
  });

  // 2. Start Recording / Pause
  specs.push({
    key: "record",
    label: state.recordingArmed
      ? t("button_pause", lang)
      : t("web_start_recording", lang),
    subtitle: state.recordingArmed
      ? t("web_recording_on", lang)
      : t("status_paused", lang),
    accent: state.recordingArmed
      ? "amber"
      : state.canRecord
        ? "mint"
        : "disabled",
  });

  // 3. Undo
  specs.push({
    key: "undo",
    label: t("button_undo", lang),
    accent: state.canUndo ? "red" : "disabled",
  });

  // 4. Task cycle tile
  specs.push({
    key: "task",
    label: t("hud_task", lang),
    subtitle: t(`web_task_${state.task}`, lang),
    accent: state.pinchActive ? "disabled" : "slate",
  });

  // 5. Verified condition cycle tile
  specs.push({
    key: "condition",
    label: t("hud_condition", lang),
    subtitle: state.freshness
      ? t(`condition_${state.freshness}`, lang)
      : t("web_choose", lang),
    accent: state.pinchActive
      ? "disabled"
      : state.task === "freshness" && !state.freshness
        ? "amber"
        : "slate",
  });

  // 6. Product SKU cycle tile
  specs.push({
    key: "product",
    label: t("hud_product", lang),
    subtitle: state.productIdentity
      ? humanizeSlug(state.productIdentity)
      : t("web_choose", lang),
    accent: state.pinchActive
      ? "disabled"
      : !state.productIdentity
        ? "amber"
        : "slate",
  });

  // 7. Demo simulated pinch tiles (only in demo mode)
  if (state.mode === "demo") {
    specs.push({
      key: "sim_soft",
      label: t("web_simulate_soft", lang),
      accent: state.recordingArmed ? "mint" : "disabled",
    });
    specs.push({
      key: "sim_firm",
      label: t("web_simulate_firm", lang),
      accent: state.recordingArmed ? "amber" : "disabled",
    });
  }

  // 8. Persistent native-name direct-select language tiles
  for (const code of DESKTOP_LANGUAGE_ORDER) {
    specs.push({
      key: `lang_${code}` as WorkerActionKey,
      label: t("language_name", code),
      accent: code === lang ? "mint" : "slate",
    });
  }

  return specs;
}
