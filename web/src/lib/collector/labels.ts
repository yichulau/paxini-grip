/**
 * Worker label form validation, specimen numbering and secret hygiene.
 *
 * Mirrors desktop Worker Mode semantics (`paxini_grip/batch_collection.py`):
 * one accepted pinch == one physical bread specimen, numbered
 * `<batch_id>-S<0001>` and auto-incremented until the batch changes.
 */

import type { FreshnessLabel } from "../archive/schema";

export type CollectorTask = "freshness" | "product_identity";

export const COLLECTOR_TASKS: readonly CollectorTask[] = ["freshness", "product_identity"];

export interface LabelForm {
  task: CollectorTask;
  /** "" means not chosen / not verified. */
  freshness: FreshnessLabel | "";
  /** "" means not chosen. */
  productIdentity: string;
  batchId: string;
  operatorId: string;
}

const BATCH_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;
const OPERATOR_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;

/**
 * Returns translation keys for every problem in the label form (empty == ready).
 */
export function validateLabelForm(form: LabelForm): string[] {
  const problems: string[] = [];
  const batch = form.batchId.trim();
  const op = form.operatorId.trim();
  if (!batch) problems.push("web_label_required_batch");
  else if (!BATCH_ID_RE.test(batch)) problems.push("web_label_invalid_batch");
  if (!op) problems.push("web_label_required_operator");
  else if (!OPERATOR_ID_RE.test(op) || op.includes("@")) problems.push("web_label_invalid_operator");
  if (!form.productIdentity) problems.push("web_label_required_product");
  if (form.task === "freshness" && !form.freshness) problems.push("web_label_required_freshness");
  return problems;
}

/** Stable signature of every ground-truth field; recording pauses when it changes. */
export function labelSignature(form: LabelForm): string {
  return JSON.stringify([
    form.task,
    form.freshness,
    form.productIdentity,
    form.batchId.trim(),
    form.operatorId.trim(),
  ]);
}

/** Same format as `paxini_grip.batch_collection.specimen_id_for`. */
export function specimenIdFor(batchId: string, index: number): string {
  return `${batchId.trim()}-S${String(Math.max(1, Math.floor(index))).padStart(4, "0")}`;
}

/** Parse the 1-based specimen index from `<batch>-S0001`, or null when it doesn't match. */
export function parseSpecimenIndex(batchId: string, specimenId: string): number | null {
  const prefix = `${batchId.trim()}-S`;
  if (!specimenId.startsWith(prefix)) return null;
  const n = Number.parseInt(specimenId.slice(prefix.length), 10);
  return Number.isFinite(n) && n > 0 ? n : null;
}

/**
 * Next specimen index for a batch: one past the highest specimen already recorded
 * on this computer (buffered recordings) or remembered from earlier uploads.
 */
export function nextSpecimenIndex(
  batchId: string,
  knownSpecimenIds: readonly string[],
  rememberedNext?: number | null,
): number {
  let next = rememberedNext && rememberedNext > 0 ? Math.floor(rememberedNext) : 1;
  for (const sid of knownSpecimenIds) {
    const idx = parseSpecimenIndex(batchId, sid);
    if (idx !== null && idx + 1 > next) next = idx + 1;
  }
  return next;
}

/**
 * True when the value looks like a third-party API token (Hugging Face, OpenAI,
 * Google, GitHub). Workers must only ever enter the upload access secret.
 */
export function looksLikeForeignToken(secret: string): boolean {
  return /^(hf_|sk-|AIza|ghp_|gho_|github_pat_)/.test(secret.trim());
}

export function humanizeSlug(slug: string): string {
  const s = slug.replace(/_/g, " ").trim();
  return s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
}
