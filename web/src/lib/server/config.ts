/**
 * Fail-closed server configuration & optional timing-safe access-secret verification
 * for the Vercel upload backend.
 *
 * All secrets live strictly in server-side Vercel Environment Variables
 * (NEVER `NEXT_PUBLIC_*`). If required env vars (`PAXINI_HF_WRITE_TOKEN`) are
 * missing or placeholders, every upload endpoint fails closed with HTTP 503.
 * `PAXINI_UPLOAD_ACCESS_SECRET` is optional: when unset/empty, uploads are
 * accepted without a password; when set, every upload request must present it.
 */

import { createHash, timingSafeEqual } from "node:crypto";

export const DEFAULT_PUBLIC_DATASET_REPO =
  "YiChuLau/paxini-paper-bag-tactile-91hz";

export const MAX_UPLOAD_BODY_BYTES = 4 * 1024 * 1024; // 4.0 MiB (< Vercel's ~4.5 MB limit)

export interface ServerUploadConfig {
  hfWriteToken: string;
  uploadAccessSecret: string | null;
  datasetRepo: string;
  datasetAllowlist: string[];
  hfHubBaseUrl: string;
}

export class ServerConfigError extends Error {
  readonly missingVars: string[];
  constructor(message: string, missingVars: string[] = []) {
    super(message);
    this.name = "ServerConfigError";
    this.missingVars = missingVars;
  }
}

function isPlaceholderOrEmpty(val: string | undefined): boolean {
  const s = (val ?? "").trim();
  if (!s) return true;
  const low = s.toLowerCase();
  return (
    low.startsWith("paste_") ||
    low.startsWith("your_") ||
    low.startsWith("replace_") ||
    low === "changeme" ||
    low.startsWith("<")
  );
}

/**
 * Load and validate server upload environment variables fail-closed.
 */
export function loadServerUploadConfig(
  env: Record<string, string | undefined> = process.env,
): ServerUploadConfig {
  const missing: string[] = [];

  const hfWriteToken = (env.PAXINI_HF_WRITE_TOKEN ?? "").trim();
  if (isPlaceholderOrEmpty(hfWriteToken) || hfWriteToken.length < 10) {
    missing.push("PAXINI_HF_WRITE_TOKEN");
  }

  const rawUploadAccessSecret = (env.PAXINI_UPLOAD_ACCESS_SECRET ?? "").trim();
  let uploadAccessSecret: string | null = null;
  if (rawUploadAccessSecret.length > 0) {
    if (
      isPlaceholderOrEmpty(rawUploadAccessSecret) ||
      rawUploadAccessSecret.length < 12
    ) {
      missing.push("PAXINI_UPLOAD_ACCESS_SECRET");
    } else {
      uploadAccessSecret = rawUploadAccessSecret;
    }
  }

  if (missing.length > 0) {
    throw new ServerConfigError(
      `Upload endpoint misconfigured (fail-closed): missing or invalid server environment variable(s): ${missing.join(", ")}`,
      missing,
    );
  }

  const datasetRepo = (
    env.PAXINI_HF_DATASET_REPO?.trim() || DEFAULT_PUBLIC_DATASET_REPO
  ).trim();

  const rawAllowlist = (
    env.PAXINI_HF_DATASET_ALLOWLIST?.trim() || DEFAULT_PUBLIC_DATASET_REPO
  )
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);

  const allowLower = new Set(rawAllowlist.map((s) => s.toLowerCase()));
  if (!allowLower.has(datasetRepo.toLowerCase())) {
    throw new ServerConfigError(
      `Upload endpoint misconfigured (fail-closed): PAXINI_HF_DATASET_REPO=${datasetRepo} is not in PAXINI_HF_DATASET_ALLOWLIST`,
      ["PAXINI_HF_DATASET_REPO"],
    );
  }

  const hfHubBaseUrl = (
    env.PAXINI_HF_HUB_BASE_URL?.trim() || "https://huggingface.co"
  ).replace(/\/+$/, "");

  return {
    hfWriteToken,
    uploadAccessSecret,
    datasetRepo,
    datasetAllowlist: rawAllowlist,
    hfHubBaseUrl,
  };
}

/**
 * Extract bearer token or `X-Paxini-Access-Secret` header from a request.
 */
export function extractPresentedSecret(headers: Headers): string | null {
  const auth = headers.get("authorization") ?? "";
  const match = auth.match(/^Bearer\s+(.+)$/i);
  if (match && match[1].trim()) {
    return match[1].trim();
  }
  const alt = headers.get("x-paxini-access-secret") ?? "";
  if (alt.trim()) {
    return alt.trim();
  }
  return null;
}

/**
 * Constant-time access secret comparison via SHA-256 digests so length mismatches
 * never leak timing information.
 */
export function verifyAccessSecret(
  presented: string | null | undefined,
  expected: string,
): boolean {
  if (!presented || !expected) return false;
  const a = createHash("sha256").update(presented, "utf8").digest();
  const b = createHash("sha256").update(expected, "utf8").digest();
  return timingSafeEqual(a, b);
}
