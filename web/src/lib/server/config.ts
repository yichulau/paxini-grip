/**
 * Fail-closed server configuration for the Vercel upload backend.
 *
 * The Hugging Face write token lives strictly in server-side Vercel Environment
 * Variables (`PAXINI_HF_WRITE_TOKEN`, NEVER `NEXT_PUBLIC_*`). If required env
 * vars are missing or placeholders, every upload endpoint fails closed with HTTP 503.
 */

export const DEFAULT_PUBLIC_DATASET_REPO =
  "YiChuLau/paxini-paper-bag-tactile-91hz";

export const MAX_UPLOAD_BODY_BYTES = 4 * 1024 * 1024; // 4.0 MiB (< Vercel's ~4.5 MB limit)

export interface ServerUploadConfig {
  hfWriteToken: string;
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
    datasetRepo,
    datasetAllowlist: rawAllowlist,
    hfHubBaseUrl,
  };
}
