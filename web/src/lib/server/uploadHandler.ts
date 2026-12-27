/**
 * Pure request handler for `POST /api/upload` and `GET /api/health`.
 *
 * Separated from Next.js route wrappers so it can be unit- and integration-tested
 * directly in Vitest with mocked `env` and `fetchImpl` (never touching real HF).
 */

import {
  ArchiveValidationError,
  validateShiftArchiveBytes,
} from "./archiveValidator";
import {
  MAX_UPLOAD_BODY_BYTES,
  ServerConfigError,
  extractPresentedSecret,
  loadServerUploadConfig,
  verifyAccessSecret,
} from "./config";
import { HfDatasetHubClient, HfHubError } from "./hfHubClient";

export interface UploadHandlerDeps {
  env?: Record<string, string | undefined>;
  fetchImpl?: typeof fetch;
}

export async function handleUploadRequest(
  request: Request,
  deps?: UploadHandlerDeps,
): Promise<{ status: number; body: Record<string, unknown> }> {
  // 1. Fail closed if server environment variables are missing/invalid
  let config;
  try {
    config = loadServerUploadConfig(deps?.env ?? process.env);
  } catch (err) {
    if (err instanceof ServerConfigError) {
      return {
        status: 503,
        body: {
          ok: false,
          code: "server_misconfigured",
          error:
            "Upload service is not configured on the server. Set PAXINI_HF_WRITE_TOKEN in Vercel.",
        },
      };
    }
    throw err;
  }

  // 2. Authenticate caller with timing-safe access secret check when configured
  if (config.uploadAccessSecret !== null) {
    const presented = extractPresentedSecret(request.headers);
    if (!verifyAccessSecret(presented, config.uploadAccessSecret)) {
      return {
        status: 401,
        body: {
          ok: false,
          code: "unauthorized",
          error: "Invalid or missing upload access secret.",
        },
      };
    }
  }

  // 3. Enforce Vercel-safe body size limit before reading unbounded payloads
  const declaredLen = Number(request.headers.get("content-length") ?? "0");
  if (Number.isFinite(declaredLen) && declaredLen > MAX_UPLOAD_BODY_BYTES) {
    return {
      status: 413,
      body: {
        ok: false,
        code: "payload_too_large",
        error: `Upload exceeds maximum single-part size (${MAX_UPLOAD_BODY_BYTES} bytes).`,
      },
    };
  }

  let zipBytes: Uint8Array;
  try {
    const ab = await request.arrayBuffer();
    zipBytes = new Uint8Array(ab);
  } catch {
    return {
      status: 400,
      body: {
        ok: false,
        code: "invalid_body",
        error: "Could not read upload body.",
      },
    };
  }

  // 4. Authoritative server-side archive inspection (mock blocking, provenance, zip & npz validity)
  let validated;
  try {
    validated = validateShiftArchiveBytes(zipBytes, {
      dateUtcHeader: request.headers.get("x-paxini-date-utc"),
      shiftIdHeader: request.headers.get("x-paxini-shift-id"),
      expectedZipSha256: request.headers.get("x-paxini-zip-sha256"),
      maxBodyBytes: MAX_UPLOAD_BODY_BYTES,
    });
  } catch (err) {
    if (err instanceof ArchiveValidationError) {
      return {
        status: err.statusCode,
        body: {
          ok: false,
          code: err.code,
          error: err.message,
        },
      };
    }
    throw err;
  }

  // 5. Atomic non-overwriting commit to Hugging Face dataset repo
  const client = new HfDatasetHubClient({
    token: config.hfWriteToken,
    repoId: config.datasetRepo,
    baseUrl: config.hfHubBaseUrl,
    fetchImpl: deps?.fetchImpl,
  });

  try {
    const result = await client.uploadShiftZipAtomic(validated);
    return {
      status: 200,
      body: {
        ok: true,
        ...result,
      },
    };
  } catch (err) {
    if (err instanceof ArchiveValidationError) {
      return {
        status: err.statusCode,
        body: { ok: false, code: err.code, error: err.message },
      };
    }
    if (err instanceof HfHubError) {
      // Never forward upstream HF 401/403/404 as client auth/not-found errors —
      // map them to 502 with a safe, non-secret server-configuration message.
      if (
        err.statusCode === 401 ||
        err.statusCode === 403 ||
        err.statusCode === 404
      ) {
        return {
          status: 502,
          body: {
            ok: false,
            code: "hf_hub_error",
            error:
              "Upstream dataset storage rejected server credentials or repository access. Ask your supervisor to check the server configuration.",
          },
        };
      }
      const mappedStatus =
        err.statusCode === 409
          ? 409
          : err.statusCode >= 500 && err.statusCode < 600
            ? err.statusCode
            : 502;
      return {
        status: mappedStatus,
        body: { ok: false, code: "hf_hub_error", error: err.message },
      };
    }
    return {
      status: 500,
      body: {
        ok: false,
        code: "internal_error",
        error: "Unexpected upload error",
      },
    };
  }
}

export function handleHealthRequest(
  env: Record<string, string | undefined> = process.env,
): { status: number; body: Record<string, unknown> } {
  try {
    const cfg = loadServerUploadConfig(env);
    return {
      status: 200,
      body: {
        ok: true,
        configured: true,
        datasetRepo: cfg.datasetRepo,
        maxUploadBytes: MAX_UPLOAD_BODY_BYTES,
      },
    };
  } catch (err) {
    const missing = err instanceof ServerConfigError ? err.missingVars : [];
    return {
      status: 503,
      body: {
        ok: false,
        configured: false,
        missingEnvVars: missing,
      },
    };
  }
}
