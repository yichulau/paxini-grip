/**
 * Map low-level Web Serial / upload failures to actionable worker messages.
 */

import type { UploadFailureKind } from "../upload/client";

export interface MessageRef {
  key: string;
  params?: Record<string, string | number>;
}

export function describeConnectError(err: unknown): MessageRef {
  const name = err && typeof err === "object" && "name" in err ? String((err as { name: unknown }).name) : "";
  const message = err instanceof Error ? err.message : String(err);
  if (name === "NotFoundError" || /no port selected/i.test(message)) {
    return { key: "web_err_no_port_selected" };
  }
  if (name === "SecurityError" || /permission|not allowed/i.test(message)) {
    return { key: "web_err_permission" };
  }
  if (name === "InvalidStateError" || /already open/i.test(message) || /failed to open serial port/i.test(message)) {
    return { key: "web_err_port_busy" };
  }
  if (/timed out waiting|stream closed while waiting/i.test(message)) {
    return { key: "web_err_no_response" };
  }
  if (/zero active fingertips/i.test(message)) {
    return { key: "web_err_no_fingers" };
  }
  if (/not supported/i.test(message)) {
    return { key: "web_browser_unsupported" };
  }
  return { key: "web_err_generic", params: { message } };
}

export function uploadFailureKey(kind: UploadFailureKind): string {
  switch (kind) {
    case "auth":
      return "web_upload_err_auth";
    case "server_not_configured":
      return "web_upload_err_server";
    case "hf_upstream":
      return "web_upload_err_hf_upstream";
    case "too_large":
      return "web_upload_err_too_large";
    case "network":
      return "web_upload_err_offline";
    case "rejected":
      return "web_upload_err_rejected";
    default:
      return "web_upload_err_generic";
  }
}
