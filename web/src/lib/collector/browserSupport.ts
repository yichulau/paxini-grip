/**
 * Browser capability checks for the worker collector.
 *
 * The glove needs the Web Serial API, which only desktop Chromium browsers
 * (Chrome, Edge) expose, and only on secure origins (https:// or localhost).
 */

export interface BrowserSupport {
  webSerial: boolean;
  secureContext: boolean;
  indexedDb: boolean;
  mobile: boolean;
}

export function detectBrowserSupport(
  env: {
    navigator?: unknown;
    isSecureContext?: boolean;
    indexedDB?: unknown;
  } = globalThis as unknown as Record<string, unknown>,
): BrowserSupport {
  const nav = (env.navigator ?? {}) as {
    serial?: unknown;
    userAgent?: string;
    userAgentData?: { mobile?: boolean };
  };
  const ua = typeof nav.userAgent === "string" ? nav.userAgent : "";
  const mobile =
    nav.userAgentData?.mobile === true || /Android|iPhone|iPad|iPod|Mobile/i.test(ua);
  return {
    webSerial: Boolean(nav.serial),
    secureContext: env.isSecureContext !== false,
    indexedDb: Boolean(env.indexedDB),
    mobile,
  };
}

/** Translation key explaining why the glove cannot be used here, or null when it can. */
export function gloveUnsupportedReasonKey(s: BrowserSupport): string | null {
  if (s.mobile) return "web_unsupported_mobile";
  if (!s.secureContext) return "web_insecure_context";
  if (!s.webSerial) return "web_browser_unsupported";
  return null;
}
