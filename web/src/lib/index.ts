/**
 * Public client-safe barrel export for the Paxini Grip Web Collector.
 *
 * Phase 2 frontend UX imports from `@/lib` (or subpaths `@/lib/protocol`,
 * `@/lib/capture`, `@/lib/archive`, `@/lib/storage`, `@/lib/upload`, `@/lib/i18n`).
 * Server-only modules live strictly under `@/lib/server`.
 */

export * from "./protocol";
export * from "./capture";
export * from "./archive";
export * from "./storage";
export * from "./upload";
export * from "./i18n";
export * from "./collector";
export * from "./rerun";
