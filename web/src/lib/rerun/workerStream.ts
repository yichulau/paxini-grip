/**
 * Rerun WebViewer streaming controller for Worker Mode.
 *
 * Owns:
 *  - `LogChannel` lifecycle via `WebViewer.openChannel(...)`
 *  - Blueprint emission (`encodeWorkerBlueprint`) whenever fingers, language, or mode changes
 *  - Static fingertip dome shells (`Points3D`) & `SeriesLines`
 *  - Deduplicated HUD logging (`worker/banner`, `worker/status`, `worker/instruction`)
 *  - Token-swapping clickable control & language tiles (`worker/controls/<key>/<token>`)
 *  - Bounded-memory live tactile streaming:
 *      * Throttled to 20 Hz visual frame rate (raw capture stays full 91 Hz)
 *      * Viewer `memoryLimit` ("512MiB") evicts oldest chunks automatically
 *      * Clean recording/channel recycling every `maxVisualFramesPerSession` frames
 *        so multi-hour bakery shifts keep strictly flat browser memory
 */

import { computeContactMetrics } from "../capture/contact";
import type { CalibratedFrameSample } from "../capture/calibration";
import { t, type LanguageCode } from "../i18n";
import {
  FINGER_SERIES_PALETTE,
  buildFingerVisualPayload,
  buildFingertipDomeGeometry,
  fingerSlug,
  type DomeGeometry,
} from "./domeGeometry";
import {
  createRrdSession,
  type RrdEncoderSession,
  type WorkerBlueprintInput,
} from "./encoder";
import {
  formatWorkerInstructionMarkdown,
  formatWorkerStatusMarkdown,
  renderWorkerBannerRgba,
  renderWorkerControlTileRgba,
  type WorkerHudSnapshot,
} from "./hudRenderer";
import {
  WORKER_LANGUAGE_CONTROL_KEYS,
  buildControlTileSpecs,
  parseWorkerControlSelection,
  visibleControlKeys,
  type ControlTilesState,
  type SelectionItemLike,
  type WorkerActionKey,
} from "./workerControls";

export const RERUN_APP_ID = "paxini_worker_web";
export const RERUN_DEFAULT_MEMORY_LIMIT = "512MiB";
export const VISUAL_FRAME_INTERVAL_MS = 50; // 20 Hz visual stream (capture stays 91 Hz)
export const DEFAULT_MAX_VISUAL_FRAMES_PER_SESSION = 18_000; // ~15 min @ 20 Hz before clean recycle

export interface LogChannelLike {
  readonly ready: boolean;
  sendRrd(rrdBytes: Uint8Array): void;
  close(): void;
}

export interface WebViewerLike {
  readonly ready: boolean;
  openChannel(channelName?: string): LogChannelLike;
  close?(target: "current" | "all"): Promise<unknown>;
  overridePanelState?(
    panel: "top" | "blueprint" | "selection" | "time",
    state: "hidden" | "collapsed" | "expanded" | null,
  ): void;
}

export interface WorkerStreamOptions {
  viewer: WebViewerLike;
  createSession?: (appId: string, recordingId: string) => RrdEncoderSession;
  minFrameIntervalMs?: number;
  maxVisualFramesPerSession?: number;
  nowMs?: () => number;
}

function tileSignature(label: string, accent: string, subtitle?: string): string {
  return `${accent}\u0000${label}\u0000${subtitle ?? ""}`;
}

export class RerunWorkerStreamController {
  private readonly viewer: WebViewerLike;
  private readonly sessionFactory: (appId: string, recordingId: string) => RrdEncoderSession;
  private readonly minFrameIntervalMs: number;
  private readonly maxVisualFramesPerSession: number;
  private readonly nowMs: () => number;

  private channel: LogChannelLike | null = null;
  private session: RrdEncoderSession | null = null;
  private sessionCounter = 0;
  private sessionStartMs = 0;
  private lastTactileSendMs = -Infinity;
  private visualFramesInSession = 0;
  private totalRecycles = 0;
  private closed = false;

  private fingerSpecs: Array<{ name: string; slug: string }> = [];
  private domesByName = new Map<string, DomeGeometry>();
  private lastBlueprintSig = "";
  private lastHudTextSig = "";
  private lastBannerSig = "";
  private lastControlSpecsSig = "";
  private tileSigs = new Map<string, string>();
  private activeTilePaths = new Map<string, string>();
  private tileToken = 0;
  private lastMode: "real" | "demo" = "real";
  private lastLang: LanguageCode = "en";
  private lastSnapshot: WorkerHudSnapshot | null = null;
  private lastControlState: ControlTilesState | null = null;

  constructor(opts: WorkerStreamOptions) {
    this.viewer = opts.viewer;
    this.sessionFactory = opts.createSession ?? createRrdSession;
    this.minFrameIntervalMs = opts.minFrameIntervalMs ?? VISUAL_FRAME_INTERVAL_MS;
    this.maxVisualFramesPerSession =
      opts.maxVisualFramesPerSession ?? DEFAULT_MAX_VISUAL_FRAMES_PER_SESSION;
    this.nowMs = opts.nowMs ?? (() => performance.now());
  }

  get recyclesCount(): number {
    return this.totalRecycles;
  }

  get currentVisualFrameCount(): number {
    return this.visualFramesInSession;
  }

  get activeTilePathMap(): ReadonlyMap<string, string> {
    return this.activeTilePaths;
  }

  private elapsedSec(): number {
    return Math.max(0, (this.nowMs() - this.sessionStartMs) / 1000);
  }

  private sendBytes(bytes: Uint8Array): void {
    if (this.closed || !this.channel || !this.channel.ready) return;
    this.channel.sendRrd(bytes);
  }

  /**
   * Open a fresh Rerun channel & recording session.
   * Called on initial mount and during bounded-memory session recycling.
   */
  openFreshSession(): void {
    if (this.closed) return;
    this.teardownCurrentSession();

    this.sessionCounter += 1;
    const recordingId = `worker_session_${this.sessionCounter}_${Date.now()}`;
    this.session = this.sessionFactory(RERUN_APP_ID, recordingId);
    this.channel = this.viewer.openChannel(`paxini-worker-${this.sessionCounter}`);
    this.sessionStartMs = this.nowMs();
    this.visualFramesInSession = 0;
    this.lastTactileSendMs = -Infinity;
    this.lastBlueprintSig = "";
    this.lastHudTextSig = "";
    this.lastBannerSig = "";
    this.lastControlSpecsSig = "";
    this.tileSigs.clear();
    this.activeTilePaths.clear();

    this.sendBytes(this.session.encodeSessionInit());

    // Enforce collapsed chrome panels so the Worker Mode views fill the viewport
    try {
      this.viewer.overridePanelState?.("blueprint", "collapsed");
      this.viewer.overridePanelState?.("selection", "collapsed");
      this.viewer.overridePanelState?.("time", "collapsed");
    } catch {
      // Optional API on older/mocked viewers
    }
  }

  private teardownCurrentSession(): void {
    if (this.channel) {
      try {
        this.channel.close();
      } catch {
        // ignore close errors on shutdown
      }
      this.channel = null;
    }
    if (this.session) {
      try {
        this.session.free();
      } catch {
        // ignore free errors
      }
      this.session = null;
    }
  }

  /**
   * Recycle the recording channel when visual frame count reaches `maxVisualFramesPerSession`
   * so long shifts never accumulate unbounded chunks in browser WASM memory.
   */
  recycleSession(): void {
    if (this.closed) return;
    this.totalRecycles += 1;
    try {
      void this.viewer.close?.("current")?.catch(() => undefined);
    } catch {
      // ignore if viewer does not support close("current")
    }
    const prevFingers = this.fingerSpecs.map((f) => ({
      name: f.name,
      nTaxels: this.domesByName.get(f.name)?.count ?? 85,
    }));
    const prevSnapshot = this.lastSnapshot;
    const prevControlState = this.lastControlState;

    this.openFreshSession();
    if (prevFingers.length > 0) {
      this.configureFingers(
        prevFingers.map((f) => f.name),
        prevFingers[0].nTaxels,
      );
    }
    if (prevSnapshot && prevControlState) {
      this.syncHudAndControls(prevSnapshot, prevControlState);
    }
  }

  /**
   * Configure active fingertips (static 3D dome shells + SeriesLines styling) and
   * re-send the Worker Mode blueprint if the finger list changed.
   */
  configureFingers(fingerNames: readonly string[], nTaxelsPerFinger = 85): void {
    if (!this.session) this.openFreshSession();
    const specs = fingerNames.map((name) => ({ name, slug: fingerSlug(name) }));
    const sig = specs.map((s) => `${s.name}:${s.slug}:${nTaxelsPerFinger}`).join("|");
    const prevSig = this.fingerSpecs
      .map((s) => `${s.name}:${s.slug}:${this.domesByName.get(s.name)?.count ?? 85}`)
      .join("|");
    if (sig === prevSig && this.lastBlueprintSig !== "") {
      return;
    }

    this.fingerSpecs = specs;
    this.domesByName.clear();
    for (let idx = 0; idx < specs.length; idx++) {
      const { name, slug } = specs[idx];
      const dome = buildFingertipDomeGeometry(nTaxelsPerFinger);
      this.domesByName.set(name, dome);
      const col = FINGER_SERIES_PALETTE[idx % FINGER_SERIES_PALETTE.length];
      const label = `S${idx + 1} · ${name}`;
      if (this.session) {
        this.sendBytes(
          this.session.encodeSeriesLinesStatic(`signals/fz/${slug}`, label, col, 2.0),
        );
        this.sendBytes(
          this.session.encodeSeriesLinesStatic(`signals/shear/${slug}`, label, col, 1.6),
        );
        this.sendBytes(
          this.session.encodeSeriesLinesStatic(`signals/area/${slug}`, label, col, 1.6),
        );
        this.sendBytes(
          this.session.encodeShellPoints3DStatic(
            `sensor/${slug}/surface/shell`,
            dome.positions,
            [34, 72, 78],
            0.22,
          ),
        );
      }
    }

    // Force blueprint refresh to show the new 3D dome Spatial3DViews
    this.sendBlueprint(this.lastLang, this.lastMode, true);
  }

  sendBlueprint(lang: LanguageCode, mode: "real" | "demo", force = false): void {
    if (!this.session) this.openFreshSession();
    if (!this.session) return;
    this.lastLang = lang;
    this.lastMode = mode;

    const controlKeys = visibleControlKeys(mode);
    const bpInput: WorkerBlueprintInput = {
      app_title: t("app_title", lang),
      instruction_title: t("hud_instruction", lang),
      tactile_title: t("view_tactile", lang),
      worker_title: t("view_worker", lang),
      force_title: "Fz (N)",
      fingers: this.fingerSpecs,
      control_keys: controlKeys,
      language_keys: [...WORKER_LANGUAGE_CONTROL_KEYS],
      language_selection: false,
      banner: true,
    };

    const sig = JSON.stringify(bpInput);
    if (!force && sig === this.lastBlueprintSig) return;
    this.lastBlueprintSig = sig;
    this.sendBytes(this.session.encodeWorkerBlueprint(bpInput));
  }

  /**
   * Deduplicated update of `worker/status`, `worker/instruction`, `worker/banner`,
   * and all clickable control + language tiles.
   */
  syncHudAndControls(
    snapshot: WorkerHudSnapshot,
    controlState: ControlTilesState,
  ): void {
    if (!this.session) this.openFreshSession();
    if (!this.session) return;

    this.lastSnapshot = snapshot;
    this.lastControlState = controlState;

    // Update blueprint if language or demo/real mode changed
    this.sendBlueprint(snapshot.lang, snapshot.mode, false);

    const timeS = this.elapsedSec();

    // 1. Markdown instruction + status (deduplicated)
    const instrMd = formatWorkerInstructionMarkdown(snapshot);
    const statusMd = formatWorkerStatusMarkdown(snapshot);
    const textSig = `${instrMd}\u0000${statusMd}`;
    if (textSig !== this.lastHudTextSig) {
      this.lastHudTextSig = textSig;
      this.sendBytes(this.session.encodeTextDocument("worker/instruction", timeS, instrMd));
      this.sendBytes(this.session.encodeTextDocument("worker/status", timeS, statusMd));
    }

    // 2. Large high-contrast instruction banner image (deduplicated)
    const bannerSig = JSON.stringify([
      snapshot.lang,
      snapshot.instructionKey,
      snapshot.instructionParams,
      snapshot.instructionKind,
      snapshot.feedbackKind,
      snapshot.feedbackKey,
      snapshot.feedbackParams,
      snapshot.guidanceKey,
      snapshot.guidanceParams,
      snapshot.alerts,
      snapshot.languageSelection,
    ]);
    if (bannerSig !== this.lastBannerSig) {
      this.lastBannerSig = bannerSig;
      const img = renderWorkerBannerRgba(snapshot);
      this.sendBytes(
        this.session.encodeImage("worker/banner", timeS, img.width, img.height, img.rgba),
      );
    }

    // 3. Clickable control & language tiles (deduplicated per tile, so a click
    //    that only changes one or two tiles re-encodes just those RGBA images)
    const specs = buildControlTileSpecs(controlState);
    const ctrlSig = JSON.stringify(specs);
    if (ctrlSig !== this.lastControlSpecsSig) {
      this.lastControlSpecsSig = ctrlSig;
      for (const spec of specs) {
        const tileSig = tileSignature(spec.label, spec.accent, spec.subtitle);
        if (this.tileSigs.get(spec.key) === tileSig && this.activeTilePaths.has(spec.key)) {
          continue;
        }
        this.paintTile(spec.key, spec.label, spec.accent, spec.subtitle);
      }
    }
  }

  private paintTile(
    key: WorkerActionKey,
    label: string,
    accent: "mint" | "amber" | "red" | "slate" | "disabled",
    subtitle?: string,
  ): void {
    if (!this.session) return;
    const prev = this.activeTilePaths.get(key);
    if (prev) {
      this.sendBytes(this.session.encodeClearStatic(prev));
    }
    this.tileToken += 1;
    const nextPath = `worker/controls/${key}/${this.tileToken}`;
    const img = renderWorkerControlTileRgba(label, { accent, subtitle });
    this.sendBytes(
      this.session.encodeImageStatic(nextPath, img.width, img.height, img.rgba),
    );
    this.activeTilePaths.set(key, nextPath);
    this.tileSigs.set(key, tileSignature(label, accent, subtitle));
  }

  /**
   * Handle a Rerun `selection_change` event. If it matches a currently active tile,
   * immediately swaps that tile's entity path so repeated clicks work, and returns
   * the triggered `WorkerActionKey`.
   */
  handleSelectionChange(items: readonly SelectionItemLike[]): WorkerActionKey | null {
    const action = parseWorkerControlSelection(items, this.activeTilePaths);
    if (!action) return null;
    // Immediately force tile path swap so clicking the same tile twice always fires
    if (this.lastControlState) {
      const specs = buildControlTileSpecs(this.lastControlState);
      const spec = specs.find((s) => s.key === action);
      if (spec) {
        this.paintTile(spec.key, spec.label, spec.accent, spec.subtitle);
      }
    }
    return action;
  }

  /**
   * Push a calibrated tactile frame into Rerun (throttled to `minFrameIntervalMs`,
   * default 20 Hz; recycles session cleanly when `maxVisualFramesPerSession` is hit).
   * Returns `true` if a frame was encoded & sent, `false` if throttled/skipped.
   */
  pushTactileFrame(frame: CalibratedFrameSample): boolean {
    if (this.closed || !this.session || this.fingerSpecs.length === 0) return false;
    const now = this.nowMs();
    if (now - this.lastTactileSendMs < this.minFrameIntervalMs) {
      return false;
    }
    this.lastTactileSendMs = now;

    if (this.visualFramesInSession >= this.maxVisualFramesPerSession) {
      this.recycleSession();
      if (!this.session) return false;
    }

    const payloads = this.fingerSpecs.map(({ name, slug }) => {
      const dome = this.domesByName.get(name) ?? buildFingertipDomeGeometry(85);
      const force = frame.calibratedForcesN[name] ?? [0, 0, 0];
      const taxels = frame.calibratedTaxelsLsb[name] ?? [];
      const [areaMm2, _peakKpa, shearN] = computeContactMetrics(force, taxels);
      return buildFingerVisualPayload({
        slug,
        dome,
        fzN: force[2],
        shearN,
        areaMm2,
        taxelsLsb: taxels,
        showArrows: true,
      });
    });

    const bytes = this.session.encodeTactileFrame(this.elapsedSec(), payloads);
    this.sendBytes(bytes);
    this.visualFramesInSession += 1;
    return true;
  }

  dispose(): void {
    this.closed = true;
    this.teardownCurrentSession();
  }
}
