"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { WebViewer, type WebViewerOptions } from "@rerun-io/web-viewer";
import {
  RERUN_DEFAULT_MEMORY_LIMIT,
  RerunWorkerStreamController,
  computeContactMetrics,
  ensureRrdEncoderReady,
  t,
  type CalBadgeStatus,
  type ControlTilesState,
  type GloveBadgeStatus,
  type InstructionKind,
  type LiveFingerMetricRow,
  type SyncBadgeStatus,
  type WorkerHudSnapshot,
} from "@/lib";
import { useCollector, type Collector } from "./collector/useCollector";

type Tr = (key: string, params?: Record<string, string | number>) => string;

function deriveInstruction(c: Collector): {
  key: string;
  kind: InstructionKind;
  guidanceKey: string | null;
} {
  const conn = c.connection.kind;
  if (conn === "lost" || conn === "reconnecting") {
    return { key: "reconnecting_glove", kind: "warning", guidanceKey: null };
  }
  if (conn !== "connected") {
    return { key: "connect_glove", kind: "action", guidanceKey: null };
  }
  if (c.calibration?.status === "calibrating") {
    return { key: "hold_hand_open", kind: "action", guidanceKey: null };
  }
  if (!c.calibrationReady) {
    const guidance =
      c.calibration?.status === "refused_under_load"
        ? "alert_recalibration_refused_under_load"
        : c.calibration?.status === "hand_moved"
          ? "hand_moved_retry"
          : null;
    return { key: "web_calibrate_needed", kind: "action", guidanceKey: guidance };
  }
  if (c.labelProblems.length > 0) {
    return { key: "web_labels_needed", kind: "warning", guidanceKey: c.labelProblems[0] };
  }
  if (c.recording !== "armed") {
    return { key: "web_press_start", kind: "info", guidanceKey: null };
  }
  if (c.pinchPhase === "contact") {
    return { key: "hold_pinch", kind: "action", guidanceKey: null };
  }
  if (c.pinchPhase === "releasing" || c.pinchPhase === "post_recovery") {
    return { key: "release_bread", kind: "success", guidanceKey: null };
  }
  return { key: "pinch_bread", kind: "action", guidanceKey: null };
}

function deriveGloveStatus(c: Collector): GloveBadgeStatus {
  if (c.connection.kind === "connected") return "connected";
  if (c.connection.kind === "lost" || c.connection.kind === "reconnecting") {
    return "reconnecting";
  }
  return "disconnected";
}

function deriveCalStatus(c: Collector): CalBadgeStatus {
  const st = c.calibration?.status;
  if (st === "calibrating") return "calibrating";
  if (st === "drift_warning") return "drift_warning";
  if (c.calibrationReady) return "ready";
  return "required";
}

function deriveSyncStatus(c: Collector): SyncBadgeStatus {
  if (c.mode === "demo") return "disabled";
  if (c.uploading) return "syncing";
  if (c.uploadNotice?.tone === "error") return "error";
  if (c.realRows.length > 0) return "queued_offline";
  if (c.service.kind === "ready") return "synced";
  return "disabled";
}

function buildHudSnapshot(c: Collector): WorkerHudSnapshot {
  const instr = deriveInstruction(c);
  const names =
    c.connection.kind === "connected" ? c.connection.info.fingerNames : [];
  const liveMetrics: LiveFingerMetricRow[] = names.map((name) => {
    const force = c.liveFrame?.calibratedForcesN[name] ?? [0, 0, 0];
    const taxels = c.liveFrame?.calibratedTaxelsLsb[name] ?? [];
    const [areaMm2, peakKpa, shearN] = computeContactMetrics(force, taxels);
    return { name, fzN: force[2], shearN, areaMm2, peakKpa };
  });

  let feedbackKind: WorkerHudSnapshot["feedbackKind"] = "";
  let feedbackKey: string | null = null;
  let feedbackParams: Record<string, string | number> | undefined;

  if (c.notice) {
    feedbackKind = c.notice.tone;
    feedbackKey = c.notice.msg.key;
    feedbackParams = c.notice.msg.params;
  } else if (c.lastResult?.kind === "accepted") {
    feedbackKind = "success";
    feedbackKey = "sample_recorded";
  } else if (c.lastResult?.kind === "rejected") {
    feedbackKind = "error";
    feedbackKey = c.lastResult.reasonKey ?? "sample_rejected";
  } else if (c.lastResult?.kind === "interrupted") {
    feedbackKind = "warning";
    feedbackKey = "web_pinch_interrupted";
  }

  const alerts: string[] = [];
  if (c.streamWarning) alerts.push(c.streamWarning.key);
  if (c.storageError) alerts.push("web_storage_unavailable");

  return {
    lang: c.lang,
    mode: c.mode,
    instructionKey: instr.key,
    instructionKind: instr.kind,
    feedbackKind,
    feedbackKey,
    feedbackParams,
    guidanceKey: instr.guidanceKey,
    alerts,
    gloveStatus: deriveGloveStatus(c),
    calibrationStatus: deriveCalStatus(c),
    firmware:
      c.connection.kind === "connected" ? c.connection.info.firmware : "",
    measuredHz: c.measuredHz,
    task: c.form.task,
    productIdentity: c.form.productIdentity,
    batchId: c.form.batchId,
    operatorId: c.form.operatorId,
    verifiedCondition: c.form.freshness,
    nextSpecimenId: c.nextSpecimenId,
    accepted: c.counts.accepted,
    rejected: c.counts.rejected,
    syncStatus: deriveSyncStatus(c),
    syncPending: c.realRows.length,
    demoCount: c.demoRows.length,
    recordingArmed: c.recording === "armed",
    pinchPhase: c.pinchPhase,
    labelProblems: c.labelProblems,
    liveMetrics,
    lastPinch: c.lastResult
      ? c.lastResult.kind === "accepted"
        ? {
            kind: "accepted",
            specimenId: c.lastResult.specimenId,
            peakFzN: c.lastResult.peakFzN,
            crackleDrops: c.lastResult.crackleDrops,
            maxShearN: c.lastResult.maxShearN,
            maxAreaMm2: c.lastResult.maxAreaMm2,
            maxPeakKpa: c.lastResult.maxPeakKpa,
            contactDurationS: c.lastResult.contactDurationS,
          }
        : c.lastResult.kind === "rejected"
          ? { kind: "rejected", reasonKey: c.lastResult.reasonKey }
          : { kind: "interrupted" }
      : null,
    shiftId: c.shiftId,
  };
}

/**
 * Rerun's renderer (wgpu) needs WebGPU or WebGL 2. Probe once before mounting so a
 * worker on a locked-down / GPU-disabled browser gets an actionable message instead
 * of a blank stage.
 */
function hasRerunGraphicsSupport(): boolean {
  if (typeof navigator !== "undefined" && "gpu" in navigator && navigator.gpu) return true;
  try {
    const probe = document.createElement("canvas");
    const gl = probe.getContext("webgl2");
    if (!gl) return false;
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    return true;
  } catch {
    return false;
  }
}

const NO_GPU_ERROR = "no_webgpu_or_webgl2";

function buildControlState(c: Collector): ControlTilesState {
  return {
    lang: c.lang,
    mode: c.mode,
    connected: c.connection.kind === "connected",
    calibrationReady: c.calibrationReady,
    calibrating: c.calibration?.status === "calibrating",
    canRecord: c.canRecord,
    recordingArmed: c.recording === "armed",
    canUndo: c.canUndo,
    pinchActive: c.pinchPhase !== "idle",
    task: c.form.task,
    freshness: c.form.freshness,
    productIdentity: c.form.productIdentity,
  };
}

export function RerunWorkerShell() {
  const c = useCollector();
  const tr: Tr = (key, params) => t(key, c.lang, params);

  const viewerMountRef = useRef<HTMLDivElement | null>(null);
  const streamCtrlRef = useRef<RerunWorkerStreamController | null>(null);
  const actionHandlerRef = useRef(c.handleWorkerAction);
  actionHandlerRef.current = c.handleWorkerAction;

  const [rerunStatus, setRerunStatus] = useState<"loading" | "ready" | "error">("loading");
  const [rerunError, setRerunError] = useState<string | null>(null);

  const hudSnapshot = useMemo(() => buildHudSnapshot(c), [c]);
  const controlState = useMemo(() => buildControlState(c), [c]);
  const latestHudRef = useRef({ hudSnapshot, controlState });
  latestHudRef.current = { hudSnapshot, controlState };

  // Mount full-screen @rerun-io/web-viewer and WASM RRD encoder once
  useEffect(() => {
    let cancelled = false;
    let viewer: WebViewer | null = null;
    let ctrl: RerunWorkerStreamController | null = null;
    const mountEl = viewerMountRef.current;
    if (!mountEl) return;

    void (async () => {
      try {
        if (!hasRerunGraphicsSupport()) throw new Error(NO_GPU_ERROR);
        await ensureRrdEncoderReady();
        if (cancelled) return;

        viewer = new WebViewer();
        const startOpts: WebViewerOptions = {
          hideWelcomeScreen: true,
          memoryLimit: RERUN_DEFAULT_MEMORY_LIMIT,
          analytics: "off",
          checkForUpdatesOnStartup: false,
          theme: "dark",
          width: "100%",
          height: "100%",
        };

        await viewer.start(null, mountEl, startOpts);
        if (cancelled) {
          viewer.stop();
          return;
        }

        ctrl = new RerunWorkerStreamController({ viewer });
        ctrl.openFreshSession();
        streamCtrlRef.current = ctrl;

        viewer.on("selection_change", (ev) => {
          const action = ctrl?.handleSelectionChange(ev.items);
          if (action) {
            actionHandlerRef.current(action);
          }
        });

        // Push initial HUD & Worker Mode blueprint immediately
        const { hudSnapshot: snap, controlState: ctl } = latestHudRef.current;
        ctrl.syncHudAndControls(snap, ctl);
        setRerunStatus("ready");
      } catch (err) {
        if (!cancelled) {
          setRerunError(err instanceof Error ? err.message : String(err));
          setRerunStatus("error");
        }
      }
    })();

    return () => {
      cancelled = true;
      streamCtrlRef.current = null;
      ctrl?.dispose();
      try {
        viewer?.stop();
      } catch {
        // ignore viewer stop errors during unmount
      }
    };
  }, []);

  // Wire high-frequency calibrated frames directly into the throttled Rerun stream controller
  useEffect(() => {
    c.onCalibratedFrameRef.current = (frame) => {
      streamCtrlRef.current?.pushTactileFrame(frame);
    };
    return () => {
      c.onCalibratedFrameRef.current = null;
    };
  }, [c.onCalibratedFrameRef]);

  // Update 3D fingertip dome views whenever connected finger list changes
  const connectedFingerKey =
    c.connection.kind === "connected"
      ? `${c.connection.info.generation}:${c.connection.info.fingerNames.join(",")}`
      : "";
  useEffect(() => {
    if (rerunStatus !== "ready" || !streamCtrlRef.current) return;
    if (c.connection.kind === "connected") {
      const nTaxels = c.connection.info.generation === 4 ? 85 : 52;
      streamCtrlRef.current.configureFingers(c.connection.info.fingerNames, nTaxels);
    } else {
      streamCtrlRef.current.configureFingers([], 85);
    }
  }, [rerunStatus, connectedFingerKey, c.connection]);

  // Sync deduplicated Worker Mode HUD + clickable Rerun tiles whenever state changes
  useEffect(() => {
    if (rerunStatus !== "ready" || !streamCtrlRef.current) return;
    streamCtrlRef.current.syncHudAndControls(hudSnapshot, controlState);
  }, [rerunStatus, hudSnapshot, controlState]);

  const conn = c.connection;
  const connected = conn.kind === "connected";
  const busy = conn.kind === "connecting" || conn.kind === "reconnecting";
  const demo = c.mode === "demo";
  const pending = c.realRows.length;
  const canUpload = !demo && pending > 0 && !c.uploading;
  const lockedInputs = c.pinchPhase !== "idle";

  // Rerun start-up failures are shown as a full-stage overlay (below), not in the alert bar.
  // Real-mode upload notices are hidden in Demo Mode so they never read as demo results.
  const showUploadNotice = Boolean(c.uploadNotice) && !demo;
  const alertMessage = c.connectError
    ? tr(c.connectError.key, c.connectError.params)
    : c.gloveBlockedKey && !demo
      ? tr(c.gloveBlockedKey)
      : showUploadNotice && c.uploadNotice
        ? tr(c.uploadNotice.msg.key, c.uploadNotice.msg.params)
        : c.restoredCount > 0 && !demo
          ? tr("web_restored_pending", { count: c.restoredCount })
          : null;

  const alertTone =
    c.connectError || (c.gloveBlockedKey && !demo)
      ? "err"
      : showUploadNotice && c.uploadNotice
        ? c.uploadNotice.tone
        : "info";

  return (
    <div
      className="rerun-app"
      data-rerun-status={rerunStatus}
      // Read-only state mirrors for e2e checks of in-Rerun tile clicks (canvas is opaque to the DOM)
      data-mode={c.mode}
      data-calibration={deriveCalStatus(c)}
      data-recording={c.recording}
      data-labels-ok={c.labelProblems.length === 0 ? "1" : "0"}
      data-accepted={c.counts.accepted}
      data-rejected={c.counts.rejected}
    >
      {/* Minimal chrome bar: ONLY browser-required controls Rerun cannot provide */}
      <header className="rerun-topbar" aria-label={tr("app_title")}>
        <div className="topbar-group">
          <span className="topbar-brand">{tr("app_title")}</span>
          {demo && <span className="pill pill-demo">{tr("web_demo_badge")}</span>}
          {connected && (
            <span className="pill pill-ok" aria-label={tr("web_rate_label")}>
              {Math.round(c.measuredHz)} Hz
            </span>
          )}
        </div>

        {/* One-time Web Serial gesture & Demo toggle */}
        <div className="topbar-group">
          {!demo && !connected && (
            <button
              type="button"
              className="tbtn tbtn-primary"
              onClick={() => void c.connectUsb()}
              disabled={Boolean(c.gloveBlockedKey) || busy}
            >
              {busy
                ? tr("web_connecting")
                : conn.kind === "lost"
                  ? tr("web_reconnect")
                  : tr("web_connect_glove")}
            </button>
          )}
          {!demo && connected && (
            <button
              type="button"
              className="tbtn"
              onClick={() => void c.disconnect()}
            >
              {tr("web_disconnect_glove")}
            </button>
          )}
          {!demo ? (
            <button
              type="button"
              className="tbtn tbtn-demo"
              onClick={() => void c.startDemo()}
              disabled={busy}
            >
              {tr("web_start_demo")}
            </button>
          ) : (
            <button
              type="button"
              className="tbtn tbtn-demo"
              onClick={() => void c.exitDemo()}
            >
              {tr("web_exit_demo")}
            </button>
          )}
        </div>

        {/* Minimal text fields (Rerun has no text-input widget; all other controls live as Rerun tiles) */}
        <div className="topbar-group topbar-inputs">
          <label className="tfield">
            <span>{tr("hud_batch")}</span>
            <input
              aria-label={tr("web_batch_id_label")}
              value={c.form.batchId}
              placeholder="B20261228-01"
              autoComplete="off"
              spellCheck={false}
              disabled={lockedInputs}
              onChange={(e) =>
                c.setForm((prev) => ({ ...prev, batchId: e.target.value }))
              }
            />
          </label>
          <label className="tfield">
            <span>{tr("web_operator_label")}</span>
            <input
              aria-label={tr("web_operator_label")}
              value={c.form.operatorId}
              placeholder="worker_07"
              autoComplete="off"
              spellCheck={false}
              disabled={lockedInputs}
              onChange={(e) =>
                c.setForm((prev) => ({ ...prev, operatorId: e.target.value }))
              }
            />
          </label>
        </div>

        {/* Upload trigger (no upload-access-secret input; server-side PAXINI_HF_WRITE_TOKEN only) */}
        <div className="topbar-group topbar-upload">
          {demo ? (
            <span className="pill pill-demo" title={tr("web_demo_upload_disabled")}>
              {tr("web_demo_count", { count: c.demoRows.length })}
            </span>
          ) : (
            <>
              <button
                type="button"
                className="tbtn tbtn-primary"
                onClick={() => void c.upload()}
                disabled={!canUpload}
                title={`${tr("web_public_notice_title")} ${c.datasetRepo}`}
              >
                {c.uploading
                  ? c.uploadProgress
                    ? tr("web_upload_progress", {
                        part: c.uploadProgress.part,
                        total: c.uploadProgress.total,
                      })
                    : tr("status_sync_syncing")
                  : `${tr("web_upload_now")} (${pending})`}
              </button>
              {pending > 0 && (
                <button
                  type="button"
                  className="tbtn"
                  onClick={() => void c.downloadBackup()}
                >
                  {tr("web_download_backup")}
                </button>
              )}
            </>
          )}
        </div>
      </header>

      {alertMessage && (
        <div
          className={`rerun-alert rerun-alert-${alertTone}`}
          role={alertTone === "err" || alertTone === "error" ? "alert" : "status"}
        >
          <span>{alertMessage}</span>
          {c.restoredCount > 0 && !c.connectError && !showUploadNotice && (
            <button
              type="button"
              className="alert-close"
              onClick={c.dismissRestored}
              aria-label={tr("web_dismiss")}
            >
              ×
            </button>
          )}
        </div>
      )}

      {/* Full-screen Rerun WebViewer */}
      <main className="rerun-stage" aria-label={tr("view_worker")}>
        <div
          ref={viewerMountRef}
          className="rerun-canvas-host"
          data-testid="rerun-viewer-host"
        />
        {rerunStatus === "loading" && (
          <div className="rerun-overlay" role="status" aria-live="polite">
            <span className="rerun-spinner" aria-hidden="true" />
            <span>{tr("web_rerun_loading")}</span>
          </div>
        )}
        {rerunStatus === "error" && (
          <div className="rerun-overlay rerun-overlay-error" role="alert">
            <strong>{tr("web_rerun_error_title")}</strong>
            {rerunError === NO_GPU_ERROR ? (
              <span>{tr("web_rerun_error_gpu")}</span>
            ) : (
              <>
                <span>{tr("web_rerun_error_gpu")}</span>
                <code>{tr("web_rerun_error_detail", { message: rerunError ?? "" })}</code>
              </>
            )}
            <button
              type="button"
              className="tbtn tbtn-primary"
              onClick={() => window.location.reload()}
            >
              {tr("web_rerun_reload")}
            </button>
          </div>
        )}
      </main>
    </div>
  );
}
