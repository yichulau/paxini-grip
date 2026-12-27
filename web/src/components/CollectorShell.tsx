"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  DEFAULT_LANGUAGE,
  FRESHNESS_LABELS,
  HighSpeedWebSerialBoard,
  KNOWN_PRODUCT_IDENTITIES,
  MockGen4Stream,
  PersistentEpisodeBuffer,
  SafeCalibrationManager,
  SixPhasePinchCapture,
  WORKER_LANGUAGE_CHOICES,
  buildEpisodeBundle,
  flushBufferedShiftsToServer,
  isWebSerialSupported,
  requestPaxiniPort,
  t,
  type BoardInfo,
  type BufferStats,
  type CalibratedFrameSample,
  type CalibrationSnapshot,
  type CapturedPinch,
  type FreshnessLabel,
  type HardwareFrameSample,
  type LanguageCode,
  type TaskName,
} from "@/lib";
import { LiveTactileCanvas } from "./LiveTactileCanvas";

function makeDefaultShiftId(): string {
  const now = new Date();
  const day = now.toISOString().slice(0, 10).replace(/-/g, "");
  const hhmm = now.toISOString().slice(11, 16).replace(":", "");
  return `${day}_web_${hhmm}`;
}

export function CollectorShell() {
  const [lang, setLang] = useState<LanguageCode>(DEFAULT_LANGUAGE);
  const [webSerialOk, setWebSerialOk] = useState<boolean>(true);
  const [connectionMode, setConnectionMode] = useState<"disconnected" | "usb" | "demo">("disconnected");
  const [boardInfo, setBoardInfo] = useState<BoardInfo | null>(null);
  const [statusMessage, setStatusMessage] = useState<string>("");
  const [warningMessage, setWarningMessage] = useState<string>("");

  // Collection form state
  const [task, setTask] = useState<TaskName>("freshness");
  const [freshness, setFreshness] = useState<FreshnessLabel>("verified_fresh");
  const [productIdentity, setProductIdentity] = useState<string>("white_sandwich_bread");
  const [batchId, setBatchId] = useState<string>(() => `B${new Date().toISOString().slice(0, 10).replace(/-/g, "")}-01`);
  const [specimenIndex, setSpecimenIndex] = useState<number>(1);
  const [operatorId, setOperatorId] = useState<string>("worker_01");
  const [shiftId] = useState<string>(makeDefaultShiftId);
  const [accessSecret, setAccessSecret] = useState<string>("");

  // Live telemetry & calibration state
  const [latestCalFrame, setLatestCalFrame] = useState<CalibratedFrameSample | null>(null);
  const [calSnapshot, setCalSnapshot] = useState<CalibrationSnapshot | null>(null);
  const [measuredHz, setMeasuredHz] = useState<number>(0);
  const [lastPinchInfo, setLastPinchInfo] = useState<string>("");
  const [lastSavedEpisodeId, setLastSavedEpisodeId] = useState<string | null>(null);
  const [bufferStats, setBufferStats] = useState<BufferStats>({
    totalCount: 0,
    realPendingCount: 0,
    mockCount: 0,
    totalBytes: 0,
    shiftIds: [],
  });
  const [uploading, setUploading] = useState<boolean>(false);

  const boardRef = useRef<HighSpeedWebSerialBoard | null>(null);
  const mockRef = useRef<MockGen4Stream | null>(null);
  const calMgrRef = useRef<SafeCalibrationManager>(new SafeCalibrationManager());
  const pinchRef = useRef<SixPhasePinchCapture | null>(null);
  const bufferRef = useRef<PersistentEpisodeBuffer>(new PersistentEpisodeBuffer());
  const latestRawRef = useRef<HardwareFrameSample | null>(null);
  const frameTimesRef = useRef<number[]>([]);
  const epSeqRef = useRef<number>(1);

  // Keep latest selection accessible inside the 91 Hz frame callback without recreating listeners
  const selectionRef = useRef({
    task,
    freshness,
    productIdentity,
    batchId,
    specimenIndex,
    operatorId,
    shiftId,
    boardInfo,
    lang,
  });
  useEffect(() => {
    selectionRef.current = {
      task,
      freshness,
      productIdentity,
      batchId,
      specimenIndex,
      operatorId,
      shiftId,
      boardInfo,
      lang,
    };
  }, [task, freshness, productIdentity, batchId, specimenIndex, operatorId, shiftId, boardInfo, lang]);

  const refreshBufferStats = useCallback(async () => {
    try {
      const stats = await bufferRef.current.getStats();
      setBufferStats(stats);
    } catch {
      // Ignore SSR/non-IDB environments
    }
  }, []);

  useEffect(() => {
    setWebSerialOk(isWebSerialSupported());
    void refreshBufferStats();
    return () => {
      void boardRef.current?.close();
      mockRef.current?.stop();
    };
  }, [refreshBufferStats]);

  const handleCompletedPinch = useCallback(
    async (pinch: CapturedPinch) => {
      const cur = selectionRef.current;
      if (!pinch.quality.accepted) {
        const reason = pinch.quality.rejectReasonKey
          ? t(pinch.quality.rejectReasonKey, cur.lang)
          : t("sample_rejected", cur.lang);
        setLastPinchInfo(`${t("sample_rejected", cur.lang)} ${reason}`);
        return;
      }

      const seq = epSeqRef.current++;
      const specimenId = `${cur.batchId.trim() || "BATCH"}-S${String(cur.specimenIndex).padStart(4, "0")}`;
      const bundle = await buildEpisodeBundle({
        pinch,
        selection: {
          task: cur.task,
          freshness: cur.freshness,
          productIdentity: cur.productIdentity || null,
          batchId: cur.batchId,
          specimenId,
          operatorId: cur.operatorId,
          deviceId: cur.boardInfo?.firmware || "web_serial_glove",
        },
        calibration: calMgrRef.current.getSnapshot(),
        firmwareVersion: cur.boardInfo?.firmware ?? "unknown",
        shiftId: cur.shiftId,
        episodeSeq: seq,
      });

      await bufferRef.current.saveEpisode(bundle);
      setLastSavedEpisodeId(bundle.episodeId);
      setSpecimenIndex((n) => n + 1);
      setLastPinchInfo(
        `${t("sample_recorded", cur.lang)} (${bundle.episodeId}, peak ${pinch.quality.peakFzN.toFixed(1)} N, crackle ${pinch.quality.crackleDrops})`,
      );
      await refreshBufferStats();
    },
    [refreshBufferStats],
  );

  const handleIncomingFrame = useCallback(
    (sample: HardwareFrameSample) => {
      latestRawRef.current = sample;

      // Track live Hz
      const now = performance.now();
      const ft = frameTimesRef.current;
      ft.push(now);
      while (ft.length > 0 && now - ft[0] > 1500) ft.shift();
      if (ft.length >= 2) {
        const dt = (ft[ft.length - 1] - ft[0]) / 1000;
        if (dt > 0.05) setMeasuredHz((ft.length - 1) / dt);
      }

      const calStep = calMgrRef.current.processFrame(sample);
      if (calStep.calibrationCompleted || calStep.calibrationRefused) {
        setCalSnapshot(calMgrRef.current.getSnapshot());
        setStatusMessage(t(calStep.promptKey, selectionRef.current.lang));
      }
      setLatestCalFrame(calStep.calibrated);

      const cap = pinchRef.current;
      if (cap) {
        const stepRes = cap.step(calStep.calibrated);
        if (stepRes.completedPinch) {
          void handleCompletedPinch(stepRes.completedPinch);
        }
      }
    },
    [handleCompletedPinch],
  );

  const handleConnectUsb = async () => {
    try {
      setWarningMessage("");
      mockRef.current?.stop();
      mockRef.current = null;

      const port = await requestPaxiniPort();
      const board = new HighSpeedWebSerialBoard(port);
      await board.open();
      const info = await board.initialize();
      boardRef.current = board;
      setBoardInfo(info);
      setConnectionMode("usb");
      calMgrRef.current = new SafeCalibrationManager();
      pinchRef.current = new SixPhasePinchCapture({
        fingerNames: info.fingerNames,
        nTaxelsPerFinger: info.generation === 4 ? 85 : 52,
      });
      setStatusMessage(t("glove_connected", lang));

      await board.startStreaming({
        onFrame: (sample) => handleIncomingFrame(sample),
        onWarning: (msg) => setWarningMessage(msg),
        onError: (err) => setWarningMessage(err.message),
        onDisconnect: () => {
          setConnectionMode("disconnected");
          setStatusMessage(t("reconnecting_glove", selectionRef.current.lang));
        },
      });
    } catch (err) {
      setWarningMessage(err instanceof Error ? err.message : String(err));
    }
  };

  const handleStartDemo = async () => {
    await boardRef.current?.close();
    boardRef.current = null;
    const mock = new MockGen4Stream(["Thumb-Tip", "Index-Tip"]);
    mockRef.current = mock;
    setBoardInfo(mock.info);
    setConnectionMode("demo");
    calMgrRef.current = new SafeCalibrationManager();
    pinchRef.current = new SixPhasePinchCapture({
      fingerNames: mock.fingers,
      nTaxelsPerFinger: 85,
    });
    setStatusMessage(t("web_demo_banner", lang));
    mock.start((sample) => handleIncomingFrame(sample));
  };

  const handleDisconnect = async () => {
    await boardRef.current?.close();
    boardRef.current = null;
    mockRef.current?.stop();
    mockRef.current = null;
    pinchRef.current = null;
    setConnectionMode("disconnected");
    setBoardInfo(null);
    setMeasuredHz(0);
    setStatusMessage(t("connect_glove", lang));
  };

  const handleTareCalibrate = () => {
    const res = calMgrRef.current.beginCalibration(latestRawRef.current ?? undefined);
    setCalSnapshot(calMgrRef.current.getSnapshot());
    setStatusMessage(t(res.promptKey, lang));
  };

  const handleUndoLast = async () => {
    if (!lastSavedEpisodeId) {
      setStatusMessage(t("undo_nothing", lang));
      return;
    }
    await bufferRef.current.markUndone(lastSavedEpisodeId);
    setStatusMessage(t("undo_done", lang, { specimen_id: lastSavedEpisodeId }));
    setLastSavedEpisodeId(null);
  };

  const handleUploadPending = async () => {
    setUploading(true);
    setWarningMessage("");
    try {
      const result = await flushBufferedShiftsToServer({
        buffer: bufferRef.current,
        accessSecret,
        workerId: operatorId || "web_worker",
      });
      await refreshBufferStats();
      if (result.errors.length > 0) {
        setWarningMessage(result.errors.join("; "));
      }
      if (result.uploadedParts.length > 0) {
        const last = result.uploadedParts[result.uploadedParts.length - 1];
        setStatusMessage(
          last.deduplicated
            ? t("web_upload_dedup", lang, { path: last.remotePath })
            : t("web_upload_success", lang, {
                count: result.deletedEpisodeCount,
                path: last.remotePath,
              }),
        );
      }
    } catch (err) {
      setWarningMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setUploading(false);
    }
  };

  return (
    <main style={{ maxWidth: 820, margin: "0 auto", padding: 20, fontFamily: "system-ui, sans-serif" }}>
      <header style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
        <h1 style={{ margin: 0, fontSize: 22 }}>{t("app_title", lang)} (Web Collector)</h1>
        <div style={{ display: "flex", gap: 6 }}>
          {WORKER_LANGUAGE_CHOICES.map((choice) => (
            <button
              key={choice.code}
              type="button"
              onClick={() => setLang(choice.code)}
              style={{
                padding: "6px 10px",
                fontWeight: lang === choice.code ? 700 : 400,
                border: lang === choice.code ? "2px solid #0284c7" : "1px solid #cbd5e1",
                borderRadius: 6,
                cursor: "pointer",
              }}
            >
              {choice.nativeLabel}
            </button>
          ))}
        </div>
      </header>

      <p style={{ background: "#fef3c7", padding: 10, borderRadius: 6, marginTop: 12 }}>
        <strong>{t("pilot_banner_title", lang)}</strong> — {t("pilot_banner_objective", lang)}
      </p>

      {connectionMode === "demo" && (
        <p style={{ background: "#fee2e2", color: "#991b1b", padding: 10, borderRadius: 6 }}>
          {t("web_demo_banner", lang)}
        </p>
      )}

      {!webSerialOk && (
        <p style={{ background: "#ffedd5", color: "#9a3412", padding: 10, borderRadius: 6 }}>
          {t("web_browser_unsupported", lang)}
        </p>
      )}

      <section style={{ display: "flex", gap: 8, flexWrap: "wrap", margin: "12px 0" }}>
        <button type="button" onClick={handleConnectUsb} disabled={!webSerialOk || connectionMode === "usb"}>
          {t("web_connect_glove", lang)}
        </button>
        <button type="button" onClick={handleStartDemo} disabled={connectionMode === "demo"}>
          {t("web_start_demo", lang)}
        </button>
        <button type="button" onClick={handleDisconnect} disabled={connectionMode === "disconnected"}>
          {t("web_disconnect_glove", lang)}
        </button>
        <button type="button" onClick={handleTareCalibrate} disabled={connectionMode === "disconnected"}>
          {t("web_tare_calibrate", lang)}
        </button>
        {connectionMode === "demo" && (
          <button type="button" onClick={() => mockRef.current?.triggerSimulatedPinch(freshness === "verified_stale")}>
            Simulate Pinch (Demo)
          </button>
        )}
        <button type="button" onClick={handleUndoLast} disabled={!lastSavedEpisodeId}>
          {t("button_undo", lang)}
        </button>
      </section>

      <section style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, margin: "12px 0" }}>
        <label>
          {t("web_task_label", lang)}
          <select value={task} onChange={(e) => setTask(e.target.value as TaskName)} style={{ display: "block", width: "100%" }}>
            <option value="freshness">freshness</option>
            <option value="product_identity">product_identity</option>
          </select>
        </label>
        <label>
          {t("web_freshness_label", lang)}
          <select value={freshness} onChange={(e) => setFreshness(e.target.value as FreshnessLabel)} style={{ display: "block", width: "100%" }}>
            {FRESHNESS_LABELS.map((lbl) => (
              <option key={lbl} value={lbl}>
                {lbl}
              </option>
            ))}
          </select>
        </label>
        <label>
          {t("web_product_label", lang)}
          <select value={productIdentity} onChange={(e) => setProductIdentity(e.target.value)} style={{ display: "block", width: "100%" }}>
            {KNOWN_PRODUCT_IDENTITIES.map((sku) => (
              <option key={sku} value={sku}>
                {sku}
              </option>
            ))}
          </select>
        </label>
        <label>
          {t("web_batch_id_label", lang)}
          <input value={batchId} onChange={(e) => setBatchId(e.target.value)} style={{ display: "block", width: "100%" }} />
        </label>
        <label>
          {t("web_operator_label", lang)}
          <input value={operatorId} onChange={(e) => setOperatorId(e.target.value)} style={{ display: "block", width: "100%" }} />
        </label>
        <label>
          {t("web_access_secret", lang)}
          <input
            type="password"
            value={accessSecret}
            onChange={(e) => setAccessSecret(e.target.value)}
            placeholder="Bearer access secret"
            style={{ display: "block", width: "100%" }}
          />
        </label>
      </section>

      <section style={{ margin: "12px 0" }}>
        <LiveTactileCanvas
          frame={latestCalFrame}
          fingerNames={boardInfo?.fingerNames ?? []}
          measuredHz={measuredHz}
        />
      </section>

      <section style={{ margin: "12px 0", padding: 12, border: "1px solid #cbd5e1", borderRadius: 6 }}>
        <div><strong>Status:</strong> {statusMessage || t("connect_glove", lang)}</div>
        {warningMessage && <div style={{ color: "#b91c1c" }}><strong>Warning:</strong> {warningMessage}</div>}
        <div><strong>Calibration:</strong> {calSnapshot?.status ?? "uncalibrated"} ({calSnapshot?.calibrationId ?? "none"})</div>
        <div><strong>Last pinch:</strong> {lastPinchInfo || t("value_none", lang)}</div>
        <div>
          <strong>Buffer:</strong> {t("web_buffered_episodes", lang, { count: bufferStats.realPendingCount })}
          {bufferStats.mockCount > 0 ? ` (+ ${bufferStats.mockCount} demo-only blocked from upload)` : ""}
        </div>
        <div style={{ marginTop: 8, display: "flex", gap: 8 }}>
          <button
            type="button"
            onClick={handleUploadPending}
            disabled={uploading || bufferStats.realPendingCount === 0 || !accessSecret.trim()}
          >
            {uploading ? t("status_sync_syncing", lang) : t("web_upload_now", lang)}
          </button>
          {bufferStats.mockCount > 0 && (
            <button
              type="button"
              onClick={async () => {
                await bufferRef.current.clearMockEpisodes();
                await refreshBufferStats();
              }}
            >
              Clear Demo Recordings
            </button>
          )}
        </div>
      </section>
    </main>
  );
}
