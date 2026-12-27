"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  DEMO_EPISODE_DB_NAME,
  DEFAULT_LANGUAGE,
  DESKTOP_LANGUAGE_ORDER,
  HighSpeedWebSerialBoard,
  MockGen4Stream,
  PAXINI_USB_VENDOR_ID,
  PersistentEpisodeBuffer,
  REAL_EPISODE_DB_NAME,
  SafeCalibrationManager,
  SixPhasePinchCapture,
  WORKER_LANGUAGE_CHOICES,
  buildEpisodeBundle,
  buildLocalBackupArchives,
  describeConnectError,
  detectBrowserSupport,
  flushBufferedShiftsToServer,
  getNavigatorSerial,
  gloveUnsupportedReasonKey,
  labelSignature,
  languageCodeForControlKey,
  nextCollectorTask,
  nextFreshnessLabel,
  nextProductIdentity,
  nextSpecimenIndex,
  normalizeLanguage,
  requestPaxiniPort,
  requestPersistentStorage,
  specimenIdFor,
  toPendingRow,
  uploadFailureKey,
  validateLabelForm,
  type BoardInfo,
  type BrowserSupport,
  type CalibratedFrameSample,
  type CalibrationSnapshot,
  type CapturedPinch,
  type HardwareFrameSample,
  type LabelForm,
  type LanguageCode,
  type MessageRef,
  type PendingRow,
  type PinchState,
  type SerialPortLike,
  type WorkerActionKey,
} from "@/lib";

export const DEFAULT_DATASET_REPO = "YiChuLau/paxini-paper-bag-tactile-91hz";

const LS_LANG = "paxini.web.lang";
const LS_OPERATOR = "paxini.web.operator";
const LS_BATCH = "paxini.web.batch";
const LS_TASK = "paxini.web.task";
const LS_NEXT_SPECIMEN_PREFIX = "paxini.web.nextSpecimen.";

/**
 * Debounce before an automatic upload after the last accepted pinch. Long enough
 * that Undo still works on a just-recorded pinch (undo is impossible once uploaded).
 */
export const AUTO_UPLOAD_DELAY_MS = 20000;
/** No frames for this long while connected => stalled stream warning. */
const STALL_TIMEOUT_MS = 2500;

function lsGet(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}
function lsSet(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // storage blocked: convenience only
  }
}

function makeShiftId(): string {
  const iso = new Date().toISOString();
  const rand = Array.from(globalThis.crypto.getRandomValues(new Uint8Array(2)), (b) =>
    b.toString(16).padStart(2, "0"),
  ).join("");
  return `${iso.slice(0, 10).replace(/-/g, "")}_web_${iso.slice(11, 16).replace(":", "")}_${rand}`;
}

export type ConnectionState =
  | { kind: "idle" }
  | { kind: "connecting" }
  | { kind: "connected"; info: BoardInfo }
  | { kind: "lost"; info: BoardInfo }
  | { kind: "reconnecting"; info: BoardInfo };

export type RecordingState = "off" | "armed";

export type ServiceStatus =
  | { kind: "checking" }
  | { kind: "ready"; repo: string; maxUploadBytes: number }
  | { kind: "not_configured" }
  | { kind: "unreachable" };

export type LastResult =
  | {
      kind: "accepted";
      specimenId: string;
      episodeId: string;
      peakFzN: number;
      crackleDrops: number;
      maxShearN: number;
      maxAreaMm2: number;
      maxPeakKpa: number;
      contactDurationS: number;
    }
  | { kind: "rejected"; reasonKey: string | null }
  | { kind: "interrupted" };

export interface Notice {
  tone: "info" | "success" | "warning" | "error";
  msg: MessageRef;
}

interface SelectionSnapshot {
  form: LabelForm;
  specimenIndex: number;
  shiftId: string;
  firmware: string;
}

export interface UploadProgress {
  part: number;
  total: number;
}

export function useCollector() {
  // ---------- static environment ----------
  const [support, setSupport] = useState<BrowserSupport | null>(null);
  const [lang, setLangState] = useState<LanguageCode>(DEFAULT_LANGUAGE);
  const [mode, setMode] = useState<"real" | "demo">("real");
  const shiftIdRef = useRef<string>("");

  // ---------- connection & stream ----------
  const [connection, setConnection] = useState<ConnectionState>({ kind: "idle" });
  const [connectError, setConnectError] = useState<MessageRef | null>(null);
  const [streamWarning, setStreamWarning] = useState<MessageRef | null>(null);
  const [measuredHz, setMeasuredHz] = useState(0);
  const [liveFrame, setLiveFrame] = useState<CalibratedFrameSample | null>(null);

  // ---------- calibration ----------
  const [calibration, setCalibration] = useState<CalibrationSnapshot | null>(null);

  // ---------- labels ----------
  const [form, setForm] = useState<LabelForm>({
    task: "freshness",
    freshness: "",
    productIdentity: "",
    batchId: "",
    operatorId: "",
  });
  const [specimenIndex, setSpecimenIndexState] = useState(1);

  // ---------- recording ----------
  const [recording, setRecording] = useState<RecordingState>("off");
  const [pinchPhase, setPinchPhase] = useState<PinchState>("idle");
  const [lastResult, setLastResult] = useState<LastResult | null>(null);
  const [counts, setCounts] = useState({ accepted: 0, rejected: 0 });
  const [lastSaved, setLastSaved] = useState<{ episodeId: string; specimenId: string; specimenIndex: number } | null>(null);
  const [notice, setNotice] = useState<Notice | null>(null);

  // ---------- storage & upload ----------
  const [realRows, setRealRows] = useState<PendingRow[]>([]);
  const [demoRows, setDemoRows] = useState<PendingRow[]>([]);
  const [storageError, setStorageError] = useState(false);
  const [restoredCount, setRestoredCount] = useState(0);
  const [autoUpload, setAutoUpload] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<UploadProgress | null>(null);
  const [uploadNotice, setUploadNotice] = useState<Notice | null>(null);
  const [service, setService] = useState<ServiceStatus>({ kind: "checking" });
  const [savingCount, setSavingCount] = useState(0);

  // Direct high-frequency calibrated-frame sink (used by Rerun stream controller without React re-renders)
  const onCalibratedFrameRef = useRef<((frame: CalibratedFrameSample) => void) | null>(null);

  // ---------- refs used inside the 91 Hz frame path ----------
  const boardRef = useRef<HighSpeedWebSerialBoard | null>(null);
  const portRef = useRef<SerialPortLike | null>(null);
  const mockRef = useRef<MockGen4Stream | null>(null);
  const calMgrRef = useRef(new SafeCalibrationManager());
  const captureRef = useRef<SixPhasePinchCapture | null>(null);
  const realBufferRef = useRef(new PersistentEpisodeBuffer({ dbName: REAL_EPISODE_DB_NAME }));
  const demoBufferRef = useRef(new PersistentEpisodeBuffer({ dbName: DEMO_EPISODE_DB_NAME }));
  const latestRawRef = useRef<HardwareFrameSample | null>(null);
  const latestCalRef = useRef<CalibratedFrameSample | null>(null);
  const rafRef = useRef<number | null>(null);
  const frameTimesRef = useRef<number[]>([]);
  const lastFrameAtRef = useRef(0);
  const connectedAtRef = useRef(0);
  const episodeSeqRef = useRef(1);
  const selectionAtStartRef = useRef<SelectionSnapshot | null>(null);
  const recordingRef = useRef<RecordingState>("off");
  const modeRef = useRef<"real" | "demo">("real");
  const formRef = useRef(form);
  const specimenIndexRef = useRef(1);
  const langRef = useRef(lang);
  const connectionRef = useRef<ConnectionState>(connection);
  const infoRef = useRef<BoardInfo | null>(null);
  const uploadingRef = useRef(false);
  const retryOnOnlineRef = useRef(false);
  const autoUploadTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const uploadParamsRef = useRef({ autoUpload });
  const pinchPhaseRef = useRef<PinchState>("idle");

  formRef.current = form;
  langRef.current = lang;
  connectionRef.current = connection;
  modeRef.current = mode;
  recordingRef.current = recording;
  uploadParamsRef.current = { autoUpload };

  const labelProblems = useMemo(() => validateLabelForm(form), [form]);
  const signature = useMemo(() => labelSignature(form), [form]);

  // ---------- helpers ----------
  const setSpecimenIndex = useCallback((n: number) => {
    specimenIndexRef.current = n;
    setSpecimenIndexState(n);
    const batch = formRef.current.batchId.trim();
    if (batch && modeRef.current === "real") lsSet(LS_NEXT_SPECIMEN_PREFIX + batch, String(n));
  }, []);

  const activeBuffer = useCallback(
    () => (modeRef.current === "demo" ? demoBufferRef.current : realBufferRef.current),
    [],
  );

  const refreshRows = useCallback(async () => {
    try {
      const [real, demo] = await Promise.all([
        realBufferRef.current.listAll(),
        demoBufferRef.current.listAll(),
      ]);
      setRealRows(real.filter((r) => !r.isMock && r.sourceProvenance === "original_physical").map(toPendingRow));
      setDemoRows([...demo, ...real.filter((r) => r.isMock || r.sourceProvenance !== "original_physical")].map(toPendingRow));
      setStorageError(false);
      return real;
    } catch {
      setStorageError(true);
      return [];
    }
  }, []);

  const recomputeSpecimenIndex = useCallback(
    async (batchId: string) => {
      const batch = batchId.trim();
      if (!batch) {
        setSpecimenIndex(1);
        return;
      }
      let known: string[] = [];
      try {
        const all = await activeBuffer().listAll();
        known = all.map((r) => toPendingRow(r).specimenId);
      } catch {
        // storage problems are surfaced elsewhere
      }
      const remembered =
        modeRef.current === "real" ? Number.parseInt(lsGet(LS_NEXT_SPECIMEN_PREFIX + batch) ?? "", 10) : NaN;
      setSpecimenIndex(nextSpecimenIndex(batch, known, Number.isFinite(remembered) ? remembered : null));
    },
    [activeBuffer, setSpecimenIndex],
  );

  // ---------- mount ----------
  useEffect(() => {
    setSupport(detectBrowserSupport());
    shiftIdRef.current = makeShiftId();
    const storedLang = lsGet(LS_LANG);
    if (storedLang) setLangState(normalizeLanguage(storedLang));
    const op = lsGet(LS_OPERATOR) ?? "";
    const batch = lsGet(LS_BATCH) ?? "";
    const task = lsGet(LS_TASK) === "product_identity" ? "product_identity" : "freshness";
    setForm((f) => ({ ...f, operatorId: op, batchId: batch, task }));
    void requestPersistentStorage();
    void (async () => {
      const real = await refreshRows();
      const pending = real.filter((r) => !r.isMock && r.sourceProvenance === "original_physical");
      setRestoredCount(pending.length);
      await recomputeSpecimenIndex(batch);
    })();
    void (async () => {
      try {
        const res = await fetch("/api/health", { cache: "no-store" });
        const json = (await res.json().catch(() => ({}))) as {
          configured?: boolean;
          datasetRepo?: string;
          maxUploadBytes?: number;
        };
        if (res.ok && json.configured) {
          setService({
            kind: "ready",
            repo: json.datasetRepo || DEFAULT_DATASET_REPO,
            maxUploadBytes: json.maxUploadBytes ?? 0,
          });
        } else {
          setService({ kind: "not_configured" });
        }
      } catch {
        setService({ kind: "unreachable" });
      }
    })();
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      void boardRef.current?.close();
      mockRef.current?.stop();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Language: persist and set <html lang>
  const setLang = useCallback((code: LanguageCode) => {
    setLangState(code);
    lsSet(LS_LANG, code);
  }, []);
  useEffect(() => {
    const choice = WORKER_LANGUAGE_CHOICES.find((c) => c.code === lang);
    document.documentElement.lang = choice?.bcp47 ?? "en";
  }, [lang]);

  // Persist convenience fields (never the ground-truth labels themselves)
  useEffect(() => {
    lsSet(LS_OPERATOR, form.operatorId);
    lsSet(LS_BATCH, form.batchId);
    lsSet(LS_TASK, form.task);
  }, [form.operatorId, form.batchId, form.task]);

  // Batch change => resume numbering for that batch
  useEffect(() => {
    void recomputeSpecimenIndex(form.batchId);
  }, [form.batchId, mode, recomputeSpecimenIndex]);

  // Any ground-truth change while recording => pause and ask the worker to confirm
  const prevSignatureRef = useRef(signature);
  useEffect(() => {
    if (prevSignatureRef.current !== signature) {
      prevSignatureRef.current = signature;
      if (recordingRef.current === "armed") {
        captureRef.current?.reset();
        selectionAtStartRef.current = null;
        setPinchPhase("idle");
        pinchPhaseRef.current = "idle";
        setRecording("off");
        setNotice({ tone: "warning", msg: { key: "web_labels_changed_paused" } });
      }
    }
  }, [signature]);

  // ---------- pinch persistence ----------
  const handleCompletedPinch = useCallback(
    async (pinch: CapturedPinch, sel: SelectionSnapshot | null) => {
      if (!pinch.quality.accepted || !sel) {
        setCounts((c) => ({ ...c, rejected: c.rejected + 1 }));
        setLastResult({ kind: "rejected", reasonKey: pinch.quality.rejectReasonKey });
        return;
      }
      const specimenId = specimenIdFor(sel.form.batchId, sel.specimenIndex);
      setSavingCount((n) => n + 1);
      try {
        const bundle = await buildEpisodeBundle({
          pinch,
          selection: {
            task: sel.form.task,
            freshness: sel.form.freshness || null,
            productIdentity: sel.form.productIdentity || null,
            batchId: sel.form.batchId.trim(),
            specimenId,
            operatorId: sel.form.operatorId.trim(),
            deviceId: sel.firmware,
          },
          calibration: calMgrRef.current.getSnapshot(),
          firmwareVersion: sel.firmware,
          shiftId: sel.shiftId,
          episodeSeq: episodeSeqRef.current++,
        });
        const buffer = bundle.isMock ? demoBufferRef.current : realBufferRef.current;
        await buffer.saveEpisode(bundle);
        setCounts((c) => ({ ...c, accepted: c.accepted + 1 }));
        setLastSaved({ episodeId: bundle.episodeId, specimenId, specimenIndex: sel.specimenIndex });
        if (specimenIndexRef.current <= sel.specimenIndex) setSpecimenIndex(sel.specimenIndex + 1);
        setLastResult({
          kind: "accepted",
          specimenId,
          episodeId: bundle.episodeId,
          peakFzN: pinch.quality.peakFzN,
          crackleDrops: pinch.quality.crackleDrops,
          maxShearN: pinch.quality.maxShearN,
          maxAreaMm2: pinch.quality.maxAreaMm2,
          maxPeakKpa: pinch.quality.maxPeakKpa,
          contactDurationS: pinch.quality.contactDurationS,
        });
        await refreshRows();
        if (!bundle.isMock) scheduleAutoUploadRef.current();
      } catch (err) {
        setNotice({
          tone: "error",
          msg: { key: "web_saving_failed", params: { message: err instanceof Error ? err.message : String(err) } },
        });
      } finally {
        setSavingCount((n) => n - 1);
      }
    },
    [refreshRows, setSpecimenIndex],
  );

  // ---------- frame path ----------
  const scheduleUiFrame = useCallback(() => {
    if (rafRef.current !== null) return;
    rafRef.current = requestAnimationFrame(() => {
      rafRef.current = null;
      setLiveFrame(latestCalRef.current);
    });
  }, []);

  const handleFrame = useCallback(
    (sample: HardwareFrameSample) => {
      latestRawRef.current = sample;
      const now = performance.now();
      lastFrameAtRef.current = now;
      const ft = frameTimesRef.current;
      ft.push(now);
      while (ft.length > 0 && now - ft[0] > 1500) ft.shift();

      const calMgr = calMgrRef.current;
      const step = calMgr.processFrame(sample);
      if (step.calibrationCompleted || step.calibrationRefused) {
        setCalibration(calMgr.getSnapshot());
      }
      latestCalRef.current = step.calibrated;
      onCalibratedFrameRef.current?.(step.calibrated);
      scheduleUiFrame();

      const cap = captureRef.current;
      const snap = calMgr.getSnapshot();
      if (!cap || recordingRef.current !== "armed" || !snap.calibrationValid || snap.status === "calibrating") {
        return;
      }
      const before = cap.currentState;
      const res = cap.step(step.calibrated);
      if (before === "idle" && res.state !== "idle") {
        selectionAtStartRef.current = {
          form: { ...formRef.current },
          specimenIndex: specimenIndexRef.current,
          shiftId: shiftIdRef.current,
          firmware: infoRef.current?.firmware ?? "unknown",
        };
      }
      if (res.state !== pinchPhaseRef.current) {
        pinchPhaseRef.current = res.state;
        setPinchPhase(res.state);
      }
      if (res.completedPinch) {
        const sel = selectionAtStartRef.current;
        selectionAtStartRef.current = null;
        void handleCompletedPinch(res.completedPinch, sel);
      }
    },
    [handleCompletedPinch, scheduleUiFrame],
  );

  const resetCaptureFor = useCallback((info: BoardInfo) => {
    infoRef.current = info;
    calMgrRef.current = new SafeCalibrationManager();
    setCalibration(null);
    captureRef.current = new SixPhasePinchCapture({
      fingerNames: info.fingerNames,
      nTaxelsPerFinger: info.generation === 4 ? 85 : 52,
    });
    selectionAtStartRef.current = null;
    pinchPhaseRef.current = "idle";
    setPinchPhase("idle");
    frameTimesRef.current = [];
    lastFrameAtRef.current = performance.now();
    connectedAtRef.current = performance.now();
    setMeasuredHz(0);
    setStreamWarning(null);
  }, []);

  // ---------- USB connection ----------
  const handleLost = useCallback(() => {
    const cur = connectionRef.current;
    if (cur.kind !== "connected" || modeRef.current !== "real") return;
    const wasMidPinch = pinchPhaseRef.current !== "idle";
    captureRef.current?.reset();
    selectionAtStartRef.current = null;
    pinchPhaseRef.current = "idle";
    setPinchPhase("idle");
    setRecording("off");
    calMgrRef.current = new SafeCalibrationManager();
    setCalibration(null);
    setLiveFrame(null);
    latestCalRef.current = null;
    const board = boardRef.current;
    boardRef.current = null;
    void board?.close();
    const next: ConnectionState = { kind: "lost", info: cur.info };
    connectionRef.current = next;
    setConnection(next);
    if (wasMidPinch) setLastResult({ kind: "interrupted" });
    // The Connect step shows the actionable "glove lost" message next to Reconnect.
    setNotice(null);
  }, []);

  const openPort = useCallback(
    async (port: SerialPortLike) => {
      const board = new HighSpeedWebSerialBoard(port);
      try {
        await board.open();
        const info = await board.initialize();
        if (info.fingerNames.length === 0) {
          throw new Error("High-Speed board reports zero active fingertips. Check FPC cables.");
        }
        boardRef.current = board;
        portRef.current = port;
        resetCaptureFor(info);
        const next: ConnectionState = { kind: "connected", info };
        connectionRef.current = next;
        setConnection(next);
        await board.startStreaming({
          onFrame: (sample) => handleFrame(sample),
          onWarning: (_msg, code) =>
            setStreamWarning({
              key: "web_sensor_warning",
              params: { code: `0x${(code ?? 0).toString(16).padStart(2, "0").toUpperCase()}` },
            }),
          onError: () => handleLost(),
          onDisconnect: () => handleLost(),
        });
        setConnectError(null);
        setNotice({ tone: "success", msg: { key: "glove_connected" } });
      } catch (err) {
        boardRef.current = null;
        await board.close().catch(() => undefined);
        throw err;
      }
    },
    [handleFrame, handleLost, resetCaptureFor],
  );

  const connectUsb = useCallback(async () => {
    setConnectError(null);
    const prev = connectionRef.current;
    const reconnecting = prev.kind === "lost";
    let port: SerialPortLike | null = null;
    if (reconnecting) {
      // Prefer an already-authorized port so no chooser is needed
      try {
        const ports = (await getNavigatorSerial()?.getPorts()) ?? [];
        port =
          ports.find((p) => p === portRef.current) ??
          ports.find((p) => p.getInfo?.().usbVendorId === PAXINI_USB_VENDOR_ID) ??
          null;
      } catch {
        port = null;
      }
    }
    const pending: ConnectionState = reconnecting ? { kind: "reconnecting", info: prev.info } : { kind: "connecting" };
    connectionRef.current = pending;
    setConnection(pending);
    try {
      if (!port) port = await requestPaxiniPort();
      await openPort(port);
    } catch (err) {
      const back: ConnectionState = reconnecting ? prev : { kind: "idle" };
      connectionRef.current = back;
      setConnection(back);
      setConnectError(describeConnectError(err));
    }
  }, [openPort]);

  const disconnect = useCallback(async () => {
    setRecording("off");
    captureRef.current?.reset();
    selectionAtStartRef.current = null;
    pinchPhaseRef.current = "idle";
    setPinchPhase("idle");
    const board = boardRef.current;
    boardRef.current = null;
    portRef.current = null;
    mockRef.current?.stop();
    mockRef.current = null;
    const idle: ConnectionState = { kind: "idle" };
    connectionRef.current = idle;
    setConnection(idle);
    setCalibration(null);
    setLiveFrame(null);
    latestCalRef.current = null;
    setMeasuredHz(0);
    setStreamWarning(null);
    await board?.close().catch(() => undefined);
  }, []);

  // Auto-reconnect when the same glove is plugged back in
  useEffect(() => {
    const target = getNavigatorSerial() as unknown as EventTarget | null;
    if (!target || typeof target.addEventListener !== "function") return;
    const onConnect = () => {
      if (connectionRef.current.kind === "lost") {
        setTimeout(() => void connectUsb(), 600);
      }
    };
    const onDisconnect = (ev: Event) => {
      if (ev.target && (ev.target as unknown) === portRef.current) handleLost();
    };
    target.addEventListener("connect", onConnect);
    target.addEventListener("disconnect", onDisconnect);
    return () => {
      target.removeEventListener("connect", onConnect);
      target.removeEventListener("disconnect", onDisconnect);
    };
  }, [connectUsb, handleLost]);

  // ---------- demo mode ----------
  const startDemo = useCallback(async () => {
    await disconnect();
    modeRef.current = "demo";
    setMode("demo");
    // Ground-truth labels never carry across the demo/real boundary
    setForm((f) => ({ ...f, freshness: "", productIdentity: "" }));
    const mock = new MockGen4Stream(["Thumb-Tip", "Index-Tip"]);
    mockRef.current = mock;
    resetCaptureFor(mock.info);
    const next: ConnectionState = { kind: "connected", info: mock.info };
    connectionRef.current = next;
    setConnection(next);
    setCounts({ accepted: 0, rejected: 0 });
    setLastResult(null);
    setLastSaved(null);
    setNotice({ tone: "warning", msg: { key: "web_demo_banner" } });
    mock.start((s) => handleFrame(s));
  }, [disconnect, handleFrame, resetCaptureFor]);

  const exitDemo = useCallback(async () => {
    await disconnect();
    modeRef.current = "real";
    setMode("real");
    setForm((f) => ({ ...f, freshness: "", productIdentity: "" }));
    setCounts({ accepted: 0, rejected: 0 });
    setLastResult(null);
    setLastSaved(null);
    setNotice(null);
  }, [disconnect]);

  const simulatePinch = useCallback((firm: boolean) => {
    mockRef.current?.triggerSimulatedPinch(firm);
  }, []);

  const clearDemoRecordings = useCallback(async () => {
    await demoBufferRef.current.clearMockEpisodes().catch(() => 0);
    await realBufferRef.current.clearMockEpisodes().catch(() => 0);
    if (modeRef.current === "demo") setLastSaved(null);
    await refreshRows();
  }, [refreshRows]);

  // ---------- stream watchdog: stalls and sample-rate ----------
  useEffect(() => {
    const id = setInterval(() => {
      if (connectionRef.current.kind !== "connected") return;
      const now = performance.now();
      const ft = frameTimesRef.current;
      while (ft.length > 0 && now - ft[0] > 1500) ft.shift();
      const hz = ft.length >= 2 ? (ft.length - 1) / ((ft[ft.length - 1] - ft[0]) / 1000 || 1) : 0;
      setMeasuredHz(hz);
      if (now - lastFrameAtRef.current > STALL_TIMEOUT_MS) {
        setStreamWarning({ key: "web_err_stalled" });
        return;
      }
      const nominal = infoRef.current?.nominalRateHz ?? 91;
      if (now - connectedAtRef.current > 3000 && (hz < nominal * 0.65 || hz > nominal * 1.4)) {
        setStreamWarning({ key: "sampling_rate_warning" });
      } else {
        setStreamWarning((w) => (w && (w.key === "web_err_stalled" || w.key === "sampling_rate_warning") ? null : w));
      }
    }, 1000);
    return () => clearInterval(id);
  }, []);

  // ---------- calibration ----------
  const calibrate = useCallback(() => {
    if (connectionRef.current.kind !== "connected") return;
    if (pinchPhaseRef.current !== "idle") return;
    const res = calMgrRef.current.beginCalibration(latestRawRef.current ?? undefined);
    setCalibration(calMgrRef.current.getSnapshot());
    if (!res.accepted) {
      setNotice({ tone: "error", msg: { key: "alert_recalibration_refused_under_load" } });
    }
  }, []);

  // ---------- recording control ----------
  const calibrationReady = Boolean(calibration?.calibrationValid) && calibration?.status !== "calibrating";
  const connected = connection.kind === "connected";
  const canRecord = connected && calibrationReady && labelProblems.length === 0 && !storageError;

  const startRecording = useCallback(() => {
    if (!canRecord) return;
    captureRef.current?.reset();
    selectionAtStartRef.current = null;
    pinchPhaseRef.current = "idle";
    setPinchPhase("idle");
    setRecording("armed");
    setNotice(null);
  }, [canRecord]);

  const pauseRecording = useCallback(() => {
    if (pinchPhaseRef.current !== "idle") setLastResult({ kind: "interrupted" });
    captureRef.current?.reset();
    selectionAtStartRef.current = null;
    pinchPhaseRef.current = "idle";
    setPinchPhase("idle");
    setRecording("off");
  }, []);

  // Lose the ability to record => stop recording
  useEffect(() => {
    if (recording === "armed" && (!connected || !calibration?.calibrationValid)) setRecording("off");
  }, [recording, connected, calibration?.calibrationValid]);

  const undoLast = useCallback(async () => {
    // Undo during an in-flight upload could race the confirmed delete: refuse it
    if (!lastSaved || pinchPhaseRef.current !== "idle" || uploadingRef.current) {
      setNotice({ tone: "info", msg: { key: "undo_nothing" } });
      return;
    }
    try {
      const updated = await activeBuffer().markUndone(lastSaved.episodeId);
      if (!updated) {
        setNotice({ tone: "warning", msg: { key: "web_undo_uploaded" } });
        setLastSaved(null);
        return;
      }
      setCounts((c) => ({ ...c, accepted: Math.max(0, c.accepted - 1) }));
      setSpecimenIndex(lastSaved.specimenIndex);
      setNotice({ tone: "info", msg: { key: "undo_done", params: { specimen_id: lastSaved.specimenId } } });
      setLastSaved(null);
      setLastResult(null);
      await refreshRows();
    } catch {
      setNotice({ tone: "error", msg: { key: "undo_failed" } });
    }
  }, [activeBuffer, lastSaved, refreshRows, setSpecimenIndex]);

  // ---------- upload ----------
  const uploadableCount = realRows.length;

  const upload = useCallback(
    async (trigger: "manual" | "auto" | "online" = "manual") => {
      if (uploadingRef.current || modeRef.current === "demo") return;
      uploadingRef.current = true;
      setUploading(true);
      setUploadProgress(null);
      if (trigger === "manual") setUploadNotice(null);
      try {
        const res = await flushBufferedShiftsToServer({
          buffer: realBufferRef.current,
          workerId: formRef.current.operatorId.trim() || "web_worker",
          onPartProgress: (p) => {
            if (p.status === "uploading") setUploadProgress({ part: p.partIndex, total: p.totalParts });
          },
        });
        retryOnOnlineRef.current = res.failures.some((f) => f.kind === "network");
        if (res.failures.length > 0) {
          const first = res.failures[0];
          if (res.deletedEpisodeCount > 0) {
            setUploadNotice({
              tone: "warning",
              msg: {
                key: "web_upload_partial",
                params: { done: res.deletedEpisodeCount, left: res.remainingPendingCount },
              },
            });
          } else {
            setUploadNotice({
              tone: "error",
              msg: { key: uploadFailureKey(first.kind), params: { message: first.message } },
            });
          }
        } else if (res.uploadedParts.length > 0) {
          const last = res.uploadedParts[res.uploadedParts.length - 1];
          setUploadNotice({
            tone: "success",
            msg: last.deduplicated && res.uploadedParts.length === 1
              ? { key: "web_upload_dedup", params: { path: last.remotePath } }
              : { key: "web_upload_success", params: { count: res.deletedEpisodeCount, path: last.remotePath } },
          });
        } else if (trigger === "manual") {
          setUploadNotice({ tone: "info", msg: { key: "all_data_sent" } });
        }
      } catch (err) {
        setUploadNotice({
          tone: "error",
          msg: { key: "web_upload_err_generic", params: { message: err instanceof Error ? err.message : String(err) } },
        });
      } finally {
        uploadingRef.current = false;
        setUploading(false);
        setUploadProgress(null);
        await refreshRows();
      }
    },
    [refreshRows],
  );

  const scheduleAutoUploadRef = useRef<() => void>(() => undefined);
  scheduleAutoUploadRef.current = () => {
    if (!uploadParamsRef.current.autoUpload) return;
    if (autoUploadTimerRef.current) clearTimeout(autoUploadTimerRef.current);
    autoUploadTimerRef.current = setTimeout(() => {
      autoUploadTimerRef.current = null;
      // Never upload in the middle of a pinch; try again later
      if (pinchPhaseRef.current !== "idle") {
        scheduleAutoUploadRef.current();
        return;
      }
      void upload("auto");
    }, AUTO_UPLOAD_DELAY_MS);
  };

  useEffect(() => {
    const onOnline = () => {
      if (retryOnOnlineRef.current) void upload("online");
    };
    window.addEventListener("online", onOnline);
    return () => window.removeEventListener("online", onOnline);
  }, [upload]);

  const downloadBackup = useCallback(async () => {
    try {
      const archives = await buildLocalBackupArchives({
        buffer: realBufferRef.current,
        workerId: formRef.current.operatorId.trim() || "web_worker",
      });
      for (const a of archives) {
        const copy = new Uint8Array(a.zipBytes.byteLength);
        copy.set(a.zipBytes);
        const blob = new Blob([copy.buffer], { type: "application/zip" });
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = `paxini_backup_${a.shiftId}.zip`;
        document.body.appendChild(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(url), 5000);
      }
      if (archives.length === 0) setUploadNotice({ tone: "info", msg: { key: "web_pending_empty" } });
    } catch (err) {
      setUploadNotice({
        tone: "error",
        msg: { key: "web_err_generic", params: { message: err instanceof Error ? err.message : String(err) } },
      });
    }
  }, []);

  // Clear the "restored from an earlier session" banner once the queue is empty
  useEffect(() => {
    if (realRows.length === 0) setRestoredCount(0);
  }, [realRows.length]);

  // ---------- leave-page protection ----------
  const dataAtRisk =
    pinchPhase !== "idle" || savingCount > 0 || uploading || (mode === "real" && uploadableCount > 0);
  useEffect(() => {
    if (!dataAtRisk) return;
    const handler = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = "";
      return "";
    };
    window.addEventListener("beforeunload", handler);
    return () => window.removeEventListener("beforeunload", handler);
  }, [dataAtRisk]);

  // ---------- Rerun tile action dispatcher ----------
  const handleWorkerAction = useCallback(
    (action: WorkerActionKey) => {
      const langChoice = languageCodeForControlKey(action);
      if (langChoice) {
        setLang(langChoice);
        return;
      }
      switch (action) {
        case "calibrate":
          calibrate();
          return;
        case "record":
          if (recordingRef.current === "armed") pauseRecording();
          else startRecording();
          return;
        case "undo":
          void undoLast();
          return;
        case "task":
          if (pinchPhaseRef.current !== "idle") return;
          setForm((prev) => ({ ...prev, task: nextCollectorTask(prev.task) }));
          return;
        case "condition":
          if (pinchPhaseRef.current !== "idle") return;
          setForm((prev) => ({
            ...prev,
            freshness: nextFreshnessLabel(prev.freshness, prev.task),
          }));
          return;
        case "product":
          if (pinchPhaseRef.current !== "idle") return;
          setForm((prev) => ({
            ...prev,
            productIdentity: nextProductIdentity(prev.productIdentity),
          }));
          return;
        case "sim_soft":
          if (modeRef.current === "demo" && recordingRef.current === "armed") {
            simulatePinch(false);
          }
          return;
        case "sim_firm":
          if (modeRef.current === "demo" && recordingRef.current === "armed") {
            simulatePinch(true);
          }
          return;
      }
    },
    [calibrate, pauseRecording, setLang, simulatePinch, startRecording, undoLast],
  );

  // ---------- keyboard shortcuts (Worker Mode parity) ----------
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || tag === "BUTTON") return;
      const k = e.key.toLowerCase();
      if (k === "p") {
        e.preventDefault();
        if (recordingRef.current === "armed") pauseRecording();
        else startRecording();
      } else if (k === "u") {
        e.preventDefault();
        void undoLast();
      } else if (k === "r") {
        e.preventDefault();
        calibrate();
      } else if (k === "l") {
        e.preventDefault();
        const idx = DESKTOP_LANGUAGE_ORDER.indexOf(langRef.current);
        setLang(DESKTOP_LANGUAGE_ORDER[(idx + 1) % DESKTOP_LANGUAGE_ORDER.length]);
      } else if (k === "1" || k === "2" || k === "3" || k === "4") {
        e.preventDefault();
        const code = DESKTOP_LANGUAGE_ORDER[Number(k) - 1];
        if (code) setLang(code);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [calibrate, pauseRecording, setLang, startRecording, undoLast]);

  return {
    // environment
    support,
    gloveBlockedKey: support ? gloveUnsupportedReasonKey(support) : null,
    lang,
    setLang,
    mode,
    shiftId: shiftIdRef.current,
    // connection
    connection,
    connectError,
    streamWarning,
    measuredHz,
    liveFrame,
    onCalibratedFrameRef,
    connectUsb,
    disconnect,
    startDemo,
    exitDemo,
    simulatePinch,
    handleWorkerAction,
    // calibration
    calibration,
    calibrationReady,
    calibrate,
    // labels
    form,
    setForm,
    labelProblems,
    specimenIndex,
    nextSpecimenId: form.batchId.trim() ? specimenIdFor(form.batchId, specimenIndex) : null,
    // recording
    recording,
    canRecord,
    startRecording,
    pauseRecording,
    pinchPhase,
    lastResult,
    counts,
    canUndo: Boolean(lastSaved) && pinchPhase === "idle" && !uploading,
    undoLast,
    notice,
    dismissNotice: () => setNotice(null),
    // storage & upload
    realRows,
    demoRows,
    storageError,
    restoredCount,
    dismissRestored: () => setRestoredCount(0),
    autoUpload,
    setAutoUpload,
    uploading,
    uploadProgress,
    uploadNotice,
    upload: () => upload("manual"),
    downloadBackup,
    clearDemoRecordings,
    service,
    datasetRepo: service.kind === "ready" ? service.repo : DEFAULT_DATASET_REPO,
  };
}

export type Collector = ReturnType<typeof useCollector>;
