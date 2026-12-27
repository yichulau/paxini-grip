"use client";

import React, { useId } from "react";
import {
  FRESHNESS_LABELS,
  KNOWN_PRODUCT_IDENTITIES,
  WORKER_LANGUAGE_CHOICES,
  computeContactMetrics,
  humanizeSlug,
  t,
  type CollectorTask,
  type FreshnessLabel,
  type MessageRef,
  type PendingRow,
} from "@/lib";
import { LiveTactileCanvas } from "./LiveTactileCanvas";
import { useCollector, type Collector, type Notice } from "./collector/useCollector";

type Tr = (key: string, params?: Record<string, string | number>) => string;

const MIN_PEAK_N = 0.45;
const MAX_PEAK_N = 22;
const METER_FULL_N = 25;

function meterPos(n: number): number {
  return Math.sqrt(Math.max(0, Math.min(METER_FULL_N, n)) / METER_FULL_N) * 100;
}

function toneClass(tone: Notice["tone"]): string {
  return tone === "success" ? "banner-ok" : tone === "warning" ? "banner-warn" : tone === "error" ? "banner-err" : "banner-info";
}

function Msg({ tr, msg }: { tr: Tr; msg: MessageRef }) {
  return <>{tr(msg.key, msg.params)}</>;
}

function StepCard(props: {
  num: number;
  title: string;
  state: "done" | "active" | "todo";
  chip?: React.ReactNode;
  children: React.ReactNode;
}) {
  const id = useId();
  return (
    <section className={`card step-${props.state}`} aria-labelledby={id}>
      <div className="card-head">
        <span className="step-num" aria-hidden="true">
          {props.state === "done" ? "✓" : props.num}
        </span>
        <h2 id={id}>{props.title}</h2>
        {props.chip}
      </div>
      {props.children}
    </section>
  );
}

// ---------------------------------------------------------------- step 1
function ConnectStep({ c, tr }: { c: Collector; tr: Tr }) {
  const conn = c.connection;
  const connected = conn.kind === "connected";
  const busy = conn.kind === "connecting" || conn.kind === "reconnecting";
  const demo = c.mode === "demo";
  const chip = demo ? (
    <span className="chip chip-demo">{tr("web_demo_badge")}</span>
  ) : connected ? (
    <span className="chip chip-ok">{tr("status_glove_connected")}</span>
  ) : conn.kind === "lost" || conn.kind === "reconnecting" ? (
    <span className="chip chip-err">{tr("status_glove_reconnecting")}</span>
  ) : (
    <span className="chip">{tr("status_glove_disconnected")}</span>
  );

  return (
    <StepCard num={1} title={tr("web_step_connect")} state={connected ? "done" : "active"} chip={chip}>
      {c.gloveBlockedKey && !demo && (
        <div className="unsupported" role="alert">
          <h3>{tr("web_unsupported_title")}</h3>
          <p>{tr(c.gloveBlockedKey)}</p>
          <p style={{ marginTop: 6 }}>{tr("web_unsupported_still")}</p>
        </div>
      )}

      {!connected && !demo && (
        <ol className="steps-list">
          <li>{tr("web_connect_hint_cable")}</li>
          <li>{tr("web_connect_hint_click")}</li>
          <li>{tr("web_connect_hint_close_other")}</li>
        </ol>
      )}

      {connected && (
        <p className="hint">
          {tr("web_connected_detail", {
            fingers: conn.info.fingerNames.length,
            names: conn.info.fingerNames.join(", "),
            firmware: conn.info.firmware,
          })}
          {" · "}
          <span className="nowrap" aria-label={tr("web_rate_label")}>
            {c.measuredHz.toFixed(0)} Hz
          </span>
        </p>
      )}

      {(conn.kind === "lost" || conn.kind === "reconnecting") && (
        <p className="inline-msg banner-err" role="alert">
          {tr("web_glove_lost")}
        </p>
      )}

      <div className="btn-row">
        {!demo && !connected && (
          <button
            type="button"
            className="btn btn-primary btn-lg"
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
          <button type="button" className="btn" onClick={() => void c.disconnect()}>
            {tr("web_disconnect_glove")}
          </button>
        )}
        {!demo && !connected && !busy && (
          <button type="button" className="btn btn-demo" onClick={() => void c.startDemo()}>
            {tr("web_start_demo")}
          </button>
        )}
        {demo && (
          <button type="button" className="btn btn-demo" onClick={() => void c.exitDemo()}>
            {tr("web_exit_demo")}
          </button>
        )}
      </div>

      {c.connectError && (
        <p className="inline-msg banner-err" role="alert">
          <Msg tr={tr} msg={c.connectError} />
        </p>
      )}
      {c.streamWarning && connected && (
        <p className="inline-msg banner-warn" role="status">
          <Msg tr={tr} msg={c.streamWarning} />
        </p>
      )}
    </StepCard>
  );
}

// ---------------------------------------------------------------- step 2
function CalibrateStep({ c, tr }: { c: Collector; tr: Tr }) {
  const connected = c.connection.kind === "connected";
  const cal = c.calibration;
  const status = cal?.status ?? "uncalibrated";
  const calibrating = status === "calibrating";
  const chip = calibrating ? (
    <span className="chip chip-warn">{tr("status_cal_calibrating")}</span>
  ) : c.calibrationReady ? (
    <span className="chip chip-ok">{tr("status_cal_ready")}</span>
  ) : (
    <span className="chip">{tr("status_cal_required")}</span>
  );
  const state = c.calibrationReady ? "done" : connected ? "active" : "todo";
  const failedKey =
    status === "refused_under_load" ? "alert_recalibration_refused_under_load" : status === "hand_moved" ? "hand_moved_retry" : null;

  return (
    <StepCard num={2} title={tr("web_step_calibrate")} state={state} chip={chip}>
      <ol className="steps-list">
        <li>{tr("web_calibrate_hint_open")}</li>
        <li>{tr("web_calibrate_hint_free_air")}</li>
        <li>{tr("web_calibrate_hint_still")}</li>
      </ol>
      <div className="btn-row">
        <button
          type="button"
          className={`btn ${c.calibrationReady ? "" : "btn-primary"}`}
          onClick={c.calibrate}
          disabled={!connected || calibrating || c.pinchPhase !== "idle"}
        >
          {c.calibrationReady ? tr("button_recalibrate") : tr("web_tare_calibrate")}
        </button>
      </div>
      <div role="status" aria-live="polite">
        {calibrating && <p className="inline-msg banner-info">{tr("hold_hand_open")}</p>}
        {failedKey && <p className="inline-msg banner-err">{tr(failedKey)}</p>}
        {status === "ready" && cal?.calibrationTimestamp && (
          <p className="inline-msg banner-ok">
            {tr("calibration_complete")}{" "}
            {tr("web_calibrated_at", { time: new Date(cal.calibrationTimestamp).toLocaleTimeString() })}
          </p>
        )}
      </div>
    </StepCard>
  );
}

// ---------------------------------------------------------------- step 3
function LabelsStep({ c, tr }: { c: Collector; tr: Tr }) {
  const f = c.form;
  const problems = new Set(c.labelProblems);
  const ready = problems.size === 0;
  const set = (patch: Partial<typeof f>) => c.setForm((prev) => ({ ...prev, ...patch }));
  const locked = c.pinchPhase !== "idle";
  const ids = { batch: useId(), op: useId(), product: useId(), freshness: useId() };

  const batchErr = problems.has("web_label_required_batch")
    ? "web_label_required_batch"
    : problems.has("web_label_invalid_batch")
      ? "web_label_invalid_batch"
      : null;
  const opErr = problems.has("web_label_required_operator")
    ? "web_label_required_operator"
    : problems.has("web_label_invalid_operator")
      ? "web_label_invalid_operator"
      : null;

  return (
    <StepCard
      num={3}
      title={tr("web_step_labels")}
      state={ready ? "done" : c.calibrationReady ? "active" : "todo"}
      chip={ready ? <span className="chip chip-ok">{tr("web_labels_ready")}</span> : <span className="chip">{tr("web_labels_incomplete")}</span>}
    >
      <p className="hint">
        <strong>{tr("web_labels_hint_verified")}</strong> {tr("web_labels_hint_never_guess")}
      </p>
      <fieldset disabled={locked} style={{ border: 0, padding: 0, margin: 0 }}>
        <div className="field" role="radiogroup" aria-label={tr("web_task_label")}>
          <span className="label">{tr("web_task_label")}</span>
          <div className="radio-group">
            {(["freshness", "product_identity"] as CollectorTask[]).map((task) => (
              <label key={task} className="radio-pill">
                <input
                  type="radio"
                  name="task"
                  value={task}
                  checked={f.task === task}
                  onChange={() => set({ task })}
                />
                {tr(`web_task_${task}`)}
              </label>
            ))}
          </div>
        </div>

        <div className="field">
          <label htmlFor={ids.freshness}>{tr("web_freshness_label")}</label>
          <select
            id={ids.freshness}
            value={f.freshness}
            onChange={(e) => set({ freshness: e.target.value as FreshnessLabel | "" })}
          >
            <option value="">{f.task === "freshness" ? tr("web_choose") : tr("web_freshness_not_verified")}</option>
            {FRESHNESS_LABELS.map((lbl) => (
              <option key={lbl} value={lbl}>
                {tr(`condition_${lbl}`)}
              </option>
            ))}
          </select>
        </div>

        <div className="field">
          <label htmlFor={ids.product}>{tr("web_product_label")}</label>
          <select
            id={ids.product}
            value={f.productIdentity}
            onChange={(e) => set({ productIdentity: e.target.value })}
          >
            <option value="">{tr("web_choose")}</option>
            {KNOWN_PRODUCT_IDENTITIES.map((sku) => (
              <option key={sku} value={sku}>
                {humanizeSlug(sku)}
              </option>
            ))}
          </select>
        </div>

        <div className="field-row">
          <div className="field">
            <label htmlFor={ids.batch}>{tr("web_batch_id_label")}</label>
            <input
              id={ids.batch}
              value={f.batchId}
              autoComplete="off"
              spellCheck={false}
              placeholder="B20261227-01"
              aria-invalid={Boolean(batchErr && f.batchId)}
              aria-describedby={`${ids.batch}-help`}
              onChange={(e) => set({ batchId: e.target.value })}
            />
            <span id={`${ids.batch}-help`} className="help">
              {batchErr && f.batchId ? tr(batchErr) : tr("web_batch_id_hint")}
            </span>
          </div>
          <div className="field">
            <label htmlFor={ids.op}>{tr("web_operator_label")}</label>
            <input
              id={ids.op}
              value={f.operatorId}
              autoComplete="off"
              spellCheck={false}
              placeholder="worker_07"
              aria-invalid={Boolean(opErr && f.operatorId)}
              aria-describedby={`${ids.op}-help`}
              onChange={(e) => set({ operatorId: e.target.value })}
            />
            <span id={`${ids.op}-help`} className="help">
              {opErr && f.operatorId ? tr(opErr) : tr("web_operator_hint")}
            </span>
          </div>
        </div>
      </fieldset>
      {!ready && (
        <ul className="hint" style={{ margin: 0, paddingLeft: 18 }}>
          {c.labelProblems.map((k) => (
            <li key={k}>{tr(k)}</li>
          ))}
        </ul>
      )}
    </StepCard>
  );
}

// ---------------------------------------------------------------- step 4
function promptKey(c: Collector): { key: string; sub?: string } {
  const conn = c.connection.kind;
  if (conn === "lost" || conn === "reconnecting") return { key: "reconnecting_glove" };
  if (conn !== "connected") return { key: "connect_glove" };
  if (c.calibration?.status === "calibrating") return { key: "hold_hand_open" };
  if (!c.calibrationReady) return { key: "web_calibrate_needed" };
  if (c.labelProblems.length > 0) return { key: "web_labels_needed" };
  if (c.recording !== "armed") return { key: "web_press_start" };
  if (c.pinchPhase === "contact") return { key: "hold_pinch" };
  if (c.pinchPhase === "releasing" || c.pinchPhase === "post_recovery") return { key: "release_bread" };
  if (c.lastResult?.kind === "accepted") return { key: "pinch_bread", sub: "next_bread" };
  if (c.lastResult?.kind === "rejected") return { key: "pinch_bread", sub: "try_again" };
  return { key: "pinch_bread" };
}

function LiveMetrics({ c, tr }: { c: Collector; tr: Tr }) {
  const frame = c.liveFrame;
  const names = c.connection.kind === "connected" ? c.connection.info.fingerNames : [];
  let maxFz = 0;
  const rows = names.map((name) => {
    const f = frame?.calibratedForcesN[name] ?? [0, 0, 0];
    const [area, kpa, shear] = computeContactMetrics(f, frame?.calibratedTaxelsLsb[name] ?? []);
    maxFz = Math.max(maxFz, f[2]);
    return { name, fz: f[2], shear, area, kpa };
  });
  const tooHard = maxFz > MAX_PEAK_N;
  return (
    <>
      <div className="live">
        <LiveTactileCanvas
          frame={frame}
          fingerNames={names}
          waitingText={tr("web_live_waiting")}
          ariaLabel={tr("web_live_aria")}
        />
      </div>
      <div aria-hidden="true">
        <div className="meter">
          <div className={`meter-fill ${tooHard ? "too-hard" : ""}`} style={{ width: `${meterPos(maxFz)}%` }} />
          <div className="meter-tick" style={{ left: `${meterPos(MIN_PEAK_N)}%` }} />
          <div className="meter-tick" style={{ left: `${meterPos(MAX_PEAK_N)}%` }} />
        </div>
        <div className="meter-legend">
          <span>{tr("web_meter_force", { value: maxFz.toFixed(1) })}</span>
          <span>{tr("web_meter_range", { min: MIN_PEAK_N, max: MAX_PEAK_N })}</span>
        </div>
      </div>
      {rows.length > 0 && (
        <div className="metrics">
          {rows.map((r) => (
            <div className="metric" key={r.name}>
              <div className="metric-name">
                <span>{r.name}</span>
              </div>
              <dl>
                <dt>{tr("web_metric_force")}</dt>
                <dd>{r.fz.toFixed(2)} N</dd>
                <dt>{tr("web_metric_shear")}</dt>
                <dd>{r.shear.toFixed(2)} N</dd>
                <dt>{tr("web_metric_area")}</dt>
                <dd>{r.area.toFixed(0)} mm²</dd>
                <dt>{tr("web_metric_pressure")}</dt>
                <dd>{r.kpa.toFixed(0)} kPa</dd>
              </dl>
            </div>
          ))}
        </div>
      )}
    </>
  );
}

function RecordStep({ c, tr }: { c: Collector; tr: Tr }) {
  const p = promptKey(c);
  const armed = c.recording === "armed";
  const f = c.form;
  const r = c.lastResult;
  const labelSummary = [
    f.freshness ? tr(`condition_${f.freshness}`) : tr("web_freshness_not_verified"),
    f.productIdentity ? humanizeSlug(f.productIdentity) : "—",
  ].join(" · ");

  return (
    <StepCard
      num={4}
      title={tr("web_step_record")}
      state={armed ? "active" : c.canRecord ? "active" : "todo"}
      chip={
        armed ? (
          <span className="chip chip-ok">● {tr("web_recording_on")}</span>
        ) : (
          <span className="chip">{tr("status_paused")}</span>
        )
      }
    >
      <p className="prompt" role="status" aria-live="assertive">
        {tr(p.key)}
      </p>
      {p.sub && <p className="prompt-sub">{tr(p.sub)}</p>}

      {c.labelProblems.length === 0 && (
        <div className="recording-as">
          {tr("web_recording_as", {
            labels: labelSummary,
            specimen: c.nextSpecimenId ?? "—",
          })}
        </div>
      )}

      <LiveMetrics c={c} tr={tr} />

      <div className="stats">
        <div className="stat">
          <div className="stat-label">{tr("hud_specimen")}</div>
          <div className="stat-value">{c.nextSpecimenId ? `S${String(c.specimenIndex).padStart(4, "0")}` : "—"}</div>
        </div>
        <div className="stat">
          <div className="stat-label">{tr("hud_accepted")}</div>
          <div className="stat-value">{c.counts.accepted}</div>
        </div>
        <div className="stat">
          <div className="stat-label">{tr("hud_rejected")}</div>
          <div className="stat-value">{c.counts.rejected}</div>
        </div>
      </div>

      <div aria-live="polite">
        {r?.kind === "accepted" && (
          <div className="result result-ok">
            <strong>{tr("sample_recorded")}</strong>{" "}
            {tr("web_last_result_accepted", {
              specimen_id: r.specimenId,
              peak: r.peakFzN.toFixed(1),
              drops: r.crackleDrops,
              area: r.maxAreaMm2.toFixed(0),
              seconds: r.contactDurationS.toFixed(1),
            })}
          </div>
        )}
        {r?.kind === "rejected" && (
          <div className="result result-bad">
            <strong>{tr("sample_rejected")}</strong> {r.reasonKey ? tr(r.reasonKey) : tr("try_again")}
          </div>
        )}
        {r?.kind === "interrupted" && <div className="result result-warn">{tr("web_pinch_interrupted")}</div>}
      </div>

      <p className="hint">{tr("web_record_one_bread_rule")}</p>

      <div className="btn-row">
        {armed ? (
          <button type="button" className="btn btn-lg" onClick={c.pauseRecording}>
            {tr("button_pause")}
          </button>
        ) : (
          <button type="button" className="btn btn-primary btn-lg" onClick={c.startRecording} disabled={!c.canRecord}>
            {tr("web_start_recording")}
          </button>
        )}
        <button type="button" className="btn" onClick={() => void c.undoLast()} disabled={!c.canUndo}>
          {tr("button_undo")}
        </button>
        {c.mode === "demo" && (
          <>
            <button type="button" className="btn btn-demo" onClick={() => c.simulatePinch(false)} disabled={!armed}>
              {tr("web_simulate_soft")}
            </button>
            <button type="button" className="btn btn-demo" onClick={() => c.simulatePinch(true)} disabled={!armed}>
              {tr("web_simulate_firm")}
            </button>
          </>
        )}
      </div>
    </StepCard>
  );
}

// ---------------------------------------------------------------- step 5
function PendingTable({ rows, tr, lang }: { rows: PendingRow[]; tr: Tr; lang: string }) {
  if (rows.length === 0) return <p className="hint">{tr("web_pending_empty")}</p>;
  const bcp47 = WORKER_LANGUAGE_CHOICES.find((l) => l.code === lang)?.bcp47 ?? "en";
  return (
    <div className="table-wrap">
      <table className="pending">
        <caption className="sr-only">{tr("web_pending_title")}</caption>
        <thead>
          <tr>
            <th scope="col">{tr("web_col_time")}</th>
            <th scope="col">{tr("web_col_specimen")}</th>
            <th scope="col">{tr("web_col_label")}</th>
            <th scope="col">{tr("web_col_status")}</th>
          </tr>
        </thead>
        <tbody>
          {rows
            .slice()
            .reverse()
            .map((r) => (
              <tr key={r.episodeId}>
                <td>{new Date(r.recordedAtUtc).toLocaleString(bcp47, { dateStyle: "short", timeStyle: "short" })}</td>
                <td>{r.specimenId}</td>
                <td>
                  {[r.freshness ? tr(`condition_${r.freshness}`) : null, r.productIdentity ? humanizeSlug(r.productIdentity) : null]
                    .filter(Boolean)
                    .join(" · ") || "—"}
                </td>
                <td className={r.status === "failed" ? "status err" : "status"}>
                  {r.status === "failed"
                    ? tr("web_status_failed", { attempts: r.attempts, error: r.lastError ?? "" })
                    : tr(`web_status_${r.status}`)}
                </td>
              </tr>
            ))}
        </tbody>
      </table>
    </div>
  );
}

function UploadStep({ c, tr }: { c: Collector; tr: Tr }) {
  const ids = { secret: useId() };
  const pending = c.realRows.length;
  const canUpload =
    pending > 0 && !c.secretProblem && c.publicAck && !c.uploading && c.mode === "real";
  const datasetUrl = `https://huggingface.co/datasets/${c.datasetRepo}`;

  if (c.mode === "demo") {
    return (
      <StepCard num={5} title={tr("web_step_upload")} state="todo" chip={<span className="chip chip-demo">{tr("web_demo_badge")}</span>}>
        <p className="inline-msg banner-demo">{tr("web_demo_upload_disabled")}</p>
        <p className="hint" style={{ marginTop: 10 }}>
          {tr("web_demo_count", { count: c.demoRows.length })}
          {pending > 0 && ` ${tr("web_demo_real_waiting", { count: pending })}`}
        </p>
        <PendingTable rows={c.demoRows} tr={tr} lang={c.lang} />
        {c.demoRows.length > 0 && (
          <div className="btn-row" style={{ marginTop: 10 }}>
            <button type="button" className="btn btn-demo" onClick={() => void c.clearDemoRecordings()}>
              {tr("web_clear_demo")}
            </button>
          </div>
        )}
      </StepCard>
    );
  }

  const serviceChip =
    c.service.kind === "ready" ? (
      <span className="chip chip-ok">{tr("web_service_ready")}</span>
    ) : c.service.kind === "checking" ? (
      <span className="chip">{tr("web_service_checking")}</span>
    ) : c.service.kind === "not_configured" ? (
      <span className="chip chip-err">{tr("web_service_not_configured")}</span>
    ) : (
      <span className="chip chip-warn">{tr("web_service_unreachable")}</span>
    );

  return (
    <StepCard num={5} title={tr("web_step_upload")} state={pending > 0 ? "active" : "todo"} chip={serviceChip}>
      <div className="inline-msg banner-warn" style={{ marginTop: 0, marginBottom: 10 }}>
        <strong>{tr("web_public_notice_title")}</strong>{" "}
        {tr("web_public_notice_body")}{" "}
        <a href={datasetUrl} target="_blank" rel="noreferrer noopener">
          {c.datasetRepo}
        </a>
      </div>

      <label className="check">
        <input type="checkbox" checked={c.publicAck} onChange={(e) => c.setPublicAck(e.target.checked)} />
        <span>{tr("web_public_ack")}</span>
      </label>

      <div className="field" style={{ marginTop: 8 }}>
        <label htmlFor={ids.secret}>{tr("web_access_secret")}</label>
        <input
          id={ids.secret}
          type="password"
          autoComplete="off"
          spellCheck={false}
          value={c.accessSecret}
          aria-invalid={c.secretProblem === "web_err_hf_token"}
          aria-describedby={`${ids.secret}-help`}
          onChange={(e) => c.setAccessSecret(e.target.value)}
        />
        <span id={`${ids.secret}-help`} className="help">
          {c.secretProblem === "web_err_hf_token" ? (
            <span style={{ color: "var(--err)", fontWeight: 600 }}>{tr("web_err_hf_token")}</span>
          ) : (
            tr("web_access_secret_hint")
          )}
        </span>
      </div>

      <label className="check">
        <input type="checkbox" checked={c.autoUpload} onChange={(e) => c.setAutoUpload(e.target.checked)} />
        <span>{tr("web_auto_upload")}</span>
      </label>

      <p className="hint" style={{ marginTop: 8 }}>
        {pending > 0 ? tr("web_upload_waiting", { count: pending }) : tr("web_pending_empty")}
      </p>

      <div className="btn-row">
        <button type="button" className="btn btn-primary" onClick={() => void c.upload()} disabled={!canUpload}>
          {c.uploading
            ? c.uploadProgress
              ? tr("web_upload_progress", { part: c.uploadProgress.part, total: c.uploadProgress.total })
              : tr("status_sync_syncing")
            : tr("web_upload_now")}
        </button>
        <button type="button" className="btn" onClick={() => void c.downloadBackup()} disabled={pending === 0}>
          {tr("web_download_backup")}
        </button>
      </div>
      {pending > 0 && !canUpload && !c.uploading && (
        <p className="hint" style={{ marginTop: 6 }}>
          {!c.publicAck ? tr("web_upload_need_ack") : c.secretProblem ? tr(c.secretProblem) : null}
        </p>
      )}
      <p className="hint" style={{ marginTop: 6 }}>{tr("web_backup_hint")}</p>

      {c.uploadNotice && (
        <p className={`inline-msg ${toneClass(c.uploadNotice.tone)}`} role="status" aria-live="polite">
          <Msg tr={tr} msg={c.uploadNotice.msg} />
        </p>
      )}

      {pending > 0 && (
        <>
          <h3 style={{ fontSize: 14, margin: "14px 0 6px" }}>{tr("web_pending_title")}</h3>
          <PendingTable rows={c.realRows} tr={tr} lang={c.lang} />
        </>
      )}
    </StepCard>
  );
}

// ---------------------------------------------------------------- shell
export function CollectorShell() {
  const c = useCollector();
  const tr: Tr = (key, params) => t(key, c.lang, params);

  return (
    <div className="app">
      <header className="app-header">
        <div>
          <h1 className="app-title">
            {tr("app_title")}
            <span className="chip">{tr("web_subtitle")}</span>
            {c.mode === "demo" && <span className="chip chip-demo">{tr("web_demo_badge")}</span>}
          </h1>
          <p className="app-subtitle">{tr("web_collection_only")}</p>
        </div>
        <nav className="lang-picker" aria-label={tr("hud_language")}>
          {WORKER_LANGUAGE_CHOICES.map((choice) => (
            <button
              key={choice.code}
              type="button"
              className="btn"
              lang={choice.bcp47}
              aria-pressed={c.lang === choice.code}
              onClick={() => c.setLang(choice.code)}
            >
              {choice.nativeLabel}
            </button>
          ))}
        </nav>
      </header>

      {c.mode === "demo" && (
        <div className="banner banner-demo" role="alert">
          <p>{tr("web_demo_banner")}</p>
        </div>
      )}
      {c.storageError && (
        <div className="banner banner-err" role="alert">
          <p>{tr("web_storage_unavailable")}</p>
        </div>
      )}
      {c.restoredCount > 0 && c.mode === "real" && (
        <div className="banner banner-info" role="status">
          <p>{tr("web_restored_pending", { count: c.restoredCount })}</p>
          <button type="button" className="btn-link" onClick={c.dismissRestored} aria-label={tr("web_dismiss")}>
            ×
          </button>
        </div>
      )}
      {c.notice && (
        <div className={`banner ${toneClass(c.notice.tone)}`} role={c.notice.tone === "error" ? "alert" : "status"}>
          <p>
            <Msg tr={tr} msg={c.notice.msg} />
          </p>
          <button type="button" className="btn-link" onClick={c.dismissNotice} aria-label={tr("web_dismiss")}>
            ×
          </button>
        </div>
      )}

      <main className="grid">
        <div className="col">
          <ConnectStep c={c} tr={tr} />
          <CalibrateStep c={c} tr={tr} />
          <LabelsStep c={c} tr={tr} />
        </div>
        <div className="col">
          <RecordStep c={c} tr={tr} />
          <UploadStep c={c} tr={tr} />
        </div>
      </main>

      <footer className="footer">
        <span>
          {tr("web_shortcuts_label")} <kbd>P</kbd> {tr("web_shortcut_pause")} · <kbd>U</kbd> {tr("button_undo")} ·{" "}
          <kbd>R</kbd> {tr("button_recalibrate")}
        </span>
        <span>
          {tr("web_shift_label")}: <code>{c.shiftId || "—"}</code>
        </span>
      </footer>
    </div>
  );
}
