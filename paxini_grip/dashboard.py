"""Streamlit dashboard: `paxini-grip dashboard --mock` (or `streamlit run host/paxini_grip/dashboard.py -- --mock`).

Shows the force-vs-depth curve, an n-taxel heatmap per fingertip, the live
firmness number and the freshness prediction, with one button per test.
In hardware mode the curve updates live while the rig moves; in mock mode the
simulated test is replayed at real speed (toggle in the sidebar).
"""
from __future__ import annotations

import argparse
import sys
import zlib
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from paxini_grip import features as feat
from paxini_grip.features import pass_fail
from paxini_grip import ml
from paxini_grip.bread_model import BREAD_TYPE_FACTOR, SampleSpec
from paxini_grip.logging_io import SampleMeta, append_panel_row
from paxini_grip.qa_protocols import PROTOCOLS
from paxini_grip.session import Session, panel_features
from paxini_grip.gen import active_profile, set_generation
from paxini_grip.sync import n_sensors, taxel_matrix
from paxini_grip.taxels import taxel_xy

ap = argparse.ArgumentParser()
ap.add_argument("--mock", action="store_true")
ap.add_argument("--model", default="models/baseline.joblib")
ap.add_argument("--sensor-gen", type=int, choices=[3, 4], default=3)
ARGS, _ = ap.parse_known_args(sys.argv[1:])
set_generation(ARGS.sensor_gen)

st.set_page_config(page_title="Paxini-Grip bread QA", layout="wide")
st.title("Paxini-Grip · tactile texture analyzer")
_P = active_profile()
st.caption(f"6 × Paxini GEN{_P.gen} fingertips on 3 boards ({_P.n_taxels} taxels each): press head · pinch gripper · handheld probe, plus a 1080p camera"
           + ("  ·  GEN4 mode is EXPERIMENTAL (UART protocol unverified)" if _P.gen == 4 else ""))

# ---- sidebar -----------------------------------------------------------------
sb = st.sidebar
mode = sb.radio("Mode", ["Mock (simulated)", "Hardware"], index=0 if ARGS.mock else 1)
mock = mode.startswith("Mock")
sb.subheader("Sample")
sample_id = sb.text_input("Sample ID", "S0001")
bread_type = sb.selectbox("Bread type", list(BREAD_TYPE_FACTOR))
product = sb.selectbox("Product", ["bread", "dough"])
side = sb.selectbox("Side", ["crumb", "crust"])
age_h = sb.number_input("Age (hours since baking)", 0.0, 240.0, 4.0, 1.0)
rating = sb.selectbox("Baker firmness rating (1 soft … 5 firm)", [None, 1, 2, 3, 4, 5])
thickness = sb.number_input("Thickness (mm)", 5.0, 80.0, 25.0, 0.5)
notes = sb.text_input("Notes", "")
if mock:
    sb.subheader("Mock sample truth")
    m_unif = sb.slider("Crumb uniformity", 0.0, 1.0, 0.8)
    m_proof = sb.selectbox("Dough proof", ["proper", "under", "over"])
    replay = sb.checkbox("Replay at real speed", value=False)
else:
    sb.subheader("Ports")
    rig_port = sb.text_input("Rig port", "/dev/ttyUSB0")
    sensor_port = sb.text_input("Board 1 (press) port", "/dev/ttyUSB1")
    grip_port = sb.text_input("Board 2 (gripper) port", "/dev/ttyUSB2")
    cam_index = sb.number_input("Camera index", 0, 9, 0)
    modules = sb.text_input("Modules (comma, blank = auto)", "")
    backend = sb.selectbox("Sensor SDK", ["auto", "paxini-sdk", "inhouse"])
model_path = sb.text_input("Model", ARGS.model)
save = sb.checkbox("Save recordings", value=True)


def get_session() -> Session:
    key = ("mock",) if mock else ("hw", rig_port, sensor_port, modules, backend)
    if st.session_state.get("sess_key") != key:
        old = st.session_state.get("sess")
        if old:
            old.close()
        if mock:
            sess = Session.mock(SampleSpec(), out_dir="data/sessions")
        else:
            from paxini_grip.rig import SerialRig
            from paxini_grip.sensor import open_sensor_reader

            sensor = open_sensor_reader(sensor_port, backend=backend, modules=modules.split(",") if modules else None,
                                          gen=_P.gen)
            rig = SerialRig(rig_port)
            rig.home()
            sess = Session(rig, sensor, out_dir="data/sessions")
            from paxini_grip.gripper import SerialGripper
            try:
                sess.gripper = SerialGripper(rig, open_sensor_reader(grip_port, backend=backend, n_sensors=2,
                                                                     gen=_P.gen))
            except Exception as e:  # gripper optional
                st.warning(f"gripper board not opened: {e}")
            try:
                from paxini_grip.vision import UsbCamera
                sess.camera = UsbCamera(int(cam_index))
            except Exception as e:  # camera optional
                st.warning(f"camera not opened: {e}")
        st.session_state.sess, st.session_state.sess_key = sess, key
    sess = st.session_state.sess
    sess.save = save
    if mock:
        spec = SampleSpec(sample_id=sample_id, product=product, bread_type=bread_type, age_h=age_h,
                          thickness_mm=thickness, uniformity=m_unif, crust=side == "crust", proof=m_proof,
                          seed=zlib.crc32(repr((sample_id, bread_type, age_h, m_unif, m_proof, side)).encode()) % 100000)
        sess.load_mock_sample(spec)
    return sess


def meta() -> SampleMeta:
    return SampleMeta(sample_id=sample_id, bread_type=bread_type, age_h=age_h, baker_rating=rating, notes=notes,
                      product=product, side=side, thickness_mm=thickness, source="mock" if mock else "hardware")


@st.cache_resource
def load_model(path: str, mtime: float):
    return ml.load(path)


def model():
    p = Path(model_path)
    return load_model(str(p), p.stat().st_mtime) if p.exists() else None


# ---- plotting --------------------------------------------------------------------
def fig_curve(df, title=""):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    S = n_sensors(df)
    c = df["fz_sum"].to_numpy() >= 0.1
    x0 = df["pos_mm"].to_numpy()[np.argmax(c)] if c.any() else df["pos_mm"].iloc[0]
    for i in range(S):
        ax.plot(df["pos_mm"] - x0, df[f"s{i}_fz"], lw=0.8, alpha=0.6, label=f"fingertip {i}")
    ax.plot(df["pos_mm"] - x0, df["fz_mean"], color="k", lw=1.6, label="mean")
    ax.set_xlabel("depth from contact (mm)")
    ax.set_ylabel("Fz (N)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def fig_time(df):
    fig, ax = plt.subplots(figsize=(6.5, 2.4))
    ax.plot(df["t_s"], df["fz_mean"], color="k", lw=1)
    ax2 = ax.twinx()
    ax2.plot(df["t_s"], df["pos_mm"], color="tab:orange", lw=1)
    ax.set_xlabel("time (s)"); ax.set_ylabel("Fz mean (N)"); ax2.set_ylabel("position (mm)", color="tab:orange")
    fig.tight_layout()
    return fig


def fig_heatmaps(df):
    S = n_sensors(df)
    k = int(df["fz_mean"].to_numpy().argmax())
    sl = df.iloc[max(0, k - 5): k + 5]
    xy = taxel_xy()
    fig, axes = plt.subplots(1, S, figsize=(2.6 * S, 3.4))
    axes = np.atleast_1d(axes)
    vmax = max(0.1, float(np.nanmax([np.nanmean(taxel_matrix(sl, i), axis=0) for i in range(S)])))
    for i, ax in enumerate(axes):
        m = np.nanmean(taxel_matrix(sl, i), axis=0)
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=m, s=140 * 52 / len(xy), cmap="inferno", vmin=0, vmax=vmax, marker="h", edgecolors="0.5")
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"fingertip {i}  ΣFz {np.nansum(m):.1f} N", fontsize=9)
    fig.colorbar(sc, ax=list(axes), shrink=0.8, label="taxel Fz (N)")
    return fig


# ---- layout --------------------------------------------------------------------
cols = st.columns(len(PROTOCOLS) + 1)
clicked = None
for c, (name, p) in zip(cols, PROTOCOLS.items()):
    if c.button(p.title.split(" (")[0], width="stretch", help=p.description):
        clicked = name
panel_clicked = cols[-1].button("Standard panel + predict", type="primary", width="stretch")

c1, c2, c3 = st.columns(3)
squeeze_clicked = c1.button("Squeeze (gripper, board 2)", width="stretch")
vision_clicked = c2.button("Camera: crust · crumb · shape", width="stretch")
fused_clicked = c3.button("Full QA: firmness + stickiness + squeeze + camera", type="primary", width="stretch")

left, right = st.columns([3, 2])
curve_ph = left.empty()
time_ph = left.empty()
metric_ph = right.container()
heat_ph = right.empty()
status = st.empty()
st.divider()
cam_col, vt_col = st.columns([2, 3])
cam_ph = cam_col.container()
vt_ph = vt_col.container()


def show(res_df, title, feats=None):
    curve_ph.pyplot(fig_curve(res_df, title), clear_figure=True)
    time_ph.pyplot(fig_time(res_df), clear_figure=True)
    if any(c.endswith("_tax00") for c in res_df.columns):
        heat_ph.pyplot(fig_heatmaps(res_df), clear_figure=True)
    else:
        heat_ph.info("no taxel map for this test (resultant only)")
    plt.close("all")


def replay_df(df, title):
    if not (mock and replay):
        return
    t_end = df["t_s"].iloc[-1]
    t0 = time.monotonic()
    while True:
        el = time.monotonic() - t0
        part = df[df["t_s"] <= el]
        if len(part) > 5:
            curve_ph.pyplot(fig_curve(part, title + " (live)"), clear_figure=True)
            plt.close("all")
        if el >= t_end:
            break
        time.sleep(0.4)


def live_cb(sess, title):
    """Hardware: redraw the curve from the sensor ring buffer while the rig moves."""
    if mock:
        return None
    state = {"last": 0.0, "pos": []}

    def cb(sample):
        state["pos"].append(sample)
        now = time.monotonic()
        if now - state["last"] > 0.5:
            state["last"] = now
            b = sess.sensor.latest(60)
            from paxini_grip.sync import merge
            try:
                curve_ph.pyplot(fig_curve(merge(state["pos"], b), title + " (live)"), clear_figure=True)
                plt.close("all")
            except Exception:
                pass
    return cb


def show_metrics(feats, pred=None, test=None):
    with metric_ph:
        a, b, c = st.columns(3)
        f25 = next((feats[k] for k in ("tpa_f25", "firm_f25", "relax_f25", "unif_f25") if k in feats), None)
        a.metric("Firmness F25 (N / fingertip)", "—" if f25 is None or np.isnan(f25) else f"{f25:.2f}")
        if pred:
            b.metric("Freshness", pred["freshness"].replace("_", "-"), f"p={pred['freshness_proba'][pred['freshness']]:.2f}")
            c.metric("Firmness grade (1–5)", pred.get("grade", "—"))
        elif test == "poke":
            b.metric("Proof call", feat.proof_call(feats.get("poke_springback", float("nan"))))
            c.metric("Spring-back", f"{feats.get('poke_springback', float('nan')):.2f}")
        elif test == "crust":
            b.metric("Crust force drops", f"{feats.get('crust_drops', float('nan')):.1f}")
            c.metric("Drops / mm", f"{feats.get('crust_drops_per_mm', float('nan')):.2f}")
        elif test == "uniformity":
            b.metric("Across-fingertip CV", f"{feats.get('unif_sensor_cv', float('nan')):.2f}")
            c.metric("Active taxels", f"{feats.get('unif_tax_active', float('nan')):.1f}")
        with st.expander("All features", expanded=False):
            st.json({k: (round(v, 4) if isinstance(v, float) else v) for k, v in feats.items()})


def bgr2rgb(img):
    return img[:, :, ::-1]


def show_vision(vfeats, frames):
    from paxini_grip.vision import vision_pass_fail
    with cam_ph:
        st.subheader("Camera")
        a, b = st.columns(2)
        a.image(bgr2rgb(frames.top), caption="top view (crust colour, size/shape)")
        if frames.slice is not None:
            b.image(bgr2rgb(frames.slice), caption="cut slice (crumb cells)")
        m = st.columns(4)
        m[0].metric("Browning index", f"{vfeats.get('vis_browning_index', float('nan')):.0f}")
        m[1].metric("L*", f"{vfeats.get('vis_L', float('nan')):.1f}")
        m[2].metric("Cells / porosity", f"{vfeats.get('vis_cell_count', 0):.0f} / {vfeats.get('vis_porosity', float('nan')):.2f}")
        m[3].metric("Size W×H mm", f"{vfeats.get('vis_width_mm', float('nan')):.0f}×{vfeats.get('vis_height_mm', float('nan')):.0f}")
        for k, v in vision_pass_fail(vfeats).items():
            (st.success if v["status"] == "pass" else st.error)(f"{k}: {v['status']} — {v['reason']}")


def show_fusion(touch, vfeats, tests_run):
    import pandas as pd
    from paxini_grip.fusion import fused_verdict, vision_vs_touch
    v = fused_verdict(touch, vfeats, tests_run)
    with vt_ph:
        st.subheader("Vision vs touch")
        rows = vision_vs_touch(vfeats, touch)
        st.dataframe(pd.DataFrame(rows).assign(
            vision=lambda d: d["vision"].map(lambda x: "—" if x is None or x != x else f"{x:.3g}"),
            touch=lambda d: d["touch"].map(lambda x: "—" if x is None or x != x else f"{x:.3g}")),
            hide_index=True, width="stretch")
        (st.success if v["status"] == "pass" else st.error)(
            f"OVERALL {v['status'].upper()} · touch {'OK' if v['touch_ok'] else 'FAIL'} · "
            f"vision {'OK' if v['vision_ok'] else 'FAIL'}" + (f" · failing: {', '.join(v['fails'])}" if v["fails"] else ""))
    return v


try:
    if squeeze_clicked:
        sess = get_session()
        res = sess.run_squeeze(meta())
        show(res.df, "Squeeze (jaw closure)")
        show_metrics(res.features, test="squeeze")
        pf = pass_fail("squeeze", res.features)
        status.success(f"squeeze: stiffness {res.features['squeeze_stiffness_n_mm']:.2f} N/mm · {pf['status']}")
        st.session_state.last = (res.df, "Squeeze (jaw closure)", res.features, None, "squeeze")
    elif vision_clicked:
        sess = get_session()
        vfeats, frames = sess.capture_vision()
        show_vision(vfeats, frames)
        status.success("camera analysed")
    elif fused_clicked:
        sess = get_session()
        # the mock bread is compression-only, so stickiness can't pass in mock: score it on hardware only
        touch, tests = {}, (["firmness", "squeeze"] if mock else ["firmness", "stickiness", "squeeze"])
        for t in ("firmness", "stickiness"):
            r = sess.run_test(t, meta())
            touch.update(r.features)
        r = sess.run_squeeze(meta())
        touch.update(r.features)
        show(sess.run_test("firmness", meta()).df, "Firmness (press, board 1)")
        show_metrics(touch, test="firmness")
        vfeats, frames = sess.capture_vision()
        show_vision(vfeats, frames)
        v = show_fusion(touch, vfeats, tests)
        status.info(f"Full QA done: {v['status'].upper()}" + (" (mock: stickiness shown but not scored)" if mock else ""))
    elif clicked:
        sess = get_session()
        status.info(f"Running {PROTOCOLS[clicked].title} …")
        res = sess.run_test(clicked, meta(), on_sample=live_cb(sess, clicked))
        replay_df(res.df, PROTOCOLS[clicked].title)
        show(res.df, PROTOCOLS[clicked].title)
        show_metrics(res.features, test=clicked)
        status.success(f"{clicked}: `{res.command}` · {len(res.df)} frames" + (f" · saved {res.paths['csv'].name}" if res.paths else ""))
        st.session_state.last = (res.df, PROTOCOLS[clicked].title, res.features, None, clicked)
    elif panel_clicked:
        sess = get_session()
        status.info("Running standard panel (TPA → relaxation) …")
        results = sess.run_panel(meta())
        feats = panel_features(results)
        bundle = model()
        pred = ml.predict(bundle, feats) if bundle else None
        if save:
            append_panel_row(sess.out_dir, meta(), feats, pred)
        tpa = results["tpa"].df
        replay_df(tpa, "TPA")
        show(tpa, "TPA double press")
        show_metrics(feats, pred)
        # panel-level pass/fail if firmness/stickiness/grip features present
        pf_bits = []
        for tname in ("firmness", "stickiness", "grip", "poke"):
            # panel_features is flat; stickiness/grip only if those tests ran
            keys = [k for k in feats if k.startswith(tname[:5]) or k.startswith({"firmness":"firm","stickiness":"stick","grip":"grip","poke":"poke"}[tname])]
            if keys:
                pf = pass_fail(tname, feats)
                if pf["status"] != "n/a":
                    pf_bits.append(f"{tname}: {pf['status']}")
        extra = (" · " + ", ".join(pf_bits)) if pf_bits else ""
        status.success("Panel done" + extra + ("" if bundle else f" · no model at {model_path} — run `paxini-grip train`"))
        st.session_state.last = (tpa, "TPA double press", feats, pred, None)
    elif "last" in st.session_state:
        df, title, feats, pred, test = st.session_state.last
        show(df, title)
        show_metrics(feats, pred, test)
    else:
        status.info("Pick a test above. Mock mode needs no hardware.")
except Exception as e:  # keep the demo alive and readable
    status.error(f"{type(e).__name__}: {e}")
