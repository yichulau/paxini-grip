# CES showcase — Rerun replay screenshots

Rendered on the Mac Studio with a headless Rerun 0.47 viewer (`rr.Viewer.spawn(headless=True)`), from the `.rrd`
files written by:

```bash
.venv/bin/python -m paxini_grip.showcase_rerun replay-suite \
    --out-dir data/ces_showcase_replays --screenshots docs/ces_showcase_screenshots
```

Every frame is a real recorded GEN4 fixture (`tests/fixtures/recorded_tactile`, WS-A PR #22, sourced from
`YiChuLau/paxini-paper-bag-tactile-91hz@f5e872b4` shifts `2026-12-28` and `2026-12-29`) and every result is
the shipped `models/bakery_tacnet_v2.npz` output passed through WS-A's `evaluate_bread_abstention` gate. All views carry the `REPLAY` label derived from the data source.

> **Provenance note (training-shift recording; not a held-out evaluation):** All four recorded fixtures in
> `tests/fixtures/recorded_tactile/manifest.json` come from the `2026-12-28` and `2026-12-29` training shifts
> (the same shifts used to train and calibrate Gen 5). Any `Held-out accuracy` figure displayed on the Model /
> Result cards refers to the model metadata's separate held-out split (`models/bakery_tacnet_v2_meta.json`),
> not to these replay recordings. Derived 2-finger views do not display real-2F held-out accuracy.

| File | Shows |
| :--- | :--- |
| `mode_a_imrl_croissant_fresh__2_awaiting_contact.png` | Stage 2, IMRL layout, health + model identity |
| `mode_a_imrl_croissant_fresh__3_live_contact.png` | Stage 3, four live domes + contact timeline |
| `mode_a_imrl_croissant_fresh__4_analysing.png` | Stage 4, loading (teal) / release (amber) curve |
| `mode_a_imrl_croissant_fresh__6_reveal.png` | Stage 6, CONFIDENT reveal with evidence-level wording |
| `mode_a_imrl_croissant_fresh__7_measured_characteristics.png` | Stage 7, measured quantities only |
| `mode_a_imrl_croissant_fresh__8_reset.png` | Stage 8, reset card |
| `mode_a_timr_soft_bun_fresh__3_live_contact.png`, `__6_reveal.png` | TIMR layout |
| `mode_a_im_derived_croissant_stale__3_live_contact.png`, `__6_reveal.png` | Index/Middle two-finger view, labelled DERIVED (no real 2-finger fixture exists) |
| `mode_a_im_derived_croissant_fresh_gate_not_bread__6_reveal.png` | Abstention from WS-A's gate: NOT BREAD, no class shown (real croissant; derived 2-finger view falsely rejected) |
| `mode_b_timr_white_bread_stale__6_reveal.png` | Mode B (not blind) freshness + factory verdict |
| `mode_b_abstain_declared_soft_bun_on_white_bread__5_request_touch.png`, `__6_reveal.png` | Abstention: UNCERTAIN, no class shown |
| `mode_c_imrl_multitouch_progress__5_request_touch.png` | Mode C multi-touch progress; replay ends below the minimum, nothing revealed |
