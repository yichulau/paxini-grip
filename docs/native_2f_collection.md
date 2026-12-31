# Native Two-Finger (`Index-Tip` + `Middle-Tip`) Collection Guide for YC

This guide covers collecting real `native_2f` tactile episodes on YC's MacBook Pro
two-sensor device (`Index-Tip` + `Middle-Tip`, serial port `/dev/cu.usbmodem8BC869775C301`).

## 1. Worktree Setup (Never Reuse Demo or Compare Worktrees)

Create a **dedicated new worktree** at `/Users/yclau/Desktop/paxini-grip-native2f`
(NEVER use `/Users/yclau/Desktop/paxini-grip-demo` or `/Users/yclau/Desktop/paxini-grip-compare`):

```bash
cd /Users/yclau/Desktop/paxini-grip && git fetch origin && git worktree add /Users/yclau/Desktop/paxini-grip-native2f origin/feat/native-2f-collection
```

## 2. Exact One-Line Launch Command (YC's MacBook Pro)

### Collection split (`collection/`, 8 specimens/class + ~50 negative controls)
```bash
cd /Users/yclau/Desktop/paxini-grip-native2f && /Users/yclau/Desktop/paxini-grip/.venv/bin/python -m paxini_grip.cli collect-native-2f --ports /dev/cu.usbmodem8BC869775C301 --hw-lock /Users/yclau/.paxini-hw/owner.lock --operator YC --device-id macbook_native_2f_im --split-role collection --out-dir data/native_2f_collection
```

### Separate held-out evaluation split (`eval/`, 2 extra untouched specimens/class + unseen negatives)
When collecting your reserved **untouched evaluation specimens**, pass `--split-role eval`:

```bash
cd /Users/yclau/Desktop/paxini-grip-native2f && /Users/yclau/Desktop/paxini-grip/.venv/bin/python -m paxini_grip.cli collect-native-2f --ports /dev/cu.usbmodem8BC869775C301 --hw-lock /Users/yclau/.paxini-hw/owner.lock --operator YC --device-id macbook_native_2f_im --split-role eval --out-dir data/native_2f_collection
```

> **Resumable across restarts:** Re-running the exact same command resumes automatically
> from `data/native_2f_collection/plan_manifest.json` at the next uncompleted specimen & pinch
> number without overwriting any previous recording.

## 3. Collection Protocol

1. **Pinch duration:** Pinch smoothly for **1–2 seconds** with `Index-Tip` and `Middle-Tip`.
2. **Release & rest:** Perform a **full release**, then keep your hand open and clear of the object for **~2 seconds** before the next pinch (lets the 0.15 s release tail and auto-tare settle cleanly).
3. **Max 3 pinches per physical specimen:** Hard-enforced (`<= 3` accepted pinches per `physical_specimen_id`).
4. **Different undamaged spot every pinch:** Move to a fresh, uncrushed spot on the bread for pinches 1, 2, and 3 so you do not re-squeeze already compressed crumb/crust.
5. **Follow the interleaved prompt:** The CLI rotates across all 6 bread classes and interleaves negative controls so no two consecutive specimens share a bread class:
   - Bread classes (8 collection specimens + 2 separate eval specimens each):
     1. `soft_bun|verified_fresh`
     2. `soft_bun|verified_stale`
     3. `croissant|verified_fresh`
     4. `croissant|verified_stale`
     5. `white_sandwich_bread|verified_fresh`
     6. `white_sandwich_bread|verified_stale`
   - Negative controls (~50 collection controls across 11 categories, multiple physical objects per category + 11 reserved unseen eval objects):
     `empty_pinch`, `table`, `sponge`, `towel`, `tissue`, `plastic_bottle`, `metal_spoon`, `rubber_silicone`, `foam`, `empty_paper_bag`, `mouse_pad`.
6. **Explicit ground truth only (zero model inference):** No ML model is loaded or displayed during collection. After each pinch, explicitly enter or confirm (`ok`) the label/negative category, specimen ID, batch ID, bakery/source provenance, and grip.
7. **Bad pinch? Redo/discard (`r`):** If a finger slips, barely touches, or hits the wrong spot, type `r` and enter the reason (e.g. `slipped`, `partial_contact`, `too_light`, `wrong_spot`). Discarded pinches are logged in `plan_manifest.json` and do **not** consume your 3-pinch specimen quota.
8. **Keep eval specimens strictly separate:** Never touch eval specimens during collection, and never reuse collection specimens in `--split-role eval`. The runner hard-blocks mixing any specimen ID across `collection/` and `eval/`.

## 4. Hardware Safety & Storage Invariants

- **Single-owner hardware lock:** Before touching `/dev/cu.usbmodem8BC869775C301`, the runner checks `/Users/yclau/.paxini-hw/owner.lock` (strict explicit PID check) and `lsof`. If another Paxini demo/viewer holds the glove, it exits immediately with a clear error (exit code `2`) and **never kills any process**.
- **By-name sensor keying:** Every `.npz` saves explicit per-sensor keys (`taxels__Index-Tip`, `wrench__Index-Tip`, `taxels__Middle-Tip`, `wrench__Middle-Tip`, plus canonical by-name stacked arrays) and records `active_sensor_names` and `raw_hardware_sensor_order`. Shuffled board channel order never swaps Index and Middle.
- **Excluded from training by default:** Every file is tagged `native_2f` with `exclude_from_training=true` until assigned via `paxini_grip.domain_bridging.assign_specimen_grouped_splits(...)` (which keeps all pinches and any derived views of one physical specimen in the same split and never counts derived views as independent specimens).
- **Zero side effects:** Never modifies Gen 5 model files, online adaptation state, calibration files, or existing datasets. Zero Hugging Face uploads.

## 5. Hardware-Free Replay Verification (Before Touching Hardware)

You can verify the complete collection flow without plugging in the glove:

```bash
/Users/yclau/Desktop/paxini-grip/.venv/bin/python -m paxini_grip.cli collect-native-2f \
    --replay tests/fixtures/recorded_tactile \
    --replay-limit 2 \
    --split-role collection \
    --out-dir /tmp/n2f_replay_check
```

## 6. Native-vs-Derived Domain Shift Analysis (Run After Collection)

Once real `native_2f` recordings are saved, compare them against WS-D 4F-derived `Index-Tip + Middle-Tip` views (never touching `untouched_final_holdout`):

```bash
/Users/yclau/Desktop/paxini-grip/.venv/bin/python scripts/compare_native_vs_derived_2f.py \
    --native-manifest data/native_2f_collection/collection/manifest.json \
    --hf-snapshot ~/.cache/paxini-hf-shared/datasets--YiChuLau--paxini-paper-bag-tactile-91hz/snapshots/f5e872b406ffda029930e7fd7c828658adadd386 \
    --out-dir reports/domain_bridging/native_vs_derived
```
