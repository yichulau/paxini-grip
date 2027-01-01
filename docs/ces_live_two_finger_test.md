# CES Showcase — Live Two-Finger (Index/Middle) Hardware Test Guide

**Workstream:** WS-E (PAXINI-CES-ML-001)  
**Target Machine:** YC's MacBook Pro (macOS arm64, Python 3.14 venv at `/Users/yclau/Desktop/paxini-grip/.venv`)  
**Target Hardware:** YC's 2-finger PaXini GEN4 glove (`Index-Tip`, `Middle-Tip`, 85 taxels each, 1 USB board)  
**Model:** Frozen Gen 5 `models/bakery_tacnet_v2.npz` (`sha256` prefix `01bee60782b9`, 6 classes, zero Tier-1 online state)

> **Important Hardware Verification Notice:**  
> The live showcase loop (`LiveShowcaseDriver`) has **NOT yet been run on physical glove hardware**. On Mac Studio, it was verified using recorded fixtures, `--check-only`, `--help`, headless Rerun screenshot rendering, and injected fake boards/viewers. This 2-minute script is the first live physical hardware test on YC's MacBook Pro.

> **Known WS-A 2-Finger Gate Behaviour (Read Before Testing):**  
> WS-E consumes WS-A's `evaluate_bread_abstention` gate unchanged. When we tested the 4 recorded 4-finger fixtures sliced to `Index-Tip + Middle-Tip` against Gen 5 + WS-A's gate:
> - `croissant_stale_4f.npz` (`Index-Tip, Middle-Tip`): **PASSES gate** (`class_ood = 3.69 <= 9.35`) -> `Croissant · Stale`
> - `soft_bun_fresh_4f.npz` (`Index-Tip, Middle-Tip`): **PASSES gate** (`class_ood = 6.22 <= 18.88`) -> `Soft Bun · Fresh`
> - `croissant_fresh_4f.npz` (`Index-Tip, Middle-Tip`): **REJECTED by gate** (`class_ood = 11.29 > 9.25`) -> `NOT BREAD` (false rejection; `Middle-Tip + Ring-Tip` top-2 force passes at `4.25 <= 9.25`)
> - `white_bread_stale_4f.npz` (`Index-Tip, Middle-Tip`): **REJECTED by gate** (`class_ood = 17.67 > 9.42`) -> `NOT BREAD` (false rejection where Index had only 0.7 N; `Middle-Tip + Ring-Tip` passes at `3.91 <= 9.42`)
>
> **Practical tip for the live test:** Pinch **firmly and squarely** with **both** Index and Middle fingertips across the centre of the bread (not a light one-finger graze). If a light bread pinch still produces `NOT BREAD` with `Gate checks: class_ood` and the global `Distance to training data X.XX (limit 21.33)`, that is WS-A's per-class envelope threshold firing honestly — **not** a UI bug — and must show zero class name, zero per-class limit, and zero percentage.

---

## 1. Setup on MacBook Pro (Separate Worktree — Never Touch `paxini-grip-demo`)

Run these commands on YC's MacBook Pro to create a clean isolated worktree at `/Users/yclau/Desktop/paxini-grip-ces-wse` from `origin/feat/ces-showcase-wse-integration`, reusing the existing Python 3.14 virtualenv at `/Users/yclau/Desktop/paxini-grip/.venv`:

```bash
# 1. Fetch the latest WS-E PR #26 branch inside the main repo (do NOT touch /Users/yclau/Desktop/paxini-grip-demo)
cd /Users/yclau/Desktop/paxini-grip
git fetch origin feat/ces-showcase-wse-integration

# 2. Create a separate worktree for the live WS-E test (detached at the PR branch tip)
git worktree add --detach /Users/yclau/Desktop/paxini-grip-ces-wse origin/feat/ces-showcase-wse-integration

# 3. Enter the new worktree and confirm the commit SHA + Python 3.14 venv
cd /Users/yclau/Desktop/paxini-grip-ces-wse
git rev-parse --short HEAD
/Users/yclau/Desktop/paxini-grip/.venv/bin/python --version
```

> **Note:** `scripts/launch_ces_showcase.sh` automatically resolves `/Users/yclau/Desktop/paxini-grip/.venv` via `PAXINI_VENV` (or git worktree common-dir fallback) and sets `PYTHONPATH` to the worktree, `HF_HUB_OFFLINE=1`, `PAXINI_OFFLINE=1`, and `PAXINI_NO_CAMERA=1`. Never pass `--online-state` — omitting it enforces frozen Gen 5 evaluation.

---

## 2. Preflight Check Command (`--check-only`)

Plug in the 2-finger Index/Middle PaXini GEN4 glove using a verified **USB data cable** (never a 5A e-marked PD charging-only cable), wait 2 seconds, and run:

```bash
cd /Users/yclau/Desktop/paxini-grip-ces-wse && \
PAXINI_VENV=/Users/yclau/Desktop/paxini-grip/.venv \
scripts/launch_ces_showcase.sh \
  --mode blind \
  --expected-sha256 01bee60782b9 \
  --check-only
```

**Expected output (exit code `0`):**
- `"ready": true`
- `"offline_mode_enforced": true`, `"camera_disabled": true`, `"cloud_sync_disabled": true`
- `"model_ok": true`, `"model_summary.sha256_short": "01bee60782b9"`, `"model_summary.model_generation": 5`, `"model_summary.self_test_passed": true`
- `"online_state_ok": true`, `"online_state_detail": "Frozen showcase mode (no online state file configured)."`
- `"abstention_gate_ok": true`
- `"glove_detection.connected": true`, `"glove_detection.ports"` contains 1 dynamically detected `/dev/cu.usbmodem*` device, `"glove_detection.inferred_mode": "2finger_single_board"`

If exit code is `2`, read `"errors"` in the JSON output before launching (e.g., glove unplugged or charging-only USB cable).

---

## 3. ONE Launch Command (Live 2-Finger Frozen Gen 5 Showcase)

```bash
cd /Users/yclau/Desktop/paxini-grip-ces-wse && \
PAXINI_VENV=/Users/yclau/Desktop/paxini-grip/.venv \
scripts/launch_ces_showcase.sh \
  --mode blind \
  --expected-sha256 01bee60782b9 \
  --spawn
```

- **Dynamic port discovery:** No `--ports` flag is passed; the PaXini USB port is discovered dynamically at launch.
- **Frozen Gen 5 model:** Uses `models/bakery_tacnet_v2.npz` verified against SHA-256 `01bee60782b9` with **zero** online/Tier-1 state.
- **Live keyboard controls (single key in terminal):** `c` = hardware zero-tare (free air only; refused if touching) · `f` = finish early with touches recorded so far · `m` = show measured characteristics · `r` = reset for next sample · `a` = switch to Mode A (before first touch) · `q` = quit cleanly.

---

## 4. Two-Minute Physical Test Script (Timed Steps)

Have ready: (a) one fresh or stale **croissant**, **soft bun**, or **white sandwich bread**, and (b) one rigid **non-bread decoy** (e.g. phone, water bottle, or tabletop).

| Time | Step | What YC Does | What You Should See (Terminal + Rerun) | What Counts as a Failure |
| :---: | :--- | :--- | :--- | :--- |
| **0:00 – 0:20** | **1. Connect & Preflight** | Plug in the 2-finger Index/Middle glove (USB data cable). Wait 2 s. Run the `--check-only` command above. | JSON prints `"ready": true`, `"model_summary.sha256_short": "01bee60782b9"`, `"model_summary.model_generation": 5`, `"model_summary.self_test_passed": true`, `"glove_detection.connected": true`, 1 dynamic `/dev/cu.usbmodem*` port, `"online_state_detail": "Frozen showcase mode..."`. | Exit code `!= 0`; `"ready": false`; port not found; any network attempt or model fallback. |
| **0:20 – 0:35** | **2. Launch & Free-Air Calibration** | Hold the glove **completely open in free air (zero contact)**. Run the ONE launch command above. | **Terminal** prints WS-A's startup banner:<br>`=== PaXini Tactile Challenge Startup ===`<br>`Model: .../models/bakery_tacnet_v2.npz`<br>`Architecture: TacNetV2 (tacnet_v2_spatial)`<br>`Generation: Gen 5`<br>`Checksum: c65fe82a5c86 (sha256)` *(backbone weight fingerprint)*<br>`Classes (6): croissant\|verified_fresh, ...`<br>`Fingers: 2F [Index-Tip (85 taxels), Middle-Tip (85 taxels)]`<br>`Inference Mode: FROZEN EVAL (isolated) \| BLIND (0% vision) \| Single-Touch`<br>`Online Adapt: DISABLED (frozen CES showcase — no Tier-1 online state)`<br>`File SHA-256: 01bee60782b9 (...) \| Name: bakery_tacnet_v2` *(verified `.npz` file digest)*<br>**Rerun window** opens with **2 side-by-side 3D fingertip domes** (`Index-Tip · 85 taxels`, `Middle-Tip · 85 taxels`), **NO** `REPLAY` banner, **NO** `DERIVED` badge, Header shows `IM · 2 fingers · Index-Tip, Middle-Tip · 85 taxels each`, Health shows `READY` + `Two-finger glove · Index, Middle · detected from connected board` + `zeroed in free air`, Model shows `Held-out accuracy: 69.2% (blind product + freshness, 6 classes; from 4-finger recordings cropped to the 2 strongest fingertips — no real 2-finger hardware evaluation)`, Stage advances `1 -> 2 (Waiting for contact)`. | Any `REPLAY` or `DERIVED` badge appears; 4 domes instead of 2; wrong finger names; missing Gen 5 banner or file SHA-256; held-out accuracy mislabelled as real 2-finger hardware; startup crashes on Python 3.14; resting `Fz` > 0.25 N while open. |
| **0:35 – 0:55** | **3. Bread Pinch & Release** | Firmly and squarely pinch the bread centre with **both** Index and Middle fingertips for **1.0 – 2.0 s**, then **lift both fingers completely off** the bread. | Stage moves `2 -> 3 (Live tactile sensor activity)` on onset; both 3D domes light up with teal -> amber -> red taxel pressure + 3D force arrows; `Fz`, `|Fxy| shear`, and `Contact area` timelines plot both fingers in real time. On full release, Stage moves `3 -> 4 (Analysing compression & release)` and the `Loading / release · Fz vs area` hysteresis curve draws (teal loading, amber release). | Touch does not trigger Stage 3; domes stay frozen/blank; release never triggers Stage 4; crash on frame conversion or inference. |
| **0:55 – 1:10** | **4. Reveal & Measured Characteristics** | Keep hand open and watch Stage 6 (`Prediction reveal`) and Stage 7 (`Measured tactile characteristics`) (or press `m` during Stage 6). | **Stage 6 (Result card):** Either:<br>• **CONFIDENT:** shows bakery class (e.g. `Croissant · Fresh`), `Model probability NN% (temperature-scaled; reliability not verified)`, `Held-out accuracy 69.2% (blind product + freshness, 6 classes; from 4-finger recordings cropped to the 2 strongest fingertips — no real 2-finger hardware evaluation)`, `Basis: 1 touch · tacnet_v2_spatial · Distance to training data ...`, and WS-A gate rule.<br>• **ABSTENTION (`NOT BREAD` / `NOT RECOGNISED` / `UNCERTAIN`):** if WS-A's tight per-class `class_ood` gate fires on a light 2F pinch, the card shows `NOT BREAD`, `Gate checks: class_ood`, and the global `Distance to training data X.XX (limit 21.33)` — with **ZERO** class label, **ZERO** per-class limit, and **ZERO** `%` / `pp`.<br>**Stage 7 (Measured characteristics):** displays Peak Fz, Peak shear, Contact area, Active taxels, Peak pressure, Loading-phase force drops, and the 2-row per-finger table (`Index-Tip`, `Middle-Tip`) cleanly without clipping. | Any abstention card leaks a bakery class name, a per-class limit (e.g. `9.25`), `"%"`, or `"pp"`; table rows cut off; fabricated/unverified calibration wording (`"Calibrated confidence"`). |
| **1:10 – 1:30** | **5. Non-Bread Object (Abstention Honesty Check)** | Press `r` in terminal to reset (`Stage 8 -> Stage 2`). Pinch a rigid non-bread object (phone / water bottle / table edge) for 1–2 s and release cleanly. | • If WS-A's gate emits `NOT_BREAD` (`class_ood` or physical plausibility violation), Stage moves **`2 -> 3 -> 4 -> 6`** immediately (`NOT BREAD — the sample was rejected before classification`).<br>• If the touch is **`UNCERTAIN`** or **`global_ood`-only (`NOT RECOGNISED`)**, Mode A (`max_touches=2`) moves **`2 -> 3 -> 4 -> 5 (Another informative touch)`** and asks for one more touch: either **squeeze the non-bread object a second time** (`5 -> 3 -> 4 -> 6`) or **press `f`** in terminal to reveal immediately (`5 -> 6`).<br>• Confirm the distance line shows only the global limit (`limit 21.33`), and **zero** bakery class name (`Croissant`, `Soft Bun`, `White Sandwich Bread`, `Fresh`, `Stale`), **zero** per-class limit, **zero** `%`, and **zero** `pp` appear anywhere on the Result card or terminal. | **P0 FAILURE** if ANY class name, product name, per-class limit, `"%"`, or `"pp"` appears on an abstention card/terminal, or if a hard table/phone receives a confident bakery prediction. |
| **1:30 – 1:50** | **6. Disconnect / Reconnect (Optional, Safe)** | Press `r` to reset to Stage 2. Start lightly pinching the bread (Stage 3), then **unplug the USB cable** mid-pinch. Wait 2 s, **open hand completely**, and **replug the USB cable** (you have an ~18 s reconnect window). *(Skip if you prefer not to hot-unplug your cable.)* | On unplug: terminal logs `[RECOVERY] GLOVE DISCONNECTED — EPISODE DISCARDED`, partial frames are discarded (never classified — zero verdict emitted), Stage returns to `1 (READY)`, and terminal prints waiting/retry progress (`attempt 1/18`, ...). On replug within ~18 s: terminal logs `[RECOVERY] GLOVE RECONNECTED ...`; if `RE-ZERO REQUIRED` appears, hold hand open and press `c` -> returns to `Stage 2 (Waiting for contact)` and accepts a fresh pinch cleanly. (If not replugged within 18 attempts, terminal prints a clean timeout/relaunch message, saves checkpoint, and exits with code `3`.) | Unhandled traceback/crash; hung process; partial disconnected touch gets classified into a Reveal card; any class/% leak. |
| **1:50 – 2:00** | **7. Reset & Clean Quit** | Press `r` in terminal (verify Stage 8 `Reset` clears previous result and returns to `Stage 2`, incrementing `Demonstration` count). Then press `q` in terminal. | Process closes serial board cleanly, saves `data/sessions/ces_showcase_checkpoint.json`, and exits with code `0`. *(Optional bonus check: run once more with `--mode explore`, pinch once, verify `Touch 1 of 3 recorded — squeeze again, or press 'f' to finish now with 1 touch.`, press `f`, and confirm it reveals honestly with `1 touch (finished early; 1 of 3 planned)`.)* | Process hangs on `q`, leaves orphan serial lock, or crashes on shutdown. |

---

## 5. Quick Optional Mode Checks (After the 2-Minute Test)

- **Mode B (Known-product QC — never labelled blind):**
  ```bash
  PAXINI_VENV=/Users/yclau/Desktop/paxini-grip/.venv \
  scripts/launch_ces_showcase.sh --mode inspect --product croissant --expected-sha256 01bee60782b9 --spawn
  ```
  Verify the header reads `MODE B · KNOWN-PRODUCT QUALITY INSPECTION` and `Not a blind test.`

- **Mode C (Multi-touch active exploration — finish early with `f` or complete 3 touches):**
  ```bash
  PAXINI_VENV=/Users/yclau/Desktop/paxini-grip/.venv \
  scripts/launch_ces_showcase.sh --mode explore --expected-sha256 01bee60782b9 --spawn
  ```
  Verify after 1 touch you see `Touch 1 of 3 recorded — squeeze again, or press 'f' to finish now with 1 touch.` and pressing `f` reveals honestly through WS-A's gate showing `1 touch (finished early; 1 of 3 planned)`.
