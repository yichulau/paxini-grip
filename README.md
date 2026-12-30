# PaXini-Grip — Blindfolded Tactile Bread Quality AI

> **Feel bread freshness and type in one 1.5-second pinch — with zero cameras.**  
> Using a **PaXini GEN4 tactile glove** (`4 fingertips × 85 3-axis taxels = 340 sensors @ 91 Hz`), our pure-NumPy AI identifies **which bread you are holding** and whether it is **Fresh (`PASS`) or Stale (`REJECT`)** in **`~11–15 ms`**, even inside a sealed paper bag.

- **Live Public Dataset (Hugging Face):** [`YiChuLau/paxini-paper-bag-tactile-91hz`](https://huggingface.co/datasets/YiChuLau/paxini-paper-bag-tactile-91hz) (`119+` real factory shift archives · `2,039` verified GOLD bakery pinches across `1,969` unique bread specimens)
- **Production Model (`TacNetV2` Gen 5, `868 KB` Pure NumPy):** [`models/bakery_tacnet_v2.npz`](models/bakery_tacnet_v2.npz) · [`models/bakery_tacnet_v2_meta.json`](models/bakery_tacnet_v2_meta.json)
- **Legacy Gen-3 Hugging Face Model & Card:** [`YiChuLau/paxini-tacnet-91hz`](https://huggingface.co/YiChuLau/paxini-tacnet-91hz) · [`models/MODEL_CARD.md`](models/MODEL_CARD.md)
- **Visualization:** 100% built with **Rerun (`rerun-sdk`)** — real-time 3D tactile domes, force waves, and factory pass/reject banners.

---

## Why Tactile AI? (What Cameras and \$5 Load Cells Cannot Do)

In a real bakery or sealed paper bag, vision and simple force sensors fail:
- **Cameras are blind to texture and staleness:** They cannot see inside an opaque paper bag, and fresh vs. stale bread often looks identical from the outside.
- **A \$5 single-axis load cell only measures total push (`Fz`):** It cannot tell apart a crispy flaky croissant, a springy soft bun, a slice of sandwich bread, or a foam decoy.
- **PaXini GEN4's `85` 3-axis taxels per fingertip feel what a baker's fingers feel:**
  1. **91 Hz loading-phase crust micro-crackles** *(strictly during compression)* — catches crisp flaky croissant layers vs. soggy/stale crusts.
  2. **3-axis sideways shear (`Fx, Fy`)** — measures crust grip, surface slip, and crumb tackiness.
  3. **85-taxel spatial contact maps** — resolves the 3D shape of contact (flaky ridges vs. flat toast edge vs. rounded bun dome) and spring-back hysteresis.

---

## Real Factory & Hardware Artifacts

*All operator faces and personal identifiers in factory photos have been anonymized.*

| PaXini GEN4 Fingertip Hardware | Real Bakery QA Specimens |
| :---: | :---: |
| <img src="docs/img/tactile_pinch_hardware.jpg" alt="PaXini GEN4 fingertips pinching a soft bun" width="380" /> | <img src="docs/img/bread_skus_showcase.jpg" alt="Real white sandwich bread, soft bun, croissant, baguette, and non-bread decoy specimens" width="520" /> |
| *GEN4 85-taxel fingertip sensors pinching a real soft bun* | *Factory test SKUs: White Sandwich Bread, Soft Bun, Croissant, Baguette & Decoys* |

| Factory Floor Dual-Laptop Collection Station | 100% Rerun Worker App (`50/50` Batch Complete) |
| :---: | :---: |
| <img src="docs/img/factory_station_blurred.jpg" alt="Factory tactile data collection desk with dual laptops and PaXini glove" width="420" /> | <img src="docs/img/worker_rerun_hud.jpg" alt="Windows laptop running Paxini Grip Worker Mode in Rerun with 4 live 3D fingertip domes" width="480" /> |
| *Live bakery QA table running our 1-click Windows app (worker anonymized)* | *Live Rerun Worker HUD in Bahasa Indonesia / EN / 中文 / BM with 4×85-taxel 3D domes* |

### Live Multi-Finger Tactile Capture in Rerun
<img src="docs/img/worker_live_session_blurred.jpg" alt="Live Rerun Worker Mode screen with 4 fingertip 3D tactile domes and real-time Fz force curves" width="880" />

*Real-time `91 Hz` capture showing 4 live 3D fingertip pressure domes (`Thumb / Index / Middle / Ring`), multi-finger normal force traces (`Fz`), automatic quality checks, and cloud sync status (worker anonymized).*

---

## How the Whole System Works

```mermaid
flowchart TD
    subgraph FACTORY["1. Factory Floor (Windows Worker Laptops)"]
        GLOVE["PaXini GEN4 Tactile Glove\n4 Fingertips x 85 Taxels x 3-Axis Force @ 91 Hz"]
        APP["1-Click Windows App (.exe)\nRerun HUD + Auto Quality Control + Local Save"]
        GLOVE -->|"USB-C 921600 baud\nLossless 91 Hz stream"| APP
    end

    subgraph CLOUD["2. Cloud Dataset Storage (Hugging Face Hub)"]
        HF["Public Hugging Face Dataset\nYiChuLau/paxini-paper-bag-tactile-91hz\n(119+ shift zips · 2,039+ clean GOLD pinches)"]
        APP -->|"Auto-uploads shift zip\nevery ~10 minutes"| HF
    end

    subgraph AUTOMATION["3. 24/7 Sync & GPU Model Training"]
        LS["AWS Lightsail Server\nPulls new zips every 5 min,\ndeduplicates by raw tactile SHA-256"]
        GPU["Google Colab GPU (T4 / L4 / A100)\nTrains 3-Branch TacNetV2 (4F + 2F Multi-View SWA)\nExports 868 KB Pure-NumPy .npz"]
        HF --> LS
        HF --> GPU
    end

    subgraph DEMO["4. Live Edge Showcase (MacBook / Windows + Rerun)"]
        LIVE["paxini-grip challenge\n~11-15 ms CPU inference (no PyTorch needed)\nLive 3D Domes + Bread SKU + Fresh/Stale Verdict"]
        GPU -->|"bakery_tacnet_v2.npz\n(< 3e-6 PyTorch parity)"| LIVE
    end
```

---

## Verified Model Results (`TacNetV2` Gen 5)

Evaluated strictly on **unseen physical bread specimens** (5-fold grouped cross-validation across **`2,039` real factory pinches / `1,969` unique specimens** — zero specimen overlap between train and test).

One single **`868 KB`** pure-NumPy model works on **both 4-finger factory gloves and 2-finger demo gloves**:

| Task (Unseen Bread Specimens) | Old Baseline (`38 KB` 1D CNN) | **New `TacNetV2` Gen 5 (4-Finger Glove)** | **New `TacNetV2` Gen 5 (2-Finger Glove)** |
| :--- | :---: | :---: | :---: |
| **Freshness — Croissant (`n=800`)** | *(pooled 65.8%)* | **`90.5%`** | **`88.4%`** |
| **Freshness — Soft Bun (`n=515`)** | *(pooled 65.8%)* | **`89.5%`** | **`88.0%`** |
| **Freshness — White Sandwich Bread (`n=724`)** | *(pooled 65.8%)* | **`87.2%`** | **`80.9%`** |
| **Overall Freshness (SKU Known)** | *(pooled 65.8%)* | **`89.1%`** | **`85.6%`** |
| **Blind Freshness (No SKU Hint)** | 65.8% | **`83.7%`** | **`80.8%`** |
| **Blind Bread Type (3-SKU ID)** | 40.2% | **`80.2%`** | **`77.2%`** |
| **Unseen OOD False Alarms (`UNKNOWN`)** | — | **`3.2%`** | **`1.0%`** |
| **Live End-to-End Speed (CPU)** | 0.8 ms | **`14.8 ms`** median | **`10.9 ms`** median |

### Proof That the 85-Taxel Spatial Array Matters (Ablation on Identical Splits)

| Model Input | 6-Class `(SKU × Freshness)` Acc | Blind Freshness Acc | Blind 3-SKU Acc |
| :--- | :---: | :---: | :---: |
| Temporal force/area curves only *(no 85-taxel spatial map)* | 65.0% | 77.4% | 73.9% |
| **+ `10 × 85` Spatial Taxel Dome Branch (`TacNetV2`)** | **`74.7%` (`+9.7 pp`)** | **`84.4%` (`+7.0 pp`)** | **`80.7%` (`+6.8 pp`)** |

*Adding the 85-taxel spatial contact/shear/crackle branch delivers a **+9.7 percentage point jump** on the exact same recordings — proving the advantage of distributed multi-axis taxels over scalar force sensors.*

---

## Live Demo & Judge Quick Start

### 1. Install
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run the Live Blindfolded Bread QA Demo (Real Glove + Rerun)
Works with either a **4-finger** or **2-finger** PaXini GEN4 glove:
```bash
.venv/bin/paxini-grip challenge \
  --model models/bakery_tacnet_v2.npz \
  --calibrate --audio --spawn
```
**Live Controls:** `Enter` = Confirm (`GOLD`) · `1–6` = Correct label (`2×` online adaptation in `< 5 ms`) · `n` = Learn a new object in 3 touches · `u` = Undo · `q` = Quit.

### 3. Inspect Without Hardware (No Glove Needed)
- **Browse the live dataset online:** [Hugging Face Dataset Viewer (`YiChuLau/paxini-paper-bag-tactile-91hz`)](https://huggingface.co/datasets/YiChuLau/paxini-paper-bag-tactile-91hz)
- **Watch real 91 Hz 3D fingertip domes in Rerun:**
  ```bash
  .venv/bin/python scripts/gen3_boost.py replay
  ```
- **Run all 532 automated policy, parity, and unit tests:**
  ```bash
  .venv/bin/python scripts/verify_repo.py
  ```

### 4. Retrain `TacNetV2` on New Factory Data (Colab GPU or Local)
```bash
.venv/bin/python scripts/train_tacnet_v2.py \
  --hf-dataset YiChuLau/paxini-paper-bag-tactile-91hz \
  --out models/bakery_tacnet_v2.npz
```

---

## Repository Map & Key Docs

| Path | What It Contains |
| :--- | :--- |
| [`paxini_grip/tacnet_v2.py`](paxini_grip/tacnet_v2.py) | `TacNetV2` 3-branch pure-NumPy inference (`85`-taxel spatial + temporal + physics) & PyTorch BatchNorm-folding export |
| [`paxini_grip/rerun_ui.py`](paxini_grip/rerun_ui.py) | 100% Rerun-native live 3D domes, force charts, and 2D-Lite HUD for 8 GB factory laptops |
| [`paxini_grip/worker_mode.py`](paxini_grip/worker_mode.py) | Factory shift collector (`Bahasa Indonesia / EN / 中文 / BM`), automatic QC, and Hugging Face uploader |
| [`paxini_grip/challenge_runner.py`](paxini_grip/challenge_runner.py) | Live Paper Bag Challenge runner with Tier-1 online learning & voice reveals |
| [`models/bakery_tacnet_v2.npz`](models/bakery_tacnet_v2.npz) | Shipped Gen 5 pure-NumPy weights (`868 KB`, `< 3e-6` PyTorch parity) |
| [`scripts/train_tacnet_v2.py`](scripts/train_tacnet_v2.py) | Reproducible multi-view (`4F + 2F`) SWA trainer & exporter |
| [`docs/worker_quick_guide.md`](docs/worker_quick_guide.md) | 1-page operator guide ([Bahasa Indonesia version](docs/worker_quick_guide_id.md)) |
| [`docs/factory_continuous_training.md`](docs/factory_continuous_training.md) | Continuous factory data sync, Lightsail ops, and safety gates |
