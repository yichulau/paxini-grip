# Factory Continuous Training Guide (Private Hugging Face + AWS Nightly Cron)

End-to-end setup for deploying **4-tip PaXini GEN4 gloves + MacBook + Webcam** to a factory worker (inheriting Winnie's **3D Bread-Scan Collection Guide** & **interactive Game Mode**), synced via **private Hugging Face repos** and retrained automatically every night on your **AWS server** through Jan 6.

```
[Worker MacBook (4-Tip Glove + Webcam)]
   ├── Shift start : auto-pulls latest promoted Gen-N model (38 KB .npz) from private HF
   ├── During shift: runs Winnie's 3D Collection Guide OR frozen Game Mode (--record-verified)
   └── Shift end   : auto-zips & uploads shift to Private HF Dataset repo
                          │
                          ▼ (Nightly 11:00 PM Cron on AWS CPU)
[AWS Server — scripts/continuous_train.py]
   ├── Pulls all new shift zips + seed bundle (SHA-256 dedup, locked unseen-specimen split)
   ├── Trains PyTorch TacNet-91Hz end-to-end (~60s on AWS CPU, <1e-5 NumPy parity check)
   ├── Runs Winnie's Gen-4 A–E 2F vs 4F Validation Matrix
   └── No-Regression Gate: promotes Gen-(N+1) ONLY if holdout Acc & Macro-F1 don't drop
         ├── Archives Gen-N -> models/archive/gen_NNN_tacnet.npz
         ├── Appends models/evolution_log.json + models/FACTORY_REPORT.md (Jan 6 chart!)
         └── Publishes Gen-(N+1) -> Private HF Model repo (worker gets it next morning!)
```

---

## Step 1 — Hugging Face Dataset Sync Configuration (Dataset-Only, Public Dataset)

For the Collection-First Pilot deployment, worker shifts upload to the existing **public** Hugging Face dataset `YiChuLau/paxini-paper-bag-tactile-91hz` under `shifts/<YYYY-MM-DD>/<shift_id>.zip` (collision-safe; never touches `paper_bag_joint_391.zip`, `data/`, or `README.md`).

- **Worker workstation (`worker_upload`)** — requires only **one** fine-grained write token scoped exclusively to `YiChuLau/paxini-paper-bag-tactile-91hz` (no model repo needed).
- **Central Lightsail server (`central_training`)** — pulls `YiChuLau/paxini-paper-bag-tactile-91hz` **anonymously with no HF token required** (`paxini-data-sync.service` / `deploy/paxini_data_sync.py`).
- **Model publication (`model_publication`)** — stays strictly **disabled** in pilot collection-only mode (`PAXINI_PILOT_COLLECTION_ONLY=1`, `PAXINI_HF_PUSH_ENABLED=false`) and continues to require a private model repo if ever enabled later.

Before every upload or pull, `paxini_grip/hf_sync.py` verifies repo reachability, enforces private-only on all model repos and non-allowlisted dataset repos, validates `shifts/<date>/<shift_id>.zip` protected-path rules, and verifies SHA-256 checksums.

```env
PAXINI_HF_DATASET_REPO=YiChuLau/paxini-paper-bag-tactile-91hz
PAXINI_PILOT_COLLECTION_ONLY=1
PAXINI_HF_PUSH_ENABLED=false
# Only needed on worker workstations (not needed on Lightsail for public dataset pull):
# PAXINI_HF_WORKER_UPLOAD_TOKEN=your_fine_grained_dataset_write_token
```

---

## Step 2 — Set Up the Factory Worker's MacBook (4-Tip Glove + Webcam)

1. Clone the repo & install extras:
   ```bash
   git clone https://github.com/yichulau/paxini-grip.git
   cd paxini-grip
   python3 -m venv .venv
   .venv/bin/pip install -e ".[game,vision,factory]"
   ```
2. Put `.env` in the repo root (same 4 lines from Step 1 — `HF_TOKEN`, `PAXINI_HF_MODEL_REPO`, `PAXINI_HF_DATASET_REPO`, `GEMINI_API_KEY`).
3. **Worker daily commands (1 command per shift — auto-pulls latest model at start, auto-uploads shift at end!):**
   - **Multi-SKU 3D Bread-Scan Collection Shift** *(inherits Winnie's Gemini bread scan, 3D gold/green zones, Zero, and Next Sample handoff)*:
     ```bash
     .venv/bin/paxini-grip factory-shift --worker worker_01 --mode collect --camera 0 --audio
     ```
   - **Frozen QA Evaluation & Hard-Example Shift** *(inherits Winnie's interactive Game Mode — model stays frozen during shift while every Correct / Confirmed-Label round saves a `GOLD` `.npz` episode for nightly retraining)*:
     ```bash
     .venv/bin/paxini-grip factory-shift --worker worker_01 --mode game --audio
     ```
   *(If factory Wi-Fi drops, both commands fall back cleanly to the cached local model and save the shift under `data/datasets/factory_shifts/` so nothing is ever lost.)*

---

## Step 3 — Lightsail Scheduled Sync & Task-Scoped Candidate Training (`/opt/paxini-grip/deploy/`)

Versioned deployment wrappers live at `deploy/paxini_data_sync.py` and `deploy/paxini_trainer.py`:
- `deploy/paxini_data_sync.py` pulls `shifts/*.zip` anonymously (no HF token needed) from `YiChuLau/paxini-paper-bag-tactile-91hz`, inspects both root and nested `<fingers>/manifest.json` shift zips, reconciles `corrections.jsonl`, and evaluates both legacy (`PAXINI_NEW_SPECIMEN_TRIGGER=100`) and schema-v2 per-task data gates (`freshness`, `product_identity`, `proofing_condition`, `texture_firmness`).
- `deploy/paxini_trainer.py` preserves `PAXINI_PILOT_COLLECTION_ONLY=1`, `PAXINI_HF_PUSH_ENABLED=false`, never passes `--force-promote`, keeps Gen-3 `paper_bag_tacnet.npz` untouched, and trains CPU-only task candidates under `/var/lib/paxini/models/tasks/<task>/candidates/` with reports at `/var/lib/paxini/reports/TASK_CANDIDATES_REPORT.md` and `/var/lib/paxini/reports/task_training_summary.json`.

### Replacing pre-existing untracked `deploy/` files on Lightsail during deployment
Because `deploy/paxini_data_sync.py` and `deploy/paxini_trainer.py` previously existed as untracked local files on `aevo-lightsail`, back them up before `git pull` so git does not abort on untracked file collisions:

```bash
cd /opt/paxini-grip
sudo mkdir -p /var/backups/paxini-deploy-$(date -u +%Y%m%dT%H%M%SZ)
sudo mv deploy/paxini_data_sync.py deploy/paxini_trainer.py /var/backups/paxini-deploy-$(date -u +%Y%m%dT%H%M%SZ)/
sudo git pull --ff-only origin master
sudo sed -i 's|^PAXINI_HF_DATASET_REPO=.*|PAXINI_HF_DATASET_REPO=YiChuLau/paxini-paper-bag-tactile-91hz|' /etc/paxini/paxini.env
sudo systemctl start paxini-data-sync.service
sudo systemctl start paxini-trainer.service
```

Manual trigger (collection-only, no auto-promotion):
```bash
sudo -u paxini /usr/local/bin/paxini-train --pull-hf
```

---

## Step 4 — Daily Monitoring & Jan 6 Presentation Assets

- Every morning, open your private HF model repo (`https://huggingface.co/YiChuLau/paxini-factory-model`) — its `README.md` is auto-updated with:
  - **Daily Evolution Table (`Gen 3 → Gen 4 → ... → Jan 6`)**: train/test episode growth, holdout accuracy, Macro-F1, and `PROMOTED` vs `HELD (Gate)` decisions.
  - **Latest Gen-4 A–E 2-Finger vs 4-Finger Validation Matrix** on strictly unseen specimens.
- **Instant Rollback:** every superseded model is archived under `models/archive/gen_NNN_tacnet.npz` (both on AWS and in the private HF Model repo).
- **Right before Jan 6:** optionally run `notebooks/train_paper_bag_joint_gen2.ipynb` once on Colab T4 using `data/factory_state/factory_merged_latest.zip` for the CUDA `TabPFN-v2` + `Chronos-T5-Tiny` benchmark slide.
