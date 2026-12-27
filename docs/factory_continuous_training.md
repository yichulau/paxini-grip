# Factory Continuous Training Guide (Public HF Dataset + Lightsail CPU Task Training)

End-to-end setup for deploying **PaXini GEN4 gloves** on worker workstations (Windows or macOS) synced to the shared **public Hugging Face dataset** (`YiChuLau/paxini-paper-bag-tactile-91hz`) and trained automatically on **AWS Lightsail (CPU-only, collection-only pilot mode)**.

```
[Worker Workstation (PaXini GEN4 Glove)]
   ├── During shift: records schema-v2 labelled bread pinches in Collection-Only Pilot Mode
   └── Shift sync  : uploads collision-safe shifts/<YYYY-MM-DD>/<shift_id>.zip to
                     YiChuLau/paxini-paper-bag-tactile-91hz (single dataset write token)
                          │
                          ▼ (Every 5m sync + Nightly 23:02 MYT on AWS Lightsail CPU)
[Lightsail Server — deploy/paxini_data_sync.py + deploy/paxini_trainer.py]
   ├── Pulls shifts/*.zip anonymously (no HF token required; baseline never double-ingested)
   ├── Reconciles cross-archive undos & corrections.jsonl with tactile SHA-256 deduplication
   ├── Trains CPU-only task-scoped TacNet-91Hz candidates (freshness, product_identity, ...)
   └── Collection-Only Pilot Lock (PAXINI_PILOT_COLLECTION_ONLY=1, PAXINI_HF_PUSH_ENABLED=false):
         ├── Saves candidates -> /var/lib/paxini/models/tasks/<task>/candidates/
         ├── Writes reports   -> /var/lib/paxini/reports/TASK_CANDIDATES_REPORT.md + JSON
         └── Keeps Gen-3 production model paper_bag_tacnet.npz untouched (no auto-promotion)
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
2. Put `.env` in the repo root (dataset-only: `PAXINI_HF_DATASET_REPO=YiChuLau/paxini-paper-bag-tactile-91hz`, `PAXINI_HF_WORKER_UPLOAD_TOKEN` or `HF_TOKEN`, and optional `GEMINI_API_KEY`; no model repo required).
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
Because `deploy/paxini_data_sync.py` and `deploy/paxini_trainer.py` previously existed as untracked local files on `aevo-lightsail`, back them up before `git pull` so git does not abort on untracked file collisions, and preserve ownership of `/opt/paxini-grip` (`paxini:paxini`) and permissions of `/etc/paxini/paxini.env` (`0640 root:paxini`):

```bash
cd /opt/paxini-grip
BACKUP_DIR="/var/backups/paxini-deploy-$(date -u +%Y%m%dT%H%M%SZ)"
sudo mkdir -p "$BACKUP_DIR"
sudo cp -a /etc/paxini/paxini.env "$BACKUP_DIR/paxini.env.bak"
sudo mv deploy/paxini_data_sync.py deploy/paxini_trainer.py "$BACKUP_DIR/"
sudo git pull --ff-only origin master
sudo chown -R paxini:paxini /opt/paxini-grip
sudo sed -i 's|^PAXINI_HF_DATASET_REPO=.*|PAXINI_HF_DATASET_REPO=YiChuLau/paxini-paper-bag-tactile-91hz|' /etc/paxini/paxini.env
sudo chown root:paxini /etc/paxini/paxini.env
sudo chmod 0640 /etc/paxini/paxini.env
sudo systemctl start paxini-data-sync.service
sudo systemctl start paxini-trainer.service
```

Manual trigger (collection-only, no auto-promotion):
```bash
sudo -u paxini /usr/local/bin/paxini-train --pull-hf --tasks-only
```

---

## Step 4 — Inspecting Candidate Models & Reports (Collection-Only Pilot)

Model publication to Hugging Face stays disabled (`PAXINI_PILOT_COLLECTION_ONLY=1`, `PAXINI_HF_PUSH_ENABLED=false`) and Gen-3 `paper_bag_tacnet.npz` stays untouched. After each scheduled or manual run on Lightsail, inspect:

- **Task candidate report:** `/var/lib/paxini/reports/TASK_CANDIDATES_REPORT.md` (and machine-readable `/var/lib/paxini/reports/task_training_summary.json`) — per-task status (`HELD_COLLECTION_ONLY_MODE` vs `INSUFFICIENT_DATA` with exact unique physical specimens needed), holdout accuracy, Macro-F1, FAR/FRR, ECE, and latency.
- **Task candidate artifacts & registries:** `/var/lib/paxini/models/tasks/<task>/candidates/gen_NNN_<task>_tacnet.npz` and `/var/lib/paxini/models/tasks/<task>/registry.json` (`active/` remains empty in pilot mode).
- **Combined factory report & run logs:** `/var/lib/paxini/reports/FACTORY_REPORT.md`, `/var/lib/paxini/state/sync_state.json`, `/var/lib/paxini/state/trainer_state.json`, and `/var/log/paxini/trainer.jsonl`.
