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

## Step 1 — Create Least-Privilege Role-Scoped Private Hugging Face Tokens (2 Minutes)

Never share a single admin/master token between worker laptops and the central training server. Create **Fine-grained** tokens at **https://huggingface.co/settings/tokens** per role:

- **`admin` (`PAXINI_HF_ADMIN_TOKEN`)** — one-time repo bootstrap ONLY (strictly rejected in worker contexts).
- **`worker_upload` (`PAXINI_HF_WORKER_UPLOAD_TOKEN`)** — Write access ONLY to `YiChuLau/paxini-factory-shifts` (cannot overwrite central models).
- **`worker_model_download` (`PAXINI_HF_WORKER_DOWNLOAD_TOKEN`)** — Read-only access to `YiChuLau/paxini-factory-model`.
- **`central_training` (`PAXINI_HF_CENTRAL_TRAINING_TOKEN`)** — Read access to shifts & models on the AWS trainer.
- **`model_publication` (`PAXINI_HF_MODEL_PUBLISH_TOKEN`)** — Write access ONLY to `YiChuLau/paxini-factory-model` for gated Gen-N promotions.

Before every factory upload, `paxini_grip/hf_sync.py` verifies `private == True` (fail-closed) and uses an atomic on-disk pending queue (`IncrementalSyncManager`) with SHA-256 verification, exponential backoff, duplicate suppression, and crash recovery.

```env
PAXINI_HF_MODEL_REPO=YiChuLau/paxini-factory-model
PAXINI_HF_DATASET_REPO=YiChuLau/paxini-factory-shifts
# Put ONLY worker tokens on worker laptops:
PAXINI_HF_WORKER_UPLOAD_TOKEN=your_worker_upload_token
PAXINI_HF_WORKER_DOWNLOAD_TOKEN=your_worker_download_token
```

Create both **private** repos and seed them with your current baseline model + 391-ep dataset (using `PAXINI_HF_ADMIN_TOKEN`):
```bash
.venv/bin/pip install -e ".[game,vision,factory]"
.venv/bin/paxini-grip factory-setup \
  --model-repo YiChuLau/paxini-factory-model \
  --dataset-repo YiChuLau/paxini-factory-shifts
```
Verify on Hugging Face that both repos show the **Private** lock icon.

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

## Step 3 — Set Up Nightly Continuous Retraining on Your AWS Server (5 Minutes)

A small **CPU-only AWS instance** (e.g. `t3.medium` or `c6i.large`, Ubuntu 22.04/24.04) trains full PyTorch `TacNet-91Hz` (`~8.5k` params) in **~60 seconds** — no GPU instance needed!

1. SSH into AWS and install the headless training environment (CPU PyTorch wheel):
   ```bash
   git clone https://github.com/yichulau/paxini-grip.git
   cd paxini-grip
   python3 -m venv .venv
   .venv/bin/pip install -e ".[factory]"
   .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```
2. Add the same `.env` file on AWS (`HF_TOKEN`, `PAXINI_HF_MODEL_REPO`, `PAXINI_HF_DATASET_REPO`).
3. Run a manual dry test once to verify everything connects:
   ```bash
   .venv/bin/python scripts/continuous_train.py --pull-hf --push-hf
   ```
4. Schedule the **nightly 11:00 PM cron job** (`crontab -e`):
   ```cron
   0 23 * * * cd /home/ubuntu/paxini-grip && .venv/bin/python scripts/continuous_train.py --pull-hf --push-hf >> /home/ubuntu/paxini-grip/data/factory_cron.log 2>&1
   ```

---

## Step 4 — Daily Monitoring & Jan 6 Presentation Assets

- Every morning, open your private HF model repo (`https://huggingface.co/YiChuLau/paxini-factory-model`) — its `README.md` is auto-updated with:
  - **Daily Evolution Table (`Gen 3 → Gen 4 → ... → Jan 6`)**: train/test episode growth, holdout accuracy, Macro-F1, and `PROMOTED` vs `HELD (Gate)` decisions.
  - **Latest Gen-4 A–E 2-Finger vs 4-Finger Validation Matrix** on strictly unseen specimens.
- **Instant Rollback:** every superseded model is archived under `models/archive/gen_NNN_tacnet.npz` (both on AWS and in the private HF Model repo).
- **Right before Jan 6:** optionally run `notebooks/train_paper_bag_joint_gen2.ipynb` once on Colab T4 using `data/factory_state/factory_merged_latest.zip` for the CUDA `TabPFN-v2` + `Chronos-T5-Tiny` benchmark slide.
