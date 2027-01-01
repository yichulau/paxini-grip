# CLP Production Wiring & $0 Git Control-Plane Dispatch Setup

This runbook covers deploying the production-wired Continuous Learning Pipeline (CLP) on
AWS Lightsail and the Mac Studio fallback worker (`launchd`) using the **$0 Git control-plane
bridge** (`clp-dispatch` branch) + **reference-based Hugging Face dataset transfer**.

> **Why Git control-plane instead of SSH?**
> Mac Studio cannot reach Lightsail port 22 directly, Lightsail's `paxini` service account has
> `/usr/sbin/nologin` with no `authorized_keys`, and dispatch directories are `paxini:paxini 0750`.
> Instead, `ubuntu` on Lightsail (passwordless `sudo` + authenticated `gh`/`git`) and Mac Studio
> (`git` CLI) exchange **small control metadata JSONs only** over the dedicated `clp-dispatch`
> branch, while dataset archives are downloaded by reference from the public HF dataset at the
> exact frozen 40-char revision.

## Public-Repository Safety Contract (Non-Negotiable)

`yichulau/paxini-grip` is a **PUBLIC** GitHub repository. The `clp-dispatch` branch (never
`master` or `main`) is strictly restricted by `validate_git_dispatch_tree()` to **three small
JSON paths only**:

- `<instance>/outbox/<run_id>/job.json` — `run_id`, `instance` (`production` | `staging`),
  frozen 40-char `hf_revision`, `hf_dataset`, relative HF paths + SHA-256 digests of prospective
  `TRAIN` and `DEVELOPMENT_VALIDATION` archives only, `train_specimen_ids`, `dev_val_specimen_ids`,
  fingerprints, and logical `checkpoint_id`.
- `<instance>/heartbeats/studio_worker.json` — Mac Studio compute/PyTorch/MPS health heartbeat.
- `<instance>/inbox/<run_id>/result.json` — status, compute target, training metrics,
  `candidate_sha256`, and Studio-computed `DEVELOPMENT_VALIDATION` `eval_summary` (Gen 5 with
  358/475 overlap disclosure, B'/C'/E', Mechanical Baseline, Bahasa Indonesia active-learning tasks).

**NEVER committed to `clp-dispatch` or any git branch:** raw recordings, `.zip` shift archives,
unpacked episodes, prospective manifests, `LOCKED_FINAL_EVALUATION` IDs/manifests, blinded
outcomes, credentials, or model weights (`.npz`/`.pt`).

- **Dataset transfer by reference:** Mac Studio downloads each referenced `TRAIN` /
  `DEVELOPMENT_VALIDATION` archive from `YiChuLau/paxini-paper-bag-tactile-91hz` at the exact
  frozen 40-char `hf_revision`, verifies every archive's SHA-256 (re-downloading on mismatch),
  and refuses any holdout/quarantine/locked path fail-closed.
- **Candidate weights stay local on Mac Studio:** Studio trains strictly on `train_specimen_ids`,
  evaluates strictly on `dev_val_specimen_ids`, keeps `candidate.npz` locally under
  `~/.paxini_clp_studio_worker/jobs/<run_id>/`, and returns only the small metrics + `eval_summary`
  in `result.json`.

## Architecture ($0 Incremental Spend)

1. **Lightsail CLP Controller (`paxini-clp-loop.service` / `paxini-clp-loop@.service`, user `paxini`, every 30m):**
   - Resolves & freezes exact 40-char HF commit SHA from `/var/lib/paxini/state/sync_state.json`.
   - Scopes `/var/lib/paxini/data/inbox`: legacy pre-cutoff archives (`shifts/20261228_*.zip` ..
     `20261231_*.zip`, timestamps all `< 2027-01-01T00:00:00Z`, or all episodes in the historical
     split) receive `HISTORICAL_NOT_PROSPECTIVE` (**0 false integrity failures**). Post-cutoff
     shifts (path date `>= 2027-01-01` or `packed_at_utc`/`updated_at_utc`/`recorded_at_utc` `>= cutoff`)
     receive `PROSPECTIVE_CANDIDATE` even if the inbox revision or archive metadata carries `f5e872b4`.
   - Runs prospective admission (`clp_admit`) with canonical `partition_6class_conservative_f5e872b4.json`
     (SHA-256 `2570726190c51a5368a59fa7554a19eac85cf35b0d4ddf42c1e68700baddc282`), writes a
     content-stable frozen manifest snapshot, binds `manifest_path`/`manifest_sha256`/fingerprints/
     archive hashes onto the job at enqueue (never rebinding an existing job to a later manifest),
     and writes `/var/lib/paxini/clp/dispatch/outbox/<run_id>/job.json`.
   - Idempotently ingests `dispatch/inbox/<run_id>/result.json` (marking each consumed by SHA-256 so
     later ticks never reprocess, never burn retries, and never keep refreshing heartbeats of stale
     `RUNNING` jobs), updates `dashboard.json` atomically, and escalates to `WAITING_FOR_GPU`
     **only** when both Colab and the Mac Studio heartbeat are unavailable/stale. Never passes
     `--no-local-fallback` in production and never auto-promotes champion models.

2. **Lightsail Git Dispatch Sync (`paxini-clp-dispatch-sync.timer`, user `ubuntu`, every 5m):**
   - Runs `scripts/clp_dispatch_git_sync.py --use-sudo` using `ubuntu`'s authenticated `gh auth setup-git`
     git credentials and passwordless `sudo` to read/write `paxini:paxini 0750` dispatch directories
     for both `production` (`/var/lib/paxini/clp`) and `staging` (`/var/lib/paxini/clp-staging`).
   - Publishes sanitized `job.json` control metadata to `clp-dispatch` (normal push with rebase retry,
     no force push) and atomically installs fetched `result.json` and `studio_worker.json` owned by `paxini:paxini`.

3. **Mac Studio Poller (`com.paxini.clp-studio-worker.plist`, `launchd`, every 5m):**
   - Runs `scripts/clp_studio_worker.py --bridge-mode git --git-branch clp-dispatch --instance production --instance staging`
     using plain `git` CLI (no `gh` CLI required), keeping production (`~/.paxini_clp_studio_worker/production`)
     and staging (`~/.paxini_clp_studio_worker/staging`) working directories strictly separate.
   - Routes `colab_gpu` -> `mac_studio_mps` (bounded 4 threads) -> `mac_studio_cpu` -> `WAITING_FOR_GPU`.
   - Resolves dated Hugging Face archive paths (`shifts/YYYY-MM-DD/<filename>.zip`) from flat Lightsail
     inbox names by matching basename AND SHA-256 against the public HF dataset tree at the frozen revision.
   - Skips terminal/consumed jobs, bounds local failure retries without pushing duplicate failure commits
     every poll, and continues past failing jobs so head-of-line failures never starve later jobs.

## Lightsail Install Commands (Controller + Git Sync Timer)

```bash
# 1. Update repo on Lightsail (preserving paxini ownership)
sudo -u paxini git -C /opt/paxini-grip fetch origin
sudo -u paxini git -C /opt/paxini-grip checkout master
sudo -u paxini git -C /opt/paxini-grip pull --ff-only origin master

# 2. Ensure ubuntu's git credential helper uses its authenticated gh session
gh auth status
gh auth setup-git

# 3. Install CLP controller units + template units + Git dispatch sync units
sudo install -m 0644 /opt/paxini-grip/deploy/paxini-clp-loop.service /etc/systemd/system/paxini-clp-loop.service
sudo install -m 0644 /opt/paxini-grip/deploy/paxini-clp-loop.timer /etc/systemd/system/paxini-clp-loop.timer
sudo install -m 0644 /opt/paxini-grip/deploy/paxini-clp-loop@.service /etc/systemd/system/paxini-clp-loop@.service
sudo install -m 0644 /opt/paxini-grip/deploy/paxini-clp-loop@.timer /etc/systemd/system/paxini-clp-loop@.timer
sudo install -m 0644 /opt/paxini-grip/deploy/paxini-clp-dispatch-sync.service /etc/systemd/system/paxini-clp-dispatch-sync.service
sudo install -m 0644 /opt/paxini-grip/deploy/paxini-clp-dispatch-sync.timer /etc/systemd/system/paxini-clp-dispatch-sync.timer
sudo systemctl daemon-reload

# 4. Prepare production & isolated staging directories (paxini:paxini 0750)
sudo install -d -o paxini -g paxini -m 0750 /var/lib/paxini/clp/dispatch/outbox /var/lib/paxini/clp/dispatch/inbox /var/lib/paxini/clp/dispatch/heartbeats
sudo install -d -o paxini -g paxini -m 0750 /var/lib/paxini/clp-staging/shifts /var/lib/paxini/clp-staging/dispatch/outbox /var/lib/paxini/clp-staging/dispatch/inbox /var/lib/paxini/clp-staging/dispatch/heartbeats
mkdir -p /home/ubuntu/.paxini

# 5. Enable & start the 30m controller timer and 5m Git dispatch sync timer
sudo systemctl enable --now paxini-clp-loop.timer paxini-clp-dispatch-sync.timer
sudo systemctl start paxini-clp-loop.service
sudo systemctl start paxini-clp-dispatch-sync.service
cat /var/lib/paxini/clp/dashboard.json
```

## Mac Studio LaunchAgent Install Commands

> **PyTorch + MPS Interpreter Requirement:**
> `/Users/yclau/Desktop/paxini-grip/.venv` currently has **no `torch` installed**.
> Create or select a venv with PyTorch (e.g. `torch` with MPS support) and update
> `ProgramArguments[0]` in `~/Library/LaunchAgents/com.paxini.clp-studio-worker.plist`
> (defaulted to `/Users/yclau/Desktop/paxini-grip/.venv-mps/bin/python`) before loading.

```bash
# 1. Verify your torch+MPS venv (replace .venv-mps with your torch-enabled venv path)
/Users/yclau/Desktop/paxini-grip/.venv-mps/bin/python -c "import torch; print(torch.__version__, 'MPS:', torch.backends.mps.is_available())"

# 2. Install LaunchAgent plist (git control-plane mode, branch clp-dispatch, 5m interval)
mkdir -p ~/Library/LaunchAgents ~/Library/Logs
cp /Users/yclau/Desktop/paxini-grip/deploy/com.paxini.clp-studio-worker.plist ~/Library/LaunchAgents/com.paxini.clp-studio-worker.plist
# Edit ~/Library/LaunchAgents/com.paxini.clp-studio-worker.plist if your torch venv path differs.

# 3. Load and trigger LaunchAgent
launchctl bootout "gui/$(id -u)/com.paxini.clp-studio-worker" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" ~/Library/LaunchAgents/com.paxini.clp-studio-worker.plist
launchctl kickstart -k "gui/$(id -u)/com.paxini.clp-studio-worker"

# 4. Inspect logs
tail -n 30 ~/Library/Logs/paxini-clp-studio-worker.log ~/Library/Logs/paxini-clp-studio-worker.err.log
```
