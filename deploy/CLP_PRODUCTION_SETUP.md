# CLP Production Wiring & Mac Studio Bridge Setup ($0)

This runbook covers deploying the production-wired Continuous Learning Pipeline (CLP) on
AWS Lightsail (`aevo-lightsail`) and the Mac Studio fallback worker (`launchd`).

## Architecture ($0 Incremental Spend)

1. **AWS Lightsail Controller (`paxini-clp-loop.service` / `paxini-clp-loop@.service`)** — runs every 30m:
   - Resolves & freezes exact 40-char HF dataset commit SHA from `/var/lib/paxini/state/sync_state.json` (rejects `'main'`).
   - Scopes `/var/lib/paxini/data/inbox`: legacy historical archives (`< 2027-01-01T00:00:00Z`, `f5e872b4`, or belonging to the historical split) receive deterministic decision `HISTORICAL_NOT_PROSPECTIVE` (**0 false integrity failures**).
   - Admits post-cutoff prospective shifts via `paxini_grip.prospective_admission` (`clp_admit`) using canonical historical splits `reports/ws_b/manifests/partition_6class_conservative_f5e872b4.json` (SHA-256 `2570726190c51a5368a59fa7554a19eac85cf35b0d4ddf42c1e68700baddc282`).
   - Evaluates trigger (`>=30` new independent `TRAIN` specimens, class/domain coverage, `>=6` `DEVELOPMENT_VALIDATION` specimens, 0 integrity failures, non-duplicate fingerprint).
   - Writes atomic job bundles to `/var/lib/paxini/clp/dispatch/outbox/<run_id>/job.json`.
   - Ingests worker results from `/var/lib/paxini/clp/dispatch/inbox/<run_id>/result.json`, runs `scripts/clp_eval.py` vs frozen Gen 5 (358/475 overlap disclosed), vendored B'/C'/E', and Mechanical Baseline on `DEVELOPMENT_VALIDATION` only, emits Bahasa Indonesia active-learning tasks, and writes atomic `dashboard.json`.
   - Escalates to `WAITING_FOR_GPU` (`escalation_required=true`) ONLY if both Colab and the Mac Studio worker heartbeat are unavailable/stale. Never passes `--no-local-fallback` in production.

2. **Mac Studio Poller (`com.paxini.clp-studio-worker.plist`)** — runs every 5m:
   - Publishes atomic heartbeat (`studio_worker.json`) to Lightsail over SSH.
   - Pulls pending `job.json` bundles, verifies frozen `manifest_sha256`, routes `colab_gpu` (if non-interactive driver configured) -> `mac_studio_mps` (bounded threads) -> `mac_studio_cpu` -> `WAITING_FOR_GPU`.
   - Uploads `candidate.npz` + `candidate_meta.json` + `metrics.json` + atomic `result.json` back to Lightsail.
   - Never promotes champion models (`PAXINI_ALLOW_AUTO_PROMOTE=0`, `PAXINI_CLP_CANDIDATE_ONLY=1`).

## Prerequisite: Mac Studio -> Lightsail Non-Interactive SSH

Verify non-interactive SSH connectivity from Mac Studio to `aevo-lightsail`:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=5 aevo-lightsail "hostname && id"
```

If `aevo-lightsail` is not configured in `~/.ssh/config` on Mac Studio yet, add a host stanza
(using an existing SSH key authorized for the `paxini` user on Lightsail — never commit keys):

```sshconfig
Host aevo-lightsail
  HostName <LIGHTSAIL_PUBLIC_IP>
  User paxini
  IdentityFile ~/.ssh/id_ed25519
  IdentitiesOnly yes
  ServerAliveInterval 30
```

Authorize the Mac Studio public key (`~/.ssh/id_ed25519.pub`) in `/home/paxini/.ssh/authorized_keys`
on Lightsail (mode `0700` on `.ssh`, `0600` on `authorized_keys`), then ensure `/var/lib/paxini/clp/dispatch`
is owned by `paxini:paxini`.

## Lightsail Install Commands (Production + Isolated Staging)

```bash
# 1. Update repo on Lightsail (preserving paxini ownership)
sudo -u paxini git -C /opt/paxini-grip fetch origin
sudo -u paxini git -C /opt/paxini-grip checkout master
sudo -u paxini git -C /opt/paxini-grip pull --ff-only origin master

# 2. Install production service/timer and template unit for isolated instances
sudo install -m 0644 /opt/paxini-grip/deploy/paxini-clp-loop.service /etc/systemd/system/paxini-clp-loop.service
sudo install -m 0644 /opt/paxini-grip/deploy/paxini-clp-loop.timer /etc/systemd/system/paxini-clp-loop.timer
sudo install -m 0644 /opt/paxini-grip/deploy/paxini-clp-loop@.service /etc/systemd/system/paxini-clp-loop@.service
sudo install -m 0644 /opt/paxini-grip/deploy/paxini-clp-loop@.timer /etc/systemd/system/paxini-clp-loop@.timer
sudo systemctl daemon-reload

# 3. Prepare production & isolated staging directories
sudo install -d -o paxini -g paxini -m 0750 /var/lib/paxini/clp/dispatch/outbox /var/lib/paxini/clp/dispatch/inbox /var/lib/paxini/clp/dispatch/heartbeats
sudo install -d -o paxini -g paxini -m 0750 /var/lib/paxini/clp-staging/shifts /var/lib/paxini/clp-staging/dispatch/outbox /var/lib/paxini/clp-staging/dispatch/inbox /var/lib/paxini/clp-staging/dispatch/heartbeats

# 4. Enable & run production loop immediately
sudo systemctl enable --now paxini-clp-loop.timer
sudo systemctl start paxini-clp-loop.service
cat /var/lib/paxini/clp/dashboard.json

# 5. Optional: run isolated staging instance (never touches production state/registry/splits)
sudo systemctl start paxini-clp-loop@staging.service
cat /var/lib/paxini/clp-staging/dashboard.json
```

## Mac Studio LaunchAgent Install Commands

```bash
# 1. Install launchd plist (adjust Python/repo paths if cloned outside ~/Desktop/paxini-grip)
mkdir -p ~/Library/LaunchAgents ~/Library/Logs
cp /Users/yclau/Desktop/paxini-grip/deploy/com.paxini.clp-studio-worker.plist ~/Library/LaunchAgents/com.paxini.clp-studio-worker.plist

# 2. Load LaunchAgent (polls every 5 minutes, bounded 4 threads)
launchctl bootout "gui/$(id -u)/com.paxini.clp-studio-worker" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" ~/Library/LaunchAgents/com.paxini.clp-studio-worker.plist
launchctl kickstart -k "gui/$(id -u)/com.paxini.clp-studio-worker"

# 3. Check logs
tail -n 30 ~/Library/Logs/paxini-clp-studio-worker.log
```
