# Lightsail Data Sync (`paxini-data-sync.service`) Deployment Requirements

## Root Cause of Previous Failures

Although archive downloads from Hugging Face were already mostly incremental, the previous
`deploy/paxini_data_sync.py` reparsed all 152 shift/baseline zip archives on every 5-minute
timer run and held full episode metadata across cumulative archives in memory. Under load
this grew to ~2 GiB of RAM, caused heavy swapping on the 4 GiB Lightsail host, and timed out
at `RuntimeMaxSec=600`.

## Incremental Sync Fix

- **`paxini_grip/hf_sync.py`**:
  - Fetches repo privacy, dataset revision (`repo_info.sha`), and per-file LFS SHA-256
    metadata in a single `repo_info(..., files_metadata=True)` call instead of per-file
    `get_paths_info()` round trips.
  - Reuses unchanged local archives by verifying revision + file stat/SHA-256 metadata in
    `.pull_sync_state.json`, and supports `prune_superseded=False` so local archives are
    never deleted during sync.
- **`deploy/paxini_data_sync.py`**:
  - Slims episode metadata immediately during archive inspection (dropping heavy unused
    arrays such as `calibrated_wrench_n` and diagnostic blobs).
  - Caches per-archive inspection output keyed by zip SHA-256 in gzipped JSON files under
    `/var/lib/paxini/state/archive_cache/`, paired with `/var/lib/paxini/state/zip_stat_cache.json`
    and `/var/lib/paxini/state/sync_progress.json`.
  - Stream-reconciles archives while retaining only the winning occurrence per canonical
    tactile SHA-256 group (`O(unique episodes)` RAM instead of `O(cumulative archive occurrences)`).

## Verified Production Results (AWS Lightsail)

- **Cold full sync**: succeeded `2026-12-31 16:30:37 MYT` in **1m42s**
- **Warm incremental run**: completed in **4s** with **152/152** archive cache hits
- **Dataset revision**: `f5e872b406ffda029930e7fd7c828658adadd386`
- **Service health**: `healthy`

## Required Systemd Drop-In

A copy of the verified production systemd drop-in is checked into this repository at:

- [`deploy/systemd/paxini-data-sync.service.d/override.conf`](systemd/paxini-data-sync.service.d/override.conf)

It must remain installed at `/etc/systemd/system/paxini-data-sync.service.d/override.conf`:

```ini
[Service]
Restart=no
MemoryHigh=512M
MemoryMax=1G
CPUQuota=100%
TimeoutStartSec=900
RuntimeMaxSec=900
```

To install or restore the drop-in on Lightsail:

```bash
sudo install -d -m 0755 /etc/systemd/system/paxini-data-sync.service.d
sudo install -m 0644 \
  /opt/paxini-grip/deploy/systemd/paxini-data-sync.service.d/override.conf \
  /etc/systemd/system/paxini-data-sync.service.d/override.conf
sudo systemctl daemon-reload
```

## Deployment & Rollout Rules

1. **Keep Lightsail on `fix/lightsail-incremental-sync` until merged**:
   Until the incremental sync fix is merged into `master`, `/opt/paxini-grip` on Lightsail
   **must remain on branch `fix/lightsail-incremental-sync`**. Do not switch `/opt/paxini-grip`
   back to an older `master` commit that lacks this fix.
2. **Every future deploy must include this fix and preserve the drop-in**:
   No Lightsail deployment script is tracked in this repository (host-local deploy scripts
   live outside git tracking on the instance). Before any future `git pull`, branch switch,
   or service reload on Lightsail, verify both the incremental sync code and the systemd
   drop-in are present:

```bash
# Non-destructive pre-deploy check on Lightsail
sudo -u paxini git -C /opt/paxini-grip branch --show-current
grep -q "_ARCHIVE_CACHE_SCHEMA" /opt/paxini-grip/deploy/paxini_data_sync.py \
  || { echo "ERROR: incremental sync fix missing in deploy/paxini_data_sync.py" >&2; exit 1; }
grep -q "_fetch_repo_snapshot" /opt/paxini-grip/paxini_grip/hf_sync.py \
  || { echo "ERROR: incremental pull fix missing in paxini_grip/hf_sync.py" >&2; exit 1; }
test -s /etc/systemd/system/paxini-data-sync.service.d/override.conf \
  || { echo "ERROR: systemd drop-in override.conf missing" >&2; exit 1; }
```
