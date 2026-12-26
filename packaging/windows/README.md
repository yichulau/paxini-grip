# Windows x64 Standalone Installer Packaging (`Paxini-Grip-Setup-*.exe`)

Produces a genuinely self-contained, double-click, **zero-UAC** Windows x64 installer:

```text
Paxini-Grip-Setup-0.1.0-<sha7>-win64.exe
```

## Key Guarantees
- **Zero setup for factory workers:** bundles pinned `python-build-standalone` CPython 3.12 (`x86_64-pc-windows-msvc` `install_only`, SHA-256 verified), `paxini-grip` installed from a non-editable wheel built from `git archive HEAD`, `rerun-sdk` (`rerun.exe`), `numpy`, `scipy`, `pandas`, `scikit-learn`, `pyserial`, `paxini-sdk`, `huggingface_hub`, `Pillow`, `pyarrow`, `requests`, and the verified Gen-3 TacNet-91Hz model (`618add74fba2c50bf3be17b289bea259d6224ab5d87760eafa602177df48614b`).
- **Zero UAC / Admin prompt:** Inno Setup installs per-user into `%LOCALAPPDATA%\Programs\Paxini Grip` (`PrivilegesRequired=lowest`).
- **Zero console window popup:** Desktop / Start Menu shortcuts launch `PaxiniGrip.exe` (`/SUBSYSTEM:WINDOWS` -> `runtime\pythonw.exe -I -B` with `CREATE_NO_WINDOW`). Admins & automated checks use `PaxiniGripCLI.exe` (`/SUBSYSTEM:CONSOLE`).
- **Persistent, tamper-resistant Collection-Only Pilot locks:** `PAXINI_PILOT_COLLECTION_ONLY=1`, `PAXINI_DISABLE_ONLINE_LEARNING=1`, and `PAXINI_ALLOW_AUTO_PROMOTE=0` are seeded to `%LOCALAPPDATA%\PaxiniGrip\pilot_config.env`, repaired on tampering, and enforced over hostile caller env vars.
- **100% Rerun-only visualization:** zero banned web/GUI frameworks.

## Build on Windows x64

Prerequisites: Git, Python 3.12+, MSVC Build Tools (or MinGW `gcc`), and Inno Setup 6 (`ISCC.exe`).

```powershell
python packaging\windows\build_standalone_windows.py --out dist\windows-standalone
```

Outputs in `dist\windows-standalone\`:
- `Paxini-Grip-Setup-0.1.0-<sha7>-win64.exe`
- `SHA256SUMS.txt`
- `BUILD_INFO.json`

## Automated Clean-Environment Verification (Windows)

```powershell
python packaging\windows\verify_windows_installer.py --dist-dir dist\windows-standalone
```

This silently installs the `.exe` into an isolated temporary `LOCALAPPDATA`, checks PE GUI/CLI subsystems, verifies `--version`, `--dry-run`, Collection-Only Pilot persistence & tamper/override resistance, Gen-3 model SHA-256, 0 `.py` diffs vs `git archive HEAD`, `worker-status --no-sync`, `voice-check`, and runs silent uninstall to confirm clean removal.

## CI / $0 GitHub Actions

See [`.github/workflows/build-windows-installer.yml`](../../.github/workflows/build-windows-installer.yml) — runs automatically on `windows-latest` (free on public repositories).
