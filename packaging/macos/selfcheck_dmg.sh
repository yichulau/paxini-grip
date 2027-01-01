#!/usr/bin/env bash
# Self-check a built standalone DMG exactly as a worker Mac would see it:
# mount read-only, copy Paxini Grip.app to a temp dir, then run with a stripped
# environment (env -i, PATH=/usr/bin:/bin:/usr/sbin:/sbin, no PAXINI_REPO_ROOT, cwd=/).
#   bash packaging/macos/selfcheck_dmg.sh <dmg>
set -euo pipefail
DMG="${1:?dmg}"
T="$(mktemp -d "${TMPDIR:-/tmp}/paxini-selfcheck.XXXXXX")"
MNT="$T/mnt"; mkdir -p "$MNT"
cleanup() { hdiutil detach -quiet "$MNT" 2>/dev/null || true; rm -rf "$T"; }
trap cleanup EXIT
CLEAN=(env -i HOME="$HOME" USER="${USER:-worker}" TMPDIR="$T" PATH=/usr/bin:/bin:/usr/sbin:/sbin LANG=en_US.UTF-8)

echo "== hdiutil verify + mount (read-only)"
hdiutil verify -quiet "$DMG" && echo "checksum: VALID"
hdiutil attach -quiet -nobrowse -readonly -noautoopen -mountpoint "$MNT" "$DMG"
ls -la "$MNT" "$MNT/Extras"
[[ -L "$MNT/Applications" && "$(readlink "$MNT/Applications")" == "/Applications" ]] && echo "Applications symlink: OK"
[[ -f "$MNT/Extras/Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf" ]] || { echo "ERROR: missing Indonesian quick-start PDF in DMG Extras"; exit 1; }
[[ -f "$MNT/Extras/Paxini-Grip-Panduan-Cepat-Pekerja-ID.html" ]] || { echo "ERROR: missing Indonesian quick-start HTML in DMG Extras"; exit 1; }
ditto "$MNT/Paxini Grip.app" "$T/apps/Paxini Grip.app"
hdiutil detach -quiet "$MNT"
APP="$T/apps/Paxini Grip.app"
EXE="$APP/Contents/MacOS/PaxiniGrip"
PY="$APP/Contents/Resources/runtime/bin/python3.12"
for req in \
  "$APP/Contents/Resources/pilot_config.env" \
  "$APP/Contents/Resources/pilot_config.id-ID.env" \
  "$APP/Contents/Resources/quick_start/Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf" \
  "$APP/Contents/Resources/quick_start/Paxini-Grip-Panduan-Cepat-Pekerja-ID.html"; do
  [[ -f "$req" ]] || { echo "ERROR: missing required bundle asset: $req"; exit 1; }
done

echo; echo "== bundle metadata"
/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' -c 'Print :CFBundleVersion' -c 'Print :PXGitCommit' "$APP/Contents/Info.plist"
file "$EXE"
codesign --verify --strict --verbose=1 "$APP" 2>&1
du -sh "$APP"

echo; echo "== leak scan of copied bundle (shebangs/.pth/direct_url.json/launchers)"
leaks=0
for f in "$APP"/Contents/Resources/runtime/bin/* "$APP"/Contents/Resources/launcher/*; do
  [[ -f "$f" && ! -L "$f" ]] || continue
  if head -c 2 "$f" | grep -q '#!'; then
    LC_ALL=C grep -IEn "/Users/|\.t3/worktrees|homebrew|conda|pyenv" "$f" && leaks=1
  fi
done
[[ -z "$(find "$APP" -name direct_url.json)" ]] || { echo "direct_url.json present"; leaks=1; }
while IFS= read -r -d '' p; do LC_ALL=C grep -IEn "/Users/|worktrees|homebrew|conda|pyenv" "$p" && leaks=1; done < <(find "$APP" -name '*.pth' -print0)
[[ $leaks -eq 0 ]] && echo "leak scan: clean ($(find "$APP" -name '*.pth' | wc -l | tr -d ' ') .pth files, $(find "$APP" -name __pycache__ | wc -l | tr -d ' ') __pycache__ dirs, $(find "$APP" -name '*.pyc' | wc -l | tr -d ' ') .pyc)"

cd /
echo; echo "== PaxiniGrip --dry-run (Finder-style -psn_ arg is ignored)"
start=$(date +%s)
"${CLEAN[@]}" PAXINI_WORKER_HOME="$T/worker_home" "$EXE" -psn_0_424242 --dry-run >"$T/dry.json"; rc=$?
echo "rc=$rc  elapsed=$(( $(date +%s) - start ))s"
"$PY" -I -B -c "
import json,sys; d=json.load(open('$T/dry.json'))
print('ok:', d['ok'], '| problems:', d['problems'])
print('python:', d['python']['version'], 'isolated:', d['python']['isolated_flag'], 'no_user_site:', d['python']['no_user_site'])
print('sys.path outside bundle:', d['sys_path_outside_bundle'])
print('imports:', ', '.join(f'{k}={v}' for k,v in d['imports'].items()))
print('rerun viewer:', d['rerun_viewer'].get('version_output'), '| on PATH inside bundle:', bool(d['rerun_viewer'].get('rerun_on_path')))
m=d['bundled_model']; print('bundled model sha256:', m['sha256'], 'verified:', m['verified'], 'tacnet_load:', m.get('tacnet_load'))
print('pilot policy:', d.get('collection_only_enforced'), '| pilot_config_exists:', d.get('pilot_config_exists'))
print('hardware detection:', d['hardware_detection'])
assert d['ok'] is True and d['collection_only_enforced'] is True
"

echo; echo "== PaxiniGrip --print-effective-config (hostile env overrides rejected)"
"${CLEAN[@]}" PAXINI_WORKER_HOME="$T/worker_home" \
  PAXINI_PILOT_COLLECTION_ONLY=0 PAXINI_DISABLE_ONLINE_LEARNING=0 PAXINI_ALLOW_AUTO_PROMOTE=1 \
  "$EXE" --print-effective-config >"$T/eff.json"; rc=$?
echo "rc=$rc"
"$PY" -I -B -c "
import json; d=json.load(open('$T/eff.json'))
print('collection_only_enforced:', d['collection_only_enforced'], '| effective_env:', d['effective_env'])
assert d['collection_only_enforced'] is True
assert d['pilot_collection'] is True and d['disable_online_learning'] is True and d['allow_auto_promote'] is False
assert d['effective_env']['PAXINI_PILOT_COLLECTION_ONLY'] == '1'
assert d['effective_env']['PAXINI_DISABLE_ONLINE_LEARNING'] == '1'
assert d['effective_env']['PAXINI_ALLOW_AUTO_PROMOTE'] == '0'
"

echo; echo "== PaxiniGrip worker-status --no-sync (temp worker home)"
"${CLEAN[@]}" PAXINI_WORKER_HOME="$T/worker_home" "$EXE" worker-status --no-sync >"$T/status.json" 2>"$T/status.err"; rc=$?
echo "rc=$rc"
cat "$T/status.json"
[[ -s "$T/status.err" ]] && { echo "-- stderr:"; tail -5 "$T/status.err"; }

echo; echo "== bundled Python imports + Rerun recording smoke (no window)"
"${CLEAN[@]}" "$PY" -I -B -c "
import sys, numpy, scipy, scipy.signal, pandas, sklearn, serial, serial.tools.list_ports, rerun as rr, huggingface_hub, PIL, paxini_sdk, paxini_grip
from paxini_grip import worker_mode, worker_lifecycle, rerun_ui, blind_classifier, hf_sync, cli
import os; assert os.path.realpath(sys.prefix).startswith(os.path.realpath('$APP')), sys.prefix
rr.init('paxini_selfcheck', spawn=False); rr.save('$T/smoke.rrd')
rr.log('fz', rr.Scalars([1.0])); rr.log('taxels', rr.Points3D(numpy.zeros((85,3))))
rr.disconnect() if hasattr(rr,'disconnect') else None
print('imports OK; prefix inside bundle; numpy', numpy.__version__, 'scipy', scipy.__version__, 'rerun', rr.__version__)
"
ls -l "$T/smoke.rrd" | awk '{print "rerun .rrd written:", $5, "bytes"}'
"${CLEAN[@]}" "$APP/Contents/Resources/runtime/bin/paxini-grip" --help >/dev/null && echo "console script trampoline (bin/paxini-grip --help): OK"
echo; echo "SELF-CHECK COMPLETE"
