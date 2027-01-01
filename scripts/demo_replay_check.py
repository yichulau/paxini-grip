"""Demo readiness check: drive the live challenge loop with REAL recorded episodes (no hardware).

Runs ``challenge_runner.run_paper_bag_challenge`` unmodified on a recorded-replay frame source
and checks: Gen 5 identity, Rerun stream (saved .rrd), audio cue dispatch, two-finger
(Index+Middle) inference, optional challenger side-by-side, and live-path vs offline parity.

    # committed fixtures (works on any checkout, incl. the demo MacBook):
    .venv/bin/python scripts/demo_replay_check.py --out /tmp/demo_check
    # with a challenger and real audio:
    .venv/bin/python scripts/demo_replay_check.py --out /tmp/demo_check --challenger path/to/ckpt.npz --audio
    # a dataset split (never the frozen holdout):
    .venv/bin/python scripts/demo_replay_check.py --out DIR --split independent_val \\
        --snapshot HF_SNAPSHOT_DIR --locator DATASET_MANIFEST_JSON
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from paxini_grip.blind_classifier import extract_episode_tensors  # noqa: E402
from paxini_grip.challenge_runner import SpeechAnnouncer, evaluate_bread_abstention, run_paper_bag_challenge  # noqa: E402
from paxini_grip.demo_models import GEN5_SHA256, bread_envelopes_for, load_model_spec, verdict_of  # noqa: E402
from paxini_grip.demo_replay import (  # noqa: E402
    TWO_FINGER_NAMES,
    RecordedReplayBoard,
    ReplayEpisode,
    assign_reveals_to_episodes,
    load_episode_from_zip,
    load_fixture_episodes,
    replay_frame_sources,
    select_fingers,
)

FORBIDDEN_SPLITS = {"untouched_final_holdout"}


class RecordingAnnouncer(SpeechAnnouncer):
    """Records every chime/speech cue; also plays them when ``play`` is set."""

    def __init__(self, play: bool):
        super().__init__(enabled=play)
        self.events: List[List[str]] = []

    def chime(self, cue: str) -> bool:
        self.events.append(["chime", cue])
        return super().chime(cue) if self.enabled else True

    def speak(self, text: str) -> bool:
        self.events.append(["speak", text])
        return super().speak(text) if self.enabled else True


def load_split_episodes(manifest: Path, split: str, snapshot: Path, locator_path: Path, limit: Optional[int]) -> List[ReplayEpisode]:
    if split in FORBIDDEN_SPLITS:
        raise SystemExit(f"refusing to load {split}: frozen holdout is never loaded or evaluated")
    rows = json.loads(manifest.read_text(encoding="utf-8"))["splits"][split]
    locators: Dict[str, dict] = {
        e["raw_tactile_sha256"]: e for e in json.loads(locator_path.read_text(encoding="utf-8"))["episodes"]
    }
    out = []
    for r in rows[: limit or None]:
        loc = locators.get(r["raw_tactile_sha256"])
        if loc is None or loc.get("split") in FORBIDDEN_SPLITS:
            raise SystemExit(f"no archive locator for {r['episode_id']}")
        ep = load_episode_from_zip(
            snapshot / loc["hf_archive_rel_path"],
            loc["npz_rel_path"],
            episode_id=r["episode_id"],
            truth=r["joint_class"],
            finger_names=r["finger_names"],
        )
        ep.gen5_overlap = bool(loc.get("gen5_train_overlap"))
        out.append(ep)
    return out


def offline_verdicts(model, eps: List[ReplayEpisode], class_ood_caps: bool) -> List[dict]:
    envs = bread_envelopes_for(model, class_ood_caps=class_ood_caps)
    out = []
    for ep in eps:
        t = extract_episode_tensors(ep.timestamps_s, ep.taxels, ep.wrench, None, finger_names=ep.finger_names)
        pred = model.backbone.predict(t)
        abst = evaluate_bread_abstention(pred, envelopes=envs)
        out.append({"episode_id": ep.episode_id, "top": pred.predicted_class, "verdict": verdict_of(pred, abst)})
    return out


def rerun_check(rrd: Path, expect_compare: bool) -> dict:
    info: Dict[str, object] = {"rrd": str(rrd), "bytes": rrd.stat().st_size if rrd.exists() else 0}
    venv_exe = Path(sys.executable).parent / "rerun"
    exe = str(venv_exe) if venv_exe.exists() else shutil.which("rerun")
    expected = ["challenge/reveal", "challenge/probabilities/bars", "challenge/signals/fz"]
    if expect_compare:
        expected += ["challenge/compare/card", "challenge/compare/challenger"]
    info["expected_entities"] = expected
    if exe and rrd.exists():
        proc = subprocess.run([exe, "rrd", "print", str(rrd)], capture_output=True, text=True, timeout=120)
        info["missing_entities"] = [e for e in expected if e not in proc.stdout]
        info["ok"] = info["bytes"] > 0 and proc.returncode == 0 and not info["missing_entities"]
    else:
        info["note"] = "rerun CLI not found; checked file size only"
        info["ok"] = info["bytes"] > 0
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="private output folder (report, telemetry, .rrd)")
    ap.add_argument("--model", default="gen5")
    ap.add_argument("--challenger", default=None)
    ap.add_argument("--fingers", choices=["2f", "4f"], default="2f", help="2f = Index+Middle only (the demo glove)")
    ap.add_argument("--fixtures", type=Path, default=REPO_ROOT / "tests/fixtures/recorded_tactile")
    ap.add_argument("--split", default=None, help="manifest split to replay instead of the fixtures")
    ap.add_argument("--manifest", type=Path, default=REPO_ROOT / "reports/ws_b/manifests/partition_6class_conservative_f5e872b4.json")
    ap.add_argument("--snapshot", type=Path, default=None, help="local HF dataset snapshot directory")
    ap.add_argument("--locator", type=Path, default=None,
                    help="dataset manifest JSON with per-episode hf_archive_rel_path / npz_rel_path / gen5_train_overlap")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-rerun", action="store_true", help="skip Rerun logging (fast, for large splits)")
    ap.add_argument("--audio", action="store_true", help="actually play the chimes / speech")
    ap.add_argument("--no-class-ood-caps", action="store_true", help="physics-only NOT_BREAD limits (see `paxini-grip demo --help`)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)

    if a.split:
        if a.snapshot is None or a.locator is None:
            raise SystemExit("--split needs --snapshot and --locator")
        eps = load_split_episodes(a.manifest, a.split, a.snapshot, a.locator, a.limit)
    else:
        eps = load_fixture_episodes(a.fixtures)[: a.limit or None]
    if a.fingers == "2f":
        eps = [select_fingers(e, TWO_FINGER_NAMES) for e in eps]

    gen5 = load_model_spec("gen5")
    primary = load_model_spec(a.model)
    board = RecordedReplayBoard(eps)
    telem = a.out / "telemetry.jsonl"
    telem.unlink(missing_ok=True)
    rrd = a.out / "replay.rrd"
    rrd.unlink(missing_ok=True)
    announcer = RecordingAnnouncer(play=a.audio)
    t0 = time.time()
    rc = run_paper_bag_challenge(
        model_path=primary.path,
        online_state_path=a.out / "unused_online_state.npz",
        live_dataset_dir=a.out / "unused_live_dataset",
        no_viewer=a.no_rerun,
        rrd_out=None if a.no_rerun else rrd,
        frozen_eval=True,
        mode="eval",
        telemetry_log_path=telem,
        frame_sources=replay_frame_sources(board),
        clock=board.clock,
        challenger_path=a.challenger,
        announcer=announcer,
        class_ood_caps=not a.no_class_ood_caps,
    )
    if a.audio:
        time.sleep(3.0)
    elapsed = time.time() - t0
    rows = [json.loads(line) for line in telem.read_text(encoding="utf-8").splitlines()] if telem.exists() else []
    reveals = assign_reveals_to_episodes(rows, board.windows, 0.0)
    offline = {o["episode_id"]: o for o in offline_verdicts(primary, eps, not a.no_class_ood_caps)}

    overlap = {e.episode_id: e.gen5_overlap for e in eps}
    per_ep = []
    for r in reveals:
        off = offline.get(r["episode_id"], {})
        row = {
            "episode_id": r["episode_id"],
            "truth": r["truth"],
            "live_decision": r["decision"],
            "live_top": r["top_candidate"],
            "live_conf_pct": r["confidence_pct"],
            "offline_top": off.get("top"),
            "offline_verdict": off.get("verdict"),
            "gen5_overlap": overlap.get(r["episode_id"]),
        }
        if "compare" in r:
            row["challenger_decision"] = r["compare"]["challenger_verdict"]
            row["challenger_top"] = r["compare"]["challenger_top"]
        per_ep.append(row)

    def acc(rows_, key):
        return round(sum(x[key] == x["truth"] for x in rows_) / len(rows_), 4) if rows_ else None

    nonov = [x for x in per_ep if x["gen5_overlap"] is False]
    revealed = {x["episode_id"] for x in per_ep}
    coverage = len(revealed) / max(1, len(eps))
    report = {
        "gen5_sha256_ok": gen5.sha256 == GEN5_SHA256,
        "primary": {"label": primary.label, "sha256": primary.sha256, "kind": primary.kind},
        "challenger": a.challenger,
        "fingers": list(eps[0].finger_names),
        "episodes_replayed": len(eps),
        "reveals": len(reveals),
        "one_reveal_per_episode": sorted(x["episode_id"] for x in per_ep) == sorted(e.episode_id for e in eps),
        "reveal_coverage": round(coverage, 4),
        "episodes_without_reveal": sorted(e.episode_id for e in eps if e.episode_id not in revealed),
        "class_ood_caps": not a.no_class_ood_caps,
        "elapsed_s": round(elapsed, 2),
        "runner_rc": rc,
        "live_top1_acc": acc(per_ep, "live_top"),
        "live_verdict_acc": acc(per_ep, "live_decision"),
        "live_abstain_rate": round(sum(x["live_decision"] in ("not_bread", "uncertain", "unknown") for x in per_ep) / max(1, len(per_ep)), 4),
        "live_decision_counts": dict(Counter(x["live_decision"] for x in per_ep)),
        "offline_top1_acc": acc(per_ep, "offline_top"),
        "live_vs_offline_top1_agreement": round(sum(x["live_top"] == x["offline_top"] for x in per_ep) / max(1, len(per_ep)), 4),
        "non_overlap_n": len(nonov),
        "non_overlap_live_top1_acc": acc(nonov, "live_top"),
        "challenger_verdict_acc": acc(per_ep, "challenger_decision") if a.challenger else None,
        "challenger_top1_acc": acc(per_ep, "challenger_top") if a.challenger else None,
        "audio_events": len(announcer.events),
        "audio_cues": dict(Counter(e[1] if e[0] == "chime" else "speech" for e in announcer.events)),
        "audio_sample": announcer.events[:6],
        "rerun": None if a.no_rerun else rerun_check(rrd, expect_compare=bool(a.challenger)),
        "per_episode": per_ep,
    }
    (a.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    brief = {k: v for k, v in report.items() if k not in ("per_episode", "audio_sample")}
    print(json.dumps(brief, indent=2))
    ok = (
        report["gen5_sha256_ok"]
        and coverage >= 0.95
        and report["audio_events"] > 0
        and (a.no_rerun or report["rerun"]["ok"])
    )
    print("DEMO REPLAY CHECK:", "PASS" if ok else "FAIL", f"-> {a.out / 'report.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
