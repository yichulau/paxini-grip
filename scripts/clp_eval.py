#!/usr/bin/env python3
"""Champion-vs-Challenger CLP Evaluator, Mechanical Baseline & Active Learning CLI (Workstream B2).

Usage examples:
    # 1. Run end-to-end staging self-test (trains valid + shuffled-label inferior candidate,
    #    proves inferior candidate is REJECTED_REGRESSION, outputs Bahasa Indonesia tasks)
    python scripts/clp_eval.py --self-test-staging \
        --out-report /tmp/clp_staging_report.json \
        --out-worker-tasks /tmp/clp_worker_tasks_id.json

    # 2. Evaluate a candidate against frozen Gen 5 + train Mechanical Baseline on a prospective manifest
    python scripts/clp_eval.py \
        --manifest data/prospective/manifest.json \
        --shifts-dir data/shifts \
        --registry clp_model_registry.json \
        --candidate models/candidate_b_prime.npz \
        --train-mechanical-baseline \
        --compare-gen5 \
        --out-report reports/clp_eval_report.json \
        --out-worker-tasks reports/worker_tasks_id.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from paxini_grip.active_learning import (
    ActiveLearningConfig,
    format_active_learning_markdown,
    generate_active_learning_plan,
)
from paxini_grip.blind_classifier import _resolve_meta_path
from paxini_grip.clp_evaluator import (
    CANONICAL_6_CLASSES,
    CLPModelRegistry,
    CLPPromotionPolicyConfig,
    GEN5_DEFAULT_MODEL_PATH,
    IntegrityError,
    MechanicalFeatureBaseline,
    RegistryImmutabilityError,
    SPLIT_ROLE_DEVELOPMENT_VALIDATION,
    SPLIT_ROLE_LOCKED_FINAL_EVALUATION,
    SPLIT_ROLE_TRAINING,
    STATUS_CHAMPION,
    STATUS_REJECTED_REGRESSION,
    _atomic_write_json,
    _sha256_file,
    build_gen5_overlap_disclosure,
    compare_champion_and_challenger,
    compute_eval_set_fingerprint,
    evaluate_model_on_dev_val,
    extract_model_preprocessing_metadata,
    extract_model_thresholds,
    is_gen5_model,
    load_clp_model,
    load_prospective_manifest,
    load_verified_registry_model,
    select_eligible_dev_val_episodes,
    select_eligible_train_episodes,
    verify_collection_only_isolation,
)
from paxini_grip.worker_compatibility import (
    WorkerCompatibilityConfirmation,
    load_worker_compatibility_confirmation,
)

DEFAULT_REGISTRY_PATH = Path("clp_model_registry.json")
_STAGING_FILENAME_TOKENS: Tuple[str, ...] = ("staging", "self_test", "selftest")

# Canonical vendored Round 2 WS-D reference checkpoints (verified SHA-256 prefixes)
ROUND2_REFERENCE_MODELS: Tuple[Tuple[str, Path, str], ...] = (
    (
        "b_prime_finetune",
        Path("models/candidates/ws_d_round2/tacnet_v2_best_finetune_B_prime_finetune_f5e872b4.npz"),
        "287f06517288fb8a",
    ),
    (
        "c_prime_finetune",
        Path("models/candidates/ws_d_round2/tacnet_v2_C_prime_finetune_f5e872b4.npz"),
        "1c23502930ab2f49",
    ),
    (
        "e_prime_finetune",
        Path("models/candidates/ws_d_round2/tacnet_v2_E_prime_finetune_f5e872b4.npz"),
        "03812a6724547310",
    ),
)


def resolve_round2_reference_models(repo_root: Path = _REPO_ROOT) -> List[Tuple[str, Path, str]]:
    """Return verified ``(name, abs_path, sha256)`` tuples for vendored B'/C'/E' reference models."""
    resolved: List[Tuple[str, Path, str]] = []
    for name, rel_path, expected_prefix in ROUND2_REFERENCE_MODELS:
        cand_path = (Path(repo_root) / rel_path).resolve()
        if not cand_path.exists():
            continue
        actual_sha = _sha256_file(cand_path)
        if not actual_sha.startswith(expected_prefix):
            raise IntegrityError(
                f"Vendored Round 2 reference model {name} SHA-256 mismatch at {cand_path}: "
                f"actual={actual_sha[:16]} != expected prefix {expected_prefix}"
            )
        resolved.append((name, cand_path, actual_sha))
    return resolved


# ---------------------------------------------------------------------------
# Deterministic Synthetic Tactile Episode Generator (Staging Self-Test Only)
# ---------------------------------------------------------------------------

_CLASS_SIGNATURES: Dict[str, Dict[str, float]] = {
    "croissant|verified_fresh": {
        "peak_fz": 2.1, "rise_frac": 0.40, "hyst": 0.52, "relax": 0.30,
        "shear": 0.22, "crackle_amp": 0.24, "area": 115.0, "kpa": 48.0, "dur": 1.15,
    },
    "croissant|verified_stale": {
        "peak_fz": 4.2, "rise_frac": 0.28, "hyst": 0.16, "relax": 0.10,
        "shear": 0.10, "crackle_amp": 0.02, "area": 72.0, "kpa": 118.0, "dur": 0.95,
    },
    "soft_bun|verified_fresh": {
        "peak_fz": 1.4, "rise_frac": 0.52, "hyst": 0.20, "relax": 0.16,
        "shear": 0.12, "crackle_amp": 0.01, "area": 165.0, "kpa": 24.0, "dur": 1.35,
    },
    "soft_bun|verified_stale": {
        "peak_fz": 3.5, "rise_frac": 0.33, "hyst": 0.38, "relax": 0.28,
        "shear": 0.16, "crackle_amp": 0.01, "area": 92.0, "kpa": 88.0, "dur": 1.05,
    },
    "white_sandwich_bread|verified_fresh": {
        "peak_fz": 1.1, "rise_frac": 0.56, "hyst": 0.12, "relax": 0.08,
        "shear": 0.08, "crackle_amp": 0.005, "area": 185.0, "kpa": 18.0, "dur": 1.45,
    },
    "white_sandwich_bread|verified_stale": {
        "peak_fz": 3.0, "rise_frac": 0.36, "hyst": 0.45, "relax": 0.36,
        "shear": 0.26, "crackle_amp": 0.03, "area": 85.0, "kpa": 76.0, "dur": 1.00,
    },
}

_NEGATIVE_SIGNATURES: Dict[str, Dict[str, float]] = {
    "negative|table": {
        "peak_fz": 16.0, "rise_frac": 0.12, "hyst": 0.02, "relax": 0.01,
        "shear": 0.03, "crackle_amp": 0.0, "area": 18.0, "kpa": 420.0, "dur": 0.65,
    },
    "negative|sponge": {
        "peak_fz": 0.55, "rise_frac": 0.62, "hyst": 0.65, "relax": 0.55,
        "shear": 0.42, "crackle_amp": 0.0, "area": 210.0, "kpa": 8.0, "dur": 1.60,
    },
    "negative|fabric": {
        "peak_fz": 13.5, "rise_frac": 0.18, "hyst": 0.05, "relax": 0.03,
        "shear": 0.58, "crackle_amp": 0.0, "area": 24.0, "kpa": 340.0, "dur": 0.72,
    },
}


def _synthesize_tactile_episode_arrays(
    sig: Mapping[str, float],
    *,
    rng: np.random.Generator,
    n_fingers: int = 4,
    fs_hz: float = 91.0,
) -> Dict[str, np.ndarray]:
    dur = float(np.clip(sig["dur"] * rng.normal(1.0, 0.06), 0.45, 2.2))
    n_frames = max(36, int(round(dur * fs_hz)))
    ts = np.arange(n_frames, dtype=np.float64) / fs_hz

    peak_fz = float(max(0.25, sig["peak_fz"] * rng.normal(1.0, 0.07)))
    rise_frac = float(np.clip(sig["rise_frac"] * rng.normal(1.0, 0.05), 0.12, 0.75))
    t_pk = max(6, min(n_frames - 8, int(round(n_frames * rise_frac))))

    # Build asymmetric loading/unloading normal force envelope
    load_x = np.linspace(0.0, 1.0, t_pk)
    load_env = np.sin(0.5 * np.pi * load_x)
    # Add loading-phase crust crackle micro-fracture drops strictly on 0..t_pk
    crackle_amp = float(sig["crackle_amp"])
    if crackle_amp > 0.02 and t_pk > 12:
        for drop_pos in (int(t_pk * 0.35), int(t_pk * 0.58), int(t_pk * 0.78)):
            if 2 <= drop_pos < t_pk - 2:
                load_env[drop_pos : drop_pos + 2] -= crackle_amp * rng.uniform(0.7, 1.3)
    load_env = np.clip(load_env, 0.0, 1.15)

    unload_len = n_frames - t_pk
    unload_x = np.linspace(0.0, 1.0, unload_len)
    # Hysteresis + stress-relaxation decay shapes unloading curve
    hyst = float(np.clip(sig["hyst"] * rng.normal(1.0, 0.08), 0.01, 0.85))
    relax = float(np.clip(sig["relax"] * rng.normal(1.0, 0.08), 0.01, 0.85))
    power = 1.0 + 2.2 * hyst + 1.4 * relax
    unload_env = np.clip((1.0 - unload_x) ** power, 0.0, 1.0)
    env = np.concatenate([load_env, unload_env])

    wr = np.zeros((n_frames, n_fingers, 3), dtype=np.float32)
    tax = np.zeros((n_frames, n_fingers, 85, 3), dtype=np.int16)
    met = np.zeros((n_frames, n_fingers, 3), dtype=np.float32)

    shear_mu = float(max(0.01, sig["shear"] * rng.normal(1.0, 0.10)))
    area_pk = float(max(8.0, sig["area"] * rng.normal(1.0, 0.08)))
    kpa_pk = float(max(4.0, sig["kpa"] * rng.normal(1.0, 0.08)))

    for fi in range(n_fingers):
        f_scale = float(rng.uniform(0.85, 1.15))
        fz_t = np.clip(peak_fz * f_scale * env + rng.normal(0.0, 0.015 * peak_fz, size=n_frames), 0.0, None)
        fx_t = fz_t * shear_mu * float(rng.uniform(0.6, 1.1))
        fy_t = fz_t * shear_mu * float(rng.uniform(-0.6, 0.6))
        wr[:, fi, 0] = fx_t.astype(np.float32)
        wr[:, fi, 1] = fy_t.astype(np.float32)
        wr[:, fi, 2] = fz_t.astype(np.float32)

        met[:, fi, 0] = (area_pk * np.clip(env, 0.0, 1.0)).astype(np.float32)
        met[:, fi, 1] = (kpa_pk * np.clip(env, 0.0, 1.0)).astype(np.float32)
        met[:, fi, 2] = np.hypot(fx_t, fy_t).astype(np.float32)

        n_act_tax = max(6, min(85, int(round(area_pk / 2.6))))
        lsb_scale = max(2.0, peak_fz * 8.0)
        tax[:, fi, :n_act_tax, 2] = np.clip(
            np.rint(lsb_scale * env[:, None] * rng.uniform(0.6, 1.2, size=(1, n_act_tax))),
            0,
            4095,
        ).astype(np.int16)
        tax[:, fi, :n_act_tax, 0] = np.clip(
            np.rint(tax[:, fi, :n_act_tax, 2] * shear_mu * 0.5),
            -2048,
            2047,
        ).astype(np.int16)

    return {
        "timestamps_s": ts,
        "tactile_taxels": tax,
        "resultant_wrench": wr,
        "contact_metrics": met,
    }


def build_staging_prospective_manifest(
    root_dir: Path,
    *,
    seed: int = 2027,
) -> Path:
    """Create a realistic prospective staging manifest on disk with TRAIN, DEV_VAL, and LOCKED_FINAL_EVAL."""
    rng = np.random.default_rng(seed)
    ep_dir = root_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    ep_counter = 0

    def _write_ep(
        sig: Mapping[str, float],
        *,
        label: str,
        split_role: str,
        specimen_id: str,
        bakery_id: str,
        operator_id: str,
        batch_id: str,
        glove_id: str,
        n_fingers: int,
        finger_names: Sequence[str],
        is_negative: bool = False,
        derived_view: str = "",
        source_provenance: str = "synthetic_fixture",
    ) -> None:
        nonlocal ep_counter
        ep_counter += 1
        ep_id = f"stg_ep_{ep_counter:04d}"
        arrs = _synthesize_tactile_episode_arrays(sig, rng=rng, n_fingers=n_fingers)
        npz_path = ep_dir / f"{ep_id}.npz"
        np.savez_compressed(npz_path, **arrs)
        rec: Dict[str, Any] = {
            "episode_id": ep_id,
            "npz_path": f"episodes/{ep_id}.npz",
            "split_role": split_role,
            "physical_specimen_id": specimen_id,
            "label": label,
            "is_negative_control": bool(is_negative),
            "is_bread": not bool(is_negative),
            "bakery_id": bakery_id,
            "operator_id": operator_id,
            "production_batch_id": batch_id,
            "glove_id": glove_id,
            "finger_count": n_fingers,
            "finger_names": list(finger_names),
            "source_provenance": source_provenance,
            "qc_status": "GOLD",
        }
        if is_negative:
            rec["negative_label"] = label
        if derived_view:
            rec["derived_view"] = derived_view
        records.append(rec)

    # 1. TRAINING split (6 bread classes x 6 specimens x 2 pinches = 72 episodes)
    for cls_name in CANONICAL_6_CLASSES:
        sig = _CLASS_SIGNATURES[cls_name]
        for s_idx in range(6):
            bakery = "toko_a" if cls_name != "soft_bun|verified_fresh" else "toko_a"
            if s_idx >= 3 and cls_name not in ("soft_bun|verified_fresh", "croissant|verified_stale"):
                bakery = "toko_b"
            op = "op_train_1" if s_idx % 2 == 0 else "op_train_2"
            batch = f"BATCH_TR_{s_idx // 2}"
            sid = f"{bakery}-BKG{s_idx:02d}-L01-P01_{cls_name}"
            for _pinch in range(2):
                _write_ep(
                    sig,
                    label=cls_name,
                    split_role=SPLIT_ROLE_TRAINING,
                    specimen_id=sid,
                    bakery_id=bakery,
                    operator_id=op,
                    batch_id=batch,
                    glove_id="glove_4f_01",
                    n_fingers=4,
                    finger_names=("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"),
                )

    # 2. DEVELOPMENT_VALIDATION split (6 bread classes x 4 specimens x 2 pinches = 48 bread episodes)
    # Includes native_4f, native_2f, derived_index_middle, unseen_bakery, unseen_operator, unseen_batch
    for cls_idx, cls_name in enumerate(CANONICAL_6_CLASSES):
        sig = _CLASS_SIGNATURES[cls_name]
        for s_idx in range(4):
            bakery = "toko_unseen_c" if s_idx == 3 else ("toko_a" if s_idx % 2 == 0 else "toko_b")
            op = "op_unseen_3" if s_idx >= 2 else "op_train_1"
            batch = "BATCH_DEV_NEW" if s_idx >= 2 else "BATCH_TR_0"
            sid = f"dev_{bakery}-BKG{s_idx:02d}-L01-P01_{cls_name}"
            for p_idx in range(2):
                if s_idx == 1:
                    n_f, fnames, glove, dview, prov = (
                        2, ("Index-Tip", "Middle-Tip"), "glove_2f_01", "", "original_physical"
                    )
                elif s_idx == 2 and p_idx == 1:
                    n_f, fnames, glove, dview, prov = (
                        2, ("Index-Tip", "Middle-Tip"), "glove_4f_01", "index_middle_pair", "derived"
                    )
                else:
                    n_f, fnames, glove, dview, prov = (
                        4, ("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"), "glove_4f_01", "", "original_physical"
                    )
                _write_ep(
                    sig,
                    label=cls_name,
                    split_role=SPLIT_ROLE_DEVELOPMENT_VALIDATION,
                    specimen_id=sid,
                    bakery_id=bakery,
                    operator_id=op,
                    batch_id=batch,
                    glove_id=glove,
                    n_fingers=n_f,
                    finger_names=fnames,
                    derived_view=dview,
                    source_provenance=prov,
                )

    # 3. DEVELOPMENT_VALIDATION real negative controls (3 categories x 4 = 12 episodes)
    for neg_lbl, nsig in _NEGATIVE_SIGNATURES.items():
        for i in range(4):
            _write_ep(
                nsig,
                label=neg_lbl,
                split_role=SPLIT_ROLE_DEVELOPMENT_VALIDATION,
                specimen_id=f"NEG-{neg_lbl.split('|')[1]}-dev-{i+1:04d}",
                bakery_id="",
                operator_id="op_train_1",
                batch_id="NEG_BATCH",
                glove_id="glove_4f_01",
                n_fingers=4,
                finger_names=("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"),
                is_negative=True,
            )

    # 4. LOCKED_FINAL_EVALUATION & untouched_final_holdout episodes (MUST BE EXCLUDED!)
    for idx, cls_name in enumerate(CANONICAL_6_CLASSES):
        sig = _CLASS_SIGNATURES[cls_name]
        _write_ep(
            sig,
            label=cls_name,
            split_role=SPLIT_ROLE_LOCKED_FINAL_EVALUATION,
            specimen_id=f"locked_spec_{idx:03d}",
            bakery_id="toko_locked",
            operator_id="op_locked",
            batch_id="BATCH_LOCKED",
            glove_id="glove_4f_01",
            n_fingers=4,
            finger_names=("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"),
        )
    _write_ep(
        _CLASS_SIGNATURES["croissant|verified_fresh"],
        label="croissant|verified_fresh",
        split_role="untouched_final_holdout",
        specimen_id="untouched_hist_001",
        bakery_id="toko_hist",
        operator_id="op_hist",
        batch_id="BATCH_HIST",
        glove_id="glove_4f_01",
        n_fingers=4,
        finger_names=("Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"),
    )

    manifest_path = root_dir / "staging_prospective_manifest.json"
    _atomic_write_json(
        manifest_path,
        {
            "schema": "paxini_prospective_manifest_v1",
            "is_staging": True,
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "notes": "Staging self-test manifest with TRAINING, DEVELOPMENT_VALIDATION, and LOCKED_FINAL_EVALUATION.",
            "episodes": records,
        },
    )
    return manifest_path


def _write_worker_tasks_output(plan: Mapping[str, Any], out_path: Path) -> None:
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.suffix.lower() == ".md":
        out_p.write_text(format_active_learning_markdown(plan), encoding="utf-8")
    else:
        _atomic_write_json(out_p, plan)
        md_p = out_p.with_suffix(".md")
        md_p.write_text(format_active_learning_markdown(plan), encoding="utf-8")


def _validate_staging_registry_path(registry_path: Path) -> Path:
    """Refuse to let --self-test-staging write into a real/non-staging registry path."""
    p = Path(registry_path)
    resolved = p.resolve()
    forbidden_defaults = {
        (_REPO_ROOT / DEFAULT_REGISTRY_PATH).resolve(),
        DEFAULT_REGISTRY_PATH.resolve(),
    }
    if resolved in forbidden_defaults:
        raise RegistryImmutabilityError(
            f"--self-test-staging refused to write into production/default registry path: {p}"
        )
    fname = resolved.name.lower()
    if not any(tok in fname for tok in _STAGING_FILENAME_TOKENS):
        raise RegistryImmutabilityError(
            f"--self-test-staging refused to write into non-staging registry path {p!r}: "
            f"filename must explicitly include one of {_STAGING_FILENAME_TOKENS}."
        )
    if resolved.exists():
        try:
            existing = json.loads(resolved.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RegistryImmutabilityError(
                f"--self-test-staging refused to touch unreadable existing registry {p}: {exc}"
            ) from exc
        entries = existing.get("entries") if isinstance(existing, dict) else None
        if isinstance(entries, list):
            for entry in entries:
                if not isinstance(entry, Mapping):
                    continue
                mid = str(entry.get("model_id") or "").lower()
                fam = str(entry.get("model_family") or "").lower()
                if fam == "gen5_frozen" or (mid and not mid.startswith("staging_")):
                    raise RegistryImmutabilityError(
                        f"--self-test-staging refused to write into existing registry {p} "
                        f"containing non-staging entry {entry.get('entry_id')} ({entry.get('model_id')})."
                    )
    return resolved


def _verify_non_empty_registry_chain(registry: CLPModelRegistry) -> None:
    """Verify append-only cryptographic chain before loading or mutating a non-empty registry."""
    if not registry.registry_path.exists():
        return
    reg_state = registry.load()
    has_state = bool(
        reg_state.get("entries")
        or reg_state.get("current_champion_entry_id")
        or reg_state.get("current_champion_model_id")
        or reg_state.get("promotion_events")
        or "registry_state_sha256" in reg_state
    )
    if has_state and not registry.verify_append_only_chain():
        raise IntegrityError(
            f"Registry append-only chain verification failed for {registry.registry_path}: "
            "refusing to load or mutate a tampered or corrupted registry."
        )


def _assert_mechanical_out_not_champion_weights(
    mechanical_out: Path,
    registry: CLPModelRegistry,
    *,
    gen5_path: Optional[Path] = None,
) -> None:
    """Refuse to overwrite an existing champion's (or frozen Gen 5's) weights/metadata path."""
    target_w = Path(mechanical_out).resolve()
    target_m = _resolve_meta_path(mechanical_out).resolve()

    if gen5_path is not None:
        g5_w = Path(gen5_path).resolve()
        g5_m = _resolve_meta_path(gen5_path).resolve()
        if target_w in (g5_w, g5_m) or target_m in (g5_w, g5_m):
            raise IntegrityError(
                f"Refused --mechanical-out={mechanical_out}: would overwrite frozen Gen 5 weights at {gen5_path}."
            )

    reg_data = registry.load()
    protected_entries: List[Mapping[str, Any]] = []
    cur_champ = registry.current_champion()
    if cur_champ is not None:
        protected_entries.append(cur_champ)
    for entry in reg_data.get("entries", []):
        if isinstance(entry, Mapping) and entry.get("promotion_status") == STATUS_CHAMPION:
            protected_entries.append(entry)

    for entry in protected_entries:
        raw_w = entry.get("weights_path")
        raw_m = entry.get("meta_path")
        protected_paths: List[Path] = []
        if raw_w:
            pw = Path(str(raw_w)).resolve()
            protected_paths.append(pw)
            protected_paths.append(_resolve_meta_path(pw).resolve())
        if raw_m:
            protected_paths.append(Path(str(raw_m)).resolve())
        if target_w in protected_paths or target_m in protected_paths:
            raise IntegrityError(
                f"Refused --mechanical-out={mechanical_out}: would overwrite existing champion "
                f"weights/metadata owned by {entry.get('entry_id')} ({entry.get('model_id')})."
            )


def run_self_test_staging(
    *,
    registry_path: Optional[Path] = None,
    out_report: Optional[Path] = None,
    out_worker_tasks: Optional[Path] = None,
    gen5_path: Path = GEN5_DEFAULT_MODEL_PATH,
    compare_gen5: bool = False,
) -> Dict[str, Any]:
    """Run full end-to-end staging self-test proving inferior candidate rejection & Bahasa Indonesia tasks."""
    validated_reg_p: Optional[Path] = None
    if registry_path is not None:
        validated_reg_p = _validate_staging_registry_path(Path(registry_path))

    with tempfile.TemporaryDirectory(prefix="paxini_clp_staging_") as td:
        td_p = Path(td)
        manifest_path = build_staging_prospective_manifest(td_p / "staging_data")
        loaded = load_prospective_manifest(manifest_path)
        all_eps = loaded["episodes"]
        forb_hashes = loaded.get("forbidden_holdout_sha256s")

        train_bread, train_neg, train_audit = select_eligible_train_episodes(
            all_eps,
            forbidden_sha256s=forb_hashes,
            allow_staging_synthetic_fixture=True,
        )
        dev_bread, dev_neg, dev_audit = select_eligible_dev_val_episodes(
            all_eps, forbidden_sha256s=forb_hashes
        )

        assert dev_audit["excluded_locked_holdout"] >= 7, "Locked holdout episodes must be excluded!"

        train_bakeries = {str(r.get("bakery_id") or "") for r in train_bread if r.get("bakery_id")}
        train_ops = {str(r.get("operator_id") or "") for r in train_bread if r.get("operator_id")}
        train_batches = {str(r.get("production_batch_id") or "") for r in train_bread if r.get("production_batch_id")}

        # 1. Train valid MechanicalFeatureBaseline (staging champion)
        valid_model = MechanicalFeatureBaseline.fit_from_episodes(
            train_bread,
            class_names=CANONICAL_6_CLASSES,
            l2_reg=1.0,
        )
        valid_path = td_p / "staging_valid_champion.npz"
        valid_model.save(valid_path)

        # 2. Train deliberately inferior (shuffled-label) candidate
        rng = np.random.default_rng(999)
        shuffled_labels = [str(r["label"]) for r in train_bread]
        rng.shuffle(shuffled_labels)
        shuffled_eps = [
            {**r, "label": new_lbl} for r, new_lbl in zip(train_bread, shuffled_labels)
        ]
        inferior_model = MechanicalFeatureBaseline.fit_from_episodes(
            shuffled_eps,
            class_names=CANONICAL_6_CLASSES,
            l2_reg=50.0,
        )
        inferior_path = td_p / "staging_inferior_shuffled.npz"
        inferior_model.save(inferior_path)

        # 3. Immutable registry + Champion-vs-Challenger comparison
        reg_p = validated_reg_p if validated_reg_p is not None else (td_p / "clp_staging_registry.json")
        registry = CLPModelRegistry(reg_p)
        _verify_non_empty_registry_chain(registry)
        comparison = compare_champion_and_challenger(
            champion_model=valid_model,
            champion_id="staging_mech_champion_v1",
            champion_family="mechanical_baseline",
            champion_weights_path=valid_path,
            challenger_model=inferior_model,
            challenger_id="staging_inferior_shuffled_v1",
            challenger_family="shuffled_inferior_candidate",
            challenger_weights_path=inferior_path,
            eval_bread_episodes=dev_bread,
            negative_episodes=dev_neg,
            registry=registry,
            manifest_path=manifest_path,
            train_bakeries=train_bakeries,
            train_operators=train_ops,
            train_batches=train_batches,
            n_bootstrap=300,
            seed=42,
        )

        # Verify inferior candidate is REJECTED and champion is intact
        gate = comparison["promotion_gate"]
        if gate["promotion_status"] != STATUS_REJECTED_REGRESSION or not gate["rejected"]:
            raise AssertionError(
                f"Self-test FAILED: inferior shuffled candidate was NOT rejected ({gate})"
            )
        cur_champ = registry.current_champion()
        if cur_champ is None or cur_champ["model_id"] != "staging_mech_champion_v1":
            raise AssertionError("Self-test FAILED: champion was overwritten!")
        if not registry.verify_append_only_chain():
            raise AssertionError("Self-test FAILED: registry append-only hash chain invalid!")

        # Optional frozen Gen 5 evaluation on the exact same dev-val set
        gen5_report = None
        if compare_gen5 or Path(gen5_path).exists():
            if Path(gen5_path).exists():
                g5_model = load_clp_model(gen5_path)
                gen5_report = evaluate_model_on_dev_val(
                    g5_model,
                    dev_bread,
                    negative_episodes=dev_neg,
                    model_id="gen5_frozen_bakery_tacnet_v2",
                    model_family="gen5_frozen",
                    weights_path=gen5_path,
                    weights_sha256=_sha256_file(Path(gen5_path)),
                    train_bakeries=train_bakeries,
                    train_operators=train_ops,
                    train_batches=train_batches,
                    n_bootstrap=300,
                    seed=42,
                )

        # 4. Generate Bahasa Indonesia active learning plan (strictly dev-val only!)
        non_holdout_records = [*train_bread, *train_neg, *dev_bread, *dev_neg]
        al_plan = generate_active_learning_plan(
            comparison["champion"],
            dataset_records=non_holdout_records,
            config=ActiveLearningConfig(),
        )

        final_report: Dict[str, Any] = {
            "mode": "self_test_staging",
            "self_test_passed": True,
            "split_role": SPLIT_ROLE_DEVELOPMENT_VALIDATION,
            "holdout_leakage_checked": True,
            "train_audit": train_audit,
            "dev_val_audit": dev_audit,
            "champion_vs_inferior_comparison": comparison,
            "gen5_reference_eval": gen5_report,
            "gen5_pretraining_overlap_disclosure": (
                gen5_report["gen5_pretraining_overlap_disclosure"]
                if gen5_report is not None
                else build_gen5_overlap_disclosure(model_path=gen5_path)
            ),
            "collection_only_isolation": verify_collection_only_isolation(),
            "active_learning_summary": {
                "n_instructions_id": len(al_plan["bahasa_indonesia_instructions"]),
                "sample_instructions_id": al_plan["bahasa_indonesia_instructions"][:4],
                "balanced_programme_satisfied": al_plan["balance_audit"]["balanced_programme_satisfied"],
            },
        }

        if out_report is not None:
            _atomic_write_json(Path(out_report), final_report)
        if out_worker_tasks is not None:
            _write_worker_tasks_output(al_plan, Path(out_worker_tasks))

        return {"report": final_report, "worker_tasks": al_plan}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Paxini-Grip Workstream B2: Champion-vs-Challenger Evaluator, Mechanical Baseline & Active Learning CLI.",
    )
    ap.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to prospective manifest JSON (only DEVELOPMENT_VALIDATION is evaluated; LOCKED_FINAL_EVALUATION is excluded).",
    )
    ap.add_argument(
        "--shifts-dir",
        action="append",
        default=[],
        help="Optional shift directory containing episode NPZ files (repeatable).",
    )
    ap.add_argument(
        "--registry",
        type=Path,
        default=None,
        help="Path to append-only Champion/Challenger model registry JSON (default: clp_model_registry.json).",
    )
    ap.add_argument(
        "--candidate",
        type=Path,
        default=None,
        help="Optional candidate model .npz path (TacNetV2, TacNet91Hz, or MechanicalFeatureBaseline).",
    )
    ap.add_argument(
        "--candidate-name",
        type=str,
        default="",
        help="Optional model ID/name for the candidate model.",
    )
    ap.add_argument(
        "--train-mechanical-baseline",
        action="store_true",
        help="Train the lightweight NumPy/SciPy MechanicalFeatureBaseline on eligible TRAINING episodes and evaluate it.",
    )
    ap.add_argument(
        "--mechanical-out",
        type=Path,
        default=Path("models/mechanical_baseline.npz"),
        help="Output .npz path when --train-mechanical-baseline is enabled.",
    )
    ap.add_argument(
        "--compare-gen5",
        action="store_true",
        help="Evaluate frozen Gen 5 (models/bakery_tacnet_v2.npz) with mandatory 358/475 historical overlap disclosure.",
    )
    ap.add_argument(
        "--compare-round2-refs",
        action="store_true",
        help="Evaluate vendored WS-D Round 2 reference models B', C', E' on the identical DEVELOPMENT_VALIDATION split.",
    )
    ap.add_argument(
        "--reference-model",
        action="append",
        default=[],
        help="Additional reference model to evaluate as NAME=PATH on the identical DEVELOPMENT_VALIDATION split (repeatable).",
    )
    ap.add_argument(
        "--gen5-path",
        type=Path,
        default=GEN5_DEFAULT_MODEL_PATH,
        help="Path to frozen Gen 5 weights (default: models/bakery_tacnet_v2.npz).",
    )
    ap.add_argument(
        "--out-report",
        type=Path,
        default=None,
        help="Path to write full evaluation / comparison JSON report.",
    )
    ap.add_argument(
        "--out-worker-tasks",
        type=Path,
        default=None,
        help="Path to write Bahasa Indonesia + English active learning worker tasks (.json or .md).",
    )
    ap.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
        help="Number of bootstrap resamples for 95 percent confidence intervals (default: 1000).",
    )
    ap.add_argument(
        "--self-test-staging",
        action="store_true",
        help="Run end-to-end staging self-test (valid + shuffled inferior candidate, verifies rejection and outputs Bahasa Indonesia tasks).",
    )
    ap.add_argument(
        "--worker-compatibility-confirmation",
        type=Path,
        default=None,
        help="Optional external paxini_worker_compatibility_confirmation_v1 JSON file for prospective worker training data.",
    )
    return ap


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    worker_compatibility: Optional[WorkerCompatibilityConfirmation] = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_test_staging:
        res = run_self_test_staging(
            registry_path=args.registry,
            out_report=args.out_report,
            out_worker_tasks=args.out_worker_tasks,
            gen5_path=args.gen5_path,
            compare_gen5=bool(args.compare_gen5),
        )
        rep = res["report"]
        comp = rep["champion_vs_inferior_comparison"]
        gate = comp["promotion_gate"]
        print("[CLP SELF-TEST STAGING] PASSED")
        print(
            f"  Champion ({comp['champion']['model_id']}): "
            f"ep_6cls={comp['champion']['episode_level']['six_class_accuracy']['point']*100:.1f}% "
            f"sp_6cls={comp['champion']['specimen_level']['six_class_accuracy']['point']*100:.1f}%"
        )
        print(
            f"  Inferior ({comp['challenger']['model_id']}): "
            f"ep_6cls={comp['challenger']['episode_level']['six_class_accuracy']['point']*100:.1f}% "
            f"-> {gate['promotion_status']} (champion_replaced={gate['champion_replaced']})"
        )
        print(f"  Rejection reasons: {', '.join(gate['reasons'])}")
        print(f"  Excluded locked holdout episodes: {rep['dev_val_audit']['excluded_locked_holdout']}")
        print("  Sample Bahasa Indonesia worker instructions:")
        for line in res["worker_tasks"]["bahasa_indonesia_instructions"][:4]:
            print(f"    - {line}")
        return 0

    if args.manifest is None:
        parser.error("Provide --manifest <path> or run with --self-test-staging.")

    loaded = load_prospective_manifest(args.manifest, shifts_dirs=args.shifts_dir)
    all_eps = loaded["episodes"]
    forb_hashes = loaded.get("forbidden_holdout_sha256s")
    compat_conf = (
        worker_compatibility
        if worker_compatibility is not None
        else (
            load_worker_compatibility_confirmation(args.worker_compatibility_confirmation)
            if args.worker_compatibility_confirmation is not None
            else None
        )
    )
    is_staging_manifest = bool((loaded.get("manifest_meta") or {}).get("is_staging", False))
    train_bread, train_neg, train_audit = select_eligible_train_episodes(
        all_eps,
        forbidden_sha256s=forb_hashes,
        worker_compatibility=compat_conf,
        allow_staging_synthetic_fixture=is_staging_manifest,
    )
    dev_bread, dev_neg, dev_audit = select_eligible_dev_val_episodes(
        all_eps, forbidden_sha256s=forb_hashes
    )
    if not dev_bread:
        print("ERROR: No eligible DEVELOPMENT_VALIDATION bread episodes found in manifest.", file=sys.stderr)
        return 2

    train_bakeries = {str(r.get("bakery_id") or "") for r in train_bread if r.get("bakery_id")}
    train_ops = {str(r.get("operator_id") or "") for r in train_bread if r.get("operator_id")}
    train_batches = {str(r.get("production_batch_id") or "") for r in train_bread if r.get("production_batch_id")}
    eval_fp = compute_eval_set_fingerprint(dev_bread, dev_neg)
    registry = CLPModelRegistry(args.registry if args.registry is not None else DEFAULT_REGISTRY_PATH)
    _verify_non_empty_registry_chain(registry)

    evaluations: Dict[str, Any] = {}
    comparisons: List[Dict[str, Any]] = []
    gen5_reference_eval: Optional[Dict[str, Any]] = None
    champion_model = None
    champion_id = ""
    champion_family = ""
    champion_path: Optional[Path] = None

    # Resolve champion: ALWAYS compare against the registry's actual current champion when present.
    # Only use frozen Gen 5 as champion when Gen 5 IS the current champion or the registry is empty.
    existing_champ = registry.current_champion()
    if existing_champ is not None:
        champion_model, champion_path = load_verified_registry_model(existing_champ)
        champion_id = str(existing_champ["model_id"])
        champion_family = str(existing_champ["model_family"])
        champ_is_gen5 = is_gen5_model(
            model_path=champion_path,
            model_family=champion_family,
            model_id=champion_id,
            weights_sha256=existing_champ.get("weights_sha256"),
        )
        if args.compare_gen5:
            if not Path(args.gen5_path).exists():
                print(f"ERROR: Gen 5 checkpoint not found at {args.gen5_path}", file=sys.stderr)
                return 2
            if champ_is_gen5 and champion_path.resolve() == Path(args.gen5_path).resolve():
                g5_eval = evaluate_model_on_dev_val(
                    champion_model,
                    dev_bread,
                    negative_episodes=dev_neg,
                    model_id=champion_id,
                    model_family=champion_family,
                    weights_path=champion_path,
                    weights_sha256=_sha256_file(champion_path),
                    train_bakeries=train_bakeries,
                    train_operators=train_ops,
                    train_batches=train_batches,
                    n_bootstrap=args.n_bootstrap,
                )
                evaluations["gen5_frozen"] = g5_eval
                gen5_reference_eval = g5_eval
            else:
                # Active champion is NOT Gen 5: evaluate Gen 5 strictly as an additional reference
                # without overriding the active champion or champion gate verdict.
                g5_model = load_clp_model(args.gen5_path)
                g5_eval = evaluate_model_on_dev_val(
                    g5_model,
                    dev_bread,
                    negative_episodes=dev_neg,
                    model_id="gen5_frozen_bakery_tacnet_v2",
                    model_family="gen5_frozen",
                    weights_path=args.gen5_path,
                    weights_sha256=_sha256_file(args.gen5_path),
                    train_bakeries=train_bakeries,
                    train_operators=train_ops,
                    train_batches=train_batches,
                    n_bootstrap=args.n_bootstrap,
                )
                gen5_reference_eval = g5_eval
                evaluations["gen5_frozen_reference"] = g5_eval
    elif args.compare_gen5:
        if not Path(args.gen5_path).exists():
            print(f"ERROR: Gen 5 checkpoint not found at {args.gen5_path}", file=sys.stderr)
            return 2
        g5_model = load_clp_model(args.gen5_path)
        g5_eval = evaluate_model_on_dev_val(
            g5_model,
            dev_bread,
            negative_episodes=dev_neg,
            model_id="gen5_frozen_bakery_tacnet_v2",
            model_family="gen5_frozen",
            weights_path=args.gen5_path,
            weights_sha256=_sha256_file(args.gen5_path),
            train_bakeries=train_bakeries,
            train_operators=train_ops,
            train_batches=train_batches,
            n_bootstrap=args.n_bootstrap,
        )
        evaluations["gen5_frozen"] = g5_eval
        gen5_reference_eval = g5_eval
        registry.register_initial_champion(
            model_id="gen5_frozen_bakery_tacnet_v2",
            model_family="gen5_frozen",
            weights_path=args.gen5_path,
            dataset_manifest=str(args.manifest),
            dataset_fingerprint=eval_fp,
            preprocessing_metadata=extract_model_preprocessing_metadata(g5_model),
            thresholds=extract_model_thresholds(g5_model),
            evaluation_summary={
                "episode_6class_acc": g5_eval["episode_level"]["six_class_accuracy"]["point"],
                "specimen_6class_acc": g5_eval["specimen_level"]["six_class_accuracy"]["point"],
            },
            notes="Initial frozen Gen 5 champion (358/475 historical validation overlap disclosed).",
        )
        champion_model = g5_model
        champion_id = "gen5_frozen_bakery_tacnet_v2"
        champion_family = "gen5_frozen"
        champion_path = Path(args.gen5_path)

    # Train & evaluate MechanicalFeatureBaseline if requested
    if args.train_mechanical_baseline:
        if not train_bread:
            print("ERROR: --train-mechanical-baseline requires eligible TRAINING episodes in manifest.", file=sys.stderr)
            return 2
        _assert_mechanical_out_not_champion_weights(
            args.mechanical_out,
            registry,
            gen5_path=args.gen5_path if args.compare_gen5 else None,
        )
        mech = MechanicalFeatureBaseline.fit_from_episodes(
            train_bread,
            class_names=CANONICAL_6_CLASSES,
            l2_reg=1.0,
        )
        mech.save(args.mechanical_out)
        if champion_model is not None and champion_path is not None:
            comp_mech = compare_champion_and_challenger(
                champion_model=champion_model,
                champion_id=champion_id,
                champion_family=champion_family,
                champion_weights_path=champion_path,
                challenger_model=mech,
                challenger_id="mechanical_feature_baseline",
                challenger_family="mechanical_baseline",
                challenger_weights_path=args.mechanical_out,
                eval_bread_episodes=dev_bread,
                negative_episodes=dev_neg,
                registry=registry,
                manifest_path=args.manifest,
                train_bakeries=train_bakeries,
                train_operators=train_ops,
                train_batches=train_batches,
                n_bootstrap=args.n_bootstrap,
            )
            comparisons.append(comp_mech)
            evaluations["mechanical_baseline"] = comp_mech["challenger"]
        else:
            mech_eval = evaluate_model_on_dev_val(
                mech,
                dev_bread,
                negative_episodes=dev_neg,
                model_id="mechanical_feature_baseline",
                model_family="mechanical_baseline",
                weights_path=args.mechanical_out,
                weights_sha256=_sha256_file(args.mechanical_out),
                train_bakeries=train_bakeries,
                train_operators=train_ops,
                train_batches=train_batches,
                n_bootstrap=args.n_bootstrap,
            )
            evaluations["mechanical_baseline"] = mech_eval

    # Evaluate explicit candidate model if provided
    if args.candidate is not None:
        cand_path = Path(args.candidate)
        cand_model = load_clp_model(cand_path)
        cand_id = args.candidate_name.strip() or cand_path.stem
        cand_family = "candidate_model"
        if champion_model is not None and champion_path is not None:
            comp_cand = compare_champion_and_challenger(
                champion_model=champion_model,
                champion_id=champion_id,
                champion_family=champion_family,
                champion_weights_path=champion_path,
                challenger_model=cand_model,
                challenger_id=cand_id,
                challenger_family=cand_family,
                challenger_weights_path=cand_path,
                eval_bread_episodes=dev_bread,
                negative_episodes=dev_neg,
                registry=registry,
                manifest_path=args.manifest,
                train_bakeries=train_bakeries,
                train_operators=train_ops,
                train_batches=train_batches,
                n_bootstrap=args.n_bootstrap,
            )
            comparisons.append(comp_cand)
            evaluations[cand_id] = comp_cand["challenger"]
        else:
            cand_eval = evaluate_model_on_dev_val(
                cand_model,
                dev_bread,
                negative_episodes=dev_neg,
                model_id=cand_id,
                model_family=cand_family,
                weights_path=cand_path,
                weights_sha256=_sha256_file(cand_path),
                train_bakeries=train_bakeries,
                train_operators=train_ops,
                train_batches=train_batches,
                n_bootstrap=args.n_bootstrap,
            )
            evaluations[cand_id] = cand_eval

    # Evaluate reference models (B'/C'/E' Round 2 and/or explicit --reference-model NAME=PATH)
    # strictly on the identical DEVELOPMENT_VALIDATION set without altering active champion.
    ref_specs: List[Tuple[str, Path]] = []
    if getattr(args, "compare_round2_refs", False):
        for ref_name, ref_path, _ref_sha in resolve_round2_reference_models(_REPO_ROOT):
            ref_specs.append((ref_name, ref_path))
    for raw_spec in (getattr(args, "reference_model", None) or ()):
        spec_s = str(raw_spec).strip()
        if not spec_s:
            continue
        if "=" in spec_s:
            r_name, r_path = spec_s.split("=", 1)
            ref_specs.append((r_name.strip(), Path(r_path.strip())))
        else:
            rp = Path(spec_s)
            ref_specs.append((rp.stem, rp))

    for ref_name, ref_path in ref_specs:
        if not ref_path.exists():
            print(f"ERROR: Reference model {ref_name!r} not found at {ref_path}", file=sys.stderr)
            return 2
        ref_model = load_clp_model(ref_path)
        ref_eval = evaluate_model_on_dev_val(
            ref_model,
            dev_bread,
            negative_episodes=dev_neg,
            model_id=ref_name,
            model_family="ws_d_round2_reference",
            weights_path=ref_path,
            weights_sha256=_sha256_file(ref_path),
            train_bakeries=train_bakeries,
            train_operators=train_ops,
            train_batches=train_batches,
            n_bootstrap=args.n_bootstrap,
        )
        evaluations[ref_name] = ref_eval

    if not evaluations:
        print("ERROR: Specify at least one of --candidate, --train-mechanical-baseline, --compare-gen5, or --compare-round2-refs.", file=sys.stderr)
        return 2

    # Choose primary dev-val report for active learning (strictly DEVELOPMENT_VALIDATION only)
    primary_eval = next(iter(evaluations.values()))
    non_holdout_records = [*train_bread, *train_neg, *dev_bread, *dev_neg]
    al_plan = generate_active_learning_plan(
        primary_eval,
        dataset_records=non_holdout_records,
        config=ActiveLearningConfig(),
    )

    out_payload: Dict[str, Any] = {
        "schema": "paxini_clp_cli_report_v1",
        "manifest_path": str(args.manifest),
        "manifest_sha256": loaded["manifest_sha256"],
        "split_role": SPLIT_ROLE_DEVELOPMENT_VALIDATION,
        "holdout_leakage_checked": True,
        "eval_set_fingerprint": eval_fp,
        "active_champion": (
            {
                "model_id": champion_id,
                "model_family": champion_family,
                "weights_path": str(champion_path),
            }
            if champion_path is not None
            else None
        ),
        "train_audit": train_audit,
        "dev_val_audit": dev_audit,
        "gen5_reference_eval": gen5_reference_eval,
        "gen5_pretraining_overlap_disclosure": (
            gen5_reference_eval["gen5_pretraining_overlap_disclosure"]
            if gen5_reference_eval is not None
            else build_gen5_overlap_disclosure(model_path=args.gen5_path)
        ),
        "evaluations": evaluations,
        "comparisons": comparisons,
        "collection_only_isolation": verify_collection_only_isolation(),
    }

    if args.out_report is not None:
        _atomic_write_json(args.out_report, out_payload)
    if args.out_worker_tasks is not None:
        _write_worker_tasks_output(al_plan, args.out_worker_tasks)

    print(f"[CLP EVAL] Completed on {len(dev_bread)} dev-val bread + {len(dev_neg)} negative episodes (fp={eval_fp[:12]}).")
    for name, ev in evaluations.items():
        print(
            f"  {name}: ep_6cls={ev['episode_level']['six_class_accuracy']['point']*100:.1f}% "
            f"sp_6cls={ev['specimen_level']['six_class_accuracy']['point']*100:.1f}% "
            f"prod3={ev['episode_level']['product_3class_accuracy']['point']*100:.1f}% "
            f"fresh2={ev['episode_level']['freshness_2class_accuracy']['point']*100:.1f}%"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
