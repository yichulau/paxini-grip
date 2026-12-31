"""Mandatory Fail-Closed Training Protection Guard (WS-D P1-2).

Enforces BOTH:
  1. The verified WS-B 6-class split manifest
     (``partition_6class_conservative_f5e872b4.json``, SHA-256
     ``2570726190c51a5368a59fa7554a19eac85cf35b0d4ddf42c1e68700baddc282``):
       - Hard lockout of all 440 ``untouched_final_holdout`` episodes
       - Hard exclusion of ``independent_val`` (475), ``embargo_buffer`` (70),
         ``quarantined_dec28_disputed`` (228), and ``quarantined_3f_hardware_confound`` (136)
       - Only episodes whose OWN verified computed ``raw_tactile_sha256`` is in the
         historical ``train`` bucket (890) — with NO claimed-vs-computed hash mismatch —
         are eligible. Parent/lineage claims may ONLY add restrictions, never grant eligibility.
  2. The canonical ``prospective_reservation_rule.json`` (plus any additive custom rule)
     AND the live fail-closed prospective rule:
       - Always loads and enforces the canonical rule bound to the verified WS-B split SHA-256,
         with cutoff pinned to ``<= 2027-01-01T00:00:00Z``.
       - Caller-supplied custom ``--prospective-rule`` files are strictly additive: they must
         match the verified WS-B split SHA-256 and have ``cutoff_utc <= 2027-01-01T00:00:00Z``;
         their reservations are unioned with the canonical rule and the effective cutoff is the
         minimum (earliest) of canonical and custom cutoffs.
       - Checks raw tactile SHA-256, active-contact tactile SHA-256, claimed-vs-computed SHA
         mismatches, derivative/parent SHA-256s, episode IDs, recorded UTC timestamps
         (ISO-8601 & Unix epoch s/ms), batch IDs, and explicitly reserved prospective assignments.
       - Any unknown SHA, claimed-vs-computed SHA mismatch, unseen batch, missing/invalid/NaN/
         post-cutoff timestamp, or derivative of a protected/reserved parent is blocked even if
         not yet listed in ``prospective_reservation_rule.json``.

Fail-closed invariants:
  - Missing, corrupt, wrong-schema, or SHA-256-mismatched protection files ALWAYS abort
    with :class:`ProtectionConfigError` before any fitting, feature fitting, validation-for-
    model-selection, checkpoint writing, or promotion.
  - There is NO feature flag or environment switch to disable this guard. It is ALWAYS on.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, TypeVar

from .specimen_eval import (
    DEFAULT_P6_SPLIT_PATH,
    DEFAULT_PROSPECTIVE_CUTOFF_UTC,
    DEFAULT_PROSPECTIVE_RULE_PATH,
    EXPECTED_P6_SHA256,
    PROSPECTIVE_RULE_SCHEMA,
    PROSPECTIVE_SPLIT_NAME,
    HoldoutLeakageError,
    classify_real_non_bread_label,
    extract_active_contact_sha,
    extract_claimed_raw_shas,
    extract_episode_utc_raw,
    extract_parent_episode_id,
    extract_parent_shas,
    file_sha256,
    normalize_sha,
    parse_utc_timestamp,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_WS_B_SPLIT_PATH: Path = REPO_ROOT / DEFAULT_P6_SPLIT_PATH
CANONICAL_PROSPECTIVE_RULE_PATH: Path = REPO_ROOT / DEFAULT_PROSPECTIVE_RULE_PATH
CANONICAL_EXPECTED_WS_B_SHA256: str = EXPECTED_P6_SHA256
MAX_PROSPECTIVE_CUTOFF_UTC: str = DEFAULT_PROSPECTIVE_CUTOFF_UTC
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

T = TypeVar("T")


class TrainingProtectionError(RuntimeError):
    """Base fail-closed error raised when training protection blocks execution."""


class ProtectionConfigError(TrainingProtectionError):
    """Raised when WS-B split manifest or prospective reservation rule is missing, corrupt,
    wrong-schema, or hash-mismatched."""


class HoldoutLockoutViolationError(TrainingProtectionError, HoldoutLeakageError):
    """Raised when any untouched_final_holdout episode attempts to enter training/model-selection."""


class ProspectiveReservationViolationError(TrainingProtectionError):
    """Raised when any prospective / Jan 1-3 / unknown-SHA / invalid-timestamp episode attempts
    to enter training/model-selection."""


class ProtectedBucketViolationError(TrainingProtectionError):
    """Raised when independent_val, embargo_buffer, or quarantined WS-B episodes attempt
    to enter training/model-selection."""


@dataclass(frozen=True)
class RecordProtectionDecision:
    allowed: bool
    category: str  # allowed_historical_train | untouched_final_holdout | independent_val | embargo_buffer | quarantined | prospective_eval_jan1_3
    reasons: Tuple[str, ...] = ()


@dataclass(frozen=True)
class TrainingProtectionPolicy:
    """Immutable, SHA-256-verified training lockout policy."""

    ws_b_split_path: Path
    ws_b_split_sha256: str
    prospective_rule_path: Path
    cutoff_utc: str
    cutoff_dt: datetime
    allowed_train_raw_shas: frozenset[str]
    allowed_train_active_shas: frozenset[str]
    allowed_train_batch_ids: frozenset[str]
    historical_batch_ids: frozenset[str]
    holdout_raw_shas: frozenset[str]
    holdout_active_shas: frozenset[str]
    holdout_episode_ids: frozenset[str]
    independent_val_raw_shas: frozenset[str]
    independent_val_active_shas: frozenset[str]
    embargo_raw_shas: frozenset[str]
    embargo_active_shas: frozenset[str]
    quarantined_raw_shas: frozenset[str]
    quarantined_active_shas: frozenset[str]
    reserved_raw_shas: frozenset[str]
    reserved_active_shas: frozenset[str]
    reserved_episode_ids: frozenset[str]
    reserved_batch_ids: frozenset[str]

    @classmethod
    def _parse_and_validate_prospective_rule(
        cls,
        rule_p: Path,
        *,
        expected_p6_sha: str,
        max_cutoff_dt: datetime,
    ) -> Tuple[str, datetime, Set[str], Set[str], Set[str], Set[str]]:
        if not rule_p.exists() or not rule_p.is_file():
            raise ProtectionConfigError(
                f"Required prospective_reservation_rule.json not found: {rule_p} "
                f"(fail closed: refusing to train)"
            )
        try:
            rule = json.loads(rule_p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ProtectionConfigError(
                f"Corrupt prospective_reservation_rule.json at {rule_p}: {exc}"
            ) from exc
        if not isinstance(rule, Mapping):
            raise ProtectionConfigError(
                f"prospective_reservation_rule.json at {rule_p} must be a JSON object"
            )
        if rule.get("schema") != PROSPECTIVE_RULE_SCHEMA:
            raise ProtectionConfigError(
                f"Wrong schema in {rule_p}: got {rule.get('schema')!r}, expected {PROSPECTIVE_RULE_SCHEMA!r}"
            )
        if rule.get("prospective_split_name") != PROSPECTIVE_SPLIT_NAME:
            raise ProtectionConfigError(
                f"Wrong prospective_split_name in {rule_p}: got {rule.get('prospective_split_name')!r}, "
                f"expected {PROSPECTIVE_SPLIT_NAME!r}"
            )
        if rule.get("train_eligible_prospective_count") != 0:
            raise ProtectionConfigError(
                f"Invalid train_eligible_prospective_count in {rule_p}: "
                f"{rule.get('train_eligible_prospective_count')!r} (must be 0)"
            )
        cutoff_utc = str(rule.get("cutoff_utc") or "").strip()
        cutoff_dt = parse_utc_timestamp(cutoff_utc)
        if cutoff_dt is None:
            raise ProtectionConfigError(
                f"Invalid or missing cutoff_utc in {rule_p}: {rule.get('cutoff_utc')!r}"
            )
        if cutoff_dt > max_cutoff_dt:
            raise ProtectionConfigError(
                f"cutoff_utc={cutoff_utc!r} in {rule_p} exceeds pinned maximum "
                f"{MAX_PROSPECTIVE_CUTOFF_UTC!r} (custom rules may only tighten cutoff, never relax)"
            )
        if not isinstance(rule.get("prospective_groups"), Mapping):
            raise ProtectionConfigError(f"Missing or non-dict 'prospective_groups' in {rule_p}")
        if not isinstance(rule.get("assignments"), list):
            raise ProtectionConfigError(f"Missing or non-list 'assignments' in {rule_p}")

        rule_p6_sha = normalize_sha(rule.get("historical_manifest_p6_sha256"))
        if not rule_p6_sha or not _SHA256_HEX_RE.match(rule_p6_sha):
            raise ProtectionConfigError(
                f"prospective_reservation_rule.json at {rule_p} is missing required 64-hex "
                f"historical_manifest_p6_sha256 binding (fail closed)"
            )
        if rule_p6_sha != expected_p6_sha:
            raise ProtectionConfigError(
                f"prospective_reservation_rule.json at {rule_p} bound to historical_manifest_p6_sha256="
                f"{rule_p6_sha}, which does not match WS-B split SHA-256 {expected_p6_sha}"
            )

        res_raw: Set[str] = set()
        res_act: Set[str] = set()
        res_eids: Set[str] = set()
        res_bids: Set[str] = set()
        for s in rule.get("reserved_raw_tactile_shas") or ():
            ns = normalize_sha(s)
            if ns:
                res_raw.add(ns)
        for s in rule.get("reserved_active_contact_shas") or ():
            ns = normalize_sha(s)
            if ns:
                res_act.add(ns)
        for e in rule.get("reserved_episode_ids") or ():
            ne = str(e or "").strip()
            if ne:
                res_eids.add(ne)
        for b in rule.get("reserved_batch_ids") or ():
            nb = str(b or "").strip()
            if nb:
                res_bids.add(nb)

        for grp in rule["prospective_groups"].values():
            if not isinstance(grp, Mapping):
                continue
            if grp.get("train_eligible") is not False:
                raise ProtectionConfigError(
                    f"Corrupt prospective_groups entry in {rule_p}: train_eligible must be False"
                )
            bid = str(grp.get("batch_id") or "").strip()
            if bid and bid != "UNKNOWN_BATCH":
                res_bids.add(bid)
            for s in grp.get("episode_shas") or ():
                ns = normalize_sha(s)
                if ns:
                    res_raw.add(ns)

        for asgn in rule["assignments"]:
            if not isinstance(asgn, Mapping):
                continue
            if asgn.get("assigned_split") != PROSPECTIVE_SPLIT_NAME:
                continue
            rs = normalize_sha(asgn.get("raw_tactile_sha256"))
            ac = extract_active_contact_sha(asgn)
            eid = str(asgn.get("episode_id") or "").strip()
            bid = str(asgn.get("batch_id") or "").strip()
            if rs:
                res_raw.add(rs)
            if ac:
                res_act.add(ac)
            if eid and bid:
                res_eids.add(f"{bid}::{eid}")
            if bid and bid != "UNKNOWN_BATCH":
                res_bids.add(bid)

        return cutoff_utc, cutoff_dt, res_raw, res_act, res_eids, res_bids

    @classmethod
    def load(
        cls,
        *,
        ws_b_split_path: Optional[Path | str] = None,
        prospective_rule_path: Optional[Path | str] = None,
    ) -> "TrainingProtectionPolicy":
        """Load and strictly verify WS-B split manifest + canonical (and optional additive custom) rule.

        Always fails closed with :class:`ProtectionConfigError` on missing, corrupt,
        wrong-schema, or hash-mismatched files. The expected WS-B split SHA-256 is pinned to
        ``CANONICAL_EXPECTED_WS_B_SHA256`` (no public override parameter). Any caller-supplied
        ``prospective_rule_path`` is strictly additive: the canonical rule is ALWAYS loaded,
        both rules must bind to the verified WS-B split SHA-256 with ``cutoff_utc <= 2027-01-01T00:00:00Z``,
        and all restrictions are unioned with the earliest cutoff winning.
        """
        exp_sha = normalize_sha(CANONICAL_EXPECTED_WS_B_SHA256)
        if not exp_sha or not _SHA256_HEX_RE.match(exp_sha):
            raise ProtectionConfigError(
                f"CANONICAL_EXPECTED_WS_B_SHA256 must be a valid 64-hex SHA-256 string, got {CANONICAL_EXPECTED_WS_B_SHA256!r}"
            )
        max_cutoff_dt = parse_utc_timestamp(MAX_PROSPECTIVE_CUTOFF_UTC)
        if max_cutoff_dt is None:
            raise ProtectionConfigError(
                f"Invalid MAX_PROSPECTIVE_CUTOFF_UTC: {MAX_PROSPECTIVE_CUTOFF_UTC!r}"
            )

        split_p = Path(ws_b_split_path) if ws_b_split_path is not None else Path(CANONICAL_WS_B_SPLIT_PATH)
        canon_rule_p = Path(CANONICAL_PROSPECTIVE_RULE_PATH)
        custom_rule_p = Path(prospective_rule_path) if prospective_rule_path is not None else canon_rule_p
        if not split_p.exists() or not split_p.is_file():
            raise ProtectionConfigError(
                f"Required WS-B split manifest not found: {split_p} (fail closed: refusing to train)"
            )

        # 1. Verify WS-B split manifest SHA-256 before parsing
        try:
            actual_sha = file_sha256(split_p)
        except Exception as exc:
            raise ProtectionConfigError(f"Failed reading WS-B split manifest {split_p}: {exc}") from exc
        if actual_sha != exp_sha:
            raise ProtectionConfigError(
                f"WS-B split manifest SHA-256 mismatch at {split_p}: "
                f"got {actual_sha}, expected {exp_sha}"
            )

        try:
            p6 = json.loads(split_p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ProtectionConfigError(f"Corrupt WS-B split manifest JSON at {split_p}: {exc}") from exc
        if not isinstance(p6, Mapping):
            raise ProtectionConfigError(f"WS-B split manifest at {split_p} must be a JSON object")

        splits = p6.get("splits")
        if not isinstance(splits, Mapping):
            raise ProtectionConfigError(f"WS-B split manifest at {split_p} missing 'splits' dict")
        for req_bucket in ("train", "independent_val", "untouched_final_holdout"):
            if not isinstance(splits.get(req_bucket), list):
                raise ProtectionConfigError(
                    f"WS-B split manifest at {split_p} missing required list bucket {req_bucket!r}"
                )

        def _extract_bucket(rows: Sequence[Any]) -> Tuple[Set[str], Set[str], Set[str], Set[str]]:
            raw_s: Set[str] = set()
            act_s: Set[str] = set()
            eids: Set[str] = set()
            bids: Set[str] = set()
            for r in rows:
                if not isinstance(r, Mapping):
                    raise ProtectionConfigError(f"Invalid non-dict row inside WS-B split manifest {split_p}")
                rs = normalize_sha(r.get("raw_tactile_sha256"))
                if rs:
                    raw_s.add(rs)
                ac = extract_active_contact_sha(r)
                if ac:
                    act_s.add(ac)
                eid = str(r.get("episode_id") or "").strip()
                bid = str(r.get("batch_id") or "").strip()
                if bid:
                    bids.add(bid)
                if eid and bid:
                    eids.add(f"{bid}::{eid}")
            return raw_s, act_s, eids, bids

        tr_raw, tr_act, _, tr_bids = _extract_bucket(splits["train"])
        va_raw, va_act, _, va_bids = _extract_bucket(splits["independent_val"])
        ho_raw, ho_act, ho_eids, ho_bids = _extract_bucket(splits["untouched_final_holdout"])
        if not ho_raw:
            raise ProtectionConfigError(
                f"WS-B split manifest at {split_p} has empty untouched_final_holdout bucket (fail closed)"
            )
        if not tr_raw:
            raise ProtectionConfigError(
                f"WS-B split manifest at {split_p} has empty train bucket (fail closed)"
            )

        emb_raw: Set[str] = set()
        emb_act: Set[str] = set()
        q_raw: Set[str] = set()
        q_act: Set[str] = set()
        all_hist_bids: Set[str] = set(tr_bids | va_bids | ho_bids)
        for bname, brows in splits.items():
            if bname in ("train", "independent_val", "untouched_final_holdout"):
                continue
            if not isinstance(brows, list):
                continue
            br, ba, _, bb = _extract_bucket(brows)
            all_hist_bids |= bb
            low = str(bname).lower()
            if "embargo" in low:
                emb_raw |= br
                emb_act |= ba
            else:
                q_raw |= br
                q_act |= ba

        # Sanity: no holdout SHA may ever overlap train
        if tr_raw & ho_raw:
            raise ProtectionConfigError(
                f"Corrupt WS-B split manifest at {split_p}: train overlaps untouched_final_holdout"
            )

        # 2. ALWAYS load & validate the canonical prospective_reservation_rule.json
        cutoff_utc, cutoff_dt, res_raw, res_act, res_eids, res_bids = cls._parse_and_validate_prospective_rule(
            canon_rule_p,
            expected_p6_sha=actual_sha,
            max_cutoff_dt=max_cutoff_dt,
        )

        # 3. If a distinct caller-supplied custom rule was provided, validate it with the same strict
        #    requirements and UNION its restrictions additively (earliest cutoff wins).
        if custom_rule_p.resolve() != canon_rule_p.resolve():
            c_utc, c_dt, c_raw, c_act, c_eids, c_bids = cls._parse_and_validate_prospective_rule(
                custom_rule_p,
                expected_p6_sha=actual_sha,
                max_cutoff_dt=max_cutoff_dt,
            )
            if c_dt < cutoff_dt:
                cutoff_dt = c_dt
                cutoff_utc = c_utc
            res_raw |= c_raw
            res_act |= c_act
            res_eids |= c_eids
            res_bids |= c_bids

        return cls(
            ws_b_split_path=split_p,
            ws_b_split_sha256=actual_sha,
            prospective_rule_path=custom_rule_p,
            cutoff_utc=cutoff_utc,
            cutoff_dt=cutoff_dt,
            allowed_train_raw_shas=frozenset(tr_raw),
            allowed_train_active_shas=frozenset(tr_act),
            allowed_train_batch_ids=frozenset(tr_bids),
            historical_batch_ids=frozenset(all_hist_bids),
            holdout_raw_shas=frozenset(ho_raw),
            holdout_active_shas=frozenset(ho_act),
            holdout_episode_ids=frozenset(ho_eids),
            independent_val_raw_shas=frozenset(va_raw),
            independent_val_active_shas=frozenset(va_act),
            embargo_raw_shas=frozenset(emb_raw),
            embargo_active_shas=frozenset(emb_act),
            quarantined_raw_shas=frozenset(q_raw),
            quarantined_active_shas=frozenset(q_act),
            reserved_raw_shas=frozenset(res_raw),
            reserved_active_shas=frozenset(res_act),
            reserved_episode_ids=frozenset(res_eids),
            reserved_batch_ids=frozenset(res_bids),
        )

    def _extract_record_shas(
        self, record: Mapping[str, Any]
    ) -> Tuple[str, Set[str], bool, Set[str], Tuple[str, ...]]:
        primary_raw_sha, all_raw_cands, has_raw_mismatch = extract_claimed_raw_shas(record)
        act_cands: Set[str] = set()
        ac = extract_active_contact_sha(record)
        if ac:
            act_cands.add(ac)
        claimed_ac = normalize_sha(record.get("claimed_active_contact_tactile_sha256"))
        if claimed_ac:
            act_cands.add(claimed_ac)
        parent_shas = extract_parent_shas(record)
        return primary_raw_sha, all_raw_cands, has_raw_mismatch, act_cands, parent_shas

    def classify_record(self, record: Mapping[str, Any]) -> RecordProtectionDecision:
        """Classify a single episode record fail-closed for training/model-selection eligibility.

        Parent/lineage fields may ONLY add restrictions (if any ancestor is holdout, val,
        embargo, quarantined, or reserved -> block), NEVER grant training eligibility.
        Only an episode whose OWN verified computed ``raw_tactile_sha256`` (with NO claimed-vs-
        computed SHA mismatch) is in the locked WS-B ``train`` bucket may be allowed.
        """
        primary_raw_sha, raw_cands, has_raw_mismatch, act_cands, parent_shas = self._extract_record_shas(record)
        parent_set = set(parent_shas)
        ep_id = str(record.get("episode_id") or "").strip()
        parent_ep_id = extract_parent_episode_id(record)
        batch_id = str(record.get("batch_id") or "").strip()
        utc_raw = extract_episode_utc_raw(record)
        ep_dt = parse_utc_timestamp(utc_raw)

        # Priority 1: untouched_final_holdout (NEVER allowed under any circumstances)
        scoped_ep_key = f"{batch_id}::{ep_id}" if (batch_id and ep_id) else ""
        scoped_parent_key = f"{batch_id}::{parent_ep_id}" if (batch_id and parent_ep_id) else ""
        holdout_reasons: List[str] = []
        if raw_cands & self.holdout_raw_shas:
            holdout_reasons.append("raw_tactile_sha256_in_untouched_final_holdout")
        if act_cands & self.holdout_active_shas:
            holdout_reasons.append("active_contact_sha256_in_untouched_final_holdout")
        if parent_set & (self.holdout_raw_shas | self.holdout_active_shas):
            holdout_reasons.append("derivative_of_untouched_final_holdout")
        if not raw_cands and scoped_ep_key and scoped_ep_key in self.holdout_episode_ids:
            holdout_reasons.append("episode_id_in_untouched_final_holdout")
        if scoped_parent_key and scoped_parent_key in self.holdout_episode_ids:
            holdout_reasons.append("parent_episode_id_in_untouched_final_holdout")
        if holdout_reasons:
            return RecordProtectionDecision(False, "untouched_final_holdout", tuple(holdout_reasons))

        # Priority 2: WS-B non-train protected buckets (independent_val, embargo_buffer, quarantined)
        val_reasons: List[str] = []
        if raw_cands & self.independent_val_raw_shas:
            val_reasons.append("raw_tactile_sha256_in_independent_val")
        if act_cands & self.independent_val_active_shas:
            val_reasons.append("active_contact_sha256_in_independent_val")
        if parent_set & (self.independent_val_raw_shas | self.independent_val_active_shas):
            val_reasons.append("derivative_of_independent_val")
        if val_reasons:
            return RecordProtectionDecision(False, "independent_val", tuple(val_reasons))

        emb_reasons: List[str] = []
        if raw_cands & self.embargo_raw_shas:
            emb_reasons.append("raw_tactile_sha256_in_embargo_buffer")
        if act_cands & self.embargo_active_shas:
            emb_reasons.append("active_contact_sha256_in_embargo_buffer")
        if parent_set & (self.embargo_raw_shas | self.embargo_active_shas):
            emb_reasons.append("derivative_of_embargo_buffer")
        if emb_reasons:
            return RecordProtectionDecision(False, "embargo_buffer", tuple(emb_reasons))

        quar_reasons: List[str] = []
        if raw_cands & self.quarantined_raw_shas:
            quar_reasons.append("raw_tactile_sha256_in_quarantined_bucket")
        if act_cands & self.quarantined_active_shas:
            quar_reasons.append("active_contact_sha256_in_quarantined_bucket")
        if parent_set & (self.quarantined_raw_shas | self.quarantined_active_shas):
            quar_reasons.append("derivative_of_quarantined_bucket")
        if quar_reasons:
            return RecordProtectionDecision(False, "quarantined", tuple(quar_reasons))

        # Priority 3: Prospective reservation rule (explicit JSON + live fail-closed rules)
        prosp_reasons: List[str] = []
        if raw_cands & self.reserved_raw_shas:
            prosp_reasons.append("raw_tactile_sha256_in_prospective_reservation_rule")
        if act_cands & self.reserved_active_shas:
            prosp_reasons.append("active_contact_sha256_in_prospective_reservation_rule")
        if parent_set & (self.reserved_raw_shas | self.reserved_active_shas):
            prosp_reasons.append("derivative_of_reserved_prospective_parent")
        if not raw_cands and scoped_ep_key and scoped_ep_key in self.reserved_episode_ids:
            prosp_reasons.append("episode_id_in_prospective_reservation_rule")
        if scoped_parent_key and scoped_parent_key in self.reserved_episode_ids:
            prosp_reasons.append("parent_episode_id_in_prospective_reservation_rule")

        # Strict self-content-hash check: parent_set NEVER grants training eligibility!
        if has_raw_mismatch:
            prosp_reasons.append("claimed_raw_tactile_sha256_mismatch")
        if record.get("_npz_hash_error"):
            prosp_reasons.append("npz_hash_verification_failed")

        in_allowed_train = (
            bool(primary_raw_sha)
            and (not has_raw_mismatch)
            and (primary_raw_sha in self.allowed_train_raw_shas)
        )
        if not primary_raw_sha:
            prosp_reasons.append("missing_raw_tactile_sha256")
        elif primary_raw_sha not in self.allowed_train_raw_shas:
            prosp_reasons.append("sha_not_in_locked_historical_train_split")

        if not batch_id or batch_id == "UNKNOWN_BATCH" or batch_id not in self.historical_batch_ids:
            prosp_reasons.append("batch_id_absent_from_historical_manifest")
        elif batch_id in self.reserved_batch_ids and not in_allowed_train:
            prosp_reasons.append("batch_id_in_prospective_reservation_rule")

        if utc_raw is None or (isinstance(utc_raw, str) and not utc_raw.strip()):
            prosp_reasons.append("missing_or_empty_recorded_utc")
        elif ep_dt is None:
            prosp_reasons.append("unparseable_or_invalid_recorded_utc")
        elif ep_dt >= self.cutoff_dt:
            prosp_reasons.append("recorded_utc_gte_cutoff")

        if classify_real_non_bread_label(record) is not None:
            prosp_reasons.append("non_bread_negative_control_blocked_from_bread_training")

        if prosp_reasons:
            return RecordProtectionDecision(
                False, "prospective_eval_jan1_3", tuple(dict.fromkeys(prosp_reasons))
            )

        return RecordProtectionDecision(True, "allowed_historical_train", ())

    def evaluate_items(
        self,
        items: Sequence[T],
        *,
        record_getter: Callable[[T], Mapping[str, Any]],
    ) -> Tuple[List[T], List[Tuple[T, RecordProtectionDecision]], Dict[str, Any]]:
        """Evaluate a sequence of items with fixed-point derivative propagation across the batch."""
        records = [record_getter(it) for it in items]
        decisions = [self.classify_record(r) for r in records]

        # Propagate blocked status to any derivative referencing a blocked parent in the same batch
        blocked_shas: Dict[str, str] = {}
        blocked_eids: Dict[str, str] = {}
        for r, dec in zip(records, decisions):
            if not dec.allowed:
                _, raw_c, _, act_c, _ = self._extract_record_shas(r)
                for s in raw_c | act_c:
                    blocked_shas[s] = dec.category
                eid = str(r.get("episode_id") or "").strip()
                bid = str(r.get("batch_id") or "").strip()
                if eid and bid:
                    blocked_eids[f"{bid}::{eid}"] = dec.category

        changed = True
        while changed:
            changed = False
            for idx, (r, dec) in enumerate(zip(records, decisions)):
                if not dec.allowed:
                    continue
                _, _, _, _, p_shas = self._extract_record_shas(r)
                p_eid = extract_parent_episode_id(r)
                bid = str(r.get("batch_id") or "").strip()
                scoped_p = f"{bid}::{p_eid}" if (bid and p_eid) else ""
                parent_cat: Optional[str] = None
                for ps in p_shas:
                    if ps in blocked_shas:
                        parent_cat = blocked_shas[ps]
                        break
                if parent_cat is None and scoped_p and scoped_p in blocked_eids:
                    parent_cat = blocked_eids[scoped_p]
                if parent_cat is not None:
                    decisions[idx] = RecordProtectionDecision(
                        False,
                        parent_cat,
                        (f"derivative_of_blocked_{parent_cat}_parent",),
                    )
                    _, raw_c, _, act_c, _ = self._extract_record_shas(r)
                    for s in raw_c | act_c:
                        blocked_shas[s] = parent_cat
                    eid = str(r.get("episode_id") or "").strip()
                    if eid and bid:
                        blocked_eids[f"{bid}::{eid}"] = parent_cat
                    changed = True

        allowed: List[T] = []
        blocked: List[Tuple[T, RecordProtectionDecision]] = []
        cat_counts: Counter[str] = Counter()
        reason_counts: Counter[str] = Counter()
        for it, dec in zip(items, decisions):
            if dec.allowed:
                allowed.append(it)
            else:
                blocked.append((it, dec))
                cat_counts[dec.category] += 1
                for rsn in dec.reasons:
                    reason_counts[rsn] += 1

        audit = {
            "ws_b_split_path": str(self.ws_b_split_path),
            "ws_b_split_sha256": self.ws_b_split_sha256,
            "prospective_rule_path": str(self.prospective_rule_path),
            "cutoff_utc": self.cutoff_utc,
            "total_checked": len(items),
            "allowed_count": len(allowed),
            "excluded_count": len(blocked),
            "excluded_by_category": dict(sorted(cat_counts.items())),
            "excluded_by_reason": dict(sorted(reason_counts.items())),
        }
        return allowed, blocked, audit

    def _raise_for_blocked(
        self,
        blocked: Sequence[Tuple[Any, RecordProtectionDecision]],
        *,
        record_getter: Callable[[Any], Mapping[str, Any]],
        context: str,
        empty_after_filter: bool = False,
    ) -> None:
        by_cat: Counter[str] = Counter(dec.category for _, dec in blocked)
        samples = []
        for it, dec in blocked[:5]:
            r = record_getter(it)
            eid = str(r.get("episode_id") or "unknown")
            sha = normalize_sha(r.get("raw_tactile_sha256"))[:12]
            samples.append(f"{eid}(sha={sha}, cat={dec.category}, reasons={list(dec.reasons)})")
        prefix = (
            f"TRAINING PROTECTION ABORT ({context}): 0 allowed historical training episodes remain "
            f"after excluding {len(blocked)} protected episode(s)"
            if empty_after_filter
            else f"TRAINING PROTECTION VIOLATION ({context}): {len(blocked)} protected episode(s) blocked"
        )
        msg = f"{prefix} | breakdown={dict(sorted(by_cat.items()))} | sample={samples}"

        if by_cat.get("untouched_final_holdout", 0) > 0:
            raise HoldoutLockoutViolationError(msg)
        if by_cat.get("prospective_eval_jan1_3", 0) > 0:
            raise ProspectiveReservationViolationError(msg)
        if any(by_cat.get(k, 0) > 0 for k in ("independent_val", "embargo_buffer", "quarantined")):
            raise ProtectedBucketViolationError(msg)
        raise TrainingProtectionError(msg)

    def assert_training_allowed(
        self,
        items: Sequence[T],
        *,
        record_getter: Callable[[T], Mapping[str, Any]] = lambda x: x,  # type: ignore[assignment,return-value]
        context: str = "training",
        require_non_empty: bool = True,
    ) -> Dict[str, Any]:
        """Strict fail-closed guard: raises on ANY protected episode (or empty training set)."""
        allowed, blocked, audit = self.evaluate_items(items, record_getter=record_getter)
        if blocked:
            self._raise_for_blocked(blocked, record_getter=record_getter, context=context, empty_after_filter=False)
        if require_non_empty and not allowed:
            raise TrainingProtectionError(
                f"TRAINING PROTECTION ABORT ({context}): 0 allowed historical training episodes remain."
            )
        return audit

    def filter_for_training(
        self,
        items: Sequence[T],
        *,
        record_getter: Callable[[T], Mapping[str, Any]] = lambda x: x,  # type: ignore[assignment,return-value]
        context: str = "training_filter",
        require_non_empty: bool = True,
    ) -> Tuple[List[T], Dict[str, Any]]:
        """Explicitly filter protected episodes out, log counts, abort if 0 allowed remain,
        and re-verify the remaining set with the final mandatory guard."""
        allowed, blocked, audit = self.evaluate_items(items, record_getter=record_getter)
        if require_non_empty and not allowed:
            if blocked:
                self._raise_for_blocked(
                    blocked, record_getter=record_getter, context=context, empty_after_filter=True
                )
            raise TrainingProtectionError(
                f"TRAINING PROTECTION ABORT ({context}): 0 allowed historical training episodes remain."
            )
        # Final mandatory guard on remaining training set (belt-and-suspenders)
        if allowed:
            self.assert_training_allowed(
                allowed,
                record_getter=record_getter,
                context=f"{context}.final_mandatory_guard",
                require_non_empty=require_non_empty,
            )
        return allowed, audit


__all__ = [
    "CANONICAL_EXPECTED_WS_B_SHA256",
    "CANONICAL_PROSPECTIVE_RULE_PATH",
    "CANONICAL_WS_B_SPLIT_PATH",
    "HoldoutLockoutViolationError",
    "MAX_PROSPECTIVE_CUTOFF_UTC",
    "ProtectedBucketViolationError",
    "ProtectionConfigError",
    "ProspectiveReservationViolationError",
    "RecordProtectionDecision",
    "TrainingProtectionError",
    "TrainingProtectionPolicy",
]
