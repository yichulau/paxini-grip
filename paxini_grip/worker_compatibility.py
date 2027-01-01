"""Fail-closed compatibility quarantine guard for new prospective worker recordings.

New prospective worker recordings MUST remain quarantined from training and
admission by default until an explicit, out-of-band compatibility confirmation
is provided.

Security & integrity invariants:
  - **Fail-closed by default**: when ``confirmation`` is ``None`` (the default
    across all admission, audit, and training entrypoints), every new
    prospective worker recording is blocked with
    ``"prospective_worker_compatibility_unconfirmed"``.
  - **No self-attestation**: a recording CANNOT confirm its own compatibility by
    passing QC, having ``GOLD`` quality/trust tier, having a
    ``preassigned_task_schedule`` label source, or setting self-attested flags
    inside its own metadata (e.g. ``compatibility_confirmed=True``). Any such
    fields inside episode metadata are ignored.
  - **No env-var bypass**: there is no environment-variable kill switch.
  - **Previously authorised historical data preserved**:
      1. Canonical historical TRAIN recordings from the SHA-256-verified frozen
         partition manifest (``partition_6class_conservative_f5e872b4.json``,
         ``splits["train"]`` ONLY — NEVER ``independent_val``,
         ``untouched_final_holdout``, ``embargo_buffer``, or ``quarantined_*``).
      2. Explicitly declared legacy v1 baseline archives (``trust_legacy_historical=True``,
         e.g. ``paper_bag_joint_391``).
      3. Staging-only ``synthetic_fixture`` records when explicitly opted into
         staging synthetic mode (never physical worker recordings).
  - **Zero pre-confirmed new recordings**: this module ships NO confirmed
    prospective batches, sessions, archives, or hashes.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple, Union

from .episode_qc import SourceProvenance, normalize_source_provenance

WORKER_COMPATIBILITY_CONFIRMATION_SCHEMA = "paxini_worker_compatibility_confirmation_v1"
PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED = "prospective_worker_compatibility_unconfirmed"

HISTORICAL_SPLIT_SHA256 = "2570726190c51a5368a59fa7554a19eac85cf35b0d4ddf42c1e68700baddc282"
DEFAULT_HISTORICAL_SPLITS_PATH = (
    Path(__file__).resolve().parents[1]
    / "reports"
    / "ws_b"
    / "manifests"
    / "partition_6class_conservative_f5e872b4.json"
)

FORBIDDEN_CONFIRMATION_ACTORS: frozenset[str] = frozenset(
    {
        "",
        "worker",
        "worker_mode",
        "worker_app",
        "auto",
        "automatic",
        "self",
        "qc",
        "episode_qc",
        "gold",
        "silver",
        "schedule",
        "preassigned_task_schedule",
        "system",
        "model",
        "model_prediction",
        "inferred",
    }
)


def _norm_set(values: Optional[Iterable[str]], *, lower: bool = True) -> frozenset[str]:
    if not values:
        return frozenset()
    out = set()
    for val in values:
        s = str(val or "").strip()
        if not s:
            continue
        out.add(s.lower() if lower else s)
    return frozenset(out)


def _norm_archive(value: Optional[str]) -> str:
    s = str(value or "").strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s.lower()


@lru_cache(maxsize=4)
def load_canonical_historical_train_hashes(
    splits_path: Union[Path, str] = DEFAULT_HISTORICAL_SPLITS_PATH,
) -> Tuple[frozenset[str], frozenset[str]]:
    """Load ONLY canonical historical TRAIN raw/active SHA-256 sets after verifying manifest SHA-256.

    Fails closed (returns empty frozensets) if the manifest is missing, malformed, or does
    not match ``HISTORICAL_SPLIT_SHA256``. NEVER includes ``independent_val``,
    ``untouched_final_holdout``, ``embargo_buffer``, or ``quarantined_*``.
    """
    p = Path(splits_path)
    if not p.exists() or not p.is_file():
        return frozenset(), frozenset()
    try:
        raw_bytes = p.read_bytes()
        if hashlib.sha256(raw_bytes).hexdigest().lower() != HISTORICAL_SPLIT_SHA256:
            return frozenset(), frozenset()
        doc = json.loads(raw_bytes.decode("utf-8"))
        train_rows = (doc.get("splits") or {}).get("train") or []
        raw_shas = set()
        act_shas = set()
        for row in train_rows:
            if not isinstance(row, Mapping):
                continue
            r_sha = str(row.get("raw_tactile_sha256") or "").strip().lower()
            a_sha = str(row.get("active_contact_tactile_sha256") or "").strip().lower()
            if r_sha:
                raw_shas.add(r_sha)
            if a_sha:
                act_shas.add(a_sha)
        return frozenset(raw_shas), frozenset(act_shas)
    except Exception:
        return frozenset(), frozenset()


@dataclass(frozen=True)
class WorkerCompatibilityConfirmation:
    """Explicit out-of-band compatibility confirmation for prospective worker recordings.

    Must be constructed externally by an operator/caller (or loaded from a dedicated
    confirmation JSON file), NEVER derived from episode metadata.
    """

    confirmed: bool = False
    confirmed_by: str = ""
    confirmed_at_utc: str = ""
    verification_evidence: str = ""
    allowed_raw_tactile_sha256s: frozenset[str] = frozenset()
    allowed_batch_ids: frozenset[str] = frozenset()
    allowed_session_ids: frozenset[str] = frozenset()
    allowed_shift_ids: frozenset[str] = frozenset()
    allowed_source_archives: frozenset[str] = frozenset()
    allowed_specimen_ids: frozenset[str] = frozenset()
    allow_all_in_scope: bool = False

    def is_valid(self) -> Tuple[bool, str]:
        if self.confirmed is not True:
            return False, "confirmation_flag_false"
        actor = str(self.confirmed_by or "").strip()
        if not actor or actor.lower() in FORBIDDEN_CONFIRMATION_ACTORS:
            return False, "invalid_confirmed_by"
        if not str(self.confirmed_at_utc or "").strip():
            return False, "missing_confirmed_at_utc"
        if not str(self.verification_evidence or "").strip():
            return False, "missing_verification_evidence"
        has_scope = bool(
            self.allow_all_in_scope
            or self.allowed_raw_tactile_sha256s
            or self.allowed_batch_ids
            or self.allowed_session_ids
            or self.allowed_shift_ids
            or self.allowed_source_archives
            or self.allowed_specimen_ids
        )
        if not has_scope:
            return False, "empty_confirmation_scope"
        return True, "valid"

    def covers_record(
        self,
        record: Mapping[str, Any],
        *,
        raw_tactile_sha256: Optional[str] = None,
        source_archive: Optional[str] = None,
        shift_id: Optional[str] = None,
    ) -> bool:
        ok, _ = self.is_valid()
        if not ok:
            return False
        if self.allow_all_in_scope:
            return True

        prov = record.get("provenance") if isinstance(record.get("provenance"), Mapping) else {}
        raw_meas = (
            record.get("raw_tactile_measurements")
            if isinstance(record.get("raw_tactile_measurements"), Mapping)
            else {}
        )
        eff_raw_sha = str(
            raw_tactile_sha256
            or record.get("raw_tactile_sha256")
            or prov.get("raw_tactile_sha256")
            or raw_meas.get("raw_tactile_sha256")
            or record.get("content_sha256")
            or ""
        ).strip().lower()
        if eff_raw_sha and eff_raw_sha in _norm_set(self.allowed_raw_tactile_sha256s):
            return True

        eff_batches = {
            str(v).strip().lower()
            for v in (record.get("batch_id"), record.get("production_batch_id"))
            if str(v or "").strip()
        }
        if eff_batches and (eff_batches & _norm_set(self.allowed_batch_ids)):
            return True

        eff_session = str(record.get("session_id") or "").strip().lower()
        if eff_session and eff_session in _norm_set(self.allowed_session_ids):
            return True

        eff_shift = str(shift_id or record.get("shift_id") or "").strip().lower()
        if eff_shift and eff_shift in _norm_set(self.allowed_shift_ids):
            return True

        eff_arch = _norm_archive(source_archive or record.get("source_archive") or record.get("rel_zip"))
        if eff_arch:
            allowed_arch = {_norm_archive(a) for a in self.allowed_source_archives if str(a or "").strip()}
            if eff_arch in allowed_arch or Path(eff_arch).name.lower() in allowed_arch:
                return True

        eff_sid = str(
            record.get("physical_specimen_id")
            or record.get("specimen_id")
            or record.get("sample_id")
            or ""
        ).strip().lower()
        if eff_sid and eff_sid in _norm_set(self.allowed_specimen_ids):
            return True

        return False

    def to_audit_dict(self) -> Dict[str, Any]:
        # Minimise operational/PII metadata in manifests: never emit raw confirmed_by or
        # private verification_evidence text into shareable manifests; emit a deterministic
        # audit digest + scope counts instead.
        digest_payload = json.dumps(
            {
                "confirmed": bool(self.confirmed),
                "confirmed_by": str(self.confirmed_by),
                "confirmed_at_utc": str(self.confirmed_at_utc),
                "verification_evidence": str(self.verification_evidence),
                "allow_all_in_scope": bool(self.allow_all_in_scope),
                "allowed_raw_tactile_sha256s": sorted(self.allowed_raw_tactile_sha256s),
                "allowed_batch_ids": sorted(self.allowed_batch_ids),
                "allowed_session_ids": sorted(self.allowed_session_ids),
                "allowed_shift_ids": sorted(self.allowed_shift_ids),
                "allowed_source_archives": sorted(self.allowed_source_archives),
                "allowed_specimen_ids": sorted(self.allowed_specimen_ids),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return {
            "schema": WORKER_COMPATIBILITY_CONFIRMATION_SCHEMA,
            "confirmed": bool(self.confirmed),
            "confirmed_at_utc": str(self.confirmed_at_utc),
            "confirmation_digest_sha256": hashlib.sha256(digest_payload).hexdigest(),
            "allow_all_in_scope": bool(self.allow_all_in_scope),
            "allowed_raw_tactile_sha256s_count": len(self.allowed_raw_tactile_sha256s),
            "allowed_batch_ids_count": len(self.allowed_batch_ids),
            "allowed_session_ids_count": len(self.allowed_session_ids),
            "allowed_shift_ids_count": len(self.allowed_shift_ids),
            "allowed_source_archives_count": len(self.allowed_source_archives),
            "allowed_specimen_ids_count": len(self.allowed_specimen_ids),
        }

    @classmethod
    def from_mapping(cls, doc: Mapping[str, Any]) -> "WorkerCompatibilityConfirmation":
        if not isinstance(doc, Mapping):
            raise ValueError("Compatibility confirmation payload must be a JSON object.")
        schema = str(doc.get("schema") or "").strip()
        if schema != WORKER_COMPATIBILITY_CONFIRMATION_SCHEMA:
            raise ValueError(
                f"Invalid compatibility confirmation schema={schema!r}; "
                f"expected {WORKER_COMPATIBILITY_CONFIRMATION_SCHEMA!r}."
            )
        conf = cls(
            confirmed=bool(doc.get("confirmed", False)),
            confirmed_by=str(doc.get("confirmed_by") or "").strip(),
            confirmed_at_utc=str(doc.get("confirmed_at_utc") or "").strip(),
            verification_evidence=str(doc.get("verification_evidence") or "").strip(),
            allowed_raw_tactile_sha256s=_norm_set(doc.get("allowed_raw_tactile_sha256s")),
            allowed_batch_ids=_norm_set(doc.get("allowed_batch_ids")),
            allowed_session_ids=_norm_set(doc.get("allowed_session_ids")),
            allowed_shift_ids=_norm_set(doc.get("allowed_shift_ids")),
            allowed_source_archives=frozenset(
                _norm_archive(a) for a in (doc.get("allowed_source_archives") or ()) if str(a or "").strip()
            ),
            allowed_specimen_ids=_norm_set(doc.get("allowed_specimen_ids")),
            allow_all_in_scope=bool(doc.get("allow_all_in_scope", False)),
        )
        ok, reason = conf.is_valid()
        if not ok:
            raise ValueError(f"Invalid WorkerCompatibilityConfirmation: {reason}")
        return conf


def load_worker_compatibility_confirmation(path: Union[Path, str]) -> WorkerCompatibilityConfirmation:
    """Load and fail-closed validate an external compatibility confirmation JSON file."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Compatibility confirmation file not found: {p}")
    doc = json.loads(p.read_text(encoding="utf-8"))
    return WorkerCompatibilityConfirmation.from_mapping(doc)


def _is_modern_worker_record(record: Mapping[str, Any]) -> bool:
    """Return True when metadata carries modern worker-collection or preassigned-schedule markers.

    Note: ``schema == 'paxini_worker_collection_v2'`` is intentionally NOT checked here because
    ``upgrade_legacy_record`` stamps that schema onto trusted legacy v1 records as well; caller-side
    out-of-band ``trust_legacy_historical=True`` is strictly required for any legacy exemption.
    """
    if isinstance(record.get("worker_collection_record"), Mapping):
        return True
    if record.get("collection_quality_schema_version") not in (None, ""):
        return True
    for k in ("label_source", "ground_truth_source", "label_provenance"):
        if str(record.get(k) or "").strip().lower() == "preassigned_task_schedule":
            return True
    return False


def evaluate_prospective_worker_compatibility(
    record: Mapping[str, Any],
    *,
    raw_tactile_sha256: Optional[str] = None,
    active_contact_tactile_sha256: Optional[str] = None,
    source_archive: Optional[str] = None,
    shift_id: Optional[str] = None,
    trust_legacy_historical: bool = False,
    allow_staging_synthetic_fixture: bool = False,
    hashes_verified_from_content: bool = False,
    extra_authorised_historical_train_raw_shas: Optional[Iterable[str]] = None,
    confirmation: Optional[WorkerCompatibilityConfirmation] = None,
) -> Tuple[bool, str]:
    """Fail-closed compatibility check for prospective worker recordings.

    Returns ``(True, reason)`` ONLY for:
      1. Explicitly declared legacy historical v1 archives (caller-supplied
         ``trust_legacy_historical=True`` and NOT carrying modern worker-collection or
         preassigned-schedule markers).
      2. Staging-only ``synthetic_fixture`` records when ``allow_staging_synthetic_fixture=True``
         (NEVER enabled for production training).
      3. Previously authorised canonical historical TRAIN recordings (verified against
         ``partition_6class_conservative_f5e872b4.json`` ``splits["train"]`` SHA-256) ONLY
         when ``hashes_verified_from_content=True`` (recomputed from actual ``.npz`` content
         so tampered metadata borrowing a public TRAIN hash cannot bypass the guard).
      4. Prospective worker recordings covered by an explicit, valid out-of-band
         :class:`WorkerCompatibilityConfirmation`.

    All other recordings (including clean GOLD worker recordings with preassigned task
    schedules or self-attested flags inside metadata) return
    ``(False, "prospective_worker_compatibility_unconfirmed")``.
    """
    if trust_legacy_historical and not _is_modern_worker_record(record):
        return True, "authorised_legacy_historical"

    prov = record.get("provenance") if isinstance(record.get("provenance"), Mapping) else {}
    raw_meas = (
        record.get("raw_tactile_measurements")
        if isinstance(record.get("raw_tactile_measurements"), Mapping)
        else {}
    )

    if allow_staging_synthetic_fixture:
        src_prov = normalize_source_provenance(
            record.get("source_provenance") or prov.get("source_provenance")
        )
        orig_prov = normalize_source_provenance(
            record.get("original_source_provenance") or prov.get("original_source_provenance")
        )
        if src_prov == SourceProvenance.SYNTHETIC_FIXTURE.value and orig_prov in (
            None,
            SourceProvenance.SYNTHETIC_FIXTURE.value,
        ):
            return True, "staging_synthetic_fixture"

    eff_raw_sha = str(
        raw_tactile_sha256
        or record.get("raw_tactile_sha256")
        or prov.get("raw_tactile_sha256")
        or raw_meas.get("raw_tactile_sha256")
        or record.get("content_sha256")
        or raw_meas.get("content_sha256")
        or ""
    ).strip().lower()
    eff_act_sha = str(
        active_contact_tactile_sha256
        or record.get("active_contact_tactile_sha256")
        or prov.get("active_contact_tactile_sha256")
        or raw_meas.get("active_contact_tactile_sha256")
        or ""
    ).strip().lower()

    if hashes_verified_from_content:
        canon_train_raw, canon_train_act = load_canonical_historical_train_hashes()
        extra_train_raw = _norm_set(extra_authorised_historical_train_raw_shas)
        if (eff_raw_sha and (eff_raw_sha in canon_train_raw or eff_raw_sha in extra_train_raw)) or (
            eff_act_sha and eff_act_sha in canon_train_act
        ):
            return True, "authorised_historical_train"

    if confirmation is not None and confirmation.covers_record(
        record,
        raw_tactile_sha256=eff_raw_sha or None,
        source_archive=source_archive,
        shift_id=shift_id,
    ):
        return True, "explicitly_confirmed_compatible"

    return False, PROSPECTIVE_WORKER_COMPATIBILITY_UNCONFIRMED
