"""Recording storage: per-test CSV (+ Parquet) with sample metadata, a JSON
sidecar, and a running ``features.csv`` index of every test."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd


@dataclass
class SampleMeta:
    sample_id: str = "S0001"
    bread_type: str = "white_sandwich"
    age_h: Optional[float] = None       # hours since out of the oven
    baker_rating: Optional[int] = None  # 1 (very soft) .. 5 (very firm) — see docs
    notes: str = ""
    product: str = "bread"              # bread | dough
    side: str = "crumb"                 # crumb | crust
    thickness_mm: float = 25.0
    location: str = ""                  # e.g. "HCMC-VN", "Jakarta-ID"
    operator: str = ""
    source: str = "mock"                # mock | hardware


META_COLS = ["sample_id", "bread_type", "age_h", "baker_rating", "notes", "product", "side", "thickness_mm", "location", "operator", "source"]


def save_recording(df: pd.DataFrame, meta: SampleMeta, test: str, features: Dict, out_dir: str | Path,
                   parquet: bool = True) -> Dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = out / f"{stamp}_{meta.sample_id}_{test}"
    n = 1
    while base.with_suffix(".csv").exists():
        base = out / f"{stamp}_{meta.sample_id}_{test}_{n}"
        n += 1
    m = asdict(meta)
    full = df.copy()
    full.insert(0, "test", test)
    for k in reversed(META_COLS):
        full.insert(0, k, m[k])
    paths = {"csv": base.with_suffix(".csv")}
    full.to_csv(paths["csv"], index=False, float_format="%.4f")
    if parquet:
        try:
            full.to_parquet(base.with_suffix(".parquet"), index=False)
            paths["parquet"] = base.with_suffix(".parquet")
        except Exception:  # pyarrow not installed -> CSV only
            pass
    side = {"test": test, "meta": m, "features": features, "csv": paths["csv"].name, "saved_at": stamp}
    paths["json"] = base.with_suffix(".json")
    paths["json"].write_text(json.dumps(side, indent=2, default=float))
    # running index
    idx = out / "features.csv"
    row = {"recording": paths["csv"].name, "test": test, **m, **features}
    pd.DataFrame([row]).to_csv(idx, mode="a", header=not idx.exists(), index=False)
    return paths


def load_recording(path: str | Path) -> Tuple[pd.DataFrame, SampleMeta, str]:
    p = Path(path)
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    first = df.iloc[0]
    kw = {k: (None if pd.isna(first[k]) else first[k]) for k in META_COLS if k in df.columns}
    if kw.get("notes") is None:
        kw["notes"] = ""
    if kw.get("baker_rating") is not None:
        kw["baker_rating"] = int(kw["baker_rating"])
    meta = SampleMeta(**kw)
    test = str(first["test"]) if "test" in df.columns else "unknown"
    data = df.drop(columns=[c for c in META_COLS + ["test"] if c in df.columns])
    return data, meta, test


def append_panel_row(out_dir: str | Path, meta: SampleMeta, features: Dict, prediction: Optional[Dict] = None) -> Path:
    """One row per sample in ``features_panel.csv`` — the training table for ml.train."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "features_panel.csv"
    row = {**asdict(meta), **features}
    if prediction:
        row["pred_freshness"] = prediction.get("freshness")
        row["pred_grade"] = prediction.get("grade")
    new = pd.DataFrame([row])
    if p.exists():
        new = pd.concat([pd.read_csv(p), new], ignore_index=True)
    new.to_csv(p, index=False)
    return p
