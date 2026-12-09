import json

import numpy as np
import pandas as pd
import pytest

from paxini_grip import cli, ml
from paxini_grip.logging_io import SampleMeta, load_recording, save_recording


def test_save_and_load_roundtrip(run_mock, tmp_path):
    res = run_mock("tpa", age_h=10)
    meta = SampleMeta(sample_id="RT1", age_h=10, baker_rating=2, notes="soft, airy")
    paths = save_recording(res.df, meta, "tpa", res.features, tmp_path)
    assert paths["csv"].exists() and paths["json"].exists() and paths["parquet"].exists()
    for p in (paths["csv"], paths["parquet"]):
        df, m, test = load_recording(p)
        assert test == "tpa" and m.sample_id == "RT1" and m.baker_rating == 2 and m.notes == "soft, airy"
        assert len(df) == len(res.df)
        assert {"t_s", "pos_mm", "s0_fz", "s2_tax51"} <= set(df.columns)
    idx = pd.read_csv(tmp_path / "features.csv")
    assert idx.loc[0, "sample_id"] == "RT1" and "tpa_springiness" in idx.columns
    side = json.loads(paths["json"].read_text())
    assert side["features"]["tpa_hardness"] == pytest.approx(res.features["tpa_hardness"])


@pytest.fixture(scope="module")
def small_dataset():
    return ml.generate_mock_dataset(60, seed=3)


def test_ml_train_predict(small_dataset):
    df = small_dataset
    assert set(df["freshness"]) == {"fresh", "day_old", "stale"}
    b = ml.train(df, cv=3)
    assert b["metrics"]["freshness"]["cv_accuracy"] > 0.7
    assert b["metrics"]["grade"]["within_one"] > 0.85
    p = ml.predict(b, df.iloc[0][ml.FEATURES].to_dict())
    assert p["freshness"] in ml.FRESHNESS_CLASSES and 1 <= p["grade"] <= 5
    assert abs(sum(p["freshness_proba"].values()) - 1) < 1e-6


def test_cli_end_to_end(tmp_path, capsys, small_dataset):
    data = tmp_path / "mock.csv"
    small_dataset.to_csv(data, index=False)
    model = tmp_path / "m.joblib"
    cli.main(["train", "--data", str(data), "--out", str(model)])
    out = tmp_path / "sess"
    cli.main(["run", "firmness", "--mock", "--age-h", "30", "--out", str(out), "--sample-id", "C1"])
    cli.main(["panel", "--mock", "--age-h", "80", "--out", str(out), "--model", str(model), "--rating", "4"])
    text = capsys.readouterr().out
    assert "prediction:" in text and "firm_f25" in text
    panel = pd.read_csv(out / "features_panel.csv")
    assert panel.loc[0, "baker_rating"] == 4 and panel.loc[0, "pred_freshness"] in ml.FRESHNESS_CLASSES
    tpa = sorted(out.glob("*_tpa.csv"))[0]
    relax = sorted(out.glob("*_relaxation.csv"))[0]
    cli.main(["features", str(tpa)])
    cli.main(["predict", "--model", str(model), "--recordings", str(tpa), str(relax)])
    assert '"freshness"' in capsys.readouterr().out
    cli.main(["rig", "--fake", "HOME", "POS?", "PRESS 3 2 0"])
    assert "samples" in capsys.readouterr().out
