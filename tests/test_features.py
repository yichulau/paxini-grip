import math

import numpy as np
import pytest

from paxini_grip.features import count_drops, proof_call


def test_firmness_orders_by_age(run_mock):
    f = [run_mock("firmness", age_h=a).features["firm_f25"] for a in (3, 30, 80)]
    assert f[0] < f[1] < f[2]
    assert 0.4 < f[0] < 1.5 and f[2] > 2.0  # fingertip-scale forces


def test_tpa_parameters(run_mock):
    fresh = run_mock("tpa", age_h=3).features
    stale = run_mock("tpa", age_h=90).features
    for k in ("tpa_springiness", "tpa_cohesiveness", "tpa_resilience"):
        assert 0 < fresh[k] <= 1.05 and 0 < stale[k] <= 1.05
        assert fresh[k] > stale[k], k
    assert stale["tpa_hardness"] > fresh["tpa_hardness"]
    assert fresh["tpa_chewiness"] == pytest.approx(
        fresh["tpa_hardness"] * fresh["tpa_cohesiveness"] * fresh["tpa_springiness"])


def test_relaxation(run_mock):
    f = run_mock("relaxation", age_h=5).features
    assert 5 < f["relax_pct"] < 60
    assert 0.2 < f["relax_tau_s"] < 8
    assert not math.isnan(f["relax_f25"])


def test_uniformity_detects_uneven_crumb(run_mock):
    even = run_mock("uniformity", uniformity=1.0, seed=11).features
    uneven = run_mock("uniformity", uniformity=0.2, seed=11).features
    assert uneven["unif_sensor_cv"] > even["unif_sensor_cv"]
    assert even["unif_tax_active"] >= 1


def test_crust_drop_count(run_mock):
    crisp = np.mean([run_mock("crust", age_h=2, crust=True, seed=s).features["crust_drops"] for s in range(3)])
    soft = np.mean([run_mock("crust", age_h=70, crust=True, seed=s).features["crust_drops"] for s in range(3)])
    crumb_only = run_mock("crust", age_h=2, crust=False).features["crust_drops"]
    assert crisp > soft > crumb_only
    assert crumb_only <= 1


@pytest.mark.parametrize("proof,expected", [("under", "under-proofed"), ("proper", "proofed"), ("over", "over-proofed")])
def test_poke_proof_call(run_mock, proof, expected):
    f = run_mock("poke", product="dough", proof=proof, thickness_mm=40).features
    assert proof_call(f["poke_springback"]) == expected


def test_count_drops():
    f = np.array([0, 0.2, 0.4, 0.1, 0.3, 0.5, 0.5, 0.2, 0.6])
    assert len(count_drops(f, 0.2)) == 2
