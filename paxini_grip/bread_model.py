"""A small, physics-flavoured bread/dough simulator behind the mock sensor.

It is NOT a validated material model. It exists so the whole pipeline
(rig -> sensors -> sync -> features -> ML -> dashboard) can run without
hardware and produce curves with the right *shape* and the right *ordering*
(fresh < day-old < stale in firmness, etc.). Replace its constants with
numbers fitted to your own pilot presses once real data exists.

Ingredients, per sensor spot:
* power-law elastic crumb: F = F25 * (e / (0.25 h)) ** n
* one-term Prony viscoelasticity -> stress relaxation + hysteresis
* time-dependent height recovery (permanent set) -> TPA springiness
* second-cycle stiffness loss -> TPA cohesiveness
* optional brittle crust layer with fracture events -> force drops
* dough mode: soft, very viscous, proof-dependent spring-back (poke test)
Sensor effects: Gaussian noise, 0.1 N quantisation (paxini-sdk LSB),
uint8 Fz clamp, ~80 Hz frames with jitter, 52-taxel pressure spread.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .config import N_SENSORS, freshness_from_age
from .gen import active_profile
from .taxels import pad_center, taxel_xy

BREAD_TYPE_FACTOR = {
    "white_sandwich": 1.0,
    "roti_tawar": 1.0,      # Indonesian white loaf
    "banh_mi": 0.85,        # airy Vietnamese baguette crumb
    "baguette": 1.25,
    "brioche": 0.75,
    "wholemeal": 1.35,
    "sweet_bun": 0.8,
}


@dataclass
class SampleSpec:
    """Ground truth for one simulated sample (also used as metadata)."""

    sample_id: str = "mock-0001"
    product: str = "bread"            # "bread" | "dough"
    bread_type: str = "white_sandwich"
    age_h: float = 4.0
    thickness_mm: float = 25.0
    uniformity: float = 0.8           # 1 = perfectly even crumb, 0 = very uneven
    crust: bool = False               # pressing on the crust side
    proof: str = "proper"             # dough only: under | proper | over
    surface_mm: float = 40.0          # rig coordinate of the top surface
    seed: Optional[int] = None

    @property
    def freshness(self) -> str:
        return freshness_from_age(self.age_h)


@dataclass
class SpotParams:
    f25: float          # N at 25 % strain (first cycle)
    n_exp: float
    g1: float           # viscous fraction
    tau_relax: float    # s
    r_inst: float       # instantaneous height recovery fraction
    r_final: float      # long-term height recovery fraction
    tau_rec: float      # s
    coh: float          # second-cycle stiffness factor
    crust_k: float      # N/mm, 0 if no crust
    fracture_depths: List[float] = field(default_factory=list)


def staleness(age_h: float) -> float:
    """0 = oven-fresh, -> 1 fully staled (first-order retrogradation proxy)."""
    return 1.0 - math.exp(-max(age_h, 0.0) / 40.0)


def make_spot_params(spec: SampleSpec, rng: np.random.Generator, n_spots: int = N_SENSORS) -> List[SpotParams]:
    s = staleness(spec.age_h)
    loaf = float(rng.lognormal(0.0, 0.08))
    spot_cv = 0.03 + 0.22 * (1.0 - spec.uniformity)
    out = []
    for _ in range(n_spots):
        local = max(0.3, 1.0 + rng.normal(0.0, spot_cv))
        if spec.product == "dough":
            r_inst, r_final, tau_rec = {
                # (r_inst, r_final, tau_rec): dough has no instant spring-back;
                # the dent refills with time constant tau_rec.
                "under": (0.0, 0.98, 0.8),   # tight gluten: springs back fast & fully
                "proper": (0.0, 0.70, 4.0),  # slow, partial spring-back
                "over": (0.0, 0.25, 20.0),   # dent stays
            }[spec.proof]
            p = SpotParams(f25=0.35 * loaf * local, n_exp=1.2, g1=0.6, tau_relax=3.0,
                           r_inst=r_inst, r_final=r_final, tau_rec=tau_rec, coh=0.9, crust_k=0.0)
        else:
            k_type = BREAD_TYPE_FACTOR.get(spec.bread_type, 1.0)
            p = SpotParams(
                f25=k_type * (0.7 + 2.6 * s) * loaf * local,
                n_exp=1.5,
                g1=0.35 - 0.12 * s,
                tau_relax=1.5 + 2.0 * s,
                r_inst=0.88 - 0.18 * s + rng.normal(0, 0.01),
                r_final=0.97 - 0.12 * s,
                tau_rec=2.0 + 6.0 * s,
                coh=0.80 - 0.25 * s + rng.normal(0, 0.015),
                crust_k=0.0,
            )
            if spec.crust:
                # Crisp fresh crust: many small fractures. Older crust goes leathery.
                n_frac = int(rng.poisson(12.0 * (1.0 - s) + 2.0))
                p.crust_k = 0.9 * (1.0 - 0.5 * s)
                p.fracture_depths = sorted(rng.uniform(0.2, 5.0, size=n_frac).tolist())
        out.append(p)
    return out


class _SpotState:
    def __init__(self, p: SpotParams):
        self.p = p
        self.c_max = 0.0
        self.set_mm = 0.0
        self.unload_t: Optional[float] = None
        self.unload_cmax = 0.0
        self.loading = True
        self.damaged = False
        self.q = 0.0
        self.f_el_prev = 0.0
        self.frac_idx = 0
        self.crust_off = 0.0
        self.prev_p_rel = -1e9
        self.reloaded = False


class BreadModel:
    """Stateful simulator for N spots (one per fingertip) on one sample."""

    def __init__(self, spec: SampleSpec, n_sensors: int = N_SENSORS):
        self.spec = spec
        self.prof = active_profile()  # sensor generation fixed at construction
        self.n = n_sensors
        self.rng = np.random.default_rng(spec.seed)
        self.params = make_spot_params(spec, self.rng, n_sensors)
        self.state = [_SpotState(p) for p in self.params]
        self.h = spec.thickness_mm
        # Fixed per-taxel crumb texture (uneven crumb -> lumpy pressure map)
        tex_sigma = 0.08 + 0.5 * (1.0 - spec.uniformity)
        self.texture = self.rng.lognormal(0.0, tex_sigma, size=(n_sensors, self.prof.n_taxels))
        self.shear_bias = self.rng.normal(0, 0.04, size=(n_sensors, 2))
        self._xy = taxel_xy()
        self._c = pad_center()

    # -- elastic law -----------------------------------------------------------
    def _f_el(self, p: SpotParams, e: float, stiff: float) -> float:
        if e <= 0:
            return 0.0
        return stiff * p.f25 * (e / (0.25 * self.h)) ** p.n_exp

    def static_fz(self, pos_mm: float) -> np.ndarray:
        """Quasi-static resultant Fz per sensor at a rig position (no state change)."""
        e = pos_mm - self.spec.surface_mm
        return np.array([self._f_el(p, e, 1.0) for p in self.params])

    def _step_spot(self, st: _SpotState, t: float, pos: float, dt: float) -> float:
        p = st.p
        p_rel = pos - self.spec.surface_mm
        # loading/unloading transitions
        moving_up = p_rel < st.prev_p_rel - 1e-6
        if p_rel > st.c_max:
            st.c_max = p_rel
        if st.loading and moving_up and st.c_max > 0.05 and p_rel < st.c_max - 0.02:
            st.loading = False
            st.damaged = True
            st.unload_t = t
            st.unload_cmax = st.c_max
        elif not st.loading and p_rel > st.prev_p_rel + 1e-6:
            st.loading = True
            st.reloaded = True
            st.c_max = max(p_rel, 0.0)
        st.prev_p_rel = p_rel
        # height recovery (permanent set) after an unload
        if st.unload_t is not None:
            cm = st.unload_cmax
            slow = cm * (1 - p.r_final)
            fast = cm * (1 - p.r_inst)
            target = slow + (fast - slow) * math.exp(-(t - st.unload_t) / p.tau_rec)
            # the surface can't rise above the probe while in contact
            st.set_mm = target
        e = p_rel - st.set_mm
        if e <= 0:
            st.q = 0.0
            st.f_el_prev = 0.0
            return 0.0
        stiff = p.coh if st.reloaded else 1.0
        f_el = self._f_el(p, e, stiff)
        # crust layer with brittle fractures
        f_c = 0.0
        if p.crust_k > 0:
            while st.frac_idx < len(p.fracture_depths) and e >= p.fracture_depths[st.frac_idx] and st.loading:
                st.crust_off = e
                st.frac_idx += 1
            if st.frac_idx < len(p.fracture_depths) or e < 5.0:
                f_c = p.crust_k * max(0.0, e - st.crust_off)
        f_el += f_c
        # Prony viscoelastic term
        st.q += p.g1 * (f_el - st.f_el_prev) - st.q * dt / p.tau_relax
        st.f_el_prev = f_el
        return max(0.0, (1 - p.g1) * f_el + st.q)

    def simulate(self, t: np.ndarray, pos: np.ndarray, quantize: bool = True) -> Dict[str, np.ndarray]:
        """Advance the model over frame times ``t`` (s) and rig positions ``pos`` (mm).

        Returns fz/fx/fy arrays (n_frames, n_sensors) and taxels_fz
        (n_frames, n_sensors, n_taxels) in newtons.
        """
        n_f = len(t)
        fz = np.zeros((n_f, self.n))
        prev_t = t[0] if n_f else 0.0
        for k in range(n_f):
            dt = max(t[k] - prev_t, 1e-4)
            prev_t = t[k]
            for i, st in enumerate(self.state):
                fz[k, i] = self._step_spot(st, float(t[k]), float(pos[k]), dt)
        # taxel spread: Gaussian footprint widening with indentation
        e = np.clip(pos - self.spec.surface_mm, 0, None)
        sigma = np.clip(2.0 + 0.35 * e, 2.0, 6.0)
        d2 = ((self._xy - self._c) ** 2).sum(axis=1)  # (n_taxels,)
        w = np.exp(-d2[None, :] / (2 * sigma[:, None] ** 2))  # (n_f, n_taxels)
        w = w[:, None, :] * self.texture[None, :, :]
        w /= w.sum(axis=2, keepdims=True)
        noise = self.rng.normal(0, 0.03, size=fz.shape)
        fz_meas = fz + noise * (fz > 0.02)
        taxels = fz[:, :, None] * w + self.rng.normal(0, 0.01, size=w.shape)
        shear = fz[:, :, None] * self.shear_bias[None, :, :] + self.rng.normal(0, 0.02, size=(n_f, self.n, 2))
        out = {"fz": fz_meas, "fx": shear[:, :, 0], "fy": shear[:, :, 1], "taxels_fz": taxels, "fz_true": fz}
        if quantize:
            pr = self.prof
            for k in ("fz", "fx", "fy"):  # resultant: GEN3 0.1 N/LSB, GEN4 0.05 N/LSB
                out[k] = np.round(out[k] / pr.resultant_lsb_n) * pr.resultant_lsb_n
            out["taxels_fz"] = np.round(out["taxels_fz"] / pr.taxel_lsb_n) * pr.taxel_lsb_n
            out["fz"] = np.clip(out["fz"], 0, pr.fz_max_n)           # GEN3 uint8 Fz
            out["taxels_fz"] = np.clip(out["taxels_fz"], 0, 25.5)    # uint8 taxel Fz
            out["fx"] = np.clip(out["fx"], pr.shear_min_n, pr.shear_max_n)  # GEN3 int8 Fx/Fy
            out["fy"] = np.clip(out["fy"], pr.shear_min_n, pr.shear_max_n)
        return out


def frame_times(t0: float, t1: float, rng: np.random.Generator, hz: float = 80.0, jitter_s: float = 0.002) -> np.ndarray:
    """Sensor frame timestamps with jitter (real board: ~55-91 Hz)."""
    n = max(int((t1 - t0) * hz), 1)
    t = t0 + np.arange(n) / hz + rng.uniform(-jitter_s, jitter_s, size=n)
    return np.sort(np.clip(t, t0, t1))
