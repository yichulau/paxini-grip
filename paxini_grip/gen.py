"""Sensor-generation profiles (PaXini PX-6AX GEN3 vs GEN4) and the active-generation switch.

Everything that depends on the sensor generation (taxel count, force scale, the
default press-rig fingertip) reads it from :func:`active_profile`, which the CLI
sets from ``--sensor-gen {3,4}``.

Evidence level of every GEN4 number is recorded in ``GEN4_FACTS`` and written up
in ``docs/gen4_notes.md``. Short version: the 85-taxel layout, the
resultant-force register (20050, int16 x3, 0.05 N/LSB) and the SPI read/CRC8
framing were reverse-documented by a third party who has a real GEN4
DP-S2015-Elite (m-va/EnchantingHand). The GEN4 *UART* framing and baud rate
used by the USB boards are **not** publicly documented -- assumed equal to GEN3
(921600 8N1, ``55 AA`` fin_master frames) until ``paxini-grip sniff`` says otherwise.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Dict, Iterator, Optional


@dataclass(frozen=True)
class GenProfile:
    gen: int
    model: str                  # default fingertip model for the press rig
    part_code: str              # vendor part code ("" = unknown)
    n_taxels: int
    resultant_lsb_n: float      # N per count of the resultant Fx/Fy/Fz
    taxel_lsb_n: float          # N per count of one taxel
    fz_max_n: float             # upper clamp of Fz in the mock
    shear_min_n: float
    shear_max_n: float
    resultant_addr: int         # register of the resultant force (fin_master / SPI address space)
    resultant_len: int          # bytes
    baud: int
    verified: bool              # True = confirmed on real hardware by us or the paxini-sdk author


GEN3 = GenProfile(
    gen=3, model="PX6AX-GEN3-DP-S2015-Elite", part_code="PXSR-STDDP03G", n_taxels=52,
    resultant_lsb_n=0.1, taxel_lsb_n=0.1, fz_max_n=25.5, shear_min_n=-12.8, shear_max_n=12.7,
    resultant_addr=0x03F0, resultant_len=3, baud=921600, verified=True,
)

# GEN4 DP-S2015-Elite. High-Speed board (ADAPTER_FW02.40, 2x85 taxels @ ~91 Hz) verified 11 Dec 2026.
GEN4 = GenProfile(
    gen=4, model="PX6AX-GEN4-DP-S2015-Elite", part_code="", n_taxels=85,
    resultant_lsb_n=0.05, taxel_lsb_n=0.1, fz_max_n=25.0, shear_min_n=-10.0, shear_max_n=10.0,
    resultant_addr=20050, resultant_len=6, baud=921600, verified=True,
)

PROFILES: Dict[int, GenProfile] = {3: GEN3, 4: GEN4}

# field -> (status, note). status: CONFIRMED (verified on our bench), CONFIRMED-3P (third-party hardware report),
# VENDOR (vendor page), ASSUMED (copied from GEN3, no GEN4 evidence), UNKNOWN
GEN4_FACTS: Dict[str, tuple] = {
    "n_taxels": ("CONFIRMED", "85 per tip on Ring-Tip & Little-Tip via ADAPTER_FW02.40 (verified 11 Dec 2026)"),
    "resultant_register": ("CONFIRMED-3P", "addr 20050 on SPI; High-Speed board auto-push decoded cleanly by paxini-sdk"),
    "taxel_register": ("CONFIRMED-3P", "addr 1038, 255 bytes = 85 x (Fx int8, Fy int8, Fz uint8) -- same address as GEN3"),
    "taxel_scale": ("ASSUMED", "0.1 N/LSB as GEN3; verify with known 100g/200g mass on bench"),
    "spi_framing": ("CONFIRMED-3P", "mode 3, MSB first, read 0xFB addr16 len16, status+data+CRC8; zero = write 0x79 addr 3 value 1"),
    "uart_framing": ("CONFIRMED", "High-Speed board ADAPTER_FW02.40 talks GEN3 auto-push framing via paxini-sdk @ 921600 8N1"),
    "baud": ("CONFIRMED", "921600 baud (verified 11 Dec 2026 on /dev/cu.usbmodem*)"),
    "output_rate": ("CONFIRMED", "~91 Hz auto-push over USB CDC-ACM 28E9:018A (455 frames / 5.0 s verified 11 Dec 2026)"),
    "sensor_model_taxels_other": ("UNKNOWN", "only DP-S2015-Elite (85) and GR-M2824-Gripper (135) known"),
    "usb_board_protocol": ("CONFIRMED", "Paxini__Adapter 28E9:018A (ADAPTER_FW02.40) works out of the box with paxini-sdk HighSpeedHandBoard"),
}

_active: GenProfile = GEN3


def active_profile() -> GenProfile:
    return _active


def get_profile(gen) -> GenProfile:
    try:
        return PROFILES[int(gen)]
    except (KeyError, ValueError, TypeError):
        raise ValueError(f"unsupported sensor generation {gen!r}; use 3 or 4") from None


def set_generation(gen) -> GenProfile:
    """Select the active sensor generation (3 or 4). Returns the profile."""
    global _active
    _active = get_profile(gen)
    return _active


@contextlib.contextmanager
def generation(gen) -> Iterator[GenProfile]:
    """Temporarily switch generation (tests / scripts)."""
    prev = _active.gen
    try:
        yield set_generation(gen)
    finally:
        set_generation(prev)


def n_taxels() -> int:
    return _active.n_taxels
