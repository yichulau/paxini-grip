"""Project-wide constants. Values marked ASSUMPTION need confirming on hardware."""

# ---- Sensor ------------------------------------------------------------------
SENSOR_MODEL = "PX6AX-GEN3-DP-S2015-Elite"
SENSOR_PART_CODE = "PXSR-STDDP03G"  # paxini-sdk registry key, 52 points
N_TAXELS = 52
N_SENSORS = 3
FORCE_LSB_N = 0.1  # paxini-sdk: 0.1 N per count on every axis
SENSOR_BAUD = 921600  # HighSpeedHandBoard.DEFAULT_BAUDRATE

# ASSUMPTION: which High-Speed board module slots the three fingertips are
# plugged into. paxini-sdk names modules from registers.MODULE_NAMES. If None,
# the reader uses the first three *active* modules the board reports.
DEFAULT_MODULES = None  # e.g. ["Thumb-Tip", "Index-Tip", "Middle-Tip"]

# ---- Rig ---------------------------------------------------------------------
RIG_BAUD = 115200
RIG_STREAM_HZ = 100
LEAD_MM_PER_REV = 8.0

# ---- Protocol defaults ---------------------------------------------------------
SAMPLE_THICKNESS_MM = 25.0      # AACC 74-09: 25 mm (2 x 12.5 mm slices)
TEST_SPEED_MM_S = 1.7           # AACC 74-09 test speed (100 mm/min)
PRE_TRAVEL_MM = 2.0             # start this far above the detected surface
CONTACT_THRESHOLD_N = 0.1       # one LSB on the summed Fz
FIRMNESS_STRAIN = 0.25          # AACC: force at 25 % compression
TPA_STRAIN = 0.40
TPA_PAUSE_S = 5.0
RELAX_HOLD_S = 10.0

FRESHNESS_CLASSES = ["fresh", "day_old", "stale"]


def freshness_from_age(age_h: float) -> str:
    """Label rule used for mock data and baker data (<24 h, 24-48 h, >48 h)."""
    if age_h < 24:
        return "fresh"
    if age_h < 48:
        return "day_old"
    return "stale"
