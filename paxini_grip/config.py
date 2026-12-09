"""Project-wide constants. Values marked ASSUMPTION need confirming on hardware."""

# ---- Sensor ------------------------------------------------------------------
SENSOR_MODEL = "PX6AX-GEN3-DP-S2015-Elite"
SENSOR_PART_CODE = "PXSR-STDDP03G"  # paxini-sdk registry key, 52 points
N_TAXELS = 52
N_SENSORS = 2  # press head: board 1 carries 2 fingertips (see BOARDS below)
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


# ---- Pass / fail thresholds (ASSUMPTION — calibrate on day 2 with baker ratings) ----
# Values are mean Fz per fingertip unless noted. Tune via the dashboard sidebar later.
PASS_FAIL = {
    "firmness": {"metric": "firm_f25", "lo": 0.2, "hi": 4.0, "unit": "N"},          # soft..firm crumb
    "stickiness": {"metric": "stick_peak_pull_n", "lo": 0.05, "hi": 1.5, "unit": "N"},  # pull-off
    "grip": {"metric": "grip_pressure_kpa", "lo": 0.5, "hi": 15.0, "unit": "kPa"},  # soft handling
    "poke": {"metric": "poke_springback", "lo": 0.25, "hi": 0.60, "unit": ""},      # proof band
}

# Contact area assumption for one capped fingertip (food-safe flat cap ~15 mm dia).
# P = F/A. Without cap the dome area is smaller — measure and update.
FINGERTIP_AREA_M2 = 1.77e-4  # pi*(0.0075 m)^2 ≈ 1.77 cm²

# ---- Six-tip layout: 3 GEN4 boards x 2 fingertips (Paxini delivery, Dec 2026) ----
# role: press = Z-axis press head, grip = servo pinch gripper, probe = handheld baker probe.
# Ports are ASSUMPTIONS (Linux names); override with hardware/boards.json or the
# PAXINI_BOARDS env var (path to a JSON file with the same shape).
BOARDS = [
    {"name": "board1", "role": "press", "port": "/dev/ttyUSB1", "tips": ["press-L", "press-R"]},
    {"name": "board2", "role": "grip", "port": "/dev/ttyUSB2", "tips": ["jaw-L", "jaw-R"]},
    {"name": "board3", "role": "probe", "port": "/dev/ttyUSB3", "tips": ["probe-A", "probe-B"]},
]
TIPS_PER_BOARD = 2

# ---- Gripper (board 2) ----
GRIP_MAX_WIDTH_MM = 60.0       # ASSUMPTION: parallel-jaw kit opening, matches firmware gripper.h
GRIP_SPEED_MM_S = 2.0          # ~30 deg/s servo ramp
SQUEEZE_FORCE_LIMIT_N = 3.0    # host sends GHOLD when mean jaw Fz reaches this
SQUEEZE_HOLD_S = 2.0

# ---- Vision (USB UVC camera above the platform) ----
CAMERA_INDEX = 0
CAMERA_RES = (1920, 1080)
MM_PER_PX = 0.12               # ASSUMPTION: ~230 mm field of view over 1920 px at ~250 mm height; calibrate with a ruler

PASS_FAIL.update({
    "aacc": {"metric": "aacc_f25", "lo": 0.2, "hi": 1.2, "unit": "N"},  # per tip; ~fresh..1-day (simulation)
    "squeeze": {"metric": "squeeze_stiffness_n_mm", "lo": 0.05, "hi": 1.5, "unit": "N/mm"},
    "probe": {"metric": "probe_peak_n", "lo": 0.3, "hi": 8.0, "unit": "N"},
})
# Vision bands (ASSUMPTION — calibrate with bakers' "good loaf" photos)
VISION_PASS_FAIL = {
    "crust_colour": {"metric": "vis_browning_index", "lo": 40.0, "hi": 110.0, "unit": "BI"},
    "crumb": {"metric": "vis_cell_area_cv", "lo": 0.0, "hi": 0.85, "unit": "CV"},
    "porosity": {"metric": "vis_porosity", "lo": 0.05, "hi": 0.45, "unit": ""},
    "shape": {"metric": "vis_aspect", "lo": 1.2, "hi": 2.6, "unit": "W/H"},
}
