"""paxini_grip — In-house Python SDK for PaXini PX-6AX GEN3 (verified) and GEN4 (experimental) Tactile Sensors,
plus the press-rig bread QA toolkit.

GEN4: ``gen`` (generation profiles / ``--sensor-gen``), ``sniff`` (raw capture + protocol identification),
``mock_gen4`` (simulated device). See docs/gen4_notes.md for what is confirmed vs assumed.

SDK layer (zero third-party SDK deps): protocol, transport, boards, tare,
registry, recorder, cli (``list``/``sensors``/``smoke``/``record``).

Press-rig QA layer (imported on demand, needs pandas/scikit-learn):
config, taxels, bread_model (simulator), sensor (readers for paxini-sdk *or*
the in-house SDK, plus mock), rig (press-rig serial control + mock), sync,
logging_io, qa_protocols, features, ml, session, dashboard.
"""

from .boards import HandFrame, HighSpeedBoard, MockBreadBoard, ModuleReading, SerialBoard
from .exceptions import (
    ChecksumError,
    DeviceError,
    FrameError,
    PaxiniError,
    TransportTimeoutError,
)
from .protocol import (
    AUTO_PUSH_HEAD,
    DEFAULT_BAUDRATE,
    FORCE_SCALE_N,
    MODULE_NAMES,
    REQ_HEAD,
    RESP_HEAD,
    AutoPushLayout,
    build_fin_request,
    build_hs_calibrate_frame,
    build_hs_request,
    compute_lrc,
    verify_lrc,
)
from .gen import active_profile, set_generation
from .recorder import replay_csv, save_hand_frames_csv
from .registry import SensorSpec, list_sensors, lookup_by_point_count, lookup_sensor
from .tare import SoftwareTare
from .transport import InMemoryTransport, PortInfo, SerialTransport, list_ports

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_BAUDRATE",
    "FORCE_SCALE_N",
    "MODULE_NAMES",
    "AutoPushLayout",
    "ChecksumError",
    "DeviceError",
    "FrameError",
    "HandFrame",
    "HighSpeedBoard",
    "InMemoryTransport",
    "MockBreadBoard",
    "ModuleReading",
    "PaxiniError",
    "PortInfo",
    "SensorSpec",
    "SerialBoard",
    "SerialTransport",
    "SoftwareTare",
    "TransportTimeoutError",
    "active_profile",
    "build_fin_request",
    "build_hs_calibrate_frame",
    "build_hs_request",
    "compute_lrc",
    "list_ports",
    "list_sensors",
    "lookup_by_point_count",
    "lookup_sensor",
    "replay_csv",
    "save_hand_frames_csv",
    "set_generation",
    "verify_lrc",
]
