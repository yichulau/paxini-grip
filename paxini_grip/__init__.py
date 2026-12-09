"""paxini_grip — In-house Python SDK for PaXini PX-6AX GEN3 Tactile Sensors."""

from .boards import Gen4SerialBoard, HandFrame, HighSpeedBoard, MockBreadBoard, ModuleReading, SerialBoard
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
    GEN4_ADDR_RESULTANT,
    GEN4_RESULTANT_SCALE_N,
    MODULE_NAMES,
    REQ_HEAD,
    RESP_HEAD,
    AutoPushLayout,
    build_fin_request,
    build_hs_calibrate_frame,
    build_hs_request,
    compute_lrc,
    decode_gen4_resultant_6bytes,
    verify_lrc,
)
from .recorder import replay_csv, save_hand_frames_csv
from .registry import SensorSpec, list_sensors, lookup_by_point_count, lookup_sensor
from .tare import SoftwareTare
from .transport import InMemoryTransport, PortInfo, SerialTransport, list_ports

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "AUTO_PUSH_HEAD",
    "DEFAULT_BAUDRATE",
    "FORCE_SCALE_N",
    "GEN4_ADDR_RESULTANT",
    "GEN4_RESULTANT_SCALE_N",
    "MODULE_NAMES",
    "REQ_HEAD",
    "RESP_HEAD",
    "AutoPushLayout",
    "ChecksumError",
    "DeviceError",
    "FrameError",
    "Gen4SerialBoard",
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
    "build_fin_request",
    "build_hs_calibrate_frame",
    "build_hs_request",
    "compute_lrc",
    "decode_gen4_resultant_6bytes",
    "list_ports",
    "list_sensors",
    "lookup_by_point_count",
    "lookup_sensor",
    "replay_csv",
    "save_hand_frames_csv",
    "verify_lrc",
]
