"""Custom exception hierarchy for paxini_grip."""

from __future__ import annotations

from typing import Optional


class PaxiniError(Exception):
    """Base error for all PaXini SDK operations."""


class FrameError(PaxiniError):
    """Raised when a wire frame is malformed, truncated, or has an unexpected header."""


class ChecksumError(FrameError):
    """Raised when an LRC checksum check fails."""


class DeviceError(PaxiniError):
    """Raised when the PaXini communication board returns a non-zero error code."""

    def __init__(self, message: str, code: Optional[int] = None) -> None:
        super().__init__(message)
        self.code = code


class TransportTimeoutError(PaxiniError):
    """Raised when the serial transport times out waiting for a frame."""
