"""Recorded-replay frame source for the live challenge loop (no hardware).

Replays REAL recorded GEN4 episodes (``timestamps_s`` / ``tactile_taxels`` /
``resultant_wrench`` ``.npz``) through the same interface as ``tactile_mapper._BoardWorker``,
so ``challenge_runner.run_paper_bag_challenge`` runs its unmodified per-frame contact
detection, tare, episode capture, inference, abstention, audio and Rerun logging on them.

Between episodes the source emits zero-force rest frames (a tared glove at rest) so the
runner sees a press and a release. By default time is virtual: ``clock()`` returns the
recorded timestamp of the frame the next ``snapshot()`` delivers, so a replay runs faster
than real time yet the runner sees the recorded 91 Hz timing exactly. ``realtime=True``
instead releases each frame at its recorded wall-clock time (for watching it in Rerun).
"""
from __future__ import annotations

import io
import json
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

TWO_FINGER_NAMES: Tuple[str, str] = ("Index-Tip", "Middle-Tip")
REPLAY_RATE_HZ = 91.0


@dataclass
class ReplayEpisode:
    episode_id: str
    truth: Optional[str]
    finger_names: List[str]
    timestamps_s: np.ndarray
    taxels: np.ndarray  # (T, F, N, 3)
    wrench: np.ndarray  # (T, F, 3)
    gen5_overlap: Optional[bool] = None


def _from_arrays(episode_id: str, truth: Optional[str], names: Sequence[str], data) -> ReplayEpisode:
    return ReplayEpisode(
        episode_id=episode_id,
        truth=truth,
        finger_names=[str(n) for n in names],
        timestamps_s=np.asarray(data["timestamps_s"], dtype=np.float64),
        taxels=np.asarray(data["tactile_taxels"]),
        wrench=np.asarray(data["resultant_wrench"], dtype=np.float64),
    )


def load_episode_npz(path: Path, *, truth: Optional[str] = None, finger_names: Optional[Sequence[str]] = None) -> ReplayEpisode:
    path = Path(path)
    meta_path = path.with_name(f"{path.stem}_meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    names = finger_names or meta.get("finger_names")
    if truth is None and meta.get("product_identity") and meta.get("freshness"):
        truth = f"{meta['product_identity']}|{meta['freshness']}"
    with np.load(path, allow_pickle=False) as d:
        n_f = int(d["resultant_wrench"].shape[1])
        return _from_arrays(path.stem, truth, names or [f"Finger-{i}" for i in range(n_f)], d)


def load_episode_from_zip(zip_path: Path, member: str, *, episode_id: str, truth: Optional[str], finger_names: Sequence[str]) -> ReplayEpisode:
    with zipfile.ZipFile(zip_path) as zf:
        raw = zf.read(member)
    with np.load(io.BytesIO(raw), allow_pickle=False) as d:
        return _from_arrays(episode_id, truth, finger_names, d)


def load_fixture_episodes(fixture_dir: Path) -> List[ReplayEpisode]:
    """Load the committed recorded fixtures in ``tests/fixtures/recorded_tactile``."""
    manifest = json.loads((Path(fixture_dir) / "manifest.json").read_text(encoding="utf-8"))
    return [
        load_episode_npz(Path(fixture_dir) / f["file"], truth=f["ground_truth_class"], finger_names=f["finger_names"])
        for f in manifest["fixtures"]
    ]


def select_fingers(ep: ReplayEpisode, names: Sequence[str]) -> ReplayEpisode:
    """Keep only ``names`` (in that order), e.g. Index+Middle to replay a 4F episode as the 2F glove."""
    missing = [n for n in names if n not in ep.finger_names]
    if missing:
        raise ValueError(f"episode {ep.episode_id} has no {missing} (has {ep.finger_names})")
    idx = [ep.finger_names.index(n) for n in names]
    return ReplayEpisode(
        ep.episode_id, ep.truth, list(names), ep.timestamps_s, ep.taxels[:, idx], ep.wrench[:, idx], ep.gen5_overlap
    )


class RecordedReplayBoard:
    """``_BoardWorker``-compatible source that steps one recorded frame per ``snapshot()``."""

    def __init__(
        self, episodes: Sequence[ReplayEpisode], *, rest_s: float = 1.0, board_idx: int = 0, realtime: bool = False
    ):
        if not episodes:
            raise ValueError("no episodes to replay")
        names = episodes[0].finger_names
        n_pts = int(episodes[0].taxels.shape[2])
        for ep in episodes:
            if ep.finger_names != names or int(ep.taxels.shape[2]) != n_pts:
                raise ValueError(f"episode {ep.episode_id} fingers {ep.finger_names} differ from {names}")
        self.port = "replay://recorded"
        self.board_idx = board_idx
        self.firmware = "RECORDED_REPLAY"
        self.modules: List[str] = list(names)
        self.point_counts: Dict[str, int] = {n: n_pts for n in names}
        self.error: Optional[BaseException] = None
        self.replay_exhausted = False
        # schedule[i] = (episode index or -1 for rest, frame index, virtual time)
        self._frames: List[Tuple[int, int, float]] = []
        self.windows: List[Tuple[str, Optional[str], float, float]] = []
        dt = 1.0 / REPLAY_RATE_HZ
        n_rest = max(1, int(round(rest_s * REPLAY_RATE_HZ)))
        t = 0.0
        for ei, ep in enumerate(episodes):
            for _ in range(n_rest):
                self._frames.append((-1, 0, t))
                t += dt
            ts = ep.timestamps_s - ep.timestamps_s[0]
            start = t
            for fi in range(len(ts)):
                self._frames.append((ei, fi, start + float(ts[fi])))
            t = start + float(ts[-1]) + dt
            self.windows.append((ep.episode_id, ep.truth, start, t))
        for _ in range(n_rest):
            self._frames.append((-1, 0, t))
            t += dt
        self._episodes = list(episodes)
        self._zero_dist = {n: [(0, 0, 0)] * n_pts for n in names}
        self._zero_forces = {n: (0.0, 0.0, 0.0) for n in names}
        self._last = (dict(self._zero_forces), dict(self._zero_dist))
        self._cursor = 0
        self.realtime = bool(realtime)
        self._wall_start: Optional[float] = None

    def open(self) -> "RecordedReplayBoard":
        return self

    def clock(self) -> float:
        """Virtual time of the frame the next ``snapshot()`` returns."""
        return self._frames[min(self._cursor, len(self._frames) - 1)][2]

    def snapshot(self, *, raise_on_error: bool = True):
        if self._cursor >= len(self._frames):
            self.replay_exhausted = True
            return len(self._frames), dict(self._zero_forces), dict(self._zero_dist)
        ei, fi, t_frame = self._frames[self._cursor]
        if self.realtime:
            now = time.monotonic()
            if self._wall_start is None:
                self._wall_start = now - t_frame
            if now - self._wall_start < t_frame:
                return self._cursor, *self._last
        self._cursor += 1
        if self._cursor >= len(self._frames):
            self.replay_exhausted = True
        if ei < 0:
            self._last = (dict(self._zero_forces), dict(self._zero_dist))
            return self._cursor, *self._last
        ep = self._episodes[ei]
        forces = {n: tuple(float(v) for v in ep.wrench[fi, k]) for k, n in enumerate(self.modules)}
        dist = {n: [tuple(int(v) for v in p) for p in ep.taxels[fi, k]] for k, n in enumerate(self.modules)}
        self._last = (forces, dist)
        return self._cursor, forces, dist

    def snapshot_faults(self) -> Tuple[str, ...]:
        return ()

    def close(self) -> None:
        pass


def replay_frame_sources(board: RecordedReplayBoard):
    """``(workers, finger_specs, finger_binding, n_pts_by_name)`` as ``_open_boards`` returns them."""
    specs = [(m, m.lower().replace("-", "_")) for m in board.modules]
    binding = {m: (board, m) for m in board.modules}
    return [board], specs, binding, dict(board.point_counts)


def assign_reveals_to_episodes(
    rows: Iterable[Dict], windows: Sequence[Tuple[str, Optional[str], float, float]], t0: float
) -> List[Dict]:
    """Match telemetry rows (``session_s`` = reveal time) to the episode replayed just before."""
    out = []
    for row in rows:
        t_abs = t0 + float(row["session_s"])
        match = None
        for ep_id, truth, start, end in windows:
            if start <= t_abs:
                match = (ep_id, truth)
        out.append({**row, "episode_id": match[0] if match else None, "truth": match[1] if match else None})
    return out
