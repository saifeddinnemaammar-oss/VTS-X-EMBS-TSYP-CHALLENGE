"""
Causal Temporal Engine for CABINGUARD-ADI.

Rolling causal window W = 3.0 s (90 frames at 30 Hz).
Classifies each feature trajectory as:
  - TRANSIENT: brief excursion above ELEVATED (|z| >= 2.0)
  - PERSISTENT: >80% of valid frames in W above ELEVATED (|z| >= 2.0)
  - WORSENING: positive rate of change in |z| (dz/dt > 0) with elevated evidence
  - NORMAL: no elevated excursion
"""
from __future__ import annotations
from collections import deque
from enum import Enum
import numpy as np

WINDOW_SECONDS: float = 3.0
DEFAULT_FPS: float = 30.0
DEFAULT_WINDOW_FRAMES: int = int(WINDOW_SECONDS * DEFAULT_FPS)  # 90 frames at 30 Hz
PERSISTENT_FRACTION: float = 0.80
ELEVATED_Z_THRESHOLD: float = 2.0


class TrajectoryState(str, Enum):
    NORMAL = "NORMAL"
    TRANSIENT = "TRANSIENT"
    PERSISTENT = "PERSISTENT"
    WORSENING = "WORSENING"


def classify_trajectory_window(
    z_window: np.ndarray,
    dt: float = 1.0 / DEFAULT_FPS,
    elevated_threshold: float = ELEVATED_Z_THRESHOLD,
    persistent_fraction: float = PERSISTENT_FRACTION,
) -> tuple[TrajectoryState, float]:
    """
    Classify a 1D rolling causal z-score window (shape (L,)).

    Returns (TrajectoryState, slope_dz_dt).
    """
    arr = np.asarray(z_window, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    if len(valid) == 0:
        return TrajectoryState.NORMAL, 0.0

    abs_z = np.abs(valid)
    frac_elevated = float(np.mean(abs_z >= elevated_threshold))

    slope = 0.0
    if len(abs_z) >= 3:
        t = np.arange(len(abs_z), dtype=np.float64) * dt
        t_centered = t - t.mean()
        denom = float(np.dot(t_centered, t_centered))
        if denom > 1e-12:
            slope = float(np.dot(t_centered, abs_z - abs_z.mean()) / denom)

    if frac_elevated > persistent_fraction:
        return TrajectoryState.PERSISTENT, slope

    if slope > 0.05 and frac_elevated >= 0.25:
        return TrajectoryState.WORSENING, slope

    if frac_elevated > 0.0:
        return TrajectoryState.TRANSIENT, slope

    return TrajectoryState.NORMAL, slope


class CausalTemporalEngine:
    """
    Streaming causal rolling-window temporal classifier.
    Maintains a fixed-length deque of W = 3.0 s (90 frames at 30 Hz) per feature.
    """

    def __init__(
        self,
        n_features: int = 19,
        window_seconds: float = WINDOW_SECONDS,
        fps: float = DEFAULT_FPS,
    ):
        self.n_features = n_features
        self.window_seconds = window_seconds
        self.fps = fps
        self.window_frames = max(3, int(round(window_seconds * fps)))
        self.dt = 1.0 / fps
        self._buffer: deque[np.ndarray] = deque(maxlen=self.window_frames)

    def reset(self) -> None:
        self._buffer.clear()

    def update(self, z_vector: np.ndarray) -> dict:
        """
        Push one causal z-score frame (shape (n_features,)) and classify
        per-feature and overall multimodal trajectory.
        """
        z_arr = np.asarray(z_vector, dtype=np.float64)
        self._buffer.append(z_arr.copy())
        mat = np.vstack(list(self._buffer))  # (T_cur, n_features)

        per_feature_states: list[TrajectoryState] = []
        slopes = np.zeros(self.n_features, dtype=np.float64)

        for idx in range(min(self.n_features, mat.shape[1])):
            st, sl = classify_trajectory_window(mat[:, idx], dt=self.dt)
            per_feature_states.append(st)
            slopes[idx] = sl

        # Aggregate overall trajectory priority: PERSISTENT > WORSENING > TRANSIENT > NORMAL
        if any(s == TrajectoryState.PERSISTENT for s in per_feature_states):
            overall = TrajectoryState.PERSISTENT
        elif any(s == TrajectoryState.WORSENING for s in per_feature_states):
            overall = TrajectoryState.WORSENING
        elif any(s == TrajectoryState.TRANSIENT for s in per_feature_states):
            overall = TrajectoryState.TRANSIENT
        else:
            overall = TrajectoryState.NORMAL

        return {
            "overall_trajectory": overall,
            "per_feature_states": per_feature_states,
            "slopes": slopes,
            "window_fill": len(self._buffer),
            "window_capacity": self.window_frames,
        }
