"""
Canonical feature mapping utilities for CABINGUARD-ADI dataset adapters.

Extracts real signal/visual features into the 19-column CANONICAL_FEATURES
tensor (src/cabinguard/datasets/schema.py) using OpenCV 4.x/5.x compatible
spatial-temporal kinematics. Channels not present in a source dataset remain
np.nan until explicit multimodal synthesis or masking.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np

from .schema import CANONICAL_FEATURES, N_FEATURES, SampleProvenance

FEAT_IDX = {name: i for i, name in enumerate(CANONICAL_FEATURES)}


def _extract_gray_kinematics(
    small: np.ndarray,
    prev_gray: np.ndarray | None,
    prev_cy: float | None,
    prev_cx: float | None,
    target_fps: float = 30.0,
) -> tuple[np.ndarray, float, float]:
    row = np.full(N_FEATURES, np.nan, dtype=np.float64)
    roi = small[15:95, 35:125].astype(np.float64)
    weights = np.maximum(roi - np.percentile(roi, 25), 0.0) + 1e-6
    ys, xs = np.mgrid[0:roi.shape[0], 0:roi.shape[1]]
    cy = float(np.sum(ys * weights) / np.sum(weights)) / roi.shape[0]
    cx = float(np.sum(xs * weights) / np.sum(weights)) / roi.shape[1]

    row[FEAT_IDX["head_pitch"]] = (cy - 0.50) * 40.0
    row[FEAT_IDX["head_roll"]] = (cx - 0.50) * 25.0

    eye_band = roi[15:35, 20:70]
    lap_energy = float(np.mean(np.abs(np.diff(eye_band, axis=0))) + np.mean(np.abs(np.diff(eye_band, axis=1))))
    row[FEAT_IDX["eye_closure"]] = float(np.clip(1.0 - lap_energy / 35.0, 0.0, 1.0))

    if prev_cy is not None and prev_cx is not None:
        dy = (cy - prev_cy) * target_fps * 40.0
        dx = (cx - prev_cx) * target_fps * 25.0
        row[FEAT_IDX["head_velocity"]] = float(np.hypot(dx, dy))

    if prev_gray is not None:
        flow_mag = float(np.mean(np.abs(small.astype(np.float32) - prev_gray.astype(np.float32))))
        row[FEAT_IDX["gaze_stability"]] = flow_mag * 0.04

    return row, cy, cx


def extract_video_canonical_stream(
    video_path: Path,
    max_frames: int = 300,
    target_fps: float = 30.0,
) -> np.ndarray:
    """Extract lightweight visual kinematics from a real video file."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return np.full((0, N_FEATURES), np.nan, dtype=np.float64)

    rows = []
    prev_gray = None
    prev_cy = None
    prev_cx = None
    frame_idx = 0

    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (160, 120))
        row, cy, cx = _extract_gray_kinematics(small, prev_gray, prev_cy, prev_cx, target_fps=target_fps)
        prev_gray = small
        prev_cy, prev_cx = cy, cx
        rows.append(row)
        frame_idx += 1

    cap.release()
    if not rows:
        return np.full((0, N_FEATURES), np.nan, dtype=np.float64)

    arr = np.vstack(rows)
    ec = arr[:, FEAT_IDX["eye_closure"]]
    for i in range(len(arr)):
        w_slice = ec[max(0, i - 29) : i + 1]
        valid = w_slice[~np.isnan(w_slice)]
        if len(valid) > 0:
            arr[i, FEAT_IDX["perclos"]] = float(np.mean(valid > 0.65))
    return arr


def extract_image_canonical_vector(image_path: Path) -> np.ndarray:
    """Extract canonical feature vector from a single image file."""
    import cv2

    img = cv2.imread(str(image_path))
    if img is None:
        return np.full(N_FEATURES, np.nan, dtype=np.float64)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (160, 120))
    row, _, _ = _extract_gray_kinematics(small, None, None, None)
    return row


def save_interim_stream(
    output_dir: Path,
    sample_id: str,
    features: np.ndarray,
    provenance: SampleProvenance,
) -> Path:
    """Save canonical stream (.npz) and provenance (.json) to data/interim/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    provenance.validate()
    npz_path = output_dir / f"{sample_id}.npz"
    np.savez_compressed(npz_path, features=features.astype(np.float32))
    json_path = output_dir / f"{sample_id}_provenance.json"
    json_path.write_text(provenance.to_json(), encoding="utf-8")
    return npz_path
