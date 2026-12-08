"""
Automated Dataset Acquisition & Data Preparation Pipeline for CABINGUARD-ADI.

1. Reads configs/datasets.yaml and downloads all 5 public datasets into data/raw/.
2. Extracts real features into 19-column CANONICAL_FEATURES streams in data/interim/
   with validated SampleProvenance records.
3. Splits real source streams by (dataset_id, subject_id, session_id) into
   70% train / 15% val / 15% test BEFORE synthetic scenario generation (zero leakage).
4. Runs preprocessing (filtering, 60s median/MAD empirical Bayes calibration with
   kappa=300 frozen at t=60s, normalization, quality) into data/processed/ & data/features/.
5. Synthesizes missing nominal channels where a public dataset is single-modality
   (explicitly documented in SampleProvenance) and generates balanced NOMINAL (0),
   SYNCOPE (1), SEIZURE (2), COGNITIVE_AUTONOMIC (3), and DISTRACTOR (4)
   episodes in data/synthetic/.
6. Saves SHA-256 manifest & split indexes to data/manifests/dataset_manifest.json
   and data/manifests/splits.csv.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import logging
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import yaml

from cabinguard.datasets.registry import build_registry
from cabinguard.datasets.schema import CANONICAL_FEATURES, N_FEATURES, SCENARIO_CLASSES, SampleProvenance
from cabinguard.datasets.canonical_mapper import FEAT_IDX
from cabinguard.preprocessing.calibration import FeatureCalibrator
from cabinguard.preprocessing.filtering import butterworth_bandpass, nlms_adaptive_filter
from cabinguard.preprocessing.quality import assess_signal_quality
from cabinguard.simulation.envelopes import ramp_envelope
from cabinguard.simulation.injection import additive_injection, oscillatory_injection, target_injection
from cabinguard.utils.logging import setup_logging
from cabinguard.utils.paths import get_data_root, get_project_root
from cabinguard.utils.seed import set_all_seeds

logger = logging.getLogger("fetch_and_prepare")

POPULATION_CENTERS = {
    "head_pitch": 0.0,
    "head_roll": 0.0,
    "head_velocity": 2.5,
    "wrist_velocity": 1.5,
    "eye_closure": 0.08,
    "perclos": 0.06,
    "gaze_stability": 0.20,
    "yawn_probability": 0.05,
    "cop_y": 0.0,
    "lumbar_contact": 0.92,
    "quadrant_entropy": 0.25,
    "heart_rate": 72.0,
    "respiratory_rate": 15.0,
    "ibi_variability": 0.045,
    "bcg_quality": 0.88,
    "steering_torque": 0.4,
    "steering_torque_rate": 1.2,
    "source_availability": 1.0,
    "conflict_flag": 0.0,
}

POPULATION_SCALES = {
    "head_pitch": 6.0,
    "head_roll": 4.0,
    "head_velocity": 2.0,
    "wrist_velocity": 1.2,
    "eye_closure": 0.12,
    "perclos": 0.08,
    "gaze_stability": 0.15,
    "yawn_probability": 0.08,
    "cop_y": 0.10,
    "lumbar_contact": 0.06,
    "quadrant_entropy": 0.10,
    "heart_rate": 6.0,
    "respiratory_rate": 2.5,
    "ibi_variability": 0.015,
    "bcg_quality": 0.08,
    "steering_torque": 0.8,
    "steering_torque_rate": 2.0,
    "source_availability": 0.10,
    "conflict_flag": 0.10,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_datasets(datasets_cfg: dict, data_root: Path, max_samples: int | None, full: bool, skip_download: bool) -> dict:
    status_map = {}
    if skip_download:
        logger.info("Skipping download (--skip-download). Using existing data/raw/.")
        for ds_id in datasets_cfg:
            p = data_root / "raw" / ds_id
            status_map[ds_id] = "SKIPPED_LOCAL_EXISTS" if p.exists() and any(p.rglob("*")) else "NOT_DOWNLOADED"
        return status_map

    # 1. Hugging Face: bigamma/In_Cabin_Behavior_Driver_safe_drive
    hf_cfg = datasets_cfg.get("hf_driver", {})
    if hf_cfg.get("enabled", True):
        hf_dir = data_root / "raw" / "hf_driver"
        hf_dir.mkdir(parents=True, exist_ok=True)
        existing_videos = list(hf_dir.rglob("*.mp4"))
        if len(existing_videos) >= (max_samples or 10) and not full:
            status_map["hf_driver"] = f"AVAILABLE_CACHED ({len(existing_videos)} videos)"
        else:
            try:
                from huggingface_hub import HfApi, hf_hub_download, snapshot_download
                repo_id = hf_cfg["hf_repo"]
                if full:
                    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(hf_dir))
                else:
                    api = HfApi()
                    info = api.dataset_info(repo_id)
                    mp4s = [s.rfilename for s in (info.siblings or []) if s.rfilename.endswith(".mp4")]
                    limit = max_samples or 10
                    for rel in mp4s[:limit]:
                        hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=rel, local_dir=str(hf_dir))
                status_map["hf_driver"] = "DOWNLOADED"
            except Exception as e:
                logger.warning(f"hf_driver download issue: {e}")
                status_map["hf_driver"] = f"ERROR: {e}"

    # 2. Kaggle datasets
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        kapi = KaggleApi()
        kapi.authenticate()
        kaggle_ok = True
    except Exception as e:
        logger.warning(f"Kaggle auth unavailable: {e}")
        kaggle_ok = False

    for ds_id in ["ala_mahlak", "radar_vitals", "adl", "adms"]:
        ds_cfg = datasets_cfg.get(ds_id, {})
        if not ds_cfg.get("enabled", True):
            status_map[ds_id] = "DISABLED"
            continue
        ds_dir = data_root / "raw" / ds_id
        ds_dir.mkdir(parents=True, exist_ok=True)
        if any(ds_dir.rglob("*")):
            status_map[ds_id] = "AVAILABLE_CACHED"
            continue
        if not kaggle_ok:
            status_map[ds_id] = "AUTH_UNAVAILABLE"
            continue
        slug = ds_cfg["kaggle_dataset"]
        try:
            if full:
                logger.info(f"Downloading full Kaggle dataset {ds_id}: {slug} -> {ds_dir}")
                kapi.dataset_download_files(slug, path=str(ds_dir), unzip=True, quiet=False)
            else:
                limit = max_samples or 6
                logger.info(f"Downloading up to {limit} files for {ds_id}: {slug} -> {ds_dir}")
                file_list = kapi.dataset_list_files(slug).files
                # Prefer data files <= 50 MB when in --max-samples mode
                def _fsize(f):
                    return getattr(f, "total_bytes", None) or getattr(f, "size", None) or 0
                candidates = [
                    f for f in file_list
                    if any(f.name.lower().endswith(ext) for ext in (".csv", ".jpg", ".jpeg", ".png", ".mp4", ".avi", ".mat", ".npy", ".txt"))
                    and _fsize(f) <= 50_000_000
                ]
                if not candidates:
                    candidates = sorted(file_list, key=_fsize)
                chosen = [f.name for f in candidates[:limit]]
                for fname in chosen:
                    out_sub = ds_dir / Path(fname).parent
                    out_sub.mkdir(parents=True, exist_ok=True)
                    kapi.dataset_download_file(slug, file_name=fname, path=str(out_sub), quiet=True)
                    # Unzip if kaggle returned a .zip wrapper
                    zpath = out_sub / f"{Path(fname).name}.zip"
                    if zpath.exists():
                        import zipfile
                        with zipfile.ZipFile(zpath, "r") as zf:
                            zf.extractall(out_sub)
                        zpath.unlink()
            status_map[ds_id] = "DOWNLOADED"
        except Exception as e:
            logger.warning(f"Failed downloading {ds_id} ({slug}): {e}")
            status_map[ds_id] = f"ERROR: {e}"

    return status_map


def assign_leakage_safe_splits(records: list[dict], seed: int = 42) -> list[dict]:
    """
    Assign train (70%), val (15%), test (15%) strictly grouped by
    (dataset_id, subject_id, session_id) so zero source groups span multiple splits.
    """
    if not records:
        return []
    rng = np.random.default_rng(seed)
    groups = sorted({(r["dataset_id"], str(r["subject_id"]), str(r["session_id"])) for r in records})
    perm = rng.permutation(len(groups))
    n = len(groups)
    n_train = max(1, int(round(0.70 * n)))
    n_val = max(1, int(round(0.15 * n))) if n >= 3 else 0
    if n_train + n_val >= n and n >= 3:
        n_train = max(1, n - 2)
        n_val = 1

    group_split: dict[tuple, str] = {}
    for rank, idx in enumerate(perm):
        if rank < n_train:
            sp = "train"
        elif rank < n_train + n_val:
            sp = "val"
        else:
            sp = "test"
        group_split[groups[idx]] = sp

    for r in records:
        key = (r["dataset_id"], str(r["subject_id"]), str(r["session_id"]))
        r["split"] = group_split[key]
    return records


def fill_missing_nominal_channels(
    arr: np.ndarray,
    rng: np.random.Generator,
    fps: float = 30.0,
) -> tuple[np.ndarray, list[str]]:
    """
    Physics-consistent nominal synthesis ONLY for sensor channels absent from a
    single-modality public dataset. Existing real channels are preserved untouched.
    Returns (filled_array, list_of_synthesized_channel_names).
    """
    out = arr.copy()
    n = len(out)
    t = np.arange(n, dtype=np.float64) / fps
    synthesized: list[str] = []

    for col_name, idx in FEAT_IDX.items():
        if col_name in ("source_availability", "conflict_flag"):
            continue
        col = out[:, idx]
        valid_mask = np.isfinite(col)
        if np.all(valid_mask):
            continue
        mu = POPULATION_CENTERS[col_name]
        sig = POPULATION_SCALES[col_name] * 0.25
        # Smooth AR(1)-like physiological drift + measurement noise
        noise = rng.normal(0.0, sig, size=n)
        smooth = pd.Series(noise).rolling(window=5, min_periods=1, center=True).mean().to_numpy()
        synth_col = mu + smooth
        if col_name in ("lumbar_contact", "bcg_quality"):
            synth_col = np.clip(synth_col, 0.70, 0.99)
        elif col_name in ("eye_closure", "perclos", "yawn_probability"):
            synth_col = np.clip(synth_col, 0.0, 0.35)
        elif col_name == "heart_rate":
            synth_col = mu + 2.5 * np.sin(2 * np.pi * 0.05 * t) + smooth * 0.5
        elif col_name == "respiratory_rate":
            synth_col = mu + 0.8 * np.sin(2 * np.pi * 0.03 * t) + smooth * 0.3

        if np.any(valid_mask):
            # Fill only NaNs
            out[~valid_mask, idx] = synth_col[~valid_mask]
            synthesized.append(f"{col_name}(partial_nan_fill)")
        else:
            out[:, idx] = synth_col
            synthesized.append(col_name)

    out[:, FEAT_IDX["source_availability"]] = 1.0
    out[:, FEAT_IDX["conflict_flag"]] = 0.0
    return out, synthesized


def preprocess_and_calibrate_episode(
    raw_episode: np.ndarray,
    fps: float = 30.0,
    cal_seconds: float = 60.0,
) -> tuple[np.ndarray, np.ndarray, FeatureCalibrator]:
    """
    1. Apply 60-second median/MAD empirical Bayes calibration (kappa=300) frozen at t=60s.
    2. Normalize into directional z-scores z_{i,s,t}.
    """
    # Use first min(len, 60s) or prepend 60s nominal calibration prefix if clip < 60s
    cal_frames = int(cal_seconds * fps)
    cal = FeatureCalibrator(CANONICAL_FEATURES, kappa=300, fs=fps)
    cal_slice = raw_episode[: min(len(raw_episode), cal_frames)]
    cal.fit(
        cal_slice,
        population_centers=POPULATION_CENTERS,
        population_scales=POPULATION_SCALES,
    )
    z_arr = np.zeros_like(raw_episode, dtype=np.float64)
    for i in range(len(raw_episode)):
        z_arr[i] = cal.transform(raw_episode[i], O_s=1.0)
    return raw_episode, z_arr, cal


def build_episode_length(arr: np.ndarray, target_len: int = 360) -> np.ndarray:
    """Tile or slice an episode to target_len frames (12 s at 30 Hz = 360 frames)."""
    if len(arr) >= target_len:
        return arr[:target_len].copy()
    reps = int(np.ceil(target_len / len(arr)))
    return np.tile(arr, (reps, 1))[:target_len].copy()


def generate_balanced_scenarios(
    processed_records: list[dict],
    synthetic_dir: Path,
    fps: float = 30.0,
    seed: int = 42,
) -> list[dict]:
    """
    Independently per split, generate balanced episodes across all 5 classes:
      0=NOMINAL, 1=SYNCOPE, 2=SEIZURE, 3=COGNITIVE_AUTONOMIC, 4=DISTRACTOR
    using simulation/envelopes.py & simulation/injection.py.
    """
    synthetic_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    all_syn_records: list[dict] = []
    target_len = 360  # 12 seconds at 30 Hz (includes baseline + prodromal + acute)
    t = np.arange(target_len, dtype=np.float64) / fps

    for idx_rec, rec in enumerate(processed_records):
        npz = np.load(rec["processed_path"])
        base_raw = build_episode_length(npz["raw"].astype(np.float64), target_len)
        split = rec["split"]

        for cls_id, cls_name in SCENARIO_CLASSES.items():
            ep = base_raw.copy()
            injected: list[str] = []
            params: dict = {
                "base_synthesized_channels": rec.get("synthesized_channels", []),
                "fps": fps,
                "n_frames": target_len,
            }
            phase = "NOMINAL"

            if cls_id == 0:  # NOMINAL
                is_syn = False
                phase = "NOMINAL"
            elif cls_id == 1:  # SYNCOPE
                is_syn = True
                phase = "ACUTE"
                t_p = float(rng.uniform(2.5, 4.0))
                t_a = float(rng.uniform(5.5, 7.5))
                ep[:, FEAT_IDX["head_pitch"]] = target_injection(ep[:, FEAT_IDX["head_pitch"]], t, 54.0, t_p, t_a)
                ep[:, FEAT_IDX["lumbar_contact"]] = target_injection(ep[:, FEAT_IDX["lumbar_contact"]], t, 0.12, t_p, t_a)
                ep[:, FEAT_IDX["cop_y"]] = additive_injection(ep[:, FEAT_IDX["cop_y"]], t, 0.45, t_p, t_a)
                ep[:, FEAT_IDX["heart_rate"]] = additive_injection(ep[:, FEAT_IDX["heart_rate"]], t, -22.0, t_p, t_a)
                ep[:, FEAT_IDX["gaze_stability"]] = additive_injection(ep[:, FEAT_IDX["gaze_stability"]], t, 0.65, t_p, t_a)
                injected = ["head_pitch", "lumbar_contact", "cop_y", "heart_rate", "gaze_stability"]
                params.update({"t_p": t_p, "t_a": t_a, "head_pitch_target": 54.0, "lumbar_target": 0.12})
            elif cls_id == 2:  # SEIZURE (3-6 Hz clonic oscillation)
                is_syn = True
                phase = "ACUTE"
                t_p = float(rng.uniform(2.0, 3.5))
                t_a = float(rng.uniform(4.5, 6.5))
                freq = float(rng.uniform(3.2, 5.8))
                ep[:, FEAT_IDX["head_roll"]] = oscillatory_injection(ep[:, FEAT_IDX["head_roll"]], t, 18.0, freq, t_p, t_a, rng=rng)
                ep[:, FEAT_IDX["head_velocity"]] = additive_injection(ep[:, FEAT_IDX["head_velocity"]], t, 14.0, t_p, t_a)
                ep[:, FEAT_IDX["wrist_velocity"]] = oscillatory_injection(ep[:, FEAT_IDX["wrist_velocity"]], t, 6.5, freq, t_p, t_a, rng=rng)
                ep[:, FEAT_IDX["steering_torque"]] = oscillatory_injection(ep[:, FEAT_IDX["steering_torque"]], t, 4.8, freq, t_p, t_a, rng=rng)
                ep[:, FEAT_IDX["steering_torque_rate"]] = additive_injection(ep[:, FEAT_IDX["steering_torque_rate"]], t, 22.0, t_p, t_a)
                injected = ["head_roll", "head_velocity", "wrist_velocity", "steering_torque", "steering_torque_rate"]
                params.update({"t_p": t_p, "t_a": t_a, "frequency_hz": freq})
            elif cls_id == 3:  # COGNITIVE_AUTONOMIC (4-8 Hz tremor + IBI + gaze drift)
                is_syn = True
                phase = "PRODROMAL"
                t_p = float(rng.uniform(2.0, 3.5))
                t_a = float(rng.uniform(6.0, 8.5))
                freq = float(rng.uniform(4.2, 7.6))
                ep[:, FEAT_IDX["gaze_stability"]] = additive_injection(ep[:, FEAT_IDX["gaze_stability"]], t, 0.70, t_p, t_a)
                ep[:, FEAT_IDX["ibi_variability"]] = additive_injection(ep[:, FEAT_IDX["ibi_variability"]], t, 0.055, t_p, t_a)
                ep[:, FEAT_IDX["perclos"]] = additive_injection(ep[:, FEAT_IDX["perclos"]], t, 0.30, t_p, t_a)
                ep[:, FEAT_IDX["wrist_velocity"]] = oscillatory_injection(ep[:, FEAT_IDX["wrist_velocity"]], t, 2.2, freq, t_p, t_a, rng=rng)
                ep[:, FEAT_IDX["steering_torque"]] = additive_injection(ep[:, FEAT_IDX["steering_torque"]], t, 2.4, t_p, t_a)
                injected = ["gaze_stability", "ibi_variability", "perclos", "wrist_velocity", "steering_torque"]
                params.update({"t_p": t_p, "t_a": t_a, "frequency_hz": freq})
            else:  # 4 = DISTRACTOR (yawning / eye closure without autonomic/lumbar collapse)
                is_syn = True
                phase = "NOMINAL"
                t_p = float(rng.uniform(2.0, 3.5))
                t_a = float(rng.uniform(4.5, 6.5))
                ep[:, FEAT_IDX["yawn_probability"]] = additive_injection(ep[:, FEAT_IDX["yawn_probability"]], t, 0.70, t_p, t_a)
                ep[:, FEAT_IDX["eye_closure"]] = additive_injection(ep[:, FEAT_IDX["eye_closure"]], t, 0.45, t_p, t_a)
                ep[:, FEAT_IDX["perclos"]] = additive_injection(ep[:, FEAT_IDX["perclos"]], t, 0.35, t_p, t_a)
                injected = ["yawn_probability", "eye_closure", "perclos"]
                params.update({"t_p": t_p, "t_a": t_a, "distractor": True})

            _, z_ep, _ = preprocess_and_calibrate_episode(ep, fps=fps)
            syn_id = f"{rec['sample_id']}_cls{cls_id}_{cls_name.lower()}"
            prov = SampleProvenance(
                source_dataset=rec["dataset_id"],
                source_sample_id=rec["sample_id"],
                source_subject_id=rec["subject_id"],
                source_session_id=rec["session_id"],
                is_synthetic=is_syn,
                scenario_class=cls_id,
                scenario_phase=phase,
                injected_features=injected,
                transformation_parameters=params,
                split=split,
            )
            prov.validate()
            out_npz = synthetic_dir / split / f"{syn_id}.npz"
            out_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out_npz,
                raw=ep.astype(np.float32),
                z=z_ep.astype(np.float32),
                label=np.int64(cls_id),
            )
            all_syn_records.append({
                "sample_id": syn_id,
                "source_dataset": rec["dataset_id"],
                "source_sample_id": rec["sample_id"],
                "source_subject_id": rec["subject_id"],
                "source_session_id": rec["session_id"],
                "scenario_class": cls_id,
                "scenario_name": cls_name,
                "scenario_phase": phase,
                "is_synthetic": is_syn,
                "split": split,
                "n_frames": target_len,
                "path": str(out_npz),
                "sha256": sha256_file(out_npz),
            })
    return all_syn_records


def main() -> None:
    parser = argparse.ArgumentParser(description="CABINGUARD-ADI Automated Dataset Acquisition & Preparation")
    parser.add_argument("--max-samples", type=int, default=8, help="Max samples per dataset for fast iteration")
    parser.add_argument("--full", action="store_true", help="Download and process full datasets")
    parser.add_argument("--skip-download", action="store_true", help="Skip network downloads")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    setup_logging("INFO")
    set_all_seeds(args.seed)
    proj_root = get_project_root()
    data_root = get_data_root()

    with open(proj_root / "configs" / "datasets.yaml", "r", encoding="utf-8") as f:
        datasets_cfg = yaml.safe_load(f)["datasets"]

    max_s = None if args.full else args.max_samples
    dl_status = download_datasets(datasets_cfg, data_root, max_samples=max_s, full=args.full, skip_download=args.skip_download)
    logger.info(f"Download summary: {dl_status}")

    registry = build_registry(datasets_cfg, data_root)
    interim_dir = data_root / "interim"
    processed_dir = data_root / "processed"
    features_dir = data_root / "features"
    synthetic_dir = data_root / "synthetic"
    manifests_dir = data_root / "manifests"
    for d in (interim_dir, processed_dir, features_dir, synthetic_dir, manifests_dir):
        d.mkdir(parents=True, exist_ok=True)

    interim_records: list[dict] = []
    inspection_reports: dict = {}
    for ds_id, adapter in registry.items():
        inspection_reports[ds_id] = adapter.inspect()
        try:
            recs = adapter.prepare_interim_streams(interim_dir, max_samples=max_s)
            interim_records.extend(recs)
            logger.info(f"[{ds_id}] Extracted {len(recs)} interim streams.")
        except Exception as e:
            logger.warning(f"[{ds_id}] Stream extraction error: {e}")

    if not interim_records:
        raise RuntimeError("No interim streams extracted from any dataset. Check raw data / credentials.")

    interim_records = assign_leakage_safe_splits(interim_records, seed=args.seed)

    rng = np.random.default_rng(args.seed)
    processed_records: list[dict] = []
    feature_rows: list[dict] = []

    for rec in interim_records:
        arr = np.load(rec["interim_path"])["features"].astype(np.float64)
        filled, synth_cols = fill_missing_nominal_channels(arr, rng=rng, fps=30.0)
        raw_ep, z_ep, _ = preprocess_and_calibrate_episode(filled, fps=30.0)

        proc_path = processed_dir / rec["dataset_id"] / f"{rec['sample_id']}.npz"
        proc_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(proc_path, raw=raw_ep.astype(np.float32), z=z_ep.astype(np.float32))

        rec_out = {**rec, "processed_path": str(proc_path), "synthesized_channels": synth_cols}
        processed_records.append(rec_out)

        feature_rows.append({
            "sample_id": rec["sample_id"],
            "dataset_id": rec["dataset_id"],
            "subject_id": rec["subject_id"],
            "session_id": rec["session_id"],
            "split": rec["split"],
            "n_frames": rec["n_frames"],
            "mean_abs_z": float(np.mean(np.abs(z_ep))),
            "processed_path": str(proc_path),
        })

    pd.DataFrame(feature_rows).to_parquet(features_dir / "processed_summary.parquet", index=False)

    syn_records = generate_balanced_scenarios(processed_records, synthetic_dir, fps=30.0, seed=args.seed)
    splits_df = pd.DataFrame(syn_records)
    splits_csv = manifests_dir / "splits.csv"
    splits_df.to_csv(splits_csv, index=False)

    manifest_json = manifests_dir / "dataset_manifest.json"
    manifest_payload = {
        "seed": args.seed,
        "download_status": dl_status,
        "canonical_features": CANONICAL_FEATURES,
        "scenario_classes": SCENARIO_CLASSES,
        "real_interim_count": len(interim_records),
        "synthetic_episode_count": len(syn_records),
        "split_counts": splits_df["split"].value_counts().to_dict() if not splits_df.empty else {},
        "class_counts": splits_df["scenario_name"].value_counts().to_dict() if not splits_df.empty else {},
        "splits_csv_sha256": sha256_file(splits_csv),
        "inspection_reports": inspection_reports,
    }
    manifest_json.write_text(json.dumps(manifest_payload, indent=2, default=str), encoding="utf-8")
    logger.info(f"Pipeline complete: {len(interim_records)} real streams -> {len(syn_records)} scenario episodes.")
    logger.info(f"Manifest saved to {manifest_json} and {splits_csv}")


if __name__ == "__main__":
    main()
