"""
Radar Vital Signs Dataset adapter.
IMPORTANT: This is NOT a driver incapacitation dataset.
Use ONLY for cardiorespiratory signal processing experiments.
"""
from __future__ import annotations
import logging
import pandas as pd
from .base import CabinguardDatasetAdapter, DatasetStatus

logger = logging.getLogger(__name__)
_ROLE_WARNING = ("CRITICAL: cardiorespiratory signal processing ONLY. "
                 "Does NOT contain driver incapacitation events.")


class RadarVitalsAdapter(CabinguardDatasetAdapter):
    dataset_id = "radar_vitals"
    dataset_name = "Radar-Based Vital Sign Monitoring"
    cabinguard_role = "cardiorespiratory_signal_processing"
    kaggle_dataset = "cybersimar08/radar-based-vital-sign-monitoring"

    def inspect(self) -> dict:
        report = {
            "dataset_id": self.dataset_id, "kaggle_dataset": self.kaggle_dataset,
            "role_warning": _ROLE_WARNING, "local_path": str(self.local_path),
            "status": DatasetStatus.NOT_DOWNLOADED, "file_count": "NOT_AVAILABLE",
            "size_mb": "NOT_AVAILABLE", "signal_sampling_frequency": "NOT_AVAILABLE",
            "supported_use": ["heart rate extraction experiments", "respiratory rate experiments",
                              "BCG/SCG signal processing pipeline testing"],
            "unsupported_claims": ["Cannot validate driver incapacitation detection",
                                   "Cannot validate syncope/seizure scenarios"],
        }
        if not self.local_path.exists():
            self._inspection_report = report
            return report
        files = [f for f in self.local_path.rglob("*") if f.is_file()]
        if not files:
            self._inspection_report = report
            return report
        report["file_count"] = len(files)
        report["size_mb"] = round(sum(f.stat().st_size for f in files) / 1e6, 2)
        exts = {}
        for f in files:
            exts[f.suffix.lower()] = exts.get(f.suffix.lower(), 0) + 1
        report["file_extensions"] = exts
        for f in files:
            if f.suffix == ".csv":
                try:
                    df = pd.read_csv(f, nrows=3)
                    report["sample_columns"] = list(df.columns)
                    break
                except Exception:
                    pass
        report["status"] = DatasetStatus.AVAILABLE
        self._status = DatasetStatus.AVAILABLE
        self._inspection_report = report
        return report

    def build_manifest(self) -> pd.DataFrame:
        self.inspect()
        rows = []
        if self.local_path.exists():
            for ext in [".csv", ".mat", ".npy", ".npz"]:
                for f in self.local_path.rglob(f"*{ext}"):
                    rows.append({"sample_id": f"radar_{f.stem}", "subject_id": "NOT_AVAILABLE",
                                 "session_id": "NOT_AVAILABLE", "file_path": str(f),
                                 "label_raw": "vital_sign_signal", "dataset_id": self.dataset_id,
                                 "modality": "radar_signal", "split": None,
                                 "role_warning": "cardiorespiratory_only"})
        df = pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=["sample_id","subject_id","session_id","file_path","label_raw","dataset_id","modality","split","role_warning"])
        self._manifest = df
        return df

    def prepare_interim_streams(self, interim_dir: str | Path, max_samples: int | None = None) -> list[dict]:
        from pathlib import Path as _P
        import numpy as np
        from .canonical_mapper import FEAT_IDX, save_interim_stream
        from .schema import N_FEATURES, SampleProvenance
        from ..preprocessing.filtering import butterworth_bandpass
        from ..preprocessing.physiological import (
            estimate_heart_rate_from_peaks,
            estimate_respiratory_rate,
            compute_ibi_variability,
        )
        from ..preprocessing.quality import assess_signal_quality

        df = self.build_manifest()
        if df.empty:
            return []
        out_dir = _P(interim_dir) / self.dataset_id
        records = []
        subset = df.head(max_samples) if max_samples else df
        for _, row in subset.iterrows():
            fpath = _P(row["file_path"])
            sig = None
            if fpath.suffix == ".csv":
                try:
                    cdf = pd.read_csv(fpath)
                    num_cols = cdf.select_dtypes(include=[np.number]).columns
                    if len(num_cols) > 0:
                        sig = cdf[num_cols[0]].to_numpy(dtype=np.float64)
                except Exception:
                    continue
            elif fpath.suffix == ".npy":
                try:
                    sig = np.load(fpath).astype(np.float64).ravel()
                except Exception:
                    continue
            if sig is None or len(sig) < 100:
                continue

            fs = 100.0
            sig_filt = butterworth_bandpass(sig[:6000], fs=fs)
            q = assess_signal_quality(sig_filt, fs=fs)
            win_len = 300  # 3s windows at 100 Hz -> output 1 row per 0.5s or 30Hz-compatible frames
            n_frames = min(300, max(30, len(sig_filt) // 10))
            arr = np.full((n_frames, N_FEATURES), np.nan, dtype=np.float64)
            step = max(1, (len(sig_filt) - win_len) // max(1, n_frames))
            for idx_f in range(n_frames):
                start = min(idx_f * step, max(0, len(sig_filt) - win_len))
                seg = sig_filt[start : start + win_len]
                if len(seg) >= 30:
                    arr[idx_f, FEAT_IDX["heart_rate"]] = estimate_heart_rate_from_peaks(seg, fs=fs)
                    arr[idx_f, FEAT_IDX["respiratory_rate"]] = estimate_respiratory_rate(seg, fs=fs)
                    arr[idx_f, FEAT_IDX["ibi_variability"]] = compute_ibi_variability(seg, fs=fs)
                    arr[idx_f, FEAT_IDX["bcg_quality"]] = q["quality_score"]

            prov = SampleProvenance(
                source_dataset=self.dataset_id,
                source_sample_id=row["sample_id"],
                source_subject_id=row["subject_id"],
                source_session_id=fpath.stem,
                is_synthetic=False,
                scenario_class=0,
                scenario_phase="NOMINAL",
                injected_features=[],
                transformation_parameters={"role_warning": "cardiorespiratory_only", "fs": fs},
                split=None,
            )
            saved = save_interim_stream(out_dir, row["sample_id"], arr, prov)
            records.append({
                "sample_id": row["sample_id"],
                "dataset_id": self.dataset_id,
                "subject_id": row["subject_id"],
                "session_id": fpath.stem,
                "scenario_class": 0,
                "is_synthetic": False,
                "n_frames": int(len(arr)),
                "interim_path": str(saved),
            })
        return records

