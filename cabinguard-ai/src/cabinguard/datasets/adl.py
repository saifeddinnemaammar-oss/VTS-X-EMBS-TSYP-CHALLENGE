"""ADL Dataset adapter — role TBD after inspection."""
from __future__ import annotations
import logging
import pandas as pd
from .base import CabinguardDatasetAdapter, DatasetStatus

logger = logging.getLogger(__name__)


class ADLAdapter(CabinguardDatasetAdapter):
    dataset_id = "adl"
    dataset_name = "ADL Dataset"
    cabinguard_role = "activity_posture_temporal_TBD"
    kaggle_dataset = "mocasbu/adl-dataset"

    def inspect(self) -> dict:
        report = {
            "dataset_id": self.dataset_id, "kaggle_dataset": self.kaggle_dataset,
            "cabinguard_role": "TO_BE_DETERMINED_AFTER_INSPECTION",
            "local_path": str(self.local_path), "status": DatasetStatus.NOT_DOWNLOADED,
            "file_count": "NOT_AVAILABLE", "size_mb": "NOT_AVAILABLE",
            "modalities": "NOT_AVAILABLE", "labels": "NOT_AVAILABLE", "class_counts": {},
            "notes": "Do not assume contents. Inspect file structure and labels first.",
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
        report["directory_names"] = sorted(set(f.parent.name for f in files))[:30]
        for f in files:
            if f.suffix == ".csv":
                try:
                    df = pd.read_csv(f, nrows=3)
                    report["sample_csv_columns"] = list(df.columns)
                    break
                except Exception:
                    pass
        modalities = []
        if exts.get(".csv") or exts.get(".txt"): modalities.append("tabular")
        if exts.get(".mp4") or exts.get(".avi"): modalities.append("video")
        if exts.get(".mat") or exts.get(".npy"): modalities.append("signal")
        report["modalities"] = modalities or ["NOT_AVAILABLE"]
        report["status"] = DatasetStatus.AVAILABLE
        self._status = DatasetStatus.AVAILABLE
        self._inspection_report = report
        return report

    def build_manifest(self) -> pd.DataFrame:
        self.inspect()
        rows = []
        if self.local_path.exists():
            for ext in [".csv", ".mp4", ".avi", ".jpg", ".png", ".mat", ".npy", ".txt"]:
                for f in self.local_path.rglob(f"*{ext}"):
                    rows.append({"sample_id": f"adl_{f.stem}", "subject_id": "NOT_AVAILABLE",
                                 "session_id": "NOT_AVAILABLE", "file_path": str(f),
                                 "label_raw": f.parent.name, "label_verified": False,
                                 "dataset_id": self.dataset_id, "modality": "NOT_AVAILABLE", "split": None})
        df = pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=["sample_id","subject_id","session_id","file_path","label_raw","label_verified","dataset_id","modality","split"])
        self._manifest = df
        return df

    def prepare_interim_streams(self, interim_dir: str | Path, max_samples: int | None = None) -> list[dict]:
        from pathlib import Path as _P
        import numpy as np
        from .canonical_mapper import FEAT_IDX, extract_video_canonical_stream, save_interim_stream
        from .schema import N_FEATURES, SampleProvenance

        df = self.build_manifest()
        if df.empty:
            return []
        out_dir = _P(interim_dir) / self.dataset_id
        records = []
        subset = df.head(max_samples) if max_samples else df
        for _, row in subset.iterrows():
            fpath = _P(row["file_path"])
            arr = None
            if fpath.suffix in {".mp4", ".avi"}:
                arr = extract_video_canonical_stream(fpath, max_frames=300)
            elif fpath.suffix == ".csv":
                try:
                    cdf = pd.read_csv(fpath, nrows=300)
                    num = cdf.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
                    if len(num) >= 10:
                        arr = np.full((len(num), N_FEATURES), np.nan, dtype=np.float64)
                        if num.shape[1] >= 1:
                            arr[:, FEAT_IDX["wrist_velocity"]] = np.abs(np.gradient(num[:, 0]))
                        if num.shape[1] >= 2:
                            arr[:, FEAT_IDX["head_velocity"]] = np.abs(np.gradient(num[:, 1]))
                except Exception:
                    continue
            elif fpath.suffix == ".txt":
                try:
                    vals = np.loadtxt(fpath, max_rows=300, dtype=np.float64)
                    if vals.ndim == 2:
                        vals = vals[:, 0]
                    if len(vals) >= 10:
                        arr = np.full((len(vals), N_FEATURES), np.nan, dtype=np.float64)
                        dt_diff = np.abs(np.gradient(vals))
                        arr[:, FEAT_IDX["wrist_velocity"]] = np.clip(dt_diff / (np.median(dt_diff) + 1e-6), 0.0, 10.0)
                except Exception:
                    continue
            if arr is None or len(arr) < 10:
                continue
            prov = SampleProvenance(
                source_dataset=self.dataset_id,
                source_sample_id=row["sample_id"],
                source_subject_id=row["label_raw"],
                source_session_id=fpath.stem,
                is_synthetic=False,
                scenario_class=0,
                scenario_phase="NOMINAL",
                injected_features=[],
                transformation_parameters={"raw_dir_label": row["label_raw"]},
                split=None,
            )
            saved = save_interim_stream(out_dir, row["sample_id"], arr, prov)
            records.append({
                "sample_id": row["sample_id"],
                "dataset_id": self.dataset_id,
                "subject_id": row["label_raw"],
                "session_id": fpath.stem,
                "scenario_class": 0,
                "is_synthetic": False,
                "n_frames": int(len(arr)),
                "interim_path": str(saved),
            })
        return records

