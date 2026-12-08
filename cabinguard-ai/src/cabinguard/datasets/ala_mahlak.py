"""Ala Mahlak Driver Monitoring Dataset adapter."""
from __future__ import annotations
import logging
import pandas as pd
from pathlib import Path
from .base import CabinguardDatasetAdapter, DatasetStatus

logger = logging.getLogger(__name__)


class AlaMahlakAdapter(CabinguardDatasetAdapter):
    dataset_id = "ala_mahlak"
    dataset_name = "Ala Mahlak Driver Monitoring Dataset"
    cabinguard_role = "visual_monitoring_baseline"
    kaggle_dataset = "abdoreldeeb/driver-monitoring-system-dataset"

    def inspect(self) -> dict:
        report = {
            "dataset_id": self.dataset_id, "kaggle_dataset": self.kaggle_dataset,
            "cabinguard_role": self.cabinguard_role, "local_path": str(self.local_path),
            "status": DatasetStatus.NOT_DOWNLOADED, "file_count": "NOT_AVAILABLE",
            "size_mb": "NOT_AVAILABLE", "modalities": "NOT_AVAILABLE",
            "subjects": "NOT_AVAILABLE", "labels": "NOT_AVAILABLE", "class_counts": {},
            "notes": "Inspect labels before assigning behavioral meaning. Do not infer from name.",
            "unsupported_claims": ["Labels unverified. Do not assign medical meaning without inspection."],
        }
        if not self.local_path.exists() or not self.local_path.is_dir():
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
        if exts.get(".mp4") or exts.get(".avi"): modalities.append("video")
        if exts.get(".jpg") or exts.get(".png"): modalities.append("image")
        if exts.get(".csv") or exts.get(".txt"): modalities.append("tabular")
        report["modalities"] = modalities or ["NOT_AVAILABLE"]
        report["status"] = DatasetStatus.AVAILABLE
        self._status = DatasetStatus.AVAILABLE
        self._inspection_report = report
        return report

    def build_manifest(self) -> pd.DataFrame:
        self.inspect()
        rows = []
        if self.local_path.exists():
            for ext in [".mp4", ".avi", ".jpg", ".jpeg", ".png"]:
                for f in self.local_path.rglob(f"*{ext}"):
                    rows.append({"sample_id": f"alam_{f.stem}", "subject_id": "NOT_AVAILABLE",
                                 "session_id": "NOT_AVAILABLE", "file_path": str(f),
                                 "label_raw": f.parent.name, "label_verified": False,
                                 "dataset_id": self.dataset_id,
                                 "modality": "video" if ext in {".mp4",".avi"} else "image", "split": None})
        df = pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=["sample_id","subject_id","session_id","file_path","label_raw","label_verified","dataset_id","modality","split"])
        self._manifest = df
        return df

    def prepare_interim_streams(self, interim_dir: str | Path, max_samples: int | None = None) -> list[dict]:
        from pathlib import Path as _P
        import numpy as np
        from .canonical_mapper import (
            extract_video_canonical_stream,
            extract_image_canonical_vector,
            save_interim_stream,
        )
        from .schema import SampleProvenance

        df = self.build_manifest()
        if df.empty:
            return []
        out_dir = _P(interim_dir) / self.dataset_id
        records = []

        videos = df[df["modality"] == "video"]
        if not videos.empty:
            subset = videos.head(max_samples) if max_samples else videos
            for _, row in subset.iterrows():
                arr = extract_video_canonical_stream(_P(row["file_path"]), max_frames=300)
                if len(arr) < 10:
                    continue
                prov = SampleProvenance(
                    source_dataset=self.dataset_id,
                    source_sample_id=row["sample_id"],
                    source_subject_id=row["subject_id"],
                    source_session_id=row["label_raw"],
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
                    "session_id": row["label_raw"],
                    "scenario_class": 0,
                    "is_synthetic": False,
                    "n_frames": int(len(arr)),
                    "interim_path": str(saved),
                })
        else:
            # Group images by label_raw directory into sequences
            grouped = list(df.groupby("label_raw"))
            limit = max_samples or 10
            for grp_idx, (lbl, grp) in enumerate(grouped[:limit]):
                img_rows = grp.head(90)
                vecs = [extract_image_canonical_vector(_P(p)) for p in img_rows["file_path"]]
                if len(vecs) < 5:
                    continue
                arr = np.vstack(vecs)
                sid = f"alam_seq_{grp_idx:03d}_{lbl}"
                prov = SampleProvenance(
                    source_dataset=self.dataset_id,
                    source_sample_id=sid,
                    source_subject_id=lbl,
                    source_session_id=lbl,
                    is_synthetic=False,
                    scenario_class=0,
                    scenario_phase="NOMINAL",
                    injected_features=[],
                    transformation_parameters={"raw_dir_label": lbl, "n_images": len(vecs)},
                    split=None,
                )
                saved = save_interim_stream(out_dir, sid, arr, prov)
                records.append({
                    "sample_id": sid,
                    "dataset_id": self.dataset_id,
                    "subject_id": lbl,
                    "session_id": lbl,
                    "scenario_class": 0,
                    "is_synthetic": False,
                    "n_frames": int(len(arr)),
                    "interim_path": str(saved),
                })
        return records

