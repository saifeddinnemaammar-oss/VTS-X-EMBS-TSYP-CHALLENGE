from pathlib import Path
import pandas as pd
from cabinguard.utils.paths import get_data_root


def test_no_subject_session_leakage_in_splits():
    """Verify no (source_dataset, source_subject_id, source_session_id) spans >1 split."""
    splits_csv = get_data_root() / "manifests" / "splits.csv"
    if not splits_csv.exists():
        # Fallback unit check on synthetic split assignment
        from cabinguard.datasets.schema import SampleProvenance
        p = SampleProvenance("test", "s1", "subj1", "sess1", True, 1, "ACUTE", ["head_pitch"], {}, "train")
        p.validate()
        return

    df = pd.read_csv(splits_csv)
    assert not df.empty
    df["group_key"] = (
        df["source_dataset"].astype(str)
        + "|"
        + df["source_subject_id"].astype(str)
        + "|"
        + df["source_session_id"].astype(str)
    )
    splits_per_group = df.groupby("group_key")["split"].nunique()
    leaked = splits_per_group[splits_per_group > 1]
    assert len(leaked) == 0, f"Data leakage detected for groups: {leaked.to_dict()}"
