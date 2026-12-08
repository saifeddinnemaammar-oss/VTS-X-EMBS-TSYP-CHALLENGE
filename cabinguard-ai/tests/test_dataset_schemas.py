import numpy as np
import pytest
from cabinguard.datasets.schema import (
    CANONICAL_FEATURES,
    N_FEATURES,
    SCENARIO_CLASSES,
    SCENARIO_PHASES,
    SampleProvenance,
)


def test_canonical_feature_count():
    assert N_FEATURES == 19
    assert len(CANONICAL_FEATURES) == 19
    assert "head_pitch" in CANONICAL_FEATURES
    assert "heart_rate" in CANONICAL_FEATURES
    assert "steering_torque" in CANONICAL_FEATURES
    assert "conflict_flag" in CANONICAL_FEATURES


def test_sample_provenance_validation():
    prov = SampleProvenance(
        source_dataset="hf_driver",
        source_sample_id="s_001",
        source_subject_id="subj_1293",
        source_session_id="sess_01",
        is_synthetic=True,
        scenario_class=1,
        scenario_phase="PRODROMAL",
        injected_features=["head_pitch", "heart_rate"],
        transformation_parameters={"alpha": 3.0},
        split="train",
    )
    prov.validate()
    d = prov.to_dict()
    assert d["is_synthetic"] is True
    assert d["source_subject_id"] == "subj_1293"
    reconstructed = SampleProvenance.from_dict(d)
    assert reconstructed == prov


def test_invalid_provenance_raises():
    prov = SampleProvenance(
        source_dataset="test",
        source_sample_id="s_002",
        source_subject_id=None,
        source_session_id=None,
        is_synthetic=False,
        scenario_class=99,
        scenario_phase="NOMINAL",
        injected_features=[],
        transformation_parameters={},
        split=None,
    )
    with pytest.raises(AssertionError):
        prov.validate()
