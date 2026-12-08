"""Provenance tracking for synthetic samples in CABINGUARD-ADI."""
from __future__ import annotations
from ..datasets.schema import SampleProvenance


def make_synthetic_provenance(
    source_dataset: str,
    source_sample_id: str,
    source_subject_id: str | None,
    source_session_id: str | None,
    scenario_class: int,
    scenario_phase: str,
    injected_features: list[str],
    transformation_parameters: dict,
    split: str | None = None,
) -> SampleProvenance:
    """Create and validate a SampleProvenance record for a synthetic sample."""
    prov = SampleProvenance(
        source_dataset=source_dataset,
        source_sample_id=source_sample_id,
        source_subject_id=source_subject_id,
        source_session_id=source_session_id,
        is_synthetic=True,
        scenario_class=scenario_class,
        scenario_phase=scenario_phase,
        injected_features=list(injected_features),
        transformation_parameters=dict(transformation_parameters),
        split=split,
    )
    prov.validate()
    return prov


def generate_synthetic_id(source_sample_id: str, scenario: str, idx: int) -> str:
    return f"syn_{source_sample_id}_{scenario}_{idx:04d}"
