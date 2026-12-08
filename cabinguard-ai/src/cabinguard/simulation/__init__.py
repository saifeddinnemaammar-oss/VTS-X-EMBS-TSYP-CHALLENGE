from .envelopes import ramp_envelope, oscillatory_envelope, degradation_mask
from .injection import (
    additive_injection,
    target_injection,
    oscillatory_injection,
    sensor_degradation_injection,
)
from .provenance import make_synthetic_provenance, generate_synthetic_id

__all__ = [
    "ramp_envelope",
    "oscillatory_envelope",
    "degradation_mask",
    "additive_injection",
    "target_injection",
    "oscillatory_injection",
    "sensor_degradation_injection",
    "make_synthetic_provenance",
    "generate_synthetic_id",
]
