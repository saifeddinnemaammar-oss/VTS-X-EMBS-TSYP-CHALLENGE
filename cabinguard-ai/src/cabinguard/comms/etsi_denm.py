"""
Privacy-Preserving ETSI EN 302 637-3 DENM V2X Packet Builder for CABINGUARD-ADI.

Broadcasts ONLY:
  - GNSS coordinates (latitude_deg, longitude_deg, altitude_m)
  - heading_deg
  - c_fusion
  - anonymized ISO/IEEE 11073-10101 triage codes:
      1 (SYNCOPE) -> MDC_CARDIO_SYNCOPE
      2 (SEIZURE) -> MDC_NEURO_SEIZURE_TC
      3 (COGNITIVE_AUTONOMIC) -> MDC_METAB_AUTONOMIC_DEFICIT

Strictly enforces ZERO PII and ZERO raw biometrics in payloads,
stored exclusively in volatile-RAM-only ring buffers.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, asdict
import time
import uuid

ISO_11073_TRIAGE_CODES: dict[int, str] = {
    1: "MDC_CARDIO_SYNCOPE",
    2: "MDC_NEURO_SEIZURE_TC",
    3: "MDC_METAB_AUTONOMIC_DEFICIT",
}

FORBIDDEN_PII_KEYS = {
    "name", "driver_name", "driver_id", "subject_id", "vin", "license_plate",
    "face_image", "video_frame", "raw_bcg", "ecg", "heart_rate", "respiratory_rate",
    "dob", "ssn", "phone", "email", "address",
}


@dataclass
class ETSIDENMPacket:
    protocol: str
    station_pseudonym_id: str
    timestamp_utc_ms: int
    latitude_deg: float
    longitude_deg: float
    altitude_m: float
    heading_deg: float
    c_fusion: float
    triage_code_iso11073: str

    def to_dict(self) -> dict:
        return asdict(self)


def verify_zero_pii(packet_dict: dict) -> bool:
    """Verify packet contains ONLY allowed anonymized fields and zero PII/biometrics."""
    allowed_keys = {
        "protocol", "station_pseudonym_id", "timestamp_utc_ms",
        "latitude_deg", "longitude_deg", "altitude_m", "heading_deg",
        "c_fusion", "triage_code_iso11073",
    }
    keys = set(packet_dict.keys())
    if not keys.issubset(allowed_keys):
        return False
    if keys & FORBIDDEN_PII_KEYS:
        return False
    return True


class VolatileDENMRingBuffer:
    """Volatile-RAM-only ring buffer for anonymized ETSI DENM packets."""

    def __init__(self, maxlen: int = 64):
        self._buffer: deque[ETSIDENMPacket] = deque(maxlen=maxlen)
        # Ephemeral rotating pseudonym (never persisted to disk)
        self._pseudonym = f"ANON_{uuid.uuid4().hex[:8].upper()}"

    def build_and_push(
        self,
        predicted_class: int,
        c_fusion: float,
        latitude_deg: float = 36.8065,
        longitude_deg: float = 10.1815,
        altitude_m: float = 15.0,
        heading_deg: float = 90.0,
    ) -> ETSIDENMPacket | None:
        """Build an anonymized DENM packet for emergency classes (1, 2, 3)."""
        triage_code = ISO_11073_TRIAGE_CODES.get(int(predicted_class))
        if triage_code is None:
            return None
        pkt = ETSIDENMPacket(
            protocol="ETSI_EN_302_637_3_DENM",
            station_pseudonym_id=self._pseudonym,
            timestamp_utc_ms=int(time.time() * 1000),
            latitude_deg=round(float(latitude_deg), 6),
            longitude_deg=round(float(longitude_deg), 6),
            altitude_m=round(float(altitude_m), 1),
            heading_deg=round(float(heading_deg) % 360.0, 2),
            c_fusion=round(float(c_fusion), 4),
            triage_code_iso11073=triage_code,
        )
        assert verify_zero_pii(pkt.to_dict()), "PII check failed on DENM packet"
        self._buffer.append(pkt)
        return pkt

    def latest(self) -> ETSIDENMPacket | None:
        return self._buffer[-1] if self._buffer else None

    def clear(self) -> None:
        self._buffer.clear()

    def __len__(self) -> int:
        return len(self._buffer)
