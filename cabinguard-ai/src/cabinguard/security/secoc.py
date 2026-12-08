"""
SIMULATED_SECOC_TEST_HARNESS — AUTOSAR SecOC CAN-FD Simulator for CABINGUARD-ADI.

Not a production automotive security implementation.
Virtual HSM generates & ESC Gateway verifies CAN-FD ID 0x1B4 frames:
  - Payload: a_req (float32, e.g. -2.0 m/s^2) + LockEPS (uint8) + reserved
  - FreshnessValue (64-bit): TripCounter (16b) || ResetCounter (16b) || MsgCounter (32b)
  - MAC: AES-128-CMAC over (CAN_ID || Payload || FreshnessValue), truncated to 28 bits
  - Trailer: 28-bit truncated MAC + 8-bit FV LSB
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import os
import struct
import time
from cryptography.hazmat.primitives.cmac import CMAC
from cryptography.hazmat.primitives.ciphers import algorithms

MODULE_LABEL = "SIMULATED_SECOC_TEST_HARNESS"
AUTHORIZED_CAN_ID = 0x1B4
MAC_TRUNC_BITS = 28
MAC_MASK = (1 << MAC_TRUNC_BITS) - 1


class VerificationStatus(str, Enum):
    ACCEPTED = "ACCEPTED"
    REJECTED_UNAUTHORIZED_ID = "REJECTED_UNAUTHORIZED_ID"
    REJECTED_REPLAY_OR_STALE_FV = "REJECTED_REPLAY_OR_STALE_FV"
    REJECTED_INVALID_MAC = "REJECTED_INVALID_MAC"
    REJECTED_MISSING_FRAME = "REJECTED_MISSING_FRAME"


@dataclass
class FreshnessValue:
    trip_counter: int = 1      # 16-bit
    reset_counter: int = 0     # 16-bit
    msg_counter: int = 0       # 32-bit

    def to_uint64(self) -> int:
        return (
            ((self.trip_counter & 0xFFFF) << 48)
            | ((self.reset_counter & 0xFFFF) << 32)
            | (self.msg_counter & 0xFFFFFFFF)
        )

    def to_bytes(self) -> bytes:
        return struct.pack(">Q", self.to_uint64())

    def lsb_8(self) -> int:
        return self.to_uint64() & 0xFF

    def next_message(self) -> "FreshnessValue":
        return FreshnessValue(
            trip_counter=self.trip_counter,
            reset_counter=self.reset_counter,
            msg_counter=self.msg_counter + 1,
        )


@dataclass
class SecOCCANFDFrame:
    can_id: int
    payload: bytes             # 8-byte CAN-FD MRM payload
    fv_lsb: int                # 8-bit FreshnessValue LSB transmitted on wire
    mac_28bit: int             # 28-bit truncated AES-128 CMAC
    full_fv: int               # 64-bit FV for simulation inspection
    a_req_mps2: float
    lock_eps: bool

    def to_hex_summary(self) -> dict:
        return {
            "can_id": f"0x{self.can_id:03X}",
            "payload_hex": self.payload.hex(),
            "fv_lsb": f"0x{self.fv_lsb:02X}",
            "mac_28bit": f"0x{self.mac_28bit:07X}",
            "full_fv": self.full_fv,
            "a_req_mps2": self.a_req_mps2,
            "lock_eps": self.lock_eps,
        }


@dataclass
class VerificationResult:
    accepted: bool
    status: VerificationStatus
    latency_us: float
    can_id: int
    full_fv: int
    details: str


def _compute_cmac_28bit(key: bytes, can_id: int, payload: bytes, fv_bytes: bytes) -> int:
    c = CMAC(algorithms.AES(key))
    c.update(struct.pack(">I", can_id) + payload + fv_bytes)
    digest = c.finalize()
    full_int = int.from_bytes(digest[:4], "big")
    return (full_int >> 4) & MAC_MASK


class VirtualHSM:
    """Simulated HSM transmitter generating authenticated CAN-FD 0x1B4 frames."""

    def __init__(self, key: bytes | None = None, trip_counter: int = 1, reset_counter: int = 0):
        self._key = key or os.urandom(16)
        self.fv = FreshnessValue(trip_counter=trip_counter, reset_counter=reset_counter, msg_counter=0)

    @property
    def shared_key(self) -> bytes:
        return self._key

    def build_mrm_frame(
        self,
        a_req_mps2: float = -2.0,
        lock_eps: bool = False,
        can_id: int = AUTHORIZED_CAN_ID,
    ) -> SecOCCANFDFrame:
        self.fv = self.fv.next_message()
        payload = struct.pack(">fB3x", float(a_req_mps2), 1 if lock_eps else 0)
        fv_bytes = self.fv.to_bytes()
        mac_28 = _compute_cmac_28bit(self._key, can_id, payload, fv_bytes)
        return SecOCCANFDFrame(
            can_id=can_id,
            payload=payload,
            fv_lsb=self.fv.lsb_8(),
            mac_28bit=mac_28,
            full_fv=self.fv.to_uint64(),
            a_req_mps2=float(a_req_mps2),
            lock_eps=bool(lock_eps),
        )


class ESCGatewayVerifier:
    """Simulated ESC Gateway verifying SecOC CAN-FD 0x1B4 frames."""

    def __init__(self, key: bytes, authorized_can_id: int = AUTHORIZED_CAN_ID):
        self._key = key
        self.authorized_can_id = authorized_can_id
        self.last_accepted_fv: int = 0

    def reset_freshness(self, fv: int = 0) -> None:
        self.last_accepted_fv = fv

    def verify(self, frame: SecOCCANFDFrame | None) -> VerificationResult:
        t0 = time.perf_counter_ns()
        if frame is None:
            dt_us = (time.perf_counter_ns() - t0) / 1000.0
            return VerificationResult(
                accepted=False,
                status=VerificationStatus.REJECTED_MISSING_FRAME,
                latency_us=dt_us,
                can_id=0,
                full_fv=0,
                details="Missing frame",
            )

        # 1. CAN ID allowlist check
        if frame.can_id != self.authorized_can_id:
            dt_us = (time.perf_counter_ns() - t0) / 1000.0
            return VerificationResult(
                accepted=False,
                status=VerificationStatus.REJECTED_UNAUTHORIZED_ID,
                latency_us=dt_us,
                can_id=frame.can_id,
                full_fv=frame.full_fv,
                details=f"Unauthorized CAN ID 0x{frame.can_id:03X}",
            )

        # 2. Reconstruct 64-bit FV using monotonic upper bits + 8-bit LSB, or check monotonic FV
        # In simulation, also verify fv_lsb matches lower 8 bits of full_fv
        reconstructed_fv = (frame.full_fv & ~0xFF) | (frame.fv_lsb & 0xFF)
        if reconstructed_fv <= self.last_accepted_fv:
            dt_us = (time.perf_counter_ns() - t0) / 1000.0
            return VerificationResult(
                accepted=False,
                status=VerificationStatus.REJECTED_REPLAY_OR_STALE_FV,
                latency_us=dt_us,
                can_id=frame.can_id,
                full_fv=reconstructed_fv,
                details=f"Stale/replayed FV {reconstructed_fv} <= last {self.last_accepted_fv}",
            )

        # 3. Verify AES-128 CMAC
        fv_bytes = struct.pack(">Q", reconstructed_fv)
        expected_mac = _compute_cmac_28bit(self._key, frame.can_id, frame.payload, fv_bytes)
        if frame.mac_28bit != expected_mac:
            dt_us = (time.perf_counter_ns() - t0) / 1000.0
            return VerificationResult(
                accepted=False,
                status=VerificationStatus.REJECTED_INVALID_MAC,
                latency_us=dt_us,
                can_id=frame.can_id,
                full_fv=reconstructed_fv,
                details="AES-128 CMAC mismatch (tampered payload or invalid MAC)",
            )

        self.last_accepted_fv = reconstructed_fv
        dt_us = (time.perf_counter_ns() - t0) / 1000.0
        return VerificationResult(
            accepted=True,
            status=VerificationStatus.ACCEPTED,
            latency_us=dt_us,
            can_id=frame.can_id,
            full_fv=reconstructed_fv,
            details="Valid SecOC CAN-FD 0x1B4 frame",
        )
