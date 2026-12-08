from cabinguard.security import (
    AUTHORIZED_CAN_ID,
    ESCGatewayVerifier,
    SecOCCANFDFrame,
    VerificationStatus,
    VirtualHSM,
)
from cabinguard.comms import VolatileDENMRingBuffer, verify_zero_pii


def test_secoc_valid_replay_tamper_unauthorized():
    hsm = VirtualHSM()
    esc = ESCGatewayVerifier(key=hsm.shared_key)

    # 1. Valid frame
    f1 = hsm.build_mrm_frame(a_req_mps2=-2.0, lock_eps=True)
    assert f1.can_id == AUTHORIZED_CAN_ID
    r1 = esc.verify(f1)
    assert r1.accepted is True
    assert r1.status == VerificationStatus.ACCEPTED
    assert r1.latency_us >= 0.0

    # 2. Replay attack (same frame)
    r_replay = esc.verify(f1)
    assert r_replay.accepted is False
    assert r_replay.status == VerificationStatus.REJECTED_REPLAY_OR_STALE_FV

    # 3. Bit-tampered payload with new valid FV
    f2 = hsm.build_mrm_frame(a_req_mps2=-2.0, lock_eps=False)
    tampered = SecOCCANFDFrame(
        can_id=f2.can_id,
        payload=b"\x00" * 8,
        fv_lsb=f2.fv_lsb,
        mac_28bit=f2.mac_28bit,
        full_fv=f2.full_fv,
        a_req_mps2=0.0,
        lock_eps=False,
    )
    r_tamper = esc.verify(tampered)
    assert r_tamper.accepted is False
    assert r_tamper.status == VerificationStatus.REJECTED_INVALID_MAC

    # 4. Unauthorized CAN ID
    f_unauth = hsm.build_mrm_frame(a_req_mps2=-2.0, lock_eps=False, can_id=0x2FF)
    r_unauth = esc.verify(f_unauth)
    assert r_unauth.accepted is False
    assert r_unauth.status == VerificationStatus.REJECTED_UNAUTHORIZED_ID

    # 5. Missing frame
    r_missing = esc.verify(None)
    assert r_missing.accepted is False
    assert r_missing.status == VerificationStatus.REJECTED_MISSING_FRAME


def test_etsi_denm_zero_pii():
    buf = VolatileDENMRingBuffer(maxlen=16)
    pkt = buf.build_and_push(predicted_class=2, c_fusion=0.92, latitude_deg=36.8, longitude_deg=10.18, heading_deg=145.0)
    assert pkt is not None
    d = pkt.to_dict()
    assert d["triage_code_iso11073"] == "MDC_NEURO_SEIZURE_TC"
    assert verify_zero_pii(d) is True
    assert verify_zero_pii({**d, "driver_name": "Alice"}) is False
    assert verify_zero_pii({**d, "heart_rate": 110}) is False
