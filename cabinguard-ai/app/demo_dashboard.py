"""
CABINGUARD-ADI Real-Time End-to-End Demo Dashboard (30 Hz).

Run with:
    streamlit run app/demo_dashboard.py
"""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from cabinguard.datasets.schema import CANONICAL_FEATURES, SCENARIO_CLASSES
from cabinguard.datasets.canonical_mapper import FEAT_IDX
from cabinguard.fusion import MultimodalFusionEngine
from cabinguard.decision import DeterministicSafetyFSM, FSMState, MRMSimulator
from cabinguard.security import ESCGatewayVerifier, SecOCCANFDFrame, VirtualHSM
from cabinguard.comms import VolatileDENMRingBuffer
from cabinguard.utils.paths import get_data_root

st.set_page_config(
    page_title="CABINGUARD-ADI | Real-Time Safety & SecOC Demo",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark-mode tactical styling
st.markdown(
    """
    <style>
    .stApp { background-color: #0b1120; color: #e2e8f0; }
    .state-badge {
        padding: 12px 16px; border-radius: 8px; font-weight: 700;
        font-size: 1.15rem; text-align: center; margin-bottom: 10px;
    }
    .l1 { background: #064e3b; color: #6ee7b7; border: 1px solid #10b981; }
    .l2 { background: #78350f; color: #fcd34d; border: 1px solid #f59e0b; }
    .l3 { background: #7f1d1d; color: #fca5a5; border: 1px solid #ef4444; }
    .fs { background: #334155; color: #cbd5e1; border: 1px solid #94a3b8; }
    .metric-card {
        background: #111827; border: 1px solid #1f2937;
        border-radius: 8px; padding: 10px 14px; margin-bottom: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_manifest() -> pd.DataFrame:
    splits_csv = get_data_root() / "manifests" / "splits.csv"
    if not splits_csv.exists():
        return pd.DataFrame()
    return pd.read_csv(splits_csv)


def init_state(episode_path: str) -> None:
    npz = np.load(episode_path)
    st.session_state.raw_ep = npz["raw"].astype(np.float64)
    st.session_state.z_ep = npz["z"].astype(np.float64)
    st.session_state.true_label = int(npz["label"])
    st.session_state.frame_idx = 0
    st.session_state.playing = False
    st.session_state.button_ack = False
    st.session_state.inject_replay = False
    st.session_state.inject_tamper = False
    st.session_state.inject_conflict = False
    st.session_state.engine = MultimodalFusionEngine(CANONICAL_FEATURES, window_seconds=3.0, fps=30.0)
    st.session_state.fsm = DeterministicSafetyFSM(handshake_timeout_s=4.0)
    st.session_state.mrm = MRMSimulator(initial_speed_kmh=90.0, a_req_mps2=-2.0)
    st.session_state.hsm = VirtualHSM()
    st.session_state.esc = ESCGatewayVerifier(key=st.session_state.hsm.shared_key)
    st.session_state.denm = VolatileDENMRingBuffer(maxlen=16)
    st.session_state.last_valid_frame = None
    st.session_state.trace = []


def render_topdown_kinematics(kin) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.2, 2.3), facecolor="#0f172a")
    ax.set_facecolor("#1e293b")
    # Road: 2 lanes + right shoulder (y in [-3.5, 5.5])
    ax.axhspan(-3.5, 2.0, color="#334155", alpha=0.8)
    ax.axhspan(2.0, 5.2, color="#475569", alpha=0.7)
    ax.axhline(0.0, color="#94a3b8", linestyle="--", linewidth=1)
    ax.axhline(2.0, color="#facc15", linestyle="-", linewidth=1.5)
    ax.text(kin.x_longitudinal_m - 18, 3.8, "RIGHT SHOULDER (MRM TARGET)", color="#fde047", fontsize=7)

    # Ego vehicle rectangle
    vx, vy = kin.x_longitudinal_m, kin.y_lateral_m
    car_color = "#ef4444" if kin.active else "#38bdf8"
    rect = patches.Rectangle((vx - 2.2, vy - 0.9), 4.4, 1.8, facecolor=car_color, edgecolor="white", linewidth=1.2)
    ax.add_patch(rect)
    if kin.hazards_on:
        ax.scatter([vx - 2.2, vx + 2.2], [vy - 0.9, vy + 0.9], color="#fbbf24", s=45, zorder=5)

    ax.set_xlim(vx - 20, vx + 45)
    ax.set_ylim(-3.5, 5.5)
    ax.set_xlabel("Longitudinal Distance (m)", color="#cbd5e1", fontsize=8)
    ax.tick_params(colors="#94a3b8", labelsize=7)
    ax.set_yticks([0.0, 3.5])
    ax.set_yticklabels(["Lane", "Shoulder"])
    fig.tight_layout()
    return fig


def main() -> None:
    st.title("🛡️ CABINGUARD-ADI — Live Multimodal Safety, SecOC & V2X Demo")
    st.caption("TSYP14 Research Prototype | Zero-Compliance In-Cabin Detection | Simulation-Only Vehicle & SecOC Harness")

    df = load_manifest()
    if df.empty:
        st.error("No prepared dataset manifest found at data/manifests/splits.csv. Run scripts/fetch_and_prepare_data.py first.")
        return

    with st.sidebar:
        st.header("Episode & Scenario Control")
        cls_filter = st.selectbox(
            "Filter Scenario Class",
            options=["ALL"] + [SCENARIO_CLASSES[i] for i in range(5)],
            index=0,
        )
        sub_df = df if cls_filter == "ALL" else df[df["scenario_name"] == cls_filter]
        ep_options = sub_df["sample_id"].tolist()
        selected_id = st.selectbox("Select Episode", options=ep_options, index=0)
        selected_row = sub_df[sub_df["sample_id"] == selected_id].iloc[0]

        if "current_ep_id" not in st.session_state or st.session_state.current_ep_id != selected_id:
            st.session_state.current_ep_id = selected_id
            init_state(selected_row["path"])

        c1, c2, c3 = st.columns(3)
        if c1.button("▶ Play"):
            st.session_state.playing = True
        if c2.button("⏸ Pause"):
            st.session_state.playing = False
        if c3.button("⏮ Reset"):
            init_state(selected_row["path"])

        st.divider()
        st.subheader("Interactive Driver & Adversarial Controls")
        if st.button("✅ Driver Override / Button Ack"):
            st.session_state.button_ack = True
        if st.button("🔁 Inject Replay Attack (0x1B4)"):
            st.session_state.inject_replay = True
        if st.button("🛠️ Inject Tampered Payload"):
            st.session_state.inject_tamper = True
        st.session_state.inject_conflict = st.checkbox(
            "⚠️ Inject Sensor Conflict (Slump >45° + Lumbar >85%)",
            value=st.session_state.get("inject_conflict", False),
        )

    raw_ep = st.session_state.raw_ep
    z_ep = st.session_state.z_ep
    f_idx = min(st.session_state.frame_idx, len(raw_ep) - 1)

    raw_frame = raw_ep[f_idx].copy()
    z_frame = z_ep[f_idx].copy()
    if st.session_state.inject_conflict:
        raw_frame[FEAT_IDX["head_pitch"]] = 55.0
        raw_frame[FEAT_IDX["lumbar_contact"]] = 0.95
        z_frame[FEAT_IDX["head_pitch"]] = 4.2

    ts = f_idx / 30.0
    fout = st.session_state.engine.step(raw_frame, z_frame)
    dec = st.session_state.fsm.step(
        c_fusion=fout.c_fusion,
        uncertainty=fout.uncertainty,
        p_conflict=fout.p_conflict,
        a_sources=fout.a_sources,
        predicted_class=fout.predicted_class,
        temporal_state=fout.trajectory_state,
        steering_torque_nm=raw_frame[FEAT_IDX["steering_torque"]],
        steering_torque_rate_nm_s=raw_frame[FEAT_IDX["steering_torque_rate"]],
        button_ack=st.session_state.button_ack,
        timestamp=ts,
    )
    st.session_state.button_ack = False

    kin = st.session_state.mrm.step(
        dt=1.0 / 30.0,
        mrm_triggered=(dec.state == FSMState.LEVEL_3_EMERGENCY_MRM),
        lock_eps=dec.lock_eps,
    )

    # SecOC CAN-FD 0x1B4 generation & verification
    sec_frame = st.session_state.hsm.build_mrm_frame(a_req_mps2=dec.a_req_mps2, lock_eps=dec.lock_eps)
    if st.session_state.inject_replay and st.session_state.last_valid_frame is not None:
        test_frame = st.session_state.last_valid_frame
        st.session_state.inject_replay = False
    elif st.session_state.inject_tamper:
        test_frame = SecOCCANFDFrame(
            can_id=sec_frame.can_id,
            payload=b"\xDE\xAD\xBE\xEF\x00\x00\x00\x00",
            fv_lsb=sec_frame.fv_lsb,
            mac_28bit=sec_frame.mac_28bit,
            full_fv=sec_frame.full_fv,
            a_req_mps2=0.0,
            lock_eps=False,
        )
        st.session_state.inject_tamper = False
    else:
        test_frame = sec_frame
        st.session_state.last_valid_frame = sec_frame

    sec_res = st.session_state.esc.verify(test_frame)

    # ETSI DENM V2X packet on Level 2/3
    denm_pkt = None
    if dec.state in (FSMState.LEVEL_2_PRODROMAL_VERIFY, FSMState.LEVEL_3_EMERGENCY_MRM):
        denm_pkt = st.session_state.denm.build_and_push(
            predicted_class=fout.predicted_class if fout.predicted_class in (1, 2, 3) else 1,
            c_fusion=dec.c_fusion,
            heading_deg=90.0 + np.degrees(kin.heading_rad),
        )

    st.session_state.trace.append({
        "t": ts,
        "z_pitch": float(fout.z_vector[FEAT_IDX["head_pitch"]]),
        "z_hr": float(fout.z_vector[FEAT_IDX["heart_rate"]]),
        "z_lumbar": float(fout.z_vector[FEAT_IDX["lumbar_contact"]]),
        "z_torque": float(fout.z_vector[FEAT_IDX["steering_torque"]]),
        "c_fusion": dec.c_fusion,
        "u": dec.uncertainty,
    })

    # Layout: 3 columns
    col1, col2, col3 = st.columns([1.15, 1.0, 1.15])

    with col1:
        st.subheader("1. Multimodal Signals & Z-Scores")
        st.caption(f"Frame {f_idx}/{len(raw_ep)-1} ({ts:.2f} s @ 30 Hz) | Source: `{selected_row['source_dataset']}` | Ground Truth: `{selected_row['scenario_name']}`")
        trace_df = pd.DataFrame(st.session_state.trace[-90:]).set_index("t")
        st.line_chart(trace_df[["z_pitch", "z_hr", "z_lumbar", "z_torque"]], height=230)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Pitch (°)", f"{raw_frame[FEAT_IDX['head_pitch']]:.1f}")
        m2.metric("PERCLOS", f"{raw_frame[FEAT_IDX['perclos']]:.2f}")
        m3.metric("BCG HR (bpm)", f"{raw_frame[FEAT_IDX['heart_rate']]:.1f}")
        m4.metric("Lumbar (%)", f"{raw_frame[FEAT_IDX['lumbar_contact']]*100:.0f}%")

    with col2:
        st.subheader("2. Fusion & Deterministic FSM")
        css_cls = {
            FSMState.LEVEL_1_NOMINAL: "l1",
            FSMState.LEVEL_2_PRODROMAL_VERIFY: "l2",
            FSMState.LEVEL_3_EMERGENCY_MRM: "l3",
            FSMState.FAIL_SILENT: "fs",
        }[dec.state]
        st.markdown(f'<div class="state-badge {css_cls}">{dec.state.value}</div>', unsafe_allow_html=True)

        f1, f2, f3 = st.columns(3)
        f1.metric("C_fusion", f"{dec.c_fusion:.3f}")
        f2.metric("Uncertainty U_t", f"{dec.uncertainty:.3f}")
        f3.metric("P_conflict / A_src", f"{int(dec.p_conflict)} / {dec.a_sources:.2f}")

        st.write(f"**Predicted Etiology:** `{fout.predicted_label}` | **Temporal:** `{fout.trajectory_state.value}` | **LockEPS:** `{dec.lock_eps}`")
        if dec.state == FSMState.LEVEL_2_PRODROMAL_VERIFY:
            st.warning(f"⏱️ Cognitive Handshake Countdown: **{dec.handshake_remaining_s:.2f} s** remaining (4.0 s limit)")
            st.progress(min(1.0, dec.timer_hs_s / 4.0))
        elif dec.state == FSMState.LEVEL_3_EMERGENCY_MRM:
            st.error(f"🚨 EMERGENCY MRM ACTIVE | a_req = {dec.a_req_mps2:.1f} m/s² | Phase: {kin.step_phase}")
        elif dec.state == FSMState.FAIL_SILENT:
            st.info("🛡️ FAIL-SILENT ABSTENTION: Autonomous actuation yielded safely.")

    with col3:
        st.subheader("3. SecOC 0x1B4, ETSI DENM & Kinematics")
        if sec_res.accepted:
            st.success(f"ESC Gateway: **{sec_res.status.value}** ({sec_res.latency_us:.1f} µs)")
        else:
            st.error(f"ESC Gateway: **{sec_res.status.value}** ({sec_res.latency_us:.1f} µs)")
        st.json(test_frame.to_hex_summary())

        if denm_pkt is not None:
            st.caption("ETSI EN 302 637-3 DENM Broadcast (Zero PII / Volatile RAM):")
            st.json(denm_pkt.to_dict())

        fig = render_topdown_kinematics(kin)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            f"Speed: {kin.speed_kmh:.1f} km/h | Hazards: {kin.hazards_on} | "
            f"PARK: {kin.park_engaged} | EPB: {kin.epb_engaged} | Doors Unlocked: {kin.doors_unlocked}"
        )

    if st.session_state.playing and f_idx < len(raw_ep) - 1:
        st.session_state.frame_idx += 1
        time.sleep(1.0 / 30.0)
        st.rerun()


if __name__ == "__main__":
    main()
