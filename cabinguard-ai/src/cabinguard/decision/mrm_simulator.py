"""
Vehicle Minimum Risk Maneuver (MRM) Kinematics Simulator for CABINGUARD-ADI.

Simulates the 4-step MRM sequence (SIMULATION ONLY — no real vehicle bus):
  Step 1 (T = 0): Hazard lights + cabin/external acoustic-visual alarm
  Step 2: Radar-modulated ACC deceleration at a_req = -2.0 m/s^2
  Step 3: Damped shoulder pull-over / outer-lane lateral bias
  Step 4 (v = 0 km/h): PARK + EPB (Electronic Parking Brake) + Door Unlock
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class VehicleKinematicsState:
    active: bool
    step_phase: str          # STANDBY | HAZARDS_ACC | SHOULDER_PULLOVER | PARKED_SAFE
    t_mrm_s: float
    speed_mps: float
    speed_kmh: float
    accel_mps2: float
    x_longitudinal_m: float
    y_lateral_m: float       # 0.0 = lane center, +3.5 = right shoulder
    heading_rad: float
    hazards_on: bool
    alarm_on: bool
    acc_active: bool
    eps_pullover_active: bool
    lock_eps: bool
    park_engaged: bool
    epb_engaged: bool
    doors_unlocked: bool


class MRMSimulator:
    """4-step Minimum Risk Maneuver kinematic simulator."""

    def __init__(
        self,
        initial_speed_kmh: float = 90.0,
        a_req_mps2: float = -2.0,
        shoulder_offset_m: float = 3.5,
    ):
        self.initial_speed_mps = initial_speed_kmh / 3.6
        self.a_req_mps2 = float(a_req_mps2)
        self.shoulder_offset_m = float(shoulder_offset_m)
        self.reset(initial_speed_kmh=initial_speed_kmh)

    def reset(self, initial_speed_kmh: float | None = None) -> None:
        if initial_speed_kmh is not None:
            self.initial_speed_mps = initial_speed_kmh / 3.6
        self.active = False
        self.t_mrm_s = 0.0
        self.speed_mps = self.initial_speed_mps
        self.x_m = 0.0
        self.y_m = 0.0
        self.heading_rad = 0.0
        self.lock_eps = False
        self.park_engaged = False
        self.epb_engaged = False
        self.doors_unlocked = False

    def step(
        self,
        dt: float,
        mrm_triggered: bool,
        lock_eps: bool = False,
        radar_gap_factor: float = 1.0,
    ) -> VehicleKinematicsState:
        """
        Advance vehicle kinematics by dt seconds.
        radar_gap_factor in [0.5, 1.5] modulates deceleration smoothly when traffic ahead is close.
        """
        if not mrm_triggered and not self.active:
            # Nominal cruising
            self.x_m += self.speed_mps * dt
            return VehicleKinematicsState(
                active=False,
                step_phase="STANDBY",
                t_mrm_s=0.0,
                speed_mps=self.speed_mps,
                speed_kmh=self.speed_mps * 3.6,
                accel_mps2=0.0,
                x_longitudinal_m=self.x_m,
                y_lateral_m=self.y_m,
                heading_rad=0.0,
                hazards_on=False,
                alarm_on=False,
                acc_active=False,
                eps_pullover_active=False,
                lock_eps=False,
                park_engaged=False,
                epb_engaged=False,
                doors_unlocked=False,
            )

        self.active = True
        self.lock_eps = bool(lock_eps)
        self.t_mrm_s += dt

        if self.speed_mps <= 0.01:
            # Step 4: Full stop reached -> PARK + EPB + Door Unlock
            self.speed_mps = 0.0
            self.heading_rad = 0.0
            self.park_engaged = True
            self.epb_engaged = True
            self.doors_unlocked = True
            return VehicleKinematicsState(
                active=True,
                step_phase="PARKED_SAFE",
                t_mrm_s=self.t_mrm_s,
                speed_mps=0.0,
                speed_kmh=0.0,
                accel_mps2=0.0,
                x_longitudinal_m=self.x_m,
                y_lateral_m=self.y_m,
                heading_rad=0.0,
                hazards_on=True,
                alarm_on=True,
                acc_active=False,
                eps_pullover_active=False,
                lock_eps=self.lock_eps,
                park_engaged=True,
                epb_engaged=True,
                doors_unlocked=True,
            )

        # Step 1 + Step 2: Hazards + Radar-modulated ACC deceleration (-2.0 m/s^2)
        accel = self.a_req_mps2 * float(np.clip(radar_gap_factor, 0.5, 1.5))
        new_speed = max(0.0, self.speed_mps + accel * dt)
        avg_speed = 0.5 * (self.speed_mps + new_speed)
        self.speed_mps = new_speed
        self.x_m += avg_speed * dt

        # Step 3: Damped shoulder pull-over (first-order critically damped approach to shoulder_offset_m)
        eps_pullover = False
        if self.t_mrm_s >= 0.5 and self.y_m < self.shoulder_offset_m - 0.02:
            eps_pullover = True
            lat_error = self.shoulder_offset_m - self.y_m
            lat_vel = min(0.8, 0.55 * lat_error)  # damped <= 0.8 m/s lateral velocity
            self.y_m = min(self.shoulder_offset_m, self.y_m + lat_vel * dt)
            self.heading_rad = float(np.arctan2(lat_vel, max(avg_speed, 1.0)))
            step_phase = "SHOULDER_PULLOVER"
        else:
            self.heading_rad = 0.0
            step_phase = "HAZARDS_ACC"

        return VehicleKinematicsState(
            active=True,
            step_phase=step_phase,
            t_mrm_s=self.t_mrm_s,
            speed_mps=self.speed_mps,
            speed_kmh=self.speed_mps * 3.6,
            accel_mps2=accel,
            x_longitudinal_m=self.x_m,
            y_lateral_m=self.y_m,
            heading_rad=self.heading_rad,
            hazards_on=True,
            alarm_on=True,
            acc_active=True,
            eps_pullover_active=eps_pullover,
            lock_eps=self.lock_eps,
            park_engaged=False,
            epb_engaged=False,
            doors_unlocked=False,
        )
