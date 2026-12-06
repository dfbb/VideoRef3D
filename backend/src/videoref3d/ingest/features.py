"""Automatic kinematic feature extraction and quality diagnostics for canonical ``vref22`` clips."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np

from videoref3d.motions.clip_io import MotionClip, compute_foot_contact
from videoref3d.motions.quat import q_normalize
from videoref3d.motions.skeleton import (
    compute_pose_feature,
    extract_heading_yaw_rad,
    forward_kinematics,
)
from videoref3d.schema.constants import FPS, VREF22_INDEX

ROOT_MOTION_DISP_THRESH_M: float = 0.25
LOOP_POS_RMSE_THRESH_M: float = 0.12
LOOP_VEL_RMSE_THRESH_MPS: float = 0.85
AIRTIME_MIN_CONSEC_FRAMES: int = 4
FLOOR_PENETRATION_THRESH_M: float = -0.05
ROOT_JUMP_SPIKE_THRESH_M: float = 0.50
JOINT_JUMP_SPIKE_THRESH_M: float = 1.50

STRIKE_BONES: tuple[str, ...] = (
    "LeftHand",
    "RightHand",
    "LeftFoot",
    "RightFoot",
    "LeftShin",
    "RightShin",
)
STRIKE_SPEED_THRESH_MPS: float = 2.5
STRIKE_DECEL_THRESH_MPS2: float = 12.0
STRIKE_NMS_RADIUS_FRAMES: int = 3
MAX_STRIKE_CANDIDATES: int = 12


def _wrap_deg(angle_deg: float) -> float:
    return ((angle_deg + 180.0) % 360.0) - 180.0


def _longest_true_run(mask: np.ndarray) -> int:
    best = 0
    cur = 0
    for flag in mask:
        if bool(flag):
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def _linear_speeds(positions: np.ndarray, fps: float) -> np.ndarray:
    """Compute per-frame linear speed ``(T,)`` in m/s for joint positions ``(T, 3)``."""
    t_len = positions.shape[0]
    if t_len <= 1 or fps <= 0.0:
        return np.zeros((t_len,), dtype=np.float64)
    vel = np.empty_like(positions, dtype=np.float64)
    vel[0] = (positions[1] - positions[0]) * fps
    vel[-1] = (positions[-1] - positions[-2]) * fps
    if t_len > 2:
        vel[1:-1] = (positions[2:] - positions[:-2]) * (0.5 * fps)
    return np.linalg.norm(vel, axis=-1)


def _detect_strike_candidates(world_pos: np.ndarray, fps: float) -> list[dict[str, Any]]:
    """Detect candidate combat impact frames via end-effector speed peak + sudden deceleration."""
    t_len = world_pos.shape[0]
    if t_len < 3 or fps <= 0.0:
        return []

    raw_candidates: list[dict[str, Any]] = []
    for bone_name in STRIKE_BONES:
        j_idx = VREF22_INDEX[bone_name]
        pos = world_pos[:, j_idx, :].astype(np.float64, copy=False)
        speeds = _linear_speeds(pos, fps)

        bone_peaks: list[dict[str, Any]] = []
        for t in range(1, t_len - 1):
            s_cur = float(speeds[t])
            if s_cur < STRIKE_SPEED_THRESH_MPS:
                continue
            if s_cur < float(speeds[t - 1]) or s_cur < float(speeds[t + 1]):
                continue
            # Require at least one strict neighbor drop to avoid flat constant-speed runs
            if s_cur == float(speeds[t - 1]) and s_cur == float(speeds[t + 1]):
                continue

            # Measure immediate deceleration over 1- and 2-frame post-peak windows
            decel_1 = max(0.0, (s_cur - float(speeds[t + 1])) * fps)
            decel_2 = 0.0
            if t + 2 < t_len:
                decel_2 = max(0.0, (s_cur - float(speeds[t + 2])) * (0.5 * fps))
            decel = max(decel_1, decel_2)
            if decel < STRIKE_DECEL_THRESH_MPS2:
                continue

            score = s_cur + 0.08 * decel
            bone_peaks.append(
                {
                    "frame": int(t),
                    "bone": bone_name,
                    "peak_speed_mps": round(s_cur, 3),
                    "decel_mps2": round(decel, 3),
                    "score": round(score, 3),
                }
            )

        # Per-bone non-maximum suppression within +/- STRIKE_NMS_RADIUS_FRAMES
        bone_peaks.sort(key=lambda item: item["score"], reverse=True)
        kept: list[dict[str, Any]] = []
        for cand in bone_peaks:
            if all(abs(cand["frame"] - prev["frame"]) > STRIKE_NMS_RADIUS_FRAMES for prev in kept):
                kept.append(cand)
        raw_candidates.extend(kept)

    raw_candidates.sort(key=lambda item: (-item["score"], item["frame"], item["bone"]))
    return raw_candidates[:MAX_STRIKE_CANDIDATES]


def extract_kinematic_features(clip: MotionClip) -> dict[str, Any]:
    """Extract deterministic kinematic descriptors and quality flags for a ``MotionClip``.

    Returns a dictionary containing:
    - ``duration_frames`` (``int``)
    - ``motion_type`` (``"root_motion"`` if net XZ displacement > 0.25 m else ``"in_place"``)
    - ``displacement_xz`` (``tuple[float, float]``): ``(dx, dz)`` in meters
    - ``displacement_m`` (``float``): Euclidean XZ displacement magnitude in meters
    - ``delta_yaw_deg`` (``float``): signed heading change wrapped to ``[-180, 180]``
    - ``is_loopable`` (``bool``): entry/exit heading-normalized pose distance below threshold
    - ``has_airtime`` (``bool``): at least 4 consecutive frames with both feet off contact
    - ``strike_candidates`` (``list[dict]``): peak speed + rapid decel frames on limbs
    - ``quality_flags`` (``list[str]``): floor penetration, extreme jump spikes, NaN checks
    """
    fps = float(clip.fps if clip.fps > 0 else FPS)
    rp_raw = np.asarray(clip.root_pos, dtype=np.float64)
    rot_raw = np.asarray(clip.local_rot_xyzw, dtype=np.float64)
    t_len = int(rp_raw.shape[0])

    quality_flags: list[str] = []
    if t_len == 0:
        quality_flags.append("empty_clip")
        return {
            "duration_frames": 0,
            "motion_type": "in_place",
            "displacement_xz": (0.0, 0.0),
            "displacement_m": 0.0,
            "delta_yaw_deg": 0.0,
            "is_loopable": False,
            "has_airtime": False,
            "strike_candidates": [],
            "quality_flags": quality_flags,
        }

    has_nonfinite = bool(not np.all(np.isfinite(rp_raw)) or not np.all(np.isfinite(rot_raw)))
    if has_nonfinite:
        quality_flags.append("nan_values")
        rp = np.nan_to_num(rp_raw, nan=0.0, posinf=0.0, neginf=0.0)
        rot = np.nan_to_num(rot_raw, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        rp = rp_raw
        rot = rot_raw

    rot_unit = q_normalize(rot).astype(np.float32)
    rp_f32 = rp.astype(np.float32)
    wpos, _ = forward_kinematics(rp_f32, rot_unit)

    dx = float(rp[-1, 0] - rp[0, 0])
    dz = float(rp[-1, 2] - rp[0, 2])
    disp_m = float(math.hypot(dx, dz))
    motion_type: Literal["root_motion", "in_place"] = (
        "root_motion" if disp_m > ROOT_MOTION_DISP_THRESH_M else "in_place"
    )

    yaw0 = float(extract_heading_yaw_rad(rot_unit[0, 0]))
    yaw1 = float(extract_heading_yaw_rad(rot_unit[-1, 0]))
    delta_yaw_deg = float(_wrap_deg(math.degrees(yaw1 - yaw0)))

    # Entry/exit pose continuity distance for loopability
    is_loopable = False
    if t_len >= 2:
        entry = (
            clip.entry_feat.astype(np.float64)
            if clip.entry_feat is not None and clip.entry_feat.size == 132 and not has_nonfinite
            else compute_pose_feature(rp_f32, rot_unit, 0, fps=round(fps)).astype(np.float64)
        )
        exit_f = (
            clip.exit_feat.astype(np.float64)
            if clip.exit_feat is not None and clip.exit_feat.size == 132 and not has_nonfinite
            else compute_pose_feature(rp_f32, rot_unit, t_len - 1, fps=round(fps)).astype(np.float64)
        )
        if np.all(np.isfinite(entry)) and np.all(np.isfinite(exit_f)):
            rmse_pos = float(np.sqrt(np.mean((exit_f[:66] - entry[:66]) ** 2)))
            rmse_vel = float(np.sqrt(np.mean((exit_f[66:] - entry[66:]) ** 2)))
            is_loopable = rmse_pos < LOOP_POS_RMSE_THRESH_M and rmse_vel < LOOP_VEL_RMSE_THRESH_MPS

    # Foot contact airtime check (>= 4 consecutive frames with both feet ungrounded)
    if clip.foot_contact is not None and clip.foot_contact.shape == (t_len, 2) and not has_nonfinite:
        fc = clip.foot_contact
    else:
        fc = compute_foot_contact(wpos, fps=round(fps))
    both_off = (fc[:, 0] == 0) & (fc[:, 1] == 0)
    has_airtime = _longest_true_run(both_off) >= AIRTIME_MIN_CONSEC_FRAMES

    # Quality flags: floor penetration & single-frame jump spikes
    min_y = float(np.min(wpos[:, :, 1]))
    if min_y < FLOOR_PENETRATION_THRESH_M:
        quality_flags.append("floor_penetration")

    if t_len >= 2:
        root_step = np.linalg.norm(rp[1:] - rp[:-1], axis=-1)
        if float(np.max(root_step)) > ROOT_JUMP_SPIKE_THRESH_M:
            quality_flags.append("root_jump_spike")

        joint_step = np.linalg.norm(
            wpos[1:].astype(np.float64) - wpos[:-1].astype(np.float64),
            axis=-1,
        )
        if float(np.max(joint_step)) > JOINT_JUMP_SPIKE_THRESH_M:
            quality_flags.append("joint_velocity_spike")

    strike_candidates = _detect_strike_candidates(wpos, fps)

    return {
        "duration_frames": t_len,
        "motion_type": motion_type,
        "displacement_xz": (round(dx, 5), round(dz, 5)),
        "displacement_m": round(disp_m, 5),
        "delta_yaw_deg": round(delta_yaw_deg, 3),
        "is_loopable": bool(is_loopable),
        "has_airtime": bool(has_airtime),
        "strike_candidates": strike_candidates,
        "quality_flags": quality_flags,
    }
