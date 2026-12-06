"""Canonical vref22 forward kinematics and Motion Matching pose features."""

from __future__ import annotations

import numpy as np

from videoref3d.motions.quat import q_from_axis_angle, q_mul, q_normalize, q_rotate
from videoref3d.schema.constants import (
    FPS,
    VREF22_JOINTS,
    VREF22_PARENTS,
    VREF22_REST_OFFSETS,
)

NUM_VREF22_JOINTS: int = len(VREF22_JOINTS)
POSE_FEATURE_DIM: int = NUM_VREF22_JOINTS * 3 * 2  # 132

VREF22_OFFSETS_NP: np.ndarray = np.asarray(VREF22_REST_OFFSETS, dtype=np.float32)


def extract_heading_yaw_rad(hips_rot_xyzw: np.ndarray) -> np.ndarray:
    """Extract yaw heading angle (rad around +Y, 0 facing +Z) from Hips rotation(s).

    Falls back to projected local +Y/+X axis when the character is lying flat
    so the result is always finite.
    """
    q = q_normalize(np.asarray(hips_rot_xyzw, dtype=np.float64))
    fwd_z = np.broadcast_to(np.array([0.0, 0.0, 1.0]), q.shape[:-1] + (3,))
    fwd = q_rotate(q, fwd_z)
    horiz_sq = fwd[..., 0] ** 2 + fwd[..., 2] ** 2

    # Fallback when supine/prone (local +Z points nearly vertical)
    up_y = np.broadcast_to(np.array([0.0, 1.0, 0.0]), q.shape[:-1] + (3,))
    up = q_rotate(q, up_y)
    use_up = horiz_sq < 1e-6
    fx = np.where(use_up, up[..., 0], fwd[..., 0])
    fz = np.where(use_up, up[..., 2], fwd[..., 2])
    zero_both = (fx * fx + fz * fz) < 1e-8
    return np.where(zero_both, 0.0, np.arctan2(fx, fz))


def forward_kinematics(
    root_pos: np.ndarray,
    delta_rot_xyzw: np.ndarray,
    height_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world joint positions and rotations for canonical ``vref22`` skeleton.

    Args:
        root_pos: ``(T, 3)`` world Hips positions in meters (Y-up).
        delta_rot_xyzw: ``(T, 22, 4)`` unit local delta rotations relative to canonical T-pose.
        height_scale: Scalar multiplier applied to bone offsets (``1.0`` = canonical SOMA-77).

    Returns:
        ``(world_pos (T, 22, 3) float32, world_rot (T, 22, 4) float32)``.
    """
    rp = np.asarray(root_pos, dtype=np.float64)
    dr = np.asarray(delta_rot_xyzw, dtype=np.float64)

    if rp.ndim != 2 or rp.shape[1] != 3:
        raise ValueError(f"root_pos must have shape (T, 3), got {rp.shape}")
    if dr.ndim != 3 or dr.shape[1:] != (NUM_VREF22_JOINTS, 4):
        raise ValueError(f"delta_rot_xyzw must have shape (T, 22, 4), got {dr.shape}")
    if rp.shape[0] != dr.shape[0]:
        raise ValueError(f"Frame count mismatch: root_pos={rp.shape[0]} vs delta_rot={dr.shape[0]}")

    t_len = rp.shape[0]
    world_pos = np.empty((t_len, NUM_VREF22_JOINTS, 3), dtype=np.float64)
    world_rot = np.empty((t_len, NUM_VREF22_JOINTS, 4), dtype=np.float64)
    offsets = VREF22_OFFSETS_NP.astype(np.float64) * float(height_scale)

    dr_unit = q_normalize(dr)
    world_pos[:, 0] = rp
    world_rot[:, 0] = dr_unit[:, 0]

    for j in range(1, NUM_VREF22_JOINTS):
        p = VREF22_PARENTS[j]
        world_pos[:, j] = world_pos[:, p] + q_rotate(world_rot[:, p], offsets[j])
        world_rot[:, j] = q_normalize(q_mul(world_rot[:, p], dr_unit[:, j]))

    return world_pos.astype(np.float32), world_rot.astype(np.float32)


def compute_pose_feature(
    root_pos: np.ndarray,
    delta_rot_xyzw: np.ndarray,
    frame_idx: int,
    fps: int = FPS,
    height_scale: float = 1.0,
) -> np.ndarray:
    """Compute heading-normalized 132-D ``float16`` pose continuity feature at ``frame_idx``.

    Layout: 22 root-ground-relative joint positions ``(66,)`` followed by 22 joint linear
    velocities in m/s ``(66,)``, both rotated into the actor's frame-``frame_idx`` heading
    frame (invariant to world XZ translation and Y yaw while preserving height above floor).
    """
    rp = np.asarray(root_pos, dtype=np.float32)
    dr = np.asarray(delta_rot_xyzw, dtype=np.float32)
    t_len = rp.shape[0]
    if t_len == 0:
        raise ValueError("Cannot compute pose feature on an empty clip (T=0)")

    idx = frame_idx + t_len if frame_idx < 0 else frame_idx
    if not (0 <= idx < t_len):
        raise IndexError(f"frame_idx {frame_idx} out of range for clip length {t_len}")

    w_start = max(0, idx - 1)
    w_end = min(t_len, idx + 2)
    local_idx = idx - w_start

    wpos, _ = forward_kinematics(rp[w_start:w_end], dr[w_start:w_end], height_scale=height_scale)
    pos_cur = wpos[local_idx].astype(np.float64)

    if wpos.shape[0] == 1:
        vel_cur = np.zeros_like(pos_cur)
    elif local_idx == 0:
        vel_cur = (wpos[1].astype(np.float64) - pos_cur) * float(fps)
    elif local_idx == wpos.shape[0] - 1:
        vel_cur = (pos_cur - wpos[-2].astype(np.float64)) * float(fps)
    else:
        vel_cur = (wpos[local_idx + 1].astype(np.float64) - wpos[local_idx - 1].astype(np.float64)) * (
            0.5 * float(fps)
        )

    origin_xz = np.array([rp[idx, 0], 0.0, rp[idx, 2]], dtype=np.float64)
    rel_pos = pos_cur - origin_xz

    yaw = float(extract_heading_yaw_rad(dr[idx, 0]))
    q_inv_yaw = q_from_axis_angle(np.array([0.0, 1.0, 0.0], dtype=np.float64), -yaw)
    norm_pos = q_rotate(q_inv_yaw, rel_pos)
    norm_vel = q_rotate(q_inv_yaw, vel_cur)

    feat = np.concatenate((norm_pos.reshape(-1), norm_vel.reshape(-1)), axis=0)
    feat = np.clip(feat, -60000.0, 60000.0)
    return feat.astype(np.float16)
