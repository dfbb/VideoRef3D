"""Pure-NumPy 2-Bone analytical limb IK, facing distance alignment, and hit-recoil refinement.

Runs inside ``compile_actor_tracks`` strictly BEFORE automatic QA and ``manual_pose_overrides``,
honoring all actor/beat locks so user-locked segments are never mutated silently.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from videoref3d.motions.quat import q_conj, q_from_axis_angle, q_mul, q_normalize, q_rotate
from videoref3d.motions.skeleton import forward_kinematics
from videoref3d.schema.constants import VREF22_INDEX, VREF22_PARENTS
from videoref3d.schema.locks import is_path_locked
from videoref3d.schema.models import ProjectState

# 2-Bone chains: end_bone -> (root_bone, mid_bone, end_bone, default_pole_local)
_LIMB_CHAINS: dict[str, tuple[str, str, str, np.ndarray]] = {
    "RightHand": ("RightArm", "RightForeArm", "RightHand", np.array([0.0, 0.0, -1.0], dtype=np.float64)),
    "RightForeArm": ("RightArm", "RightForeArm", "RightHand", np.array([0.0, 0.0, -1.0], dtype=np.float64)),
    "LeftHand": ("LeftArm", "LeftForeArm", "LeftHand", np.array([0.0, 0.0, -1.0], dtype=np.float64)),
    "LeftForeArm": ("LeftArm", "LeftForeArm", "LeftHand", np.array([0.0, 0.0, -1.0], dtype=np.float64)),
    "RightFoot": ("RightLeg", "RightShin", "RightFoot", np.array([0.0, 0.0, 1.0], dtype=np.float64)),
    "RightShin": ("RightLeg", "RightShin", "RightFoot", np.array([0.0, 0.0, 1.0], dtype=np.float64)),
    "RightToeBase": ("RightLeg", "RightShin", "RightFoot", np.array([0.0, 0.0, 1.0], dtype=np.float64)),
    "LeftFoot": ("LeftLeg", "LeftShin", "LeftFoot", np.array([0.0, 0.0, 1.0], dtype=np.float64)),
    "LeftShin": ("LeftLeg", "LeftShin", "LeftFoot", np.array([0.0, 0.0, 1.0], dtype=np.float64)),
    "LeftToeBase": ("LeftLeg", "LeftShin", "LeftFoot", np.array([0.0, 0.0, 1.0], dtype=np.float64)),
}


def _quat_from_two_vectors(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Return shortest-arc unit quaternion [x, y, z, w] rotating vector ``u`` onto ``v``."""
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-8 or nv < 1e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    un = u / nu
    vn = v / nv
    dot = float(np.clip(np.dot(un, vn), -1.0, 1.0))
    if dot > 1.0 - 1e-7:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if dot < -1.0 + 1e-7:
        ortho = np.cross(un, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        if float(np.linalg.norm(ortho)) < 1e-5:
            ortho = np.cross(un, np.array([1.0, 0.0, 0.0], dtype=np.float64))
        ortho /= max(float(np.linalg.norm(ortho)), 1e-8)
        return q_from_axis_angle(ortho, math.pi)
    axis = np.cross(un, vn)
    angle = math.acos(dot)
    return q_from_axis_angle(axis, angle)


def solve_two_bone_ik_frame(
    delta_rot_frame: np.ndarray,
    world_pos_frame: np.ndarray,
    world_rot_frame: np.ndarray,
    *,
    end_bone: str,
    target_world_pos: np.ndarray,
    weight: float = 1.0,
) -> np.ndarray | None:
    """Analytically solve 2-Bone IK for a single frame, returning updated ``(22, 4)`` ``delta_rot``."""
    chain = _LIMB_CHAINS.get(end_bone)
    if chain is None or weight <= 1e-4:
        return None
    root_name, mid_name, tip_name, default_pole = chain
    j_root = VREF22_INDEX[root_name]
    j_mid = VREF22_INDEX[mid_name]
    j_end = VREF22_INDEX[tip_name]
    j_parent = VREF22_PARENTS[j_root]

    a = world_pos_frame[j_root].astype(np.float64)
    b = world_pos_frame[j_mid].astype(np.float64)
    c = world_pos_frame[j_end].astype(np.float64)
    t_raw = np.asarray(target_world_pos, dtype=np.float64)
    if not np.all(np.isfinite(t_raw)):
        return None

    w = float(np.clip(weight, 0.0, 1.0))
    t_goal = (1.0 - w) * c + w * t_raw

    v1 = b - a
    v2 = c - b
    l1 = float(np.linalg.norm(v1))
    l2 = float(np.linalg.norm(v2))
    if l1 < 1e-4 or l2 < 1e-4:
        return None

    d_vec = t_goal - a
    d_raw = float(np.linalg.norm(d_vec))
    if d_raw < 1e-5:
        return None
    d_min = max(0.05, abs(l1 - l2) + 0.02)
    d_max = (l1 + l2) * 0.992
    d_clamped = float(np.clip(d_raw, d_min, d_max))
    d_dir = d_vec / d_raw
    d_target = d_dir * d_clamped

    # Bend plane normal (preserve natural elbow/knee bend direction to avoid hyperextension flips)
    bend_axis = np.cross(v1, v2)
    bend_norm = float(np.linalg.norm(bend_axis))
    if bend_norm > 1e-5:
        bend_axis = bend_axis / bend_norm
    else:
        pole_w = q_rotate(world_rot_frame[0].astype(np.float64), default_pole)
        bend_axis = np.cross(v1, pole_w)
        bn2 = float(np.linalg.norm(bend_axis))
        if bn2 > 1e-5:
            bend_axis = bend_axis / bn2
        else:
            bend_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    cur_len = float(np.linalg.norm(c - a))
    cos_cur = float(np.clip((l1 * l1 + l2 * l2 - cur_len * cur_len) / (2.0 * l1 * l2), -1.0, 1.0))
    cos_tgt = float(np.clip((l1 * l1 + l2 * l2 - d_clamped * d_clamped) / (2.0 * l1 * l2), -1.0, 1.0))
    delta_beta = math.acos(cos_cur) - math.acos(cos_tgt)

    # Pick rotation sign around bend_axis that achieves d_clamped distance
    q_mid_pos = q_from_axis_angle(bend_axis, delta_beta)
    q_mid_neg = q_from_axis_angle(bend_axis, -delta_beta)
    ac_pos = v1 + q_rotate(q_mid_pos, v2)
    ac_neg = v1 + q_rotate(q_mid_neg, v2)
    if abs(float(np.linalg.norm(ac_pos)) - d_clamped) <= abs(float(np.linalg.norm(ac_neg)) - d_clamped):
        q_mid_world = q_mid_pos
        ac_after = ac_pos
    else:
        q_mid_world = q_mid_neg
        ac_after = ac_neg

    q_root_world = _quat_from_two_vectors(ac_after, d_target)

    q_p = world_rot_frame[j_parent].astype(np.float64)
    q_a = world_rot_frame[j_root].astype(np.float64)
    q_b = world_rot_frame[j_mid].astype(np.float64)

    q_a_new = q_normalize(q_mul(q_root_world, q_a))
    q_b_new = q_normalize(q_mul(q_root_world, q_mul(q_mid_world, q_b)))

    out = delta_rot_frame.astype(np.float64).copy()
    out[j_root] = q_normalize(q_mul(q_conj(q_p), q_a_new))
    out[j_mid] = q_normalize(q_mul(q_conj(q_a_new), q_b_new))
    return out


def apply_contact_refinement(
    project: ProjectState,
    root_pos: dict[str, np.ndarray],
    delta_rot: dict[str, np.ndarray],
    height_scales: dict[str, float],
    contact_events: list[dict[str, Any]],
) -> set[str]:
    """Refine strike-contact reach (smooth XZ approach + 2-Bone Limb IK + defender recoil).

    Returns the set of actor IDs whose tracks were updated (caller should recompute FK).
    Respects ``project.locks`` so locked beats/actors are left strictly untouched.
    """
    if not contact_events:
        return set()

    beat_map = {b.id: b for b in project.beats}
    modified_actors: set[str] = set()

    for ev in contact_events:
        beat_id = str(ev.get("beat_id", ""))
        atk_id = str(ev.get("attacker", ""))
        def_id = str(ev.get("defender", ""))
        hf = int(ev.get("hit_frame", -1))
        bone_a = str(ev.get("bone_a", ""))
        bone_b = str(ev.get("bone_b", ""))
        target_dist = float(ev.get("target_dist_m", 0.06))

        if atk_id not in root_pos or def_id not in root_pos:
            continue
        t_len = int(root_pos[atk_id].shape[0])
        if not (0 <= hf < t_len):
            continue

        beat = beat_map.get(beat_id)
        if beat is None:
            continue
        bs = max(0, int(beat.frames.start))
        be = min(t_len, int(beat.frames.end))
        if be - bs < 4:
            continue

        if is_path_locked(f"beat.{beat_id}", project.locks):
            continue
        atk_locked = is_path_locked(f"cast.{atk_id}", project.locks)
        def_locked = is_path_locked(f"cast.{def_id}", project.locks)

        ja = VREF22_INDEX.get(bone_a)
        jb = VREF22_INDEX.get(bone_b)
        if ja is None or jb is None:
            continue

        # 1. Smooth in-beat XZ engagement distance alignment (eliminates >1m air-punching)
        wp_a, wr_a = forward_kinematics(root_pos[atk_id], delta_rot[atk_id], height_scale=height_scales[atk_id])
        wp_b, _ = forward_kinematics(root_pos[def_id], delta_rot[def_id], height_scale=height_scales[def_id])
        bone_vec_xz = wp_b[hf, jb, [0, 2]].astype(np.float64) - wp_a[hf, ja, [0, 2]].astype(np.float64)
        bone_dist_xz = float(np.linalg.norm(bone_vec_xz))
        root_vec_xz = root_pos[def_id][hf, [0, 2]] - root_pos[atk_id][hf, [0, 2]]
        root_dist_xz = float(np.linalg.norm(root_vec_xz))

        is_rigid_pair = bool(beat.resolution and beat.resolution.pair_id)
        if not is_rigid_pair and bone_dist_xz > 0.35 and root_dist_xz > 0.78 and (not atk_locked or not def_locked):
            # Pull closer smoothly inside [bs, be) while keeping root_dist >= 0.75m (zero capsule penetration)
            desired_close = min(bone_dist_xz - 0.14, max(0.0, root_dist_xz - 0.75), 2.2)
            if desired_close > 0.05:
                dir_xz = bone_vec_xz / max(bone_dist_xz, 1e-6)
                # Raised cosine envelope peaking at hf, zero at beat boundaries bs and be-1
                frames = np.arange(bs, be, dtype=np.float64)
                w_env = np.zeros_like(frames)
                left_span = max(float(hf - bs), 1.0)
                right_span = max(float((be - 1) - hf), 1.0)
                left_mask = frames <= hf
                right_mask = ~left_mask
                w_env[left_mask] = 0.5 * (1.0 + np.cos(math.pi * (hf - frames[left_mask]) / left_span))
                w_env[right_mask] = 0.5 * (1.0 + np.cos(math.pi * (frames[right_mask] - hf) / right_span))

                shift_xz = np.outer(w_env, dir_xz * desired_close)
                if not atk_locked and not def_locked:
                    root_pos[atk_id][bs:be, 0] += 0.55 * shift_xz[:, 0]
                    root_pos[atk_id][bs:be, 2] += 0.55 * shift_xz[:, 1]
                    root_pos[def_id][bs:be, 0] -= 0.45 * shift_xz[:, 0]
                    root_pos[def_id][bs:be, 2] -= 0.45 * shift_xz[:, 1]
                    modified_actors.update((atk_id, def_id))
                elif not atk_locked:
                    root_pos[atk_id][bs:be, 0] += shift_xz[:, 0]
                    root_pos[atk_id][bs:be, 2] += shift_xz[:, 1]
                    modified_actors.add(atk_id)
                else:
                    root_pos[def_id][bs:be, 0] -= shift_xz[:, 0]
                    root_pos[def_id][bs:be, 2] -= shift_xz[:, 1]
                    modified_actors.add(def_id)

                wp_a, wr_a = forward_kinematics(root_pos[atk_id], delta_rot[atk_id], height_scale=height_scales[atk_id])
                wp_b, _ = forward_kinematics(root_pos[def_id], delta_rot[def_id], height_scale=height_scales[def_id])

        # 2. 2-Bone Analytical Limb IK on attacker limb in [hf - 6, hf + 6]
        if not atk_locked and bone_a in _LIMB_CHAINS:
            ik_half = 6
            f_start = max(bs, hf - ik_half)
            f_end = min(be, hf + ik_half + 1)
            for f in range(f_start, f_end):
                dist_f = abs(f - hf)
                w_ik = 0.5 * (1.0 + math.cos(math.pi * float(dist_f) / float(ik_half + 1)))
                pa = wp_a[f, ja].astype(np.float64)
                pb = wp_b[f, jb].astype(np.float64)
                sep = pa - pb
                sep_len = float(np.linalg.norm(sep))
                if sep_len < 1e-5:
                    continue
                # Stop target_dist_m shy of bone_b center to avoid mesh interpenetration
                target_pt = pb + (sep / sep_len) * max(0.04, target_dist)
                # Only engage IK when target is reasonably reachable (<= 1.15m from shoulder/hip)
                chain_root_idx = VREF22_INDEX[_LIMB_CHAINS[bone_a][0]]
                if float(np.linalg.norm(target_pt - wp_a[f, chain_root_idx])) <= 1.20 * height_scales[atk_id]:
                    updated_dr = solve_two_bone_ik_frame(
                        delta_rot[atk_id][f],
                        wp_a[f],
                        wr_a[f],
                        end_bone=bone_a,
                        target_world_pos=target_pt,
                        weight=w_ik,
                    )
                    if updated_dr is not None:
                        delta_rot[atk_id][f] = updated_dr
                        modified_actors.add(atk_id)

        # 3. Defender torso recoil impulse over [hf, hf + 10)
        if not def_locked:
            imp = float(ev.get("impulse_shake", 0.35))
            recoil_deg = min(16.0, max(6.0, 10.0 + 10.0 * imp))
            strike_dir = wp_b[hf, jb].astype(np.float64) - wp_a[hf, ja].astype(np.float64)
            strike_dir[1] = 0.0
            sn = float(np.linalg.norm(strike_dir))
            if sn > 1e-5:
                strike_dir /= sn
                # Tilt torso backward along strike_dir -> rotation axis is Up x strike_dir
                recoil_axis_w = np.cross(np.array([0.0, 1.0, 0.0], dtype=np.float64), strike_dir)
                rn = float(np.linalg.norm(recoil_axis_w))
                if rn > 1e-5:
                    recoil_axis_w /= rn
                    recoil_frames = min(10, be - hf)
                    if recoil_frames >= 3:
                        s1_idx = VREF22_INDEX["Spine1"]
                        s2_idx = VREF22_INDEX["Spine2"]
                        for k in range(recoil_frames):
                            f = hf + k
                            u = float(k) / float(max(recoil_frames - 1, 1))
                            env = math.sin(math.pi * u) * math.exp(-0.8 * u)
                            ang = math.radians(recoil_deg) * env
                            if abs(ang) < 1e-4:
                                continue
                            # Convert world axis into defender's local root yaw frame
                            q_inv_root = q_conj(delta_rot[def_id][f, 0])
                            axis_local = q_rotate(q_inv_root, recoil_axis_w)
                            q_inc = q_from_axis_angle(axis_local, 0.5 * ang)
                            delta_rot[def_id][f, s1_idx] = q_normalize(q_mul(delta_rot[def_id][f, s1_idx], q_inc))
                            delta_rot[def_id][f, s2_idx] = q_normalize(q_mul(delta_rot[def_id][f, s2_idx], q_inc))
                        modified_actors.add(def_id)

    return modified_actors
