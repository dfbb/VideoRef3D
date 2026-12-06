"""Post-QA manual FK pose and Hips root-translation overrides (NEVER overwritten by auto-QA)."""

from __future__ import annotations

import numpy as np

from videoref3d.engine.compiler import CompiledActors
from videoref3d.motions.quat import q_identity, q_mul, q_normalize, q_slerp
from videoref3d.motions.skeleton import forward_kinematics
from videoref3d.schema.constants import VREF22_INDEX
from videoref3d.schema.models import ManualPoseOverride


def _cubic_ease_weight(frame: int, center: int, ease_in: int, ease_out: int) -> float:
    """Smooth cubic ease weight equal to exact ``1.0`` at ``frame == center``."""
    if frame == center:
        return 1.0
    if frame < center:
        if ease_in <= 0:
            return 0.0
        dist = center - frame
        if dist >= ease_in:
            return 0.0
        u = 1.0 - dist / float(ease_in)
        return float(u * u * (3.0 - 2.0 * u))
    if ease_out <= 0:
        return 0.0
    dist = frame - center
    if dist >= ease_out:
        return 0.0
    u = 1.0 - dist / float(ease_out)
    return float(u * u * (3.0 - 2.0 * u))


def apply_manual_pose_overrides(
    compiled: CompiledActors,
    overrides: list[ManualPoseOverride],
    num_frames: int,
) -> None:
    """Apply ``manual_pose_overrides`` STRICTLY AFTER automatic kinematic QA.

    Supports ``additive`` (``q_mul(base, q_slerp(ident, q_override, w))``) and ``replace``
    (``q_slerp(base, q_override, w)``, exact ``q_override`` at ``w == 1.0``) on any ``vref22``
    joint plus linear ``root_delta_xyz`` on ``Hips``, then recomputes canonical FK for modified
    actors.
    """
    t_len = int(num_frames)
    if t_len <= 0 or not overrides:
        return

    ident = q_identity(dtype=np.float64)
    touched_actors: set[str] = set()

    for ov in overrides:
        aid = ov.actor_id
        if aid not in compiled.delta_rot or aid not in compiled.root_pos:
            continue
        center = int(ov.frame)
        if not (0 <= center < t_len):
            continue
        j_idx = VREF22_INDEX[ov.joint]
        ei = int(ov.ease_in_frames)
        eo = int(ov.ease_out_frames)
        f_start = max(0, center - ei)
        f_end = min(t_len, center + eo + 1)

        q_ov = (
            q_normalize(np.asarray(ov.quat_xyzw, dtype=np.float64))
            if ov.quat_xyzw is not None
            else None
        )
        r_delta = (
            np.asarray(ov.root_delta_xyz, dtype=np.float64)
            if ov.root_delta_xyz is not None and ov.joint == "Hips"
            else None
        )

        dr = compiled.delta_rot[aid]
        rp = compiled.root_pos[aid]

        for t in range(f_start, f_end):
            w = _cubic_ease_weight(t, center, ei, eo)
            if w <= 0.0:
                continue
            if q_ov is not None:
                base = q_normalize(dr[t, j_idx].astype(np.float64))
                if ov.mode == "replace":
                    new_q = q_ov if w >= 1.0 else q_slerp(base, q_ov, w)
                else:
                    step_q = q_ov if w >= 1.0 else q_slerp(ident, q_ov, w)
                    new_q = q_normalize(q_mul(base, step_q))
                dr[t, j_idx] = new_q.astype(np.float32)

            if r_delta is not None:
                rp[t] = (rp[t].astype(np.float64) + w * r_delta).astype(np.float32)

        touched_actors.add(aid)

    for aid in sorted(touched_actors):
        wp, wr = forward_kinematics(
            compiled.root_pos[aid],
            compiled.delta_rot[aid],
            height_scale=compiled.height_scales.get(aid, 1.0),
        )
        compiled.world_pos[aid] = wp
        compiled.world_rot[aid] = wr
