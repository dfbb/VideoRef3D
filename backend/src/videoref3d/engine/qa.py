"""Deterministic kinematic QA compiler: grounding/foot-lock IK, strike contact, 3D capsule-OBB collision, balance."""

from __future__ import annotations

import math

import numpy as np

from videoref3d.engine.compiler import CompiledActors
from videoref3d.engine.inertialize import enforce_quat_hemisphere
from videoref3d.motions.quat import q_conj, q_from_axis_angle, q_mul, q_normalize, q_rotate, q_slerp
from videoref3d.motions.skeleton import VREF22_OFFSETS_NP, forward_kinematics
from videoref3d.schema.constants import VREF22_INDEX, VREF22_PARENTS
from videoref3d.schema.locks import is_path_locked
from videoref3d.schema.models import LockEntry, ProjectState, PropSpec, QAIssue

FOOT_SKATE_THRESH_M: float = 0.02
GROUND_SINK_THRESH_M: float = 0.01
CONTACT_MIN_M: float = 0.02
CONTACT_MAX_M: float = 0.15
CONTACT_MAX_SNAP_M: float = 0.18
COLLISION_THRESH_M: float = 0.03
COLLISION_CONTACT_THRESH_M: float = 0.06
TOP_BAND_BELOW_M: float = 0.10
TOP_BAND_ABOVE_M: float = 0.15
AIRBORNE_MIN_RUN_FRAMES: int = 6
IK_RELEASE_FRAMES: int = 3
JERK_SPIKE_THRESH_MPS3: float = 1800.0

_ANKLE_REST_Y_M: float = 0.061886
_LEFT_FOOT = VREF22_INDEX["LeftFoot"]
_RIGHT_FOOT = VREF22_INDEX["RightFoot"]

_JERK_JOINTS: tuple[tuple[str, int], ...] = (
    ("Hips", VREF22_INDEX["Hips"]),
    ("LeftHand", VREF22_INDEX["LeftHand"]),
    ("RightHand", VREF22_INDEX["RightHand"]),
    ("LeftFoot", VREF22_INDEX["LeftFoot"]),
    ("RightFoot", VREF22_INDEX["RightFoot"]),
)
_JERK_JOINT_INDICES = np.array([idx for _, idx in _JERK_JOINTS], dtype=np.int64)

_LIMB_CHAINS: dict[str, tuple[int, int, int, tuple[float, float, float]]] = {
    "LeftFoot": (
        VREF22_INDEX["LeftLeg"],
        VREF22_INDEX["LeftShin"],
        VREF22_INDEX["LeftFoot"],
        (0.0, 0.0, 1.0),
    ),
    "RightFoot": (
        VREF22_INDEX["RightLeg"],
        VREF22_INDEX["RightShin"],
        VREF22_INDEX["RightFoot"],
        (0.0, 0.0, 1.0),
    ),
    "LeftHand": (
        VREF22_INDEX["LeftArm"],
        VREF22_INDEX["LeftForeArm"],
        VREF22_INDEX["LeftHand"],
        (0.0, 0.0, -1.0),
    ),
    "RightHand": (
        VREF22_INDEX["RightArm"],
        VREF22_INDEX["RightForeArm"],
        VREF22_INDEX["RightHand"],
        (0.0, 0.0, -1.0),
    ),
}

# Canonical multi-capsule rig (j0, j1, radius_m at height_scale=1.0)
_ACTOR_CAPSULES: tuple[tuple[int, int, float], ...] = (
    (VREF22_INDEX["Hips"], VREF22_INDEX["Chest"], 0.145),
    (VREF22_INDEX["Neck1"], VREF22_INDEX["Head"], 0.095),
    (VREF22_INDEX["LeftArm"], VREF22_INDEX["LeftForeArm"], 0.052),
    (VREF22_INDEX["LeftForeArm"], VREF22_INDEX["LeftHand"], 0.042),
    (VREF22_INDEX["RightArm"], VREF22_INDEX["RightForeArm"], 0.052),
    (VREF22_INDEX["RightForeArm"], VREF22_INDEX["RightHand"], 0.042),
    (VREF22_INDEX["LeftLeg"], VREF22_INDEX["LeftShin"], 0.072),
    (VREF22_INDEX["LeftShin"], VREF22_INDEX["LeftFoot"], 0.052),
    (VREF22_INDEX["RightLeg"], VREF22_INDEX["RightShin"], 0.072),
    (VREF22_INDEX["RightShin"], VREF22_INDEX["RightFoot"], 0.052),
)

_AIRBORNE_CATEGORIES: frozenset[str] = frozenset(
    {"combat_kick", "combat_fall", "acrobatic", "paired_strike", "getup"}
)
_AIRBORNE_TAG_HINTS: frozenset[str] = frozenset(
    {"jump", "kick", "fall", "fly", "flying", "air", "hop", "leap", "flip", "drop"}
)


def _quat_from_two_vectors(v0: np.ndarray, v1: np.ndarray) -> np.ndarray:
    """Shortest-arc unit xyzw quaternion rotating ``v0`` onto ``v1``."""
    n0 = float(np.linalg.norm(v0))
    n1 = float(np.linalg.norm(v1))
    if n0 < 1e-10 or n1 < 1e-10:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    u0 = v0 / n0
    u1 = v1 / n1
    dot = float(np.clip(np.dot(u0, u1), -1.0, 1.0))
    if dot > 0.999999:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if dot < -0.999999:
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(u0[0]) > 0.9:
            ortho = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        axis = np.cross(u0, ortho)
        return q_from_axis_angle(axis, math.pi)
    cross = np.cross(u0, u1)
    q = np.array([cross[0], cross[1], cross[2], 1.0 + dot], dtype=np.float64)
    return q_normalize(q)


def _solve_two_bone_ik_frame(
    delta_rot_frame: np.ndarray,
    world_pos_frame: np.ndarray,
    world_rot_frame: np.ndarray,
    end_joint_name: str,
    target_world: np.ndarray,
    height_scale: float,
    weight: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical Two-Bone IK returning updated ``(delta_root, delta_mid)`` preserving exact bone lengths."""
    j_root, j_mid, j_end, pole_local = _LIMB_CHAINS[end_joint_name]
    j_parent = VREF22_PARENTS[j_root]

    p_root = world_pos_frame[j_root].astype(np.float64)
    p_mid = world_pos_frame[j_mid].astype(np.float64)
    p_end = world_pos_frame[j_end].astype(np.float64)
    q_parent = q_normalize(world_rot_frame[j_parent].astype(np.float64))
    q_root = q_normalize(world_rot_frame[j_root].astype(np.float64))
    q_mid = q_normalize(world_rot_frame[j_mid].astype(np.float64))

    off_mid = VREF22_OFFSETS_NP[j_mid].astype(np.float64) * float(height_scale)
    off_end = VREF22_OFFSETS_NP[j_end].astype(np.float64) * float(height_scale)
    l1 = float(np.linalg.norm(off_mid))
    l2 = float(np.linalg.norm(off_end))

    d_vec = np.asarray(target_world, dtype=np.float64) - p_root
    d_raw = float(np.linalg.norm(d_vec))
    min_d = abs(l1 - l2) + 1e-4
    max_d = (l1 + l2) - 1e-4
    if d_raw < 1e-8:
        return delta_rot_frame[j_root].astype(np.float64), delta_rot_frame[j_mid].astype(np.float64)
    d = float(np.clip(d_raw, min_d, max_d))

    # Current bend plane normal (axis to flex mid joint)
    u = p_mid - p_root
    v = p_end - p_mid
    cur_cross = np.cross(u, v)
    hips_rot = q_normalize(world_rot_frame[0].astype(np.float64))
    pole_world = q_rotate(hips_rot, np.asarray(pole_local, dtype=np.float64))

    if float(np.linalg.norm(cur_cross)) > 1e-4:
        bend_axis = cur_cross / float(np.linalg.norm(cur_cross))
        # Ensure bend axis bows knee/elbow toward pole_world
        # Mid-joint offset relative to straight chord is orthogonal to chord
        chord = p_end - p_root
        mid_dev = u - np.dot(u, chord) / max(float(np.dot(chord, chord)), 1e-12) * chord
        if float(np.dot(mid_dev, pole_world)) < -0.02:
            bend_axis = -bend_axis
    else:
        axis_hint = np.cross(u, pole_world)
        if float(np.linalg.norm(axis_hint)) < 1e-6:
            axis_hint = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        bend_axis = axis_hint / float(np.linalg.norm(axis_hint))

    # Target interior flexion angle between u (parent->mid) and v (mid->end):
    # |u + v|^2 = l1^2 + l2^2 + 2*l1*l2*cos(alpha_ext) = d^2
    cos_ext = float(np.clip((d * d - l1 * l1 - l2 * l2) / max(2.0 * l1 * l2, 1e-12), -1.0, 1.0))
    target_ext = math.acos(cos_ext)

    # Build v_bent by rotating direction(u) around bend_axis so mid bows toward pole_world
    u_dir = u / max(l1, 1e-9)
    cand_pos = q_rotate(q_from_axis_angle(bend_axis, target_ext), u_dir) * l2
    cand_neg = q_rotate(q_from_axis_angle(bend_axis, -target_ext), u_dir) * l2

    def _pole_alignment(v_cand: np.ndarray) -> float:
        chord_c = u + v_cand
        cn2 = float(np.dot(chord_c, chord_c))
        if cn2 < 1e-12:
            return 0.0
        bow = u - (float(np.dot(u, chord_c)) / cn2) * chord_c
        return float(np.dot(bow, pole_world))

    v_bent = cand_pos if _pole_alignment(cand_pos) >= _pole_alignment(cand_neg) else cand_neg
    q_mid_delta_w = _quat_from_two_vectors(v, v_bent)
    q_mid_bent = q_normalize(q_mul(q_mid_delta_w, q_mid))

    # Align entire chain from (u + v_bent) onto d_vec
    q_align = _quat_from_two_vectors(u + v_bent, d_vec)
    q_root_new = q_normalize(q_mul(q_align, q_root))
    q_mid_new = q_normalize(q_mul(q_align, q_mid_bent))

    d_root_new = q_normalize(q_mul(q_conj(q_parent), q_root_new))
    d_mid_new = q_normalize(q_mul(q_conj(q_root_new), q_mid_new))

    if weight < 1.0 - 1e-6:
        d_root_new = q_slerp(delta_rot_frame[j_root].astype(np.float64), d_root_new, weight)
        d_mid_new = q_slerp(delta_rot_frame[j_mid].astype(np.float64), d_mid_new, weight)

    return d_root_new, d_mid_new


def _find_support_y(
    x: float,
    z: float,
    foot_y: float,
    props: list[PropSpec],
    prop_poses: np.ndarray,
    frame: int,
    floor_y: float,
) -> float:
    """Return active vertical support surface Y (floor or walkable_top OBB within [-0.10, +0.15] m)."""
    sup = float(floor_y)
    if prop_poses.shape[0] == 0:
        return sup
    pt = np.array([x, foot_y, z], dtype=np.float64)
    for p_idx, prop in enumerate(props):
        if not prop.walkable_top or prop.display_mode == "ghost":
            continue
        p_pos = prop_poses[p_idx, frame, :3].astype(np.float64)
        p_rot = q_normalize(prop_poses[p_idx, frame, 3:7].astype(np.float64))
        hx, hy, hz = 0.5 * prop.size[0], 0.5 * prop.size[1], 0.5 * prop.size[2]
        local = q_rotate(q_conj(p_rot), pt - p_pos)
        if abs(local[0]) <= hx + 0.05 and abs(local[2]) <= hz + 0.05:
            top_y = float(p_pos[1]) + hy
            diff = foot_y - top_y
            if -TOP_BAND_BELOW_M - 0.02 <= diff <= TOP_BAND_ABOVE_M:
                sup = max(sup, top_y)
    return sup


def _is_actor_standing_on_prop(
    hips_pos: np.ndarray,
    lf_pos: np.ndarray,
    rf_pos: np.ndarray,
    prop: PropSpec,
    p_pos: np.ndarray,
    p_rot: np.ndarray,
) -> tuple[bool, float]:
    """Return ``(is_standing_on_top, top_y)`` distinguishing walkable top surface from side contact."""
    if not prop.walkable_top or prop.display_mode == "ghost":
        return False, 0.0
    hx, hy, hz = 0.5 * prop.size[0], 0.5 * prop.size[1], 0.5 * prop.size[2]
    top_y = float(p_pos[1]) + hy
    min_foot_y = min(float(lf_pos[1]), float(rf_pos[1]))
    if min_foot_y < top_y - (TOP_BAND_BELOW_M + 0.02):
        return False, top_y
    q_inv = q_conj(p_rot)
    for pt in (hips_pos, lf_pos, rf_pos):
        loc = q_rotate(q_inv, pt.astype(np.float64) - p_pos)
        if abs(loc[0]) <= hx + 0.08 and abs(loc[2]) <= hz + 0.08:
            return True, top_y
    return False, top_y


def _segment_aabb_min_dist_local(
    p0: np.ndarray,
    p1: np.ndarray,
    half: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Fast accurate minimum distance from segment ``[p0, p1]`` to origin-centered AABB ``[-half, half]``."""
    # Evaluate 5 uniform points + refine around minimum using golden-like local search (exact for side push)
    ts = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    d = p1 - p0
    pts = p0[None, :] + ts[:, None] * d[None, :]
    clamped = np.clip(pts, -half[None, :], half[None, :])
    diff = pts - clamped
    d2 = np.sum(diff * diff, axis=-1)
    best_i = int(np.argmin(d2))
    lo = max(0.0, float(ts[best_i]) - 0.25)
    hi = min(1.0, float(ts[best_i]) + 0.25)
    if float(d2[best_i]) > 1e-12:
        for _ in range(6):
            m1 = lo + (hi - lo) / 3.0
            m2 = hi - (hi - lo) / 3.0
            pm1 = p0 + m1 * d
            pm2 = p0 + m2 * d
            dm1 = float(np.sum((pm1 - np.clip(pm1, -half, half)) ** 2))
            dm2 = float(np.sum((pm2 - np.clip(pm2, -half, half)) ** 2))
            if dm1 < dm2:
                hi = m2
            else:
                lo = m1
        tm = 0.5 * (lo + hi)
        best_pt = p0 + tm * d
        best_cl = np.clip(best_pt, -half, half)
        return float(np.linalg.norm(best_pt - best_cl)), best_pt
    return 0.0, pts[best_i]


def _gaussian_smooth_preserve_peak(corr: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """Smooth ``(T, 2)`` XZ MTV pushes with Gaussian window while preserving peak penetration clearance."""
    t_len = corr.shape[0]
    if t_len <= 2:
        return corr
    radius = max(1, math.ceil(2.5 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= float(np.sum(k))

    sm = np.empty_like(corr)
    for col in range(2):
        padded = np.pad(corr[:, col], radius, mode="edge")
        sm[:, col] = np.convolve(padded, k, mode="valid")

    # Never shrink below required MTV at frames that actually had penetration
    raw_mag = np.linalg.norm(corr, axis=-1)
    active = raw_mag > 1e-6
    out = sm.copy()
    for t in np.flatnonzero(active).tolist():
        rm = raw_mag[t]
        u = corr[t] / rm
        proj = float(np.dot(out[t], u))
        if proj < rm:
            out[t] = out[t] + (rm - proj) * u
    return out


def _build_locked_frame_mask(
    project: ProjectState,
    actor_ids: list[str],
    num_frames: int,
) -> dict[str, np.ndarray]:
    locks: list[LockEntry] = list(project.locks)
    masks = {aid: np.zeros((num_frames,), dtype=bool) for aid in actor_ids}
    if not locks:
        return masks
    for aid in actor_ids:
        if any(is_path_locked(p, locks) for p in (f"cast.{aid}", f"actor.{aid}")):
            masks[aid][:] = True
    for beat in project.beats:
        if any(is_path_locked(p, locks) for p in (f"beat.{beat.id}", f"beats.{beat.id}")):
            s = max(0, int(beat.frames.start))
            e = min(num_frames, int(beat.frames.end))
            for aid in (beat.actor_id, beat.attacker, beat.defender):
                if aid and aid in masks:
                    masks[aid][s:e] = True
    return masks


def _build_override_frame_mask(
    project: ProjectState,
    actor_ids: list[str],
    num_frames: int,
) -> dict[str, np.ndarray]:
    masks = {aid: np.zeros((num_frames,), dtype=bool) for aid in actor_ids}
    for ov in project.manual_pose_overrides:
        aid = ov.actor_id
        if aid not in masks:
            continue
        center = int(ov.frame)
        if not (0 <= center < num_frames):
            continue
        f_start = max(0, center - int(ov.ease_in_frames))
        f_end = min(num_frames, center + int(ov.ease_out_frames) + 1)
        masks[aid][f_start:f_end] = True
    return masks


def _batch_capsule_pair_dist(
    a0: np.ndarray,
    a1: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized minimum distance between sets of segments ``a (K, 1, 3)`` and ``b (1, K, 3)``."""
    d1 = a1 - a0
    d2 = b1 - b0
    r = a0 - b0
    a = np.sum(d1 * d1, axis=-1)
    e = np.sum(d2 * d2, axis=-1)
    f = np.sum(d2 * r, axis=-1)
    c = np.sum(d1 * r, axis=-1)
    b = np.sum(d1 * d2, axis=-1)
    denom = a * e - b * b

    safe_denom = np.where(denom > 1e-12, denom, 1.0)
    safe_a = np.where(a > 1e-12, a, 1.0)
    safe_e = np.where(e > 1e-12, e, 1.0)

    s = np.where(denom > 1e-12, np.clip((b * f - c * e) / safe_denom, 0.0, 1.0), 0.0)
    t = np.where(e > 1e-12, (b * s + f) / safe_e, 0.0)

    s = np.where(t < 0.0, np.clip(-c / safe_a, 0.0, 1.0), s)
    t = np.where(t < 0.0, 0.0, t)

    s = np.where(t > 1.0, np.clip((b - c) / safe_a, 0.0, 1.0), s)
    t = np.where(t > 1.0, 1.0, t)

    s = np.where(a <= 1e-12, 0.0, s)
    t = np.where(a <= 1e-12, np.where(e > 1e-12, np.clip(f / safe_e, 0.0, 1.0), 0.0), t)

    c1 = a0 + s[..., None] * d1
    c2 = b0 + t[..., None] * d2
    dist = np.linalg.norm(c1 - c2, axis=-1)
    return dist, c1, c2


_CAP_J0 = np.array([c[0] for c in _ACTOR_CAPSULES], dtype=np.int64)
_CAP_J1 = np.array([c[1] for c in _ACTOR_CAPSULES], dtype=np.int64)
_CAP_RAD = np.array([c[2] for c in _ACTOR_CAPSULES], dtype=np.float64)


def _recompute_fk(compiled: CompiledActors, actor_ids: list[str] | None = None) -> None:
    targets = compiled.actor_ids if actor_ids is None else actor_ids
    for aid in targets:
        if aid not in compiled.root_pos:
            continue
        wp, wr = forward_kinematics(
            compiled.root_pos[aid],
            compiled.delta_rot[aid],
            height_scale=compiled.height_scales.get(aid, 1.0),
        )
        compiled.world_pos[aid] = wp
        compiled.world_rot[aid] = wr


def run_kinematic_qa(
    project: ProjectState,
    compiled: CompiledActors,
    prop_poses: np.ndarray,
    *,
    mutate: bool = True,
    floor_y: float | None = None,
) -> list[QAIssue]:
    """Run deterministic 3D kinematic QA (auto-fix when ``mutate=True``, read-only when ``False``).

    Checks and fixes:
      1. Floor & walkable crate top-surface grounding + analytical Two-Bone leg IK foot-locking.
      2. Strike contact distance alignment ``[0.02, 0.15] m`` on ``hit_frame`` (capped ``0.18 m``).
      3. 3D multi-capsule vs capsule & vs cuboid OBB collision (walkable top vertical lift only!).
      4. CoM / airborne unexpected float check (``>= 6`` consecutive frames).
      5. Quaternion hemisphere continuity on non-locked / non-override frames (when ``mutate=True``).
      6. Normalized 3rd-order finite-difference ``JERK_SPIKE`` warning on hips & hands/feet.
    """
    t_len = int(project.duration_frames)
    if t_len == 0 or not compiled.actor_ids:
        return []

    fy = float(project.stage.floor_y) if floor_y is None else float(floor_y)
    props = project.stage.props
    p_poses = (
        np.asarray(prop_poses, dtype=np.float32)
        if prop_poses is not None and prop_poses.size > 0
        else np.zeros((0, t_len, 7), dtype=np.float32)
    )
    locked_masks = _build_locked_frame_mask(project, compiled.actor_ids, t_len)
    issues: list[QAIssue] = []

    # Pre-index impulse trigger frames to avoid pushing actor backward off a kicked crate
    impulse_skip: dict[int, set[int]] = {}
    for p_idx, prop in enumerate(props):
        if prop.mode != "dynamic":
            continue
        frames_set: set[int] = set()
        for ev in prop.prop_events:
            if ev.kind == "impulse" and ev.frame is not None:
                for df in range(-2, 3):
                    ff = int(ev.frame) + df
                    if 0 <= ff < t_len:
                        frames_set.add(ff)
        if frames_set:
            impulse_skip[p_idx] = frames_set

    # Pre-index contact windows for collision relaxation (0.06 m within hit_frame ± 2)
    contact_relax: dict[tuple[str, str, int], set[int]] = {}
    for ev in compiled.contact_events:
        hf = int(ev["hit_frame"])
        atk, dfn = str(ev["attacker"]), str(ev["defender"])
        ja, jb = VREF22_INDEX[ev["bone_a"]], VREF22_INDEX[ev["bone_b"]]
        pa, pb = VREF22_PARENTS[ja], VREF22_PARENTS[jb]
        rel_joints = {ja, jb, pa, pb}
        for df in range(-2, 3):
            ff = hf + df
            if 0 <= ff < t_len:
                pair_key = (min(atk, dfn), max(atk, dfn), ff)
                contact_relax.setdefault(pair_key, set()).update(rel_joints)

    # ------------------------------------------------------------------
    # 1. Floor & walkable top-surface grounding
    # ------------------------------------------------------------------
    for aid in compiled.actor_ids:
        wp = compiled.world_pos[aid]
        rp = compiled.root_pos[aid]
        lmask = locked_masks[aid]
        max_sink = 0.0
        max_sink_frame = 0
        any_lifted = False
        reported_frames: list[tuple[int, float]] = []

        for t in range(t_len):
            lf = wp[t, _LEFT_FOOT]
            rf = wp[t, _RIGHT_FOOT]
            sup_l = _find_support_y(float(lf[0]), float(lf[2]), float(lf[1]), props, p_poses, t, fy)
            sup_r = _find_support_y(float(rf[0]), float(rf[2]), float(rf[1]), props, p_poses, t, fy)
            sink_l = sup_l - float(lf[1])
            sink_r = sup_r - float(rf[1])
            sink = max(sink_l, sink_r)
            if sink > GROUND_SINK_THRESH_M:
                reported_frames.append((t, sink))
                if sink > max_sink:
                    max_sink = sink
                    max_sink_frame = t
            if mutate and sink > 1e-4 and not lmask[t]:
                rp[t, 1] = float(rp[t, 1]) + sink
                any_lifted = True

        if any_lifted:
            _recompute_fk(compiled, [aid])

        if max_sink > GROUND_SINK_THRESH_M:
            was_fixed = mutate and not bool(lmask[max_sink_frame])
            issues.append(
                QAIssue(
                    code="GROUND_PENETRATION",
                    severity="info" if was_fixed else "warning",
                    frame=max_sink_frame,
                    actor_id=aid,
                    value=round(max_sink, 4),
                    threshold=GROUND_SINK_THRESH_M,
                    auto_fixed=was_fixed,
                    message=f"Actor {aid} foot sank {max_sink:.3f} m below support surface at frame {max_sink_frame}.",
                )
            )

    # ------------------------------------------------------------------
    # 2. 3D multi-capsule vs cuboid OBB & vs actor capsule collision
    # ------------------------------------------------------------------
    num_passes = 2 if mutate else 1
    recorded_col: dict[tuple[str, str], tuple[int, float, bool]] = {}

    for _pass in range(num_passes):
        push_xz = {aid: np.zeros((t_len, 2), dtype=np.float64) for aid in compiled.actor_ids}
        lift_y = {aid: np.zeros((t_len,), dtype=np.float64) for aid in compiled.actor_ids}

        # 2a. Actor multi-capsule vs cuboid OBB props
        if p_poses.shape[0] > 0:
            for aid in compiled.actor_ids:
                wp = compiled.world_pos[aid]
                h_scale = compiled.height_scales.get(aid, 1.0)
                lmask = locked_masks[aid]
                for p_idx, prop in enumerate(props):
                    if prop.display_mode == "ghost":
                        continue
                    skip_frames = impulse_skip.get(p_idx)
                    half = 0.5 * np.asarray(prop.size, dtype=np.float64)
                    bound_r = float(np.linalg.norm(half)) + 1.1 * h_scale
                    for t in range(t_len):
                        if skip_frames and t in skip_frames:
                            continue
                        p_pos = p_poses[p_idx, t, :3].astype(np.float64)
                        hips = wp[t, 0].astype(np.float64)
                        if math.hypot(hips[0] - p_pos[0], hips[2] - p_pos[2]) > bound_r:
                            continue
                        p_rot = q_normalize(p_poses[p_idx, t, 3:7].astype(np.float64))

                        # Walkable top-surface check FIRST: NEVER push standing actor sideways off crate!
                        on_top, top_y = _is_actor_standing_on_prop(
                            hips, wp[t, _LEFT_FOOT], wp[t, _RIGHT_FOOT], prop, p_pos, p_rot
                        )
                        if on_top:
                            min_fy = min(float(wp[t, _LEFT_FOOT, 1]), float(wp[t, _RIGHT_FOOT, 1]))
                            if min_fy < top_y:
                                lift_y[aid][t] = max(lift_y[aid][t], top_y - min_fy)
                            continue

                        q_inv = q_conj(p_rot)
                        best_pen = 0.0
                        best_mtv_world = np.zeros(2, dtype=np.float64)
                        for j0, j1, base_rad in _ACTOR_CAPSULES:
                            rad = base_rad * h_scale
                            a_w = wp[t, j0].astype(np.float64)
                            b_w = wp[t, j1].astype(np.float64)
                            top_p = float(p_pos[1]) + float(half[1])
                            bot_p = float(p_pos[1]) - float(half[1])
                            if max(a_w[1], b_w[1]) + rad < bot_p or min(a_w[1], b_w[1]) - rad > top_p:
                                continue
                            a_loc = q_rotate(q_inv, a_w - p_pos)
                            b_loc = q_rotate(q_inv, b_w - p_pos)
                            dist, closest_loc = _segment_aabb_min_dist_local(a_loc, b_loc, half)
                            pen = rad - dist
                            if pen <= 1e-4:
                                continue

                            # Capsule bottom inside walkable top support band -> vertical lift ONLY
                            if (
                                prop.walkable_top
                                and abs(closest_loc[0]) <= half[0] + 0.04
                                and abs(closest_loc[2]) <= half[2] + 0.04
                                and min(a_w[1], b_w[1]) >= top_p - TOP_BAND_BELOW_M
                            ):
                                lift_y[aid][t] = max(lift_y[aid][t], top_p - min(a_w[1], b_w[1]))
                                continue

                            if pen > best_pen:
                                best_pen = pen
                                clamped = np.clip(closest_loc, -half, half)
                                out_loc = closest_loc - clamped
                                out_xz = np.array([out_loc[0], 0.0, out_loc[2]], dtype=np.float64)
                                out_norm = float(np.linalg.norm(out_xz))
                                if out_norm > 1e-6:
                                    mtv_loc = (out_xz / out_norm) * (pen + 0.004)
                                else:
                                    dx_face = float(half[0]) - abs(float(closest_loc[0]))
                                    dz_face = float(half[2]) - abs(float(closest_loc[2]))
                                    if dx_face <= dz_face:
                                        sgn = 1.0 if closest_loc[0] >= 0.0 else -1.0
                                        mtv_loc = np.array([sgn * (dx_face + rad + 0.004), 0.0, 0.0])
                                    else:
                                        sgn = 1.0 if closest_loc[2] >= 0.0 else -1.0
                                        mtv_loc = np.array([0.0, 0.0, sgn * (dz_face + rad + 0.004)])
                                mtv_w = q_rotate(p_rot, mtv_loc)
                                best_mtv_world = np.array([mtv_w[0], mtv_w[2]], dtype=np.float64)

                        if best_pen > COLLISION_THRESH_M:
                            key = (aid, f"prop:{prop.id}")
                            prev = recorded_col.get(key)
                            if prev is None or best_pen > prev[1]:
                                recorded_col[key] = (t, best_pen, mutate and not bool(lmask[t]))
                            if (
                                mutate
                                and not lmask[t]
                                and np.linalg.norm(best_mtv_world) > np.linalg.norm(push_xz[aid][t])
                            ):
                                push_xz[aid][t] = best_mtv_world

        # 2b. Vectorized Actor multi-capsule vs Actor multi-capsule
        n_act = len(compiled.actor_ids)
        for i in range(n_act):
            ai = compiled.actor_ids[i]
            wpi = compiled.world_pos[ai].astype(np.float64)
            hi = compiled.height_scales.get(ai, 1.0)
            li = locked_masks[ai]
            for j in range(i + 1, n_act):
                aj = compiled.actor_ids[j]
                wpj = compiled.world_pos[aj].astype(np.float64)
                hj = compiled.height_scales.get(aj, 1.0)
                lj = locked_masks[aj]

                hip_dx = wpi[:, 0, 0] - wpj[:, 0, 0]
                hip_dz = wpi[:, 0, 2] - wpj[:, 0, 2]
                close_frames = np.flatnonzero((hip_dx * hip_dx + hip_dz * hip_dz) <= (2.0 * max(hi, hj)) ** 2)
                if close_frames.size == 0:
                    continue

                a0_b = wpi[close_frames][:, _CAP_J0, :][:, :, None, :]  # (M, K, 1, 3)
                a1_b = wpi[close_frames][:, _CAP_J1, :][:, :, None, :]
                b0_b = wpj[close_frames][:, _CAP_J0, :][:, None, :, :]  # (M, 1, K, 3)
                b1_b = wpj[close_frames][:, _CAP_J1, :][:, None, :, :]
                dist_b, c1_b, c2_b = _batch_capsule_pair_dist(a0_b, a1_b, b0_b, b1_b)
                rad_sum = (_CAP_RAD * hi)[:, None] + (_CAP_RAD * hj)[None, :]  # (K, K)
                pen_b = rad_sum[None, :, :] - dist_b

                pair_lo, pair_hi = (ai, aj) if ai < aj else (aj, ai)
                for m_idx, t_val in enumerate(close_frames.tolist()):
                    p_mat = pen_b[m_idx]
                    if float(np.max(p_mat)) <= COLLISION_THRESH_M:
                        continue
                    rel_joints = contact_relax.get((pair_lo, pair_hi, t_val))
                    if rel_joints is not None:
                        mask_a = np.array([(j0 in rel_joints or j1 in rel_joints) for j0, j1, _ in _ACTOR_CAPSULES])
                        is_rel = mask_a[:, None] | mask_a[None, :]
                        thr_mat = np.where(is_rel, COLLISION_CONTACT_THRESH_M, COLLISION_THRESH_M)
                    else:
                        thr_mat = np.full_like(p_mat, COLLISION_THRESH_M)

                    excess = p_mat - thr_mat
                    flat_best = int(np.argmax(excess))
                    if float(excess.flat[flat_best]) <= 0.0:
                        continue
                    ka, kb = divmod(flat_best, len(_ACTOR_CAPSULES))
                    best_pen = float(p_mat[ka, kb])
                    best_thr = float(thr_mat[ka, kb])
                    sep = c2_b[m_idx, ka, kb] - c1_b[m_idx, ka, kb]
                    sn = math.hypot(float(sep[0]), float(sep[2]))
                    if sn > 1e-6:
                        best_dir = np.array([sep[0] / sn, sep[2] / sn], dtype=np.float64)
                    else:
                        hsep = wpj[t_val, 0] - wpi[t_val, 0]
                        hn = math.hypot(float(hsep[0]), float(hsep[2]))
                        best_dir = (
                            np.array([hsep[0] / hn, hsep[2] / hn], dtype=np.float64)
                            if hn > 1e-6
                            else np.array([1.0, 0.0], dtype=np.float64)
                        )

                    can_fix = mutate and (not bool(li[t_val]) or not bool(lj[t_val]))
                    key = (ai, f"actor:{aj}")
                    prev = recorded_col.get(key)
                    if prev is None or best_pen > prev[1]:
                        recorded_col[key] = (t_val, best_pen, can_fix)
                    if can_fix:
                        amt = (best_pen - best_thr) + 0.005
                        vec = best_dir * amt
                        if not li[t_val] and not lj[t_val]:
                            push_xz[ai][t_val] -= 0.5 * vec
                            push_xz[aj][t_val] += 0.5 * vec
                        elif li[t_val]:
                            push_xz[aj][t_val] += vec
                        else:
                            push_xz[ai][t_val] -= vec

        if not mutate:
            break

        modified_actors: list[str] = []
        for aid in compiled.actor_ids:
            has_xz = bool(np.any(np.abs(push_xz[aid]) > 1e-6))
            has_y = bool(np.any(lift_y[aid] > 1e-6))
            if has_xz:
                smoothed = _gaussian_smooth_preserve_peak(push_xz[aid], sigma=1.5)
                unlocked = ~locked_masks[aid]
                compiled.root_pos[aid][unlocked, 0] += smoothed[unlocked, 0].astype(np.float32)
                compiled.root_pos[aid][unlocked, 2] += smoothed[unlocked, 1].astype(np.float32)
                modified_actors.append(aid)
            if has_y:
                unlocked = ~locked_masks[aid]
                compiled.root_pos[aid][unlocked, 1] += lift_y[aid][unlocked].astype(np.float32)
                if aid not in modified_actors:
                    modified_actors.append(aid)
        if not modified_actors:
            break
        _recompute_fk(compiled, modified_actors)

    for (aid, other), (f_idx, pen_val, was_fixed) in sorted(recorded_col.items()):
        issues.append(
            QAIssue(
                code="COLLISION_PENETRATION",
                severity="info" if was_fixed else "warning",
                frame=f_idx,
                actor_id=aid,
                value=round(pen_val, 4),
                threshold=COLLISION_THRESH_M,
                auto_fixed=was_fixed,
                message=f"Capsule penetration {pen_val:.3f} m between {aid} and {other} at frame {f_idx}.",
            )
        )

    # ------------------------------------------------------------------
    # 3. Strike contact alignment on hit_frame (Two-Bone IK snap capped at 0.18 m)
    # ------------------------------------------------------------------
    for ev in compiled.contact_events:
        t = int(ev["hit_frame"])
        atk, dfn = str(ev["attacker"]), str(ev["defender"])
        if atk not in compiled.world_pos or dfn not in compiled.world_pos or not (0 <= t < t_len):
            continue
        bone_a, bone_b = str(ev["bone_a"]), str(ev["bone_b"])
        ja, jb = VREF22_INDEX[bone_a], VREF22_INDEX[bone_b]
        pa = compiled.world_pos[atk][t, ja].astype(np.float64)
        pb = compiled.world_pos[dfn][t, jb].astype(np.float64)
        dist = float(np.linalg.norm(pa - pb))

        if CONTACT_MIN_M <= dist <= CONTACT_MAX_M:
            continue

        fixed = False
        if mutate and not locked_masks[atk][t]:
            base_td = float(np.clip(ev.get("target_dist_m", 0.06), CONTACT_MIN_M, CONTACT_MAX_M))
            # Prefer gentle boundary entry when pulling in from afar to avoid slamming adjacent capsules
            target_d = max(base_td, 0.11) if dist > CONTACT_MAX_M else max(base_td, 0.04)
            diff = pa - pb
            direction = (diff / dist) if dist > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float64)
            desired_pa = pb + direction * target_d
            shift = desired_pa - pa
            shift_mag = float(np.linalg.norm(shift))
            if shift_mag > CONTACT_MAX_SNAP_M:
                shift = shift * (CONTACT_MAX_SNAP_M / shift_mag)
            snapped_pa = pa + shift

            if bone_a in _LIMB_CHAINS:
                j_root, j_mid, _, _ = _LIMB_CHAINS[bone_a]
                h_scale = compiled.height_scales.get(atk, 1.0)
                for df in range(-2, 3):
                    ff = t + df
                    if not (0 <= ff < t_len) or locked_masks[atk][ff]:
                        continue
                    w = 1.0 - abs(df) / 3.0
                    cur_pa = compiled.world_pos[atk][ff, ja].astype(np.float64)
                    tgt = snapped_pa if df == 0 else (cur_pa + w * shift)
                    dr_r, dr_m = _solve_two_bone_ik_frame(
                        compiled.delta_rot[atk][ff],
                        compiled.world_pos[atk][ff],
                        compiled.world_rot[atk][ff],
                        bone_a,
                        tgt,
                        h_scale,
                        weight=w,
                    )
                    compiled.delta_rot[atk][ff, j_root] = dr_r.astype(np.float32)
                    compiled.delta_rot[atk][ff, j_mid] = dr_m.astype(np.float32)
                _recompute_fk(compiled, [atk])

            pa2 = compiled.world_pos[atk][t, ja].astype(np.float64)
            dist2 = float(np.linalg.norm(pa2 - pb))
            if not (CONTACT_MIN_M <= dist2 <= CONTACT_MAX_M):
                rem_shift = (pb + direction * target_d) - pa2
                rem_xz = np.array([rem_shift[0], rem_shift[2]], dtype=np.float64)
                rm = float(np.linalg.norm(rem_xz))
                if 1e-4 < rm <= CONTACT_MAX_SNAP_M:
                    for df in range(-4, 5):
                        ff = t + df
                        if not (0 <= ff < t_len) or locked_masks[atk][ff]:
                            continue
                        w = math.exp(-0.5 * (df / 2.0) ** 2)
                        compiled.root_pos[atk][ff, 0] += float(w * rem_xz[0])
                        compiled.root_pos[atk][ff, 2] += float(w * rem_xz[1])
                    _recompute_fk(compiled, [atk])
                    dist2 = float(
                        np.linalg.norm(
                            compiled.world_pos[atk][t, ja].astype(np.float64)
                            - compiled.world_pos[dfn][t, jb].astype(np.float64)
                        )
                    )
            fixed = CONTACT_MIN_M <= dist2 <= CONTACT_MAX_M
            report_val = dist2
        else:
            report_val = dist

        issues.append(
            QAIssue(
                code="CONTACT_ALIGNMENT",
                severity="info" if fixed else "warning",
                frame=t,
                actor_id=atk,
                value=round(report_val, 4),
                threshold=CONTACT_MAX_M if report_val > CONTACT_MAX_M else CONTACT_MIN_M,
                auto_fixed=fixed,
                message=(
                    f"Contact {atk}.{bone_a} <-> {dfn}.{bone_b} distance {report_val:.3f} m "
                    f"at frame {t} (expected [{CONTACT_MIN_M}, {CONTACT_MAX_M}] m)."
                ),
            )
        )

    # ------------------------------------------------------------------
    # 4. Analytical Two-Bone Leg IK foot-locking (with ±3 frame smooth release)
    # ------------------------------------------------------------------
    for aid in compiled.actor_ids:
        fc = compiled.foot_contact[aid]
        h_scale = compiled.height_scales.get(aid, 1.0)
        lmask = locked_masks[aid]
        any_ik = False

        for foot_col, foot_name, foot_idx in (
            (0, "LeftFoot", _LEFT_FOOT),
            (1, "RightFoot", _RIGHT_FOOT),
        ):
            j_root, j_mid, _, _ = _LIMB_CHAINS[foot_name]
            l1 = float(np.linalg.norm(VREF22_OFFSETS_NP[j_mid])) * h_scale
            l2 = float(np.linalg.norm(VREF22_OFFSETS_NP[foot_idx])) * h_scale
            max_reach = (l1 + l2) * 0.992

            contact_col = fc[:, foot_col] > 0
            t = 0
            while t < t_len:
                if not contact_col[t]:
                    t += 1
                    continue
                seg_s = t
                while t < t_len and contact_col[t]:
                    t += 1
                seg_e = t
                if seg_e - seg_s < 2:
                    continue

                wp = compiled.world_pos[aid]
                # Split into reachable sub-segments anchored at first frame so IK never breaks leg length
                sub_s = seg_s
                while sub_s < seg_e:
                    ax = float(wp[sub_s, foot_idx, 0])
                    az = float(wp[sub_s, foot_idx, 2])
                    sub_e = sub_s + 1
                    while sub_e < seg_e:
                        f_y = float(wp[sub_e, foot_idx, 1])
                        sup_y = _find_support_y(ax, az, f_y, props, p_poses, sub_e, fy)
                        tgt_y = _target_ankle_y(f_y, sup_y, h_scale)
                        hip_p = wp[sub_e, j_root].astype(np.float64)
                        d_reach = float(
                            np.linalg.norm(np.array([ax, tgt_y, az], dtype=np.float64) - hip_p)
                        )
                        if d_reach > max_reach:
                            break
                        sub_e += 1

                    seg_feet_xz = wp[sub_s:sub_e, foot_idx, [0, 2]].astype(np.float64)
                    drifts = np.hypot(seg_feet_xz[:, 0] - ax, seg_feet_xz[:, 1] - az)
                    peak_idx = int(np.argmax(drifts))
                    peak_skate = float(drifts[peak_idx])
                    peak_frame = sub_s + peak_idx

                    if peak_skate > FOOT_SKATE_THRESH_M:
                        if mutate and not bool(np.all(lmask[sub_s:sub_e])):
                            for ff in range(sub_s, sub_e):
                                if lmask[ff]:
                                    continue
                                f_y = float(wp[ff, foot_idx, 1])
                                sup_y = _find_support_y(ax, az, f_y, props, p_poses, ff, fy)
                                tgt_y = _target_ankle_y(f_y, sup_y, h_scale)
                                tgt = np.array([ax, tgt_y, az], dtype=np.float64)
                                dr_r, dr_m = _solve_two_bone_ik_frame(
                                    compiled.delta_rot[aid][ff],
                                    wp[ff],
                                    compiled.world_rot[aid][ff],
                                    foot_name,
                                    tgt,
                                    h_scale,
                                    weight=1.0,
                                )
                                compiled.delta_rot[aid][ff, j_root] = dr_r.astype(np.float32)
                                compiled.delta_rot[aid][ff, j_mid] = dr_m.astype(np.float32)
                                any_ik = True

                            # ±3 frame smooth release on lead-in and lead-out
                            for k in range(1, IK_RELEASE_FRAMES + 1):
                                w_rel = 1.0 - k / float(IK_RELEASE_FRAMES + 1)
                                f_pre = sub_s - k
                                if f_pre >= 0 and not contact_col[f_pre] and not lmask[f_pre]:
                                    f_y = float(wp[f_pre, foot_idx, 1])
                                    tgt = np.array([ax, f_y, az], dtype=np.float64)
                                    dr_r, dr_m = _solve_two_bone_ik_frame(
                                        compiled.delta_rot[aid][f_pre],
                                        wp[f_pre],
                                        compiled.world_rot[aid][f_pre],
                                        foot_name,
                                        tgt,
                                        h_scale,
                                        weight=w_rel,
                                    )
                                    compiled.delta_rot[aid][f_pre, j_root] = dr_r.astype(np.float32)
                                    compiled.delta_rot[aid][f_pre, j_mid] = dr_m.astype(np.float32)
                                    any_ik = True
                                f_post = sub_e - 1 + k
                                if f_post < t_len and not contact_col[f_post] and not lmask[f_post]:
                                    f_y = float(wp[f_post, foot_idx, 1])
                                    tgt = np.array([ax, f_y, az], dtype=np.float64)
                                    dr_r, dr_m = _solve_two_bone_ik_frame(
                                        compiled.delta_rot[aid][f_post],
                                        wp[f_post],
                                        compiled.world_rot[aid][f_post],
                                        foot_name,
                                        tgt,
                                        h_scale,
                                        weight=w_rel,
                                    )
                                    compiled.delta_rot[aid][f_post, j_root] = dr_r.astype(np.float32)
                                    compiled.delta_rot[aid][f_post, j_mid] = dr_m.astype(np.float32)
                                    any_ik = True

                            issues.append(
                                QAIssue(
                                    code="FOOT_SKATE",
                                    severity="info",
                                    frame=peak_frame,
                                    actor_id=aid,
                                    value=round(peak_skate, 4),
                                    threshold=FOOT_SKATE_THRESH_M,
                                    auto_fixed=True,
                                    message=(
                                        f"Locked {aid}.{foot_name} over [{sub_s}, {sub_e}) "
                                        f"(peak drift {peak_skate:.3f} m)."
                                    ),
                                )
                            )
                        else:
                            issues.append(
                                QAIssue(
                                    code="FOOT_SKATE",
                                    severity="warning",
                                    frame=peak_frame,
                                    actor_id=aid,
                                    value=round(peak_skate, 4),
                                    threshold=FOOT_SKATE_THRESH_M,
                                    auto_fixed=False,
                                    message=(
                                        f"Actor {aid}.{foot_name} skate {peak_skate:.3f} m "
                                        f"exceeds {FOOT_SKATE_THRESH_M:.2f} m at frame {peak_frame}."
                                    ),
                                )
                            )
                    sub_s = sub_e

        if any_ik:
            _recompute_fk(compiled, [aid])

    # ------------------------------------------------------------------
    # 5. CoM / airborne balance check (>= 6 consecutive frames)
    # ------------------------------------------------------------------
    for aid in compiled.actor_ids:
        wp = compiled.world_pos[aid]
        fc = compiled.foot_contact[aid]
        h_scale = compiled.height_scales.get(aid, 1.0)
        air_thresh = 0.14 * h_scale

        exempt = np.zeros((t_len,), dtype=bool)
        for beat in project.beats:
            if aid not in (beat.actor_id, beat.attacker, beat.defender):
                continue
            tag_hit = any(tg.lower() in _AIRBORNE_TAG_HINTS for tg in beat.tags)
            if beat.category in _AIRBORNE_CATEGORIES or tag_hit:
                exempt[max(0, beat.frames.start) : min(t_len, beat.frames.end)] = True

        run_len = 0
        run_start = 0
        for t in range(t_len):
            lf = wp[t, _LEFT_FOOT]
            rf = wp[t, _RIGHT_FOOT]
            sup_l = _find_support_y(float(lf[0]), float(lf[2]), float(lf[1]), props, p_poses, t, fy)
            sup_r = _find_support_y(float(rf[0]), float(rf[2]), float(rf[1]), props, p_poses, t, fy)
            is_air = (
                not exempt[t]
                and fc[t, 0] == 0
                and fc[t, 1] == 0
                and (float(lf[1]) - sup_l) > air_thresh
                and (float(rf[1]) - sup_r) > air_thresh
            )
            if is_air:
                if run_len == 0:
                    run_start = t
                run_len += 1
            else:
                if run_len >= AIRBORNE_MIN_RUN_FRAMES:
                    issues.append(
                        QAIssue(
                            code="AIRBORNE_UNEXPECTED",
                            severity="warning",
                            frame=run_start,
                            actor_id=aid,
                            value=float(run_len),
                            threshold=float(AIRBORNE_MIN_RUN_FRAMES),
                            auto_fixed=False,
                            message=(
                                f"Actor {aid} has both feet airborne for {run_len} frames "
                                f"starting at frame {run_start} without jump/kick/fall tag."
                            ),
                            suggestion="Swap clip or adjust root Y with a manual Hips override.",
                        )
                    )
                run_len = 0

        if run_len >= AIRBORNE_MIN_RUN_FRAMES:
            issues.append(
                QAIssue(
                    code="AIRBORNE_UNEXPECTED",
                    severity="warning",
                    frame=run_start,
                    actor_id=aid,
                    value=float(run_len),
                    threshold=float(AIRBORNE_MIN_RUN_FRAMES),
                    auto_fixed=False,
                    message=(
                        f"Actor {aid} has both feet airborne for {run_len} frames "
                        f"starting at frame {run_start} without jump/kick/fall tag."
                    ),
                    suggestion="Swap clip or adjust root Y with a manual Hips override.",
                )
            )

    # ------------------------------------------------------------------
    # 6. Quaternion hemisphere continuity (non-locked / non-override frames)
    # ------------------------------------------------------------------
    override_masks = _build_override_frame_mask(project, compiled.actor_ids, t_len)
    if mutate:
        for aid in compiled.actor_ids:
            protected = locked_masks[aid] | override_masks[aid]
            fixed_dr, _ = enforce_quat_hemisphere(
                compiled.delta_rot[aid],
                protected_mask=protected,
            )
            compiled.delta_rot[aid] = fixed_dr.astype(np.float32, copy=False)
            if compiled.finger_rot is not None and aid in compiled.finger_rot:
                fixed_fg, _ = enforce_quat_hemisphere(
                    compiled.finger_rot[aid],
                    protected_mask=protected,
                )
                compiled.finger_rot[aid] = fixed_fg.astype(np.float32, copy=False)

    # ------------------------------------------------------------------
    # 7. Normalized jerk spike check on hips & hands/feet (read-only warning)
    # ------------------------------------------------------------------
    if t_len >= 4:
        fps_f = float(max(1, int(project.fps)))
        fps_cubed = fps_f ** 3
        for aid in compiled.actor_ids:
            wp = compiled.world_pos[aid]
            h_scale = max(float(compiled.height_scales.get(aid, 1.0)), 1e-3)
            pts = wp[:, _JERK_JOINT_INDICES, :].astype(np.float64)
            d3 = np.diff(pts, n=3, axis=0)
            jerk_mag = np.linalg.norm(d3, axis=-1) * (fps_cubed / h_scale)

            strict_exempt = override_masks[aid].copy()
            seam_exempt = np.zeros((t_len,), dtype=bool)
            actor_windows: list[tuple[int, int]] = []

            for beat in project.beats:
                if aid not in (beat.actor_id, beat.attacker, beat.defender):
                    continue
                bs = max(0, int(beat.frames.start))
                be = min(t_len, int(beat.frames.end))
                if be > bs:
                    actor_windows.append((bs, be))
                if bs > 0:
                    seam_exempt[max(0, bs - 2) : min(t_len, bs + 3)] = True
                if 0 < be < t_len:
                    seam_exempt[max(0, be - 2) : min(t_len, be + 3)] = True
                if beat.contact is not None and int(beat.contact.hitstop_frames) > 0:
                    hf = int(beat.contact.hit_frame)
                    hs = int(beat.contact.hitstop_frames)
                    if bs <= hf < be:
                        strict_exempt[max(0, hf) : min(t_len, hf + hs)] = True

            for ev in compiled.contact_events:
                if aid in (str(ev.get("attacker", "")), str(ev.get("defender", ""))):
                    hs = int(ev.get("hitstop_frames", 0))
                    if hs > 0:
                        hf = int(ev["hit_frame"])
                        strict_exempt[max(0, hf) : min(t_len, hf + hs)] = True

            stencil_exempt = (
                strict_exempt[:-3]
                | strict_exempt[1:-2]
                | strict_exempt[2:-1]
                | strict_exempt[3:]
                | seam_exempt[2:-1]
            )

            actor_windows.sort()
            windows: list[tuple[int, int]] = []
            cursor = 0
            for ws, we in actor_windows:
                if ws > cursor:
                    windows.append((cursor, ws))
                seg_s = max(ws, cursor)
                if we > seg_s:
                    windows.append((seg_s, we))
                    cursor = we
            if cursor < t_len:
                windows.append((cursor, t_len))
            if not windows:
                windows.append((0, t_len))

            # Report at most the single worst frame per actor per beat window
            for ws, we in windows:
                k_start = max(0, ws - 2)
                k_end = min(t_len - 3, we - 2)
                if k_end <= k_start:
                    continue
                sub_jerk = jerk_mag[k_start:k_end]
                sub_exempt = stencil_exempt[k_start:k_end]
                if np.all(sub_exempt):
                    continue
                masked = np.where(sub_exempt[:, np.newaxis], -1.0, sub_jerk)
                flat_idx = int(np.argmax(masked))
                rel_k, j_col = divmod(flat_idx, masked.shape[1])
                peak_val = float(masked[rel_k, j_col])
                if peak_val > JERK_SPIKE_THRESH_MPS3:
                    peak_frame = k_start + rel_k + 2
                    joint_name = _JERK_JOINTS[j_col][0]
                    issues.append(
                        QAIssue(
                            code="JERK_SPIKE",
                            severity="warning",
                            frame=peak_frame,
                            actor_id=aid,
                            value=round(peak_val, 2),
                            threshold=JERK_SPIKE_THRESH_MPS3,
                            auto_fixed=False,
                            message=(
                                f"Actor {aid}.{joint_name} normalized jerk {peak_val:.1f} m/s^3 "
                                f"exceeds {JERK_SPIKE_THRESH_MPS3:.1f} m/s^3 at frame {peak_frame}."
                            ),
                            suggestion="Swap clip or increase beat blend_in_frames.",
                        )
                    )

    return issues


def _target_ankle_y(foot_y: float, sup_y: float, height_scale: float) -> float:
    """Keep anatomical standing ankle height while preventing any sink below ``sup_y``."""
    if foot_y < sup_y:
        return sup_y
    max_nat = sup_y + 0.08 * height_scale
    if foot_y > max_nat:
        return sup_y + _ANKLE_REST_Y_M * height_scale
    return foot_y
