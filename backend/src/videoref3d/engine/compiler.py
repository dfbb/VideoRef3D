"""Deterministic multi-actor motion compiler with blending, hitstop, in-place synthesis, and local warping."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from videoref3d.engine.contact_ik import apply_contact_refinement
from videoref3d.engine.inertialize import inertialize_quat_track, inertialize_vec3_track
from videoref3d.motions.clip_io import MotionClip, compute_foot_contact
from videoref3d.motions.quat import (
    q_from_axis_angle,
    q_identity,
    q_mul,
    q_normalize,
    q_rotate,
    q_slerp,
)
from videoref3d.motions.skeleton import extract_heading_yaw_rad, forward_kinematics
from videoref3d.motions.store import ClipPairRecord
from videoref3d.schema.constants import (
    VREF22_CANONICAL_HEIGHT_M,
    VREF22_HIP_HEIGHT_M,
)
from videoref3d.schema.locks import is_path_locked
from videoref3d.schema.models import ActorSpec, BeatSpec, LockEntry, ProjectState, QAIssue

SPEED_MIN: float = 0.75
SPEED_MAX: float = 1.35
PAIR_WARP_MAX_POS_M: float = 0.80
PAIR_WARP_MAX_YAW_DEG: float = 45.0
PAIR_WARP_MAX_TAIL_FRAMES: int = 24
HITSTOP_TREMOR_M: float = 0.002


@dataclass
class CompiledActors:
    """Compiled per-actor canonical ``vref22`` tracks ready for dynamic props, QA, and overrides."""

    actor_ids: list[str]
    root_pos: dict[str, np.ndarray]
    delta_rot: dict[str, np.ndarray]
    world_pos: dict[str, np.ndarray]
    world_rot: dict[str, np.ndarray]
    foot_contact: dict[str, np.ndarray]
    finger_rot: dict[str, np.ndarray] | None = None
    hit_impulses: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    contact_events: list[dict[str, Any]] = field(default_factory=list)
    issues: list[QAIssue] = field(default_factory=list)
    height_scales: dict[str, float] = field(default_factory=dict)

    def copy(self) -> CompiledActors:
        """Return an independent deep copy of all NumPy arrays and metadata lists."""
        return CompiledActors(
            actor_ids=list(self.actor_ids),
            root_pos={k: v.copy() for k, v in self.root_pos.items()},
            delta_rot={k: v.copy() for k, v in self.delta_rot.items()},
            world_pos={k: v.copy() for k, v in self.world_pos.items()},
            world_rot={k: v.copy() for k, v in self.world_rot.items()},
            foot_contact={k: v.copy() for k, v in self.foot_contact.items()},
            finger_rot=(
                {k: v.copy() for k, v in self.finger_rot.items()}
                if self.finger_rot is not None
                else None
            ),
            hit_impulses=self.hit_impulses.copy(),
            contact_events=[dict(ev) for ev in self.contact_events],
            issues=[iss.model_copy(deep=True) for iss in self.issues],
            height_scales=dict(self.height_scales),
        )


def _wrap_angle_rad(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def _smoothstep(u: np.ndarray | float) -> np.ndarray | float:
    return u * u * (3.0 - 2.0 * u)


def _apply_altitude_curve(
    root_pos: np.ndarray,
    alt_curve: np.ndarray,
    alt_spec: Sequence[float],
    actor_height_m: float,
) -> None:
    """Apply ``alt_curve`` onto ``root_pos[:, 1]``, stripping redundant clip-native flight offset."""
    if root_pos.shape[0] == 0:
        return
    if alt_spec:
        h_scale = float(actor_height_m) / VREF22_CANONICAL_HEIGHT_M
        hip_cap = VREF22_HIP_HEIGHT_M * h_scale + 0.35
        if float(root_pos[0, 1]) > hip_cap + 0.35 or float(root_pos[-1, 1]) > hip_cap + 0.35:
            root_pos[:, 1] = np.minimum(root_pos[:, 1], hip_cap)
    root_pos[:, 1] += alt_curve
    root_pos[:, 1] = np.maximum(0.20, root_pos[:, 1])


def _eval_altitude_curve(
    altitude_y: Sequence[float],
    start_y: float,
    num_frames: int,
    hit_offset: int | None = None,
) -> tuple[np.ndarray, float]:
    """Evaluate a smooth per-frame vertical baseline altitude curve (meters above floor).

    Returns ``(y_curve (num_frames,) float64, final_y float)``.
    """
    if num_frames <= 0:
        return np.zeros((0,), dtype=np.float64), float(start_y)
    if not altitude_y:
        return np.full((num_frames,), float(start_y), dtype=np.float64), float(start_y)

    pts = [float(v) for v in altitude_y]
    if len(pts) == 1:
        end_y = pts[0]
        if num_frames == 1 or abs(end_y - start_y) < 1e-6:
            return np.full((num_frames,), end_y, dtype=np.float64), end_y
        reach = int(hit_offset) if (hit_offset is not None and 1 <= hit_offset < num_frames) else (num_frames - 1)
        t = np.clip(np.arange(num_frames, dtype=np.float64) / float(max(reach, 1)), 0.0, 1.0)
        curve = start_y + (end_y - start_y) * np.asarray(_smoothstep(t), dtype=np.float64)
        return curve, end_y

    n_seg = len(pts) - 1
    u_global = np.linspace(0.0, float(n_seg), num_frames, dtype=np.float64)
    seg_idx = np.clip(np.floor(u_global).astype(np.int64), 0, n_seg - 1)
    u_local = np.clip(u_global - seg_idx.astype(np.float64), 0.0, 1.0)
    y0 = np.asarray([pts[i] for i in seg_idx], dtype=np.float64)
    y1 = np.asarray([pts[i + 1] for i in seg_idx], dtype=np.float64)
    curve = y0 + (y1 - y0) * np.asarray(_smoothstep(u_local), dtype=np.float64)
    return curve, float(pts[-1])


def build_hitstop_time_map(beat_len: int, hit_offset: int, hitstop_frames: int) -> np.ndarray:
    """Build monotonic non-decreasing ``(beat_len,)`` source-frame indices absorbing hitstop in-beat.

    Starts strictly at ``0.0``, ends strictly at ``max(0, beat_len - 1)``, holds nearly flat
    (total advance ``<= 0.10 <= 0.15`` source frames across ``hitstop_frames`` starting at
    ``hit_offset``), and absorbs the pause strictly inside ``[0, beat_len)`` by gently
    compressing follow-through.
    """
    n = int(beat_len)
    if n <= 0:
        return np.zeros((0,), dtype=np.float64)
    if n == 1:
        return np.zeros((1,), dtype=np.float64)

    end_val = float(n - 1)
    hs = int(hitstop_frames)
    if hs <= 1:
        return np.linspace(0.0, end_val, n, dtype=np.float64)

    hs = min(hs, n - 1)
    h0 = int(np.clip(int(hit_offset), 0, n - hs))
    h1 = h0 + hs - 1  # inclusive end of hold window (contains `hs` frames: h0 .. h0 + hs - 1)

    tau = np.empty((n,), dtype=np.float64)
    # Pre-hit: exact 1:1 linear mapping [0 .. h0]
    if h0 > 0:
        tau[: h0 + 1] = np.linspace(0.0, float(h0), h0 + 1, dtype=np.float64)
    else:
        tau[0] = 0.0

    # Hold window [h0 .. h1]: tiny monotonic micro-advance (<= 0.08 frames total)
    if h1 == n - 1:
        # Hit lands right at the very tail of the beat
        hold_start = float(h0)
        tau[h0:] = np.linspace(hold_start, end_val, n - h0, dtype=np.float64)
        if end_val - hold_start > 0.12 and h0 > 0:
            # Shift tiny slack into pre-hit so hold remains flat and ends at end_val
            hold_start = max(0.0, end_val - 0.06)
            tau[: h0 + 1] = np.linspace(0.0, hold_start, h0 + 1, dtype=np.float64)
            tau[h0:] = np.linspace(hold_start, end_val, n - h0, dtype=np.float64)
        tau[0] = 0.0
        tau[-1] = end_val
        return tau

    max_slack = max(0.0, end_val - float(h0))
    hold_advance = min(0.06, 0.02 * float(hs - 1), 0.5 * max_slack)
    hold_end = float(h0) + hold_advance
    tau[h0 : h1 + 1] = np.linspace(float(h0), hold_end, hs, dtype=np.float64)

    # Follow-through [h1 .. n - 1]: smooth slow-mo ramp from ~0.25x up to normal pace
    rem = n - 1 - h1
    if rem >= 3:
        ramp_len = min(4, rem)
        step_weights = np.ones((rem,), dtype=np.float64)
        for k in range(ramp_len):
            u = float(k + 1) / float(ramp_len + 1)
            step_weights[k] = 0.25 + 0.75 * float(_smoothstep(u))
        cum = np.concatenate(([0.0], np.cumsum(step_weights)))
        cum /= max(float(cum[-1]), 1e-9)
        tau[h1:] = hold_end + (end_val - hold_end) * cum
    else:
        tau[h1:] = np.linspace(hold_end, end_val, rem + 1, dtype=np.float64)

    tau[0] = 0.0
    tau[-1] = end_val
    return np.maximum.accumulate(tau)


def _trapezoidal_arc_fractions(n_frames: int, ramp_frac: float = 0.20) -> np.ndarray:
    """Return smooth normalized distance fractions ``s[0]=0 .. s[-1]=1`` with trapezoidal velocity."""
    if n_frames <= 1:
        return np.zeros((max(0, n_frames),), dtype=np.float64)
    u = np.linspace(0.0, 1.0, n_frames, dtype=np.float64)
    r = float(np.clip(ramp_frac, 0.05, 0.45))
    vel = np.where(u < r, u / r, np.where(u > 1.0 - r, (1.0 - u) / r, 1.0))
    # Trapezoidal cumulative integral
    cum = np.zeros_like(u)
    cum[1:] = np.cumsum(0.5 * (vel[:-1] + vel[1:]) * (u[1:] - u[:-1]))
    total = float(cum[-1])
    if total <= 1e-12:
        return u
    s = cum / total
    s[0] = 0.0
    s[-1] = 1.0
    return s


def _eval_polyline_xz(
    points: list[tuple[float, float]],
    fractions: np.ndarray,
    default_yaw_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample world ``(xz (T,2), yaw_rad (T,))`` along a 2D polyline at normalized fractions."""
    clean: list[tuple[float, float]] = [points[0]]
    for pt in points[1:]:
        if math.hypot(pt[0] - clean[-1][0], pt[1] - clean[-1][1]) > 1e-5:
            clean.append(pt)

    t_len = fractions.shape[0]
    if len(clean) == 1:
        xz = np.tile(np.array(clean[0], dtype=np.float64), (t_len, 1))
        yaw = np.full((t_len,), float(default_yaw_rad), dtype=np.float64)
        return xz, yaw

    pts = np.asarray(clean, dtype=np.float64)
    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=-1)
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(cum[-1])
    seg_yaws = np.arctan2(diffs[:, 0], diffs[:, 1])

    dists = fractions * total_len
    xz = np.empty((t_len, 2), dtype=np.float64)
    yaw = np.empty((t_len,), dtype=np.float64)
    num_segs = len(seg_lens)

    for i, d in enumerate(dists.tolist()):
        seg = int(np.searchsorted(cum, d, side="right")) - 1
        seg = max(0, min(num_segs - 1, seg))
        local = (d - cum[seg]) / max(seg_lens[seg], 1e-9)
        local = max(0.0, min(1.0, local))
        xz[i] = pts[seg] + local * diffs[seg]
        yaw[i] = seg_yaws[seg]

    # Smooth heading across corners without shifting exact start/end positions
    if t_len >= 3:
        sin_y = np.sin(yaw)
        cos_y = np.cos(yaw)
        kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15], dtype=np.float64)
        pad = 2
        sp = np.pad(sin_y, pad, mode="edge")
        cp = np.pad(cos_y, pad, mode="edge")
        yaw = np.arctan2(np.convolve(sp, kernel, mode="valid"), np.convolve(cp, kernel, mode="valid"))

    return xz, yaw


def _is_clip_in_place(clip: MotionClip) -> bool:
    mtype = str(clip.metadata.get("motion_type", "")).lower()
    if mtype == "in_place":
        return True
    if mtype == "root_motion":
        return False
    if clip.num_frames < 2:
        return True
    disp = float(
        np.hypot(
            clip.root_pos[-1, 0] - clip.root_pos[0, 0],
            clip.root_pos[-1, 2] - clip.root_pos[0, 2],
        )
    )
    return disp < 0.08


def _sample_clip_segment(
    clip: MotionClip | None,
    beat_len: int,
    actor: ActorSpec,
    anchor_xz: tuple[float, float],
    anchor_yaw_rad: float,
    base_y_offset: float,
    *,
    trim_start: int = 0,
    trim_end: int | None = None,
    speed: float = 1.0,
    hit_offset: int | None = None,
    hitstop_frames: int = 0,
    waypoints_2d: list[tuple[float, float]] | None = None,
    force_loop: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, float]:
    """Sample a single beat segment into world space ``(root_pos, delta_rot, foot_contact, fingers, end_yaw)``."""
    h_scale = float(actor.height_m) / VREF22_CANONICAL_HEIGHT_M
    q_anchor = q_from_axis_angle(np.array([0.0, 1.0, 0.0], dtype=np.float64), anchor_yaw_rad)

    if clip is None or clip.num_frames == 0:
        rp = np.zeros((beat_len, 3), dtype=np.float64)
        rp[:, 0] = anchor_xz[0]
        rp[:, 1] = VREF22_HIP_HEIGHT_M * h_scale + base_y_offset
        rp[:, 2] = anchor_xz[1]
        dr = q_identity((beat_len, 22), dtype=np.float64)
        dr[:, 0] = q_anchor
        fc = np.ones((beat_len, 2), dtype=np.uint8)
        end_yaw = anchor_yaw_rad
        if waypoints_2d:
            fracs = _trapezoidal_arc_fractions(beat_len)
            pts = [anchor_xz, *[(float(x), float(z)) for x, z in waypoints_2d]]
            path_xz, path_yaw = _eval_polyline_xz(pts, fracs, anchor_yaw_rad)
            rp[:, 0] = path_xz[:, 0]
            rp[:, 2] = path_xz[:, 1]
            dr[:, 0] = q_from_axis_angle(
                np.broadcast_to(np.array([0.0, 1.0, 0.0]), (beat_len, 3)),
                path_yaw,
            )
            end_yaw = float(path_yaw[-1])
        return rp, dr, fc, None, end_yaw

    src_n = clip.num_frames
    t0 = max(0, min(src_n - 1, int(trim_start)))
    t1 = src_n if trim_end is None else max(t0 + 1, min(src_n, int(trim_end)))
    sub_rp = clip.root_pos[t0:t1].astype(np.float64)
    sub_dr = q_normalize(clip.local_rot_xyzw[t0:t1].astype(np.float64))
    sub_fc = (
        clip.foot_contact[t0:t1].astype(np.uint8)
        if clip.foot_contact.shape[0] >= t1
        else np.ones((t1 - t0, 2), dtype=np.uint8)
    )
    sub_fg = (
        q_normalize(clip.finger_rot_xyzw[t0:t1].astype(np.float64))
        if clip.finger_rot_xyzw is not None and clip.finger_rot_xyzw.shape[0] >= t1
        else None
    )
    sub_n = sub_rp.shape[0]

    speed_c = float(np.clip(float(speed), SPEED_MIN, SPEED_MAX))
    if hit_offset is not None and hitstop_frames > 0:
        tau = build_hitstop_time_map(beat_len, hit_offset, hitstop_frames)
    else:
        tau = np.arange(beat_len, dtype=np.float64)

    src_times = tau * speed_c
    in_place = _is_clip_in_place(clip)
    is_loop = bool(clip.metadata.get("is_loopable", False)) or force_loop or (in_place and bool(waypoints_2d))

    max_idx = float(max(0, sub_n - 1))
    loop_cycles = np.zeros((beat_len,), dtype=np.float64)
    if sub_n == 1:
        wrapped = np.zeros((beat_len,), dtype=np.float64)
    elif is_loop and max_idx > 0.0:
        loop_cycles = np.floor(src_times / max_idx)
        wrapped = np.mod(src_times, max_idx)
    else:
        wrapped = np.clip(src_times, 0.0, max_idx)

    i0 = np.floor(wrapped).astype(np.int64)
    i1 = np.minimum(i0 + 1, sub_n - 1)
    frac = wrapped - i0

    # Sample root_pos & accumulate root_motion loop offset if looping a root-motion clip
    rp_local = (1.0 - frac[:, None]) * sub_rp[i0] + frac[:, None] * sub_rp[i1]
    if is_loop and not in_place and sub_n > 1:
        cycle_delta = np.array(
            [sub_rp[-1, 0] - sub_rp[0, 0], 0.0, sub_rp[-1, 2] - sub_rp[0, 2]],
            dtype=np.float64,
        )
        rp_local = rp_local + loop_cycles[:, None] * cycle_delta[None, :]

    # Sample local rotations via vectorized SLERP
    dr_local = q_slerp(sub_dr[i0], sub_dr[i1], frac[:, None])
    near_idx = np.clip(np.rint(wrapped).astype(np.int64), 0, sub_n - 1)
    fc_out = sub_fc[near_idx].copy()

    fg_out: np.ndarray | None = None
    if sub_fg is not None:
        fg_out = q_slerp(sub_fg[i0], sub_fg[i1], frac[:, None])

    # Proportional root-translation scaling: actor.height_m / clip.source_height_m
    src_h = float(clip.source_height_m) if clip.source_height_m > 0.1 else VREF22_CANONICAL_HEIGHT_M
    root_scale = float(actor.height_m) / src_h

    rel_xz = np.stack(
        (
            (rp_local[:, 0] - sub_rp[0, 0]) * root_scale,
            np.zeros(beat_len, dtype=np.float64),
            (rp_local[:, 2] - sub_rp[0, 2]) * root_scale,
        ),
        axis=-1,
    )
    scaled_y = rp_local[:, 1] * root_scale + base_y_offset

    # Canonical clips already author forward along +Z (preserving natural stance hip cant, e.g. -18 deg guard).
    yaw0 = float(extract_heading_yaw_rad(sub_dr[0, 0]))
    yaw_end_local = float(extract_heading_yaw_rad(dr_local[-1, 0]))
    clip_delta_yaw = _wrap_angle_rad(yaw_end_local - yaw0)
    q_align = q_from_axis_angle(np.array([0.0, 1.0, 0.0], dtype=np.float64), anchor_yaw_rad)

    rp_world = np.empty((beat_len, 3), dtype=np.float64)
    dr_world = dr_local.copy()

    if in_place and waypoints_2d:
        fracs = _trapezoidal_arc_fractions(beat_len)
        if hit_offset is not None and hitstop_frames > 0 and beat_len > 1:
            # Respect hitstop hold on waypoint motion too
            fracs = np.interp(tau / float(beat_len - 1), np.linspace(0.0, 1.0, beat_len), fracs)
        pts = [anchor_xz, *[(float(x), float(z)) for x, z in waypoints_2d]]
        path_xz, path_yaw = _eval_polyline_xz(pts, fracs, anchor_yaw_rad)
        rp_world[:, 0] = path_xz[:, 0]
        rp_world[:, 1] = scaled_y
        rp_world[:, 2] = path_xz[:, 1]
        q_yaws = q_from_axis_angle(
            np.broadcast_to(np.array([0.0, 1.0, 0.0]), (beat_len, 3)),
            path_yaw,
        )
        dr_world[:, 0] = q_normalize(q_mul(q_yaws, dr_local[:, 0]))
        end_yaw = float(path_yaw[-1])
    else:
        rot_xz = q_rotate(q_align, rel_xz)
        rp_world[:, 0] = anchor_xz[0] + rot_xz[:, 0]
        rp_world[:, 1] = scaled_y
        rp_world[:, 2] = anchor_xz[1] + rot_xz[:, 2]
        dr_world[:, 0] = q_normalize(q_mul(q_align, dr_local[:, 0]))
        end_yaw = _wrap_angle_rad(anchor_yaw_rad + clip_delta_yaw)

    # Subtle ±2 mm high-freq horizontal micro-tremor during Hitstop so frozen impact feels alive
    if hit_offset is not None and hitstop_frames > 0:
        hs_s = max(0, int(hit_offset))
        hs_e = min(beat_len, hs_s + int(hitstop_frames))
        for k in range(hs_s, hs_e):
            sign = 1.0 if ((k - hs_s) % 2 == 0) else -1.0
            rp_world[k, 0] += sign * HITSTOP_TREMOR_M
            rp_world[k, 2] -= sign * HITSTOP_TREMOR_M * 0.5

    return rp_world, dr_world, fc_out, fg_out, end_yaw


def _is_actor_prior_locked(
    actor_id: str,
    prior_beat_id: str | None,
    locks: list[LockEntry],
) -> bool:
    candidates = [
        f"cast.{actor_id}.spawn",
        f"cast.{actor_id}",
        f"actor.{actor_id}.spawn",
        f"actor.{actor_id}",
    ]
    if prior_beat_id:
        candidates.extend([f"beat.{prior_beat_id}", f"beats.{prior_beat_id}"])
    return any(is_path_locked(c, locks) for c in candidates)


def _find_pair_record(
    beat: BeatSpec,
    pairs: dict[str, ClipPairRecord],
) -> ClipPairRecord | None:
    res = beat.resolution
    if res is None:
        return None
    if res.pair_id and res.pair_id in pairs:
        return pairs[res.pair_id]
    if res.clip_id and res.partner_clip_id:
        for pr in pairs.values():
            if pr.attacker_clip_id == res.clip_id and pr.defender_clip_id == res.partner_clip_id:
                return pr
    return None


def _apply_tail_warp(
    rp: np.ndarray,
    dr: np.ndarray,
    fc: np.ndarray,
    seg_start: int,
    seg_end: int,
    delta_xz: tuple[float, float],
    delta_yaw_rad: float,
    height_scale: float,
    fps: int,
) -> None:
    """Smoothly distribute ``(delta_xz, delta_yaw_rad)`` across the last ``<=24`` frames of ``[seg_start, seg_end)``."""
    prior_len = seg_end - seg_start
    if prior_len <= 0:
        return
    w_len = min(PAIR_WARP_MAX_TAIL_FRAMES, prior_len)
    w_start = seg_end - w_len
    if w_len == 1:
        weights = np.array([1.0], dtype=np.float64)
    else:
        u = np.linspace(0.0, 1.0, w_len, dtype=np.float64)
        weights = _smoothstep(u)

    dx, dz = float(delta_xz[0]), float(delta_xz[1])
    rp[w_start:seg_end, 0] += weights * dx
    rp[w_start:seg_end, 2] += weights * dz

    if abs(delta_yaw_rad) > 1e-6:
        q_dy = q_from_axis_angle(
            np.broadcast_to(np.array([0.0, 1.0, 0.0]), (w_len, 3)),
            weights * delta_yaw_rad,
        )
        dr[w_start:seg_end, 0] = q_normalize(q_mul(q_dy, dr[w_start:seg_end, 0]))

    # Recompute foot contacts over the warped tail so sliding stride frames aren't falsely over-pinned
    if math.hypot(dx, dz) > 0.03 or abs(math.degrees(delta_yaw_rad)) > 5.0:
        pad_s = max(0, w_start - 1)
        pad_e = min(rp.shape[0], seg_end + 1)
        wpos_sub, _ = forward_kinematics(rp[pad_s:pad_e], dr[pad_s:pad_e], height_scale=height_scale)
        fc_sub = compute_foot_contact(wpos_sub, fps=fps)
        off = w_start - pad_s
        fc[w_start:seg_end] = fc_sub[off : off + w_len]


def _write_with_blend(
    dst_rp: np.ndarray,
    dst_dr: np.ndarray,
    dst_fc: np.ndarray,
    dst_fg: np.ndarray | None,
    src_rp: np.ndarray,
    src_dr: np.ndarray,
    src_fc: np.ndarray,
    src_fg: np.ndarray | None,
    start: int,
    end: int,
    blend_in_frames: int,
    has_prior: bool,
    fps: float = 24.0,
) -> None:
    """Write beat segment into actor buffers with Bollo quintic inertialization on entry."""
    beat_len = end - start
    if beat_len <= 0:
        return

    b_len = min(int(blend_in_frames), beat_len) if (has_prior and start > 0 and blend_in_frames > 0) else 0
    if b_len > 0:
        prev_rp1 = dst_rp[start - 1].copy()
        prev_rp0 = dst_rp[start - 2].copy() if start >= 2 else None
        prev_dr1 = dst_dr[start - 1].copy()
        prev_dr0 = dst_dr[start - 2].copy() if start >= 2 else None

        dst_rp[start:end] = inertialize_vec3_track(prev_rp1, prev_rp0, src_rp, b_len, fps=fps)
        dst_dr[start:end] = inertialize_quat_track(prev_dr1, prev_dr0, src_dr, b_len, fps=fps)

        half = b_len // 2
        if half > 0:
            dst_fc[start : start + half] = dst_fc[start - 1]
        dst_fc[start + half : end] = src_fc[half:]

        if dst_fg is not None and src_fg is not None:
            prev_fg1 = dst_fg[start - 1].copy()
            prev_fg0 = dst_fg[start - 2].copy() if start >= 2 else None
            dst_fg[start:end] = inertialize_quat_track(prev_fg1, prev_fg0, src_fg, b_len, fps=fps)
    else:
        dst_rp[start:end] = src_rp
        dst_dr[start:end] = src_dr
        dst_fc[start:end] = src_fc
        if dst_fg is not None and src_fg is not None:
            dst_fg[start:end] = src_fg


def compile_actor_tracks(
    project: ProjectState,
    clips: dict[str, MotionClip],
    pairs: dict[str, ClipPairRecord],
    actor_ids: list[str] | None = None,
) -> CompiledActors:
    """Compile all (or requested) actor timelines into canonical ``vref22`` world/local tracks."""
    t_len = int(project.duration_frames)
    fps = int(project.fps)
    floor_y = float(project.stage.floor_y)
    actors_map: dict[str, ActorSpec] = {a.id: a for a in project.cast}
    all_ids = [a.id for a in project.cast]

    target_set: set[str]
    if actor_ids is None:
        target_ids = list(all_ids)
        target_set = set(all_ids)
    else:
        target_ids = [aid for aid in all_ids if aid in set(actor_ids)]
        target_set = set(target_ids)

    # Expand simulation set with coupled paired partners so anchor math stays exact
    sim_set = set(target_set)
    changed = True
    while changed:
        changed = False
        for beat in project.beats:
            if (
                beat.mode == "paired"
                and beat.attacker
                and beat.defender
                and (beat.attacker in sim_set) != (beat.defender in sim_set)
            ):
                if beat.attacker in actors_map:
                    sim_set.add(beat.attacker)
                if beat.defender in actors_map:
                    sim_set.add(beat.defender)
                changed = True
    sim_ids = [aid for aid in all_ids if aid in sim_set]

    has_any_fingers = any(c.finger_rot_xyzw is not None for c in clips.values())
    root_pos: dict[str, np.ndarray] = {}
    delta_rot: dict[str, np.ndarray] = {}
    foot_contact: dict[str, np.ndarray] = {}
    finger_rot: dict[str, np.ndarray] | None = {} if has_any_fingers else None
    height_scales: dict[str, float] = {}

    cur_xz: dict[str, tuple[float, float]] = {}
    cur_yaw: dict[str, float] = {}
    base_y: dict[str, float] = {}
    last_written_end: dict[str, int] = {}
    last_beat_seg: dict[str, tuple[int, int, str | None]] = {}

    for aid in sim_ids:
        act = actors_map[aid]
        h_scale = float(act.height_m) / VREF22_CANONICAL_HEIGHT_M
        height_scales[aid] = h_scale
        sx, sy, sz = (float(act.spawn.position[0]), float(act.spawn.position[1]), float(act.spawn.position[2]))
        yaw_r = math.radians(float(act.spawn.yaw_deg))
        q_spawn = q_from_axis_angle(np.array([0.0, 1.0, 0.0], dtype=np.float64), yaw_r)

        rp = np.zeros((t_len, 3), dtype=np.float64)
        rp[:, 0] = sx
        rp[:, 1] = VREF22_HIP_HEIGHT_M * h_scale + sy
        rp[:, 2] = sz
        dr = q_identity((t_len, 22), dtype=np.float64)
        dr[:, 0] = q_spawn
        fc = np.ones((t_len, 2), dtype=np.uint8)

        root_pos[aid] = rp
        delta_rot[aid] = dr
        foot_contact[aid] = fc
        if finger_rot is not None:
            finger_rot[aid] = q_identity((t_len, 30), dtype=np.float64)

        cur_xz[aid] = (sx, sz)
        cur_yaw[aid] = yaw_r
        base_y[aid] = sy - floor_y
        last_written_end[aid] = 0
        last_beat_seg[aid] = (0, 0, None)

    hit_impulses = np.zeros((t_len,), dtype=np.float32)
    contact_events: list[dict[str, Any]] = []
    issues: list[QAIssue] = []

    ordered_beats = sorted(project.beats, key=lambda b: (b.frames.start, b.frames.end, b.id))

    def _fill_hold_gap(aid: str, up_to: int) -> None:
        prev_end = last_written_end[aid]
        if prev_end > 0 and up_to > prev_end:
            root_pos[aid][prev_end:up_to] = root_pos[aid][prev_end - 1]
            delta_rot[aid][prev_end:up_to] = delta_rot[aid][prev_end - 1]
            foot_contact[aid][prev_end:up_to] = foot_contact[aid][prev_end - 1]
            if finger_rot is not None:
                finger_rot[aid][prev_end:up_to] = finger_rot[aid][prev_end - 1]

    for beat in ordered_beats:
        s = int(beat.frames.start)
        e = min(int(beat.frames.end), t_len)
        beat_len = e - s
        if beat_len <= 0:
            continue

        res = beat.resolution
        trim_s = int(res.trim_start) if res else 0
        trim_e = res.trim_end if res else None
        speed = float(res.speed) if res else 1.0
        hit_offset: int | None = None
        hitstop_frames = 0
        if beat.contact is not None:
            hf = int(beat.contact.hit_frame)
            if s <= hf < e:
                hit_offset = hf - s
                hitstop_frames = int(beat.contact.hitstop_frames)
                hit_impulses[hf] = max(float(hit_impulses[hf]), float(beat.contact.impulse_shake))

        if beat.mode == "single":
            aid = beat.actor_id
            if not aid or aid not in sim_set:
                continue
            _fill_hold_gap(aid, s)
            clip_id = res.clip_id if res else None
            clip = clips.get(clip_id) if clip_id else None
            has_prior = last_written_end[aid] > 0
            anchor = (
                (float(root_pos[aid][s - 1, 0]), float(root_pos[aid][s - 1, 2]))
                if (has_prior and s > 0)
                else cur_xz[aid]
            )
            ayaw = cur_yaw[aid]

            alt_spec = list(beat.altitude_y)
            alt_curve, next_base_y = _eval_altitude_curve(alt_spec, base_y[aid], beat_len, hit_offset=hit_offset)
            src_rp, src_dr, src_fc, src_fg, end_yaw = _sample_clip_segment(
                clip,
                beat_len,
                actors_map[aid],
                anchor,
                ayaw,
                0.0,
                trim_start=trim_s,
                trim_end=trim_e,
                speed=speed,
                hit_offset=hit_offset,
                hitstop_frames=hitstop_frames,
                waypoints_2d=beat.waypoints_2d,
            )
            _apply_altitude_curve(src_rp, alt_curve, alt_spec, actors_map[aid].height_m)
            base_y[aid] = next_base_y
            _write_with_blend(
                root_pos[aid],
                delta_rot[aid],
                foot_contact[aid],
                finger_rot[aid] if finger_rot is not None else None,
                src_rp,
                src_dr,
                src_fc,
                src_fg,
                s,
                e,
                beat.blend_in_frames,
                has_prior,
                fps=float(fps),
            )
            cur_xz[aid] = (float(root_pos[aid][e - 1, 0]), float(root_pos[aid][e - 1, 2]))
            cur_yaw[aid] = end_yaw
            last_written_end[aid] = max(last_written_end[aid], e)
            last_beat_seg[aid] = (s, e, beat.id)

        elif beat.mode == "paired":
            atk_id = beat.attacker
            def_id = beat.defender
            if not atk_id or not def_id or atk_id not in sim_set or def_id not in sim_set:
                continue

            _fill_hold_gap(atk_id, s)
            _fill_hold_gap(def_id, s)

            atk_has_prior = last_written_end[atk_id] > 0
            def_has_prior = last_written_end[def_id] > 0

            atk_anchor = (
                (float(root_pos[atk_id][s - 1, 0]), float(root_pos[atk_id][s - 1, 2]))
                if (atk_has_prior and s > 0)
                else cur_xz[atk_id]
            )
            atk_yaw = cur_yaw[atk_id]
            def_anchor = (
                (float(root_pos[def_id][s - 1, 0]), float(root_pos[def_id][s - 1, 2]))
                if (def_has_prior and s > 0)
                else cur_xz[def_id]
            )
            def_yaw = cur_yaw[def_id]

            pair = _find_pair_record(beat, pairs)
            if pair is not None:
                avg_scale = 0.5 * (height_scales[atk_id] + height_scales[def_id])
                rel_local = np.array([pair.rel_dx * avg_scale, 0.0, pair.rel_dz * avg_scale], dtype=np.float64)
                q_atk_y = q_from_axis_angle(np.array([0.0, 1.0, 0.0], dtype=np.float64), atk_yaw)
                rel_world = q_rotate(q_atk_y, rel_local)
                req_def_xz = (atk_anchor[0] + float(rel_world[0]), atk_anchor[1] + float(rel_world[2]))
                req_def_yaw = _wrap_angle_rad(atk_yaw + math.radians(float(pair.rel_dyaw_deg)))

                dx_err = req_def_xz[0] - def_anchor[0]
                dz_err = req_def_xz[1] - def_anchor[1]
                pos_err = math.hypot(dx_err, dz_err)
                dyaw_rad = _wrap_angle_rad(req_def_yaw - def_yaw)
                yaw_err_deg = abs(math.degrees(dyaw_rad))

                need_warp = pos_err > 1e-3 or yaw_err_deg > 0.25
                if need_warp:
                    within_thresh = (pos_err <= PAIR_WARP_MAX_POS_M + 1e-6) and (
                        yaw_err_deg <= PAIR_WARP_MAX_YAW_DEG + 1e-6
                    )
                    def_seg_s, def_seg_e, def_prev_bid = last_beat_seg[def_id]
                    atk_seg_s, atk_seg_e, atk_prev_bid = last_beat_seg[atk_id]
                    def_locked = _is_actor_prior_locked(def_id, def_prev_bid, project.locks)
                    atk_locked = _is_actor_prior_locked(atk_id, atk_prev_bid, project.locks)

                    if within_thresh and s > 0 and (not def_locked or not atk_locked):
                        if not def_locked:
                            warp_start = def_seg_s if def_seg_e > 0 else 0
                            _apply_tail_warp(
                                root_pos[def_id],
                                delta_rot[def_id],
                                foot_contact[def_id],
                                warp_start,
                                s,
                                (dx_err, dz_err),
                                dyaw_rad,
                                height_scales[def_id],
                                fps,
                            )
                            def_anchor = req_def_xz
                            def_yaw = req_def_yaw
                        else:
                            # Warp attacker backward onto defender's anchor instead
                            req_atk_yaw = _wrap_angle_rad(def_yaw - math.radians(float(pair.rel_dyaw_deg)))
                            q_req_a = q_from_axis_angle(np.array([0.0, 1.0, 0.0]), req_atk_yaw)
                            rel_w_a = q_rotate(q_req_a, rel_local)
                            req_atk_xz = (def_anchor[0] - float(rel_w_a[0]), def_anchor[1] - float(rel_w_a[2]))
                            warp_start = atk_seg_s if atk_seg_e > 0 else 0
                            _apply_tail_warp(
                                root_pos[atk_id],
                                delta_rot[atk_id],
                                foot_contact[atk_id],
                                warp_start,
                                s,
                                (req_atk_xz[0] - atk_anchor[0], req_atk_xz[1] - atk_anchor[1]),
                                _wrap_angle_rad(req_atk_yaw - atk_yaw),
                                height_scales[atk_id],
                                fps,
                            )
                            atk_anchor = req_atk_xz
                            atk_yaw = req_atk_yaw
                    elif within_thresh and s == 0 and not def_locked:
                        def_anchor = req_def_xz
                        def_yaw = req_def_yaw
                    else:
                        # Exceeds threshold OR prior beat/spawn locked -> DO NOT teleport!
                        is_pos_fail = pos_err > PAIR_WARP_MAX_POS_M + 1e-6
                        val = round(pos_err, 4) if is_pos_fail else round(yaw_err_deg, 2)
                        thr = PAIR_WARP_MAX_POS_M if is_pos_fail else PAIR_WARP_MAX_YAW_DEG
                        issues.append(
                            QAIssue(
                                code="PAIR_ANCHOR_GAP",
                                severity="warning",
                                frame=s,
                                actor_id=def_id,
                                value=val,
                                threshold=thr,
                                auto_fixed=False,
                                message=(
                                    f"Paired beat {beat.id!r} entry gap ({pos_err:.2f} m, "
                                    f"{yaw_err_deg:.1f} deg) exceeds local warp limits or is locked; "
                                    "kept smooth blend without teleport."
                                ),
                                suggestion="Insert a transitional locomotion beat to close the gap.",
                            )
                        )
            else:
                # Non-rigid pair (e.g. dual-engine HY-Motion + Kimodo or independently retrieved clips):
                # ensure both fighters face each other cleanly before starting the exchange.
                dx_f = def_anchor[0] - atk_anchor[0]
                dz_f = def_anchor[1] - atk_anchor[1]
                if math.hypot(dx_f, dz_f) > 0.15:
                    face_atk_to_def = math.atan2(dx_f, dz_f)
                    face_def_to_atk = _wrap_angle_rad(face_atk_to_def + math.pi)
                    if not is_path_locked(f"cast.{atk_id}", project.locks):
                        atk_yaw = face_atk_to_def
                    if not is_path_locked(f"cast.{def_id}", project.locks):
                        def_yaw = face_def_to_atk

            atk_clip_id = res.clip_id if res else None
            def_clip_id = res.partner_clip_id if res else None
            if def_clip_id is None and pair is not None:
                def_clip_id = pair.defender_clip_id
            atk_clip = clips.get(atk_clip_id) if atk_clip_id else None
            def_clip = clips.get(def_clip_id) if def_clip_id else None

            atk_alt_spec = list(beat.altitude_y)
            def_alt_spec: list[float] = []
            # Auto air-to-ground descent fallback: if a paired contact beat starts with >0.5m
            # vertical separation and no explicit altitude_y, smoothly dive the airborne actor
            # down to the opponent's elevation by hit_frame so close combat actually connects.
            if not atk_alt_spec and beat.contact is not None and abs(base_y[atk_id] - base_y[def_id]) > 0.5:
                if base_y[atk_id] > base_y[def_id]:
                    atk_alt_spec = [base_y[def_id]]
                else:
                    def_alt_spec = [base_y[atk_id]]

            atk_alt_curve, atk_next_base_y = _eval_altitude_curve(
                atk_alt_spec, base_y[atk_id], beat_len, hit_offset=hit_offset
            )
            def_alt_curve, def_next_base_y = _eval_altitude_curve(
                def_alt_spec, base_y[def_id], beat_len, hit_offset=hit_offset
            )

            atk_rp, atk_dr, atk_fc, atk_fg, atk_end_yaw = _sample_clip_segment(
                atk_clip,
                beat_len,
                actors_map[atk_id],
                atk_anchor,
                atk_yaw,
                0.0,
                trim_start=trim_s,
                trim_end=trim_e,
                speed=speed,
                hit_offset=hit_offset,
                hitstop_frames=hitstop_frames,
            )
            _apply_altitude_curve(atk_rp, atk_alt_curve, atk_alt_spec, actors_map[atk_id].height_m)
            base_y[atk_id] = atk_next_base_y

            def_rp, def_dr, def_fc, def_fg, def_end_yaw = _sample_clip_segment(
                def_clip,
                beat_len,
                actors_map[def_id],
                def_anchor,
                def_yaw,
                0.0,
                trim_start=trim_s,
                trim_end=trim_e,
                speed=speed,
                hit_offset=hit_offset,
                hitstop_frames=hitstop_frames,
            )
            _apply_altitude_curve(def_rp, def_alt_curve, def_alt_spec, actors_map[def_id].height_m)
            base_y[def_id] = def_next_base_y

            _write_with_blend(
                root_pos[atk_id],
                delta_rot[atk_id],
                foot_contact[atk_id],
                finger_rot[atk_id] if finger_rot is not None else None,
                atk_rp,
                atk_dr,
                atk_fc,
                atk_fg,
                s,
                e,
                beat.blend_in_frames,
                atk_has_prior,
                fps=float(fps),
            )
            _write_with_blend(
                root_pos[def_id],
                delta_rot[def_id],
                foot_contact[def_id],
                finger_rot[def_id] if finger_rot is not None else None,
                def_rp,
                def_dr,
                def_fc,
                def_fg,
                s,
                e,
                beat.blend_in_frames,
                def_has_prior,
                fps=float(fps),
            )

            cur_xz[atk_id] = (float(root_pos[atk_id][e - 1, 0]), float(root_pos[atk_id][e - 1, 2]))
            cur_yaw[atk_id] = atk_end_yaw
            last_written_end[atk_id] = max(last_written_end[atk_id], e)
            last_beat_seg[atk_id] = (s, e, beat.id)

            cur_xz[def_id] = (float(root_pos[def_id][e - 1, 0]), float(root_pos[def_id][e - 1, 2]))
            cur_yaw[def_id] = def_end_yaw
            last_written_end[def_id] = max(last_written_end[def_id], e)
            last_beat_seg[def_id] = (s, e, beat.id)

            if beat.contact is not None and s <= beat.contact.hit_frame < e:
                contact_events.append(
                    {
                        "beat_id": beat.id,
                        "hit_frame": int(beat.contact.hit_frame),
                        "attacker": atk_id,
                        "defender": def_id,
                        "bone_a": beat.contact.bone_a,
                        "bone_b": beat.contact.bone_b,
                        "target_dist_m": float(beat.contact.target_dist_m),
                        "hitstop_frames": int(beat.contact.hitstop_frames),
                        "impulse_shake": float(beat.contact.impulse_shake),
                    }
                )

    # Hold final pose through trailing gap up to duration_frames
    for aid in sim_ids:
        _fill_hold_gap(aid, t_len)

    # Apply pre-QA contact distance alignment, 2-Bone analytical limb IK, and hit recoil
    if contact_events:
        apply_contact_refinement(project, root_pos, delta_rot, height_scales, contact_events)

    # Filter outputs to requested actor_ids & run canonical FK
    out_rp: dict[str, np.ndarray] = {}
    out_dr: dict[str, np.ndarray] = {}
    out_wp: dict[str, np.ndarray] = {}
    out_wr: dict[str, np.ndarray] = {}
    out_fc: dict[str, np.ndarray] = {}
    out_fg: dict[str, np.ndarray] | None = {} if finger_rot is not None else None
    out_hs: dict[str, float] = {}

    for aid in target_ids:
        rp_f32 = root_pos[aid].astype(np.float32)
        dr_f32 = q_normalize(delta_rot[aid]).astype(np.float32)
        wp_f32, wr_f32 = forward_kinematics(rp_f32, dr_f32, height_scale=height_scales[aid])
        out_rp[aid] = rp_f32
        out_dr[aid] = dr_f32
        out_wp[aid] = wp_f32
        out_wr[aid] = wr_f32
        out_fc[aid] = foot_contact[aid]
        out_hs[aid] = height_scales[aid]
        if out_fg is not None and finger_rot is not None:
            out_fg[aid] = q_normalize(finger_rot[aid]).astype(np.float32)

    return CompiledActors(
        actor_ids=target_ids,
        root_pos=out_rp,
        delta_rot=out_dr,
        world_pos=out_wp,
        world_rot=out_wr,
        foot_contact=out_fc,
        finger_rot=out_fg,
        hit_impulses=hit_impulses,
        contact_events=contact_events,
        issues=issues,
        height_scales=out_hs,
    )
