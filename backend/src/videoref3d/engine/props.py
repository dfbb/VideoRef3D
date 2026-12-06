"""Deterministic solver for static and dynamic cuboid props (attach_socket, impulse, keyframe)."""

from __future__ import annotations

import math

import numpy as np

from videoref3d.motions.quat import q_from_axis_angle, q_mul, q_normalize, q_rotate, q_slerp
from videoref3d.schema.constants import FPS, VREF22_INDEX
from videoref3d.schema.models import PropEvent, PropSpec

_GRAVITY_MPS2: float = 9.81
_SUBSTEPS: int = 4
_BOUNCE_STOP_SPEED: float = 0.25


def _base_prop_rot(prop: PropSpec) -> np.ndarray:
    q = np.asarray(prop.rotation_xyzw, dtype=np.float64)
    is_ident = (
        abs(q[0]) < 1e-6 and abs(q[1]) < 1e-6 and abs(q[2]) < 1e-6 and abs(abs(q[3]) - 1.0) < 1e-6
    )
    if is_ident and abs(float(prop.yaw_deg)) > 1e-6:
        return q_from_axis_angle(
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
            math.radians(float(prop.yaw_deg)),
        )
    return q_normalize(q)


def _extract_yaw_quat(q: np.ndarray) -> np.ndarray:
    """Project arbitrary unit quaternion onto upright yaw-only rotation around +Y."""
    fwd = q_rotate(q, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    hx, hz = float(fwd[0]), float(fwd[2])
    if hx * hx + hz * hz < 1e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    yaw = math.atan2(hx, hz)
    return q_from_axis_angle(np.array([0.0, 1.0, 0.0], dtype=np.float64), yaw)


def _simulate_ballistic(
    start_pos: np.ndarray,
    start_rot: np.ndarray,
    vel_xyz: np.ndarray,
    omega_xyz: np.ndarray,
    start_frame: int,
    end_frame: int,
    fps: int,
    rest_y: float,
    restitution: float,
    friction: float,
    out_pose: np.ndarray,
) -> None:
    """Deterministic sub-stepped ballistic flight, floor bounce, friction slide, and tumble settle."""
    if start_frame >= end_frame:
        return
    pos = np.array(start_pos, dtype=np.float64, copy=True)
    rot = q_normalize(np.array(start_rot, dtype=np.float64, copy=True))
    vel = np.array(vel_xyz, dtype=np.float64, copy=True)
    omega = np.array(omega_xyz, dtype=np.float64, copy=True)

    pos[1] = max(pos[1], rest_y)
    out_pose[start_frame, :3] = pos
    out_pose[start_frame, 3:7] = rot

    dt = 1.0 / (max(1, int(fps)) * float(_SUBSTEPS))
    e = float(np.clip(restitution, 0.0, 1.0))
    mu = max(0.0, float(friction))

    for f in range(start_frame + 1, end_frame):
        for _ in range(_SUBSTEPS):
            grounded = pos[1] <= rest_y + 1e-6 and vel[1] <= 0.0
            if not grounded:
                vel[1] -= _GRAVITY_MPS2 * dt
            pos += vel * dt

            if pos[1] <= rest_y:
                pos[1] = rest_y
                if vel[1] < -_BOUNCE_STOP_SPEED:
                    vel[1] = -e * vel[1]
                    # Slight energy loss on tangential impact
                    horiz_damp = max(0.0, 1.0 - 0.15 * mu)
                    vel[0] *= horiz_damp
                    vel[2] *= horiz_damp
                    omega *= 0.85
                else:
                    vel[1] = 0.0
                    # Coulomb sliding friction stops cleanly in finite time
                    speed_xz = math.hypot(float(vel[0]), float(vel[2]))
                    if speed_xz > 1e-6:
                        dv = mu * _GRAVITY_MPS2 * dt
                        if dv >= speed_xz:
                            vel[0] = 0.0
                            vel[2] = 0.0
                        else:
                            scale = (speed_xz - dv) / speed_xz
                            vel[0] *= scale
                            vel[2] *= scale
                    # Damp tumble and smoothly settle onto flat upright face
                    omega *= math.exp(-7.5 * dt)
                    upright = _extract_yaw_quat(rot)
                    settle_alpha = 1.0 - math.exp(-10.0 * dt)
                    rot = q_slerp(rot, upright, settle_alpha)

            w_mag = float(np.linalg.norm(omega))
            if w_mag > 1e-6:
                dq = q_from_axis_angle(omega / w_mag, w_mag * dt)
                rot = q_normalize(q_mul(dq, rot))

        # Final micro-clamp so resting height is exact rest_y with zero jitter
        if pos[1] <= rest_y + 1e-6 and abs(vel[1]) < 1e-6:
            pos[1] = rest_y
            if math.hypot(float(vel[0]), float(vel[2])) < 1e-4 and float(np.linalg.norm(omega)) < 0.05:
                vel[:] = 0.0
                omega[:] = 0.0
                rot = _extract_yaw_quat(rot)

        out_pose[f, :3] = pos
        out_pose[f, 3:7] = rot


def _event_start_frame(ev: PropEvent) -> int:
    if ev.kind == "attach_socket" and ev.frames is not None:
        return int(ev.frames.start)
    return int(ev.frame or 0)


def _interpolate_keyframes(
    keyframes: list[PropEvent],
    default_rot: np.ndarray,
    num_frames: int,
    out_pose: np.ndarray,
    stop_frame: int,
) -> None:
    if not keyframes:
        return
    kfs = sorted(keyframes, key=lambda e: int(e.frame or 0))
    n = len(kfs)

    def _kf_pos(ev: PropEvent) -> np.ndarray:
        return np.asarray(ev.position, dtype=np.float64)

    def _kf_rot(ev: PropEvent, fallback: np.ndarray) -> np.ndarray:
        if ev.rotation_xyzw is not None:
            return q_normalize(np.asarray(ev.rotation_xyzw, dtype=np.float64))
        return fallback

    rots: list[np.ndarray] = []
    prev_r = default_rot
    for ev in kfs:
        r = _kf_rot(ev, prev_r)
        rots.append(r)
        prev_r = r

    for i in range(n):
        f0 = int(kfs[i].frame or 0)
        if f0 >= stop_frame or f0 >= num_frames:
            break
        p0 = _kf_pos(kfs[i])
        r0 = rots[i]
        out_pose[f0, :3] = p0
        out_pose[f0, 3:7] = r0

        if i + 1 < n:
            f1 = int(kfs[i + 1].frame or 0)
            p1 = _kf_pos(kfs[i + 1])
            r1 = rots[i + 1]
            span = max(1, f1 - f0)
            use_bezier = kfs[i].interpolation == "bezier" or kfs[i + 1].interpolation == "bezier"
            limit = min(f1 + 1, stop_frame, num_frames)
            for f in range(f0, limit):
                u = (f - f0) / float(span)
                s = (u * u * (3.0 - 2.0 * u)) if use_bezier else u
                out_pose[f, :3] = (1.0 - s) * p0 + s * p1
                out_pose[f, 3:7] = q_slerp(r0, r1, s)
        else:
            limit = min(stop_frame, num_frames)
            if f0 + 1 < limit:
                out_pose[f0 + 1 : limit, :3] = p0
                out_pose[f0 + 1 : limit, 3:7] = r0


def solve_dynamic_props(
    props: list[PropSpec],
    actor_world_pos: dict[str, np.ndarray],
    actor_world_rot: dict[str, np.ndarray],
    num_frames: int,
    fps: int = FPS,
    floor_y: float = 0.0,
) -> np.ndarray:
    """Solve per-frame world poses ``(P, T, 7) float32`` ``[px, py, pz, qx, qy, qz, qw]`` for all props."""
    t_len = max(0, int(num_frames))
    p_len = len(props)
    if p_len == 0 or t_len == 0:
        return np.zeros((p_len, t_len, 7), dtype=np.float32)

    out = np.zeros((p_len, t_len, 7), dtype=np.float64)
    fps_i = max(1, int(fps))

    for p_idx, prop in enumerate(props):
        pos0 = np.asarray(prop.position, dtype=np.float64)
        rot0 = _base_prop_rot(prop)
        pose = out[p_idx]
        pose[:, :3] = pos0
        pose[:, 3:7] = rot0

        if prop.mode != "dynamic" or not prop.prop_events:
            continue

        rest_y = float(floor_y) + 0.5 * float(prop.size[1])
        kind_order = {"keyframe": 0, "attach_socket": 1, "impulse": 2}
        events = sorted(
            prop.prop_events,
            key=lambda ev: (_event_start_frame(ev), kind_order.get(ev.kind, 9)),
        )

        # Group consecutive keyframe runs while preserving chronological interleaving
        segments: list[tuple[str, int, list[PropEvent]]] = []
        for ev in events:
            sf = _event_start_frame(ev)
            if sf >= t_len:
                continue
            if ev.kind == "keyframe" and segments and segments[-1][0] == "keyframe":
                segments[-1][2].append(ev)
            else:
                segments.append((ev.kind, sf, [ev]))

        for seg_idx, (kind, sf, seg_events) in enumerate(segments):
            next_start = segments[seg_idx + 1][1] if seg_idx + 1 < len(segments) else t_len
            stop = min(t_len, max(sf, next_start))

            if kind == "keyframe":
                fallback_rot = pose[max(0, sf - 1), 3:7] if sf > 0 else rot0
                _interpolate_keyframes(seg_events, fallback_rot, t_len, pose, stop)

            elif kind == "attach_socket":
                ev = seg_events[0]
                if ev.frames is None or not ev.actor_id or not ev.socket_bone:
                    continue
                if ev.actor_id not in actor_world_pos or ev.actor_id not in actor_world_rot:
                    continue
                b_idx = VREF22_INDEX[ev.socket_bone]
                awp = actor_world_pos[ev.actor_id]
                awr = actor_world_rot[ev.actor_id]
                local_off = np.asarray(ev.local_offset, dtype=np.float64)
                local_rot = q_normalize(np.asarray(ev.local_rot_xyzw, dtype=np.float64))

                s_f = max(0, int(ev.frames.start))
                e_f = min(int(ev.frames.end), t_len, awp.shape[0])
                if e_f > s_f:
                    bpos = awp[s_f:e_f, b_idx].astype(np.float64)
                    brot = q_normalize(awr[s_f:e_f, b_idx].astype(np.float64))
                    pose[s_f:e_f, :3] = bpos + q_rotate(brot, local_off)
                    pose[s_f:e_f, 3:7] = q_normalize(q_mul(brot, local_rot))

                    # On release, inherit bone linear velocity and drop smoothly under gravity
                    if e_f < stop:
                        if e_f - s_f >= 2:
                            rel_vel = (pose[e_f - 1, :3] - pose[e_f - 2, :3]) * float(fps_i)
                        else:
                            rel_vel = np.zeros(3, dtype=np.float64)
                        _simulate_ballistic(
                            start_pos=pose[e_f - 1, :3],
                            start_rot=pose[e_f - 1, 3:7],
                            vel_xyz=rel_vel,
                            omega_xyz=np.zeros(3, dtype=np.float64),
                            start_frame=e_f,
                            end_frame=stop,
                            fps=fps_i,
                            rest_y=rest_y,
                            restitution=float(ev.restitution),
                            friction=float(ev.friction),
                            out_pose=pose,
                        )

            elif kind == "impulse":
                ev = seg_events[0]
                if ev.velocity_xyz is None:
                    continue
                init_f = max(0, sf - 1)
                init_pos = pose[init_f, :3] if sf > 0 else pos0
                init_rot = pose[init_f, 3:7] if sf > 0 else rot0
                _simulate_ballistic(
                    start_pos=init_pos,
                    start_rot=init_rot,
                    vel_xyz=np.asarray(ev.velocity_xyz, dtype=np.float64),
                    omega_xyz=np.asarray(ev.angular_velocity_xyz, dtype=np.float64),
                    start_frame=sf,
                    end_frame=stop,
                    fps=fps_i,
                    rest_y=rest_y,
                    restitution=float(ev.restitution),
                    friction=float(ev.friction),
                    out_pose=pose,
                )

        # Guarantee unit-length quaternions across every frame
        pose[:, 3:7] = q_normalize(pose[:, 3:7])

    return out.astype(np.float32)
