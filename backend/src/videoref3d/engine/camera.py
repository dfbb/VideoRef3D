"""Constrained 32-preset camera solver with Cubic Bezier curves, 180-deg axis, and occlusion dodge."""

from __future__ import annotations

import math

import numpy as np

from videoref3d.motions.quat import q_conj, q_normalize, q_rotate
from videoref3d.schema.constants import CAMERA_PRESETS, VREF22_INDEX
from videoref3d.schema.models import BezierKeyframe, CameraCurve, ProjectState, PropSpec, QAIssue, ShotSpec

_CHEST_IDX = VREF22_INDEX["Chest"]
_HEAD_IDX = VREF22_INDEX["Head"]
_HIPS_IDX = VREF22_INDEX["Hips"]
_FOOT_L_IDX = VREF22_INDEX["LeftFoot"]

SUPPORTED_CAMERA_PRESETS: frozenset[str] = frozenset(CAMERA_PRESETS)


def lens_to_vertical_fov_deg(lens_mm: float, sensor_height_mm: float = 24.0) -> float:
    """Convert focal length (mm) and vertical sensor height (mm) to vertical FOV in degrees."""
    safe_lens = max(1.0, float(lens_mm))
    safe_sensor = max(1.0, float(sensor_height_mm))
    fov = math.degrees(2.0 * math.atan(safe_sensor / (2.0 * safe_lens)))
    return float(np.clip(fov, 8.0, 120.0))


def _cubic_bezier_1d(u: float, p0: float, p1: float, p2: float, p3: float) -> float:
    om = 1.0 - u
    return om * om * om * p0 + 3.0 * om * om * u * p1 + 3.0 * om * u * u * p2 + u * u * u * p3


def _cubic_bezier_1d_deriv(u: float, p0: float, p1: float, p2: float, p3: float) -> float:
    om = 1.0 - u
    return 3.0 * om * om * (p1 - p0) + 6.0 * om * u * (p2 - p1) + 3.0 * u * u * (p3 - p2)


def eval_bezier_channel(keyframes: list[BezierKeyframe], frames: np.ndarray) -> np.ndarray:
    """Evaluate a 1D Cubic Bezier keyframe channel on integer/float ``frames``."""
    kfs = sorted(keyframes, key=lambda k: int(k.frame))
    out = np.empty((frames.shape[0],), dtype=np.float64)
    if not kfs:
        out.fill(0.0)
        return out
    if len(kfs) == 1:
        out.fill(float(kfs[0].value))
        return out

    f_min = float(kfs[0].frame)
    f_max = float(kfs[-1].frame)
    kf_frames = [float(k.frame) for k in kfs]

    for idx, f_raw in enumerate(frames.tolist()):
        f = float(f_raw)
        if f <= f_min:
            out[idx] = float(kfs[0].value)
            continue
        if f >= f_max:
            out[idx] = float(kfs[-1].value)
            continue

        seg = 0
        for s in range(len(kfs) - 1):
            if kf_frames[s] <= f <= kf_frames[s + 1]:
                seg = s
                break
        k0, k1 = kfs[seg], kfs[seg + 1]
        x0, y0 = float(k0.frame), float(k0.value)
        x3, y3 = float(k1.frame), float(k1.value)
        span = x3 - x0
        if span <= 1e-9:
            out[idx] = y0
            continue
        if abs(f - x0) <= 1e-9:
            out[idx] = y0
            continue
        if abs(f - x3) <= 1e-9:
            out[idx] = y3
            continue

        # Clamp control-point X inside [x0, x3] so x(u) stays strictly monotonic
        x1 = float(np.clip(x0 + max(0.0, float(k0.out_tangent[0])), x0, x3))
        y1 = y0 + float(k0.out_tangent[1])
        x2 = float(np.clip(x3 + min(0.0, float(k1.in_tangent[0])), x0, x3))
        y2 = y3 + float(k1.in_tangent[1])

        lo, hi = 0.0, 1.0
        u = (f - x0) / span
        for _ in range(10):
            err = _cubic_bezier_1d(u, x0, x1, x2, x3) - f
            if abs(err) < 1e-9:
                break
            if err < 0.0:
                lo = u
            else:
                hi = u
            deriv = _cubic_bezier_1d_deriv(u, x0, x1, x2, x3)
            if abs(deriv) > 1e-9:
                u_next = u - err / deriv
                u = u_next if (lo < u_next < hi) else 0.5 * (lo + hi)
            else:
                u = 0.5 * (lo + hi)

        out[idx] = _cubic_bezier_1d(u, y0, y1, y2, y3)
    return out


def _seeded_smooth_noise_1d(num_frames: int, seed: int, freq: float) -> np.ndarray:
    """Deterministic multi-octave quintic-interpolated value noise in ``[-1, 1]``."""
    if num_frames <= 0:
        return np.zeros((0,), dtype=np.float64)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    out = np.zeros((num_frames,), dtype=np.float64)
    t = np.arange(num_frames, dtype=np.float64)
    amp = 1.0
    amp_sum = 0.0
    f_cur = float(freq)
    for _oct in range(3):
        n_ctrl = max(4, math.ceil(num_frames * f_cur) + 4)
        vals = rng.uniform(-1.0, 1.0, size=n_ctrl)
        x = t * f_cur
        i0 = np.floor(x).astype(np.int64)
        frac = x - i0
        # Quintic fade (Perlin improved curve)
        fade = frac * frac * frac * (frac * (frac * 6.0 - 15.0) + 10.0)
        v = (1.0 - fade) * vals[i0] + fade * vals[i0 + 1]
        out += amp * v
        amp_sum += amp
        amp *= 0.5
        f_cur *= 2.03
    return out / max(amp_sum, 1e-8)


def ray_intersects_obb(
    origin: np.ndarray,
    target: np.ndarray,
    prop_pos: np.ndarray,
    prop_rot_xyzw: np.ndarray,
    prop_size: np.ndarray,
) -> bool:
    """Return True if open segment ``(origin, target)`` intersects the cuboid OBB."""
    orig = np.asarray(origin, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    p_pos = np.asarray(prop_pos, dtype=np.float64)
    p_rot = q_normalize(np.asarray(prop_rot_xyzw, dtype=np.float64))
    half = 0.5 * np.asarray(prop_size, dtype=np.float64)

    q_inv = q_conj(p_rot)
    o_loc = q_rotate(q_inv, orig - p_pos)
    t_loc = q_rotate(q_inv, tgt - p_pos)
    d_loc = t_loc - o_loc

    t_min = 1e-3
    t_max = 1.0 - 1e-3
    for axis in range(3):
        if abs(d_loc[axis]) < 1e-10:
            if o_loc[axis] < -half[axis] or o_loc[axis] > half[axis]:
                return False
        else:
            inv_d = 1.0 / d_loc[axis]
            t1 = (-half[axis] - o_loc[axis]) * inv_d
            t2 = (half[axis] - o_loc[axis]) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return False
    return t_max >= t_min


def _ray_intersects_capsule(
    origin: np.ndarray,
    target: np.ndarray,
    cap_a: np.ndarray,
    cap_b: np.ndarray,
    radius: float,
) -> bool:
    """Return True if segment ``(origin, target)`` enters 3D capsule ``(cap_a, cap_b, radius)``."""
    d1 = target - origin
    d2 = cap_b - cap_a
    r = origin - cap_a
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))
    if a < 1e-10:
        return False
    c = float(np.dot(d1, r))
    if e < 1e-10:
        s = float(np.clip(-c / a, 0.02, 0.98))
        t = 0.0
    else:
        b = float(np.dot(d1, d2))
        denom = a * e - b * b
        s = float(np.clip((b * f - c * e) / denom, 0.02, 0.98)) if denom > 1e-10 else 0.5
        t = (b * s + f) / e
        if t < 0.0:
            t = 0.0
            s = float(np.clip(-c / a, 0.02, 0.98))
        elif t > 1.0:
            t = 1.0
            s = float(np.clip((b - c) / a, 0.02, 0.98))
    c1 = origin + s * d1
    c2 = cap_a + t * d2
    return float(np.linalg.norm(c1 - c2)) < radius


def _rot_xz(vx: float, vz: float, angle_rad: float) -> tuple[float, float]:
    """Rotate 2D XZ vector around +Y in right-handed Y-up coordinates."""
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return (vx * c + vz * s, -vx * s + vz * c)


def _smoothstep(u: np.ndarray) -> np.ndarray:
    return u * u * (3.0 - 2.0 * u)


def _compute_subject_tracks(
    subject_ids: list[str],
    actor_world_pos: dict[str, np.ndarray],
    num_frames: int,
    axis_side: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Compute per-frame subject centroid, head/chest height, line-of-action normal, and separation."""
    valid = [aid for aid in subject_ids if aid in actor_world_pos]
    if not valid:
        valid = list(actor_world_pos.keys())

    if not valid:
        mid = np.tile(np.array([0.0, 1.1, 0.0], dtype=np.float64), (num_frames, 1))
        ab = np.tile(np.array([1.0, 0.0], dtype=np.float64), (num_frames, 1))
        normal = np.tile(np.array([0.0, float(axis_side)], dtype=np.float64), (num_frames, 1))
        sep = np.full((num_frames,), 2.0, dtype=np.float64)
        return mid, ab, normal, sep, None, None

    chests = np.stack([actor_world_pos[aid][:num_frames, _CHEST_IDX].astype(np.float64) for aid in valid], axis=0)
    mid = np.mean(chests, axis=0)  # (T, 3)

    if len(valid) >= 2:
        pa = actor_world_pos[valid[0]][:num_frames, _CHEST_IDX].astype(np.float64)
        pb = actor_world_pos[valid[1]][:num_frames, _CHEST_IDX].astype(np.float64)
        diff_xz = pb[:, [0, 2]] - pa[:, [0, 2]]
        norms = np.linalg.norm(diff_xz, axis=-1)
        ab = np.empty((num_frames, 2), dtype=np.float64)
        last_ab = np.array([1.0, 0.0], dtype=np.float64)
        for t in range(num_frames):
            if norms[t] > 0.08:
                last_ab = diff_xz[t] / norms[t]
            ab[t] = last_ab
        # For A=(-1,0), B=(+1,0): ab=(1,0) => normal = (-ab_z, ab_x) = (0, +1) (+Z side)
        normal = np.stack((-ab[:, 1], ab[:, 0]), axis=-1)
        return mid, ab, normal, np.maximum(norms, 0.5), pa, pb

    pa = chests[0]
    ab = np.tile(np.array([1.0, 0.0], dtype=np.float64), (num_frames, 1))
    normal = np.tile(np.array([0.0, 1.0], dtype=np.float64), (num_frames, 1))
    sep = np.full((num_frames,), 1.5, dtype=np.float64)
    return mid, ab, normal, sep, pa, None


def _eval_shot_preset(
    shot: ShotSpec,
    s: int,
    e: int,
    mid: np.ndarray,
    ab: np.ndarray,
    normal: np.ndarray,
    sep: np.ndarray,
    pa: np.ndarray | None,
    pb: np.ndarray | None,
    axis_side: int,
    sensor_h: float,
    hit_point: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate one of the 32 ``CAMERA_PRESETS`` returning ``(pos, target, lens_mm, roll_deg)``."""
    n = e - s
    u = np.linspace(0.0, 1.0, n, dtype=np.float64) if n > 1 else np.zeros((1,), dtype=np.float64)
    su = _smoothstep(u)

    mid_s = mid[s:e]
    ab_s = ab[s:e]
    norm_s = normal[s:e] * float(axis_side)
    sep_s = sep[s:e]
    pa_s = pa[s:e] if pa is not None else mid_s
    pb_s = pb[s:e] if pb is not None else mid_s

    d0 = float(shot.distance_m)
    h0 = float(shot.height_m)
    az0 = math.radians(float(shot.azimuth_deg))
    lens0 = float(shot.lens_mm)
    roll0 = float(shot.roll_deg)
    preset = shot.preset

    # Helper to compute XZ camera around center given distance and azimuth offset (rad)
    def _polar_pos(
        centers: np.ndarray,
        base_n: np.ndarray,
        dist: np.ndarray | float,
        az_rad: np.ndarray | float,
        height: np.ndarray | float,
    ) -> np.ndarray:
        dist_a = np.broadcast_to(np.asarray(dist, dtype=np.float64), (n,))
        az_a = np.broadcast_to(np.asarray(az_rad, dtype=np.float64), (n,))
        h_a = np.broadcast_to(np.asarray(height, dtype=np.float64), (n,))
        ca = np.cos(az_a)
        sa = np.sin(az_a)
        rx = base_n[:, 0] * ca + base_n[:, 1] * sa
        rz = -base_n[:, 0] * sa + base_n[:, 1] * ca
        out = np.empty((n, 3), dtype=np.float64)
        out[:, 0] = centers[:, 0] + rx * dist_a
        out[:, 1] = np.maximum(0.10, h_a)
        out[:, 2] = centers[:, 2] + rz * dist_a
        return out

    # Fixed shot anchor (midpoint of shot window) for static/pan/tilt/dolly presets
    mid_avg = np.broadcast_to(np.mean(mid_s, axis=0), (n, 3)).copy()
    n_avg_raw = np.mean(norm_s, axis=0)
    n_len = float(np.linalg.norm(n_avg_raw))
    n_avg_vec = (n_avg_raw / n_len) if n_len > 1e-6 else np.array([0.0, float(axis_side)])
    n_avg = np.broadcast_to(n_avg_vec, (n, 2)).copy()
    ab_avg_raw = np.mean(ab_s, axis=0)
    ab_len = float(np.linalg.norm(ab_avg_raw))
    ab_avg_vec = (ab_avg_raw / ab_len) if ab_len > 1e-6 else np.array([1.0, 0.0])

    target = mid_s.copy()
    lens = np.full((n,), lens0, dtype=np.float64)
    roll = np.full((n,), roll0, dtype=np.float64)

    if preset == "static":
        pos = _polar_pos(mid_avg, n_avg, d0, az0, h0)
        target = mid_avg.copy()
    elif preset == "dolly_in":
        pos = _polar_pos(mid_avg, n_avg, d0 * (1.25 - 0.53 * su), az0, h0)
    elif preset == "dolly_out":
        pos = _polar_pos(mid_avg, n_avg, d0 * (0.72 + 0.58 * su), az0, h0)
    elif preset == "low_angle_dolly_in":
        pos = _polar_pos(mid_avg, n_avg, d0 * (1.25 - 0.55 * su), az0, max(0.42, 0.48 * h0))
        target = mid_s + np.array([0.0, 0.12, 0.0])
    elif preset == "truck_follow":
        pos = _polar_pos(mid_s, n_avg, d0, az0, h0)
    elif preset == "tracking_spring":
        # Critically damped spring lag on subject centroid
        sm = np.empty_like(mid_s)
        cur = mid_s[0].copy()
        vel = np.zeros(3, dtype=np.float64)
        stiff = 0.22
        damp = 0.72
        for i in range(n):
            acc = stiff * (mid_s[i] - cur) - damp * vel
            vel += acc
            cur = cur + vel
            sm[i] = cur
        pos = _polar_pos(sm, n_avg, d0, az0, h0)
        target = sm
    elif preset == "orbit":
        span = math.radians(30.0)
        pos = _polar_pos(mid_s, norm_s, d0, az0 + span * (2.0 * su - 1.0), h0)
    elif preset == "fast_orbit":
        span = math.radians(65.0)
        pos = _polar_pos(mid_s, norm_s, d0, az0 + span * (2.0 * u - 1.0), h0)
    elif preset == "crane_up":
        pos = _polar_pos(mid_avg, n_avg, d0 * (0.95 + 0.25 * su), az0, max(0.75, 0.7 * h0) + 2.4 * su)
    elif preset == "whip_pan":
        pos = _polar_pos(mid_avg, n_avg, d0, az0, h0)
        # Fast S-curve whip from actor A to actor B
        whip = _smoothstep(np.clip((u - 0.30) / 0.25, 0.0, 1.0))
        target = (1.0 - whip[:, None]) * pa_s + whip[:, None] * pb_s
        if np.allclose(pa_s, pb_s):
            lateral = np.array([ab_avg_vec[0], 0.0, ab_avg_vec[1]]) * 2.2
            target = mid_avg + (whip[:, None] * 2.0 - 1.0) * lateral[None, :]
    elif preset == "over_the_shoulder":
        # Behind actor A's shoulder on the allowed 180-deg side looking toward actor B
        side_off = norm_s * max(0.55, 0.22 * d0)
        back_off = -ab_s * max(0.85, 0.38 * d0)
        pos = np.empty((n, 3), dtype=np.float64)
        pos[:, 0] = pa_s[:, 0] + back_off[:, 0] + side_off[:, 0]
        pos[:, 1] = np.maximum(0.8, pa_s[:, 1] + 0.32)
        pos[:, 2] = pa_s[:, 2] + back_off[:, 1] + side_off[:, 1]
        target = pb_s + np.array([0.0, 0.12, 0.0])
    elif preset == "handheld_shake":
        pos = _polar_pos(mid_s, n_avg, d0 * 0.9, az0, h0)
    elif preset == "crash_zoom":
        pos = _polar_pos(mid_avg, n_avg, d0, az0, h0)
        z_u = _smoothstep(np.clip((u - 0.35) / 0.55, 0.0, 1.0))
        lens = lens0 + (min(160.0, lens0 * 2.4) - lens0) * z_u
        if hit_point is not None:
            target = (1.0 - z_u[:, None]) * mid_s + z_u[:, None] * hit_point[None, :]
    elif preset == "dolly_zoom":
        # Vertigo effect: maintain d / lens ratio so vertical subject height remains constant
        scale = 0.65 + 0.90 * su
        pos = _polar_pos(mid_avg, n_avg, d0 * scale, az0, h0)
        lens = np.clip(lens0 * scale, 12.0, 180.0)
    elif preset == "shot_reverse_shot":
        half_n = max(1, n // 2)
        pos = np.empty((n, 3), dtype=np.float64)
        target = np.empty((n, 3), dtype=np.float64)
        # First half: over A toward B; second half: over B toward A (both stay on allowed axis_side!)
        side_off = norm_s * max(0.65, 0.28 * d0)
        back_a = -ab_s * max(0.9, 0.42 * d0)
        back_b = ab_s * max(0.9, 0.42 * d0)
        pos[:half_n, 0] = pa_s[:half_n, 0] + back_a[:half_n, 0] + side_off[:half_n, 0]
        pos[:half_n, 1] = np.maximum(0.9, pa_s[:half_n, 1] + 0.28)
        pos[:half_n, 2] = pa_s[:half_n, 2] + back_a[:half_n, 1] + side_off[:half_n, 1]
        target[:half_n] = pb_s[:half_n] + np.array([0.0, 0.1, 0.0])

        pos[half_n:, 0] = pb_s[half_n:, 0] + back_b[half_n:, 0] + side_off[half_n:, 0]
        pos[half_n:, 1] = np.maximum(0.9, pb_s[half_n:, 1] + 0.28)
        pos[half_n:, 2] = pb_s[half_n:, 2] + back_b[half_n:, 1] + side_off[half_n:, 1]
        target[half_n:] = pa_s[half_n:] + np.array([0.0, 0.1, 0.0])
    elif preset == "dutch_angle":
        pos = _polar_pos(mid_s, n_avg, d0, az0, h0)
        roll_val = roll0 if abs(roll0) > 0.1 else 15.0
        roll = np.full((n,), roll_val, dtype=np.float64)
    elif preset == "drone_chase":
        az_chase = az0 + math.radians(22.0) * np.sin(2.0 * math.pi * u)
        h_chase = h0 + 1.4 + 0.35 * np.cos(2.0 * math.pi * u)
        pos = _polar_pos(mid_s, norm_s, d0 * 1.15, az_chase, h_chase)
        roll = roll0 + 4.5 * np.cos(2.0 * math.pi * u)
    elif preset == "spiral":
        az_sp = az0 + math.radians(55.0) * (2.0 * u - 1.0)
        d_sp = d0 * (1.25 - 0.45 * su)
        h_sp = max(0.7, 0.65 * h0) + 2.2 * su
        pos = _polar_pos(mid_s, norm_s, d_sp, az_sp, h_sp)
    elif preset == "birdseye":
        # Small horizontal offset along allowed axis side prevents lookAt gimbal singularity
        pos = _polar_pos(mid_s, norm_s, 0.35, az0, max(5.5, 1.45 * d0))
    elif preset == "wormseye":
        pos = _polar_pos(mid_avg, n_avg, max(1.8, 0.75 * d0), az0, 0.22)
        target = mid_s + np.array([0.0, 0.25, 0.0])
    elif preset == "arc_push":
        az_arc = az0 + math.radians(35.0) * (su - 0.5)
        pos = _polar_pos(mid_s, norm_s, d0 * (1.20 - 0.45 * su), az_arc, h0)
    elif preset == "arc_pull":
        az_arc = az0 - math.radians(35.0) * (su - 0.5)
        pos = _polar_pos(mid_s, norm_s, d0 * (0.75 + 0.50 * su), az_arc, h0)
    elif preset == "crane_down":
        pos = _polar_pos(mid_avg, n_avg, d0 * (1.20 - 0.25 * su), az0, (h0 + 2.4) - 1.8 * su)
    elif preset == "low_angle_static":
        pos = _polar_pos(mid_avg, n_avg, d0, az0, max(0.45, 0.45 * h0))
        target = mid_avg + np.array([0.0, 0.15, 0.0])
    elif preset == "high_angle_static":
        pos = _polar_pos(mid_avg, n_avg, d0, az0, h0 + 1.8)
        target = mid_avg.copy()
    elif preset == "pan_left":
        pos = _polar_pos(mid_avg, n_avg, d0, az0, h0)
        lat = np.array([ab_avg_vec[0], 0.0, ab_avg_vec[1]]) * 1.6
        target = mid_avg + (1.0 - 2.0 * su)[:, None] * lat[None, :]
    elif preset == "pan_right":
        pos = _polar_pos(mid_avg, n_avg, d0, az0, h0)
        lat = np.array([ab_avg_vec[0], 0.0, ab_avg_vec[1]]) * 1.6
        target = mid_avg + (2.0 * su - 1.0)[:, None] * lat[None, :]
    elif preset == "tilt_up":
        pos = _polar_pos(mid_avg, n_avg, d0, az0, h0)
        target = mid_avg.copy()
        target[:, 1] = 0.35 + 1.30 * su
    elif preset == "tilt_down":
        pos = _polar_pos(mid_avg, n_avg, d0, az0, h0)
        target = mid_avg.copy()
        target[:, 1] = 1.65 - 1.30 * su
    elif preset == "two_shot":
        dyn_d = np.maximum(d0, sep_s * 1.65 + 1.2)
        pos = _polar_pos(mid_s, norm_s, dyn_d, az0, h0)
    elif preset == "close_up_impact":
        focus = np.broadcast_to(hit_point, (n, 3)).copy() if hit_point is not None else mid_s
        pos = _polar_pos(focus, norm_s, max(1.4, 0.58 * d0), az0, max(0.85, float(focus[0, 1])))
        target = focus
        lens = np.full((n,), max(lens0, 65.0), dtype=np.float64)
    elif preset == "side_scroller":
        pos = _polar_pos(mid_s, n_avg, max(d0, 4.8), az0, max(1.2, h0))
        target = mid_s.copy()
        target[:, 1] = max(1.0, float(np.mean(mid_s[:, 1])))
    else:
        pos = _polar_pos(mid_avg, n_avg, d0, az0, h0)

    _ = sensor_h  # reserved for aspect-aware presets
    return pos, target, lens, roll


def _apply_bezier_curve(
    curve: CameraCurve,
    s: int,
    e: int,
    pos: np.ndarray,
    target: np.ndarray,
    lens: np.ndarray,
    roll: np.ndarray,
) -> None:
    frames = np.arange(s, e, dtype=np.float64)
    if curve.pos_x:
        pos[:, 0] = eval_bezier_channel(curve.pos_x, frames)
    if curve.pos_y:
        pos[:, 1] = eval_bezier_channel(curve.pos_y, frames)
    if curve.pos_z:
        pos[:, 2] = eval_bezier_channel(curve.pos_z, frames)
    if curve.target_x:
        target[:, 0] = eval_bezier_channel(curve.target_x, frames)
    if curve.target_y:
        target[:, 1] = eval_bezier_channel(curve.target_y, frames)
    if curve.target_z:
        target[:, 2] = eval_bezier_channel(curve.target_z, frames)
    if curve.lens_mm:
        lens[:] = np.clip(eval_bezier_channel(curve.lens_mm, frames), 10.0, 200.0)
    if curve.roll_deg:
        roll[:] = eval_bezier_channel(curve.roll_deg, frames)


def _is_point_occluded(
    cam_pos: np.ndarray,
    target_pt: np.ndarray,
    props: list[PropSpec],
    prop_poses: np.ndarray,
    frame: int,
    non_subject_actors: list[str],
    actor_world_pos: dict[str, np.ndarray],
) -> bool:
    if prop_poses.shape[0] > 0:
        for p_idx, prop in enumerate(props):
            if prop.display_mode == "ghost":
                continue
            if ray_intersects_obb(
                cam_pos,
                target_pt,
                prop_poses[p_idx, frame, :3],
                prop_poses[p_idx, frame, 3:7],
                np.asarray(prop.size, dtype=np.float64),
            ):
                return True
    for aid in non_subject_actors:
        wp = actor_world_pos.get(aid)
        if wp is None or frame >= wp.shape[0]:
            continue
        cap_a = wp[frame, _HIPS_IDX].astype(np.float64)
        cap_b = wp[frame, _HEAD_IDX].astype(np.float64)
        if _ray_intersects_capsule(cam_pos, target_pt, cap_a, cap_b, radius=0.22):
            return True
    return False


def solve_camera_tracks(
    project: ProjectState,
    actor_world_pos: dict[str, np.ndarray],
    prop_poses: np.ndarray,
    hit_impulses: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[QAIssue]]:
    """Solve deterministic ``(camera (T,10) float32, shot_idx (T,) uint16, issues)`` tracks.

    Columns of ``camera``: ``[px, py, pz, tx, ty, tz, fov_deg, roll_deg, shake_x, shake_y]``.
    """
    t_len = int(project.duration_frames)
    if t_len <= 0:
        return (
            np.zeros((0, 10), dtype=np.float32),
            np.zeros((0,), dtype=np.uint16),
            [],
        )

    rules = project.camera_rules
    sensor_h = float(rules.sensor_height_mm)
    axis_side = int(rules.axis_side)
    default_lens = float(rules.default_lens_mm)
    all_actor_ids = [a.id for a in project.cast] or list(actor_world_pos.keys())

    p_poses = (
        np.asarray(prop_poses, dtype=np.float32)
        if prop_poses is not None and prop_poses.size > 0
        else np.zeros((0, t_len, 7), dtype=np.float32)
    )
    imp = (
        np.asarray(hit_impulses, dtype=np.float64)
        if hit_impulses is not None and hit_impulses.shape[0] == t_len
        else np.zeros((t_len,), dtype=np.float64)
    )

    # Precompute decaying Hitstop impulse shake (deterministic from project.seed)
    rng_imp = np.random.default_rng((int(project.seed) ^ 0x5A3C9) & 0xFFFFFFFF)
    imp_shake_x = np.zeros((t_len,), dtype=np.float64)
    imp_shake_y = np.zeros((t_len,), dtype=np.float64)
    for k in np.flatnonzero(imp > 1e-5).tolist():
        amp = float(imp[k]) * 0.14
        phase_x = float(rng_imp.uniform(0.0, 2.0 * math.pi))
        phase_y = float(rng_imp.uniform(0.0, 2.0 * math.pi))
        end_k = min(t_len, k + 18)
        dt = np.arange(end_k - k, dtype=np.float64)
        env = amp * np.exp(-dt / 3.5)
        imp_shake_x[k:end_k] += env * np.cos(2.0 * math.pi * 0.42 * dt + phase_x)
        imp_shake_y[k:end_k] += env * np.sin(2.0 * math.pi * 0.37 * dt + phase_y)

    # Smooth seeded handheld noise tracks
    noise_x = _seeded_smooth_noise_1d(t_len, int(project.seed) + 101, freq=0.18)
    noise_y = _seeded_smooth_noise_1d(t_len, int(project.seed) + 211, freq=0.21)

    # Collect hit frames & world contact focus points
    hit_targets: dict[int, list[np.ndarray]] = {}
    for beat in project.beats:
        if beat.contact is None:
            continue
        hf = int(beat.contact.hit_frame)
        if not (0 <= hf < t_len):
            continue
        pts: list[np.ndarray] = []
        atk = beat.attacker or beat.actor_id
        dfn = beat.defender
        ja = VREF22_INDEX[beat.contact.bone_a]
        jb = VREF22_INDEX[beat.contact.bone_b]
        if atk and atk in actor_world_pos and dfn and dfn in actor_world_pos:
            pa_h = actor_world_pos[atk][hf, ja].astype(np.float64)
            pb_h = actor_world_pos[dfn][hf, jb].astype(np.float64)
            pts.append(0.5 * (pa_h + pb_h))
            pts.append(actor_world_pos[atk][hf, _CHEST_IDX].astype(np.float64))
            pts.append(actor_world_pos[dfn][hf, _CHEST_IDX].astype(np.float64))
        elif atk and atk in actor_world_pos:
            pts.append(actor_world_pos[atk][hf, ja].astype(np.float64))
        if pts:
            hit_targets.setdefault(hf, []).extend(pts)

    cam = np.zeros((t_len, 10), dtype=np.float64)
    shot_idx_arr = np.zeros((t_len,), dtype=np.uint16)
    covered = np.zeros((t_len,), dtype=bool)
    issues: list[QAIssue] = []

    shots = list(project.shots)
    if not shots:
        shots = [
            ShotSpec(
                id="default_shot",
                frames=(0, t_len),  # type: ignore[arg-type]
                preset="two_shot" if len(all_actor_ids) >= 2 else "static",
                subject_ids=all_actor_ids,
                lens_mm=default_lens,
            )
        ]

    # Candidate occlusion dodge offsets sorted by visual minimality
    dodge_offsets: list[tuple[float, float]] = []
    for d_elev in (0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 2.0, 2.6, 3.4):
        for d_az in (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0):
            if d_elev == 0.0 and d_az == 0.0:
                continue
            dodge_offsets.append((d_elev, d_az))
    dodge_offsets.sort(key=lambda pair: pair[0] + 0.03 * abs(pair[1]))

    def _solve_single_shot(s_idx: int, shot: ShotSpec, s: int, e: int) -> None:
        if e <= s:
            return
        subj = shot.subject_ids if shot.subject_ids else all_actor_ids
        mid, ab, normal, sep, pa, pb = _compute_subject_tracks(subj, actor_world_pos, t_len, axis_side)
        two_subjects = len([a for a in subj if a in actor_world_pos]) >= 2

        # Choose representative hit focus point inside this shot if present
        shot_hit_pt: np.ndarray | None = None
        for hf in sorted(hit_targets.keys()):
            if s <= hf < e and hit_targets[hf]:
                shot_hit_pt = hit_targets[hf][0]
                break

        pos, target, lens, roll = _eval_shot_preset(
            shot, s, e, mid, ab, normal, sep, pa, pb, axis_side, sensor_h, shot_hit_pt
        )

        # Override with explicit Cubic Bezier camera curve when enabled
        curve = project.camera_curves.get(shot.id)
        if curve is not None and shot.use_curve:
            _apply_bezier_curve(curve, s, e, pos, target, lens, roll)

        # Constraint 1: 180-degree Line-of-Action enforcement
        if rules.enforce_180_axis and not shot.cross_axis_allowed and two_subjects:
            worst_cross = 0.0
            worst_frame = -1
            min_margin = 0.25
            for i in range(e - s):
                t = s + i
                n_vec = normal[t]  # unit normal for axis_side == +1
                rel_xz = np.array([pos[i, 0] - mid[t, 0], pos[i, 2] - mid[t, 2]], dtype=np.float64)
                signed = float(np.dot(rel_xz, n_vec)) * float(axis_side)
                if signed < min_margin:
                    if signed < worst_cross:
                        worst_cross = signed
                        worst_frame = t
                    if signed < 0.0:
                        # Mirror cleanly across the line of action onto allowed side
                        mirror_shift = -2.0 * signed * float(axis_side)
                        pos[i, 0] += mirror_shift * n_vec[0]
                        pos[i, 2] += mirror_shift * n_vec[1]
                        signed = -signed
                    if signed < min_margin:
                        bump = (min_margin - signed) * float(axis_side)
                        pos[i, 0] += bump * n_vec[0]
                        pos[i, 2] += bump * n_vec[1]
            if worst_frame >= 0 and worst_cross < -1e-4:
                issues.append(
                    QAIssue(
                        code="AXIS_180_VIOLATION",
                        severity="warning",
                        frame=worst_frame,
                        actor_id=None,
                        value=round(worst_cross, 4),
                        threshold=0.0,
                        auto_fixed=True,
                        message=(
                            f"Shot {shot.id!r} crossed the 180-deg line of action at frame {worst_frame} "
                            f"(signed dist {worst_cross:.2f} m); mirrored onto axis_side={axis_side}."
                        ),
                    )
                )

        # Constraint 2: Hit-frame occlusion raycast & smooth auto-dodge
        if rules.avoid_occlusion:
            subj_set = set(subj)
            non_subj = [aid for aid in all_actor_ids if aid not in subj_set]
            for hf in sorted(hit_targets.keys()):
                if not (s <= hf < e):
                    continue
                pts = hit_targets[hf]
                if not pts:
                    continue
                li = hf - s
                c_pos = pos[li].copy()
                primary_pt = pts[0]
                primary_blocked = _is_point_occluded(
                    c_pos, primary_pt, project.stage.props, p_poses, hf, non_subj, actor_world_pos
                )
                all_clear = not primary_blocked and not any(
                    _is_point_occluded(c_pos, pt, project.stage.props, p_poses, hf, non_subj, actor_world_pos)
                    for pt in pts[1:]
                )
                if all_clear:
                    continue

                best_cand: np.ndarray | None = None
                fallback_cand: np.ndarray | None = None
                n_vec = normal[hf]
                rel_base_x = float(c_pos[0] - primary_pt[0])
                rel_base_z = float(c_pos[2] - primary_pt[2])

                for d_elev, d_az in dodge_offsets:
                    rx, rz = _rot_xz(rel_base_x, rel_base_z, math.radians(d_az))
                    cand = np.array(
                        [primary_pt[0] + rx, c_pos[1] + d_elev, primary_pt[2] + rz],
                        dtype=np.float64,
                    )
                    if rules.enforce_180_axis and not shot.cross_axis_allowed and two_subjects:
                        side_val = (
                            (cand[0] - mid[hf, 0]) * n_vec[0] + (cand[2] - mid[hf, 2]) * n_vec[1]
                        ) * float(axis_side)
                        if side_val < 0.20:
                            continue
                    if _is_point_occluded(
                        cand, primary_pt, project.stage.props, p_poses, hf, non_subj, actor_world_pos
                    ):
                        continue
                    if fallback_cand is None:
                        fallback_cand = cand
                    if not any(
                        _is_point_occluded(
                            cand, pt, project.stage.props, p_poses, hf, non_subj, actor_world_pos
                        )
                        for pt in pts[1:]
                    ):
                        best_cand = cand
                        break

                chosen = best_cand if best_cand is not None else fallback_cand
                if chosen is not None:
                    delta = chosen - c_pos
                    pad = 6
                    w_s = max(0, li - pad)
                    w_e = min(e - s, li + pad + 1)
                    for k in range(w_s, w_e):
                        dist_f = abs(k - li)
                        w = 0.5 * (1.0 + math.cos(math.pi * dist_f / float(pad + 1))) if dist_f > 0 else 1.0
                        pos[k] += w * delta
                    issues.append(
                        QAIssue(
                            code="CAMERA_OCCLUSION",
                            severity="info",
                            frame=hf,
                            actor_id=None,
                            value=round(float(np.linalg.norm(delta)), 4),
                            threshold=0.0,
                            auto_fixed=True,
                            message=(
                                f"Shot {shot.id!r} hit frame {hf} was occluded; dodged camera by "
                                f"{float(np.linalg.norm(delta)):.2f} m."
                            ),
                        )
                    )
                elif primary_blocked:
                    issues.append(
                        QAIssue(
                            code="CAMERA_OCCLUSION",
                            severity="error",
                            frame=hf,
                            actor_id=None,
                            value=1.0,
                            threshold=0.0,
                            auto_fixed=False,
                            message=(
                                f"Shot {shot.id!r} hit frame {hf} remains occluded across all candidate offsets."
                            ),
                            suggestion="Reposition obstructing prop or switch camera shot angle.",
                        )
                    )

        # Compute FOV, handheld + impulse shake
        fov = np.array([lens_to_vertical_fov_deg(float(lm), sensor_h) for lm in lens], dtype=np.float64)
        base_shake = float(shot.shake_intensity)
        if shot.preset == "handheld_shake":
            base_shake = max(base_shake, 0.35)
        sx = noise_x[s:e] * (base_shake * 0.08) + imp_shake_x[s:e]
        sy = noise_y[s:e] * (base_shake * 0.06) + imp_shake_y[s:e]

        cam[s:e, 0:3] = pos
        cam[s:e, 3:6] = target
        cam[s:e, 6] = fov
        cam[s:e, 7] = roll
        cam[s:e, 8] = sx
        cam[s:e, 9] = sy
        shot_idx_arr[s:e] = np.uint16(s_idx)
        covered[s:e] = True

        # Constraint 3: Max angular velocity warning (outside whip_pan / shot cuts / shot_reverse_shot midpoint cut)
        if shot.preset != "whip_pan" and (e - s) >= 2:
            dirs = target - pos
            d_norms = np.linalg.norm(dirs, axis=-1, keepdims=True)
            safe_d = np.where(d_norms > 1e-6, dirs / np.where(d_norms > 1e-6, d_norms, 1.0), np.array([0.0, 0.0, -1.0]))
            dots = np.clip(np.sum(safe_d[:-1] * safe_d[1:], axis=-1), -1.0, 1.0)
            ang_deg = np.rad2deg(np.arccos(dots))
            if shot.preset == "shot_reverse_shot":
                mid_cut = max(1, (e - s) // 2) - 1
                if 0 <= mid_cut < ang_deg.shape[0]:
                    ang_deg[mid_cut] = 0.0
            peak_i = int(np.argmax(ang_deg))
            peak_v = float(ang_deg[peak_i])
            max_vel = float(rules.max_angular_vel_deg_per_frame)
            if peak_v > max_vel:
                issues.append(
                    QAIssue(
                        code="CAMERA_ANGULAR_VELOCITY",
                        severity="warning",
                        frame=s + peak_i + 1,
                        actor_id=None,
                        value=round(peak_v, 3),
                        threshold=max_vel,
                        auto_fixed=False,
                        message=(
                            f"Shot {shot.id!r} view angular velocity {peak_v:.1f} deg/frame exceeds "
                            f"{max_vel:.1f} deg/frame at frame {s + peak_i + 1}."
                        ),
                        suggestion="Use a slower preset, split into a cut, or switch to whip_pan.",
                    )
                )

    for s_idx, shot in enumerate(shots):
        s = max(0, int(shot.frames.start))
        e = min(t_len, int(shot.frames.end))
        _solve_single_shot(s_idx, shot, s, e)

    # Fill any uncovered timeline gap deterministically
    if not bool(np.all(covered)):
        fallback = ShotSpec(
            id="gap_fallback",
            frames=(0, t_len),  # type: ignore[arg-type]
            preset="two_shot" if len(all_actor_ids) >= 2 else "static",
            subject_ids=all_actor_ids,
            lens_mm=default_lens,
        )
        t = 0
        while t < t_len:
            if covered[t]:
                t += 1
                continue
            gs = t
            while t < t_len and not covered[t]:
                t += 1
            _solve_single_shot(0, fallback, gs, t)

    return cam.astype(np.float32), shot_idx_arr, issues
