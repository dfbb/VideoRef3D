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


def _smooth_track_gaussian(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Zero-phase edge-padded Gaussian smoothing along axis 0 (no lag, no overshoot)."""
    a = np.asarray(arr, dtype=np.float64)
    n = a.shape[0]
    if n <= 2 or sigma <= 0.0:
        return a.copy()
    radius = min(n - 1, max(1, round(3.0 * float(sigma))))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / float(sigma)) ** 2)
    kernel /= float(np.sum(kernel))
    if a.ndim == 1:
        padded = np.pad(a, (radius, radius), mode="edge")
        return np.convolve(padded, kernel, mode="valid")
    out = np.empty_like(a)
    for col in range(a.shape[1]):
        padded = np.pad(a[:, col], (radius, radius), mode="edge")
        out[:, col] = np.convolve(padded, kernel, mode="valid")
    return out


def _compute_shot_anchor_vec(vecs: np.ndarray, sep_s: np.ndarray, fallback: tuple[float, float]) -> np.ndarray:
    """Compute a single stable unit XZ vector for a shot, immune to close-clinch spinning."""
    n = vecs.shape[0]
    if n == 0:
        return np.array(fallback, dtype=np.float64)
    good = np.flatnonzero(sep_s >= 0.45)
    idxs = good if good.size > 0 else np.arange(n, dtype=np.int64)
    v0 = vecs[int(idxs[0])].astype(np.float64)
    v0_len = float(np.linalg.norm(v0))
    if v0_len < 1e-6:
        v0 = np.array(fallback, dtype=np.float64)
    else:
        v0 = v0 / v0_len
    # Average only vectors in the same hemisphere as v0 so mid-shot swaps never cancel to zero
    sub = vecs[idxs].astype(np.float64)
    dots = sub @ v0
    aligned = sub[dots >= 0.0]
    mean_v = np.mean(aligned, axis=0) if aligned.shape[0] > 0 else v0
    m_len = float(np.linalg.norm(mean_v))
    return (mean_v / m_len) if m_len > 1e-6 else v0


def _smooth_unit_vec_2d(
    vecs: np.ndarray,
    sep_s: np.ndarray,
    max_deg_per_frame: float = 1.2,
    fallback: tuple[float, float] = (1.0, 0.0),
) -> np.ndarray:
    """Rate-limited and smoothed 2D unit direction track (prevents OTS centrifuge spin)."""
    n = vecs.shape[0]
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)
    anchor = _compute_shot_anchor_vec(vecs, sep_s, fallback)
    good = np.flatnonzero(sep_s >= 0.55)
    cur = vecs[int(good[0])].astype(np.float64) if good.size > 0 else anchor.copy()
    c_len = float(np.linalg.norm(cur))
    cur = (cur / c_len) if c_len > 1e-6 else anchor.copy()

    max_rad = math.radians(max(0.1, float(max_deg_per_frame)))
    out = np.empty((n, 2), dtype=np.float64)
    for i in range(n):
        if float(sep_s[i]) >= 0.65:
            tgt = vecs[i].astype(np.float64)
            t_len = float(np.linalg.norm(tgt))
            if t_len > 1e-6:
                tgt = tgt / t_len
                cur_a = math.atan2(cur[1], cur[0])
                tgt_a = math.atan2(tgt[1], tgt[0])
                diff = (tgt_a - cur_a + math.pi) % (2.0 * math.pi) - math.pi
                step = float(np.clip(diff, -max_rad, max_rad))
                nxt_a = cur_a + step
                cur = np.array([math.cos(nxt_a), math.sin(nxt_a)], dtype=np.float64)
        out[i] = cur
    sm = _smooth_track_gaussian(out, sigma=3.0)
    norms = np.linalg.norm(sm, axis=-1, keepdims=True)
    return np.where(norms > 1e-6, sm / np.where(norms > 1e-6, norms, 1.0), anchor[None, :])


def _compute_subject_tracks(
    subject_ids: list[str],
    actor_world_pos: dict[str, np.ndarray],
    num_frames: int,
    axis_side: int,
    canonical_order: dict[str, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Compute per-frame subject centroid, shot AB vector, canonical 180-deg normal, and separation."""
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
        # Keep the 180-degree line-of-action normal anchored to canonical cast ordering so
        # reversing shot.subject_ids (e.g. [B, A] vs [A, B]) never flips sides across cuts.
        axis_sign = 1.0
        if canonical_order is not None:
            r0 = canonical_order.get(valid[0], 10**9)
            r1 = canonical_order.get(valid[1], 10**9)
            if r0 > r1:
                axis_sign = -1.0
        axis_ab = ab * axis_sign
        # For canonical A=(-1,0), B=(+1,0): axis_ab=(1,0) => normal = (-z, x) = (0, +1) (+Z side)
        normal = np.stack((-axis_ab[:, 1], axis_ab[:, 0]), axis=-1)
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
    *,
    az_override_deg: float | None = None,
    clamp_az_180: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate one of the 32 ``CAMERA_PRESETS`` returning ``(pos, target, lens_mm, roll_deg)``."""
    n = e - s
    u = np.linspace(0.0, 1.0, n, dtype=np.float64) if n > 1 else np.zeros((1,), dtype=np.float64)
    su = _smoothstep(u)
    dur_scale = min(1.0, max(0.35, float(n) / 48.0))

    mid_s = mid[s:e]
    ab_s = ab[s:e]
    norm_s = normal[s:e] * float(axis_side)
    sep_s = sep[s:e]
    pa_s = pa[s:e] if pa is not None else mid_s
    pb_s = pb[s:e] if pb is not None else mid_s

    # Zero-phase smoothed subject tracks remove raw chest jitter & beat-transition kinks
    mid_sm = _smooth_track_gaussian(mid_s, sigma=4.5)
    pa_sm = _smooth_track_gaussian(pa_s, sigma=4.5)
    pb_sm = _smooth_track_gaussian(pb_s, sigma=4.5)
    sep_sm = _smooth_track_gaussian(sep_s, sigma=6.0)

    d0 = float(shot.distance_m)
    h0 = float(shot.height_m)
    az_deg_eff = float(az_override_deg) if az_override_deg is not None else float(shot.azimuth_deg)
    az0 = math.radians(az_deg_eff)
    lens0 = float(shot.lens_mm)
    roll0 = float(shot.roll_deg)
    preset = shot.preset

    # Shot-level framing guard for 2-subject shots: ensure both subjects fit comfortably
    # inside the 16:9 frame instead of staring at empty space between widely separated actors.
    if (
        pa is not None
        and pb is not None
        and preset not in ("over_the_shoulder", "shot_reverse_shot", "whip_pan", "close_up_impact", "birdseye")
    ):
        sep_p80 = float(np.percentile(sep_sm, 80))
        v_span_p80 = float(np.percentile(np.abs(pa_sm[:, 1] - pb_sm[:, 1]), 80))
        fov_v0 = math.radians(lens_to_vertical_fov_deg(lens0, sensor_h))
        tan_vfov = max(0.10, math.tan(0.5 * fov_v0))
        tan_hfov = max(0.14, (16.0 / 9.0) * tan_vfov)
        req_d_h = (0.5 * sep_p80 + 0.65) / (0.76 * tan_hfov)
        req_d_v = (0.5 * v_span_p80 + 0.90) / (0.76 * tan_vfov)
        req_d = max(req_d_h, req_d_v)
        if req_d > d0:
            if req_d <= 12.0:
                d0 = req_d
            else:
                d0 = max(d0, 12.0)
                # Gently widen extreme telephoto lens on wide-apart 2-shots so actors stay in frame
                need_tan_v = max((0.5 * sep_p80 + 0.65) / (0.76 * d0 * (16.0 / 9.0)), (0.5 * v_span_p80 + 0.90) / (0.76 * d0))
                max_lens = float(sensor_h) / (2.0 * max(need_tan_v, 1e-4))
                lens0 = float(np.clip(min(lens0, max_lens), 18.0, lens0))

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

    def _bounded_sweep(center_rad: float, half_span_rad: float, prog: np.ndarray) -> np.ndarray:
        """Return smooth azimuth sweep staying cleanly inside the allowed 180-deg hemisphere."""
        if clamp_az_180:
            max_az = math.radians(76.0)
            eff_half = min(abs(half_span_rad), max_az)
            signed_half = math.copysign(eff_half, half_span_rad)
            c = float(np.clip(center_rad, -(max_az - eff_half), max_az - eff_half))
            return c + signed_half * (2.0 * prog - 1.0)
        return center_rad + half_span_rad * (2.0 * prog - 1.0)

    # Shot-anchored stable frame (immune to per-frame close-clinch normal spinning)
    mid_avg = np.broadcast_to(np.mean(mid_sm, axis=0), (n, 3)).copy()
    n_anchor_vec = _compute_shot_anchor_vec(norm_s, sep_s, (0.0, float(axis_side)))
    n_anchor = np.broadcast_to(n_anchor_vec, (n, 2)).copy()
    ab_anchor_vec = _compute_shot_anchor_vec(ab_s, sep_s, (1.0, 0.0))

    target = mid_sm.copy()
    lens = np.full((n,), lens0, dtype=np.float64)
    roll = np.full((n,), roll0, dtype=np.float64)

    dolly_travel = min(d0 * 0.45, 3.2) * dur_scale

    if preset == "static":
        pos = _polar_pos(mid_avg, n_anchor, d0, az0, h0)
        target = mid_avg.copy()
    elif preset == "dolly_in":
        pos = _polar_pos(mid_avg, n_anchor, np.maximum(0.8, d0 + 0.5 * dolly_travel - dolly_travel * su), az0, h0)
    elif preset == "dolly_out":
        pos = _polar_pos(mid_avg, n_anchor, np.maximum(0.8, d0 - 0.35 * dolly_travel + dolly_travel * su), az0, h0)
    elif preset == "low_angle_dolly_in":
        pos = _polar_pos(
            mid_avg,
            n_anchor,
            np.maximum(0.8, d0 + 0.5 * dolly_travel - dolly_travel * su),
            az0,
            max(0.42, 0.48 * h0),
        )
        target = mid_sm + np.array([0.0, 0.12, 0.0])
    elif preset == "truck_follow":
        pos = _polar_pos(mid_sm, n_anchor, d0, az0, h0)
    elif preset == "tracking_spring":
        # Critically damped spring lag (zeta >= 1.0 -> zero overshoot/bounce)
        sm = np.empty_like(mid_sm)
        cur = mid_sm[0].copy()
        vel = np.zeros(3, dtype=np.float64)
        stiff = 0.08
        damp = 0.58
        for i in range(n):
            acc = stiff * (mid_sm[i] - cur) - damp * vel
            vel += acc
            cur = cur + vel
            sm[i] = cur
        pos = _polar_pos(sm, n_anchor, d0, az0, h0)
        target = sm
    elif preset == "orbit":
        az_orb = _bounded_sweep(az0, math.radians(28.0) * dur_scale, su)
        pos = _polar_pos(mid_sm, n_anchor, d0, az_orb, h0)
    elif preset == "fast_orbit":
        az_orb = _bounded_sweep(az0, math.radians(48.0) * dur_scale, su)
        pos = _polar_pos(mid_sm, n_anchor, d0, az_orb, h0)
    elif preset == "crane_up":
        pos = _polar_pos(
            mid_avg,
            n_anchor,
            d0 + min(0.25 * d0, 1.5) * dur_scale * su,
            az0,
            max(0.75, 0.7 * h0) + 2.2 * dur_scale * su,
        )
    elif preset == "whip_pan":
        pos = _polar_pos(mid_avg, n_anchor, d0, az0, h0)
        # Fast S-curve whip from actor A to actor B
        whip = _smoothstep(np.clip((u - 0.30) / 0.25, 0.0, 1.0))
        target = (1.0 - whip[:, None]) * pa_sm + whip[:, None] * pb_sm
        if np.allclose(pa_sm, pb_sm):
            lateral = np.array([ab_anchor_vec[0], 0.0, ab_anchor_vec[1]]) * 2.2
            target = mid_avg + (whip[:, None] * 2.0 - 1.0) * lateral[None, :]
    elif preset == "over_the_shoulder":
        # Behind actor A's shoulder on the allowed canonical 180-deg side looking toward actor B
        ab_ots = _smooth_unit_vec_2d(ab_s, sep_s, max_deg_per_frame=1.2)
        side_off = n_anchor * max(0.65, 0.24 * d0)
        back_off = -ab_ots * max(0.85, 0.38 * d0)
        pos = np.empty((n, 3), dtype=np.float64)
        pos[:, 0] = pa_sm[:, 0] + back_off[:, 0] + side_off[:, 0]
        pos[:, 1] = np.maximum(0.8, pa_sm[:, 1] + 0.32)
        pos[:, 2] = pa_sm[:, 2] + back_off[:, 1] + side_off[:, 1]
        target = pb_sm + np.array([0.0, 0.12, 0.0])
        # Keep camera cleanly on the allowed +n_anchor side of target so the target actor
        # can never walk through the lens (prevents close-range angular whip spikes).
        min_side_clear = max(1.0, 0.45 * d0)
        rel_ots = pos[:, [0, 2]] - target[:, [0, 2]]
        side_ots = rel_ots[:, 0] * n_anchor[:, 0] + rel_ots[:, 1] * n_anchor[:, 1]
        if float(np.min(side_ots)) < min_side_clear:
            push = np.maximum(0.0, min_side_clear - side_ots)
            push_sm = _smooth_track_gaussian(push, sigma=5.0)
            push_eff = np.maximum(push, push_sm)
            pos[:, 0] += push_eff * n_anchor[:, 0]
            pos[:, 2] += push_eff * n_anchor[:, 1]
    elif preset == "handheld_shake":
        pos = _polar_pos(mid_sm, n_anchor, d0 * 0.9, az0, h0)
    elif preset == "crash_zoom":
        pos = _polar_pos(mid_avg, n_anchor, d0, az0, h0)
        z_u = _smoothstep(np.clip((u - 0.35) / 0.55, 0.0, 1.0))
        max_zoom_lens = min(160.0, lens0 * 2.4)
        if pa is not None and pb is not None:
            end_sep = float(sep_sm[-1])
            need_tan_v = (0.5 * end_sep + 0.65) / (0.80 * max(d0, 1.0) * (16.0 / 9.0))
            fit_lens = float(sensor_h) / (2.0 * max(need_tan_v, 1e-4))
            max_zoom_lens = max(lens0, min(max_zoom_lens, fit_lens))
        lens = lens0 + (max_zoom_lens - lens0) * z_u
        if hit_point is not None:
            target = (1.0 - z_u[:, None]) * mid_sm + z_u[:, None] * hit_point[None, :]
    elif preset == "dolly_zoom":
        # Vertigo effect: maintain d / lens ratio so vertical subject height remains constant
        scale = 0.72 + (0.72 * dur_scale) * su
        pos = _polar_pos(mid_avg, n_anchor, d0 * scale, az0, h0)
        lens = np.clip(lens0 * scale, 12.0, 180.0)
    elif preset == "shot_reverse_shot":
        half_n = max(1, n // 2)
        pos = np.empty((n, 3), dtype=np.float64)
        target = np.empty((n, 3), dtype=np.float64)
        # First half: over A toward B; second half: over B toward A (both stay on canonical axis_side!)
        ab_ots = _smooth_unit_vec_2d(ab_s, sep_s, max_deg_per_frame=1.2)
        side_off = n_anchor * max(0.65, 0.28 * d0)
        back_a = -ab_ots * max(0.9, 0.42 * d0)
        back_b = ab_ots * max(0.9, 0.42 * d0)
        pos[:half_n, 0] = pa_sm[:half_n, 0] + back_a[:half_n, 0] + side_off[:half_n, 0]
        pos[:half_n, 1] = np.maximum(0.9, pa_sm[:half_n, 1] + 0.28)
        pos[:half_n, 2] = pa_sm[:half_n, 2] + back_a[:half_n, 1] + side_off[:half_n, 1]
        target[:half_n] = pb_sm[:half_n] + np.array([0.0, 0.1, 0.0])

        pos[half_n:, 0] = pb_sm[half_n:, 0] + back_b[half_n:, 0] + side_off[half_n:, 0]
        pos[half_n:, 1] = np.maximum(0.9, pb_sm[half_n:, 1] + 0.28)
        pos[half_n:, 2] = pb_sm[half_n:, 2] + back_b[half_n:, 1] + side_off[half_n:, 1]
        target[half_n:] = pa_sm[half_n:] + np.array([0.0, 0.1, 0.0])
    elif preset == "dutch_angle":
        pos = _polar_pos(mid_sm, n_anchor, d0, az0, h0)
        roll_val = roll0 if abs(roll0) > 0.1 else 15.0
        roll = np.full((n,), roll_val, dtype=np.float64)
    elif preset == "drone_chase":
        az_chase = _bounded_sweep(az0, math.radians(18.0) * dur_scale, su)
        h_chase = h0 + 1.2 + 0.30 * np.sin(math.pi * su)
        pos = _polar_pos(mid_sm, n_anchor, d0 * 1.12, az_chase, h_chase)
        roll = roll0 + 3.5 * np.sin(math.pi * su)
    elif preset == "spiral":
        az_sp = _bounded_sweep(az0, math.radians(42.0) * dur_scale, su)
        d_sp = np.maximum(1.2, d0 + 0.35 * dolly_travel - 0.85 * dolly_travel * su)
        h_sp = max(0.7, 0.65 * h0) + 1.8 * dur_scale * su
        pos = _polar_pos(mid_sm, n_anchor, d_sp, az_sp, h_sp)
    elif preset == "birdseye":
        # Small horizontal offset along allowed axis side prevents lookAt gimbal singularity
        pos = _polar_pos(mid_sm, n_anchor, 0.45, az0, max(5.5, 1.45 * d0))
    elif preset == "wormseye":
        pos = _polar_pos(mid_avg, n_anchor, max(1.8, 0.75 * d0), az0, 0.22)
        target = mid_sm + np.array([0.0, 0.25, 0.0])
    elif preset == "arc_push":
        az_arc = _bounded_sweep(az0, math.radians(18.0) * dur_scale, su)
        pos = _polar_pos(mid_sm, n_anchor, np.maximum(1.0, d0 + 0.4 * dolly_travel - dolly_travel * su), az_arc, h0)
    elif preset == "arc_pull":
        az_arc = _bounded_sweep(az0, -math.radians(18.0) * dur_scale, su)
        pos = _polar_pos(mid_sm, n_anchor, np.maximum(1.0, d0 - 0.4 * dolly_travel + dolly_travel * su), az_arc, h0)
    elif preset == "crane_down":
        pos = _polar_pos(
            mid_avg,
            n_anchor,
            np.maximum(1.0, d0 + min(0.20 * d0, 1.2) * dur_scale * (1.0 - su)),
            az0,
            np.maximum(0.5, (h0 + 1.8 * dur_scale) - 1.5 * dur_scale * su),
        )
    elif preset == "low_angle_static":
        pos = _polar_pos(mid_avg, n_anchor, d0, az0, max(0.45, 0.45 * h0))
        target = mid_avg + np.array([0.0, 0.15, 0.0])
    elif preset == "high_angle_static":
        pos = _polar_pos(mid_avg, n_anchor, d0, az0, h0 + 1.8)
        target = mid_avg.copy()
    elif preset == "pan_left":
        pos = _polar_pos(mid_avg, n_anchor, d0, az0, h0)
        lat = np.array([ab_anchor_vec[0], 0.0, ab_anchor_vec[1]]) * 1.6
        target = mid_avg + (1.0 - 2.0 * su)[:, None] * lat[None, :]
    elif preset == "pan_right":
        pos = _polar_pos(mid_avg, n_anchor, d0, az0, h0)
        lat = np.array([ab_anchor_vec[0], 0.0, ab_anchor_vec[1]]) * 1.6
        target = mid_avg + (2.0 * su - 1.0)[:, None] * lat[None, :]
    elif preset == "tilt_up":
        pos = _polar_pos(mid_avg, n_anchor, d0, az0, h0)
        target = mid_avg.copy()
        target[:, 1] = 0.35 + 1.30 * su
    elif preset == "tilt_down":
        pos = _polar_pos(mid_avg, n_anchor, d0, az0, h0)
        target = mid_avg.copy()
        target[:, 1] = 1.65 - 1.30 * su
    elif preset == "two_shot":
        dyn_d = np.maximum(d0, sep_sm * 1.65 + 1.2)
        pos = _polar_pos(mid_sm, n_anchor, dyn_d, az0, h0)
    elif preset == "close_up_impact":
        focus = np.broadcast_to(hit_point, (n, 3)).copy() if hit_point is not None else mid_sm
        pos = _polar_pos(focus, n_anchor, max(1.4, 0.58 * d0), az0, max(0.85, float(focus[0, 1])))
        target = focus
        lens = np.full((n,), max(lens0, 65.0), dtype=np.float64)
    elif preset == "side_scroller":
        pos = _polar_pos(mid_sm, n_anchor, max(d0, 4.8), az0, max(1.2, h0))
        target = mid_sm.copy()
        target[:, 1] = max(1.0, float(np.mean(mid_sm[:, 1])))
    else:
        pos = _polar_pos(mid_avg, n_anchor, d0, az0, h0)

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

    # Precompute decaying Hitstop impulse shake (sub-Nyquist cinema impact punch, dimensionless)
    rng_imp = np.random.default_rng((int(project.seed) ^ 0x5A3C9) & 0xFFFFFFFF)
    imp_shake_x = np.zeros((t_len,), dtype=np.float64)
    imp_shake_y = np.zeros((t_len,), dtype=np.float64)
    for k in np.flatnonzero(imp > 1e-5).tolist():
        amp = min(float(imp[k]), 1.5)
        phase_x = float(rng_imp.uniform(0.0, 2.0 * math.pi))
        phase_y = float(rng_imp.uniform(0.0, 2.0 * math.pi))
        end_k = min(t_len, k + 14)
        dt = np.arange(end_k - k, dtype=np.float64)
        env = amp * np.exp(-dt / 3.0)
        imp_shake_x[k:end_k] += env * np.cos(2.0 * math.pi * 0.15 * dt + phase_x)
        imp_shake_y[k:end_k] += env * np.sin(2.0 * math.pi * 0.13 * dt + phase_y)
    imp_shake_x = np.clip(imp_shake_x, -1.6, 1.6)
    imp_shake_y = np.clip(imp_shake_y, -1.6, 1.6)

    # Smooth seeded handheld noise tracks (strictly sub-Nyquist across all 3 octaves: max ~0.19 cyc/f)
    noise_x = _seeded_smooth_noise_1d(t_len, int(project.seed) + 101, freq=0.042)
    noise_y = _seeded_smooth_noise_1d(t_len, int(project.seed) + 211, freq=0.048)

    canonical_order = {aid: idx for idx, aid in enumerate(all_actor_ids)}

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
        n_shot = e - s
        subj = shot.subject_ids if shot.subject_ids else all_actor_ids
        mid, ab, normal, sep, pa, pb = _compute_subject_tracks(
            subj, actor_world_pos, t_len, axis_side, canonical_order=canonical_order
        )
        two_subjects = len([a for a in subj if a in actor_world_pos]) >= 2
        curve = project.camera_curves.get(shot.id)
        use_explicit_curve = curve is not None and bool(shot.use_curve)
        enforce_180 = bool(rules.enforce_180_axis and not shot.cross_axis_allowed and two_subjects)

        # Shot-stable canonical normal (+1 side) and smoothed subject track for 180-deg & dodge checks
        n_anchor_pos1 = _compute_shot_anchor_vec(normal[s:e], sep[s:e], (0.0, 1.0))
        mid_sm = _smooth_track_gaussian(mid[s:e], sigma=4.5)

        # Choose representative hit focus point inside this shot if present
        shot_hit_pt: np.ndarray | None = None
        for hf in sorted(hit_targets.keys()):
            if s <= hf < e and hit_targets[hf]:
                shot_hit_pt = hit_targets[hf][0]
                break

        # Pre-fold / clamp azimuth for preset shots when 180-degree rule is active so shots
        # never ride the axis edge or trigger discontinuous mid-shot mirror teleports.
        az_override: float | None = None
        pre_folded_axis = False
        pre_fold_signed_est = 0.0
        if enforce_180 and not use_explicit_curve:
            raw_az = ((float(shot.azimuth_deg) + 180.0) % 360.0) - 180.0
            if abs(raw_az) > 90.0:
                pre_folded_axis = True
                pre_fold_signed_est = float(shot.distance_m) * math.cos(math.radians(raw_az))
                folded = math.copysign(180.0 - abs(raw_az), raw_az)
                az_override = float(np.clip(folded, -72.0, 72.0))
            elif abs(raw_az) > 72.0:
                az_override = math.copysign(72.0, raw_az)

        pos, target, lens, roll = _eval_shot_preset(
            shot,
            s,
            e,
            mid,
            ab,
            normal,
            sep,
            pa,
            pb,
            axis_side,
            sensor_h,
            shot_hit_pt,
            az_override_deg=az_override,
            clamp_az_180=(enforce_180 and not use_explicit_curve),
        )

        # Override with explicit Cubic Bezier camera curve when enabled
        if use_explicit_curve and curve is not None:
            _apply_bezier_curve(curve, s, e, pos, target, lens, roll)

        # Constraint 1: Shot-stable 180-degree Line-of-Action enforcement (NO per-frame teleporting!)
        if enforce_180:
            min_margin = 0.25
            rel_x = pos[:, 0] - mid_sm[:, 0]
            rel_z = pos[:, 2] - mid_sm[:, 2]
            signed = (rel_x * n_anchor_pos1[0] + rel_z * n_anchor_pos1[1]) * float(axis_side)
            worst_idx = int(np.argmin(signed))
            worst_cross = float(signed[worst_idx])
            worst_frame = s + worst_idx
            emitted_axis = False

            if float(np.mean(signed)) < 0.0:
                # Entire shot (e.g. Bezier curve) authored on wrong side: mirror whole shot uniformly
                mirror_shift = (-2.0 * signed) * float(axis_side)
                pos[:, 0] += mirror_shift * n_anchor_pos1[0]
                pos[:, 2] += mirror_shift * n_anchor_pos1[1]
                signed = -signed
                emitted_axis = True

            if float(np.min(signed)) < min_margin:
                # Smoothly push onto allowed margin without discontinuous sign-flip mirroring
                deficit = np.maximum(0.0, min_margin - signed)
                push_raw = _smooth_track_gaussian(deficit, sigma=2.5)
                push = np.maximum(deficit, push_raw) * float(axis_side)
                pos[:, 0] += push * n_anchor_pos1[0]
                pos[:, 2] += push * n_anchor_pos1[1]
                if worst_cross < -1e-4:
                    emitted_axis = True

            if pre_folded_axis or emitted_axis:
                report_val = pre_fold_signed_est if pre_folded_axis and not emitted_axis else worst_cross
                report_frame = s if pre_folded_axis and not emitted_axis else worst_frame
                issues.append(
                    QAIssue(
                        code="AXIS_180_VIOLATION",
                        severity="warning",
                        frame=report_frame,
                        actor_id=None,
                        value=round(report_val, 4),
                        threshold=0.0,
                        auto_fixed=True,
                        message=(
                            f"Shot {shot.id!r} crossed the 180-deg line of action at frame {report_frame} "
                            f"(signed dist {report_val:.2f} m); mirrored onto axis_side={axis_side}."
                        ),
                    )
                )

        # Constraint 2: Hit-frame & shot occlusion raycast with smooth shot-wide dodge (no 6f bounce!)
        shot_hit_frames = [hf for hf in sorted(hit_targets.keys()) if s <= hf < e and hit_targets[hf]]
        if rules.avoid_occlusion:
            subj_set = set(subj)
            non_subj = [aid for aid in all_actor_ids if aid not in subj_set]
            applied_shot_wide = False

            for hf in shot_hit_frames:
                pts = hit_targets[hf]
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
                rel_base_x = float(c_pos[0] - primary_pt[0])
                rel_base_z = float(c_pos[2] - primary_pt[2])

                for d_elev, d_az in dodge_offsets:
                    rx, rz = _rot_xz(rel_base_x, rel_base_z, math.radians(d_az))
                    cand = np.array(
                        [primary_pt[0] + rx, c_pos[1] + d_elev, primary_pt[2] + rz],
                        dtype=np.float64,
                    )
                    if enforce_180:
                        side_val = (
                            (cand[0] - mid_sm[li, 0]) * n_anchor_pos1[0]
                            + (cand[2] - mid_sm[li, 2]) * n_anchor_pos1[1]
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
                    if not use_explicit_curve and not applied_shot_wide:
                        # Shift the entire preset shot cleanly so static/dolly cameras never bounce
                        cand_pos = pos + delta[None, :]
                        cand_pos[:, 1] = np.maximum(0.15, cand_pos[:, 1])
                        can_shift_whole = True
                        if enforce_180:
                            s_vals = (
                                (cand_pos[:, 0] - mid_sm[:, 0]) * n_anchor_pos1[0]
                                + (cand_pos[:, 2] - mid_sm[:, 2]) * n_anchor_pos1[1]
                            ) * float(axis_side)
                            if float(np.min(s_vals)) < 0.15:
                                can_shift_whole = False
                        if can_shift_whole:
                            pos = cand_pos
                            applied_shot_wide = True
                        else:
                            pad = max(16, min(30, n_shot // 2))
                            w_s = max(0, li - pad)
                            w_e = min(n_shot, li + pad + 1)
                            for k in range(w_s, w_e):
                                dist_f = abs(k - li)
                                w = 0.5 * (1.0 + math.cos(math.pi * dist_f / float(pad + 1))) if dist_f > 0 else 1.0
                                pos[k] += w * delta
                    else:
                        pad = (
                            min(16, max(6, n_shot // 3))
                            if use_explicit_curve
                            else max(18, min(30, n_shot // 2))
                        )
                        w_s = max(0, li - pad)
                        w_e = min(n_shot, li + pad + 1)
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

            # Secondary shot-wide prop-wall dodge for non-curve preset shots (prevents blue wall blocking foreground)
            if not use_explicit_curve and not applied_shot_wide and project.stage.props and n_shot >= 4:
                sample_lis = [n_shot // 4, n_shot // 2, (3 * n_shot) // 4]
                blocked_samples = [
                    li
                    for li in sample_lis
                    if _is_point_occluded(pos[li], mid_sm[li], project.stage.props, p_poses, s + li, [], actor_world_pos)
                ]
                if len(blocked_samples) >= 2:
                    ref_li = blocked_samples[0]
                    c_ref = pos[ref_li].copy()
                    t_ref = mid_sm[ref_li]
                    rx0 = float(c_ref[0] - t_ref[0])
                    rz0 = float(c_ref[2] - t_ref[2])
                    for d_elev, d_az in dodge_offsets:
                        rx, rz = _rot_xz(rx0, rz0, math.radians(d_az))
                        cand = np.array([t_ref[0] + rx, c_ref[1] + d_elev, t_ref[2] + rz], dtype=np.float64)
                        delta = cand - c_ref
                        if float(np.linalg.norm(delta)) > 2.6:
                            continue
                        cand_pos = pos + delta[None, :]
                        cand_pos[:, 1] = np.maximum(0.15, cand_pos[:, 1])
                        if enforce_180:
                            s_vals = (
                                (cand_pos[:, 0] - mid_sm[:, 0]) * n_anchor_pos1[0]
                                + (cand_pos[:, 2] - mid_sm[:, 2]) * n_anchor_pos1[1]
                            ) * float(axis_side)
                            if float(np.min(s_vals)) < 0.20:
                                continue
                        if any(
                            _is_point_occluded(
                                cand_pos[li], mid_sm[li], project.stage.props, p_poses, s + li, [], actor_world_pos
                            )
                            for li in sample_lis
                        ):
                            continue
                        if any(
                            _is_point_occluded(
                                cand_pos[hf - s], hit_targets[hf][0], project.stage.props, p_poses, hf, non_subj, actor_world_pos
                            )
                            for hf in shot_hit_frames
                        ):
                            continue
                        pos = cand_pos
                        break

        # Post-solve cinema smoothness guard for preset shots (never alters explicit Bezier curves or whip_pan)
        if not use_explicit_curve and shot.preset not in ("whip_pan", "shot_reverse_shot") and n_shot >= 4:
            for smooth_sigma in (4.0, 7.0):
                dirs_chk = target - pos
                dn = np.linalg.norm(dirs_chk, axis=-1, keepdims=True)
                sd = np.where(dn > 1e-6, dirs_chk / np.where(dn > 1e-6, dn, 1.0), np.array([0.0, 0.0, -1.0]))
                ang_chk = np.rad2deg(np.arccos(np.clip(np.sum(sd[:-1] * sd[1:], axis=-1), -1.0, 1.0)))
                dp_chk = np.linalg.norm(np.diff(pos, axis=0), axis=-1)
                if float(ang_chk.max()) <= 4.5 and float(dp_chk.max()) <= 0.32:
                    break
                cand_pos = _smooth_track_gaussian(pos, sigma=smooth_sigma)
                cand_tgt = _smooth_track_gaussian(target, sigma=smooth_sigma)
                cand_pos[:, 1] = np.maximum(0.15, cand_pos[:, 1])
                if enforce_180:
                    s_vals = (
                        (cand_pos[:, 0] - mid_sm[:, 0]) * n_anchor_pos1[0]
                        + (cand_pos[:, 2] - mid_sm[:, 2]) * n_anchor_pos1[1]
                    ) * float(axis_side)
                    if float(np.min(s_vals)) < 0.20:
                        deficit = np.maximum(0.0, 0.25 - s_vals) * float(axis_side)
                        cand_pos[:, 0] += deficit * n_anchor_pos1[0]
                        cand_pos[:, 2] += deficit * n_anchor_pos1[1]
                # Keep hit frames unoccluded if occlusion avoidance is enabled
                if rules.avoid_occlusion and shot_hit_frames:
                    subj_set = set(subj)
                    non_subj = [aid for aid in all_actor_ids if aid not in subj_set]
                    hit_newly_blocked = any(
                        _is_point_occluded(
                            cand_pos[hf - s], hit_targets[hf][0], project.stage.props, p_poses, hf, non_subj, actor_world_pos
                        )
                        and not _is_point_occluded(
                            pos[hf - s], hit_targets[hf][0], project.stage.props, p_poses, hf, non_subj, actor_world_pos
                        )
                        for hf in shot_hit_frames
                    )
                    if hit_newly_blocked:
                        target = cand_tgt
                        break
                pos = cand_pos
                target = cand_tgt

        # Compute FOV and distance/FOV-scaled cinema handheld + impact shake (never Nyquist strobe)
        fov = np.array([lens_to_vertical_fov_deg(float(lm), sensor_h) for lm in lens], dtype=np.float64)
        base_shake = float(shot.shake_intensity)
        if shot.preset == "handheld_shake":
            base_shake = max(base_shake, 0.35)
        cam_dist = np.maximum(1.0, np.linalg.norm(target - pos, axis=-1))
        half_h = cam_dist * np.tan(0.5 * np.radians(fov))
        hh_amp = min(max(0.0, base_shake), 1.5) * 0.018 * half_h
        imp_amp = 0.045 * half_h
        sx = noise_x[s:e] * hh_amp + imp_shake_x[s:e] * imp_amp
        sy = noise_y[s:e] * (hh_amp * 0.78) + imp_shake_y[s:e] * imp_amp
        max_shk = 0.075 * half_h
        sx = np.clip(sx, -max_shk, max_shk)
        sy = np.clip(sy, -max_shk, max_shk)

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
