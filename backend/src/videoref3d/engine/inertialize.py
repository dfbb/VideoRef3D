"""Pure-NumPy David Bollo (GDC 2018) quintic inertialization and quaternion hemisphere continuity."""

from __future__ import annotations

import numpy as np

from videoref3d.motions.quat import q_conj, q_from_axis_angle, q_mul, q_normalize

_EPS: float = 1e-12


def _out_dtype(*arrays: np.ndarray) -> np.dtype:
    """Choose float32 or float64 output dtype (matching ``videoref3d.motions.quat``)."""
    dt = np.result_type(*(np.asarray(a).dtype for a in arrays), np.float32)
    return np.dtype(np.float64 if dt == np.float64 else np.float32)


def quat_to_axis_angle(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert xyzw unit quaternion(s) ``(..., 4)`` to shortest-arc ``(axis (..., 3), angle (...))``.

    Canonicalizes to ``w >= 0`` so ``angle`` lies strictly in ``[0, pi]`` and returns a safe
    unit fallback axis ``(1, 0, 0)`` when ``angle`` is near zero.
    """
    arr = np.asarray(q)
    out_dt = _out_dtype(arr)
    q64 = q_normalize(arr.astype(np.float64, copy=False))
    neg = q64[..., 3:4] < 0.0
    q64 = np.where(neg, -q64, q64)

    xyz = q64[..., :3]
    w = np.clip(q64[..., 3], 0.0, 1.0)
    sin_half = np.linalg.norm(xyz, axis=-1)
    angle = 2.0 * np.arctan2(sin_half, w)

    safe = sin_half >= _EPS
    denom = np.where(safe, sin_half, 1.0)[..., np.newaxis]
    fallback = np.zeros_like(xyz)
    fallback[..., 0] = 1.0
    axis = np.where(safe[..., np.newaxis], xyz / denom, fallback)
    return axis.astype(out_dt, copy=False), angle.astype(out_dt, copy=False)


def inertialize_scalar_offset(
    x0: np.ndarray,
    v0: np.ndarray,
    duration_sec: float,
    t_sec: np.ndarray,
) -> np.ndarray:
    """Evaluate David Bollo's non-overshooting quintic inertialization decay on arbitrary trailing shape.

    Given initial offset ``x0`` and initial velocity ``v0`` of broadcast shape ``S``, plus evaluation
    times ``t_sec`` of shape ``T_shape``, returns decayed offsets of shape ``T_shape + S`` satisfying:

    - Same-sign velocities (``x0 * v0 > 0``, moving away from zero) are clamped to ``v0 = 0``.
    - Effective duration ``t1 = min(duration_sec, -5 * x0 / v0)`` when ``x0 * v0 < 0`` else ``duration_sec``.
    - Braking acceleration ``a0 = (-8 * v0 * t1 - 20 * x0) / t1^2`` is clamped to oppose ``v0``
      (same sign as ``x0``, else ``0``), guaranteeing zero overshoot and monotonic decay to
      ``x(t1) = x'(t1) = x''(t1) = 0``.
    - ``x0 == 0``, ``t1 <= 0``, ``duration_sec <= 0``, and ``t >= t1`` cleanly return ``0.0``
      without ``NaN`` or division by zero.
    """
    x0_arr, v0_arr = np.broadcast_arrays(
        np.asarray(x0, dtype=np.float64),
        np.asarray(v0, dtype=np.float64),
    )
    trailing = x0_arr.shape
    t_arr = np.asarray(t_sec, dtype=np.float64)

    if t_arr.ndim == 0:
        out_shape = trailing
        t_view = t_arr
        x0_v = x0_arr
        v0_v = v0_arr
    else:
        out_shape = t_arr.shape + trailing
        t_view = t_arr.reshape(t_arr.shape + (1,) * len(trailing))
        lead = (1,) * t_arr.ndim
        x0_v = x0_arr.reshape(lead + trailing)
        v0_v = v0_arr.reshape(lead + trailing)

    dur = float(duration_sec)
    if dur <= 0.0 or t_arr.size == 0 or x0_arr.size == 0:
        return np.zeros(out_shape, dtype=np.float64)

    # Clamp same-sign initial velocity to zero so offset never moves away from zero first
    v = np.where((x0_v * v0_v) > 0.0, 0.0, v0_v)

    nonzero = np.abs(x0_v) > 1e-15
    opp = nonzero & ((x0_v * v) < 0.0)
    safe_v = np.where(opp, v, 1.0)
    t_limit = np.where(opp, -5.0 * x0_v / safe_v, dur)
    t1 = np.minimum(dur, t_limit)

    t_nonneg = np.maximum(t_view, 0.0)
    active = nonzero & (t1 > 1e-15) & (t_nonneg < t1)
    safe_t1 = np.where(t1 > 1e-15, t1, 1.0)
    u = np.clip(t_nonneg / safe_t1, 0.0, 1.0)

    # Normalized quintic in u = t / t1 (numerically identical to Bollo A, B, C without t1^5 underflow):
    # p = x0, q = v * t1, r = 0.5 * a0 * t1^2 = -10*p - 4*q clamped to braking only (r * p > 0)
    p = x0_v
    q = v * safe_t1
    r_raw = -10.0 * p - 4.0 * q
    r = np.where((r_raw * p) > 0.0, r_raw, 0.0)

    a_t = -6.0 * p - 3.0 * q - r
    b_t = 15.0 * p + 8.0 * q + 3.0 * r
    c_t = -10.0 * p - 6.0 * q - 3.0 * r

    poly = (((((a_t * u + b_t) * u + c_t) * u + r) * u + q) * u + p)
    return np.asarray(np.where(active, poly, 0.0), dtype=np.float64)


def inertialize_vec3_track(
    prev_p1: np.ndarray,
    prev_p0: np.ndarray | None,
    src_track: np.ndarray,
    blend_frames: int,
    fps: float = 24.0,
) -> np.ndarray:
    """Inertialize an ``(N, ..., 3)`` position track from prior frames ``(prev_p0, prev_p1)``."""
    src = np.asarray(src_track)
    out_dt = _out_dtype(src)
    out = src.astype(np.float64, copy=True)

    n = out.shape[0]
    b_len = min(int(blend_frames), n)
    if n == 0 or b_len <= 0 or fps <= 0.0:
        return out.astype(out_dt, copy=False)

    p1 = np.asarray(prev_p1, dtype=np.float64)
    x0 = p1 - out[0]
    if prev_p0 is not None:
        v_prev = (p1 - np.asarray(prev_p0, dtype=np.float64)) * float(fps)
    else:
        v_prev = np.zeros_like(x0)

    v_src = (out[1] - out[0]) * float(fps) if n >= 2 else np.zeros_like(x0)
    v0 = v_prev - v_src

    dt = 1.0 / float(fps)
    t_sec = np.arange(1, b_len + 1, dtype=np.float64) * dt
    duration_sec = float(b_len + 1) * dt

    offsets = inertialize_scalar_offset(x0, v0, duration_sec, t_sec)
    out[:b_len] = out[:b_len] + offsets
    return out.astype(out_dt, copy=False)


def inertialize_quat_track(
    prev_q1: np.ndarray,
    prev_q0: np.ndarray | None,
    src_track: np.ndarray,
    blend_frames: int,
    fps: float = 24.0,
) -> np.ndarray:
    """Inertialize an ``(N, ..., 4)`` xyzw quaternion track via axis-angle Bollo quintic decay."""
    src = np.asarray(src_track)
    out_dt = _out_dtype(src)
    out = q_normalize(src.astype(np.float64, copy=True))

    n = out.shape[0]
    b_len = min(int(blend_frames), n)
    if n == 0 or b_len <= 0 or fps <= 0.0:
        return out.astype(out_dt, copy=False)

    q1 = q_normalize(np.asarray(prev_q1, dtype=np.float64))

    # Shortest-arc delta q0 = prev_q1 * conj(src[0]) with w >= 0; keep hemisphere aligned across seam
    q0_raw = q_mul(q1, q_conj(out[0]))
    flip_src = q0_raw[..., 3:4] < 0.0
    if np.any(flip_src):
        out = np.where(flip_src[np.newaxis, ...], -out, out)
        q0_raw = np.where(flip_src, -q0_raw, q0_raw)

    u, theta0 = quat_to_axis_angle(q0_raw)

    if prev_q0 is not None:
        q0_prev = q_normalize(np.asarray(prev_q0, dtype=np.float64))
        u_prev, th_prev = quat_to_axis_angle(q_mul(q1, q_conj(q0_prev)))
        w_prev = (th_prev * float(fps))[..., np.newaxis] * u_prev
    else:
        w_prev = np.zeros_like(u)

    if n >= 2:
        u_src, th_src = quat_to_axis_angle(q_mul(out[1], q_conj(out[0])))
        w_src = (th_src * float(fps))[..., np.newaxis] * u_src
    else:
        w_src = np.zeros_like(u)

    v0 = np.sum((w_prev - w_src) * u, axis=-1)

    dt = 1.0 / float(fps)
    t_sec = np.arange(1, b_len + 1, dtype=np.float64) * dt
    duration_sec = float(b_len + 1) * dt

    theta_t = inertialize_scalar_offset(theta0, v0, duration_sec, t_sec)
    u_b = np.broadcast_to(u[np.newaxis, ...], (b_len, *u.shape))
    q_delta = q_from_axis_angle(u_b, theta_t)
    out[:b_len] = q_normalize(q_mul(q_delta, out[:b_len]))
    return out.astype(out_dt, copy=False)


def enforce_quat_hemisphere(
    quats: np.ndarray,
    *,
    protected_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Ensure adjacent frames lie in the same quaternion hemisphere (``dot(q[t-1], q[t]) >= 0``).

    Args:
        quats: Quaternion track of shape ``(T, ..., 4)`` (e.g. ``(T, 22, 4)``).
        protected_mask: Optional boolean array of shape ``(T,)`` marking locked or manually
            overridden frames that must never be modified.

    Returns:
        ``(fixed_quats, flip_count)`` where ``fixed_quats`` has identical rotation matrices
        to ``quats`` and ``flip_count`` is the number of negated quaternion samples.
    """
    arr = np.asarray(quats)
    out = arr.copy()
    if out.ndim < 2 or out.shape[0] <= 1:
        return out, 0

    if protected_mask is not None:
        pmask = np.asarray(protected_mask, dtype=bool)
        if np.any(pmask):
            flips = 0
            for t in range(1, out.shape[0]):
                if t < pmask.shape[0] and pmask[t]:
                    continue
                dots = np.sum(
                    out[t - 1].astype(np.float64) * out[t].astype(np.float64),
                    axis=-1,
                )
                neg = dots < 0.0
                if np.any(neg):
                    out[t] = np.where(neg[..., np.newaxis], -out[t], out[t])
                    flips += int(np.sum(neg))
            return out, flips

    q64 = out.astype(np.float64, copy=False)
    dots = np.sum(q64[:-1] * q64[1:], axis=-1)
    step = np.where(dots < 0.0, -1, 1)
    signs = np.cumprod(step, axis=0)
    neg = signs < 0
    flips = int(np.sum(neg))
    if flips > 0:
        out[1:] = np.where(neg[..., np.newaxis], -out[1:], out[1:])
    return out, flips
