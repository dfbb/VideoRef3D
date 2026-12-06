"""Vectorized NumPy unit quaternion helpers in strict (x, y, z, w) order.

All functions match ``scipy.spatial.transform.Rotation`` and ``THREE.Quaternion``
conventions (right-handed Y-up, Hamilton product, radians for angle arguments
except ``q_angle_deg``). Intermediate trig/decomposition math runs in float64
to avoid precision loss and zero-division NaNs.
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-12


def _out_dtype(*arrays: np.ndarray) -> np.dtype:
    """Choose float32 or float64 output dtype (promoting float16/int to float32)."""
    dt = np.result_type(*(np.asarray(a).dtype for a in arrays), np.float32)
    return np.dtype(np.float64 if dt == np.float64 else np.float32)


def q_identity(shape: tuple[int, ...] = (), dtype: np.dtype | type = np.float32) -> np.ndarray:
    """Return identity unit quaternion(s) ``(0, 0, 0, 1)`` with shape ``(*shape, 4)``."""
    out = np.zeros((*shape, 4), dtype=dtype)
    out[..., 3] = 1.0
    return out


def q_normalize(q: np.ndarray, eps: float = _EPS) -> np.ndarray:
    """Normalize quaternion(s) ``(..., 4)``; replaces degenerate norms (< eps) with identity."""
    arr = np.asarray(q)
    out_dt = _out_dtype(arr)
    q64 = arr.astype(np.float64, copy=False)
    norm = np.linalg.norm(q64, axis=-1, keepdims=True)
    safe = norm >= eps
    denom = np.where(safe, norm, 1.0)
    unit = q64 / denom
    ident = np.zeros_like(unit)
    ident[..., 3] = 1.0
    res = np.where(safe, unit, ident)
    return res.astype(out_dt, copy=False)


def q_conj(q: np.ndarray) -> np.ndarray:
    """Return quaternion conjugate ``(-x, -y, -z, w)`` (inverse for unit quaternions)."""
    arr = np.asarray(q)
    out = arr.astype(_out_dtype(arr), copy=True)
    out[..., :3] = -out[..., :3]
    return out


def q_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product ``q1 * q2`` for ``(..., 4)`` xyzw quaternions (broadcast-safe)."""
    a = np.asarray(q1)
    b = np.asarray(q2)
    out_dt = _out_dtype(a, b)
    a64 = a.astype(np.float64, copy=False)
    b64 = b.astype(np.float64, copy=False)

    x1, y1, z1, w1 = a64[..., 0], a64[..., 1], a64[..., 2], a64[..., 3]
    x2, y2, z2, w2 = b64[..., 0], b64[..., 1], b64[..., 2], b64[..., 3]

    out = np.stack(
        (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ),
        axis=-1,
    )
    return out.astype(out_dt, copy=False)


def q_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector(s) ``v (..., 3)`` by unit quaternion(s) ``q (..., 4)``."""
    qa = np.asarray(q)
    va = np.asarray(v)
    out_dt = _out_dtype(qa, va)
    q64 = q_normalize(qa.astype(np.float64, copy=False))
    v64 = va.astype(np.float64, copy=False)

    q_xyz = q64[..., :3]
    q_w = q64[..., 3:4]
    t = 2.0 * np.cross(q_xyz, v64)
    res = v64 + q_w * t + np.cross(q_xyz, t)
    return res.astype(out_dt, copy=False)


def q_slerp(q0: np.ndarray, q1: np.ndarray, t: float | np.ndarray) -> np.ndarray:
    """Shortest-path spherical linear interpolation between ``q0`` and ``q1``."""
    a = np.asarray(q0)
    b = np.asarray(q1)
    t_arr = np.asarray(t, dtype=np.float64)
    out_dt = _out_dtype(a, b)

    u0 = q_normalize(a.astype(np.float64, copy=False))
    u1 = q_normalize(b.astype(np.float64, copy=False))
    u0, u1 = np.broadcast_arrays(u0, u1)
    batch_shape = u0.shape[:-1]

    if t_arr.ndim == 0:
        tf = t_arr.reshape((1,) * len(batch_shape) + (1,))
    elif t_arr.ndim == len(batch_shape) + 1 and t_arr.shape[-1] == 1:
        tf = t_arr
    else:
        tf = t_arr[..., np.newaxis]

    dot = np.sum(u0 * u1, axis=-1, keepdims=True)
    neg = dot < 0.0
    u1 = np.where(neg, -u1, u1)
    dot = np.where(neg, -dot, dot)
    dot = np.clip(dot, 0.0, 1.0)

    linear_mask = dot > 0.9995
    theta = np.arccos(np.where(linear_mask, 0.0, dot))
    sin_theta = np.sin(theta)
    safe_sin = np.where(sin_theta > _EPS, sin_theta, 1.0)

    w0_slerp = np.sin((1.0 - tf) * theta) / safe_sin
    w1_slerp = np.sin(tf * theta) / safe_sin

    w0 = np.where(linear_mask, 1.0 - tf, w0_slerp)
    w1 = np.where(linear_mask, tf, w1_slerp)

    res = w0 * u0 + w1 * u1
    return q_normalize(res).astype(out_dt, copy=False)


def q_from_axis_angle(axis: np.ndarray, angle_rad: float | np.ndarray) -> np.ndarray:
    """Build unit quaternion(s) ``(..., 4)`` from rotation ``axis (..., 3)`` and ``angle_rad``."""
    ax = np.asarray(axis)
    ang = np.asarray(angle_rad)
    out_dt = _out_dtype(ax, ang)

    ax64 = ax.astype(np.float64, copy=False)
    ang64 = ang.astype(np.float64, copy=False)

    norm = np.linalg.norm(ax64, axis=-1, keepdims=True)
    valid = norm >= _EPS
    u = ax64 / np.where(valid, norm, 1.0)

    if ang64.ndim == 0 or (ang64.ndim == ax64.ndim and ang64.shape[-1] == 1):
        half = 0.5 * ang64
    else:
        half = 0.5 * ang64[..., np.newaxis]

    s = np.sin(half)
    c = np.cos(half)
    xyz = u * s
    w = np.broadcast_to(c, xyz.shape[:-1] + (1,))
    q = np.concatenate((xyz, w), axis=-1)

    ident = np.zeros_like(q)
    ident[..., 3] = 1.0
    valid_b = np.broadcast_to(valid, q.shape)
    return q_normalize(np.where(valid_b, q, ident)).astype(out_dt, copy=False)


def q_from_euler_xyz(euler_rad: np.ndarray, *, intrinsic: bool = False) -> np.ndarray:
    """Build unit quaternion(s) ``(..., 4)`` from Euler angles ``(rx, ry, rz)`` in radians.

    Default ``intrinsic=False`` matches ``scipy.spatial.transform.Rotation.from_euler('xyz', ...)``
    (extrinsic fixed-frame X, then Y, then Z: ``q_z * q_y * q_x``).
    Set ``intrinsic=True`` for ``'XYZ'`` intrinsic order (``q_x * q_y * q_z``).
    """
    e = np.asarray(euler_rad)
    out_dt = _out_dtype(e)
    e64 = e.astype(np.float64, copy=False)

    hx = 0.5 * e64[..., 0]
    hy = 0.5 * e64[..., 1]
    hz = 0.5 * e64[..., 2]

    sx, cx = np.sin(hx), np.cos(hx)
    sy, cy = np.sin(hy), np.cos(hy)
    sz, cz = np.sin(hz), np.cos(hz)

    if intrinsic:
        # q_x * q_y * q_z
        x = sx * cy * cz + cx * sy * sz
        y = cx * sy * cz - sx * cy * sz
        z = cx * cy * sz + sx * sy * cz
        w = cx * cy * cz - sx * sy * sz
    else:
        # q_z * q_y * q_x (SciPy extrinsic 'xyz')
        x = sx * cy * cz - cx * sy * sz
        y = cx * sy * cz + sx * cy * sz
        z = cx * cy * sz - sx * sy * cz
        w = cx * cy * cz + sx * sy * sz

    return q_normalize(np.stack((x, y, z, w), axis=-1)).astype(out_dt, copy=False)


def q_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion(s) ``(..., 4)`` xyzw to ``(..., 3, 3)`` rotation matrices."""
    arr = np.asarray(q)
    out_dt = _out_dtype(arr)
    q64 = q_normalize(arr.astype(np.float64, copy=False))
    x, y, z, w = q64[..., 0], q64[..., 1], q64[..., 2], q64[..., 3]

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)

    row0 = np.stack((r00, r01, r02), axis=-1)
    row1 = np.stack((r10, r11, r12), axis=-1)
    row2 = np.stack((r20, r21, r22), axis=-1)
    return np.stack((row0, row1, row2), axis=-2).astype(out_dt, copy=False)


def q_from_matrix(mat: np.ndarray) -> np.ndarray:
    """Convert ``(..., 3, 3)`` rotation matrices to unit quaternion(s) ``(..., 4)`` xyzw.

    Uses vectorized Shepperd's method for numerical stability across all angles
    including 180-degree rotations.
    """
    arr = np.asarray(mat)
    out_dt = _out_dtype(arr)
    m = arr.astype(np.float64, copy=False)

    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]

    trace = m00 + m11 + m22

    # Branch 0: trace > 0
    s0 = 2.0 * np.sqrt(np.maximum(1.0 + trace, 1e-18))
    q0 = np.stack(((m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0, 0.25 * s0), axis=-1)

    # Branch 1: m00 largest diagonal
    s1 = 2.0 * np.sqrt(np.maximum(1.0 + m00 - m11 - m22, 1e-18))
    q1 = np.stack((0.25 * s1, (m01 + m10) / s1, (m02 + m20) / s1, (m21 - m12) / s1), axis=-1)

    # Branch 2: m11 largest diagonal
    s2 = 2.0 * np.sqrt(np.maximum(1.0 + m11 - m00 - m22, 1e-18))
    q2 = np.stack(((m01 + m10) / s2, 0.25 * s2, (m12 + m21) / s2, (m02 - m20) / s2), axis=-1)

    # Branch 3: m22 largest diagonal
    s3 = 2.0 * np.sqrt(np.maximum(1.0 + m22 - m00 - m11, 1e-18))
    q3 = np.stack(((m02 + m20) / s3, (m12 + m21) / s3, 0.25 * s3, (m10 - m01) / s3), axis=-1)

    c0 = (trace > 0.0)[..., np.newaxis]
    c1 = ((m00 >= m11) & (m00 >= m22))[..., np.newaxis]
    c2 = (m11 >= m22)[..., np.newaxis]

    q = np.where(c0, q0, np.where(c1, q1, np.where(c2, q2, q3)))
    return q_normalize(q).astype(out_dt, copy=False)


def q_swing_twist_roll(
    q: np.ndarray,
    axis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompose ``q`` into ``q == q_mul(swing, twist)`` around ``axis``.

    Returns:
        ``(swing, twist, roll_rad)`` where ``swing`` and ``twist`` are unit
        ``(..., 4)`` xyzw quaternions and ``roll_rad`` is the signed twist angle
        in ``[-pi, pi]`` matching ``q_from_axis_angle(axis, roll_rad) == twist``.
    """
    qa = np.asarray(q)
    ax = np.asarray(axis)
    out_dt = _out_dtype(qa, ax)

    q64 = q_normalize(qa.astype(np.float64, copy=False))
    ax64 = ax.astype(np.float64, copy=False)
    ax_norm = np.linalg.norm(ax64, axis=-1, keepdims=True)
    u = ax64 / np.where(ax_norm >= _EPS, ax_norm, 1.0)

    proj_scalar = np.sum(q64[..., :3] * u, axis=-1, keepdims=True)
    proj_vec = proj_scalar * u
    w = np.broadcast_to(q64[..., 3:4], proj_vec.shape[:-1] + (1,))
    twist_raw = np.concatenate((proj_vec, w), axis=-1)
    twist = q_normalize(twist_raw)

    # Canonicalize twist to w >= 0 so roll_rad lies strictly in [-pi, pi]
    flip = twist[..., 3:4] < 0.0
    twist = np.where(flip, -twist, twist)

    sin_half = np.sum(twist[..., :3] * u, axis=-1)
    cos_half = twist[..., 3]
    roll_rad = 2.0 * np.arctan2(sin_half, cos_half)

    swing = q_normalize(q_mul(q64, q_conj(twist)))
    return (
        swing.astype(out_dt, copy=False),
        twist.astype(out_dt, copy=False),
        roll_rad.astype(out_dt, copy=False),
    )


def q_angle_deg(q1: np.ndarray, q2: np.ndarray | None = None) -> np.ndarray:
    """Return shortest geodesic angle in degrees ``[0, 180]`` between ``q1`` and ``q2`` (or identity)."""
    a = q_normalize(np.asarray(q1, dtype=np.float64))
    if q2 is None:
        dots = np.abs(a[..., 3])
    else:
        b = q_normalize(np.asarray(q2, dtype=np.float64))
        dots = np.abs(np.sum(a * b, axis=-1))
    dots = np.clip(dots, 0.0, 1.0)
    return np.rad2deg(2.0 * np.arccos(dots))
