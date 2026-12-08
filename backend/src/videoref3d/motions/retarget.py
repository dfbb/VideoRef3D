"""Rig profile detection, SLERP resampling, and rest-pose delta retargeting to ``vref22``."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from videoref3d.motions.clip_io import MotionClip, compute_foot_contact
from videoref3d.motions.quat import (
    q_conj,
    q_from_axis_angle,
    q_from_euler_xyz,
    q_identity,
    q_mul,
    q_normalize,
    q_rotate,
    q_slerp,
    q_swing_twist_roll,
)
from videoref3d.motions.skeleton import (
    NUM_VREF22_JOINTS,
    VREF22_OFFSETS_NP,
    compute_pose_feature,
    extract_heading_yaw_rad,
    forward_kinematics,
)
from videoref3d.schema.constants import (
    FPS,
    VREF22_CANONICAL_HEIGHT_M,
    VREF22_HIP_HEIGHT_M,
    VREF22_INDEX,
    VREF22_JOINTS,
)

# Right-handed Z-up -> Y-up rotation (-90 deg around +X: (x, y, z) -> (x, z, -y))
_Q_ZUP_TO_YUP = q_from_axis_angle(np.array([1.0, 0.0, 0.0], dtype=np.float64), -0.5 * np.pi)

# Canonical child offset used to infer each main joint's longitudinal twist axis
_PRIMARY_CHILD: dict[str, str] = {
    "LeftArm": "LeftForeArm",
    "LeftForeArm": "LeftHand",
    "RightArm": "RightForeArm",
    "RightForeArm": "RightHand",
    "LeftLeg": "LeftShin",
    "LeftShin": "LeftFoot",
    "RightLeg": "RightShin",
    "RightShin": "RightFoot",
}


def _build_hand_preset(name: str, curl_deg: float, thumb_curl_deg: float, spread_deg: float) -> dict[str, Any]:
    """Build deterministic 30-joint (15 per hand: 5 fingers x 3 phalanges) unit quaternion preset."""
    rots = q_identity((30,), dtype=np.float32)
    curl_rad = np.deg2rad(curl_deg)
    thumb_rad = np.deg2rad(thumb_curl_deg)
    spread_rad = np.deg2rad(spread_deg)
    for hand_idx, side in enumerate((1.0, -1.0)):  # +1 left, -1 right
        base = hand_idx * 15
        # Thumb (3 joints)
        for p in range(3):
            rots[base + p] = q_from_euler_xyz(
                np.array([thumb_rad * (0.45 + 0.25 * p), side * 0.25 * thumb_rad, -side * 0.35 * thumb_rad])
            ).astype(np.float32)
        # Index, middle, ring, pinky (4 x 3 joints)
        for f_idx in range(4):
            f_base = base + 3 + f_idx * 3
            splay = (1.5 - f_idx) * spread_rad * side
            for p in range(3):
                rz = -side * curl_rad * (0.85 if p == 0 else 1.0 if p == 1 else 0.75)
                ry = splay if p == 0 else 0.0
                rots[f_base + p] = q_from_euler_xyz(np.array([0.0, ry, rz])).astype(np.float32)
    return {
        "name": name,
        "curl_deg": curl_deg,
        "thumb_curl_deg": thumb_curl_deg,
        "spread_deg": spread_deg,
        "finger_rot_xyzw": rots,
    }


HAND_POSE_PRESETS: dict[str, dict[str, Any]] = {
    "fist": _build_hand_preset("fist", curl_deg=78.0, thumb_curl_deg=48.0, spread_deg=0.0),
    "open": _build_hand_preset("open", curl_deg=4.0, thumb_curl_deg=6.0, spread_deg=11.0),
    "relaxed": _build_hand_preset("relaxed", curl_deg=24.0, thumb_curl_deg=16.0, spread_deg=3.0),
}


@dataclass
class RawSkeletonMotion:
    """Extractor-agnostic raw skeleton animation prior to canonical retargeting."""

    name: str
    fps: float
    bone_names: list[str]
    parent_indices: list[int]
    rest_local_pos: np.ndarray  # (B, 3)
    rest_local_rot_xyzw: np.ndarray  # (B, 4)
    local_rot_xyzw: np.ndarray  # (T, B, 4)
    root_pos: np.ndarray  # (T, 3)
    root_scale: float = 1.0
    source_file: str = ""
    armature_index: int = 0
    up_axis: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RigProfile:
    """Declarative rig mapping loaded from ``assets/rig_profiles/*.json``."""

    name: str
    detect_patterns: tuple[str, ...]
    strip_suffix_regex: str | None
    source_up_axis: Literal["Y", "Z"]
    default_scale: float
    joint_map: dict[str, tuple[str, ...]]
    spine_split: dict[str, dict[str, float]]
    twist_bones: dict[str, tuple[str, float]]
    is_rigid_flat: bool = False

    def strip_suffix(self, bone_name: str) -> str:
        """Apply ``strip_suffix_regex`` once if configured (use ONLY after exact-match lookup)."""
        if not self.strip_suffix_regex:
            return bone_name
        return re.sub(self.strip_suffix_regex, "", bone_name)

    def build_bone_lookup(self, bone_names: Sequence[str]) -> _BoneLookup:
        return _BoneLookup(bone_names, self.strip_suffix_regex)


class _BoneLookup:
    """Bone index lookup enforcing exact match BEFORE applying ``strip_suffix_regex``.

    Prevents clean UE5 bones like ``spine_01`` from losing ``_01`` while still
    mapping Sketchfab-suffixed bones like ``spine_01_61`` -> ``spine_01``.
    """

    def __init__(self, bone_names: Sequence[str], strip_suffix_regex: str | None) -> None:
        self._exact: dict[str, int] = {}
        self._exact_lower: dict[str, int] = {}
        self._stripped: dict[str, int] = {}
        self._stripped_lower: dict[str, int] = {}
        rx = re.compile(strip_suffix_regex) if strip_suffix_regex else None

        for idx, raw_name in enumerate(bone_names):
            self._exact.setdefault(raw_name, idx)
            self._exact_lower.setdefault(raw_name.lower(), idx)
            if rx is not None:
                stripped = rx.sub("", raw_name)
                if stripped and stripped != raw_name:
                    self._stripped.setdefault(stripped, idx)
                    self._stripped_lower.setdefault(stripped.lower(), idx)

    def find(self, candidates: Sequence[str]) -> int | None:
        # 1. Exact match (never strips suffix)
        for cand in candidates:
            if cand in self._exact:
                return self._exact[cand]
        # 2. Exact case-insensitive match
        for cand in candidates:
            low = cand.lower()
            if low in self._exact_lower:
                return self._exact_lower[low]
        # 3. Stripped exact match
        for cand in candidates:
            if cand in self._stripped:
                return self._stripped[cand]
        # 4. Stripped case-insensitive match
        for cand in candidates:
            low = cand.lower()
            if low in self._stripped_lower:
                return self._stripped_lower[low]
        return None


def default_rig_profiles_dir() -> Path:
    """Locate ``assets/rig_profiles`` relative to the repository layout."""
    return Path(__file__).resolve().parents[4] / "assets" / "rig_profiles"


def load_rig_profiles(profiles_dir: Path | str | None = None) -> dict[str, RigProfile]:
    """Load all ``*.json`` rig profiles from ``profiles_dir`` keyed by profile name."""
    directory = Path(profiles_dir) if profiles_dir is not None else default_rig_profiles_dir()
    if not directory.is_dir():
        raise FileNotFoundError(f"Rig profiles directory not found: {directory}")

    profiles: dict[str, RigProfile] = {}
    for json_path in sorted(directory.glob("*.json")):
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        twist_raw = raw.get("twist_bones", {})
        twist = {k: (str(v[0]), float(v[1])) for k, v in twist_raw.items()}
        spine_raw = raw.get("spine_split", {})
        spine = {k: {sb: float(w) for sb, w in m.items()} for k, m in spine_raw.items()}
        jmap = {k: tuple(str(alias) for alias in v) for k, v in raw["joint_map"].items()}
        prof = RigProfile(
            name=str(raw["name"]),
            detect_patterns=tuple(str(p) for p in raw.get("detect_patterns", ())),
            strip_suffix_regex=raw.get("strip_suffix_regex"),
            source_up_axis="Z" if str(raw.get("source_up_axis", "Y")).upper() == "Z" else "Y",
            default_scale=float(raw.get("default_scale", 1.0)),
            joint_map=jmap,
            spine_split=spine,
            twist_bones=twist,
            is_rigid_flat=bool(raw.get("is_rigid_flat", False)),
        )
        profiles[prof.name] = prof
    return profiles


def detect_rig_profile(
    bone_names: Sequence[str],
    profiles: Mapping[str, RigProfile] | Sequence[RigProfile],
) -> RigProfile:
    """Auto-detect the best matching ``RigProfile`` for ``bone_names``."""
    prof_list = list(profiles.values()) if isinstance(profiles, Mapping) else list(profiles)
    if not prof_list:
        raise ValueError("No rig profiles provided for detection")

    best_prof: RigProfile | None = None
    best_score: tuple[float, int, int, int] = (-1.0, -1, -1, -1)

    for prof in prof_list:
        candidates = list(bone_names)
        if prof.strip_suffix_regex:
            rx = re.compile(prof.strip_suffix_regex)
            candidates = candidates + [rx.sub("", b) for b in bone_names]

        pat_hits = 0
        for pat in prof.detect_patterns:
            compiled = re.compile(pat)
            if any(compiled.search(name) for name in candidates):
                pat_hits += 1
        pat_ratio = pat_hits / len(prof.detect_patterns) if prof.detect_patterns else 0.0

        lookup = prof.build_bone_lookup(bone_names)
        coverage = sum(1 for j in VREF22_JOINTS if lookup.find(prof.joint_map.get(j, ())) is not None)

        # Rank primarily by pattern match ratio (so soma77 5/5 beats soma22 6/6 via specificity),
        # then prefer articulated over rigid-flat, then joint_map coverage, then raw pattern hits.
        score = (
            round(pat_ratio, 6),
            1 if (pat_ratio > 0 and not prof.is_rigid_flat) else 0,
            coverage,
            pat_hits,
        )
        if score > best_score:
            best_score = score
            best_prof = prof

    assert best_prof is not None
    if best_score[0] <= 0.0 and best_score[2] < 4:
        raise ValueError(
            f"Unable to detect rig profile for skeleton with {len(bone_names)} bones "
            f"(sample: {list(bone_names)[:6]})"
        )
    return best_prof


def resample_motion_slerp(
    local_rot_xyzw: np.ndarray,
    root_pos: np.ndarray,
    src_fps: float,
    target_fps: int = FPS,
    src_times: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample bone rotations via shortest-path SLERP and root translations linearly.

    Supports both uniform ``src_fps`` and arbitrary monotonic ``src_times`` timestamps.
    """
    rot = q_normalize(np.asarray(local_rot_xyzw, dtype=np.float64))
    pos = np.asarray(root_pos, dtype=np.float64)
    t_in = rot.shape[0]
    if t_in == 0:
        return rot.astype(np.float32), pos.astype(np.float32)
    if t_in == 1:
        return rot.astype(np.float32), pos.astype(np.float32)

    if src_times is None:
        if src_fps <= 0:
            raise ValueError(f"src_fps must be positive, got {src_fps}")
        if abs(float(src_fps) - float(target_fps)) < 1e-6:
            return rot.astype(np.float32), pos.astype(np.float32)
        times = np.arange(t_in, dtype=np.float64) / float(src_fps)
    else:
        times = np.asarray(src_times, dtype=np.float64)
        if times.shape != (t_in,):
            raise ValueError(f"src_times length {times.shape} must match frame count {t_in}")

    t0, t1 = float(times[0]), float(times[-1])
    duration = max(0.0, t1 - t0)
    num_out = max(2, round(duration * float(target_fps)) + 1) if duration > 0 else t_in
    target_times = np.linspace(t0, t1, num_out, dtype=np.float64)

    idx_hi = np.searchsorted(times, target_times, side="right")
    idx_hi = np.clip(idx_hi, 1, t_in - 1)
    idx_lo = idx_hi - 1

    dt = times[idx_hi] - times[idx_lo]
    alpha = np.where(dt > 1e-12, (target_times - times[idx_lo]) / np.where(dt > 1e-12, dt, 1.0), 0.0)
    alpha = np.clip(alpha, 0.0, 1.0)

    out_rot = q_slerp(rot[idx_lo], rot[idx_hi], alpha[:, np.newaxis, np.newaxis])
    out_pos = (1.0 - alpha[:, np.newaxis]) * pos[idx_lo] + alpha[:, np.newaxis] * pos[idx_hi]
    return out_rot.astype(np.float32), out_pos.astype(np.float32)


def _topo_order(parent_indices: Sequence[int]) -> list[int]:
    """Compute a parent-before-child traversal order for an arbitrary bone hierarchy."""
    n = len(parent_indices)
    visited = [0] * n  # 0=unseen, 1=visiting, 2=done
    order: list[int] = []

    def visit(i: int) -> None:
        if visited[i] == 2:
            return
        if visited[i] == 1:
            raise ValueError(f"Cycle detected in skeleton parent_indices at bone {i}")
        visited[i] = 1
        p = parent_indices[i]
        if 0 <= p < n:
            visit(p)
        visited[i] = 2
        order.append(i)

    for b in range(n):
        visit(b)
    return order


def _compute_world_rest(
    parent_indices: Sequence[int],
    topo: Sequence[int],
    rest_local_pos: np.ndarray,
    rest_local_rot: np.ndarray,
    q_axis: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(parent_indices)
    w_pos = np.empty((n, 3), dtype=np.float64)
    w_rot = np.empty((n, 4), dtype=np.float64)
    for b in topo:
        p = parent_indices[b]
        if 0 <= p < n:
            w_pos[b] = w_pos[p] + q_rotate(w_rot[p], rest_local_pos[b])
            w_rot[b] = q_normalize(q_mul(w_rot[p], rest_local_rot[b]))
        else:
            if q_axis is not None:
                w_pos[b] = q_rotate(q_axis, rest_local_pos[b])
                w_rot[b] = q_normalize(q_mul(q_axis, rest_local_rot[b]))
            else:
                w_pos[b] = rest_local_pos[b]
                w_rot[b] = rest_local_rot[b]
    return w_pos, w_rot


def _bone_twist_axis(vref_joint: str) -> np.ndarray:
    child_name = _PRIMARY_CHILD.get(vref_joint)
    if child_name is not None:
        vec = VREF22_OFFSETS_NP[VREF22_INDEX[child_name]].astype(np.float64)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            return vec / norm
    return np.array([1.0, 0.0, 0.0], dtype=np.float64)


def _resample_foot_contacts(
    contacts_raw: Any,
    t_in: int,
    src_fps: float,
    target_fps: int,
    t_out: int,
) -> np.ndarray | None:
    """Resample precomputed ``(T_in, 2)`` source foot contacts onto the retargeted timeline."""
    if contacts_raw is None or t_in <= 0 or t_out <= 0:
        return None
    try:
        contacts = np.asarray(contacts_raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if contacts.ndim != 2 or contacts.shape != (t_in, 2) or not np.all(np.isfinite(contacts)):
        return None
    if t_out == t_in:
        return (contacts >= 0.5).astype(np.uint8)
    if t_in == 1 or src_fps <= 0:
        return np.repeat((contacts[:1] >= 0.5).astype(np.uint8), t_out, axis=0)

    times = np.arange(t_in, dtype=np.float64) / float(src_fps)
    target_times = np.linspace(0.0, float(times[-1]), t_out, dtype=np.float64)
    idx_hi = np.clip(np.searchsorted(times, target_times, side="right"), 1, t_in - 1)
    idx_lo = idx_hi - 1
    dt = times[idx_hi] - times[idx_lo]
    alpha = np.where(dt > 1e-12, (target_times - times[idx_lo]) / np.where(dt > 1e-12, dt, 1.0), 0.0)
    alpha = np.clip(alpha, 0.0, 1.0)[:, np.newaxis]
    interp = (1.0 - alpha) * contacts[idx_lo] + alpha * contacts[idx_hi]
    return (interp >= 0.5).astype(np.uint8)


def retarget_raw_motion(
    raw: RawSkeletonMotion,
    profile: RigProfile,
    target_fps: int = FPS,
    clip_id: str | None = None,
    hand_pose: str = "relaxed",
) -> MotionClip:
    """Retarget a ``RawSkeletonMotion`` into a canonical 24 FPS ``vref22`` ``MotionClip``.

    Handles cm->m unit normalization (without double-scaling when ``raw.root_scale``
    is already applied), Z-up->Y-up conversion, 24 FPS SLERP resampling, rest-pose
    local delta conjugation, UE5 5-spine->3-spine composition, twist-bone roll
    absorption, and frame-0 XZ/yaw zeroing.
    """
    n_bones = len(raw.bone_names)
    if len(raw.parent_indices) != n_bones:
        raise ValueError("bone_names and parent_indices length mismatch")

    rest_pos = np.asarray(raw.rest_local_pos, dtype=np.float64) * float(raw.root_scale)
    rest_rot = q_normalize(np.asarray(raw.rest_local_rot_xyzw, dtype=np.float64))
    anim_rot_in = np.asarray(raw.local_rot_xyzw, dtype=np.float64)
    root_pos_in = np.asarray(raw.root_pos, dtype=np.float64) * float(raw.root_scale)

    if anim_rot_in.ndim != 3 or anim_rot_in.shape[1:] != (n_bones, 4):
        raise ValueError(f"local_rot_xyzw expected (T, {n_bones}, 4), got {anim_rot_in.shape}")
    if root_pos_in.ndim != 2 or root_pos_in.shape != (anim_rot_in.shape[0], 3):
        raise ValueError(f"root_pos expected ({anim_rot_in.shape[0]}, 3), got {root_pos_in.shape}")

    topo = _topo_order(raw.parent_indices)
    lookup = profile.build_bone_lookup(raw.bone_names)
    hips_src_idx = lookup.find(profile.joint_map.get("Hips", ()))
    if hips_src_idx is None:
        hips_src_idx = topo[0]

    up_axis = (raw.up_axis or profile.source_up_axis).upper()
    q_axis = _Q_ZUP_TO_YUP if up_axis == "Z" else None

    # Compute rest world coordinates to detect residual cm/mm scale cleanly (avoid double-scaling).
    w_rest_pos, w_rest_rot = _compute_world_rest(raw.parent_indices, topo, rest_pos, rest_rot, q_axis)
    raw_hip_y = float(abs(w_rest_pos[hips_src_idx, 1]))
    if raw_hip_y < 1e-4 and root_pos_in.shape[0] > 0:
        rp0 = q_rotate(q_axis, root_pos_in[0]) if q_axis is not None else root_pos_in[0]
        raw_hip_y = float(abs(rp0[1]))

    extra_scale = 1.0
    if raw_hip_y > 5.0:
        if profile.default_scale < 1.0 and 0.25 <= raw_hip_y * profile.default_scale <= 3.5:
            extra_scale = profile.default_scale
        elif raw_hip_y > 500.0:
            extra_scale = 0.001
        else:
            extra_scale = 0.01
    if extra_scale != 1.0:
        rest_pos = rest_pos * extra_scale
        root_pos_in = root_pos_in * extra_scale
        w_rest_pos = w_rest_pos * extra_scale

    min_y = float(w_rest_pos[:, 1].min()) if n_bones else 0.0
    max_y = float(w_rest_pos[:, 1].max()) if n_bones else 0.0
    span_y = max_y - min_y
    hip_y = float(w_rest_pos[hips_src_idx, 1])
    if hip_y < 0.15 and root_pos_in.shape[0] > 0:
        rp0 = q_rotate(q_axis, root_pos_in[0]) if q_axis is not None else root_pos_in[0]
        hip_y = float(rp0[1])
    source_hip_height_m = hip_y if 0.2 <= hip_y <= 3.0 else VREF22_HIP_HEIGHT_M
    source_height_m = span_y if 0.5 <= span_y <= 3.2 else VREF22_CANONICAL_HEIGHT_M

    # Convert root translation to Y-up before resampling
    if q_axis is not None:
        root_pos_yup = q_rotate(q_axis, root_pos_in)
    else:
        root_pos_yup = root_pos_in

    # Resample to target integer FPS via shortest-path SLERP
    anim_rot_rs, root_pos_rs = resample_motion_slerp(anim_rot_in, root_pos_yup, raw.fps, target_fps)
    anim_rot_rs64 = anim_rot_rs.astype(np.float64)
    root_pos_rs64 = root_pos_rs.astype(np.float64)
    t_out = anim_rot_rs64.shape[0]

    # Compute rest-pose conjugated canonical deltas for every source bone:
    # q_canon[b] = R_world_rest[b] * (r_local_rest[b]^-1 * r_local_anim[b]) * R_world_rest[b]^-1
    inv_rest_local = q_conj(rest_rot)  # (B, 4)
    inv_w_rest = q_conj(w_rest_rot)  # (B, 4)
    local_delta = q_mul(inv_rest_local[np.newaxis, :, :], anim_rot_rs64)
    canon_src_delta = q_normalize(
        q_mul(q_mul(w_rest_rot[np.newaxis, :, :], local_delta), inv_w_rest[np.newaxis, :, :])
    )  # (T, B, 4)

    canon_rot = q_identity((t_out, NUM_VREF22_JOINTS), dtype=np.float64)

    # Precompute total weight per source bone in spine_split (preserves total curvature on 5->3 merge)
    spine_src_totals: dict[str, float] = {}
    for src_weights in profile.spine_split.values():
        for src_name, w in src_weights.items():
            spine_src_totals[src_name] = spine_src_totals.get(src_name, 0.0) + float(w)

    mapped_src_to_vref: dict[str, str] = {}
    topo_rank = {b: r for r, b in enumerate(topo)}

    for j_idx, j_name in enumerate(VREF22_JOINTS):
        if profile.spine_split.get(j_name):
            found_parts: list[tuple[int, int, float]] = []
            for src_name, w in profile.spine_split[j_name].items():
                s_idx = lookup.find((src_name,))
                if s_idx is not None:
                    total_w = spine_src_totals.get(src_name, w)
                    share = float(w) / total_w if total_w > 0 else 1.0
                    found_parts.append((topo_rank[s_idx], s_idx, share))
            if found_parts:
                found_parts.sort(key=lambda item: item[0])
                acc = q_identity((t_out,), dtype=np.float64)
                ident = q_identity((t_out,), dtype=np.float64)
                for _, s_idx, share in found_parts:
                    part_q = canon_src_delta[:, s_idx]
                    if abs(share - 1.0) > 1e-6:
                        part_q = q_slerp(ident, part_q, share)
                    acc = q_normalize(q_mul(acc, part_q))
                canon_rot[:, j_idx] = acc
                continue

        aliases = profile.joint_map.get(j_name, ())
        src_idx = lookup.find(aliases)
        if src_idx is not None:
            canon_rot[:, j_idx] = canon_src_delta[:, src_idx]
            for alias in aliases:
                mapped_src_to_vref.setdefault(alias, j_name)

    # Absorb twist auxiliary bone roll into main limb joint
    for twist_name, (parent_alias, weight) in profile.twist_bones.items():
        t_idx = lookup.find((twist_name,))
        if t_idx is None:
            continue
        target_vref = mapped_src_to_vref.get(parent_alias)
        if target_vref is None:
            for j_name, aliases in profile.joint_map.items():
                if parent_alias in aliases:
                    target_vref = j_name
                    break
        if target_vref is None:
            continue
        j_idx = VREF22_INDEX[target_vref]
        axis = _bone_twist_axis(target_vref)
        _, _, roll_rad = q_swing_twist_roll(canon_src_delta[:, t_idx], axis)
        q_roll = q_from_axis_angle(axis, roll_rad * float(weight))
        canon_rot[:, j_idx] = q_normalize(q_mul(canon_rot[:, j_idx], q_roll))

    # Frame-0 XZ translation and heading yaw zeroing (preserve Y height)
    if t_out > 0:
        root_pos_rs64[:, 0] -= root_pos_rs64[0, 0]
        root_pos_rs64[:, 2] -= root_pos_rs64[0, 2]
        yaw0 = float(extract_heading_yaw_rad(canon_rot[0, 0]))
        q_inv_yaw0 = q_from_axis_angle(np.array([0.0, 1.0, 0.0], dtype=np.float64), -yaw0)
        root_pos_rs64 = q_rotate(q_inv_yaw0, root_pos_rs64)
        canon_rot[:, 0] = q_normalize(q_mul(q_inv_yaw0, canon_rot[:, 0]))

    rot_f32 = canon_rot.astype(np.float32)
    pos_f32 = root_pos_rs64.astype(np.float32)

    foot_contact = _resample_foot_contacts(
        raw.metadata.get("source_foot_contacts"),
        anim_rot_in.shape[0],
        raw.fps,
        target_fps,
        t_out,
    )
    if foot_contact is None:
        wpos, _ = forward_kinematics(pos_f32, rot_f32)
        foot_contact = compute_foot_contact(wpos, fps=target_fps)
    entry_feat = compute_pose_feature(pos_f32, rot_f32, 0, fps=target_fps) if t_out > 0 else None
    exit_feat = compute_pose_feature(pos_f32, rot_f32, t_out - 1, fps=target_fps) if t_out > 0 else None

    meta = dict(raw.metadata)
    meta.setdefault("rig_profile", profile.name)
    meta.setdefault("action_name", raw.name)
    if raw.source_file:
        meta.setdefault("source_file", raw.source_file)

    return MotionClip(
        clip_id=clip_id or raw.name,
        fps=int(target_fps),
        local_rot_xyzw=rot_f32,
        root_pos=pos_f32,
        foot_contact=foot_contact,
        entry_feat=entry_feat,
        exit_feat=exit_feat,
        source_hip_height_m=source_hip_height_m,
        source_height_m=source_height_m,
        hand_pose=hand_pose,
        metadata=meta,
    )
