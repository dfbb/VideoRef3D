"""Day-1 starter assets: pure-stdlib ``Xbot.glb`` extractor and 12 built-in combat primitives."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from videoref3d.motions.clip_io import MotionClip, compute_foot_contact, save_clip
from videoref3d.motions.quat import (
    q_from_euler_xyz,
    q_from_matrix,
    q_identity,
    q_mul,
    q_normalize,
    q_rotate,
    q_slerp,
)
from videoref3d.motions.retarget import (
    RawSkeletonMotion,
    detect_rig_profile,
    load_rig_profiles,
    retarget_raw_motion,
)
from videoref3d.motions.skeleton import (
    compute_pose_feature,
    extract_heading_yaw_rad,
    forward_kinematics,
)
from videoref3d.motions.store import ClipPairRecord, ClipRecord, MotionStore
from videoref3d.schema.constants import (
    FPS,
    VREF22_CANONICAL_HEIGHT_M,
    VREF22_HIP_HEIGHT_M,
    VREF22_INDEX,
)

_GLB_MAGIC = b"glTF"
_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942

_COMP_DTYPE: dict[int, np.dtype] = {
    5120: np.dtype("<i1"),
    5121: np.dtype("<u1"),
    5122: np.dtype("<i2"),
    5123: np.dtype("<u2"),
    5125: np.dtype("<u4"),
    5126: np.dtype("<f4"),
}
_TYPE_COUNT: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT4": 16,
}

_XBOT_METADATA: dict[str, dict[str, Any]] = {
    "idle": {
        "title": "Idle Standing",
        "category": "idle",
        "summary_en": "Relaxed neutral standing idle breathing loop",
        "summary_zh": "自然放松站立待机循环呼吸动作",
        "tags": ["idle", "stand", "breathing", "loop", "待机", "站立"],
        "is_loopable": True,
    },
    "walk": {
        "title": "Walk Cycle",
        "category": "locomotion",
        "summary_en": "Steady forward walking locomotion cycle",
        "summary_zh": "平稳向前行走步态循环",
        "tags": ["walk", "locomotion", "loop", "行走", "走路", "步伐"],
        "is_loopable": True,
    },
    "run": {
        "title": "Run Cycle",
        "category": "locomotion",
        "summary_en": "Fast forward running sprint locomotion cycle",
        "summary_zh": "快速向前奔跑冲刺循环",
        "tags": ["run", "sprint", "jog", "locomotion", "loop", "奔跑", "跑步", "冲刺"],
        "is_loopable": True,
    },
    "sneak_pose": {
        "title": "Sneak Crouch Pose",
        "category": "idle",
        "summary_en": "Low crouched stealth sneaking stance pose",
        "summary_zh": "低姿下蹲潜行警戒姿态",
        "tags": ["sneak", "crouch", "stealth", "pose", "潜行", "下蹲", "隐蔽"],
        "is_loopable": True,
    },
    "sad_pose": {
        "title": "Sad Slumped Pose",
        "category": "gesture",
        "summary_en": "Downcast slumped head-lowered emotion pose",
        "summary_zh": "低头沮丧悲伤情绪姿态",
        "tags": ["sad", "slump", "emotion", "pose", "悲伤", "沮丧", "低头"],
        "is_loopable": True,
    },
    "agree": {
        "title": "Agree Head Nod",
        "category": "gesture",
        "summary_en": "Affirmative head nod agreement gesture",
        "summary_zh": "点头同意肯定手势动作",
        "tags": ["agree", "nod", "yes", "gesture", "点头", "同意", "肯定"],
        "is_loopable": False,
    },
    "headShake": {
        "title": "Head Shake Disagree",
        "category": "gesture",
        "summary_en": "Side-to-side head shake refusal gesture",
        "summary_zh": "摇头拒绝否定动作",
        "tags": ["headshake", "no", "disagree", "gesture", "摇头", "拒绝", "否定"],
        "is_loopable": False,
    },
}


def _parse_glb(path: Path) -> tuple[dict[str, Any], bytes]:
    data = path.read_bytes()
    if len(data) < 20:
        raise ValueError(f"GLB file too small: {path}")
    magic, version, total_len = struct.unpack_from("<4sII", data, 0)
    if magic != _GLB_MAGIC or version != 2:
        raise ValueError(f"Unsupported GLB header in {path}: magic={magic!r}, version={version}")
    if total_len > len(data):
        raise ValueError(f"Truncated GLB file {path}: header={total_len}, actual={len(data)}")

    offset = 12
    gltf_json: dict[str, Any] | None = None
    bin_buf = b""
    while offset + 8 <= total_len:
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        chunk_data = data[offset + 8 : offset + 8 + chunk_len]
        if chunk_type == _CHUNK_JSON:
            gltf_json = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == _CHUNK_BIN:
            bin_buf = chunk_data
        offset += 8 + chunk_len

    if gltf_json is None:
        raise ValueError(f"Missing JSON chunk in GLB: {path}")
    return gltf_json, bin_buf


def _read_accessor(gltf: dict[str, Any], bin_buf: bytes, accessor_idx: int) -> np.ndarray:
    acc = gltf["accessors"][accessor_idx]
    count = int(acc["count"])
    comp_type = int(acc["componentType"])
    dtype = _COMP_DTYPE[comp_type]
    num_comp = _TYPE_COUNT[acc["type"]]
    bv = gltf["bufferViews"][acc["bufferView"]]
    base_off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    elem_bytes = dtype.itemsize * num_comp
    stride = int(bv.get("byteStride", 0)) or elem_bytes

    if stride == elem_bytes:
        arr = np.frombuffer(bin_buf, dtype=dtype, count=count * num_comp, offset=base_off)
        arr = arr.reshape((count, num_comp)) if num_comp > 1 else arr.copy()
    else:
        raw = np.empty((count, num_comp), dtype=dtype)
        for i in range(count):
            off = base_off + i * stride
            raw[i] = np.frombuffer(bin_buf, dtype=dtype, count=num_comp, offset=off)
        arr = raw[:, 0] if num_comp == 1 else raw

    if acc.get("normalized", False) and np.issubdtype(dtype, np.integer):
        if comp_type == 5120:
            return np.maximum(arr.astype(np.float32) / 127.0, -1.0)
        if comp_type == 5121:
            return arr.astype(np.float32) / 255.0
        if comp_type == 5122:
            return np.maximum(arr.astype(np.float32) / 32767.0, -1.0)
        if comp_type == 5123:
            return arr.astype(np.float32) / 65535.0
    return arr.astype(np.float32, copy=False)


def _node_trs(node: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if "matrix" in node:
        # glTF column-major 4x4 matrix
        m = np.asarray(node["matrix"], dtype=np.float64).reshape((4, 4)).T
        t = m[:3, 3]
        sx = float(np.linalg.norm(m[:3, 0]))
        sy = float(np.linalg.norm(m[:3, 1]))
        sz = float(np.linalg.norm(m[:3, 2]))
        scale = np.array([sx or 1.0, sy or 1.0, sz or 1.0], dtype=np.float64)
        rot_m = m[:3, :3] / scale[np.newaxis, :]
        r = q_from_matrix(rot_m)
        return t, r, scale
    t = np.asarray(node.get("translation", (0.0, 0.0, 0.0)), dtype=np.float64)
    r = q_normalize(np.asarray(node.get("rotation", (0.0, 0.0, 0.0, 1.0)), dtype=np.float64))
    s = np.asarray(node.get("scale", (1.0, 1.0, 1.0)), dtype=np.float64)
    return t, r, s


def _sample_channel(
    times: np.ndarray,
    values: np.ndarray,
    target_times: np.ndarray,
    interpolation: str,
    is_rotation: bool,
) -> np.ndarray:
    k_len = times.shape[0]
    if interpolation == "CUBICSPLINE" and values.shape[0] == 3 * k_len:
        # Extract center spline values (in-tangent, value, out-tangent triplets)
        values = values.reshape((k_len, 3, -1))[:, 1, :]

    if k_len == 1:
        out = np.repeat(values[:1], target_times.shape[0], axis=0)
        return q_normalize(out) if is_rotation else out

    clamped = np.clip(target_times, float(times[0]), float(times[-1]))
    hi = np.clip(np.searchsorted(times, clamped, side="right"), 1, k_len - 1)
    lo = hi - 1

    if interpolation == "STEP":
        # Pick hi only when clamped hits exact final sample
        pick = np.where(clamped >= times[hi], hi, lo)
        out = values[pick]
        return q_normalize(out) if is_rotation else out

    dt = times[hi] - times[lo]
    alpha = np.where(dt > 1e-12, (clamped - times[lo]) / np.where(dt > 1e-12, dt, 1.0), 0.0)
    alpha = np.clip(alpha, 0.0, 1.0)
    if is_rotation:
        return q_slerp(values[lo], values[hi], alpha[:, np.newaxis])
    return (1.0 - alpha[:, np.newaxis]) * values[lo] + alpha[:, np.newaxis] * values[hi]


def extract_xbot_starter_clips(
    xbot_glb: Path | str,
    profiles_dir: Path | str | None = None,
) -> list[MotionClip]:
    """Extract and retarget all built-in animations from ``Xbot.glb`` (pure stdlib + NumPy).

    Handles the ``Armature`` ``scale = 0.01`` ancestor cleanly so extracted ``root_pos``
    heights sit in realistic meters (~0.5–1.2 m), never centimeters (~90 m).
    """
    glb_path = Path(xbot_glb)
    gltf, bin_buf = _parse_glb(glb_path)
    nodes = gltf.get("nodes", [])
    skins = gltf.get("skins", [])
    animations = gltf.get("animations", [])
    if not skins or not animations:
        raise ValueError(f"GLB {glb_path} contains no skinned animations")

    # Map node index -> parent node index
    node_parent: dict[int, int] = {}
    for p_idx, node in enumerate(nodes):
        for c_idx in node.get("children", ()):
            node_parent[int(c_idx)] = p_idx

    joint_nodes: list[int] = [int(j) for j in skins[0]["joints"]]
    joint_set = set(joint_nodes)
    node_to_bone = {n_idx: b_idx for b_idx, n_idx in enumerate(joint_nodes)}

    bone_names = [str(nodes[n_idx].get("name", f"bone_{b_idx}")) for b_idx, n_idx in enumerate(joint_nodes)]
    parent_indices = [
        node_to_bone[node_parent[n_idx]] if node_parent.get(n_idx) in joint_set else -1
        for n_idx in joint_nodes
    ]
    n_bones = len(joint_nodes)

    rest_pos = np.zeros((n_bones, 3), dtype=np.float64)
    rest_rot = q_identity((n_bones,), dtype=np.float64)
    for b_idx, n_idx in enumerate(joint_nodes):
        t, r, _ = _node_trs(nodes[n_idx])
        rest_pos[b_idx] = t
        rest_rot[b_idx] = r

    # Accumulate non-joint ancestor scale/rotation (e.g. Armature scale=[0.01, 0.01, 0.01])
    root_bones = [b for b, p in enumerate(parent_indices) if p == -1]
    root_bone_idx = root_bones[0] if root_bones else 0
    root_scale = 1.0
    ancestor_rot = q_identity((), dtype=np.float64)
    cur = node_parent.get(joint_nodes[root_bone_idx])
    while cur is not None:
        _, a_rot, a_scale = _node_trs(nodes[cur])
        root_scale *= float(np.mean(a_scale))
        ancestor_rot = q_normalize(q_mul(a_rot, ancestor_rot))
        cur = node_parent.get(cur)

    profiles = load_rig_profiles(profiles_dir)
    profile = detect_rig_profile(bone_names, profiles)

    # Apply ancestor rotation to skeleton root if non-identity
    has_ancestor_rot = float(abs(ancestor_rot[3])) < 1.0 - 1e-6

    clips: list[MotionClip] = []
    for anim_idx, anim in enumerate(animations):
        action_name = str(anim.get("name") or f"anim_{anim_idx}")
        samplers = anim.get("samplers", [])
        channels = anim.get("channels", [])

        # Determine animation time bounds
        t_min = float("inf")
        t_max = float("-inf")
        cached_times: dict[int, np.ndarray] = {}
        for ch in channels:
            tgt = ch.get("target", {})
            if "node" not in tgt or int(tgt["node"]) not in node_to_bone:
                continue
            s_idx = int(ch["sampler"])
            inp_acc = int(samplers[s_idx]["input"])
            if inp_acc not in cached_times:
                cached_times[inp_acc] = _read_accessor(gltf, bin_buf, inp_acc).reshape(-1).astype(np.float64)
            ts = cached_times[inp_acc]
            if ts.size:
                t_min = min(t_min, float(ts[0]))
                t_max = max(t_max, float(ts[-1]))

        if not np.isfinite(t_min) or not np.isfinite(t_max):
            t_min, t_max = 0.0, 0.0

        duration = max(0.0, t_max - t_min)
        n_frames = max(2, round(duration * FPS) + 1)
        sample_times = np.linspace(t_min, t_max, n_frames, dtype=np.float64)

        anim_rot = np.repeat(rest_rot[np.newaxis, :, :], n_frames, axis=0)
        anim_root_pos = np.repeat(rest_pos[root_bone_idx : root_bone_idx + 1, :], n_frames, axis=0)

        for ch in channels:
            tgt = ch.get("target", {})
            if "node" not in tgt:
                continue
            n_idx = int(tgt["node"])
            b_idx = node_to_bone.get(n_idx)
            if b_idx is None:
                continue
            path = tgt.get("path")
            if path not in ("rotation", "translation"):
                continue
            if path == "translation" and b_idx != root_bone_idx:
                continue

            samp = samplers[int(ch["sampler"])]
            inp_acc = int(samp["input"])
            out_acc = int(samp["output"])
            ts = cached_times[inp_acc]
            vals = _read_accessor(gltf, bin_buf, out_acc).astype(np.float64)
            interp = str(samp.get("interpolation", "LINEAR"))

            if path == "rotation":
                anim_rot[:, b_idx, :] = _sample_channel(ts, vals, sample_times, interp, is_rotation=True)
            elif path == "translation":
                anim_root_pos = _sample_channel(ts, vals, sample_times, interp, is_rotation=False)

        if has_ancestor_rot:
            rest_rot_use = rest_rot.copy()
            rest_rot_use[root_bone_idx] = q_normalize(q_mul(ancestor_rot, rest_rot_use[root_bone_idx]))
            anim_rot[:, root_bone_idx] = q_normalize(q_mul(ancestor_rot, anim_rot[:, root_bone_idx]))
            anim_root_pos = q_rotate(ancestor_rot, anim_root_pos)
            rest_pos_use = rest_pos.copy()
            rest_pos_use[root_bone_idx] = q_rotate(ancestor_rot, rest_pos_use[root_bone_idx])
        else:
            rest_rot_use = rest_rot
            rest_pos_use = rest_pos

        extra_meta = dict(_XBOT_METADATA.get(action_name, {}))
        extra_meta.setdefault("title", action_name)
        extra_meta.setdefault("category", "idle")
        extra_meta["source"] = glb_path.name
        extra_meta["action_name"] = action_name

        raw = RawSkeletonMotion(
            name=action_name,
            fps=float(FPS),
            bone_names=bone_names,
            parent_indices=parent_indices,
            rest_local_pos=rest_pos_use.astype(np.float32),
            rest_local_rot_xyzw=rest_rot_use.astype(np.float32),
            local_rot_xyzw=anim_rot.astype(np.float32),
            root_pos=anim_root_pos.astype(np.float32),
            root_scale=root_scale,
            source_file=glb_path.name,
            armature_index=0,
            up_axis="Y",
            metadata=extra_meta,
        )
        clip = retarget_raw_motion(raw, profile, target_fps=FPS, clip_id=f"xbot_{action_name}")
        clips.append(clip)

    return clips


# --- Deterministic Python Key-Pose Combat Primitives ---

_PoseDict = dict[str, tuple[float, float, float]]  # joint_name -> (rx, ry, rz) deg (extrinsic xyz)
_Keyframe = tuple[int, tuple[float, float, float], _PoseDict]  # (frame, (x, air_y, z), joint_deg)

_GUARD_POSE: _PoseDict = {
    "Hips": (4.0, -18.0, 0.0),
    "Spine1": (6.0, 6.0, 0.0),
    "Spine2": (6.0, 6.0, 0.0),
    "Chest": (4.0, 6.0, 0.0),
    "Head": (-10.0, 0.0, 0.0),
    "LeftShoulder": (0.0, -12.0, -6.0),
    "LeftArm": (10.0, -52.0, -48.0),
    "LeftForeArm": (0.0, -78.0, 28.0),
    "RightShoulder": (0.0, 12.0, 6.0),
    "RightArm": (12.0, 56.0, 52.0),
    "RightForeArm": (0.0, 86.0, -32.0),
    "LeftLeg": (-22.0, 6.0, -5.0),
    "LeftShin": (32.0, 0.0, 0.0),
    "LeftFoot": (-10.0, 0.0, 0.0),
    "RightLeg": (12.0, -8.0, 6.0),
    "RightShin": (26.0, 0.0, 0.0),
    "RightFoot": (-18.0, 0.0, 0.0),
}


def _merge_pose(base: _PoseDict, overrides: _PoseDict) -> _PoseDict:
    out = dict(base)
    out.update(overrides)
    return out


def _pose_to_quats(pose: _PoseDict) -> np.ndarray:
    rots = q_identity((22,), dtype=np.float64)
    for j_name, (rx, ry, rz) in pose.items():
        idx = VREF22_INDEX[j_name]
        rots[idx] = q_from_euler_xyz(np.deg2rad(np.array([rx, ry, rz], dtype=np.float64)))
    return rots


def _smoothstep(u: float) -> float:
    u_c = max(0.0, min(1.0, u))
    return u_c * u_c * (3.0 - 2.0 * u_c)


def _build_keypose_clip(
    clip_id: str,
    num_frames: int,
    keyframes: list[_Keyframe],
    *,
    hand_pose: str = "fist",
    ground_all_joints: bool = False,
    metadata: dict[str, Any] | None = None,
) -> MotionClip:
    """Build a smooth, grounded, zero-NaN 24 FPS ``MotionClip`` from key-pose definitions."""
    kfs = sorted(keyframes, key=lambda item: item[0])
    kf_frames = [k[0] for k in kfs]
    kf_pos = [np.asarray(k[1], dtype=np.float64) for k in kfs]
    kf_rots = [_pose_to_quats(k[2]) for k in kfs]

    local_rot = q_identity((num_frames, 22), dtype=np.float64)
    xz_pos = np.zeros((num_frames, 2), dtype=np.float64)
    air_y = np.zeros((num_frames,), dtype=np.float64)

    for f in range(num_frames):
        if f <= kf_frames[0]:
            local_rot[f] = kf_rots[0]
            xz_pos[f] = (kf_pos[0][0], kf_pos[0][2])
            air_y[f] = kf_pos[0][1]
        elif f >= kf_frames[-1]:
            local_rot[f] = kf_rots[-1]
            xz_pos[f] = (kf_pos[-1][0], kf_pos[-1][2])
            air_y[f] = kf_pos[-1][1]
        else:
            seg = 0
            while seg + 1 < len(kf_frames) and kf_frames[seg + 1] < f:
                seg += 1
            f0, f1 = kf_frames[seg], kf_frames[seg + 1]
            alpha = _smoothstep((f - f0) / float(max(1, f1 - f0)))
            local_rot[f] = q_slerp(kf_rots[seg], kf_rots[seg + 1], alpha)
            xz_pos[f] = (1.0 - alpha) * np.array([kf_pos[seg][0], kf_pos[seg][2]]) + alpha * np.array(
                [kf_pos[seg + 1][0], kf_pos[seg + 1][2]]
            )
            air_y[f] = (1.0 - alpha) * kf_pos[seg][1] + alpha * kf_pos[seg + 1][1]

    # Ground each frame cleanly via FK, then add requested airtime lift
    root_pos = np.zeros((num_frames, 3), dtype=np.float64)
    root_pos[:, 0] = xz_pos[:, 0] - xz_pos[0, 0]
    root_pos[:, 1] = VREF22_HIP_HEIGHT_M
    root_pos[:, 2] = xz_pos[:, 1] - xz_pos[0, 1]

    wpos_tmp, _ = forward_kinematics(root_pos.astype(np.float32), local_rot.astype(np.float32))
    foot_ids = [
        VREF22_INDEX["LeftFoot"],
        VREF22_INDEX["RightFoot"],
        VREF22_INDEX["LeftToeBase"],
        VREF22_INDEX["RightToeBase"],
    ]
    if ground_all_joints:
        min_y = wpos_tmp[:, :, 1].min(axis=1)
        target_floor = 0.03
    else:
        min_y = wpos_tmp[:, foot_ids, 1].min(axis=1)
        target_floor = 0.012

    root_pos[:, 1] += (target_floor - min_y) + air_y
    # Hard safety guard so no joint sinks below Y=0 even during deep crouches/kicks
    wpos_chk, _ = forward_kinematics(root_pos.astype(np.float32), local_rot.astype(np.float32))
    deepest = wpos_chk[:, :, 1].min(axis=1)
    root_pos[:, 1] += np.maximum(0.0, 0.01 - deepest)

    rot_f32 = q_normalize(local_rot).astype(np.float32)
    pos_f32 = root_pos.astype(np.float32)
    wpos_final, _ = forward_kinematics(pos_f32, rot_f32)
    foot_contact = compute_foot_contact(wpos_final, fps=FPS)
    entry_feat = compute_pose_feature(pos_f32, rot_f32, 0, fps=FPS)
    exit_feat = compute_pose_feature(pos_f32, rot_f32, num_frames - 1, fps=FPS)

    disp_xz = float(np.hypot(pos_f32[-1, 0] - pos_f32[0, 0], pos_f32[-1, 2] - pos_f32[0, 2]))
    yaw0 = float(extract_heading_yaw_rad(rot_f32[0, 0]))
    yaw1 = float(extract_heading_yaw_rad(rot_f32[-1, 0]))
    delta_yaw = float(np.rad2deg((yaw1 - yaw0 + np.pi) % (2.0 * np.pi) - np.pi))

    both_off = (foot_contact[:, 0] == 0) & (foot_contact[:, 1] == 0)
    max_air_run = 0
    cur_run = 0
    for off in both_off.tolist():
        if off:
            cur_run += 1
            max_air_run = max(max_air_run, cur_run)
        else:
            cur_run = 0

    meta = dict(metadata or {})
    meta.setdefault("motion_type", "root_motion" if disp_xz > 0.25 else "in_place")
    meta["displacement_xz"] = round(disp_xz, 4)
    meta["delta_yaw_deg"] = round(delta_yaw, 2)
    meta.setdefault("has_airtime", max_air_run >= 4 or float(air_y.max()) > 0.12)
    meta["source"] = "builtin_primitive"

    return MotionClip(
        clip_id=clip_id,
        fps=FPS,
        local_rot_xyzw=rot_f32,
        root_pos=pos_f32,
        foot_contact=foot_contact,
        entry_feat=entry_feat,
        exit_feat=exit_feat,
        source_hip_height_m=VREF22_HIP_HEIGHT_M,
        source_height_m=VREF22_CANONICAL_HEIGHT_M,
        hand_pose=hand_pose,
        metadata=meta,
    )


def _compute_pair_alignment(
    atk: MotionClip,
    dfn: MotionClip,
    hit_frame: int,
    bone_a: str,
    bone_b: str,
    target_gap_z: float = 0.06,
) -> tuple[float, float, float, float]:
    """Compute realistic facing relative spawn ``(rel_dx, rel_dz, 180.0, min_dist_m)`` via FK."""
    awp, _ = forward_kinematics(atk.root_pos, atk.local_rot_xyzw)
    dwp, _ = forward_kinematics(dfn.root_pos, dfn.local_rot_xyzw)
    pa = awp[hit_frame, VREF22_INDEX[bone_a]].astype(np.float64)
    pb_local = dwp[hit_frame, VREF22_INDEX[bone_b]].astype(np.float64)
    # Rotating defender by 180 deg around +Y maps (x, y, z) -> (-x, y, -z)
    pb_rot = np.array([-pb_local[0], pb_local[1], -pb_local[2]], dtype=np.float64)
    rel_dx = float(np.clip(pa[0] - pb_rot[0], -0.45, 0.45))
    rel_dz = float(max(0.70, (pa[2] + target_gap_z) - pb_rot[2]))
    pb_world = pb_rot + np.array([rel_dx, 0.0, rel_dz], dtype=np.float64)
    min_dist = float(np.linalg.norm(pa - pb_world))
    return round(rel_dx, 4), round(rel_dz, 4), 180.0, round(min_dist, 4)


def build_builtin_combat_primitives() -> tuple[list[MotionClip], list[dict[str, Any]]]:
    """Build the 12 deterministic Python key-pose combat primitives (7 solo + 5 paired = 17 clips).

    Returns:
        ``(clips, pairs)`` where each pair dict in ``pairs`` references real
        ``*_atk`` and ``*_def`` ``clip_id`` entries in ``clips``.
    """
    clips: list[MotionClip] = []
    pairs: list[dict[str, Any]] = []

    # 1. combat_guard (solo, loopable)
    guard_bob = _merge_pose(
        _GUARD_POSE,
        {
            "LeftLeg": (-28.0, 6.0, -5.0),
            "LeftShin": (42.0, 0.0, 0.0),
            "RightLeg": (8.0, -8.0, 6.0),
            "RightShin": (36.0, 0.0, 0.0),
            "Spine1": (8.0, 6.0, 0.0),
        },
    )
    clips.append(
        _build_keypose_clip(
            "combat_guard",
            48,
            [(0, (0, 0, 0), _GUARD_POSE), (24, (0, 0, 0), guard_bob), (47, (0, 0, 0), _GUARD_POSE)],
            hand_pose="fist",
            metadata={
                "title": "Combat Guard Stance",
                "category": "idle",
                "summary_en": "Martial arts fighting guard stance with hands raised and subtle bob",
                "summary_zh": "格斗防御站姿双手举拳护头微幅律动",
                "tags": ["combat", "guard", "stance", "idle", "boxing", "格斗", "防御", "站姿", "架势"],
                "is_loopable": True,
            },
        )
    )

    # 2. step_in (solo, root_motion +0.85 m)
    step_in_mid = _merge_pose(
        _GUARD_POSE,
        {
            "Spine1": (12.0, 4.0, 0.0),
            "LeftLeg": (-42.0, 4.0, -4.0),
            "LeftShin": (48.0, 0.0, 0.0),
            "RightLeg": (24.0, -6.0, 4.0),
            "RightShin": (18.0, 0.0, 0.0),
        },
    )
    clips.append(
        _build_keypose_clip(
            "step_in",
            24,
            [(0, (0, 0, 0), _GUARD_POSE), (12, (0, 0, 0.45), step_in_mid), (23, (0, 0, 0.85), _GUARD_POSE)],
            hand_pose="fist",
            metadata={
                "title": "Step In Advance",
                "category": "locomotion",
                "summary_en": "Quick combat forward step closing distance in guard",
                "summary_zh": "格斗垫步上前拉近距离",
                "tags": ["step", "advance", "dash", "approach", "forward", "垫步", "上前", "逼近", "突进"],
            },
        )
    )

    # 3. step_back (solo, root_motion -0.75 m)
    step_back_mid = _merge_pose(
        _GUARD_POSE,
        {
            "Spine1": (-4.0, 6.0, 0.0),
            "LeftLeg": (18.0, 4.0, -4.0),
            "LeftShin": (20.0, 0.0, 0.0),
            "RightLeg": (-32.0, -6.0, 6.0),
            "RightShin": (46.0, 0.0, 0.0),
        },
    )
    clips.append(
        _build_keypose_clip(
            "step_back",
            24,
            [(0, (0, 0, 0), _GUARD_POSE), (12, (0, 0, -0.40), step_back_mid), (23, (0, 0, -0.75), _GUARD_POSE)],
            hand_pose="fist",
            metadata={
                "title": "Step Back Retreat",
                "category": "locomotion",
                "summary_en": "Defensive backward step creating distance in guard",
                "summary_zh": "防御后撤步拉开距离",
                "tags": ["step", "back", "retreat", "disengage", "后撤", "后退", "拉开距离"],
            },
        )
    )

    # 4. dodge_weave (solo)
    weave_left = _merge_pose(
        _GUARD_POSE,
        {
            "Hips": (12.0, -25.0, 8.0),
            "Spine1": (22.0, 8.0, 14.0),
            "Spine2": (16.0, 6.0, 10.0),
            "LeftLeg": (-46.0, 8.0, -8.0),
            "LeftShin": (68.0, 0.0, 0.0),
            "RightLeg": (-22.0, -10.0, 12.0),
            "RightShin": (58.0, 0.0, 0.0),
        },
    )
    weave_right = _merge_pose(
        _GUARD_POSE,
        {
            "Hips": (10.0, 16.0, -8.0),
            "Spine1": (16.0, -8.0, -14.0),
            "Spine2": (12.0, -6.0, -10.0),
            "LeftLeg": (-30.0, 6.0, -6.0),
            "LeftShin": (50.0, 0.0, 0.0),
            "RightLeg": (-34.0, -6.0, 8.0),
            "RightShin": (54.0, 0.0, 0.0),
        },
    )
    clips.append(
        _build_keypose_clip(
            "dodge_weave",
            30,
            [
                (0, (0, 0, 0), _GUARD_POSE),
                (10, (0.22, 0, -0.05), weave_left),
                (20, (-0.18, 0, 0.05), weave_right),
                (29, (0, 0, 0), _GUARD_POSE),
            ],
            hand_pose="fist",
            metadata={
                "title": "Dodge Slip Weave",
                "category": "dodge",
                "summary_en": "Boxing duck slip and lateral weave evading a high strike",
                "summary_zh": "拳击下潜摇闪侧身躲避上段攻击",
                "tags": ["dodge", "weave", "slip", "duck", "evade", "闪避", "摇闪", "躲避", "下潜"],
            },
        )
    )

    # 5. sprint_stop (solo, root_motion +1.4 m)
    sprint_lean = _merge_pose(
        _GUARD_POSE,
        {
            "Hips": (18.0, 0.0, 0.0),
            "Spine1": (14.0, 0.0, 0.0),
            "LeftArm": (0.0, -35.0, -62.0),
            "RightArm": (0.0, 35.0, 62.0),
            "LeftLeg": (-48.0, 0.0, 0.0),
            "LeftShin": (52.0, 0.0, 0.0),
            "RightLeg": (34.0, 0.0, 0.0),
            "RightShin": (40.0, 0.0, 0.0),
        },
    )
    brake_pose = _merge_pose(
        _GUARD_POSE,
        {
            "Hips": (-10.0, -14.0, 0.0),
            "Spine1": (-8.0, 6.0, 0.0),
            "LeftLeg": (-46.0, 4.0, -6.0),
            "LeftShin": (26.0, 0.0, 0.0),
            "LeftFoot": (-18.0, 0.0, 0.0),
            "RightLeg": (8.0, -6.0, 8.0),
            "RightShin": (58.0, 0.0, 0.0),
        },
    )
    clips.append(
        _build_keypose_clip(
            "sprint_stop",
            30,
            [
                (0, (0, 0, 0), sprint_lean),
                (14, (0, 0, 0.95), brake_pose),
                (22, (0, 0, 1.32), brake_pose),
                (29, (0, 0, 1.40), _GUARD_POSE),
            ],
            hand_pose="relaxed",
            metadata={
                "title": "Sprint Skid Stop",
                "category": "locomotion",
                "summary_en": "Fast sprint decelerating hard into a braced combat stop",
                "summary_zh": "高速冲刺急停滑步刹停进入戒备",
                "tags": ["sprint", "stop", "brake", "skid", "run", "冲刺", "急停", "刹停", "滑步"],
            },
        )
    )

    # 6. knockback_fall (solo, root_motion -1.1 m, falls onto back)
    hit_recoil = _merge_pose(
        _GUARD_POSE,
        {
            "Hips": (-22.0, 0.0, 0.0),
            "Spine1": (-16.0, 0.0, 0.0),
            "Chest": (-14.0, 0.0, 0.0),
            "Head": (-18.0, 0.0, 0.0),
            "LeftArm": (0.0, -15.0, -18.0),
            "LeftForeArm": (0.0, -25.0, 0.0),
            "RightArm": (0.0, 15.0, 18.0),
            "RightForeArm": (0.0, 25.0, 0.0),
            "LeftLeg": (-18.0, 0.0, -10.0),
            "RightLeg": (-12.0, 0.0, 10.0),
        },
    )
    fall_mid = _merge_pose(
        hit_recoil,
        {
            "Hips": (-58.0, 0.0, 0.0),
            "Spine1": (-12.0, 0.0, 0.0),
            "LeftLeg": (-30.0, 0.0, -14.0),
            "LeftShin": (38.0, 0.0, 0.0),
            "RightLeg": (-20.0, 0.0, 14.0),
            "RightShin": (28.0, 0.0, 0.0),
        },
    )
    supine_pose: _PoseDict = {
        "Hips": (-86.0, 0.0, 0.0),
        "Spine1": (4.0, 0.0, 0.0),
        "Spine2": (2.0, 0.0, 0.0),
        "Chest": (2.0, 0.0, 0.0),
        "Head": (12.0, 6.0, 0.0),
        "LeftArm": (0.0, -10.0, -40.0),
        "LeftForeArm": (0.0, -18.0, 0.0),
        "RightArm": (0.0, 10.0, 40.0),
        "RightForeArm": (0.0, 18.0, 0.0),
        "LeftLeg": (-8.0, 0.0, -10.0),
        "LeftShin": (14.0, 0.0, 0.0),
        "RightLeg": (-6.0, 0.0, 10.0),
        "RightShin": (10.0, 0.0, 0.0),
    }
    clips.append(
        _build_keypose_clip(
            "knockback_fall",
            42,
            [
                (0, (0, 0, 0), _GUARD_POSE),
                (9, (0, 0.14, -0.35), hit_recoil),
                (20, (0, 0.10, -0.82), fall_mid),
                (30, (0, 0.0, -1.06), supine_pose),
                (41, (0, 0.0, -1.10), supine_pose),
            ],
            hand_pose="open",
            ground_all_joints=True,
            metadata={
                "title": "Knockback Fall Down",
                "category": "combat_fall",
                "summary_en": "Heavy impact knockback falling backward onto the floor",
                "summary_zh": "重击击飞向后摔倒倒地",
                "tags": ["knockback", "fall", "knockdown", "hit", "ground", "击飞", "倒地", "摔倒", "击倒"],
            },
        )
    )

    # 7. getup (solo, rises from supine to guard)
    situp_pose = _merge_pose(
        supine_pose,
        {
            "Hips": (-40.0, 0.0, 0.0),
            "Spine1": (24.0, 0.0, 0.0),
            "Spine2": (18.0, 0.0, 0.0),
            "LeftArm": (0.0, -45.0, -60.0),
            "RightArm": (0.0, 45.0, 60.0),
            "LeftLeg": (-55.0, 0.0, -8.0),
            "LeftShin": (82.0, 0.0, 0.0),
            "RightLeg": (-45.0, 0.0, 8.0),
            "RightShin": (76.0, 0.0, 0.0),
        },
    )
    crouch_rise = _merge_pose(
        _GUARD_POSE,
        {
            "Hips": (18.0, -10.0, 0.0),
            "Spine1": (20.0, 4.0, 0.0),
            "LeftLeg": (-62.0, 6.0, -8.0),
            "LeftShin": (92.0, 0.0, 0.0),
            "RightLeg": (-48.0, -6.0, 8.0),
            "RightShin": (84.0, 0.0, 0.0),
        },
    )
    clips.append(
        _build_keypose_clip(
            "getup",
            48,
            [
                (0, (0, 0, 0), supine_pose),
                (16, (0, 0, 0.08), situp_pose),
                (31, (0, 0, 0.16), crouch_rise),
                (47, (0, 0, 0.18), _GUARD_POSE),
            ],
            hand_pose="relaxed",
            ground_all_joints=True,
            metadata={
                "title": "Get Up Stand Recovery",
                "category": "getup",
                "summary_en": "Recovering from lying on the floor up through crouch to combat guard",
                "summary_zh": "从倒地仰卧撑地起身恢复格斗站姿",
                "tags": ["getup", "stand", "recover", "rise", "起身", "爬起", "恢复", "站起"],
            },
        )
    )

    def _register_pair(
        pair_id: str,
        atk_clip: MotionClip,
        dfn_clip: MotionClip,
        hit_frame: int,
        bone_a: str,
        bone_b: str,
        title: str,
        summary_en: str,
        summary_zh: str,
        tags: list[str],
        target_gap_z: float = 0.06,
    ) -> None:
        rel_dx, rel_dz, rel_dyaw, min_dist = _compute_pair_alignment(
            atk_clip, dfn_clip, hit_frame, bone_a, bone_b, target_gap_z=target_gap_z
        )
        atk_clip.metadata["pair_id"] = pair_id
        atk_clip.metadata["role"] = "attacker"
        atk_clip.metadata["strike_candidates"] = [hit_frame]
        dfn_clip.metadata["pair_id"] = pair_id
        dfn_clip.metadata["role"] = "defender"
        clips.append(atk_clip)
        clips.append(dfn_clip)
        pairs.append(
            {
                "pair_id": pair_id,
                "attacker_clip_id": atk_clip.clip_id,
                "defender_clip_id": dfn_clip.clip_id,
                "rel_dx": rel_dx,
                "rel_dz": rel_dz,
                "rel_dyaw_deg": rel_dyaw,
                "hit_frame": hit_frame,
                "bone_a": bone_a,
                "bone_b": bone_b,
                "min_dist_m": min_dist,
                "category": "paired_strike",
                "title": title,
                "summary_en": summary_en,
                "summary_zh": summary_zh,
                "tags": tags,
                "source": "builtin_primitive",
            }
        )

    # 8. pair_jab_vs_parry (36f, hit=14, LeftHand vs RightForeArm)
    jab_wind = _merge_pose(_GUARD_POSE, {"Chest": (4.0, 14.0, 0.0), "LeftArm": (6.0, -40.0, -52.0)})
    jab_hit = _merge_pose(
        _GUARD_POSE,
        {
            "Hips": (6.0, -26.0, 0.0),
            "Spine2": (6.0, -4.0, 0.0),
            "Chest": (4.0, -8.0, 0.0),
            "LeftShoulder": (0.0, -12.0, 4.0),
            "LeftArm": (0.0, -46.0, 12.0),
            "LeftForeArm": (0.0, -6.0, 0.0),
            "LeftLeg": (-32.0, 6.0, -4.0),
            "LeftShin": (40.0, 0.0, 0.0),
        },
    )
    parry_hit = _merge_pose(
        _GUARD_POSE,
        {
            "Chest": (2.0, -14.0, 0.0),
            "RightShoulder": (0.0, 18.0, 6.0),
            "RightArm": (0.0, 74.0, 8.0),
            "RightForeArm": (0.0, 48.0, -16.0),
        },
    )
    _register_pair(
        "pair_jab_vs_parry",
        _build_keypose_clip(
            "pair_jab_vs_parry_atk",
            36,
            [(0, (0, 0, 0), _GUARD_POSE), (6, (0, 0, 0.06), jab_wind), (14, (0, 0, 0.28), jab_hit), (22, (0, 0, 0.18), jab_wind), (35, (0, 0, 0.05), _GUARD_POSE)],
            hand_pose="fist",
            metadata={
                "title": "Left Jab Punch (Attacker)",
                "category": "combat_punch",
                "summary_en": "Fast left straight jab punch attacking opponent guard",
                "summary_zh": "快速左刺拳直击对手防守",
                "tags": ["jab", "punch", "strike", "parry", "paired", "刺拳", "直拳", "出拳", "招架"],
            },
        ),
        _build_keypose_clip(
            "pair_jab_vs_parry_def",
            36,
            [(0, (0, 0, 0), _GUARD_POSE), (14, (0, 0, -0.06), parry_hit), (24, (0, 0, -0.04), _GUARD_POSE), (35, (0, 0, 0), _GUARD_POSE)],
            hand_pose="open",
            metadata={
                "title": "Right Forearm Parry (Defender)",
                "category": "combat_block",
                "summary_en": "Defensive right hand parry deflecting incoming left jab",
                "summary_zh": "右手招架拍挡化解来袭刺拳",
                "tags": ["parry", "block", "defend", "jab", "paired", "招架", "格挡", "防守", "刺拳"],
            },
        ),
        hit_frame=14,
        bone_a="LeftHand",
        bone_b="RightForeArm",
        title="Jab vs Parry",
        summary_en="Paired fast left jab deflected by right forearm parry",
        summary_zh="双人配对左刺拳对右手招架格挡",
        tags=["jab", "punch", "parry", "block", "boxing", "paired", "刺拳", "招架", "格挡", "出拳"],
    )

    # 9. pair_cross_vs_stagger (42f, hit=16, RightHand vs Head)
    cross_wind = _merge_pose(_GUARD_POSE, {"Hips": (6.0, -34.0, 0.0), "Chest": (4.0, -18.0, 0.0), "RightArm": (6.0, 22.0, 44.0)})
    cross_hit = _merge_pose(
        _GUARD_POSE,
        {
            "Hips": (6.0, 18.0, 0.0),
            "Spine1": (4.0, 10.0, 0.0),
            "Spine2": (4.0, 10.0, 0.0),
            "Chest": (4.0, 12.0, 0.0),
            "RightShoulder": (0.0, 14.0, -4.0),
            "RightArm": (0.0, 32.0, -22.0),
            "RightForeArm": (0.0, 4.0, 0.0),
            "LeftArm": (10.0, -64.0, -56.0),
            "LeftLeg": (-36.0, 6.0, -4.0),
            "LeftShin": (46.0, 0.0, 0.0),
        },
    )
    stagger_pose = _merge_pose(
        _GUARD_POSE,
        {
            "Hips": (-12.0, 14.0, 0.0),
            "Spine1": (-14.0, 8.0, 0.0),
            "Chest": (-14.0, 10.0, 0.0),
            "Head": (-28.0, 22.0, 10.0),
            "LeftArm": (0.0, -28.0, -32.0),
            "RightArm": (0.0, 24.0, 32.0),
        },
    )
    _register_pair(
        "pair_cross_vs_stagger",
        _build_keypose_clip(
            "pair_cross_vs_stagger_atk",
            42,
            [(0, (0, 0, 0), _GUARD_POSE), (7, (0, 0, 0.05), cross_wind), (16, (0, 0, 0.42), cross_hit), (28, (0, 0, 0.30), _GUARD_POSE), (41, (0, 0, 0.16), _GUARD_POSE)],
            hand_pose="fist",
            metadata={
                "title": "Heavy Right Cross Punch (Attacker)",
                "category": "combat_punch",
                "summary_en": "Power right cross punch stepping into target head",
                "summary_zh": "重击右直拳交叉拳击中对手头部",
                "tags": ["cross", "punch", "heavy", "straight", "strike", "paired", "直拳", "重拳", "出拳", "命中"],
            },
        ),
        _build_keypose_clip(
            "pair_cross_vs_stagger_def",
            42,
            [(0, (0, 0, 0), _GUARD_POSE), (15, (0, 0, 0), _GUARD_POSE), (21, (0, 0, -0.34), stagger_pose), (31, (0, 0, -0.45), stagger_pose), (41, (0, 0, -0.42), _GUARD_POSE)],
            hand_pose="open",
            metadata={
                "title": "Head Hit Stagger Reaction (Defender)",
                "category": "combat_hit",
                "summary_en": "Recoil stagger backward after taking a heavy right cross",
                "summary_zh": "面部受击向后踉跄硬直反应",
                "tags": ["stagger", "hit", "recoil", "reaction", "paired", "受击", "踉跄", "硬直"],
            },
        ),
        hit_frame=16,
        bone_a="RightHand",
        bone_b="Head",
        title="Cross vs Stagger",
        summary_en="Paired heavy right cross punch sending defender into stagger recoil",
        summary_zh="双人配对重击右直拳命中对手踉跄受击",
        tags=["cross", "punch", "stagger", "hit", "knockback", "paired", "直拳", "重拳", "受击", "踉跄"],
    )

    # 10. pair_roundhouse_vs_block (48f, hit=20, RightFoot vs LeftForeArm)
    rh_chamber = _merge_pose(
        _GUARD_POSE,
        {
            "Hips": (0.0, 42.0, -14.0),
            "Spine1": (0.0, -12.0, -10.0),
            "RightLeg": (-74.0, -24.0, 26.0),
            "RightShin": (92.0, 0.0, 0.0),
            "LeftLeg": (-8.0, 12.0, 0.0),
            "LeftShin": (12.0, 0.0, 0.0),
        },
    )
    rh_hit = _merge_pose(
        _GUARD_POSE,
        {
            "Hips": (-6.0, 56.0, -22.0),
            "Spine1": (-4.0, -18.0, -16.0),
            "Chest": (0.0, -18.0, -10.0),
            "LeftArm": (0.0, -48.0, -56.0),
            "RightArm": (0.0, 38.0, 62.0),
            "RightLeg": (-114.0, -14.0, 20.0),
            "RightShin": (6.0, 0.0, 0.0),
            "RightFoot": (22.0, 0.0, 0.0),
            "LeftLeg": (-4.0, 16.0, 4.0),
            "LeftShin": (8.0, 0.0, 0.0),
        },
    )
    block_brace = _merge_pose(
        _GUARD_POSE,
        {
            "Hips": (10.0, -12.0, 0.0),
            "Spine1": (12.0, -10.0, -8.0),
            "Chest": (10.0, -10.0, -6.0),
            "LeftShoulder": (0.0, -22.0, 8.0),
            "LeftArm": (16.0, -68.0, -12.0),
            "LeftForeArm": (0.0, -96.0, 52.0),
            "RightArm": (14.0, 66.0, 34.0),
            "RightForeArm": (0.0, 92.0, -42.0),
            "LeftLeg": (-32.0, 8.0, -8.0),
            "LeftShin": (46.0, 0.0, 0.0),
            "RightLeg": (18.0, -10.0, 10.0),
            "RightShin": (38.0, 0.0, 0.0),
        },
    )
    _register_pair(
        "pair_roundhouse_vs_block",
        _build_keypose_clip(
            "pair_roundhouse_vs_block_atk",
            48,
            [(0, (0, 0, 0), _GUARD_POSE), (10, (0, 0, 0.14), rh_chamber), (20, (0, 0, 0.34), rh_hit), (31, (0, 0, 0.24), rh_chamber), (47, (0, 0, 0.12), _GUARD_POSE)],
            hand_pose="fist",
            metadata={
                "title": "High Roundhouse Kick (Attacker)",
                "category": "combat_kick",
                "summary_en": "Snapping right high roundhouse kick spinning hips into target",
                "summary_zh": "高段右回旋踢鞭腿甩胯横踢",
                "tags": ["roundhouse", "kick", "high", "spin", "block", "paired", "回旋踢", "鞭腿", "高踢", "踢击"],
            },
        ),
        _build_keypose_clip(
            "pair_roundhouse_vs_block_def",
            48,
            [(0, (0, 0, 0), _GUARD_POSE), (17, (0, 0, -0.02), block_brace), (24, (0, 0, -0.22), block_brace), (47, (0, 0, -0.18), _GUARD_POSE)],
            hand_pose="fist",
            metadata={
                "title": "Braced Guard Block (Defender)",
                "category": "combat_block",
                "summary_en": "Two-arm braced high guard block absorbing roundhouse kick",
                "summary_zh": "双臂紧抱高段格挡架住回旋踢",
                "tags": ["block", "guard", "defend", "roundhouse", "kick", "paired", "格挡", "防守", "架挡", "回旋踢"],
            },
        ),
        hit_frame=20,
        bone_a="RightFoot",
        bone_b="LeftForeArm",
        title="Roundhouse Kick vs Block",
        summary_en="Paired high roundhouse kick met by braced forearm guard block",
        summary_zh="双人配对高段回旋踢鞭腿对双臂格挡",
        tags=["roundhouse", "kick", "high", "block", "guard", "paired", "回旋踢", "鞭腿", "格挡", "踢击"],
    )

    # 11. pair_flying_kick_vs_block (54f, hit=24, RightFoot vs LeftForeArm, airborne!)
    jump_prep = _merge_pose(
        _GUARD_POSE,
        {
            "Hips": (18.0, 0.0, 0.0),
            "Spine1": (16.0, 0.0, 0.0),
            "LeftLeg": (-52.0, 4.0, -4.0),
            "LeftShin": (74.0, 0.0, 0.0),
            "RightLeg": (-44.0, -4.0, 4.0),
            "RightShin": (68.0, 0.0, 0.0),
        },
    )
    fly_kick_hit = _merge_pose(
        _GUARD_POSE,
        {
            "Hips": (-18.0, 14.0, -8.0),
            "Spine1": (-8.0, -6.0, 0.0),
            "Chest": (4.0, -8.0, 0.0),
            "Head": (12.0, 0.0, 0.0),
            "LeftArm": (0.0, -42.0, -34.0),
            "LeftForeArm": (0.0, -68.0, 20.0),
            "RightArm": (0.0, 26.0, 32.0),
            "RightForeArm": (0.0, 56.0, -18.0),
            "RightLeg": (-86.0, 0.0, 4.0),
            "RightShin": (4.0, 0.0, 0.0),
            "RightFoot": (16.0, 0.0, 0.0),
            "LeftLeg": (-62.0, 8.0, -10.0),
            "LeftShin": (108.0, 0.0, 0.0),
        },
    )
    heavy_block = _merge_pose(
        block_brace,
        {
            "Hips": (-8.0, -10.0, 0.0),
            "Spine1": (-6.0, -8.0, 0.0),
            "LeftArm": (14.0, -76.0, -4.0),
            "LeftForeArm": (0.0, -90.0, 38.0),
            "RightArm": (14.0, 74.0, 12.0),
            "RightForeArm": (0.0, 90.0, -38.0),
        },
    )
    _register_pair(
        "pair_flying_kick_vs_block",
        _build_keypose_clip(
            "pair_flying_kick_vs_block_atk",
            54,
            [
                (0, (0, 0.0, 0.0), _GUARD_POSE),
                (9, (0, 0.0, 0.25), jump_prep),
                (17, (0, 0.36, 0.72), fly_kick_hit),
                (24, (0, 0.50, 1.15), fly_kick_hit),
                (34, (0, 0.22, 1.38), jump_prep),
                (42, (0, 0.0, 1.48), jump_prep),
                (53, (0, 0.0, 1.52), _GUARD_POSE),
            ],
            hand_pose="fist",
            metadata={
                "title": "Flying Jump Kick (Attacker)",
                "category": "combat_kick",
                "summary_en": "Airborne flying jump kick launching forward into defender guard",
                "summary_zh": "腾空飞踢凌空前踹踢向对手格挡",
                "tags": ["flying", "jump", "kick", "aerial", "air", "block", "paired", "飞踢", "腾空", "跳踢", "格挡"],
                "has_airtime": True,
            },
        ),
        _build_keypose_clip(
            "pair_flying_kick_vs_block_def",
            54,
            [
                (0, (0, 0, 0), _GUARD_POSE),
                (19, (0, 0, -0.02), block_brace),
                (24, (0, 0, -0.08), heavy_block),
                (34, (0, 0, -0.44), heavy_block),
                (44, (0, 0, -0.50), block_brace),
                (53, (0, 0, -0.48), _GUARD_POSE),
            ],
            hand_pose="fist",
            metadata={
                "title": "Heavy Cross-Arm Block (Defender)",
                "category": "combat_block",
                "summary_en": "Braced cross-arm block sliding back from a flying kick impact",
                "summary_zh": "双臂交叉重格挡硬抗飞踢后滑步",
                "tags": ["block", "guard", "flying", "kick", "brace", "paired", "格挡", "防守", "飞踢", "架挡"],
            },
        ),
        hit_frame=24,
        bone_a="RightFoot",
        bone_b="LeftForeArm",
        title="Flying Kick vs Block",
        summary_en="Paired airborne flying kick met by heavy cross-arm guard block",
        summary_zh="双人配对腾空飞踢对双臂重格挡",
        tags=["flying", "jump", "kick", "block", "guard", "aerial", "paired", "飞踢", "格挡", "腾空", "踢击"],
    )

    # 12. pair_low_sweep_vs_hop (48f, hit=20, RightFoot vs LeftShin, defender hops!)
    sweep_drop = _merge_pose(
        _GUARD_POSE,
        {
            "Hips": (26.0, 22.0, 0.0),
            "Spine1": (24.0, -10.0, 0.0),
            "LeftArm": (0.0, -28.0, -68.0),
            "RightArm": (0.0, 28.0, 56.0),
            "LeftLeg": (-82.0, 14.0, -10.0),
            "LeftShin": (118.0, 0.0, 0.0),
            "RightLeg": (-62.0, -28.0, 32.0),
            "RightShin": (12.0, 0.0, 0.0),
        },
    )
    sweep_hit = _merge_pose(
        sweep_drop,
        {
            "Hips": (24.0, 36.0, -8.0),
            "Spine1": (18.0, -16.0, 0.0),
            "RightLeg": (-92.0, -8.0, 12.0),
            "RightShin": (6.0, 0.0, 0.0),
        },
    )
    hop_tuck = _merge_pose(
        _GUARD_POSE,
        {
            "Hips": (8.0, -10.0, 0.0),
            "LeftLeg": (-42.0, 4.0, -6.0),
            "LeftShin": (62.0, 0.0, 0.0),
            "RightLeg": (-40.0, -4.0, 6.0),
            "RightShin": (60.0, 0.0, 0.0),
        },
    )
    _register_pair(
        "pair_low_sweep_vs_hop",
        _build_keypose_clip(
            "pair_low_sweep_vs_hop_atk",
            48,
            [(0, (0, 0, 0), _GUARD_POSE), (10, (0, 0, 0.18), sweep_drop), (20, (0, 0, 0.32), sweep_hit), (34, (0, 0, 0.24), sweep_drop), (47, (0, 0, 0.14), _GUARD_POSE)],
            hand_pose="fist",
            metadata={
                "title": "Low Leg Sweep Kick (Attacker)",
                "category": "combat_kick",
                "summary_en": "Crouching spinning low leg sweep targeting opponent ankles",
                "summary_zh": "低姿下蹲扫腿横扫对手下盘",
                "tags": ["sweep", "low", "kick", "crouch", "hop", "paired", "扫腿", "扫堂腿", "低踢", "下盘"],
            },
        ),
        _build_keypose_clip(
            "pair_low_sweep_vs_hop_def",
            48,
            [(0, (0, 0.0, 0), _GUARD_POSE), (11, (0, 0.0, 0), jump_prep), (20, (0, 0.22, -0.04), hop_tuck), (31, (0, 0.0, -0.08), jump_prep), (47, (0, 0.0, -0.06), _GUARD_POSE)],
            hand_pose="fist",
            metadata={
                "title": "Evade Hop Jump (Defender)",
                "category": "dodge",
                "summary_en": "Vertical tuck hop jumping cleanly over a low leg sweep",
                "summary_zh": "收腿纵跳躲避低姿扫腿攻击",
                "tags": ["hop", "jump", "dodge", "evade", "sweep", "paired", "跳跃", "躲避", "闪避", "扫腿"],
                "has_airtime": True,
            },
        ),
        hit_frame=20,
        bone_a="RightFoot",
        bone_b="LeftFoot",
        title="Low Sweep vs Hop",
        summary_en="Paired crouching low leg sweep evaded by vertical tuck hop",
        summary_zh="双人配对低姿扫堂腿对收腿跳起躲避",
        tags=["sweep", "low", "kick", "hop", "jump", "dodge", "paired", "扫腿", "扫堂腿", "跳跃", "躲避"],
    )

    return clips, pairs


def _clip_to_record(clip: MotionClip, rel_file_path: str) -> ClipRecord:
    meta = clip.metadata
    disp = float(
        meta.get(
            "displacement_xz",
            float(
                np.hypot(
                    clip.root_pos[-1, 0] - clip.root_pos[0, 0],
                    clip.root_pos[-1, 2] - clip.root_pos[0, 2],
                )
            )
            if clip.num_frames > 1
            else 0.0,
        )
    )
    mtype_raw = str(meta.get("motion_type", "root_motion" if disp > 0.25 else "in_place"))
    mtype = "in_place" if mtype_raw == "in_place" else "root_motion"
    return ClipRecord(
        clip_id=clip.clip_id,
        title=str(meta.get("title", clip.clip_id)),
        category=str(meta.get("category", "idle")),
        file_path=rel_file_path,
        duration_frames=clip.num_frames,
        fps=clip.fps,
        motion_type=mtype,
        displacement_xz=disp,
        delta_yaw_deg=float(meta.get("delta_yaw_deg", 0.0)),
        is_loopable=bool(meta.get("is_loopable", False)),
        has_airtime=bool(meta.get("has_airtime", False)),
        source_hip_height_m=clip.source_hip_height_m,
        source_height_m=clip.source_height_m,
        hand_pose=clip.hand_pose,
        tags=[str(t) for t in meta.get("tags", [])],
        summary_en=str(meta.get("summary_en", "")),
        summary_zh=str(meta.get("summary_zh", "")),
        strike_candidates=[int(x) for x in meta.get("strike_candidates", [])],
        quality_flags=[str(x) for x in meta.get("quality_flags", [])],
        source_file=str(meta.get("source", "")),
        rig_profile=str(meta.get("rig_profile", "vref22")),
        entry_feat_bytes=clip.entry_feat.astype(np.float16).tobytes() if clip.entry_feat is not None else None,
        exit_feat_bytes=clip.exit_feat.astype(np.float16).tobytes() if clip.exit_feat is not None else None,
        metadata=meta,
    )


def populate_starter_library(lib_dir: Path | str, assets_dir: Path | str) -> dict[str, Any]:
    """Write Day-1 ``.vrefclip.npz`` starter files and register them in ``MotionStore`` (idempotent)."""
    lib_path = Path(lib_dir)
    assets_path = Path(assets_dir)
    clips_root = lib_path / "clips"
    clips_root.mkdir(parents=True, exist_ok=True)

    profiles_dir = assets_path / "rig_profiles"
    xbot_glb = assets_path / "mannequins" / "Xbot.glb"
    xbot_clips = extract_xbot_starter_clips(xbot_glb, profiles_dir) if xbot_glb.exists() else []
    prim_clips, pair_dicts = build_builtin_combat_primitives()

    all_clips = [*xbot_clips, *prim_clips]
    records: list[ClipRecord] = []
    for clip in all_clips:
        prefix = clip.clip_id[:2] if len(clip.clip_id) >= 2 else "xx"
        rel = Path("clips") / prefix / f"{clip.clip_id}.vrefclip.npz"
        save_clip(clip, lib_path / rel, precision="fp16")
        records.append(_clip_to_record(clip, rel.as_posix()))

    db_path = lib_path / "index.sqlite"
    emb_path = lib_path / "embeddings.npy"
    with MotionStore(db_path, emb_path) as store:
        store.upsert_clips(records)
        for pd in pair_dicts:
            store.upsert_pair(ClipPairRecord(**pd))
        total = store.count_clips()

    return {
        "clips_total": total,
        "xbot_clips": len(xbot_clips),
        "primitive_clips": len(prim_clips),
        "pairs": len(pair_dicts),
        "db_path": str(db_path),
    }
