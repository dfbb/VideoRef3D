"""Native offline motion extractors (BVH, glTF/GLB, Kimodo & SMPL-X NPZ)."""

from __future__ import annotations

import base64
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from videoref3d.motions.quat import (
    q_conj,
    q_from_axis_angle,
    q_from_matrix,
    q_identity,
    q_mul,
    q_normalize,
    q_rotate,
)
from videoref3d.motions.retarget import RawSkeletonMotion
from videoref3d.motions.skeleton import VREF22_OFFSETS_NP, extract_heading_yaw_rad
from videoref3d.motions.starters import _node_trs, _parse_glb, _read_accessor, _sample_channel
from videoref3d.schema.constants import (
    FPS,
    VREF22_HIP_HEIGHT_M,
    VREF22_INDEX,
    VREF22_JOINTS,
    VREF22_PARENTS,
)

# Canonical 77-joint NVIDIA Kimodo somaskel77 layout (matches skin_standard.npz 1:1).
SOMA77_JOINT_NAMES: tuple[str, ...] = (
    "Hips",
    "Spine1",
    "Spine2",
    "Chest",
    "Neck1",
    "Neck2",
    "Head",
    "HeadEnd",
    "Jaw",
    "LeftEye",
    "RightEye",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "LeftHandThumb1",
    "LeftHandThumb2",
    "LeftHandThumb3",
    "LeftHandThumbEnd",
    "LeftHandIndex1",
    "LeftHandIndex2",
    "LeftHandIndex3",
    "LeftHandIndex4",
    "LeftHandIndexEnd",
    "LeftHandMiddle1",
    "LeftHandMiddle2",
    "LeftHandMiddle3",
    "LeftHandMiddle4",
    "LeftHandMiddleEnd",
    "LeftHandRing1",
    "LeftHandRing2",
    "LeftHandRing3",
    "LeftHandRing4",
    "LeftHandRingEnd",
    "LeftHandPinky1",
    "LeftHandPinky2",
    "LeftHandPinky3",
    "LeftHandPinky4",
    "LeftHandPinkyEnd",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "RightHandThumb1",
    "RightHandThumb2",
    "RightHandThumb3",
    "RightHandThumbEnd",
    "RightHandIndex1",
    "RightHandIndex2",
    "RightHandIndex3",
    "RightHandIndex4",
    "RightHandIndexEnd",
    "RightHandMiddle1",
    "RightHandMiddle2",
    "RightHandMiddle3",
    "RightHandMiddle4",
    "RightHandMiddleEnd",
    "RightHandRing1",
    "RightHandRing2",
    "RightHandRing3",
    "RightHandRing4",
    "RightHandRingEnd",
    "RightHandPinky1",
    "RightHandPinky2",
    "RightHandPinky3",
    "RightHandPinky4",
    "RightHandPinkyEnd",
    "LeftLeg",
    "LeftShin",
    "LeftFoot",
    "LeftToeBase",
    "LeftToeEnd",
    "RightLeg",
    "RightShin",
    "RightFoot",
    "RightToeBase",
    "RightToeEnd",
)

SOMA77_PARENTS: tuple[int, ...] = (
    -1,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    6,
    6,
    6,
    3,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    14,
    19,
    20,
    21,
    22,
    14,
    24,
    25,
    26,
    27,
    14,
    29,
    30,
    31,
    32,
    14,
    34,
    35,
    36,
    37,
    3,
    39,
    40,
    41,
    42,
    43,
    44,
    45,
    42,
    47,
    48,
    49,
    50,
    42,
    52,
    53,
    54,
    55,
    42,
    57,
    58,
    59,
    60,
    42,
    62,
    63,
    64,
    65,
    0,
    67,
    68,
    69,
    70,
    0,
    72,
    73,
    74,
    75,
)

# Compact 30-joint Kimodo somaskel30 layout (22 core + neck2/headend/hands/toe-ends).
SOMA30_JOINT_NAMES: tuple[str, ...] = (
    "Hips",
    "Spine1",
    "Spine2",
    "Chest",
    "Neck1",
    "Neck2",
    "Head",
    "HeadEnd",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "LeftHandThumb1",
    "LeftHandIndex1",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "RightHandThumb1",
    "RightHandIndex1",
    "LeftLeg",
    "LeftShin",
    "LeftFoot",
    "LeftToeBase",
    "LeftToeEnd",
    "RightLeg",
    "RightShin",
    "RightFoot",
    "RightToeBase",
    "RightToeEnd",
)

SOMA30_PARENTS: tuple[int, ...] = (
    -1,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    3,
    8,
    9,
    10,
    11,
    11,
    3,
    14,
    15,
    16,
    17,
    17,
    0,
    20,
    21,
    22,
    23,
    0,
    25,
    26,
    27,
    28,
)

# Canonical SMPL-X body (0..21) + face (22..24) + hands (25..54) + optional extra (55).
_SMPLX_BODY_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)
_SMPLX_BODY_PARENTS: tuple[int, ...] = (
    -1,
    0,
    0,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    9,
    9,
    12,
    13,
    14,
    16,
    17,
    18,
    19,
)
_SMPLX_TO_VREF22: dict[str, str] = {
    "pelvis": "Hips",
    "spine1": "Spine1",
    "spine2": "Spine2",
    "spine3": "Chest",
    "neck": "Neck1",
    "head": "Head",
    "left_collar": "LeftShoulder",
    "left_shoulder": "LeftArm",
    "left_elbow": "LeftForeArm",
    "left_wrist": "LeftHand",
    "right_collar": "RightShoulder",
    "right_shoulder": "RightArm",
    "right_elbow": "RightForeArm",
    "right_wrist": "RightHand",
    "left_hip": "LeftLeg",
    "left_knee": "LeftShin",
    "left_ankle": "LeftFoot",
    "left_foot": "LeftToeBase",
    "right_hip": "RightLeg",
    "right_knee": "RightShin",
    "right_ankle": "RightFoot",
    "right_foot": "RightToeBase",
}

_AXIS_VECTORS: dict[str, np.ndarray] = {
    "X": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "Y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "Z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
}


def _infer_unit_scale(height_hint: float) -> float:
    h = abs(float(height_hint))
    if h > 500.0:
        return 0.001
    if h > 5.0:
        return 0.01
    return 1.0


def _build_canonical_rest_pos(
    bone_names: Sequence[str],
    name_alias_to_vref: Mapping[str, str] | None = None,
) -> np.ndarray:
    """Populate realistic meter-scale rest local offsets aligned to ``vref22``."""
    out = np.zeros((len(bone_names), 3), dtype=np.float32)
    for i, name in enumerate(bone_names):
        vname = name_alias_to_vref.get(name, name) if name_alias_to_vref else name
        if vname == "Hips":
            out[i] = np.array([0.0, VREF22_HIP_HEIGHT_M, 0.0], dtype=np.float32)
        elif vname in VREF22_INDEX:
            out[i] = VREF22_OFFSETS_NP[VREF22_INDEX[vname]]
        elif name == "HeadEnd":
            out[i] = np.array([0.0, 0.16, 0.0], dtype=np.float32)
        elif name == "Neck2":
            out[i] = np.array([0.0, 0.077, 0.023], dtype=np.float32)
    return out


@dataclass
class _BvhJoint:
    name: str
    parent: int
    offset: tuple[float, float, float]
    channels: list[str]
    channel_start: int


class NativeBvhExtractor:
    """Pure Python ``.bvh`` parser (arbitrary Euler channel orders, End Sites, cm/m inference)."""

    def extract_file(self, path: Path | str) -> list[RawSkeletonMotion]:
        bvh_path = Path(path)
        text = bvh_path.read_text(encoding="utf-8", errors="strict")
        lines = text.splitlines()
        if not lines:
            raise ValueError(f"Empty BVH file: {bvh_path}")

        joints: list[_BvhJoint] = []
        stack: list[int | None] = []  # None represents an End Site block
        total_channels = 0
        motion_line_idx: int | None = None
        saw_hierarchy = False
        pending_joint: int | None = None
        pending_end_site = False

        for idx, raw_line in enumerate(lines):
            line = raw_line.strip()
            if not line:
                continue
            upper = line.upper()
            if upper == "HIERARCHY":
                saw_hierarchy = True
                continue
            if upper == "MOTION":
                motion_line_idx = idx + 1
                break
            if upper.startswith(("ROOT ", "JOINT ")):
                parts = line.split(None, 1)
                if len(parts) < 2 or not parts[1].strip():
                    raise ValueError(f"Missing joint name at line {idx + 1} in {bvh_path}")
                j_name = parts[1].strip()
                parent_idx = -1
                for entry in reversed(stack):
                    if entry is not None:
                        parent_idx = entry
                        break
                j_idx = len(joints)
                joints.append(
                    _BvhJoint(
                        name=j_name,
                        parent=parent_idx,
                        offset=(0.0, 0.0, 0.0),
                        channels=[],
                        channel_start=total_channels,
                    )
                )
                pending_joint = j_idx
                pending_end_site = False
            elif upper.startswith("END SITE"):
                pending_end_site = True
                pending_joint = None
            elif line == "{":
                if pending_end_site:
                    stack.append(None)
                    pending_end_site = False
                elif pending_joint is not None:
                    stack.append(pending_joint)
                    pending_joint = None
                else:
                    raise ValueError(f"Unexpected '{{' at line {idx + 1} in {bvh_path}")
            elif line == "}":
                if not stack:
                    raise ValueError(f"Unmatched '}}' at line {idx + 1} in {bvh_path}")
                stack.pop()
            elif upper.startswith("OFFSET "):
                if not stack:
                    raise ValueError(f"OFFSET outside block at line {idx + 1} in {bvh_path}")
                cur = stack[-1]
                vals = line.split()[1:]
                if len(vals) != 3:
                    raise ValueError(f"Invalid OFFSET at line {idx + 1} in {bvh_path}")
                off = (float(vals[0]), float(vals[1]), float(vals[2]))
                if cur is not None:
                    joints[cur].offset = off
            elif upper.startswith("CHANNELS "):
                if not stack or stack[-1] is None:
                    raise ValueError(f"CHANNELS outside joint block at line {idx + 1} in {bvh_path}")
                parts = line.split()
                if len(parts) < 2:
                    raise ValueError(f"Invalid CHANNELS header at line {idx + 1} in {bvh_path}")
                count = int(parts[1])
                ch_names = parts[2:]
                if len(ch_names) != count:
                    raise ValueError(
                        f"CHANNELS count mismatch at line {idx + 1}: declared {count}, got {len(ch_names)}"
                    )
                cur = stack[-1]
                joints[cur].channel_start = total_channels
                joints[cur].channels = ch_names
                total_channels += count

        if not saw_hierarchy or not joints:
            raise ValueError(f"BVH missing valid HIERARCHY/joints: {bvh_path}")
        if stack:
            raise ValueError(f"Unclosed BVH hierarchy brace(s) in {bvh_path}")
        if motion_line_idx is None:
            raise ValueError(f"BVH missing MOTION section: {bvh_path}")

        n_frames: int | None = None
        frame_time: float | None = None
        data_lines: list[str] = []
        for raw_line in lines[motion_line_idx:]:
            line = raw_line.strip()
            if not line:
                continue
            low = line.lower()
            if low.startswith("frames:"):
                n_frames = int(line.split(":", 1)[1].strip())
            elif low.startswith("frame time:"):
                frame_time = float(line.split(":", 1)[1].strip())
            else:
                data_lines.append(line)

        if n_frames is None or n_frames <= 0:
            raise ValueError(f"BVH has invalid Frames count ({n_frames}) in {bvh_path}")
        if frame_time is None or frame_time <= 0.0 or not math.isfinite(frame_time):
            fps = 30.0
        else:
            fps = 1.0 / frame_time

        if total_channels == 0:
            frame_data = np.zeros((n_frames, 0), dtype=np.float64)
        else:
            rows: list[list[float]] = []
            for row_line in data_lines:
                toks = row_line.split()
                if not toks:
                    continue
                vals = [float(t) for t in toks]
                if len(vals) < total_channels:
                    raise ValueError(
                        f"Truncated BVH motion row in {bvh_path}: expected {total_channels}, got {len(vals)}"
                    )
                rows.append(vals[:total_channels])
                if len(rows) == n_frames:
                    break
            if len(rows) < n_frames:
                raise ValueError(
                    f"Truncated BVH MOTION in {bvh_path}: declared {n_frames} frames, found {len(rows)}"
                )
            frame_data = np.asarray(rows, dtype=np.float64)
            if not np.all(np.isfinite(frame_data)):
                raise ValueError(f"Non-finite values in BVH motion data: {bvh_path}")

        n_bones = len(joints)
        bone_names = [j.name for j in joints]
        parent_indices = [j.parent for j in joints]
        rest_local_pos = np.asarray([j.offset for j in joints], dtype=np.float64)
        rest_local_rot = q_identity((n_bones,), dtype=np.float64)
        local_rot = q_identity((n_frames, n_bones), dtype=np.float64)
        local_trans: dict[int, np.ndarray] = {}

        for j_idx, jnt in enumerate(joints):
            pos_cols: dict[int, np.ndarray] = {}
            q_acc = q_identity((n_frames,), dtype=np.float64)
            has_rot = False
            for local_c, ch_name in enumerate(jnt.channels):
                col = frame_data[:, jnt.channel_start + local_c]
                ch_low = ch_name.lower()
                if ch_low == "xposition":
                    pos_cols[0] = col
                elif ch_low == "yposition":
                    pos_cols[1] = col
                elif ch_low == "zposition":
                    pos_cols[2] = col
                elif ch_low in ("xrotation", "yrotation", "zrotation"):
                    axis = _AXIS_VECTORS[ch_low[0].upper()]
                    q_step = q_from_axis_angle(axis, np.deg2rad(col))
                    q_acc = q_mul(q_acc, q_step)
                    has_rot = True
                else:
                    raise ValueError(f"Unsupported BVH channel {ch_name!r} on joint {jnt.name!r}")
            if has_rot:
                local_rot[:, j_idx] = q_normalize(q_acc)
            if pos_cols:
                t_arr = np.repeat(rest_local_pos[j_idx : j_idx + 1], n_frames, axis=0)
                for axis_i, col in pos_cols.items():
                    t_arr[:, axis_i] = col
                local_trans[j_idx] = t_arr

        # Merge independent Root -> ... -> Hips translations & rotations cleanly
        hips_idx = 0
        if joints[0].name.lower() in ("root", "armature", "reference"):
            for i in range(1, n_bones):
                low = joints[i].name.lower()
                if low in ("hips", "pelvis", "mixamorig:hips", "bip001 pelvis", "bip01 pelvis"):
                    hips_idx = i
                    break

        chain: list[int] = []
        cur = hips_idx
        while cur >= 0:
            chain.append(cur)
            cur = parent_indices[cur]
        chain.reverse()

        world_pos = np.zeros((n_frames, 3), dtype=np.float64)
        world_rot = q_identity((n_frames,), dtype=np.float64)
        for node_i in chain:
            t_node = local_trans.get(
                node_i, np.repeat(rest_local_pos[node_i : node_i + 1], n_frames, axis=0)
            )
            world_pos = world_pos + q_rotate(world_rot, t_node)
            world_rot = q_normalize(q_mul(world_rot, local_rot[:, node_i]))

        if len(chain) > 1:
            # Fold ancestor (e.g. Root) yaw/orientation into Hips so retargeting preserves heading.
            local_rot[:, hips_idx] = world_rot
            for anc_i in chain[:-1]:
                local_rot[:, anc_i] = q_identity((n_frames,), dtype=np.float64)

        # Infer cm/m/mm unit scale from rest hierarchy vertical span / hip height
        rest_world_y = np.zeros(n_bones, dtype=np.float64)
        for i in range(n_bones):
            p = parent_indices[i]
            rest_world_y[i] = (rest_world_y[p] if p >= 0 else 0.0) + rest_local_pos[i, 1]
        span_y = float(rest_world_y.max() - rest_world_y.min())
        hip_y = abs(float(rest_world_y[hips_idx]))
        if hip_y < 1e-4 and n_frames > 0:
            hip_y = abs(float(world_pos[0, 1]))
        root_scale = _infer_unit_scale(max(span_y, hip_y))

        return [
            RawSkeletonMotion(
                name=bvh_path.stem,
                fps=float(fps),
                bone_names=bone_names,
                parent_indices=parent_indices,
                rest_local_pos=rest_local_pos.astype(np.float32),
                rest_local_rot_xyzw=rest_local_rot.astype(np.float32),
                local_rot_xyzw=local_rot.astype(np.float32),
                root_pos=world_pos.astype(np.float32),
                root_scale=root_scale,
                source_file=bvh_path.name,
                armature_index=0,
                up_axis="Y",
                metadata={
                    "action_name": bvh_path.stem,
                    "armature_index": 0,
                    "source_path": str(bvh_path.resolve()),
                    "format": "bvh",
                },
            )
        ]


def _load_gltf_buffers(gltf_path: Path) -> tuple[dict[str, Any], list[bytes]]:
    if gltf_path.suffix.lower() == ".glb":
        gltf_json, bin_buf = _parse_glb(gltf_path)
        return gltf_json, [bin_buf]

    gltf_json = json.loads(gltf_path.read_text(encoding="utf-8"))
    if not isinstance(gltf_json, dict):
        raise TypeError(f"Invalid glTF JSON root in {gltf_path}")
    base_dir = gltf_path.parent.resolve()
    buffers: list[bytes] = []
    for buf_def in gltf_json.get("buffers", ()):
        uri = str(buf_def.get("uri", ""))
        if uri.startswith("data:"):
            comma = uri.find(",")
            if comma < 0:
                raise ValueError(f"Malformed data URI in {gltf_path}")
            buffers.append(base64.b64decode(uri[comma + 1 :]))
        elif uri:
            target = (base_dir / uri).resolve()
            try:
                target.relative_to(base_dir)
            except ValueError as exc:
                raise ValueError(f"glTF buffer URI escapes directory: {uri!r}") from exc
            buffers.append(target.read_bytes())
        else:
            buffers.append(b"")
    return gltf_json, buffers


def _read_gltf_accessor(gltf: dict[str, Any], buffers: Sequence[bytes], accessor_idx: int) -> np.ndarray:
    acc = gltf["accessors"][accessor_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    buf_idx = int(bv.get("buffer", 0))
    return _read_accessor(gltf, buffers[buf_idx], accessor_idx)


class NativeGltfExtractor:
    """Pure Python ``.glb`` / ``.gltf`` skeletal animation extractor (handles Armature scale)."""

    def __init__(self, sample_fps: int = FPS) -> None:
        self.sample_fps = int(sample_fps)

    def extract_file(self, path: Path | str) -> list[RawSkeletonMotion]:
        gltf_path = Path(path)
        gltf, buffers = _load_gltf_buffers(gltf_path)
        nodes = gltf.get("nodes", [])
        skins = gltf.get("skins", [])
        animations = gltf.get("animations", [])
        if not skins:
            raise ValueError(f"glTF/GLB {gltf_path} contains no skins/armatures")

        node_parent: dict[int, int] = {}
        for p_idx, node in enumerate(nodes):
            for c_idx in node.get("children", ()):
                node_parent[int(c_idx)] = p_idx

        results: list[RawSkeletonMotion] = []
        for arm_idx, skin in enumerate(skins):
            joint_nodes = [int(j) for j in skin.get("joints", ())]
            if not joint_nodes:
                continue
            joint_set = set(joint_nodes)
            node_to_bone = {n_idx: b_idx for b_idx, n_idx in enumerate(joint_nodes)}
            bone_names = [
                str(nodes[n_idx].get("name", f"bone_{b_idx}")) for b_idx, n_idx in enumerate(joint_nodes)
            ]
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

            root_bones = [b for b, p in enumerate(parent_indices) if p == -1]
            root_bone_idx = root_bones[0] if root_bones else 0

            # Accumulate non-joint ancestor TRS (e.g. Armature scale=[0.01, 0.01, 0.01])
            root_scale = 1.0
            ancestor_rot = q_identity((), dtype=np.float64)
            ancestor_pos = np.zeros(3, dtype=np.float64)
            cur = node_parent.get(joint_nodes[root_bone_idx])
            while cur is not None:
                a_pos, a_rot, a_scale = _node_trs(nodes[cur])
                s_mean = float(np.mean(np.abs(a_scale))) or 1.0
                ancestor_pos = a_pos + q_rotate(a_rot, ancestor_pos * s_mean)
                ancestor_rot = q_normalize(q_mul(a_rot, ancestor_rot))
                root_scale *= s_mean
                cur = node_parent.get(cur)

            has_ancestor_rot = float(abs(ancestor_rot[3])) < 1.0 - 1e-6
            anc_yaw_deg = float(np.rad2deg(extract_heading_yaw_rad(ancestor_rot)))
            initial_transform = {
                "dx": float(ancestor_pos[0]),
                "dy": float(ancestor_pos[1]),
                "dz": float(ancestor_pos[2]),
                "dyaw_deg": anc_yaw_deg,
            }

            if not animations:
                anim_list: list[tuple[str, dict[str, Any] | None]] = [("Default", None)]
            else:
                anim_list = [
                    (str(anim.get("name") or f"anim_{a_idx}"), anim) for a_idx, anim in enumerate(animations)
                ]

            for action_name, anim in anim_list:
                if anim is None:
                    n_frames = 1
                    anim_rot = rest_rot[np.newaxis, :, :].copy()
                    anim_root_pos = rest_pos[root_bone_idx : root_bone_idx + 1, :].copy()
                else:
                    samplers = anim.get("samplers", [])
                    channels = anim.get("channels", [])
                    cached_times: dict[int, np.ndarray] = {}
                    t_min = float("inf")
                    t_max = float("-inf")
                    relevant_channels = []
                    for ch in channels:
                        tgt = ch.get("target", {})
                        if "node" not in tgt or int(tgt["node"]) not in node_to_bone:
                            continue
                        relevant_channels.append(ch)
                        s_idx = int(ch["sampler"])
                        inp_acc = int(samplers[s_idx]["input"])
                        if inp_acc not in cached_times:
                            cached_times[inp_acc] = (
                                _read_gltf_accessor(gltf, buffers, inp_acc).reshape(-1).astype(np.float64)
                            )
                        ts = cached_times[inp_acc]
                        if ts.size:
                            t_min = min(t_min, float(ts[0]))
                            t_max = max(t_max, float(ts[-1]))

                    if len(skins) > 1 and not relevant_channels:
                        continue
                    if not math.isfinite(t_min) or not math.isfinite(t_max):
                        t_min, t_max = 0.0, 0.0

                    duration = max(0.0, t_max - t_min)
                    n_frames = max(2, round(duration * self.sample_fps) + 1)
                    sample_times = np.linspace(t_min, t_max, n_frames, dtype=np.float64)

                    anim_rot = np.repeat(rest_rot[np.newaxis, :, :], n_frames, axis=0)
                    anim_root_pos = np.repeat(rest_pos[root_bone_idx : root_bone_idx + 1, :], n_frames, axis=0)
                    for ch in relevant_channels:
                        tgt = ch["target"]
                        b_idx = node_to_bone[int(tgt["node"])]
                        ch_path = tgt.get("path")
                        if ch_path not in ("rotation", "translation"):
                            continue
                        if ch_path == "translation" and b_idx != root_bone_idx:
                            continue
                        samp = samplers[int(ch["sampler"])]
                        ts = cached_times[int(samp["input"])]
                        vals = _read_gltf_accessor(gltf, buffers, int(samp["output"])).astype(np.float64)
                        interp = str(samp.get("interpolation", "LINEAR"))
                        if ch_path == "rotation":
                            anim_rot[:, b_idx, :] = _sample_channel(
                                ts, vals, sample_times, interp, is_rotation=True
                            )
                        else:
                            anim_root_pos = _sample_channel(ts, vals, sample_times, interp, is_rotation=False)

                if has_ancestor_rot:
                    rest_rot_use = rest_rot.copy()
                    rest_rot_use[root_bone_idx] = q_normalize(
                        q_mul(ancestor_rot, rest_rot_use[root_bone_idx])
                    )
                    anim_rot[:, root_bone_idx] = q_normalize(q_mul(ancestor_rot, anim_rot[:, root_bone_idx]))
                    anim_root_pos = q_rotate(ancestor_rot, anim_root_pos)
                    rest_pos_use = rest_pos.copy()
                    rest_pos_use[root_bone_idx] = q_rotate(ancestor_rot, rest_pos_use[root_bone_idx])
                else:
                    rest_rot_use = rest_rot
                    rest_pos_use = rest_pos

                results.append(
                    RawSkeletonMotion(
                        name=action_name,
                        fps=float(self.sample_fps),
                        bone_names=bone_names,
                        parent_indices=parent_indices,
                        rest_local_pos=rest_pos_use.astype(np.float32),
                        rest_local_rot_xyzw=rest_rot_use.astype(np.float32),
                        local_rot_xyzw=anim_rot.astype(np.float32),
                        root_pos=anim_root_pos.astype(np.float32),
                        root_scale=root_scale,
                        source_file=gltf_path.name,
                        armature_index=arm_idx,
                        up_axis="Y",
                        metadata={
                            "action_name": action_name,
                            "armature_index": arm_idx,
                            "armature_name": str(skin.get("name", f"skin_{arm_idx}")),
                            "source_path": str(gltf_path.resolve()),
                            "initial_transform": initial_transform,
                            "format": gltf_path.suffix.lstrip(".").lower(),
                        },
                    )
                )

        if not results:
            raise ValueError(f"glTF/GLB {gltf_path} yielded no extractable skeletal motions")
        return results


def _default_kimodo_topology(num_joints: int) -> tuple[list[str], list[int]]:
    if num_joints == 77:
        return list(SOMA77_JOINT_NAMES), list(SOMA77_PARENTS)
    if num_joints == 30:
        return list(SOMA30_JOINT_NAMES), list(SOMA30_PARENTS)
    if num_joints == 22:
        return list(VREF22_JOINTS), list(VREF22_PARENTS)
    raise ValueError(
        f"Unsupported Kimodo joint count {num_joints}; expected 77 (somaskel77), "
        "30 (somaskel30), or 22 (vref22), or provide explicit 'bone_names' and 'parent_indices'"
    )


def _global_mats_to_local_quat(global_mats: np.ndarray, parents: Sequence[int]) -> np.ndarray:
    gm = np.asarray(global_mats, dtype=np.float64)
    n_j = gm.shape[1]
    local_mats = np.empty_like(gm)
    for j in range(n_j):
        p = parents[j]
        if p < 0:
            local_mats[:, j] = gm[:, j]
        else:
            local_mats[:, j] = np.matmul(np.swapaxes(gm[:, p], -1, -2), gm[:, j])
    return q_from_matrix(local_mats).astype(np.float32)


def _global_quat_to_local_quat(global_q: np.ndarray, parents: Sequence[int]) -> np.ndarray:
    gq = q_normalize(np.asarray(global_q, dtype=np.float64))
    n_j = gq.shape[1]
    local_q = np.empty_like(gq)
    for j in range(n_j):
        p = parents[j]
        if p < 0:
            local_q[:, j] = gq[:, j]
        else:
            local_q[:, j] = q_normalize(q_mul(q_conj(gq[:, p]), gq[:, j]))
    return local_q.astype(np.float32)


class KimodoNpzExtractor:
    """Extractor for NVIDIA Kimodo ``.npz`` motion archives (``somaskel77`` / ``30`` / ``vref22``)."""

    def extract_file(self, path: Path | str) -> list[RawSkeletonMotion]:
        npz_path = Path(path)
        with np.load(npz_path, allow_pickle=False) as z:
            keys = set(z.files)
            raw_fps = 30.0
            for fk in ("fps", "framerate", "frame_rate", "mocap_frame_rate"):
                if fk in keys:
                    raw_fps = float(np.asarray(z[fk]).reshape(-1)[0])
                    break

            # Identify rotation array and infer joint count (prefer quaternions over 3x3 matrices)
            rot_kind: str | None = None
            rot_arr: np.ndarray | None = None
            for rk in (
                "local_rot_xyzw",
                "local_rotations",
                "local_rot_wxyz",
                "local_rot_mats",
                "global_rot_mats",
                "global_rot_xyzw",
            ):
                if rk in keys:
                    rot_kind = rk
                    rot_arr = np.asarray(z[rk])
                    break
            if rot_kind is None or rot_arr is None:
                raise ValueError(
                    f"Kimodo NPZ {npz_path} missing rotation array "
                    "(expected local_rot_mats / local_rot_xyzw / global_rot_mats)"
                )
            if rot_arr.ndim not in (3, 4):
                raise ValueError(f"Unexpected Kimodo rotation shape {rot_arr.shape} in {npz_path}")

            t_len = int(rot_arr.shape[0])
            n_joints = int(rot_arr.shape[1])

            if "bone_names" in keys or "joint_names" in keys:
                bk = "bone_names" if "bone_names" in keys else "joint_names"
                bone_names = [str(x) for x in z[bk].tolist()]
                if "parent_indices" in keys:
                    parents = [int(x) for x in z["parent_indices"].tolist()]
                elif "parents" in keys:
                    parents = [int(x) for x in z["parents"].tolist()]
                else:
                    _, parents = _default_kimodo_topology(n_joints)
            else:
                bone_names, parents = _default_kimodo_topology(n_joints)

            if len(bone_names) != n_joints or len(parents) != n_joints:
                raise ValueError(
                    f"Kimodo NPZ topology length mismatch: J={n_joints}, "
                    f"names={len(bone_names)}, parents={len(parents)}"
                )

            if rot_kind == "local_rot_mats":
                if rot_arr.shape != (t_len, n_joints, 3, 3):
                    raise ValueError(f"local_rot_mats expected (T,J,3,3), got {rot_arr.shape}")
                local_rot = q_from_matrix(rot_arr).astype(np.float32)
            elif rot_kind in ("local_rot_xyzw", "local_rotations"):
                if rot_arr.shape != (t_len, n_joints, 4):
                    raise ValueError(f"{rot_kind} expected (T,J,4), got {rot_arr.shape}")
                local_rot = q_normalize(rot_arr.astype(np.float32))
            elif rot_kind == "local_rot_wxyz":
                if rot_arr.shape != (t_len, n_joints, 4):
                    raise ValueError(f"local_rot_wxyz expected (T,J,4), got {rot_arr.shape}")
                local_rot = q_normalize(rot_arr[..., [1, 2, 3, 0]].astype(np.float32))
            elif rot_kind == "global_rot_mats":
                if rot_arr.shape != (t_len, n_joints, 3, 3):
                    raise ValueError(f"global_rot_mats expected (T,J,3,3), got {rot_arr.shape}")
                local_rot = _global_mats_to_local_quat(rot_arr, parents)
            else:  # global_rot_xyzw
                if rot_arr.shape != (t_len, n_joints, 4):
                    raise ValueError(f"global_rot_xyzw expected (T,J,4), got {rot_arr.shape}")
                local_rot = _global_quat_to_local_quat(rot_arr, parents)

            root_pos: np.ndarray | None = None
            for tk in ("root_pos", "root_positions", "trans", "global_root_pos"):
                if tk in keys:
                    root_pos = np.asarray(z[tk], dtype=np.float32)
                    break
            if root_pos is None:
                for jk in ("posed_joints", "joints", "global_pos"):
                    if jk in keys:
                        jpos = np.asarray(z[jk], dtype=np.float32)
                        if jpos.ndim == 3 and jpos.shape[0] == t_len and jpos.shape[2] == 3:
                            root_pos = jpos[:, 0, :]
                            break
            if root_pos is None:
                root_pos = np.tile(np.array([[0.0, VREF22_HIP_HEIGHT_M, 0.0]], dtype=np.float32), (t_len, 1))
            if root_pos.shape != (t_len, 3):
                raise ValueError(f"Kimodo root_pos expected ({t_len}, 3), got {root_pos.shape}")

            if "rest_local_pos" in keys:
                rest_pos = np.asarray(z["rest_local_pos"], dtype=np.float32)
            elif "offsets" in keys:
                rest_pos = np.asarray(z["offsets"], dtype=np.float32)
            else:
                rest_pos = _build_canonical_rest_pos(bone_names)

            if "rest_local_rot_xyzw" in keys:
                rest_rot = q_normalize(np.asarray(z["rest_local_rot_xyzw"], dtype=np.float32))
            else:
                rest_rot = q_identity((n_joints,), dtype=np.float32)

            up_axis = str(z["up_axis"].item()) if "up_axis" in keys else "Y"
            root_scale = float(z["root_scale"].item()) if "root_scale" in keys else 1.0

            soma77_meta: dict[str, Any] | None = None
            if "metadata_json" in keys:
                try:
                    raw_meta_arr = z["metadata_json"]
                    raw_meta_val = raw_meta_arr.item() if raw_meta_arr.ndim == 0 else None
                    if isinstance(raw_meta_val, bytes):
                        raw_meta_val = raw_meta_val.decode("utf-8")
                    if isinstance(raw_meta_val, str):
                        parsed_meta = json.loads(raw_meta_val)
                        if isinstance(parsed_meta, dict):
                            soma77_meta = parsed_meta
                except (ValueError, TypeError, UnicodeDecodeError):
                    soma77_meta = None

            source_foot_contacts: np.ndarray | None = None
            if "foot_contacts" in keys:
                fc_arr = np.asarray(z["foot_contacts"], dtype=np.float32)
                if fc_arr.ndim == 2 and fc_arr.shape[0] == t_len:
                    if fc_arr.shape[1] == 6:
                        left_fc = np.max(fc_arr[:, 0:3], axis=1)
                        right_fc = np.max(fc_arr[:, 3:6], axis=1)
                        source_foot_contacts = np.stack((left_fc, right_fc), axis=1).astype(np.float32)
                    elif fc_arr.shape[1] == 4:
                        left_fc = np.max(fc_arr[:, 0:2], axis=1)
                        right_fc = np.max(fc_arr[:, 2:4], axis=1)
                        source_foot_contacts = np.stack((left_fc, right_fc), axis=1).astype(np.float32)
                    elif fc_arr.shape[1] == 2:
                        source_foot_contacts = fc_arr.astype(np.float32)

        metadata: dict[str, Any] = {
            "action_name": npz_path.stem,
            "armature_index": 0,
            "source_path": str(npz_path.resolve()),
            "format": "kimodo_npz",
        }
        if soma77_meta is not None:
            metadata["soma77_meta"] = soma77_meta
        if source_foot_contacts is not None:
            metadata["source_foot_contacts"] = source_foot_contacts

        return [
            RawSkeletonMotion(
                name=npz_path.stem,
                fps=raw_fps if raw_fps > 0 else 30.0,
                bone_names=bone_names,
                parent_indices=parents,
                rest_local_pos=rest_pos,
                rest_local_rot_xyzw=rest_rot,
                local_rot_xyzw=local_rot,
                root_pos=root_pos,
                root_scale=root_scale,
                source_file=npz_path.name,
                armature_index=0,
                up_axis=up_axis,
                metadata=metadata,
            )
        ]


def _build_smplx_topology(num_joints: int) -> tuple[list[str], list[int]]:
    names = list(_SMPLX_BODY_NAMES)
    parents = list(_SMPLX_BODY_PARENTS)
    if num_joints < 22:
        raise ValueError(f"SMPL-X poses require at least 22 joints (66 floats), got {num_joints}")
    # SMPL-H (e.g. HY-Motion-1.0) has exactly 52 joints = 22 body + 30 hand (no 3 face joints)
    if num_joints > 22 and num_joints != 52:
        extra_face = [("jaw", 15), ("left_eye_smplhf", 15), ("right_eye_smplhf", 15)]
        for nm, par in extra_face:
            if len(names) < num_joints:
                names.append(nm)
                parents.append(par)
    if len(names) < num_joints:
        fingers = ("index", "middle", "pinky", "ring", "thumb")
        for side, wrist_idx in (("left", 20), ("right", 21)):
            for fname in fingers:
                prev = wrist_idx
                for ph in (1, 2, 3):
                    if len(names) >= num_joints:
                        break
                    idx = len(names)
                    names.append(f"{side}_{fname}{ph}")
                    parents.append(prev)
                    prev = idx
    while len(names) < num_joints:
        names.append(f"smplx_extra_{len(names)}")
        parents.append(0)
    return names[:num_joints], parents[:num_joints]


def _axis_angle_to_quat_xyzw(axis_angle: np.ndarray) -> np.ndarray:
    aa = np.asarray(axis_angle, dtype=np.float64)
    angles = np.linalg.norm(aa, axis=-1)
    return q_from_axis_angle(aa, angles).astype(np.float32)


def _extract_single_smplx_dict(
    data: Mapping[str, Any],
    *,
    name: str,
    source_file: str,
    source_path: str,
    armature_index: int,
    default_fps: float = 30.0,
) -> RawSkeletonMotion:
    fps = default_fps
    for fk in ("mocap_frame_rate", "mocap_framerate", "fps", "frame_rate"):
        if fk in data:
            fps_val = float(np.asarray(data[fk]).reshape(-1)[0])
            if fps_val > 0 and math.isfinite(fps_val):
                fps = fps_val
            break

    if "poses" in data:
        poses = np.asarray(data["poses"], dtype=np.float64)
        if poses.ndim == 3 and poses.shape[2] == 3:
            aa = poses
        elif poses.ndim == 2 and poses.shape[1] % 3 == 0:
            aa = poses.reshape((poses.shape[0], poses.shape[1] // 3, 3))
        else:
            raise ValueError(f"Unsupported SMPL-X poses shape {poses.shape}")
    elif "root_orient" in data and "pose_body" in data:
        ro = np.asarray(data["root_orient"], dtype=np.float64)
        pb = np.asarray(data["pose_body"], dtype=np.float64)
        parts = [ro.reshape((ro.shape[0], 3)), pb.reshape((pb.shape[0], -1))]
        if "pose_hand" in data:
            ph = np.asarray(data["pose_hand"], dtype=np.float64)
            parts.append(ph.reshape((ph.shape[0], -1)))
        flat = np.concatenate(parts, axis=1)
        if flat.shape[1] % 3 != 0:
            raise ValueError(f"SMPL-X concatenated pose dim {flat.shape[1]} not divisible by 3")
        aa = flat.reshape((flat.shape[0], flat.shape[1] // 3, 3))
    else:
        raise ValueError("SMPL-X payload missing 'poses' (or 'root_orient' + 'pose_body')")

    t_len, n_joints = int(aa.shape[0]), int(aa.shape[1])
    if t_len == 0:
        raise ValueError("SMPL-X motion contains 0 frames")

    # Some SMPL-H exporters (e.g. HY-Motion-1.0) also supply Rh=(T,3); merge if root pose is zeroed
    if "Rh" in data:
        rh = np.asarray(data["Rh"], dtype=np.float64)
        if rh.shape == (t_len, 3) and float(np.max(np.abs(aa[:, 0]))) < 1e-6 and float(np.max(np.abs(rh))) > 1e-6:
            aa = aa.copy()
            aa[:, 0] = rh

    bone_names, parents = _build_smplx_topology(n_joints)
    local_rot = _axis_angle_to_quat_xyzw(aa)
    rest_pos = _build_canonical_rest_pos(bone_names, _SMPLX_TO_VREF22)
    rest_rot = q_identity((n_joints,), dtype=np.float32)

    trans: np.ndarray | None = None
    # Prefer true world pelvis from keypoints3d[:, 0] when present (HY-Motion trans carries ~0.19m template offset)
    if "keypoints3d" in data:
        kp3d = np.asarray(data["keypoints3d"], dtype=np.float32)
        if (
            kp3d.ndim == 3
            and kp3d.shape[0] == t_len
            and kp3d.shape[1] >= 22
            and kp3d.shape[2] == 3
            and np.all(np.isfinite(kp3d[:, 0]))
        ):
            trans = kp3d[:, 0].copy()
    if trans is None:
        for tk in ("trans", "transl", "root_pos"):
            if tk in data:
                trans = np.asarray(data[tk], dtype=np.float32)
                break
    if trans is None:
        trans = np.tile(np.array([[0.0, VREF22_HIP_HEIGHT_M, 0.0]], dtype=np.float32), (t_len, 1))
    if trans.shape != (t_len, 3):
        raise ValueError(f"SMPL-X trans expected ({t_len}, 3), got {trans.shape}")

    up_axis = "Y"
    if "up_axis" in data:
        up_axis = str(np.asarray(data["up_axis"]).item()).upper()
    elif "coord_sys" in data and "z" in str(np.asarray(data["coord_sys"]).item()).lower():
        up_axis = "Z"

    # Preserve frame-0 world spawn for multi-person pairing (convert Z-up if needed)
    if up_axis == "Z":
        q_z2y = q_from_axis_angle(np.array([1.0, 0.0, 0.0], dtype=np.float64), -0.5 * math.pi)
        p0 = q_rotate(q_z2y, trans[0].astype(np.float64))
        q0 = q_normalize(q_mul(q_z2y, local_rot[0, 0].astype(np.float64)))
    else:
        p0 = trans[0].astype(np.float64)
        q0 = local_rot[0, 0].astype(np.float64)
    yaw0_deg = float(np.rad2deg(extract_heading_yaw_rad(q0)))
    init_tf = {
        "dx": float(p0[0]),
        "dy": float(p0[1]),
        "dz": float(p0[2]),
        "dyaw_deg": yaw0_deg,
    }

    return RawSkeletonMotion(
        name=name,
        fps=fps,
        bone_names=bone_names,
        parent_indices=parents,
        rest_local_pos=rest_pos,
        rest_local_rot_xyzw=rest_rot,
        local_rot_xyzw=local_rot,
        root_pos=trans,
        root_scale=1.0,
        source_file=source_file,
        armature_index=armature_index,
        up_axis=up_axis,
        metadata={
            "action_name": name,
            "armature_index": armature_index,
            "armature_name": f"person{armature_index + 1}",
            "source_path": source_path,
            "initial_transform": init_tf,
            "format": "smplx_npz",
        },
    )


class SmplxNpzExtractor:
    """Extractor for SMPL-X / AMASS / Interact2Ar ``.npz`` archives (single & dual-person)."""

    def extract_file(self, path: Path | str) -> list[RawSkeletonMotion]:
        npz_path = Path(path)
        source_path = str(npz_path.resolve())
        name = npz_path.stem

        # Inspect archive safely with allow_pickle=False first.
        with np.load(npz_path, allow_pickle=False) as z:
            keys = set(z.files)
            top_fps = 30.0
            for fk in ("mocap_frame_rate", "mocap_framerate", "fps", "frame_rate"):
                if fk in keys:
                    fv = float(np.asarray(z[fk]).reshape(-1)[0])
                    if fv > 0 and math.isfinite(fv):
                        top_fps = fv
                    break

            # Case 1: Flat prefixed multi-person keys (person1_poses / person1/poses / p1_poses)
            prefixed_groups: list[dict[str, Any]] = []
            for p_idx in (1, 2, 3, 4):
                for sep in ("_", "/"):
                    for stem_prefix in (f"person{p_idx}{sep}", f"p{p_idx}{sep}"):
                        sub = {k[len(stem_prefix) :]: z[k] for k in keys if k.startswith(stem_prefix)}
                        if "poses" in sub or ("root_orient" in sub and "pose_body" in sub):
                            prefixed_groups.append(sub)
                            break
                    else:
                        continue
                    break

            if prefixed_groups:
                return [
                    _extract_single_smplx_dict(
                        sub,
                        name=name,
                        source_file=npz_path.name,
                        source_path=source_path,
                        armature_index=i,
                        default_fps=top_fps,
                    )
                    for i, sub in enumerate(prefixed_groups)
                ]

            # Case 2: Standard single-person SMPL-X keys
            if "poses" in keys or ("root_orient" in keys and "pose_body" in keys):
                flat_map = {k: z[k] for k in keys}
                return [
                    _extract_single_smplx_dict(
                        flat_map,
                        name=name,
                        source_file=npz_path.name,
                        source_path=source_path,
                        armature_index=0,
                        default_fps=top_fps,
                    )
                ]

            # Case 3: Multi-person JSON-encoded entries (strictly allow_pickle=False)
            if "person1" in keys or "person2" in keys:
                person_keys = [k for k in sorted(keys) if k.startswith("person")]
                motions: list[RawSkeletonMotion] = []
                for arm_idx, pk in enumerate(person_keys):
                    val = z[pk]
                    if isinstance(val, np.ndarray) and val.dtype.kind in ("U", "S") and val.ndim == 0:
                        raw_str = val.item()
                        if isinstance(raw_str, bytes):
                            raw_str = raw_str.decode("utf-8")
                        item = json.loads(str(raw_str))
                    else:
                        raise ValueError(f"Unsupported SMPL-X multi-person entry {pk!r} in {npz_path}")
                    if not isinstance(item, Mapping):
                        raise TypeError(f"SMPL-X entry {pk!r} must be a dict in {npz_path}")
                    motions.append(
                        _extract_single_smplx_dict(
                            item,
                            name=name,
                            source_file=npz_path.name,
                            source_path=source_path,
                            armature_index=arm_idx,
                            default_fps=top_fps,
                        )
                    )
                if motions:
                    return motions

        raise ValueError(f"Unrecognized SMPL-X NPZ structure in {npz_path} (keys={sorted(keys)})")


def extract_npz_auto(path: Path | str) -> list[RawSkeletonMotion]:
    """Auto-dispatch a ``.npz`` motion archive to ``SmplxNpzExtractor`` or ``KimodoNpzExtractor``."""
    npz_path = Path(path)
    with np.load(npz_path, allow_pickle=False) as z:
        keys = set(z.files)
    smplx_markers = ("poses", "pose_body", "root_orient", "person1", "person2")
    if any(m in keys for m in smplx_markers) or any(
        k.startswith(("person1_", "person1/", "person2_", "person2/", "p1_", "p1/", "p2_", "p2/"))
        for k in keys
    ):
        return SmplxNpzExtractor().extract_file(npz_path)
    return KimodoNpzExtractor().extract_file(npz_path)
