"""Little-endian 4-byte-aligned VRF1 binary frame packet encoder and decoder.

Matches ``frontend/src/net/vrf1.ts`` byte-for-byte:
- 32-byte header ``struct.Struct("<4sHHIIIHHHHI")``
- Sequential 4-byte-aligned typed array segments:
  1. Actor block (when ``num_actors > 0 and num_frames > 0``):
     - ``actor_ids``: ``u32[N]`` (0-based indices into ``project.cast``)
     - ``root_pos``: ``f32[N, T, 3]``
     - ``delta_rot_xyzw``: ``f32[N, T, J, 4]``
     - ``world_joint_pos``: ``f32[N, T, J, 3]`` (if ``FLAG_HAS_WORLD_POS``)
     - ``finger_rot_xyzw``: ``f32[N, T, F, 4]`` (if ``FLAG_HAS_FINGERS`` and ``F > 0``)
  2. Prop block (when ``FLAG_PROPS_DIRTY`` and ``num_props > 0 and num_frames > 0``):
     - ``prop_ids``: ``u32[P]`` (0-based indices into ``project.stage.props``)
     - ``prop_pose``: ``f32[P, T, 7]``
  3. Camera block (when ``FLAG_CAMERA_DIRTY`` and ``num_frames > 0``):
     - ``camera``: ``f32[T, 10]``
     - ``shot_idx``: ``u16[T]`` (+ 2 zero pad bytes when ``num_frames % 2 == 1``)
"""

from __future__ import annotations

import struct
from collections.abc import Sequence
from typing import Any

import numpy as np

from videoref3d.engine.session import CompiledBundle
from videoref3d.schema.constants import VREF22_JOINTS
from videoref3d.schema.models import DirtySet

VRF1_MAGIC: bytes = b"VRF1"
VRF1_VERSION: int = 1
VRF1_HEADER_STRUCT: struct.Struct = struct.Struct("<4sHHIIIHHHHI")
VRF1_HEADER_BYTES: int = VRF1_HEADER_STRUCT.size  # 32 bytes exact

FLAG_HAS_FINGERS: int = 1
FLAG_HAS_WORLD_POS: int = 2
FLAG_CAMERA_DIRTY: int = 4
FLAG_PROPS_DIRTY: int = 8

VRF1_CAMERA_STRIDE: int = 10
VRF1_PROP_POSE_STRIDE: int = 7

_MAX_U16 = 0xFFFF
_MAX_U32 = 0xFFFFFFFF


def _compute_layout(
    flags: int,
    num_frames: int,
    num_actors: int,
    num_joints: int,
    num_props: int,
    num_finger_joints: int,
) -> dict[str, Any]:
    has_actors = num_actors > 0 and num_frames > 0
    has_world_pos = has_actors and bool(flags & FLAG_HAS_WORLD_POS)
    has_fingers = has_actors and bool(flags & FLAG_HAS_FINGERS) and num_finger_joints > 0
    has_props = bool(flags & FLAG_PROPS_DIRTY) and num_props > 0 and num_frames > 0
    has_camera = bool(flags & FLAG_CAMERA_DIRTY) and num_frames > 0

    root_pos_count = num_actors * num_frames * 3 if has_actors else 0
    delta_rot_count = num_actors * num_frames * num_joints * 4 if has_actors else 0
    world_pos_count = num_actors * num_frames * num_joints * 3 if has_world_pos else 0
    finger_rot_count = num_actors * num_frames * num_finger_joints * 4 if has_fingers else 0
    prop_pose_count = num_props * num_frames * VRF1_PROP_POSE_STRIDE if has_props else 0
    camera_count = num_frames * VRF1_CAMERA_STRIDE if has_camera else 0

    unpadded_bytes = 0
    if has_actors:
        unpadded_bytes += num_actors * 4
        unpadded_bytes += root_pos_count * 4
        unpadded_bytes += delta_rot_count * 4
        if has_world_pos:
            unpadded_bytes += world_pos_count * 4
        if has_fingers:
            unpadded_bytes += finger_rot_count * 4
    if has_props:
        unpadded_bytes += num_props * 4
        unpadded_bytes += prop_pose_count * 4
    if has_camera:
        unpadded_bytes += camera_count * 4
        unpadded_bytes += num_frames * 2

    odd_shot_pad = 2 if (has_camera and (num_frames % 2 == 1)) else 0
    padded_bytes = unpadded_bytes + odd_shot_pad
    if padded_bytes > _MAX_U32:
        raise ValueError(f"VRF1 payload size overflow: {padded_bytes}")

    return {
        "has_actors": has_actors,
        "has_world_pos": has_world_pos,
        "has_fingers": has_fingers,
        "has_props": has_props,
        "has_camera": has_camera,
        "root_pos_count": root_pos_count,
        "delta_rot_count": delta_rot_count,
        "world_pos_count": world_pos_count,
        "finger_rot_count": finger_rot_count,
        "prop_pose_count": prop_pose_count,
        "camera_count": camera_count,
        "unpadded_bytes": unpadded_bytes,
        "padded_bytes": padded_bytes,
        "odd_shot_pad": odd_shot_pad,
    }


def _check_uint(name: str, value: int, limit: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"VRF1 {name} must be an integer, got {type(value).__name__}")
    ival = int(value)
    if ival < 0 or ival > limit:
        raise ValueError(f"VRF1 invalid {name}: {ival} (expected 0..{limit})")
    return ival


def encode_vrf1(
    bundle: CompiledBundle,
    rev: int,
    *,
    start_frame: int = 0,
    num_frames: int | None = None,
    actor_indices: Sequence[int] | None = None,
    prop_indices: Sequence[int] | None = None,
    include_world_pos: bool = True,
    include_camera: bool = True,
    include_props: bool = True,
    include_fingers: bool = False,
) -> bytes:
    """Encode a full or partial dirty slice of ``CompiledBundle`` into a VRF1 packet."""
    rev_u32 = _check_uint("rev", rev, _MAX_U32)
    total_frames = int(bundle.duration_frames)
    sf = _check_uint("start_frame", start_frame, _MAX_U32)
    if sf > total_frames:
        raise ValueError(f"start_frame ({sf}) exceeds bundle duration_frames ({total_frames})")

    t_count = (total_frames - sf) if num_frames is None else _check_uint("num_frames", num_frames, _MAX_U32)
    end_frame = sf + t_count
    if end_frame > total_frames:
        raise ValueError(
            f"Frame slice [{sf}, {end_frame}) exceeds bundle duration_frames ({total_frames})"
        )

    total_actors = int(bundle.root_pos.shape[0])
    if actor_indices is None:
        sel_actors = list(range(total_actors))
    else:
        sel_actors = [int(i) for i in actor_indices]
        for idx in sel_actors:
            if idx < 0 or idx >= total_actors:
                raise ValueError(f"actor index {idx} out of range [0, {total_actors})")

    total_props = int(bundle.prop_pose.shape[0])
    if not include_props:
        sel_props: list[int] = []
    elif prop_indices is None:
        sel_props = list(range(total_props))
    else:
        sel_props = [int(i) for i in prop_indices]
        for idx in sel_props:
            if idx < 0 or idx >= total_props:
                raise ValueError(f"prop index {idx} out of range [0, {total_props})")

    num_actors = _check_uint("num_actors", len(sel_actors), _MAX_U16)
    num_joints = _check_uint(
        "num_joints",
        int(bundle.delta_rot_xyzw.shape[2]) if bundle.delta_rot_xyzw.ndim == 4 else len(VREF22_JOINTS),
        _MAX_U16,
    )
    num_props = _check_uint("num_props", len(sel_props), _MAX_U16)

    has_actor_data = num_actors > 0 and t_count > 0
    has_finger_data = (
        has_actor_data
        and include_fingers
        and bundle.finger_rot_xyzw is not None
        and bundle.finger_rot_xyzw.ndim == 4
        and bundle.finger_rot_xyzw.shape[2] > 0
    )
    num_finger_joints = _check_uint(
        "num_finger_joints",
        int(bundle.finger_rot_xyzw.shape[2]) if has_finger_data and bundle.finger_rot_xyzw is not None else 0,
        _MAX_U16,
    )

    flags = 0
    if has_finger_data:
        flags |= FLAG_HAS_FINGERS
    if has_actor_data and include_world_pos:
        flags |= FLAG_HAS_WORLD_POS
    if include_camera and t_count > 0:
        flags |= FLAG_CAMERA_DIRTY
    if include_props and num_props > 0 and t_count > 0:
        flags |= FLAG_PROPS_DIRTY

    layout = _compute_layout(flags, t_count, num_actors, num_joints, num_props, num_finger_joints)
    header = VRF1_HEADER_STRUCT.pack(
        VRF1_MAGIC,
        VRF1_VERSION,
        flags,
        rev_u32,
        sf,
        t_count,
        num_actors,
        num_joints,
        num_props,
        num_finger_joints,
        layout["padded_bytes"],
    )

    chunks: list[bytes] = [header]

    if layout["has_actors"]:
        actor_ids_arr = np.asarray(sel_actors, dtype="<u4")
        root_slice = np.ascontiguousarray(bundle.root_pos[sel_actors, sf:end_frame, :], dtype="<f4")
        delta_slice = np.ascontiguousarray(
            bundle.delta_rot_xyzw[sel_actors, sf:end_frame, :, :], dtype="<f4"
        )
        if root_slice.shape != (num_actors, t_count, 3):
            raise ValueError(f"Unexpected root_pos slice shape {root_slice.shape}")
        if delta_slice.shape != (num_actors, t_count, num_joints, 4):
            raise ValueError(f"Unexpected delta_rot_xyzw slice shape {delta_slice.shape}")

        chunks.append(actor_ids_arr.tobytes())
        chunks.append(root_slice.tobytes())
        chunks.append(delta_slice.tobytes())

        if layout["has_world_pos"]:
            world_slice = np.ascontiguousarray(
                bundle.world_joint_pos[sel_actors, sf:end_frame, :, :], dtype="<f4"
            )
            if world_slice.shape != (num_actors, t_count, num_joints, 3):
                raise ValueError(f"Unexpected world_joint_pos slice shape {world_slice.shape}")
            chunks.append(world_slice.tobytes())

        if layout["has_fingers"]:
            assert bundle.finger_rot_xyzw is not None
            finger_slice = np.ascontiguousarray(
                bundle.finger_rot_xyzw[sel_actors, sf:end_frame, :, :], dtype="<f4"
            )
            if finger_slice.shape != (num_actors, t_count, num_finger_joints, 4):
                raise ValueError(f"Unexpected finger_rot_xyzw slice shape {finger_slice.shape}")
            chunks.append(finger_slice.tobytes())

    if layout["has_props"]:
        prop_ids_arr = np.asarray(sel_props, dtype="<u4")
        prop_slice = np.ascontiguousarray(bundle.prop_pose[sel_props, sf:end_frame, :], dtype="<f4")
        if prop_slice.shape != (num_props, t_count, VRF1_PROP_POSE_STRIDE):
            raise ValueError(f"Unexpected prop_pose slice shape {prop_slice.shape}")
        chunks.append(prop_ids_arr.tobytes())
        chunks.append(prop_slice.tobytes())

    if layout["has_camera"]:
        cam_slice = np.ascontiguousarray(bundle.camera[sf:end_frame, :], dtype="<f4")
        shot_slice = np.ascontiguousarray(bundle.shot_idx[sf:end_frame], dtype="<u2")
        if cam_slice.shape != (t_count, VRF1_CAMERA_STRIDE):
            raise ValueError(f"Unexpected camera slice shape {cam_slice.shape}")
        if shot_slice.shape != (t_count,):
            raise ValueError(f"Unexpected shot_idx slice shape {shot_slice.shape}")
        chunks.append(cam_slice.tobytes())
        chunks.append(shot_slice.tobytes())
        if layout["odd_shot_pad"]:
            chunks.append(b"\x00\x00")

    packet = b"".join(chunks)
    expected_total = VRF1_HEADER_BYTES + layout["padded_bytes"]
    if len(packet) != expected_total:
        raise RuntimeError(f"VRF1 internal length mismatch: wrote {len(packet)}, expected {expected_total}")
    return packet


def decode_vrf1(data: bytes | bytearray | memoryview) -> dict[str, Any]:
    """Decode a little-endian VRF1 packet into header fields, NumPy arrays, and byte offsets."""
    mv = memoryview(data)
    if mv.nbytes < VRF1_HEADER_BYTES:
        raise ValueError(
            f"VRF1 buffer too short for header: got {mv.nbytes} bytes, expected at least {VRF1_HEADER_BYTES}"
        )

    (
        magic,
        version,
        flags,
        rev,
        start_frame,
        num_frames,
        num_actors,
        num_joints,
        num_props,
        num_finger_joints,
        payload_bytes,
    ) = VRF1_HEADER_STRUCT.unpack_from(mv, 0)

    if magic != VRF1_MAGIC:
        raise ValueError(f"VRF1 invalid magic header: expected {VRF1_MAGIC!r}, got {magic!r}")
    if version != VRF1_VERSION:
        raise ValueError(f"VRF1 unsupported version: {version} (expected {VRF1_VERSION})")

    layout = _compute_layout(flags, num_frames, num_actors, num_joints, num_props, num_finger_joints)
    if payload_bytes not in (layout["unpadded_bytes"], layout["padded_bytes"]):
        raise ValueError(
            f"VRF1 payload_bytes header mismatch: got {payload_bytes}, "
            f"expected {layout['unpadded_bytes']} or {layout['padded_bytes']}"
        )

    actual_payload = mv.nbytes - VRF1_HEADER_BYTES
    if actual_payload < payload_bytes:
        raise ValueError(
            f"VRF1 truncated payload: got {actual_payload} bytes, header requires {payload_bytes}"
        )

    offset = VRF1_HEADER_BYTES
    offsets: dict[str, int] = {}

    actor_ids: np.ndarray | None = None
    root_pos: np.ndarray | None = None
    delta_rot_xyzw: np.ndarray | None = None
    world_joint_pos: np.ndarray | None = None
    finger_rot_xyzw: np.ndarray | None = None
    prop_ids: np.ndarray | None = None
    prop_pose: np.ndarray | None = None
    camera: np.ndarray | None = None
    shot_idx: np.ndarray | None = None

    if layout["has_actors"]:
        offsets["actor_ids"] = offset
        actor_ids = np.frombuffer(mv, dtype="<u4", count=num_actors, offset=offset).astype(
            np.uint32, copy=True
        )
        offset += num_actors * 4

        offsets["root_pos"] = offset
        root_pos = (
            np.frombuffer(mv, dtype="<f4", count=layout["root_pos_count"], offset=offset)
            .reshape((num_actors, num_frames, 3))
            .astype(np.float32, copy=True)
        )
        offset += layout["root_pos_count"] * 4

        offsets["delta_rot_xyzw"] = offset
        delta_rot_xyzw = (
            np.frombuffer(mv, dtype="<f4", count=layout["delta_rot_count"], offset=offset)
            .reshape((num_actors, num_frames, num_joints, 4))
            .astype(np.float32, copy=True)
        )
        offset += layout["delta_rot_count"] * 4

        if layout["has_world_pos"]:
            offsets["world_joint_pos"] = offset
            world_joint_pos = (
                np.frombuffer(mv, dtype="<f4", count=layout["world_pos_count"], offset=offset)
                .reshape((num_actors, num_frames, num_joints, 3))
                .astype(np.float32, copy=True)
            )
            offset += layout["world_pos_count"] * 4

        if layout["has_fingers"]:
            offsets["finger_rot_xyzw"] = offset
            finger_rot_xyzw = (
                np.frombuffer(mv, dtype="<f4", count=layout["finger_rot_count"], offset=offset)
                .reshape((num_actors, num_frames, num_finger_joints, 4))
                .astype(np.float32, copy=True)
            )
            offset += layout["finger_rot_count"] * 4

    if layout["has_props"]:
        offsets["prop_ids"] = offset
        prop_ids = np.frombuffer(mv, dtype="<u4", count=num_props, offset=offset).astype(
            np.uint32, copy=True
        )
        offset += num_props * 4

        offsets["prop_pose"] = offset
        prop_pose = (
            np.frombuffer(mv, dtype="<f4", count=layout["prop_pose_count"], offset=offset)
            .reshape((num_props, num_frames, VRF1_PROP_POSE_STRIDE))
            .astype(np.float32, copy=True)
        )
        offset += layout["prop_pose_count"] * 4

    if layout["has_camera"]:
        offsets["camera"] = offset
        camera = (
            np.frombuffer(mv, dtype="<f4", count=layout["camera_count"], offset=offset)
            .reshape((num_frames, VRF1_CAMERA_STRIDE))
            .astype(np.float32, copy=True)
        )
        offset += layout["camera_count"] * 4

        offsets["shot_idx"] = offset
        shot_idx = np.frombuffer(mv, dtype="<u2", count=num_frames, offset=offset).astype(
            np.uint16, copy=True
        )

    return {
        "magic": magic.decode("ascii"),
        "version": int(version),
        "flags": int(flags),
        "rev": int(rev),
        "start_frame": int(start_frame),
        "num_frames": int(num_frames),
        "num_actors": int(num_actors),
        "num_joints": int(num_joints),
        "num_props": int(num_props),
        "num_finger_joints": int(num_finger_joints),
        "payload_bytes": int(payload_bytes),
        "actor_ids": actor_ids,
        "root_pos": root_pos,
        "delta_rot_xyzw": delta_rot_xyzw,
        "world_joint_pos": world_joint_pos,
        "finger_rot_xyzw": finger_rot_xyzw,
        "prop_ids": prop_ids,
        "prop_pose": prop_pose,
        "camera": camera,
        "shot_idx": shot_idx,
        "offsets": offsets,
    }


def encode_dirty_vrf1(
    bundle: CompiledBundle,
    rev: int,
    dirty: DirtySet,
    *,
    include_world_pos: bool = True,
    include_fingers: bool = False,
) -> bytes | None:
    """Encode the minimal VRF1 packet covering ``dirty``, or ``None`` if no frames changed."""
    t_len = int(bundle.duration_frames)
    if t_len <= 0:
        return None

    if dirty.full:
        return encode_vrf1(
            bundle,
            rev,
            start_frame=0,
            num_frames=t_len,
            include_world_pos=include_world_pos,
            include_camera=True,
            include_props=True,
            include_fingers=include_fingers,
        )

    if dirty.camera_only:
        sf = max(0, min(t_len - 1, dirty.frame_range.start)) if dirty.frame_range else 0
        ef = max(sf + 1, min(t_len, dirty.frame_range.end)) if dirty.frame_range else t_len
        return encode_vrf1(
            bundle,
            rev,
            start_frame=sf,
            num_frames=ef - sf,
            actor_indices=[],
            prop_indices=[],
            include_world_pos=False,
            include_camera=True,
            include_props=False,
            include_fingers=False,
        )

    if not (dirty.actor_ids or dirty.props_dirty or dirty.camera_dirty or dirty.qa_dirty):
        return None

    actor_index_map = {aid: idx for idx, aid in enumerate(bundle.actor_ids)}
    prop_index_map = {pid: idx for idx, pid in enumerate(bundle.prop_ids)}

    if dirty.actor_ids:
        actor_indices: list[int] | None = [
            actor_index_map[aid] for aid in dirty.actor_ids if aid in actor_index_map
        ]
        if len(actor_indices) != len(dirty.actor_ids):
            actor_indices = None
    elif dirty.qa_dirty:
        # Pose overrides or prop-collision QA updates can modify actor tracks even when actor_ids is empty.
        actor_indices = None
    else:
        actor_indices = []

    if dirty.props_dirty:
        if dirty.prop_ids and all(pid in prop_index_map for pid in dirty.prop_ids):
            prop_indices: list[int] | None = [prop_index_map[pid] for pid in dirty.prop_ids]
        else:
            # Prop added/removed or global stage change: send all remaining props so 0-based IDs align.
            prop_indices = None
    else:
        prop_indices = []

    use_slice = (
        dirty.frame_range is not None
        and bool(dirty.actor_ids)
        and not dirty.props_dirty
    )
    if use_slice and dirty.frame_range is not None:
        sf = max(0, min(t_len - 1, dirty.frame_range.start))
        ef = max(sf + 1, min(t_len, dirty.frame_range.end))
    else:
        sf = 0
        ef = t_len

    return encode_vrf1(
        bundle,
        rev,
        start_frame=sf,
        num_frames=ef - sf,
        actor_indices=actor_indices,
        prop_indices=prop_indices,
        include_world_pos=include_world_pos,
        include_camera=bool(dirty.camera_dirty),
        include_props=bool(dirty.props_dirty),
        include_fingers=include_fingers,
    )
