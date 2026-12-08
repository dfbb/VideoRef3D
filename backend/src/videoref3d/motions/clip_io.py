"""Canonical ``.vrefclip.npz`` binary motion storage, foot-contact detection, and LRU cache."""

from __future__ import annotations

import json
import os
import tempfile
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from videoref3d.motions.quat import q_normalize
from videoref3d.schema.constants import (
    FPS,
    VREF22_CANONICAL_HEIGHT_M,
    VREF22_HIP_HEIGHT_M,
    VREF22_INDEX,
)

FORMAT_VERSION = "vrefclip_v1"
_LEFT_FOOT_IDX = VREF22_INDEX["LeftFoot"]
_RIGHT_FOOT_IDX = VREF22_INDEX["RightFoot"]


def compute_foot_contact(
    world_pos: np.ndarray,
    fps: int = FPS,
    height_thresh: float = 0.12,
    speed_thresh: float = 0.15,
) -> np.ndarray:
    """Detect per-frame binary left/right foot contact ``(T, 2) uint8``.

    A foot is marked grounded (``1``) when its ankle/foot joint Y height is
    strictly below ``height_thresh`` (m) and 3D linear speed is below ``speed_thresh`` (m/s).
    """
    wp = np.asarray(world_pos, dtype=np.float64)
    if wp.ndim != 3 or wp.shape[1:] != (22, 3):
        raise ValueError(f"world_pos must have shape (T, 22, 3), got {wp.shape}")

    t_len = wp.shape[0]
    if t_len == 0:
        return np.zeros((0, 2), dtype=np.uint8)

    feet = wp[:, [_LEFT_FOOT_IDX, _RIGHT_FOOT_IDX], :]  # (T, 2, 3)
    heights = feet[:, :, 1]

    if t_len == 1:
        speeds = np.zeros((1, 2), dtype=np.float64)
    else:
        vel = np.empty_like(feet)
        vel[0] = (feet[1] - feet[0]) * float(fps)
        vel[-1] = (feet[-1] - feet[-2]) * float(fps)
        if t_len > 2:
            vel[1:-1] = (feet[2:] - feet[:-2]) * (0.5 * float(fps))
        speeds = np.linalg.norm(vel, axis=-1)

    contact = (heights < float(height_thresh)) & (speeds < float(speed_thresh))
    return contact.astype(np.uint8)


@dataclass
class MotionClip:
    """In-memory canonical ``vref22`` motion clip at integer 24 FPS."""

    clip_id: str
    fps: int = FPS
    local_rot_xyzw: np.ndarray = field(default_factory=lambda: np.zeros((0, 22, 4), dtype=np.float32))
    root_pos: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    foot_contact: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.uint8))
    finger_rot_xyzw: np.ndarray | None = None
    entry_feat: np.ndarray | None = None
    exit_feat: np.ndarray | None = None
    source_hip_height_m: float = VREF22_HIP_HEIGHT_M
    source_height_m: float = VREF22_CANONICAL_HEIGHT_M
    hand_pose: str = "relaxed"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.fps = int(self.fps)
        self.local_rot_xyzw = np.asarray(self.local_rot_xyzw, dtype=np.float32)
        self.root_pos = np.asarray(self.root_pos, dtype=np.float32)
        self.foot_contact = np.asarray(self.foot_contact, dtype=np.uint8)
        if self.finger_rot_xyzw is not None:
            self.finger_rot_xyzw = np.asarray(self.finger_rot_xyzw, dtype=np.float32)
        if self.entry_feat is not None:
            self.entry_feat = np.asarray(self.entry_feat, dtype=np.float16)
        if self.exit_feat is not None:
            self.exit_feat = np.asarray(self.exit_feat, dtype=np.float16)
        self.source_hip_height_m = float(self.source_hip_height_m)
        self.source_height_m = float(self.source_height_m)

    @property
    def num_frames(self) -> int:
        return int(self.root_pos.shape[0])

    @property
    def duration_sec(self) -> float:
        return self.num_frames / float(self.fps) if self.fps > 0 else 0.0


def save_clip(
    clip: MotionClip,
    path: Path | str,
    precision: Literal["fp16", "fp32"] = "fp16",
) -> Path:
    """Serialize a ``MotionClip`` to an uncompressed ``.vrefclip.npz`` archive.

    Metadata is JSON-encoded so loading strictly uses ``allow_pickle=False``.
    """
    if precision not in ("fp16", "fp32"):
        raise ValueError(f"Unsupported precision {precision!r}; expected 'fp16' or 'fp32'")

    rot_dtype = np.float16 if precision == "fp16" else np.float32
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, np.ndarray] = {
        "format_version": np.array(FORMAT_VERSION),
        "clip_id": np.array(clip.clip_id),
        "fps": np.array(clip.fps, dtype=np.int32),
        "source_hip_height_m": np.array(clip.source_hip_height_m, dtype=np.float32),
        "source_height_m": np.array(clip.source_height_m, dtype=np.float32),
        "hand_pose": np.array(clip.hand_pose),
        "metadata_json": np.array(json.dumps(clip.metadata, ensure_ascii=False)),
        "local_rot_xyzw": q_normalize(clip.local_rot_xyzw).astype(rot_dtype),
        "root_pos": np.asarray(clip.root_pos, dtype=np.float32),
        "foot_contact": np.asarray(clip.foot_contact, dtype=np.uint8),
    }
    if clip.finger_rot_xyzw is not None:
        payload["finger_rot_xyzw"] = q_normalize(clip.finger_rot_xyzw).astype(rot_dtype)
    if clip.entry_feat is not None:
        payload["entry_feat"] = np.asarray(clip.entry_feat, dtype=np.float16)
    if clip.exit_feat is not None:
        payload["exit_feat"] = np.asarray(clip.exit_feat, dtype=np.float16)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=out_path.parent,
            prefix=f".{out_path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            np.savez(fh, **payload)
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def load_clip(path: Path | str) -> MotionClip:
    """Load a ``.vrefclip.npz`` archive and auto-renormalize quaternions to unit length."""
    in_path = Path(path)
    with np.load(in_path, allow_pickle=False) as data:
        raw_rot = np.asarray(data["local_rot_xyzw"], dtype=np.float32)
        local_rot = q_normalize(raw_rot).astype(np.float32, copy=False)

        finger_rot = None
        if "finger_rot_xyzw" in data:
            finger_raw = np.asarray(data["finger_rot_xyzw"], dtype=np.float32)
            finger_rot = q_normalize(finger_raw).astype(np.float32, copy=False)

        entry_feat = np.asarray(data["entry_feat"], dtype=np.float16) if "entry_feat" in data else None
        exit_feat = np.asarray(data["exit_feat"], dtype=np.float16) if "exit_feat" in data else None

        meta_raw = str(data["metadata_json"].item()) if "metadata_json" in data else "{}"
        metadata = json.loads(meta_raw) if meta_raw else {}

        return MotionClip(
            clip_id=str(data["clip_id"].item()),
            fps=int(data["fps"].item()),
            local_rot_xyzw=local_rot,
            root_pos=np.asarray(data["root_pos"], dtype=np.float32),
            foot_contact=np.asarray(data["foot_contact"], dtype=np.uint8),
            finger_rot_xyzw=finger_rot,
            entry_feat=entry_feat,
            exit_feat=exit_feat,
            source_hip_height_m=float(data["source_hip_height_m"].item()),
            source_height_m=float(data["source_height_m"].item()),
            hand_pose=str(data["hand_pose"].item()) if "hand_pose" in data else "relaxed",
            metadata=metadata,
        )


class ClipCache:
    """In-memory LRU cache for hot ``MotionClip`` instances."""

    def __init__(self, max_items: int = 256) -> None:
        if max_items <= 0:
            raise ValueError(f"max_items must be positive, got {max_items}")
        self.max_items = int(max_items)
        self._items: OrderedDict[str, MotionClip] = OrderedDict()
        self.hits: int = 0
        self.misses: int = 0

    def _norm_key(self, key: str | Path) -> str:
        return str(key)

    def get(self, key: str | Path) -> MotionClip | None:
        k = self._norm_key(key)
        clip = self._items.get(k)
        if clip is None:
            self.misses += 1
            return None
        self._items.move_to_end(k)
        self.hits += 1
        return clip

    def put(self, key: str | Path, clip: MotionClip) -> None:
        k = self._norm_key(key)
        self._items[k] = clip
        self._items.move_to_end(k)
        while len(self._items) > self.max_items:
            self._items.popitem(last=False)

    def get_or_load(self, path: Path | str, clip_id: str | None = None) -> MotionClip:
        p = Path(path)
        key = clip_id if clip_id is not None else str(p.resolve())
        cached = self.get(key)
        if cached is not None:
            return cached
        clip = load_clip(p)
        self.put(key, clip)
        return clip

    def invalidate(self, key: str | Path) -> bool:
        k = self._norm_key(key)
        return self._items.pop(k, None) is not None

    def clear(self) -> None:
        self._items.clear()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, (str, Path)):
            return False
        return self._norm_key(key) in self._items
