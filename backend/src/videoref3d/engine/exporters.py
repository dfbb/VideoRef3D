"""Projection math and metadata exporters (``camera.json``, ``pose_2d.json``, ``cuts.otio``)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from videoref3d.schema.constants import FPS, SCHEMA_VERSION, VREF22_JOINTS
from videoref3d.schema.models import ProjectState


def compute_camera_matrices(
    cam_row: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute OpenCV intrinsics ``K (3, 3)`` and world-to-camera ``w2c (4, 4)``.

    Strictly matches Three.js ``PerspectiveCamera`` setup in ``sceneController.ts``:
    ``position = (px, py, pz)``, ``up = (0, 1, 0)``, ``lookAt(tx + shake_x, ty + shake_y, tz)``,
    followed by local ``rotateZ(roll_deg * pi / 180)``, converted to OpenCV pixel convention
    (origin top-left ``(0, 0)``, ``+u`` right, ``+v`` down, ``+z_cam`` forward).
    """
    row = np.asarray(cam_row, dtype=np.float64).reshape(-1)
    if row.shape[0] < 10:
        raise ValueError(f"cam_row must have at least 10 values, got {row.shape[0]}")
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f"width and height must be positive, got ({w}, {h})")

    px, py, pz, tx, ty, tz, fov_deg, roll_deg, shake_x, shake_y = (float(row[i]) for i in range(10))
    eye = np.array([px, py, pz], dtype=np.float64)
    target = np.array([tx + shake_x, ty + shake_y, tz], dtype=np.float64)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    # Match THREE.Matrix4.lookAt(eye, target, up) where camera looks along local -Z
    z_axis = eye - target
    z_norm = float(np.linalg.norm(z_axis))
    if z_norm < 1e-12:
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        z_axis = z_axis / z_norm

    x_axis = np.cross(up, z_axis)
    x_norm = float(np.linalg.norm(x_axis))
    if x_norm < 1e-12:
        z_pert = z_axis.copy()
        z_pert[2] += 1e-4
        z_axis = z_pert / float(np.linalg.norm(z_pert))
        x_axis = np.cross(up, z_axis)
        x_norm = float(np.linalg.norm(x_axis))
    x_axis = x_axis / x_norm
    y_axis = np.cross(z_axis, x_axis)

    # Local rotateZ(roll_rad): [x', y', z'] = [x, y, z] @ Rz(roll)
    if math.isfinite(roll_deg) and abs(roll_deg) > 1e-4:
        r = math.radians(roll_deg)
        cr, sr = math.cos(r), math.sin(r)
        x_rot = x_axis * cr + y_axis * sr
        y_rot = -x_axis * sr + y_axis * cr
        x_axis, y_axis = x_rot, y_rot

    # OpenGL camera (+X right, +Y up, -Z forward) -> OpenCV (+X right, +Y down, +Z forward)
    r_w2c = np.stack((x_axis, -y_axis, -z_axis), axis=0)
    t_w2c = -(r_w2c @ eye)

    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = r_w2c
    w2c[:3, 3] = t_w2c

    clamped_fov = fov_deg if (math.isfinite(fov_deg) and 8.0 <= fov_deg <= 120.0) else 39.6
    fy = (0.5 * float(h)) / math.tan(0.5 * math.radians(clamped_fov))
    fx = fy  # square pixels (matches Three.js aspect = width / height)
    cx = 0.5 * float(w)
    cy = 0.5 * float(h)

    K = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return K, w2c


def project_points_2d(
    points_3d: np.ndarray,
    K: np.ndarray,
    w2c: np.ndarray,
) -> np.ndarray:
    """Project 3D world points ``(..., 3)`` via OpenCV ``K, w2c`` to ``(..., 3)`` ``[u, v, z_cam]``."""
    pts = np.asarray(points_3d, dtype=np.float64)
    k_mat = np.asarray(K, dtype=np.float64)
    ext = np.asarray(w2c, dtype=np.float64)

    r_mat = ext[:3, :3]
    t_vec = ext[:3, 3]
    p_cam = pts @ r_mat.T + t_vec

    z_cam = p_cam[..., 2]
    safe_z = np.where(np.abs(z_cam) > 1e-8, z_cam, np.where(z_cam < 0.0, -1e-8, 1e-8))
    x_n = p_cam[..., 0] / safe_z
    y_n = p_cam[..., 1] / safe_z

    u = k_mat[0, 0] * x_n + k_mat[0, 1] * y_n + k_mat[0, 2]
    v = k_mat[1, 0] * x_n + k_mat[1, 1] * y_n + k_mat[1, 2]
    return np.stack((u, v, z_cam), axis=-1)


def build_camera_json(
    camera: np.ndarray,
    shot_idx: np.ndarray,
    project: ProjectState,
    width: int = 1280,
    height: int = 720,
) -> dict[str, Any]:
    """Build serializable ``camera.json`` payload with per-frame OpenCV ``K`` and ``w2c`` matrices."""
    cam = np.asarray(camera, dtype=np.float64)
    sidx = np.asarray(shot_idx, dtype=np.int64)
    t_len = cam.shape[0]
    shot_ids = [s.id for s in project.shots]

    frames: list[dict[str, Any]] = []
    for f in range(t_len):
        row = cam[f]
        si = int(sidx[f]) if f < sidx.shape[0] else 0
        sid = shot_ids[si] if 0 <= si < len(shot_ids) else f"shot_{si}"
        K, w2c = compute_camera_matrices(row, width, height)
        frames.append(
            {
                "frame": f,
                "shot_idx": si,
                "shot_id": sid,
                "position": [float(row[0]), float(row[1]), float(row[2])],
                "target": [float(row[3]), float(row[4]), float(row[5])],
                "fov_deg": float(row[6]),
                "roll_deg": float(row[7]),
                "shake": [float(row[8]), float(row[9])],
                "K": K.tolist(),
                "w2c": w2c.tolist(),
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "project_id": project.id,
        "fps": int(project.fps),
        "duration_frames": int(t_len),
        "width": int(width),
        "height": int(height),
        "convention": "opencv_top_left",
        "coordinate_system": "right_handed_y_up_meters",
        "sensor_height_mm": float(project.camera_rules.sensor_height_mm),
        "frames": frames,
    }


def build_pose_2d_json(
    world_joint_pos: np.ndarray,
    actor_ids: list[str],
    camera: np.ndarray,
    width: int = 1280,
    height: int = 720,
    fps: int = FPS,
) -> dict[str, Any]:
    """Build ``pose_2d.json`` projecting canonical ``world_joint_pos (N, T, 22, 3)`` into pixels."""
    wpos = np.asarray(world_joint_pos, dtype=np.float64)
    cam = np.asarray(camera, dtype=np.float64)
    t_len = cam.shape[0]
    w_f, h_f = float(width), float(height)

    frames: list[dict[str, Any]] = []
    for f in range(t_len):
        K, w2c = compute_camera_matrices(cam[f], width, height)
        actors_payload: dict[str, Any] = {}
        for a_idx, aid in enumerate(actor_ids):
            if a_idx >= wpos.shape[0] or f >= wpos.shape[1]:
                continue
            uvz = project_points_2d(wpos[a_idx, f], K, w2c)  # (22, 3)
            kps: list[list[float | int]] = []
            for j in range(uvz.shape[0]):
                u, v, z = float(uvz[j, 0]), float(uvz[j, 1]), float(uvz[j, 2])
                vis = 1 if (z > 0.0 and 0.0 <= u < w_f and 0.0 <= v < h_f) else 0
                kps.append([u, v, z, vis])
            actors_payload[aid] = {"keypoints_2d": kps}
        frames.append({"frame": f, "actors": actors_payload})

    return {
        "schema_version": SCHEMA_VERSION,
        "fps": int(fps),
        "duration_frames": int(t_len),
        "width": int(width),
        "height": int(height),
        "convention": "opencv_top_left",
        "joint_names": list(VREF22_JOINTS),
        "actor_ids": list(actor_ids),
        "frames": frames,
    }


def _rational_time(value: float, rate: float) -> dict[str, Any]:
    return {
        "OTIO_SCHEMA": "RationalTime.1",
        "rate": float(rate),
        "value": float(value),
    }


def _time_range(start_value: float, duration_value: float, rate: float) -> dict[str, Any]:
    return {
        "OTIO_SCHEMA": "TimeRange.1",
        "start_time": _rational_time(start_value, rate),
        "duration": _rational_time(duration_value, rate),
    }


def build_cuts_otio(project: ProjectState) -> dict[str, Any]:
    """Build OpenTimelineIO ``Timeline.1`` JSON whose Video track clips sum to ``duration_frames``."""
    rate = float(project.fps)
    total_frames = int(project.duration_frames)
    ordered = sorted(project.shots, key=lambda s: (s.frames.start, s.frames.end, s.id))

    children: list[dict[str, Any]] = []
    cursor = 0

    def _make_clip(name: str, start_f: int, dur_f: int, meta: dict[str, Any]) -> dict[str, Any]:
        return {
            "OTIO_SCHEMA": "Clip.1",
            "name": name,
            "metadata": meta,
            "source_range": _time_range(float(start_f), float(dur_f), rate),
            "media_references": {
                "DEFAULT_MEDIA": {
                    "OTIO_SCHEMA": "ExternalReference.1",
                    "name": "color_clay.mp4",
                    "target_url": "color_clay.mp4",
                    "available_range": _time_range(0.0, float(total_frames), rate),
                    "metadata": {},
                }
            },
            "active_media_reference_key": "DEFAULT_MEDIA",
            "effects": [],
            "markers": [],
            "enabled": True,
        }

    for shot in ordered:
        s = max(cursor, int(shot.frames.start))
        e = min(total_frames, int(shot.frames.end))
        if s > cursor:
            children.append(
                _make_clip(
                    f"gap_{cursor}_{s}",
                    cursor,
                    s - cursor,
                    {"shot_id": None, "preset": "static", "synthetic_fill": True},
                )
            )
            cursor = s
        if e > cursor:
            children.append(
                _make_clip(
                    shot.id,
                    cursor,
                    e - cursor,
                    {
                        "shot_id": shot.id,
                        "preset": shot.preset,
                        "lens_mm": float(shot.lens_mm),
                        "subject_ids": list(shot.subject_ids),
                        "notes": shot.notes,
                    },
                )
            )
            cursor = e

    if cursor < total_frames:
        children.append(
            _make_clip(
                f"shot_default_{cursor}_{total_frames}",
                cursor,
                total_frames - cursor,
                {"shot_id": None, "preset": "two_shot", "synthetic_fill": True},
            )
        )

    return {
        "OTIO_SCHEMA": "Timeline.1",
        "name": project.name or project.id,
        "global_start_time": _rational_time(0.0, rate),
        "metadata": {
            "videoref3d_schema_version": SCHEMA_VERSION,
            "project_id": project.id,
            "duration_frames": total_frames,
            "fps": int(project.fps),
        },
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "tracks",
            "metadata": {},
            "children": [
                {
                    "OTIO_SCHEMA": "Track.1",
                    "name": "Video",
                    "kind": "Video",
                    "metadata": {},
                    "children": children,
                    "source_range": None,
                    "effects": [],
                    "markers": [],
                    "enabled": True,
                }
            ],
            "source_range": None,
            "effects": [],
            "markers": [],
            "enabled": True,
        },
    }
