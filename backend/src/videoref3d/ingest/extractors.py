"""Pluggable offline motion extractors (Blender/SSH, FBX2glTF, BVH, glTF/GLB, Kimodo & SMPL-X NPZ)."""

from __future__ import annotations

import base64
import json
import math
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Protocol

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

_DEFAULT_VM_ROOT = Path("/Sites/tmp/VideoRef3D")
_DEFAULT_HOST_ROOT = Path("/Users/dfbb/Sites/tmp/VideoRef3D")


def _default_blender_script() -> Path:
    return Path(__file__).resolve().parents[4] / "scripts" / "extract_fbx_blender.py"


class SubprocessRunner(Protocol):
    """Injectable subprocess callable protocol for offline/mocked testing."""

    def __call__(
        self,
        args: Sequence[str],
        *,
        capture_output: bool = True,
        text: bool = True,
        check: bool = False,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]: ...


def map_vm_to_host_path(path: Path | str, vm_root: Path | str, host_root: Path | str) -> str:
    """Translate a Linux VM path inside ``vm_root`` to its shared macOS host POSIX path.

    Resolves ``..`` segments and symlinks before checking containment. Raises
    ``ValueError`` if ``path`` escapes ``vm_root``.
    """
    resolved_path = Path(path).resolve()
    resolved_vm_root = Path(vm_root).resolve()
    try:
        rel = resolved_path.relative_to(resolved_vm_root)
    except ValueError as exc:
        raise ValueError(
            f"Path {resolved_path} is outside vm_root {resolved_vm_root}; "
            "cannot map to shared host_root"
        ) from exc
    host_base = PurePosixPath(str(host_root).replace("\\", "/"))
    return str(host_base.joinpath(*rel.parts)) if rel.parts else str(host_base)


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


def _coerce_initial_transform(raw_tf: Any) -> dict[str, float] | None:
    if not isinstance(raw_tf, Mapping):
        return None
    dx = float(raw_tf.get("dx", 0.0))
    dy = float(raw_tf.get("dy", 0.0))
    dz = float(raw_tf.get("dz", 0.0))
    dyaw = float(raw_tf.get("dyaw_deg", raw_tf.get("dyaw", 0.0)))
    return {"dx": dx, "dy": dy, "dz": dz, "dyaw_deg": dyaw}


def _dict_to_raw_motion(
    payload: Mapping[str, Any],
    entry: Mapping[str, Any] | None = None,
) -> RawSkeletonMotion:
    meta_entry = entry or {}
    bone_names = [str(b) for b in payload["bone_names"]]
    parent_indices = [int(p) for p in payload["parent_indices"]]
    n_bones = len(bone_names)

    local_rot = np.asarray(payload["local_rot_xyzw"], dtype=np.float32)
    root_pos = np.asarray(payload["root_pos"], dtype=np.float32)
    if local_rot.ndim != 3 or local_rot.shape[1:] != (n_bones, 4):
        raise ValueError(f"Expected local_rot_xyzw (T, {n_bones}, 4), got {local_rot.shape}")
    if root_pos.ndim != 2 or root_pos.shape != (local_rot.shape[0], 3):
        raise ValueError(f"Expected root_pos ({local_rot.shape[0]}, 3), got {root_pos.shape}")

    if "rest_local_pos" in payload:
        rest_pos = np.asarray(payload["rest_local_pos"], dtype=np.float32)
    else:
        rest_pos = _build_canonical_rest_pos(bone_names)
    if "rest_local_rot_xyzw" in payload:
        rest_rot = np.asarray(payload["rest_local_rot_xyzw"], dtype=np.float32)
    else:
        rest_rot = q_identity((n_bones,), dtype=np.float32)

    fps = float(payload.get("fps", 24.0))
    root_scale = float(payload.get("root_scale", 1.0))
    name = str(payload.get("name") or meta_entry.get("action_name") or "Default")
    arm_idx = int(payload.get("armature_index", meta_entry.get("armature_index", 0)))
    source_file = str(meta_entry.get("source_file") or payload.get("source_file") or "")
    vm_path = str(meta_entry.get("vm_path") or payload.get("vm_path") or "")
    up_axis = payload.get("up_axis")
    up_axis_str = str(up_axis) if up_axis is not None else None

    metadata: dict[str, Any] = {}
    if isinstance(payload.get("metadata"), Mapping):
        metadata.update(payload["metadata"])
    metadata["action_name"] = name
    metadata["armature_index"] = arm_idx
    if vm_path:
        metadata["source_path"] = vm_path
    arm_name = payload.get("armature_name") or meta_entry.get("armature_name")
    if arm_name:
        metadata["armature_name"] = str(arm_name)
    init_tf = _coerce_initial_transform(
        payload.get("initial_transform") or meta_entry.get("initial_transform")
    )
    if init_tf is not None:
        metadata["initial_transform"] = init_tf

    return RawSkeletonMotion(
        name=name,
        fps=fps,
        bone_names=bone_names,
        parent_indices=parent_indices,
        rest_local_pos=rest_pos,
        rest_local_rot_xyzw=q_normalize(rest_rot).astype(np.float32),
        local_rot_xyzw=q_normalize(local_rot).astype(np.float32),
        root_pos=root_pos,
        root_scale=root_scale,
        source_file=source_file,
        armature_index=arm_idx,
        up_axis=up_axis_str,
        metadata=metadata,
    )


def _load_blender_payload(payload_path: Path, entry: Mapping[str, Any]) -> RawSkeletonMotion:
    if payload_path.suffix.lower() == ".json":
        data = json.loads(payload_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {payload_path}")
        return _dict_to_raw_motion(data, entry)

    if payload_path.suffix.lower() == ".npz":
        with np.load(payload_path, allow_pickle=False) as z:
            meta_raw = str(z["metadata_json"].item()) if "metadata_json" in z else "{}"
            meta = json.loads(meta_raw) if meta_raw else {}
            payload: dict[str, Any] = {
                "name": meta.get("name") or entry.get("action_name") or payload_path.stem,
                "armature_index": meta.get("armature_index", entry.get("armature_index", 0)),
                "armature_name": meta.get("armature_name", entry.get("armature_name", "")),
                "source_file": meta.get("source_file", entry.get("source_file", "")),
                "vm_path": meta.get("vm_path", entry.get("vm_path", "")),
                "up_axis": meta.get("up_axis"),
                "initial_transform": meta.get("initial_transform") or entry.get("initial_transform"),
                "bone_names": [str(x) for x in z["bone_names"].tolist()],
                "parent_indices": [int(x) for x in z["parent_indices"].tolist()],
                "rest_local_pos": np.asarray(z["rest_local_pos"], dtype=np.float32),
                "rest_local_rot_xyzw": np.asarray(z["rest_local_rot_xyzw"], dtype=np.float32),
                "local_rot_xyzw": np.asarray(z["local_rot_xyzw"], dtype=np.float32),
                "root_pos": np.asarray(z["root_pos"], dtype=np.float32),
                "fps": float(z["fps"].item()) if "fps" in z else 24.0,
                "root_scale": float(z["root_scale"].item()) if "root_scale" in z else 1.0,
            }
            return _dict_to_raw_motion(payload, entry)

    raise ValueError(f"Unsupported Blender payload file extension: {payload_path}")


class BlenderExtractor:
    """Batch FBX extractor running headless Blender locally or over SSH (``blender-ssh``)."""

    def __init__(
        self,
        mode: Literal["blender", "blender-ssh"] = "blender-ssh",
        ssh_host: str = "dfbb@mac-host",
        blender_bin: str = "blender",
        vm_root: Path = _DEFAULT_VM_ROOT,
        host_root: Path = _DEFAULT_HOST_ROOT,
        script_path: Path | None = None,
        runner: SubprocessRunner | None = None,
        timeout: float = 600.0,
    ) -> None:
        if mode not in ("blender", "blender-ssh"):
            raise ValueError(f"Unsupported BlenderExtractor mode {mode!r}")
        self.mode: Literal["blender", "blender-ssh"] = mode
        self.ssh_host = ssh_host
        self.blender_bin = blender_bin
        self.vm_root = Path(vm_root)
        self.host_root = Path(host_root)
        self._explicit_script = script_path is not None
        self.script_path = Path(script_path) if script_path is not None else _default_blender_script()
        self.runner: SubprocessRunner = runner if runner is not None else subprocess.run
        self.timeout = float(timeout)

    def _run(self, cmd: list[str], timeout: float | None = None) -> subprocess.CompletedProcess[str]:
        return self.runner(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=self.timeout if timeout is None else timeout,
        )

    def _resolve_script_arg(self, work_dir: Path) -> str:
        if self.mode == "blender":
            return str(self.script_path.resolve())
        try:
            return map_vm_to_host_path(self.script_path, self.vm_root, self.host_root)
        except ValueError:
            if self._explicit_script:
                raise
            # Default repository script outside a custom vm_root (e.g. isolated workspace/tmp_path):
            # stage a copy inside work_dir on the shared mount so the remote host can execute it.
            staged = work_dir / "extract_fbx_blender.py"
            if self.script_path.is_file():
                shutil.copy2(self.script_path, staged)
            return map_vm_to_host_path(staged, self.vm_root, self.host_root)

    def check_environment(self) -> dict[str, Any]:
        """Probe Blender version and shared mount availability without mutating files."""
        vm_exists = self.vm_root.is_dir()
        script_exists = self.script_path.is_file()
        ver_cmd = (
            ["ssh", self.ssh_host, self.blender_bin, "--version"]
            if self.mode == "blender-ssh"
            else [self.blender_bin, "--version"]
        )
        try:
            ver_proc = self._run(ver_cmd, timeout=30.0)
        except OSError as exc:
            return {
                "ok": False,
                "mode": self.mode,
                "ssh_host": self.ssh_host if self.mode == "blender-ssh" else None,
                "blender_version": "",
                "vm_root_exists": vm_exists,
                "host_root_exists": False if self.mode == "blender-ssh" else vm_exists,
                "script_exists": script_exists,
                "error": str(exc),
            }

        first_line = (ver_proc.stdout or "").strip().splitlines()
        blender_version = first_line[0].strip() if first_line else ""
        if ver_proc.returncode != 0:
            err = (ver_proc.stderr or ver_proc.stdout or f"exit code {ver_proc.returncode}").strip()
            return {
                "ok": False,
                "mode": self.mode,
                "ssh_host": self.ssh_host if self.mode == "blender-ssh" else None,
                "blender_version": blender_version,
                "vm_root_exists": vm_exists,
                "host_root_exists": False if self.mode == "blender-ssh" else vm_exists,
                "script_exists": script_exists,
                "error": err,
            }

        host_exists = vm_exists
        host_err: str | None = None
        if self.mode == "blender-ssh":
            host_path = str(PurePosixPath(str(self.host_root).replace("\\", "/")))
            probe_proc = self._run(["ssh", self.ssh_host, "test", "-d", host_path], timeout=30.0)
            host_exists = probe_proc.returncode == 0
            if not host_exists:
                host_err = (probe_proc.stderr or f"Remote host_root missing: {host_path}").strip()

        ok = bool(blender_version or ver_proc.returncode == 0) and vm_exists and host_exists and script_exists
        return {
            "ok": ok,
            "mode": self.mode,
            "ssh_host": self.ssh_host if self.mode == "blender-ssh" else None,
            "blender_version": blender_version,
            "vm_root_exists": vm_exists,
            "host_root_exists": host_exists,
            "script_exists": script_exists,
            "error": host_err,
        }

    def extract_batch(
        self,
        fbx_paths: list[Path],
        work_dir: Path,
        batch_size: int = 32,
    ) -> tuple[list[RawSkeletonMotion], list[dict[str, Any]]]:
        """Extract raw skeleton motions for a list of FBX files in batched Blender invocations."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if not fbx_paths:
            return [], []

        work_root = Path(work_dir)
        work_root.mkdir(parents=True, exist_ok=True)
        script_arg = self._resolve_script_arg(work_root)

        motions: list[RawSkeletonMotion] = []
        errors: list[dict[str, Any]] = []

        for chunk_idx in range(0, len(fbx_paths), batch_size):
            chunk = [Path(p) for p in fbx_paths[chunk_idx : chunk_idx + batch_size]]
            batch_no = chunk_idx // batch_size
            chunk_out = work_root / f"batch_{batch_no:04d}"
            chunk_out.mkdir(parents=True, exist_ok=True)
            manifest_path = work_root / f"manifest_{batch_no:04d}.json"

            manifest_entries: list[dict[str, str]] = []
            for fp in chunk:
                resolved = fp.resolve()
                mapped = (
                    map_vm_to_host_path(resolved, self.vm_root, self.host_root)
                    if self.mode == "blender-ssh"
                    else str(resolved)
                )
                manifest_entries.append(
                    {
                        "path": mapped,
                        "vm_path": str(resolved),
                        "source_file": fp.name,
                    }
                )
            manifest_path.write_text(
                json.dumps({"files": manifest_entries}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            manifest_arg = (
                map_vm_to_host_path(manifest_path, self.vm_root, self.host_root)
                if self.mode == "blender-ssh"
                else str(manifest_path.resolve())
            )
            out_arg = (
                map_vm_to_host_path(chunk_out, self.vm_root, self.host_root)
                if self.mode == "blender-ssh"
                else str(chunk_out.resolve())
            )

            blender_cmd = [
                self.blender_bin,
                "--background",
                "--python",
                script_arg,
                "--",
                "--manifest",
                manifest_arg,
                "--out-dir",
                out_arg,
            ]
            cmd = ["ssh", self.ssh_host, *blender_cmd] if self.mode == "blender-ssh" else blender_cmd

            try:
                proc = self._run(cmd)
            except OSError as exc:
                for entry in manifest_entries:
                    errors.append(
                        {
                            "source_file": entry["source_file"],
                            "vm_path": entry["vm_path"],
                            "action_name": "",
                            "armature_index": 0,
                            "error": f"Blender launch failed: {exc}",
                        }
                    )
                continue

            summary_path = chunk_out / "batch_summary.json"
            if summary_path.is_file():
                try:
                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                except ValueError as exc:
                    for entry in manifest_entries:
                        errors.append(
                            {
                                "source_file": entry["source_file"],
                                "vm_path": entry["vm_path"],
                                "action_name": "",
                                "armature_index": 0,
                                "error": f"Invalid batch_summary.json: {exc}",
                            }
                        )
                    continue

                reported_errors: set[str] = set()
                for err in summary.get("errors", ()):
                    src = str(err.get("source_file", ""))
                    vmp = str(err.get("vm_path", ""))
                    reported_errors.add(vmp or src)
                    errors.append(
                        {
                            "source_file": src,
                            "vm_path": vmp,
                            "action_name": str(err.get("action_name", "")),
                            "armature_index": int(err.get("armature_index", 0)),
                            "error": str(err.get("error") or err.get("error_message") or "unknown error"),
                        }
                    )

                succeeded_files: set[str] = set()
                for out_entry in summary.get("outputs", ()):
                    src = str(out_entry.get("source_file", ""))
                    vmp = str(out_entry.get("vm_path", ""))
                    act = str(out_entry.get("action_name", ""))
                    arm_idx = int(out_entry.get("armature_index", 0))
                    try:
                        if "bone_names" in out_entry:
                            raw_motion = _dict_to_raw_motion(out_entry, out_entry)
                        else:
                            pf_raw = str(out_entry["payload_file"])
                            pf = Path(pf_raw)
                            if not pf.is_absolute():
                                pf = chunk_out / pf
                            raw_motion = _load_blender_payload(pf, out_entry)
                        motions.append(raw_motion)
                        succeeded_files.add(vmp or src)
                    except Exception as exc:  # noqa: BLE001
                        errors.append(
                            {
                                "source_file": src,
                                "vm_path": vmp,
                                "action_name": act,
                                "armature_index": arm_idx,
                                "error": f"Failed loading extracted payload: {exc}",
                            }
                        )

                if proc.returncode != 0:
                    stderr_msg = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
                    for entry in manifest_entries:
                        key = entry["vm_path"] or entry["source_file"]
                        if key not in succeeded_files and key not in reported_errors:
                            errors.append(
                                {
                                    "source_file": entry["source_file"],
                                    "vm_path": entry["vm_path"],
                                    "action_name": "",
                                    "armature_index": 0,
                                    "error": f"Blender exited with {proc.returncode}: {stderr_msg[:300]}",
                                }
                            )
            else:
                msg = (
                    (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
                    if proc.returncode != 0
                    else f"Missing batch_summary.json in {chunk_out}"
                )
                for entry in manifest_entries:
                    errors.append(
                        {
                            "source_file": entry["source_file"],
                            "vm_path": entry["vm_path"],
                            "action_name": "",
                            "armature_index": 0,
                            "error": msg[:400],
                        }
                    )

        return motions, errors


class Fbx2GltfExtractor:
    """Lightweight FBX extractor converting FBX -> GLB via ``FBX2glTF`` then delegating to glTF."""

    def __init__(
        self,
        binary: str = "FBX2glTF",
        runner: SubprocessRunner | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.binary = binary
        self.runner: SubprocessRunner = runner if runner is not None else subprocess.run
        self.timeout = float(timeout)
        self._gltf = NativeGltfExtractor()

    def extract_file(self, fbx_path: Path | str, work_dir: Path | str) -> list[RawSkeletonMotion]:
        src = Path(fbx_path)
        out_dir = Path(work_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_glb = out_dir / f"{src.stem}.glb"
        cmd = [self.binary, "--binary", "--input", str(src), "--output", str(out_glb)]
        proc = self.runner(cmd, capture_output=True, text=True, check=False, timeout=self.timeout)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
            raise RuntimeError(f"FBX2glTF failed on {src.name}: {err[:300]}")
        if not out_glb.is_file():
            # FBX2glTF sometimes appends .glb even when already present or strips it.
            alt = out_dir / f"{src.stem}_out" / f"{src.stem}.glb"
            if alt.is_file():
                out_glb = alt
            else:
                raise FileNotFoundError(f"FBX2glTF did not emit expected GLB: {out_glb}")
        motions = self._gltf.extract_file(out_glb)
        for m in motions:
            m.source_file = src.name
            m.metadata["source_path"] = str(src.resolve())
        return motions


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

            # Identify rotation array and infer joint count
            rot_kind: str | None = None
            rot_arr: np.ndarray | None = None
            for rk in (
                "local_rot_mats",
                "local_rot_xyzw",
                "local_rotations",
                "local_rot_wxyz",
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
                metadata={
                    "action_name": npz_path.stem,
                    "armature_index": 0,
                    "source_path": str(npz_path.resolve()),
                    "format": "kimodo_npz",
                },
            )
        ]


def _build_smplx_topology(num_joints: int) -> tuple[list[str], list[int]]:
    names = list(_SMPLX_BODY_NAMES)
    parents = list(_SMPLX_BODY_PARENTS)
    if num_joints < 22:
        raise ValueError(f"SMPL-X poses require at least 22 joints (66 floats), got {num_joints}")
    if num_joints > 22:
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

    bone_names, parents = _build_smplx_topology(n_joints)
    local_rot = _axis_angle_to_quat_xyzw(aa)
    rest_pos = _build_canonical_rest_pos(bone_names, _SMPLX_TO_VREF22)
    rest_rot = q_identity((n_joints,), dtype=np.float32)

    trans: np.ndarray | None = None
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

            has_person_keys = "person1" in keys or "person2" in keys

        # Case 3: Multi-person object dict arrays (Interact2Ar: person1={...}, person2={...})
        if has_person_keys:
            with np.load(npz_path, allow_pickle=True) as z_obj:
                top_fps_obj = 30.0
                for fk in ("mocap_frame_rate", "mocap_framerate", "fps", "frame_rate"):
                    if fk in z_obj.files:
                        fv = float(np.asarray(z_obj[fk]).reshape(-1)[0])
                        if fv > 0 and math.isfinite(fv):
                            top_fps_obj = fv
                        break
                person_keys = [k for k in sorted(z_obj.files) if k.startswith("person")]
                motions: list[RawSkeletonMotion] = []
                for arm_idx, pk in enumerate(person_keys):
                    val = z_obj[pk]
                    if isinstance(val, np.ndarray) and val.dtype == object and val.ndim == 0:
                        item = val.item()
                    elif isinstance(val, np.ndarray) and val.dtype.kind in ("U", "S") and val.ndim == 0:
                        item = json.loads(str(val.item()))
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
                            default_fps=top_fps_obj,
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
