"""Standalone headless Blender batch FBX skeleton/animation extractor.

Invocation (run inside Blender's bundled Python)::

    blender --background --python scripts/extract_fbx_blender.py -- \\
        --manifest /path/to/manifest.json \\
        --out-dir /path/to/out_dir

Key capabilities:
- Single Blender process iterates an entire batch of FBX files (avoids cold starts).
- Multi-Take (1 -> N): iterates all ``bpy.data.actions`` per imported FBX with
  clean fallback when an FBX carries no action datablocks.
- Dual / Multi-Armature: exports every ``ARMATURE`` object (``armature_index = 0, 1, ...``)
  and records each armature's initial world transform ``(dx, dz, dyaw_deg)`` in
  right-handed Y-up meters (+Z forward) for dual-actor combat pairing.
- Cross-version Action API compatibility: supports BOTH Blender 4.4+/5.x layered
  ``Action`` (``layers -> strips -> channelbags -> fcurves`` + ``slots``) AND
  legacy Blender 3.6–4.3 ``action.fcurves``.
- Per-file and per-action error isolation captured in ``batch_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - Blender always bundles numpy
    np = None  # type: ignore[assignment]

try:
    import bpy  # type: ignore[import-not-found]
except ImportError:
    bpy = None  # type: ignore[assignment]


_POSE_BONE_PATH_RE = re.compile(r'^pose\.bones\["([^"]+)"\]')


def _iter_action_fcurves(action: Any, slot: Any | None = None) -> Iterator[Any]:
    """Yield all F-Curves from a Blender ``Action`` across Blender 3.6–5.x.

    - Blender 4.4+ / 5.x: traverses ``action.layers -> strip.channelbags -> bag.fcurves``
      (optionally filtering to ``slot`` when specified via ``strip.channelbag(slot)``
      or ``bag.slot_handle``).
    - Blender 3.6–4.3 (legacy): falls back to ``action.fcurves``.
    """
    if action is None:
        return

    yielded = False
    layers = getattr(action, "layers", None)
    if layers is not None:
        slot_handle = getattr(slot, "handle", None) if slot is not None else None
        for layer in layers:
            strips = getattr(layer, "strips", None) or ()
            for strip in strips:
                # Direct Blender 4.4+/5.x helper when a specific slot is requested
                if slot is not None and hasattr(strip, "channelbag"):
                    try:
                        bag = strip.channelbag(slot)
                    except TypeError:
                        bag = None
                    if bag is not None:
                        for fcurve in getattr(bag, "fcurves", None) or ():
                            yielded = True
                            yield fcurve
                        continue

                channelbags = getattr(strip, "channelbags", None) or ()
                for bag in channelbags:
                    if slot_handle is not None:
                        bag_handle = getattr(bag, "slot_handle", None)
                        if bag_handle is not None and bag_handle != slot_handle:
                            continue
                    for fcurve in getattr(bag, "fcurves", None) or ():
                        yielded = True
                        yield fcurve

    if yielded:
        return

    legacy_fcurves = getattr(action, "fcurves", None)
    if legacy_fcurves is not None:
        for fcurve in legacy_fcurves:
            yield fcurve


def _select_action_slot(action: Any, target_obj: Any) -> Any | None:
    """Pick the best Blender 4.4+/5.x ``ActionSlot`` for ``target_obj`` if layered."""
    slots = getattr(action, "slots", None)
    if not slots:
        return None
    obj_name = getattr(target_obj, "name", "")
    fallback: Any | None = None
    for slot in slots:
        target_id_type = getattr(slot, "target_id_type", "OBJECT")
        if target_id_type not in ("OBJECT", "UNSPECIFIED", None, ""):
            continue
        if fallback is None:
            fallback = slot
        name_display = getattr(slot, "name_display", "")
        identifier = getattr(slot, "identifier", "")
        if obj_name and (name_display == obj_name or identifier == f"OB{obj_name}"):
            return slot
    return fallback


def _bind_action_to_object(arm_obj: Any, action: Any) -> Any | None:
    """Bind ``action`` (and compatible Blender 4.4+/5.x slot) to ``arm_obj``."""
    if arm_obj.animation_data is None:
        arm_obj.animation_data_create()
    anim_data = arm_obj.animation_data
    anim_data.action = action
    slot = _select_action_slot(action, arm_obj)
    if slot is not None and hasattr(anim_data, "action_slot"):
        try:
            anim_data.action_slot = slot
        except (AttributeError, RuntimeError, TypeError):
            pass
    return slot


def _action_pose_bone_names(action: Any, slot: Any | None = None) -> set[str]:
    """Collect pose bone names referenced by an action's F-Curves."""
    names: set[str] = set()
    for fcurve in _iter_action_fcurves(action, slot=slot):
        dp = getattr(fcurve, "data_path", "")
        match = _POSE_BONE_PATH_RE.match(dp)
        if match:
            names.add(match.group(1))
    return names


def _action_frame_range(action: Any, scene: Any, slot: Any | None = None) -> tuple[int, int]:
    """Determine inclusive integer ``(frame_start, frame_end)`` for an action."""
    if action is None:
        f_start = int(getattr(scene, "frame_start", 1))
        return f_start, f_start

    min_f = float("inf")
    max_f = float("-inf")
    for fcurve in _iter_action_fcurves(action, slot=slot):
        for kp in getattr(fcurve, "keyframe_points", None) or ():
            co = getattr(kp, "co", None)
            if co is not None:
                fx = float(co[0])
                min_f = min(min_f, fx)
                max_f = max(max_f, fx)

    if math.isfinite(min_f) and math.isfinite(max_f):
        start = math.floor(min_f)
        end = math.ceil(max_f)
        return start, max(start, end)

    fr = getattr(action, "frame_range", None)
    if fr is not None and len(fr) >= 2:
        start = math.floor(float(fr[0]))
        end = math.ceil(float(fr[1]))
        return start, max(start, end)

    f_start = int(getattr(scene, "frame_start", 1))
    f_end = int(getattr(scene, "frame_end", f_start))
    return f_start, max(f_start, f_end)


def _quat_wxyz_to_xyzw(q: Any) -> tuple[float, float, float, float]:
    """Convert Blender ``Quaternion(w, x, y, z)`` to unit ``(x, y, z, w)``."""
    x, y, z, w = float(q.x), float(q.y), float(q.z), float(q.w)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    inv = 1.0 / norm
    return (x * inv, y * inv, z * inv, w * inv)


def _zup_world_matrix_to_yup_spawn(matrix_world: Any) -> dict[str, float]:
    """Convert a Blender Z-up 4x4 world matrix to Y-up spawn ``(dx, dy, dz, dyaw_deg)``.

    Uses right-handed Z-up -> Y-up mapping ``(x, y, z)_zup -> (x, z, -y)_yup``
    (i.e. -90 deg around +X) with yaw = 0 facing ``+Z``.
    """
    loc = matrix_world.to_translation()
    dx = float(loc.x)
    dy = float(loc.z)
    dz = float(-loc.y)

    # Blender armature forward in Z-up is typically -Y (which maps to +Z in Y-up).
    rot3 = matrix_world.to_3x3().normalized()
    fwd_x_zup = -float(rot3[0][1])
    fwd_y_zup = -float(rot3[1][1])
    # Convert horizontal forward vector (x, y)_zup -> (x, -y)_yup = (fx, fz)
    fx = fwd_x_zup
    fz = -fwd_y_zup
    if fx * fx + fz * fz < 1e-8:
        dyaw_deg = 0.0
    else:
        dyaw_deg = math.degrees(math.atan2(fx, fz))
    return {
        "dx": round(dx, 6),
        "dy": round(dy, 6),
        "dz": round(dz, 6),
        "dyaw_deg": round(dyaw_deg, 4),
    }


def _slugify(value: str, fallback: str = "item") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_")
    return cleaned[:64] if cleaned else fallback


def _load_manifest(manifest_path: Path) -> list[dict[str, str]]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        entries_raw = raw
    elif isinstance(raw, dict) and isinstance(raw.get("files"), list):
        entries_raw = raw["files"]
    else:
        raise TypeError(f"Unsupported manifest format in {manifest_path}")

    entries: list[dict[str, str]] = []
    for item in entries_raw:
        if isinstance(item, str):
            entries.append({"path": item, "vm_path": item, "source_file": Path(item).name})
        elif isinstance(item, dict) and item.get("path"):
            p = str(item["path"])
            entries.append(
                {
                    "path": p,
                    "vm_path": str(item.get("vm_path", p)),
                    "source_file": str(item.get("source_file", Path(p).name)),
                }
            )
    return entries


def _extract_armature_action(
    arm_obj: Any,
    armature_index: int,
    action: Any | None,
    action_name: str,
    scene: Any,
) -> dict[str, Any]:
    """Sample a single ``(armature, action)`` pair across its frame range."""
    data_bones = list(arm_obj.data.bones)
    if not data_bones:
        raise ValueError(f"Armature {arm_obj.name!r} has zero bones")

    bone_names = [str(b.name) for b in data_bones]
    name_to_idx = {name: i for i, name in enumerate(bone_names)}
    parent_indices = [
        name_to_idx[b.parent.name] if b.parent is not None and b.parent.name in name_to_idx else -1
        for b in data_bones
    ]

    # Rest local transforms in armature space
    rest_local_pos: list[list[float]] = []
    rest_local_rot_xyzw: list[list[float]] = []
    for bone in data_bones:
        if bone.parent is not None:
            local_m = bone.parent.matrix_local.inverted_safe() @ bone.matrix_local
        else:
            local_m = bone.matrix_local
        t = local_m.to_translation()
        q = _quat_wxyz_to_xyzw(local_m.to_quaternion())
        rest_local_pos.append([float(t.x), float(t.y), float(t.z)])
        rest_local_rot_xyzw.append([q[0], q[1], q[2], q[3]])

    # Choose root translation bone (prefer Hips/Pelvis if under an extra Root bone)
    root_bones = [i for i, p in enumerate(parent_indices) if p == -1]
    root_idx = root_bones[0] if root_bones else 0
    hips_idx = root_idx
    for i, name in enumerate(bone_names):
        low = name.lower()
        if low in ("hips", "pelvis", "mixamorig:hips", "bip001 pelvis", "bip01 pelvis"):
            hips_idx = i
            break

    slot = None
    if action is not None:
        slot = _bind_action_to_object(arm_obj, action)
    f_start, f_end = _action_frame_range(action, scene, slot=slot)
    fps_base = float(scene.render.fps_base) if getattr(scene.render, "fps_base", 1.0) else 1.0
    fps = float(scene.render.fps) / fps_base if fps_base > 0 else 24.0

    scale_vec = arm_obj.scale
    root_scale = float((abs(scale_vec.x) + abs(scale_vec.y) + abs(scale_vec.z)) / 3.0)
    if root_scale <= 1e-8:
        root_scale = 1.0

    # Evaluate frame 0 world transform for dual-skeleton combat pairing
    scene.frame_set(f_start)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_arm0 = arm_obj.evaluated_get(depsgraph)
    initial_transform = _zup_world_matrix_to_yup_spawn(eval_arm0.matrix_world)

    n_bones = len(bone_names)
    local_rot_frames: list[list[list[float]]] = []
    root_pos_frames: list[list[float]] = []

    for frame in range(f_start, f_end + 1):
        scene.frame_set(frame)
        depsgraph.update()
        eval_arm = arm_obj.evaluated_get(depsgraph)
        pose_bones = eval_arm.pose.bones

        frame_rots: list[list[float]] = [[0.0, 0.0, 0.0, 1.0]] * n_bones
        for i, b_name in enumerate(bone_names):
            pb = pose_bones[b_name]
            p_idx = parent_indices[i]
            if p_idx >= 0:
                parent_pb = pose_bones[bone_names[p_idx]]
                local_m = parent_pb.matrix.inverted_safe() @ pb.matrix
            else:
                local_m = pb.matrix
            q = _quat_wxyz_to_xyzw(local_m.to_quaternion())
            frame_rots[i] = [q[0], q[1], q[2], q[3]]

        hips_pb = pose_bones[bone_names[hips_idx]]
        ht = hips_pb.matrix.to_translation()
        root_pos_frames.append([float(ht.x), float(ht.y), float(ht.z)])
        local_rot_frames.append(frame_rots)

    return {
        "name": action_name,
        "armature_index": armature_index,
        "armature_name": str(arm_obj.name),
        "fps": fps,
        "up_axis": "Z",
        "root_scale": root_scale,
        "bone_names": bone_names,
        "parent_indices": parent_indices,
        "rest_local_pos": rest_local_pos,
        "rest_local_rot_xyzw": rest_local_rot_xyzw,
        "local_rot_xyzw": local_rot_frames,
        "root_pos": root_pos_frames,
        "initial_transform": initial_transform,
    }


def _write_payload(out_dir: Path, stem: str, payload: dict[str, Any], fmt: str) -> str:
    if fmt == "npz" and np is not None:
        filename = f"{stem}.npz"
        meta = {
            "name": payload["name"],
            "armature_index": payload["armature_index"],
            "armature_name": payload["armature_name"],
            "source_file": payload.get("source_file", ""),
            "vm_path": payload.get("vm_path", ""),
            "up_axis": payload["up_axis"],
            "initial_transform": payload["initial_transform"],
        }
        np.savez(
            out_dir / filename,
            bone_names=np.asarray(payload["bone_names"], dtype=str),
            parent_indices=np.asarray(payload["parent_indices"], dtype=np.int32),
            rest_local_pos=np.asarray(payload["rest_local_pos"], dtype=np.float32),
            rest_local_rot_xyzw=np.asarray(payload["rest_local_rot_xyzw"], dtype=np.float32),
            local_rot_xyzw=np.asarray(payload["local_rot_xyzw"], dtype=np.float32),
            root_pos=np.asarray(payload["root_pos"], dtype=np.float32),
            fps=np.asarray(payload["fps"], dtype=np.float32),
            root_scale=np.asarray(payload["root_scale"], dtype=np.float32),
            metadata_json=np.asarray(json.dumps(meta, ensure_ascii=False)),
        )
        return filename

    filename = f"{stem}.json"
    (out_dir / filename).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return filename


def extract_manifest(manifest_path: Path, out_dir: Path, payload_format: str = "npz") -> dict[str, Any]:
    """Run batch FBX extraction inside Blender for every file listed in ``manifest_path``."""
    if bpy is None:
        raise RuntimeError(
            "extract_fbx_blender.py must be executed inside Blender "
            "(blender --background --python scripts/extract_fbx_blender.py -- ...)"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    entries = _load_manifest(manifest_path)
    outputs: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    counter = 0

    for entry in entries:
        fbx_path = entry["path"]
        vm_path = entry["vm_path"]
        source_file = entry["source_file"]
        try:
            if not Path(fbx_path).is_file():
                raise FileNotFoundError(f"FBX file not found: {fbx_path}")

            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.fbx(
                filepath=fbx_path,
                automatic_bone_orientation=False,
                use_anim=True,
            )

            scene = bpy.context.scene
            armatures = sorted(
                (obj for obj in bpy.data.objects if obj.type == "ARMATURE"),
                key=lambda o: str(o.name),
            )
            if not armatures:
                raise ValueError(f"No ARMATURE object found in {source_file}")

            actions = sorted(bpy.data.actions, key=lambda a: str(a.name))
            if not actions:
                for arm_idx, arm_obj in enumerate(armatures):
                    try:
                        payload = _extract_armature_action(arm_obj, arm_idx, None, "Default", scene)
                        payload["source_file"] = source_file
                        payload["vm_path"] = vm_path
                        stem = f"{counter:05d}_{_slugify(Path(source_file).stem)}_Default_arm{arm_idx}"
                        counter += 1
                        pfile = _write_payload(out_dir, stem, payload, payload_format)
                        outputs.append(
                            {
                                "source_file": source_file,
                                "vm_path": vm_path,
                                "action_name": "Default",
                                "armature_index": arm_idx,
                                "armature_name": str(arm_obj.name),
                                "payload_file": pfile,
                                "format": "npz" if pfile.endswith(".npz") else "json",
                                "initial_transform": payload["initial_transform"],
                            }
                        )
                    except Exception as exc:  # noqa: BLE001
                        errors.append(
                            {
                                "source_file": source_file,
                                "vm_path": vm_path,
                                "action_name": "Default",
                                "armature_index": arm_idx,
                                "error": str(exc),
                            }
                        )
                continue

            arm_bone_sets = [{str(b.name) for b in arm.data.bones} for arm in armatures]
            for action in actions:
                action_name = str(action.name)
                # Pair action with matching armatures (all armatures if names are shared or generic)
                matched_indices: list[int] = []
                for arm_idx, arm_obj in enumerate(armatures):
                    slot = _select_action_slot(action, arm_obj)
                    curve_bones = _action_pose_bone_names(action, slot=slot)
                    if not curve_bones or (curve_bones & arm_bone_sets[arm_idx]):
                        matched_indices.append(arm_idx)
                if not matched_indices:
                    matched_indices = list(range(len(armatures)))

                for arm_idx in matched_indices:
                    arm_obj = armatures[arm_idx]
                    try:
                        payload = _extract_armature_action(arm_obj, arm_idx, action, action_name, scene)
                        payload["source_file"] = source_file
                        payload["vm_path"] = vm_path
                        stem = (
                            f"{counter:05d}_{_slugify(Path(source_file).stem)}_"
                            f"{_slugify(action_name, 'action')}_arm{arm_idx}"
                        )
                        counter += 1
                        pfile = _write_payload(out_dir, stem, payload, payload_format)
                        outputs.append(
                            {
                                "source_file": source_file,
                                "vm_path": vm_path,
                                "action_name": action_name,
                                "armature_index": arm_idx,
                                "armature_name": str(arm_obj.name),
                                "payload_file": pfile,
                                "format": "npz" if pfile.endswith(".npz") else "json",
                                "initial_transform": payload["initial_transform"],
                            }
                        )
                    except Exception as exc:  # noqa: BLE001
                        errors.append(
                            {
                                "source_file": source_file,
                                "vm_path": vm_path,
                                "action_name": action_name,
                                "armature_index": arm_idx,
                                "error": str(exc),
                            }
                        )
        except Exception as exc:  # noqa: BLE001
            errors.append(
                {
                    "source_file": source_file,
                    "vm_path": vm_path,
                    "action_name": "",
                    "armature_index": 0,
                    "error": str(exc),
                }
            )

    summary = {
        "blender_version": ".".join(str(v) for v in getattr(bpy.app, "version", (0, 0, 0))),
        "outputs": outputs,
        "errors": errors,
    }
    (out_dir / "batch_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def _parse_cli_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        script_args = argv[argv.index("--") + 1 :]
    else:
        script_args = argv[1:]
    parser = argparse.ArgumentParser(description="Headless Blender batch FBX skeleton extractor.")
    parser.add_argument("--manifest", required=True, type=Path, help="Input JSON manifest path.")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory for payloads.")
    parser.add_argument(
        "--format",
        choices=("npz", "json"),
        default="npz",
        help="Payload serialization format (default: npz).",
    )
    return parser.parse_args(script_args)


def main(argv: list[str] | None = None) -> int:
    args = _parse_cli_args(sys.argv if argv is None else argv)
    extract_manifest(args.manifest, args.out_dir, payload_format=args.format)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
