"""Pack NVIDIA Kimodo SOMA-77 skin_standard.npz into a valid glTF 2.0 binary (.glb)."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

GLTF_MAGIC = b"glTF"
GLTF_VERSION = 2
CHUNK_TYPE_JSON = 0x4E4F534A  # b"JSON"
CHUNK_TYPE_BIN = 0x004E4942  # b"BIN\0"

ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963

COMP_UNSIGNED_BYTE = 5121
COMP_UNSIGNED_SHORT = 5123
COMP_UNSIGNED_INT = 5125
COMP_FLOAT = 5126


def _compute_area_weighted_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute smooth area-weighted unit vertex normals in float32."""
    verts_f64 = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    v0 = verts_f64[tris[:, 0]]
    v1 = verts_f64[tris[:, 1]]
    v2 = verts_f64[tris[:, 2]]
    face_cross = np.cross(v1 - v0, v2 - v0)  # magnitude == 2 * triangle area

    accum = np.zeros_like(verts_f64, dtype=np.float64)
    np.add.at(accum, tris[:, 0], face_cross)
    np.add.at(accum, tris[:, 1], face_cross)
    np.add.at(accum, tris[:, 2], face_cross)

    norms = np.linalg.norm(accum, axis=1, keepdims=True)
    degenerate = norms[:, 0] < 1e-12
    safe_norms = np.where(norms < 1e-12, 1.0, norms)
    unit = accum / safe_norms
    unit[degenerate] = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return unit.astype("<f4")


def _select_top4_weights(
    lbs_indices: np.ndarray, lbs_weights: np.ndarray, num_joints: int
) -> tuple[np.ndarray, np.ndarray]:
    """Select top-4 LBS influences per vertex and renormalize weights to sum to 1.0."""
    if num_joints > 255:
        raise ValueError(f"JOINTS_0 UNSIGNED_BYTE supports at most 255 joints, got {num_joints}")

    idx_arr = np.asarray(lbs_indices, dtype=np.int32)
    w_arr = np.clip(np.asarray(lbs_weights, dtype=np.float64), 0.0, None)
    if idx_arr.shape != w_arr.shape or idx_arr.ndim != 2 or idx_arr.shape[1] < 4:
        raise ValueError(f"Expected (V, >=4) LBS arrays, got {idx_arr.shape} and {w_arr.shape}")

    order = np.argsort(-w_arr, axis=1, kind="stable")[:, :4]
    top_idx = np.take_along_axis(idx_arr, order, axis=1)
    top_w = np.take_along_axis(w_arr, order, axis=1)

    row_sums = top_w.sum(axis=1, keepdims=True)
    zero_rows = row_sums[:, 0] <= 1e-12
    safe_sums = np.where(row_sums <= 1e-12, 1.0, row_sums)
    norm_w = top_w / safe_sums

    if np.any(zero_rows):
        norm_w[zero_rows] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        top_idx[zero_rows] = 0

    weights_f32 = norm_w.astype("<f4")
    # Zero out joint index whenever weight rounds to zero (glTF 2.0 compliance).
    top_idx = np.where(weights_f32 > 0.0, top_idx, 0)
    if top_idx.min() < 0 or top_idx.max() >= num_joints:
        raise ValueError(f"Joint indices out of range [0, {num_joints - 1}]")
    joints_u8 = top_idx.astype(np.uint8)
    return joints_u8, weights_f32


def _decompose_trs(mat: np.ndarray) -> tuple[list[float], list[float], list[float]]:
    """Decompose a 4x4 affine transform matrix into glTF translation, rotation (xyzw), scale."""
    translation = mat[:3, 3].astype(np.float64)
    upper = mat[:3, :3].astype(np.float64)
    scale = np.linalg.norm(upper, axis=0)
    if np.any(scale < 1e-12):
        raise ValueError(f"Degenerate scale in bind_rig_transform: {scale}")
    if np.linalg.det(upper) < 0.0:
        scale[0] = -scale[0]

    rot_raw = upper / scale[None, :]
    u, _, vt = np.linalg.svd(rot_raw)
    rot_mat = u @ vt
    if np.linalg.det(rot_mat) < 0.0:
        u[:, -1] *= -1.0
        rot_mat = u @ vt

    quat_xyzw = Rotation.from_matrix(rot_mat).as_quat()
    quat_xyzw = quat_xyzw / np.linalg.norm(quat_xyzw)
    return (
        [float(v) for v in translation],
        [float(v) for v in quat_xyzw],
        [float(v) for v in scale],
    )


class _BinBuilder:
    """Append 4-byte-aligned binary blocks and construct glTF bufferViews + accessors."""

    def __init__(self) -> None:
        self.buf = bytearray()
        self.buffer_views: list[dict[str, Any]] = []
        self.accessors: list[dict[str, Any]] = []

    def _align4(self) -> None:
        rem = len(self.buf) % 4
        if rem:
            self.buf.extend(b"\x00" * (4 - rem))

    def add_accessor(
        self,
        data: np.ndarray,
        component_type: int,
        accessor_type: str,
        *,
        target: int | None = None,
        include_minmax: bool = False,
    ) -> int:
        self._align4()
        raw = np.ascontiguousarray(data).tobytes()
        byte_offset = len(self.buf)
        self.buf.extend(raw)

        bv: dict[str, Any] = {
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": len(raw),
        }
        if target is not None:
            bv["target"] = target
        bv_idx = len(self.buffer_views)
        self.buffer_views.append(bv)

        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "byteOffset": 0,
            "componentType": component_type,
            "count": int(data.shape[0]),
            "type": accessor_type,
        }
        if include_minmax:
            if data.ndim == 1:
                acc["min"] = [float(data.min())]
                acc["max"] = [float(data.max())]
            else:
                acc["min"] = [float(v) for v in data.min(axis=0)]
                acc["max"] = [float(v) for v in data.max(axis=0)]
        acc_idx = len(self.accessors)
        self.accessors.append(acc)
        return acc_idx

    def finalize_bytes(self) -> bytes:
        self._align4()
        return bytes(self.buf)


def pack_soma77_to_glb(npz_path: Path, out_glb_path: Path) -> dict[str, Any]:
    """Convert SOMA-77 skin_standard.npz to a glTF 2.0 binary (.glb) file.

    Returns:
        Summary dictionary with keys ``vertices``, ``triangles``, ``joints``, ``height_m``.
    """
    npz_path = Path(npz_path)
    out_glb_path = Path(out_glb_path)

    with np.load(npz_path, allow_pickle=True) as npz:
        bind_vertices = np.asarray(npz["bind_vertices"], dtype=np.float64)
        faces = np.asarray(npz["faces"], dtype=np.int64)
        bind_rig = np.asarray(npz["bind_rig_transform"], dtype=np.float64)
        joint_names = [str(x) for x in npz["rig_joint_names"]]
        lbs_indices = np.asarray(npz["lbs_indices"], dtype=np.int32)
        lbs_weights = np.asarray(npz["lbs_weights"], dtype=np.float32)
        connections = np.asarray(npz["rig_joint_connections"], dtype=np.int64)

    num_verts = int(bind_vertices.shape[0])
    num_tris = int(faces.shape[0])
    num_joints = len(joint_names)

    if bind_rig.shape != (num_joints, 4, 4):
        raise ValueError(f"Expected bind_rig_transform ({num_joints}, 4, 4), got {bind_rig.shape}")

    positions_f32 = bind_vertices.astype("<f4")
    normals_f32 = _compute_area_weighted_normals(bind_vertices, faces)
    joints_u8, weights_f32 = _select_top4_weights(lbs_indices, lbs_weights, num_joints)

    flat_indices = faces.reshape(-1)
    if num_verts < 65535:
        indices_arr = flat_indices.astype("<u2")
        indices_comp = COMP_UNSIGNED_SHORT
    else:
        indices_arr = flat_indices.astype("<u4")
        indices_comp = COMP_UNSIGNED_INT

    # glTF 2.0 MAT4 stores matrices in column-major order.
    inv_bind_row = np.linalg.inv(bind_rig)
    if not np.all(np.isfinite(inv_bind_row)):
        raise ValueError("Non-finite value in inverseBindMatrices")
    inv_bind_col_f32 = inv_bind_row.transpose(0, 2, 1).reshape(num_joints, 16).astype("<f4")

    # Build parent-child tree from rig_joint_connections.
    parent_of: dict[int, int] = {}
    children_of: dict[int, list[int]] = {j: [] for j in range(num_joints)}
    for parent_idx, child_idx in connections.tolist():
        p, c = int(parent_idx), int(child_idx)
        parent_of[c] = p
        children_of[p].append(c)

    root_joints = [j for j in range(num_joints) if j not in parent_of]
    if not root_joints:
        raise ValueError("No root joint found in rig_joint_connections")

    nodes: list[dict[str, Any]] = []
    for j in range(num_joints):
        if j in parent_of:
            local_mat = inv_bind_row[parent_of[j]] @ bind_rig[j]
        else:
            local_mat = bind_rig[j]
        t, r, s = _decompose_trs(local_mat)
        node: dict[str, Any] = {
            "name": joint_names[j],
            "translation": t,
            "rotation": r,
            "scale": s,
        }
        if children_of[j]:
            node["children"] = children_of[j]
        nodes.append(node)

    mesh_node_idx = len(nodes)
    nodes.append(
        {
            "name": "soma77_mesh",
            "mesh": 0,
            "skin": 0,
        }
    )

    builder = _BinBuilder()
    pos_acc = builder.add_accessor(
        positions_f32, COMP_FLOAT, "VEC3", target=ARRAY_BUFFER, include_minmax=True
    )
    norm_acc = builder.add_accessor(normals_f32, COMP_FLOAT, "VEC3", target=ARRAY_BUFFER)
    joints_acc = builder.add_accessor(joints_u8, COMP_UNSIGNED_BYTE, "VEC4", target=ARRAY_BUFFER)
    weights_acc = builder.add_accessor(weights_f32, COMP_FLOAT, "VEC4", target=ARRAY_BUFFER)
    idx_acc = builder.add_accessor(indices_arr, indices_comp, "SCALAR", target=ELEMENT_ARRAY_BUFFER)
    ibm_acc = builder.add_accessor(inv_bind_col_f32, COMP_FLOAT, "MAT4")
    bin_bytes = builder.finalize_bytes()

    gltf: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": "videoref3d pack_soma77_glb.py",
        },
        "scene": 0,
        "scenes": [
            {
                "name": "soma77_scene",
                "nodes": [*root_joints, mesh_node_idx],
            }
        ],
        "nodes": nodes,
        "materials": [
            {
                "name": "ClayDefault",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.78, 0.78, 0.80, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.85,
                },
            }
        ],
        "meshes": [
            {
                "name": "soma77_body",
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": pos_acc,
                            "NORMAL": norm_acc,
                            "JOINTS_0": joints_acc,
                            "WEIGHTS_0": weights_acc,
                        },
                        "indices": idx_acc,
                        "material": 0,
                        "mode": 4,  # TRIANGLES
                    }
                ],
            }
        ],
        "skins": [
            {
                "name": "soma77_skin",
                "inverseBindMatrices": ibm_acc,
                "skeleton": root_joints[0],
                "joints": list(range(num_joints)),
            }
        ],
        "buffers": [
            {
                "byteLength": len(bin_bytes),
            }
        ],
        "bufferViews": builder.buffer_views,
        "accessors": builder.accessors,
    }

    json_bytes = json.dumps(gltf, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    json_chunk = json_bytes + (b" " * json_pad)

    total_length = 12 + 8 + len(json_chunk) + 8 + len(bin_bytes)
    header = struct.pack("<4sII", GLTF_MAGIC, GLTF_VERSION, total_length)
    json_header = struct.pack("<II", len(json_chunk), CHUNK_TYPE_JSON)
    bin_header = struct.pack("<II", len(bin_bytes), CHUNK_TYPE_BIN)

    out_glb_path.parent.mkdir(parents=True, exist_ok=True)
    out_glb_path.write_bytes(header + json_header + json_chunk + bin_header + bin_bytes)

    height_m = float(bind_vertices[:, 1].max() - bind_vertices[:, 1].min())
    return {
        "vertices": num_verts,
        "triangles": num_tris,
        "joints": num_joints,
        "height_m": height_m,
    }


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Pack Kimodo SOMA-77 NPZ mannequin into glTF 2.0 GLB.")
    parser.add_argument(
        "--input",
        type=Path,
        default=repo_root / "assets" / "mannequins" / "kimodo_soma77" / "skin_standard.npz",
        help="Path to skin_standard.npz",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "assets" / "mannequins" / "kimodo-soma77.glb",
        help="Output .glb file path",
    )
    args = parser.parse_args(argv)
    summary = pack_soma77_to_glb(args.input, args.output)
    print(json.dumps({"output": str(args.output), **summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
