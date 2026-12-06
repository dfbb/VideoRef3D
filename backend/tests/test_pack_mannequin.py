from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]
NPZ_PATH = REPO_ROOT / "assets" / "mannequins" / "kimodo_soma77" / "skin_standard.npz"
RIG_PROFILES_DIR = REPO_ROOT / "assets" / "rig_profiles"

EXPECTED_VREF22 = (
    "Hips",
    "Spine1",
    "Spine2",
    "Chest",
    "Neck1",
    "Head",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "LeftLeg",
    "LeftShin",
    "LeftFoot",
    "LeftToeBase",
    "RightLeg",
    "RightShin",
    "RightFoot",
    "RightToeBase",
)

EXPECTED_PROFILES = (
    "soma77.json",
    "soma22.json",
    "mixamo.json",
    "ue5.json",
    "biped.json",
    "smplx.json",
    "unity_humanoid.json",
)

COMPONENT_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}

TYPE_SHAPE = {
    "SCALAR": (),
    "VEC2": (2,),
    "VEC3": (3,),
    "VEC4": (4,),
    "MAT4": (16,),
}


def _read_glb(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    magic, version, total_length = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF"
    assert version == 2
    assert total_length == len(raw)
    assert total_length % 4 == 0

    json_len, json_type = struct.unpack_from("<II", raw, 12)
    assert json_type == 0x4E4F534A  # JSON
    assert json_len % 4 == 0
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))

    bin_offset = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<II", raw, bin_offset)
    assert bin_type == 0x004E4942  # BIN\0
    assert bin_len % 4 == 0
    bin_chunk = raw[bin_offset + 8 : bin_offset + 8 + bin_len]
    assert bin_offset + 8 + bin_len == total_length
    return gltf, bin_chunk


def _read_accessor(gltf: dict, bin_chunk: bytes, accessor_idx: int) -> np.ndarray:
    acc = gltf["accessors"][accessor_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    assert offset % 4 == 0
    dtype = np.dtype(COMPONENT_DTYPE[acc["componentType"]]).newbyteorder("<")
    shape = (acc["count"],) + TYPE_SHAPE[acc["type"]]
    count_elems = int(np.prod(shape))
    arr = np.frombuffer(bin_chunk, dtype=dtype, count=count_elems, offset=offset)
    return arr.reshape(shape)


def _node_local_matrix(node: dict) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    scale = np.array(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    rot_xyzw = np.array(node.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
    trans = np.array(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    assert np.isclose(np.linalg.norm(rot_xyzw), 1.0, atol=1e-5)
    rot_mat = Rotation.from_quat(rot_xyzw).as_matrix()
    mat[:3, :3] = rot_mat * scale[None, :]
    mat[:3, 3] = trans
    return mat


def test_pack_soma77_glb_valid(tmp_path: Path) -> None:
    from pack_soma77_glb import pack_soma77_to_glb

    out_glb = tmp_path / "kimodo-soma77.glb"
    meta = pack_soma77_to_glb(NPZ_PATH, out_glb)

    assert out_glb.exists()
    assert meta["vertices"] == 18056
    assert meta["triangles"] == 36108
    assert meta["joints"] == 77
    assert abs(meta["height_m"] - 1.7605) < 0.01

    gltf, bin_chunk = _read_glb(out_glb)
    assert gltf["asset"]["version"] == "2.0"

    npz = np.load(NPZ_PATH, allow_pickle=True)
    expected_joint_names = [str(x) for x in npz["rig_joint_names"]]
    bind_rig = npz["bind_rig_transform"].astype(np.float64)

    prim = gltf["meshes"][0]["primitives"][0]
    attrs = prim["attributes"]

    positions = _read_accessor(gltf, bin_chunk, attrs["POSITION"])
    assert positions.shape == (18056, 3)
    assert np.all(np.isfinite(positions))
    height = float(positions[:, 1].max() - positions[:, 1].min())
    assert abs(height - 1.7605) < 0.01
    pos_acc = gltf["accessors"][attrs["POSITION"]]
    assert "min" in pos_acc and "max" in pos_acc
    assert np.allclose(pos_acc["min"], positions.min(axis=0), atol=1e-5)
    assert np.allclose(pos_acc["max"], positions.max(axis=0), atol=1e-5)

    normals = _read_accessor(gltf, bin_chunk, attrs["NORMAL"])
    assert normals.shape == (18056, 3)
    assert np.all(np.isfinite(normals))
    n_norms = np.linalg.norm(normals, axis=1)
    assert np.allclose(n_norms, 1.0, atol=1e-4)

    joints_acc = gltf["accessors"][attrs["JOINTS_0"]]
    assert joints_acc["componentType"] == 5121  # UNSIGNED_BYTE
    joints_0 = _read_accessor(gltf, bin_chunk, attrs["JOINTS_0"])
    assert joints_0.shape == (18056, 4)
    assert joints_0.max() < 77

    weights_acc = gltf["accessors"][attrs["WEIGHTS_0"]]
    assert weights_acc["componentType"] == 5126  # FLOAT
    weights_0 = _read_accessor(gltf, bin_chunk, attrs["WEIGHTS_0"])
    assert weights_0.shape == (18056, 4)
    assert np.all(np.isfinite(weights_0))
    assert np.all(weights_0 >= 0.0)
    assert np.allclose(weights_0.sum(axis=1), 1.0, atol=1e-4)

    indices = _read_accessor(gltf, bin_chunk, prim["indices"])
    assert indices.shape == (36108 * 3,)
    assert int(indices.min()) == 0
    assert int(indices.max()) == 18055

    skin = gltf["skins"][0]
    joint_node_ids = skin["joints"]
    assert len(joint_node_ids) == 77
    actual_joint_names = [gltf["nodes"][j]["name"] for j in joint_node_ids]
    assert actual_joint_names == expected_joint_names

    # Verify inverseBindMatrices are finite and column-major inv(bind_rig_transform)
    ibm_flat = _read_accessor(gltf, bin_chunk, skin["inverseBindMatrices"])
    assert ibm_flat.shape == (77, 16)
    assert np.all(np.isfinite(ibm_flat))
    ibm_row_major = ibm_flat.reshape(77, 4, 4).transpose(0, 2, 1)

    # Forward-traverse node hierarchy to verify world_M @ IBM == I
    parent_map: dict[int, int] = {}
    for idx, node in enumerate(gltf["nodes"]):
        for child in node.get("children", []):
            parent_map[child] = idx

    world_cache: dict[int, np.ndarray] = {}

    def world_mat(idx: int) -> np.ndarray:
        if idx not in world_cache:
            local = _node_local_matrix(gltf["nodes"][idx])
            if idx in parent_map:
                world_cache[idx] = world_mat(parent_map[idx]) @ local
            else:
                world_cache[idx] = local
        return world_cache[idx]

    for j, node_idx in enumerate(joint_node_ids):
        wm = world_mat(node_idx)
        assert np.allclose(wm, bind_rig[j], atol=1e-4), f"world mat mismatch at joint {j}"
        prod = wm @ ibm_row_major[j]
        assert np.allclose(prod, np.eye(4), atol=1e-4), f"IBM mismatch at joint {j}"

    # Verify parent-child edges match rig_joint_connections
    node_to_joint = {node_idx: j for j, node_idx in enumerate(joint_node_ids)}
    actual_edges = {
        (node_to_joint[parent_map[node_idx]], j)
        for j, node_idx in enumerate(joint_node_ids)
        if node_idx in parent_map and parent_map[node_idx] in node_to_joint
    }
    expected_edges = {(int(p), int(c)) for p, c in npz["rig_joint_connections"]}
    assert actual_edges == expected_edges


def test_committed_kimodo_soma77_glb_exists_and_valid() -> None:
    packed = REPO_ROOT / "assets" / "mannequins" / "kimodo-soma77.glb"
    assert packed.exists()
    gltf, _ = _read_glb(packed)
    assert len(gltf["skins"][0]["joints"]) == 77


def test_all_rig_profiles_cover_vref22() -> None:
    required_keys = {
        "name",
        "detect_patterns",
        "strip_suffix_regex",
        "source_up_axis",
        "default_scale",
        "joint_map",
        "spine_split",
        "twist_bones",
        "is_rigid_flat",
    }

    loaded: dict[str, dict] = {}
    for filename in EXPECTED_PROFILES:
        path = RIG_PROFILES_DIR / filename
        assert path.exists(), f"Missing rig profile: {filename}"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert required_keys.issubset(data.keys()), f"{filename} missing keys"
        assert data["name"] == path.stem
        assert isinstance(data["detect_patterns"], list) and len(data["detect_patterns"]) >= 1
        for pat in data["detect_patterns"]:
            re.compile(pat)
        assert data["strip_suffix_regex"] is None or isinstance(data["strip_suffix_regex"], str)
        if data["strip_suffix_regex"] is not None:
            re.compile(data["strip_suffix_regex"])
        assert data["source_up_axis"] in ("Y", "Z")
        assert isinstance(data["default_scale"], (int, float)) and data["default_scale"] > 0
        assert isinstance(data["is_rigid_flat"], bool)

        jmap = data["joint_map"]
        assert set(EXPECTED_VREF22) == set(jmap.keys()), f"{filename} joint_map mismatch"
        for joint, aliases in jmap.items():
            assert isinstance(aliases, list) and len(aliases) >= 1, f"{filename}.{joint} empty"
            assert all(isinstance(a, str) and a for a in aliases)
        loaded[data["name"]] = data

    # Specific profile invariants
    ue5 = loaded["ue5"]
    assert ue5["strip_suffix_regex"] == r"_\d+$"
    assert re.sub(ue5["strip_suffix_regex"], "", "pelvis_78") == "pelvis"
    assert re.sub(ue5["strip_suffix_regex"], "", "spine_01_61") == "spine_01"
    spine_targets = set()
    for canon_spine in ("Spine1", "Spine2", "Chest"):
        weights = ue5["spine_split"][canon_spine]
        assert np.isclose(sum(weights.values()), 1.0, atol=1e-6)
        spine_targets.update(weights.keys())
    assert spine_targets == {"spine_01", "spine_02", "spine_03", "spine_04", "spine_05"}
    for tb in (
        "upperarm_twist_01_l",
        "lowerarm_twist_01_l",
        "upperarm_twist_01_r",
        "lowerarm_twist_01_r",
    ):
        assert tb in ue5["twist_bones"]
        parent_bone, ratio = ue5["twist_bones"][tb]
        assert isinstance(parent_bone, str) and parent_bone
        assert ratio == 0.5

    assert loaded["mixamo"]["default_scale"] == 0.01
    assert loaded["soma22"]["is_rigid_flat"] is True
    assert loaded["soma77"]["is_rigid_flat"] is False

    # Verify profiles match real downloaded mannequin GLBs for all 22 vref22 joints.
    mannequins_dir = REPO_ROOT / "assets" / "mannequins"
    for glb_name, profile_name in (
        ("kimodo-soma77.glb", "soma77"),
        ("soma-robot.glb", "soma22"),
        ("Xbot.glb", "mixamo"),
        ("ue5-manny.glb", "ue5"),
    ):
        gltf, _ = _read_glb(mannequins_dir / glb_name)
        node_names = [n.get("name", "") for n in gltf["nodes"]]
        profile = loaded[profile_name]
        regex = profile["strip_suffix_regex"]
        normalized = set(node_names)
        if regex:
            normalized |= {re.sub(regex, "", nm) for nm in node_names}
        for joint, aliases in profile["joint_map"].items():
            assert any(alias in normalized for alias in aliases), (
                f"{profile_name} missing match for {joint} in {glb_name}"
            )

