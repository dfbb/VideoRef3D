"""100% offline/mocked tests for Task 6 offline motion ingestion pipeline.

ZERO real ``ssh`` calls and ZERO real LLM HTTP calls.
"""

from __future__ import annotations

import base64
import importlib.util
import json
import math
import py_compile
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from videoref3d.ingest import (
    SOMA77_JOINT_NAMES,
    BlenderExtractor,
    Fbx2GltfExtractor,
    KimodoNpzExtractor,
    NativeBvhExtractor,
    NativeGltfExtractor,
    SmplxNpzExtractor,
    batch_llm_caption,
    detect_pairs,
    extract_kinematic_features,
    ingest_directory,
    map_vm_to_host_path,
    rule_caption_clip,
)
from videoref3d.llm.config import LLMModelConfig
from videoref3d.llm.providers import LLMClient
from videoref3d.motions.clip_io import MotionClip, compute_foot_contact, load_clip
from videoref3d.motions.quat import q_from_axis_angle, q_identity, q_to_matrix
from videoref3d.motions.retarget import detect_rig_profile, load_rig_profiles, retarget_raw_motion
from videoref3d.motions.skeleton import VREF22_OFFSETS_NP, forward_kinematics
from videoref3d.motions.store import ClipRecord, MotionStore
from videoref3d.schema.constants import (
    ACTION_CATEGORIES,
    FPS,
    VREF22_HIP_HEIGHT_M,
    VREF22_INDEX,
    VREF22_JOINTS,
    VREF22_PARENTS,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SOMA77_BVH = REPO_ROOT / "assets" / "mannequins" / "kimodo_soma77" / "somaskel77_standard_tpose.bvh"
XBOT_GLB = REPO_ROOT / "assets" / "mannequins" / "Xbot.glb"
BLENDER_SCRIPT = REPO_ROOT / "scripts" / "extract_fbx_blender.py"


def _make_vref22_rest_pos() -> np.ndarray:
    pos = VREF22_OFFSETS_NP.copy().astype(np.float32)
    pos[0] = np.array([0.0, VREF22_HIP_HEIGHT_M, 0.0], dtype=np.float32)
    return pos


def _make_vref22_payload(
    *,
    name: str,
    armature_index: int = 0,
    armature_name: str = "Armature",
    n_frames: int = 30,
    fps: float = 30.0,
    dx_total: float = 0.0,
    dz_total: float = 0.0,
    initial_transform: dict[str, float] | None = None,
    right_arm_pitch_rad: float = 0.0,
) -> dict[str, Any]:
    """Construct a valid Y-up vref22 skeleton JSON payload matching Blender extractor schema."""
    rot = q_identity((n_frames, 22), dtype=np.float32)
    if abs(right_arm_pitch_rad) > 1e-6:
        mid = n_frames // 2
        for t in range(n_frames):
            w = math.exp(-((t - mid) ** 2) / 6.0)
            rot[t, VREF22_INDEX["RightArm"]] = q_from_axis_angle(
                np.array([0.0, 1.0, 0.0], dtype=np.float64),
                right_arm_pitch_rad * w,
            ).astype(np.float32)
    root_pos = np.zeros((n_frames, 3), dtype=np.float32)
    root_pos[:, 0] = np.linspace(0.0, dx_total, n_frames, dtype=np.float32)
    root_pos[:, 1] = VREF22_HIP_HEIGHT_M
    root_pos[:, 2] = np.linspace(0.0, dz_total, n_frames, dtype=np.float32)
    return {
        "name": name,
        "armature_index": armature_index,
        "armature_name": armature_name,
        "fps": fps,
        "up_axis": "Y",
        "root_scale": 1.0,
        "bone_names": list(VREF22_JOINTS),
        "parent_indices": list(VREF22_PARENTS),
        "rest_local_pos": _make_vref22_rest_pos().tolist(),
        "rest_local_rot_xyzw": q_identity((22,), dtype=np.float32).tolist(),
        "local_rot_xyzw": rot.tolist(),
        "root_pos": root_pos.tolist(),
        "initial_transform": initial_transform or {"dx": 0.0, "dy": 0.0, "dz": 0.0, "dyaw_deg": 0.0},
    }


def _make_clip(
    clip_id: str,
    n_frames: int = 36,
    *,
    dx: float = 0.0,
    dz: float = 0.0,
    hip_y: float = VREF22_HIP_HEIGHT_M,
    yaw_end_deg: float = 0.0,
    local_rot: np.ndarray | None = None,
    root_pos: np.ndarray | None = None,
) -> MotionClip:
    rp = (
        root_pos.copy()
        if root_pos is not None
        else np.stack(
            (
                np.linspace(0.0, dx, n_frames, dtype=np.float32),
                np.full(n_frames, hip_y, dtype=np.float32),
                np.linspace(0.0, dz, n_frames, dtype=np.float32),
            ),
            axis=-1,
        )
    )
    rot = local_rot.copy() if local_rot is not None else q_identity((n_frames, 22), dtype=np.float32)
    if abs(yaw_end_deg) > 1e-6 and local_rot is None:
        angles = np.deg2rad(np.linspace(0.0, yaw_end_deg, n_frames, dtype=np.float64))
        rot[:, 0] = q_from_axis_angle(np.array([0.0, 1.0, 0.0]), angles).astype(np.float32)
    if np.all(np.isfinite(rp)) and np.all(np.isfinite(rot)):
        wpos, _ = forward_kinematics(rp, rot)
        fc = compute_foot_contact(wpos, fps=FPS)
    else:
        fc = np.zeros((n_frames, 2), dtype=np.uint8)
    return MotionClip(clip_id=clip_id, fps=FPS, local_rot_xyzw=rot, root_pos=rp, foot_contact=fc)


def test_path_mapping_vm_to_mac_host() -> None:
    vm_root = Path("/Sites/tmp/VideoRef3D")
    host_root = Path("/Users/dfbb/Sites/tmp/VideoRef3D")

    mapped = map_vm_to_host_path(
        Path("/Sites/tmp/VideoRef3D/motion_lib/raw_fbx/a.fbx"),
        vm_root,
        host_root,
    )
    assert mapped == "/Users/dfbb/Sites/tmp/VideoRef3D/motion_lib/raw_fbx/a.fbx"

    # Root itself maps cleanly
    assert map_vm_to_host_path(vm_root, vm_root, host_root) == "/Users/dfbb/Sites/tmp/VideoRef3D"

    # Normalized internal '..' stays valid
    normalized = map_vm_to_host_path(
        Path("/Sites/tmp/VideoRef3D/motion_lib/sub/../raw_fbx/b.fbx"),
        vm_root,
        host_root,
    )
    assert normalized == "/Users/dfbb/Sites/tmp/VideoRef3D/motion_lib/raw_fbx/b.fbx"

    # Paths outside vm_root or escaping via '..' must raise ValueError
    with pytest.raises(ValueError, match="outside vm_root"):
        map_vm_to_host_path(Path("/etc/passwd"), vm_root, host_root)
    with pytest.raises(ValueError, match="outside vm_root"):
        map_vm_to_host_path(Path("/Sites/tmp/VideoRef3D/../OtherRepo/c.fbx"), vm_root, host_root)
    with pytest.raises(ValueError, match="outside vm_root"):
        map_vm_to_host_path(Path("/Sites/tmp/VideoRef3D_evil/d.fbx"), vm_root, host_root)


def test_mock_blender_ssh_multi_take_and_dual_armature(tmp_path: Path) -> None:
    vm_root = tmp_path
    host_root = Path("/Users/dfbb/Sites/tmp/VideoRef3D")
    raw_dir = vm_root / "raw_fbx"
    lib_dir = vm_root / "motion_lib"
    raw_dir.mkdir(parents=True)

    multi_take_fbx = raw_dir / "LocomotionPack.fbx"
    dual_combat_fbx = raw_dir / "Duel_CrossVsBlock.fbx"
    multi_take_fbx.write_bytes(b"MOCK_FBX_MULTI_TAKE_V1")
    dual_combat_fbx.write_bytes(b"MOCK_FBX_DUAL_ARMATURE_V1")

    recorded_cmds: list[list[str]] = []

    def _host_to_vm(host_str: str) -> Path:
        prefix = str(host_root).rstrip("/")
        assert host_str.startswith(prefix), f"Expected host path under {prefix}, got {host_str}"
        rel = host_str[len(prefix) :].lstrip("/")
        return vm_root / rel

    def fake_runner(
        cmd: list[str],
        *,
        capture_output: bool = True,
        text: bool = True,
        check: bool = False,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        # Handle check_environment probes
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="Blender 5.0.1\n  build date: 2026\n", stderr="")
        if "test" in cmd and "-d" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        # Verify exact ssh command shape:
        # ssh dfbb@mac-host blender --background --python <host_script> -- --manifest <m> --out-dir <o>
        assert cmd[:5] == ["ssh", "dfbb@mac-host", "blender", "--background", "--python"]
        assert cmd[5].startswith(str(host_root))
        assert cmd[5].endswith("extract_fbx_blender.py")
        assert "--" in cmd
        m_idx = cmd.index("--manifest") + 1
        o_idx = cmd.index("--out-dir") + 1
        manifest_vm = _host_to_vm(cmd[m_idx])
        out_dir_vm = _host_to_vm(cmd[o_idx])
        manifest = json.loads(manifest_vm.read_text(encoding="utf-8"))
        files = manifest["files"]
        assert len(files) == 2

        outputs: list[dict[str, Any]] = []
        for entry in files:
            assert entry["path"].startswith(str(host_root))
            src_name = entry["source_file"]
            vm_path = entry["vm_path"]
            if src_name == "LocomotionPack.fbx":
                # 1 FBX -> 2 Takes (multi-take 1->N)
                for take_name, dz in (("Walk_Forward", 1.6), ("Idle_Guard", 0.0)):
                    p = _make_vref22_payload(name=take_name, armature_index=0, dz_total=dz, fps=30.0)
                    pfile = f"{take_name}.json"
                    (out_dir_vm / pfile).write_text(json.dumps(p), encoding="utf-8")
                    outputs.append(
                        {
                            "source_file": src_name,
                            "vm_path": vm_path,
                            "action_name": take_name,
                            "armature_index": 0,
                            "armature_name": "HeroRig",
                            "payload_file": pfile,
                            "format": "json",
                        }
                    )
            elif src_name == "Duel_CrossVsBlock.fbx":
                # 1 FBX -> 2 Armatures (dual-skeleton combat pairing with world spawn transforms)
                tf_atk = {"dx": 1.0, "dy": 0.0, "dz": 0.5, "dyaw_deg": 90.0}
                tf_def = {"dx": 2.1, "dy": 0.0, "dz": 0.5, "dyaw_deg": -90.0}
                p_atk = _make_vref22_payload(
                    name="CrossCombo",
                    armature_index=0,
                    armature_name="Fighter_Atk",
                    initial_transform=tf_atk,
                    right_arm_pitch_rad=1.2,
                )
                p_def = _make_vref22_payload(
                    name="CrossCombo",
                    armature_index=1,
                    armature_name="Fighter_Def",
                    initial_transform=tf_def,
                )
                for arm_i, payload, aname, tf in (
                    (0, p_atk, "Fighter_Atk", tf_atk),
                    (1, p_def, "Fighter_Def", tf_def),
                ):
                    pfile = f"duel_arm{arm_i}.json"
                    (out_dir_vm / pfile).write_text(json.dumps(payload), encoding="utf-8")
                    outputs.append(
                        {
                            "source_file": src_name,
                            "vm_path": vm_path,
                            "action_name": "CrossCombo",
                            "armature_index": arm_i,
                            "armature_name": aname,
                            "payload_file": pfile,
                            "format": "json",
                            "initial_transform": tf,
                        }
                    )

        (out_dir_vm / "batch_summary.json").write_text(
            json.dumps({"blender_version": "5.0.1", "outputs": outputs, "errors": []}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    # Verify check_environment() works over mock ssh
    probe = BlenderExtractor(
        mode="blender-ssh",
        ssh_host="dfbb@mac-host",
        vm_root=vm_root,
        host_root=host_root,
        runner=fake_runner,
    ).check_environment()
    assert probe["ok"] is True
    assert "5.0.1" in probe["blender_version"]
    assert probe["host_root_exists"] is True

    # Run 1: ingest 2 FBX -> 4 clips + 1 auto multi-armature pair
    summary1 = ingest_directory(
        raw_dir,
        lib_dir,
        extractor="blender-ssh",
        ssh_host="dfbb@mac-host",
        vm_root=vm_root,
        host_root=host_root,
        precision="fp16",
        pair_rules="auto",
        blender_runner=fake_runner,
    )
    assert summary1.total_files == 2
    assert summary1.ingested_clips == 4
    assert summary1.skipped_existing == 0
    assert summary1.pairs_created == 1
    assert summary1.errors == []
    assert len(summary1.clip_ids) == 4

    with MotionStore(lib_dir / "index.sqlite") as store:
        assert store.count_clips() == 4
        pairs = store.list_pairs()
        assert len(pairs) == 1
        pair = pairs[0]
        assert pair.source == "multi_armature"
        # Attacker at (1.0, 0.5) yaw +90 (+X forward); defender at (2.1, 0.5) yaw -90 -> rel_dz=+1.1, rel_dx=0, dyaw=-180
        assert math.isclose(pair.rel_dx, 0.0, abs_tol=1e-4)
        assert math.isclose(pair.rel_dz, 1.1, abs_tol=1e-4)
        assert math.isclose(abs(pair.rel_dyaw_deg), 180.0, abs_tol=1e-3)
        assert pair.min_dist_m >= 0.0
        assert pair.bone_a in VREF22_JOINTS
        assert pair.bone_b in VREF22_JOINTS

        # Every saved .vrefclip.npz loads cleanly at 24 FPS
        for rec in store.list_clips(limit=20):
            clip_path = lib_dir / rec.file_path
            assert clip_path.is_file()
            loaded = load_clip(clip_path)
            assert loaded.fps == FPS
            assert loaded.local_rot_xyzw.shape[1:] == (22, 4)

    # Run 2: incremental run skips all 4 existing clips and creates 0 new pairs
    summary2 = ingest_directory(
        raw_dir,
        lib_dir,
        extractor="blender-ssh",
        ssh_host="dfbb@mac-host",
        vm_root=vm_root,
        host_root=host_root,
        precision="fp16",
        pair_rules="auto",
        blender_runner=fake_runner,
    )
    assert summary2.total_files == 2
    assert summary2.ingested_clips == 0
    assert summary2.skipped_existing == 4
    assert summary2.pairs_created == 0
    assert summary2.errors == []
    assert any(c[:2] == ["ssh", "dfbb@mac-host"] for c in recorded_cmds)


def test_corrupted_file_isolated_to_ingest_errors(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    lib_dir = tmp_path / "lib"
    raw_dir.mkdir()

    # One valid BVH (copied from real somaskel77) + two corrupted siblings
    (raw_dir / "valid_tpose.bvh").write_text(SOMA77_BVH.read_text(encoding="utf-8"), encoding="utf-8")
    (raw_dir / "broken_truncated.bvh").write_text("HIERARCHY\nROOT Hips\n{\n  BROKEN", encoding="utf-8")
    (raw_dir / "corrupt_archive.npz").write_bytes(b"NOT_A_ZIP_OR_NPZ_FILE")

    summary = ingest_directory(raw_dir, lib_dir, extractor="native")
    assert summary.total_files == 3
    assert summary.ingested_clips == 1
    assert len(summary.errors) == 2
    err_files = {e["source_file"] for e in summary.errors}
    assert err_files == {"broken_truncated.bvh", "corrupt_archive.npz"}

    with MotionStore(lib_dir / "index.sqlite") as store:
        assert store.count_clips() == 1
        db_errors = store.list_ingest_errors()
        assert len(db_errors) == 2

    # Also check Blender per-file error isolation
    fbx_dir = tmp_path / "fbx_raw"
    fbx_lib = tmp_path / "fbx_lib"
    fbx_dir.mkdir()
    (fbx_dir / "good.fbx").write_bytes(b"GOOD")
    (fbx_dir / "bad.fbx").write_bytes(b"BAD")

    def partial_fail_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        out_dir = Path(cmd[cmd.index("--out-dir") + 1])
        manifest = json.loads(Path(cmd[cmd.index("--manifest") + 1]).read_text(encoding="utf-8"))
        outputs = []
        errors = []
        for entry in manifest["files"]:
            if entry["source_file"] == "good.fbx":
                payload = _make_vref22_payload(name="Jab", n_frames=18, fps=24.0)
                (out_dir / "good.json").write_text(json.dumps(payload), encoding="utf-8")
                outputs.append(
                    {
                        "source_file": "good.fbx",
                        "vm_path": entry["vm_path"],
                        "action_name": "Jab",
                        "armature_index": 0,
                        "payload_file": "good.json",
                    }
                )
            else:
                errors.append(
                    {
                        "source_file": "bad.fbx",
                        "vm_path": entry["vm_path"],
                        "action_name": "",
                        "armature_index": 0,
                        "error": "FBX version 5000 unsupported",
                    }
                )
        (out_dir / "batch_summary.json").write_text(
            json.dumps({"outputs": outputs, "errors": errors}), encoding="utf-8"
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    fbx_summary = ingest_directory(
        fbx_dir, fbx_lib, extractor="blender", blender_runner=partial_fail_runner
    )
    assert fbx_summary.ingested_clips == 1
    assert len(fbx_summary.errors) == 1
    assert fbx_summary.errors[0]["source_file"] == "bad.fbx"


def test_native_bvh_parses_real_somaskel77(tmp_path: Path) -> None:
    assert SOMA77_BVH.is_file(), f"Missing real BVH asset: {SOMA77_BVH}"
    extractor = NativeBvhExtractor()
    motions = extractor.extract_file(SOMA77_BVH)
    assert len(motions) == 1
    raw = motions[0]
    assert len(raw.bone_names) in (77, 78)
    assert raw.bone_names[0] == "Root"
    assert "Hips" in raw.bone_names
    assert "LeftHandIndex1" in raw.bone_names
    assert math.isclose(raw.fps, 30.0, rel_tol=1e-3)
    assert math.isclose(raw.root_scale, 0.01, rel_tol=1e-6)  # cm -> m inferred

    profiles = load_rig_profiles()
    prof = detect_rig_profile(raw.bone_names, profiles)
    assert prof.name == "soma77"

    clip = retarget_raw_motion(raw, prof, target_fps=FPS)
    assert clip.fps == FPS
    assert clip.local_rot_xyzw.shape == (1, 22, 4)
    assert math.isclose(clip.source_hip_height_m, 1.0, abs_tol=0.02)
    assert 1.65 <= clip.source_height_m <= 1.85
    norms = np.linalg.norm(clip.local_rot_xyzw, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    # Verify arbitrary Euler order (ZXY) + End Site skipping against SciPy intrinsic Rotation
    mini_bvh = tmp_path / "euler_zxy.bvh"
    mini_bvh.write_text(
        """HIERARCHY
ROOT Hips
{
  OFFSET 0.0 1.0 0.0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine1
  {
    OFFSET 0.0 0.2 0.0
    CHANNELS 3 Yrotation Xrotation Zrotation
    End Site
    {
      OFFSET 0.0 0.1 0.0
    }
  }
}
MOTION
Frames: 2
Frame Time: 0.0416666667
0.0 1.0 0.0 15.0 -25.0 40.0 30.0 10.0 -20.0
0.1 1.0 0.2 0.0 0.0 0.0 0.0 0.0 0.0
""",
        encoding="utf-8",
    )
    parsed = extractor.extract_file(mini_bvh)[0]
    assert parsed.bone_names == ["Hips", "Spine1"]
    assert parsed.root_scale == 1.0
    expected_hips = Rotation.from_euler("ZXY", [15.0, -25.0, 40.0], degrees=True).as_quat()
    expected_spine = Rotation.from_euler("YXZ", [30.0, 10.0, -20.0], degrees=True).as_quat()
    assert abs(float(np.dot(parsed.local_rot_xyzw[0, 0], expected_hips))) > 1.0 - 1e-5
    assert abs(float(np.dot(parsed.local_rot_xyzw[0, 1], expected_spine))) > 1.0 - 1e-5


def test_kimodo_npz_and_smplx_npz_extractors(tmp_path: Path) -> None:
    profiles = load_rig_profiles()

    # 1. Kimodo 77-joint local_rot_mats at 30 FPS -> resampled to 24 FPS
    t_in = 31  # 1.0s at 30 FPS -> 25 frames at 24 FPS
    q77 = q_identity((t_in, 77), dtype=np.float32)
    q77[:, SOMA77_JOINT_NAMES.index("LeftArm")] = q_from_axis_angle(
        np.array([0.0, 0.0, 1.0]), np.linspace(0.0, 0.8, t_in)
    ).astype(np.float32)
    mats77 = q_to_matrix(q77).astype(np.float32)
    trans = np.zeros((t_in, 3), dtype=np.float32)
    trans[:, 1] = 1.0
    trans[:, 2] = np.linspace(0.0, 1.2, t_in, dtype=np.float32)

    kimodo_path = tmp_path / "kimodo_walk.npz"
    np.savez(kimodo_path, local_rot_mats=mats77, root_pos=trans, fps=np.array(30.0, dtype=np.float32))

    k_raw = KimodoNpzExtractor().extract_file(kimodo_path)[0]
    assert len(k_raw.bone_names) == 77
    assert math.isclose(k_raw.fps, 30.0)
    k_prof = detect_rig_profile(k_raw.bone_names, profiles)
    assert k_prof.name == "soma77"
    k_clip = retarget_raw_motion(k_raw, k_prof, target_fps=FPS)
    assert k_clip.fps == FPS
    assert k_clip.num_frames == 25
    assert math.isclose(float(k_clip.root_pos[-1, 2]), 1.2, abs_tol=0.02)

    # 2. Kimodo 22-joint global_rot_mats
    q22 = q_identity((16, 22), dtype=np.float32)
    q22[:, VREF22_INDEX["Hips"]] = q_from_axis_angle(np.array([0.0, 1.0, 0.0]), 0.4).astype(np.float32)
    kimodo22_path = tmp_path / "kimodo_global22.npz"
    np.savez(kimodo22_path, global_rot_mats=q_to_matrix(q22), trans=trans[:16])
    k22_raw = KimodoNpzExtractor().extract_file(kimodo22_path)[0]
    assert len(k22_raw.bone_names) == 22
    assert math.isclose(k22_raw.fps, 30.0)

    # 3. Single-person SMPL-X axis-angle poses (T, 22*3) at 30 FPS -> 24 FPS
    poses = np.zeros((t_in, 22 * 3), dtype=np.float32)
    poses[:, 17 * 3 + 1] = np.linspace(0.0, 0.9, t_in, dtype=np.float32)  # right_shoulder
    smplx_single = tmp_path / "amass_punch.npz"
    np.savez(smplx_single, poses=poses, trans=trans, mocap_frame_rate=np.array(30.0))

    s_raw = SmplxNpzExtractor().extract_file(smplx_single)[0]
    assert s_raw.bone_names[0] == "pelvis"
    assert detect_rig_profile(s_raw.bone_names, profiles).name == "smplx"
    s_clip = retarget_raw_motion(s_raw, profiles["smplx"], target_fps=FPS)
    assert s_clip.fps == FPS
    assert s_clip.num_frames == 25

    # 4. Dual-person SMPL-X (Interact2Ar person1/person2 dicts) -> armature_index 0, 1 + auto pair!
    dual_dir = tmp_path / "dual_src"
    dual_lib = tmp_path / "dual_lib"
    dual_dir.mkdir()
    trans_p1 = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (t_in, 1))
    trans_p2 = np.tile(np.array([[0.0, 1.0, 1.35]], dtype=np.float32), (t_in, 1))
    poses_p2 = np.zeros((t_in, 55 * 3), dtype=np.float32)
    poses_p2[:, 1] = math.pi  # rotated 180 deg around Y facing p1
    dual_npz = dual_dir / "interact_sparring.npz"
    np.savez(
        dual_npz,
        person1={"poses": poses, "trans": trans_p1, "fps": 30.0},
        person2={"poses": poses_p2, "trans": trans_p2, "fps": 30.0},
    )
    dual_raws = SmplxNpzExtractor().extract_file(dual_npz)
    assert len(dual_raws) == 2
    assert [r.armature_index for r in dual_raws] == [0, 1]

    dual_summary = ingest_directory(dual_dir, dual_lib, extractor="native", pair_rules="auto")
    assert dual_summary.ingested_clips == 2
    assert dual_summary.pairs_created == 1
    with MotionStore(dual_lib / "index.sqlite") as store:
        pair = store.list_pairs()[0]
        assert pair.source == "multi_armature"
        assert math.isclose(pair.rel_dz, 1.35, abs_tol=1e-3)

    # 5. NativeGltfExtractor on real Xbot.glb (handles Armature scale 0.01) + Fbx2GltfExtractor mock
    if XBOT_GLB.is_file():
        xbot_raws = NativeGltfExtractor().extract_file(XBOT_GLB)
        assert len(xbot_raws) >= 7
        assert math.isclose(xbot_raws[0].root_scale, 0.01, rel_tol=1e-2)

        def fake_fbx2gltf(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            out_glb = Path(cmd[cmd.index("--output") + 1])
            out_glb.write_bytes(XBOT_GLB.read_bytes())
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        fake_fbx = tmp_path / "mock_xbot.fbx"
        fake_fbx.write_bytes(b"FAKE")
        f2g_motions = Fbx2GltfExtractor(runner=fake_fbx2gltf).extract_file(fake_fbx, tmp_path / "f2g_tmp")
        assert len(f2g_motions) == len(xbot_raws)
        assert f2g_motions[0].source_file == "mock_xbot.fbx"

    # 6. NativeGltfExtractor on embedded-data-URI .gltf
    times_b = np.array([0.0, 0.5], dtype=np.float32).tobytes()
    rots_b = np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32).tobytes()
    blob = times_b + rots_b
    gltf_doc = {
        "asset": {"version": "2.0"},
        "buffers": [{"uri": "data:application/octet-stream;base64," + base64.b64encode(blob).decode(), "byteLength": len(blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(times_b)},
            {"buffer": 0, "byteOffset": len(times_b), "byteLength": len(rots_b)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR"},
            {"bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC4"},
        ],
        "nodes": [
            {"name": "Armature", "scale": [0.01, 0.01, 0.01], "children": [1]},
            {"name": "Hips", "translation": [0.0, 100.0, 0.0]},
        ],
        "skins": [{"joints": [1], "name": "TestSkin"}],
        "animations": [
            {
                "name": "IdleTake",
                "samplers": [{"input": 0, "output": 1, "interpolation": "LINEAR"}],
                "channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}}],
            }
        ],
    }
    gltf_file = tmp_path / "tiny.gltf"
    gltf_file.write_text(json.dumps(gltf_doc), encoding="utf-8")
    g_raw = NativeGltfExtractor().extract_file(gltf_file)[0]
    assert g_raw.name == "IdleTake"
    assert math.isclose(g_raw.root_scale, 0.01, rel_tol=1e-6)


def test_features_and_filename_pairing(tmp_path: Path) -> None:
    # root_motion vs in_place + delta_yaw + loopability
    walk_clip = _make_clip("walk", n_frames=24, dz=1.4, yaw_end_deg=35.0)
    f_walk = extract_kinematic_features(walk_clip)
    assert f_walk["duration_frames"] == 24
    assert f_walk["motion_type"] == "root_motion"
    assert f_walk["displacement_m"] > 0.25
    assert math.isclose(f_walk["displacement_xz"][1], 1.4, abs_tol=1e-3)
    assert math.isclose(f_walk["delta_yaw_deg"], 35.0, abs_tol=0.5)

    idle_clip = _make_clip("idle", n_frames=24, dz=0.05)
    f_idle = extract_kinematic_features(idle_clip)
    assert f_idle["motion_type"] == "in_place"
    assert f_idle["is_loopable"] is True
    assert f_idle["has_airtime"] is False
    assert f_idle["quality_flags"] == []

    # Airtime (>= 4 consecutive frames both feet elevated)
    jump_rp = np.tile(np.array([[0.0, VREF22_HIP_HEIGHT_M, 0.0]], dtype=np.float32), (24, 1))
    jump_rp[8:16, 1] = 1.65  # feet well above 0.12 m for 8 consecutive frames
    jump_clip = _make_clip("jump", n_frames=24, root_pos=jump_rp)
    assert extract_kinematic_features(jump_clip)["has_airtime"] is True

    # Quality flags: floor_penetration, root_jump_spike, nan_values
    bad_rp = np.tile(np.array([[0.0, 0.4, 0.0]], dtype=np.float32), (10, 1))  # sinks feet below -0.05 m
    bad_rp[5, 2] = 2.0  # > 0.50 m single-frame root teleport
    bad_clip = _make_clip("bad", n_frames=10, root_pos=bad_rp)
    bad_flags = extract_kinematic_features(bad_clip)["quality_flags"]
    assert "floor_penetration" in bad_flags
    assert "root_jump_spike" in bad_flags

    nan_rp = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (6, 1))
    nan_rp[2, 1] = float("nan")
    nan_clip = _make_clip("nan_clip", n_frames=6, root_pos=nan_rp)
    assert "nan_values" in extract_kinematic_features(nan_clip)["quality_flags"]

    # Synthetic rapid RightArm swing -> crisp RightHand velocity spike + sudden deceleration around frame 12
    t_len = 28
    rot = q_identity((t_len, 22), dtype=np.float32)
    # Rapidly accelerate RightArm yaw from 0 -> +1.4 rad between frames 10..13, then freeze (sudden impact stop!)
    angles = np.zeros(t_len, dtype=np.float64)
    angles[10] = 0.0
    angles[11] = 0.25
    angles[12] = 0.95
    angles[13:] = 1.45
    rot[:, VREF22_INDEX["RightArm"]] = q_from_axis_angle(np.array([0.0, 1.0, 0.0]), angles).astype(np.float32)
    punch_clip = _make_clip("punch", n_frames=t_len, local_rot=rot)
    f_punch = extract_kinematic_features(punch_clip)
    strikes = f_punch["strike_candidates"]
    assert len(strikes) >= 1
    right_hand_hits = [c for c in strikes if c["bone"] == "RightHand"]
    assert right_hand_hits, f"Expected RightHand in strike_candidates, got {strikes}"
    assert 11 <= right_hand_hits[0]["frame"] <= 13
    assert right_hand_hits[0]["peak_speed_mps"] >= 2.5
    assert right_hand_hits[0]["decel_mps2"] >= 12.0

    # Filename regex pairing: Karate_Kick_atk.fbx + Karate_Kick_def.fbx (case-insensitive)
    atk_clip = _make_clip("atk_kick", n_frames=24, dz=0.35, local_rot=rot[:24])
    def_clip = _make_clip("def_kick", n_frames=24, dz=0.0)
    rec_atk = ClipRecord(
        clip_id="atk_kick",
        title="Karate Kick",
        category="combat_kick",
        file_path="clips/at/atk_kick.vrefclip.npz",
        duration_frames=24,
        source_file="Karate_Kick_atk.fbx",
        metadata={"rel_dir": "combat", "action_name": "Default"},
    )
    rec_def = ClipRecord(
        clip_id="def_kick",
        title="Karate Kick Block",
        category="combat_block",
        file_path="clips/de/def_kick.vrefclip.npz",
        duration_frames=24,
        source_file="Karate_Kick_DEF.fbx",
        metadata={"rel_dir": "combat", "action_name": "Default"},
    )
    rec_p1 = ClipRecord(
        clip_id="throw_1",
        title="Judo Throw",
        category="combat_grapple",
        file_path="clips/th/throw_1.vrefclip.npz",
        duration_frames=24,
        source_file="JudoThrow_P1.fbx",
    )
    rec_p2 = ClipRecord(
        clip_id="throw_2",
        title="Judo Throw Victim",
        category="combat_fall",
        file_path="clips/th/throw_2.vrefclip.npz",
        duration_frames=24,
        source_file="JudoThrow_p2.fbx",
    )
    clips_map = {
        "atk_kick": atk_clip,
        "def_kick": def_clip,
        "throw_1": idle_clip,
        "throw_2": idle_clip,
    }
    pairs = detect_pairs([rec_atk, rec_def, rec_p1, rec_p2], clips_map)
    assert len(pairs) == 2
    by_atk = {p.attacker_clip_id: p for p in pairs}
    assert by_atk["atk_kick"].defender_clip_id == "def_kick"
    assert by_atk["atk_kick"].source == "filename"
    assert by_atk["atk_kick"].category == "paired_strike"
    assert 0 <= by_atk["atk_kick"].hit_frame < 24
    assert by_atk["atk_kick"].min_dist_m < 1.5
    assert by_atk["throw_1"].defender_clip_id == "throw_2"
    assert by_atk["throw_1"].category == "paired_grapple"

    # Manual pairs.yaml override takes precedence over filename rule
    pairs_yaml = tmp_path / "pairs.yaml"
    pairs_yaml.write_text(
        yaml.safe_dump(
            {
                "pairs": [
                    {
                        "pair_id": "custom_karate",
                        "attacker": "Karate_Kick_atk.fbx",
                        "defender": "Karate_Kick_DEF.fbx",
                        "rel_dx": 0.15,
                        "rel_dz": 0.95,
                        "rel_dyaw_deg": 175.0,
                        "hit_frame": 12,
                        "bone_a": "RightFoot",
                        "bone_b": "Head",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    ov_pairs = detect_pairs([rec_atk, rec_def], clips_map, pairs_yaml=pairs_yaml)
    assert len(ov_pairs) == 1
    assert ov_pairs[0].pair_id == "custom_karate"
    assert ov_pairs[0].source == "manual"
    assert ov_pairs[0].hit_frame == 12
    assert ov_pairs[0].bone_a == "RightFoot"
    assert math.isclose(ov_pairs[0].rel_dz, 0.95)

    # Bilingual rule caption on ATK_Karate_HighKick_R_RM_v2.fbx
    cap = rule_caption_clip("ATK_Karate_HighKick_R_RM_v2.fbx", "Combat/MartialArts", f_walk)
    assert cap["category"] == "combat_kick"
    assert cap["category"] in ACTION_CATEGORIES
    assert cap["limb"] == "right_leg"
    assert cap["height_level"] == "high"
    assert cap["role"] == "attacker"
    assert cap["intensity"] == "high"
    assert cap["hand_pose"] == "fist"
    assert "karate" in cap["tags"]
    assert "空手道" in cap["tags"]
    assert "root_motion" in cap["tags"]
    assert "空手道" in cap["summary_zh"]
    assert "kick" in cap["summary_en"].lower()
    assert "v2" not in cap["tags"]


@pytest.mark.asyncio
async def test_batch_llm_caption_mocked() -> None:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            # First batch: valid item + item with INVALID category (triggers rule fallback)
            content = json.dumps(
                {
                    "items": [
                        {
                            "clip_id": "c1",
                            "title": "Spinning High Kick",
                            "category": "combat_kick",
                            "tags": ["karate", "kick", "空手道", "高踢"],
                            "summary_en": "Fast right-leg spinning high karate kick.",
                            "summary_zh": "快速右腿空手道回旋高踢。",
                        },
                        {
                            "clip_id": "c2",
                            "title": "Mystery",
                            "category": "not_a_real_category",
                            "tags": ["bad"],
                            "summary_en": "Invalid category should fall back.",
                            "summary_zh": "非法类别应回退。",
                        },
                    ]
                }
            )
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})
        # Second batch: HTTP 500 -> clean rule fallback without raising
        return httpx.Response(500, text="upstream overloaded")

    cfg = LLMModelConfig(
        model="mock-flash",
        base_url="https://mock.invalid/v1",
        auth_token="sk-mock-secret",
        llm_type="openai_completion",
    )
    client = LLMClient(cfg, transport=httpx.MockTransport(handler))

    items = [
        {
            "clip_id": "c1",
            "filename": "ATK_Karate_HighKick_R_RM_v2.fbx",
            "rel_dir": "combat",
            "features": {"duration_frames": 36, "motion_type": "root_motion", "displacement_m": 0.8},
        },
        {
            "clip_id": "c2",
            "filename": "Boxing_Jab_L.fbx",
            "rel_dir": "combat",
            "features": {"duration_frames": 20, "motion_type": "in_place", "displacement_m": 0.1},
        },
        {
            "clip_id": "c3",
            "filename": "Walk_Forward_Loop.fbx",
            "rel_dir": "loco",
            "features": {"duration_frames": 30, "motion_type": "root_motion", "displacement_m": 1.5, "is_loopable": True},
        },
    ]

    result = await batch_llm_caption(items, client, batch_size=2)
    assert len(calls) == 2
    assert set(result.keys()) == {"c1", "c2", "c3"}

    # c1 used mocked LLM response
    assert result["c1"]["caption_source"] == "llm"
    assert result["c1"]["category"] == "combat_kick"
    assert result["c1"]["title"] == "Spinning High Kick"
    assert "回旋高踢" in result["c1"]["summary_zh"]

    # c2 fell back to rule caption because LLM returned invalid category
    assert result["c2"]["caption_source"] == "rule_fallback"
    assert result["c2"]["category"] == "combat_punch"
    assert result["c2"]["category"] in ACTION_CATEGORIES

    # c3 fell back cleanly on HTTP 500
    assert result["c3"]["caption_source"] == "rule_fallback"
    assert result["c3"]["category"] == "locomotion"
    assert result["c3"]["category"] in ACTION_CATEGORIES


def test_blender_script_syntax_valid() -> None:
    assert BLENDER_SCRIPT.is_file()
    py_compile.compile(str(BLENDER_SCRIPT), doraise=True)

    source = BLENDER_SCRIPT.read_text(encoding="utf-8")
    assert "channelbags" in source
    assert "fcurves" in source
    assert "layers" in source
    assert "slots" in source

    # Import helper safely outside Blender (bpy guarded) and test both API eras
    spec = importlib.util.spec_from_file_location("extract_fbx_blender", BLENDER_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Blender 4.4+ / 5.x layered Action mock
    fc_a = SimpleNamespace(data_path='pose.bones["Hips"].location', keyframe_points=[SimpleNamespace(co=(1, 0))])
    fc_b = SimpleNamespace(data_path='pose.bones["Spine1"].rotation_quaternion', keyframe_points=[SimpleNamespace(co=(24, 0))])
    bag1 = SimpleNamespace(slot_handle=1, fcurves=[fc_a])
    bag2 = SimpleNamespace(slot_handle=2, fcurves=[fc_b])
    strip = SimpleNamespace(channelbags=[bag1, bag2])
    layered_action = SimpleNamespace(layers=[SimpleNamespace(strips=[strip])])
    assert list(mod._iter_action_fcurves(layered_action)) == [fc_a, fc_b]
    assert list(mod._iter_action_fcurves(layered_action, slot=SimpleNamespace(handle=1))) == [fc_a]

    # Blender 3.6–4.3 legacy Action mock
    legacy_action = SimpleNamespace(fcurves=[fc_a, fc_b])
    assert list(mod._iter_action_fcurves(legacy_action)) == [fc_a, fc_b]
    assert mod._action_frame_range(legacy_action, SimpleNamespace(frame_start=1, frame_end=10)) == (1, 24)
