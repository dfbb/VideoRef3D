"""100% offline/mocked tests for offline native motion ingestion pipeline.

ZERO external DCC calls and ZERO real LLM HTTP calls.
"""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from videoref3d.ingest import (
    SOMA77_JOINT_NAMES,
    KimodoNpzExtractor,
    NativeBvhExtractor,
    NativeGltfExtractor,
    SmplxNpzExtractor,
    batch_llm_caption,
    detect_pairs,
    extract_kinematic_features,
    ingest_directory,
    rule_caption_clip,
)
from videoref3d.llm.config import LLMModelConfig
from videoref3d.llm.providers import LLMClient
from videoref3d.motions.clip_io import MotionClip, compute_foot_contact, load_clip
from videoref3d.motions.quat import q_from_axis_angle, q_identity, q_to_matrix
from videoref3d.motions.retarget import detect_rig_profile, load_rig_profiles, retarget_raw_motion
from videoref3d.motions.skeleton import forward_kinematics
from videoref3d.motions.store import ClipRecord, MotionStore
from videoref3d.schema.constants import (
    ACTION_CATEGORIES,
    FPS,
    VREF22_HIP_HEIGHT_M,
    VREF22_INDEX,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SOMA77_BVH = REPO_ROOT / "assets" / "mannequins" / "kimodo_soma77" / "somaskel77_standard_tpose.bvh"
XBOT_GLB = REPO_ROOT / "assets" / "mannequins" / "Xbot.glb"


def _write_synthetic_soma77_npz(
    path: Path,
    *,
    n_frames: int = 31,
    fps: float = 30.0,
    dz_total: float = 0.0,
    left_arm_angle_rad: float = 0.6,
    right_arm_angle_rad: float = 0.0,
    include_identity_mats: bool = False,
    foot_contacts: np.ndarray | None = None,
    metadata_json: str | dict[str, Any] | None = None,
) -> Path:
    q77 = q_identity((n_frames, 77), dtype=np.float32)
    if abs(left_arm_angle_rad) > 1e-6:
        angles = (
            np.linspace(0.0, left_arm_angle_rad, n_frames, dtype=np.float64)
            if n_frames > 1
            else np.array([left_arm_angle_rad], dtype=np.float64)
        )
        q77[:, SOMA77_JOINT_NAMES.index("LeftArm")] = q_from_axis_angle(
            np.array([0.0, 0.0, 1.0]), angles
        ).astype(np.float32)
    if abs(right_arm_angle_rad) > 1e-6:
        angles_r = (
            np.linspace(0.0, right_arm_angle_rad, n_frames, dtype=np.float64)
            if n_frames > 1
            else np.array([right_arm_angle_rad], dtype=np.float64)
        )
        q77[:, SOMA77_JOINT_NAMES.index("RightArm")] = q_from_axis_angle(
            np.array([0.0, 1.0, 0.0]), angles_r
        ).astype(np.float32)

    trans = np.zeros((n_frames, 3), dtype=np.float32)
    trans[:, 1] = VREF22_HIP_HEIGHT_M
    if n_frames > 1:
        trans[:, 2] = np.linspace(0.0, dz_total, n_frames, dtype=np.float32)

    arrays: dict[str, Any] = {
        "local_rot_xyzw": q77,
        "root_positions": trans,
        "fps": np.array(fps, dtype=np.float32),
        "up_axis": np.array("Y"),
        "root_scale": np.array(1.0, dtype=np.float32),
    }
    if include_identity_mats:
        arrays["local_rot_mats"] = np.broadcast_to(
            np.eye(3, dtype=np.float32), (n_frames, 77, 3, 3)
        ).copy()
    if foot_contacts is not None:
        arrays["foot_contacts"] = np.asarray(foot_contacts, dtype=np.float32)
    if metadata_json is not None:
        raw_str = (
            json.dumps(metadata_json, ensure_ascii=False)
            if isinstance(metadata_json, dict)
            else str(metadata_json)
        )
        arrays["metadata_json"] = np.array(raw_str)

    np.savez(path, **arrays)
    return path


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


def test_ingest_skips_unsupported_fbx_and_processes_native_siblings(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    lib_dir = tmp_path / "lib"
    raw_dir.mkdir()

    (raw_dir / "dummy.fbx").write_bytes(b"LEGACY_BINARY_FBX")
    _write_synthetic_soma77_npz(raw_dir / "walk_forward.npz", n_frames=24, dz_total=1.0)

    summary = ingest_directory(raw_dir, lib_dir)
    assert summary.skipped_unsupported == 1
    assert summary.ingested_clips == 1
    assert summary.errors == []
    assert len(summary.clip_ids) == 1

    with MotionStore(lib_dir / "index.sqlite") as store:
        assert store.count_clips() == 1

    # Directory containing only .fbx skips cleanly and initializes index.sqlite
    fbx_only_dir = tmp_path / "fbx_only"
    fbx_only_lib = tmp_path / "fbx_only_lib"
    fbx_only_dir.mkdir()
    (fbx_only_dir / "legacy.fbx").write_bytes(b"LEGACY_ONLY")
    only_summary = ingest_directory(fbx_only_dir, fbx_only_lib)
    assert only_summary.skipped_unsupported == 1
    assert only_summary.ingested_clips == 0
    assert only_summary.errors == []
    assert (fbx_only_lib / "index.sqlite").is_file()


def test_corrupted_file_isolated_to_ingest_errors(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    lib_dir = tmp_path / "lib"
    raw_dir.mkdir()

    # One valid 2-frame BVH (derived from real somaskel77) + two corrupted siblings
    bvh_lines = SOMA77_BVH.read_text(encoding="utf-8").splitlines()
    last_frame = bvh_lines[-1]
    two_frame_bvh = "\n".join(
        line.replace("Frames: 1", "Frames: 2") if line.strip() == "Frames: 1" else line
        for line in bvh_lines
    ) + f"\n{last_frame}\n"
    (raw_dir / "valid_tpose.bvh").write_text(two_frame_bvh, encoding="utf-8")
    (raw_dir / "broken_truncated.bvh").write_text("HIERARCHY\nROOT Hips\n{\n  BROKEN", encoding="utf-8")
    (raw_dir / "corrupt_archive.npz").write_bytes(b"NOT_A_ZIP_OR_NPZ_FILE")

    summary = ingest_directory(raw_dir, lib_dir)
    assert summary.total_files == 3
    assert summary.ingested_clips == 1
    assert len(summary.errors) == 2
    err_files = {e["source_file"] for e in summary.errors}
    assert err_files == {"broken_truncated.bvh", "corrupt_archive.npz"}

    with MotionStore(lib_dir / "index.sqlite") as store:
        assert store.count_clips() == 1
        db_errors = store.list_ingest_errors()
        assert len(db_errors) == 2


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

    # 4. Dual-person SMPL-X (flat prefixed person1_*/person2_* arrays, allow_pickle=False) -> armature_index 0, 1 + auto pair!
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
        person1_poses=poses,
        person1_trans=trans_p1,
        person2_poses=poses_p2,
        person2_trans=trans_p2,
        fps=np.array(30.0, dtype=np.float32),
    )
    dual_raws = SmplxNpzExtractor().extract_file(dual_npz)
    assert len(dual_raws) == 2
    assert [r.armature_index for r in dual_raws] == [0, 1]

    dual_summary = ingest_directory(dual_dir, dual_lib, pair_rules="auto")
    assert dual_summary.ingested_clips == 2
    assert dual_summary.pairs_created == 1
    with MotionStore(dual_lib / "index.sqlite") as store:
        pair = store.list_pairs()[0]
        assert pair.source == "multi_armature"
        assert math.isclose(pair.rel_dz, 1.35, abs_tol=1e-3)

    # 5. NativeGltfExtractor on real Xbot.glb (handles Armature scale 0.01)
    if XBOT_GLB.is_file():
        xbot_raws = NativeGltfExtractor().extract_file(XBOT_GLB)
        assert len(xbot_raws) >= 7
        assert math.isclose(xbot_raws[0].root_scale, 0.01, rel_tol=1e-2)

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


def test_kimodo_npz_reads_soma77_metadata_and_prefers_local_rot_xyzw(tmp_path: Path) -> None:
    raw_dir = tmp_path / "soma_raw"
    lib_dir = tmp_path / "soma_lib"
    raw_dir.mkdir()

    t_in = 31
    fc4 = np.zeros((t_in, 4), dtype=np.float32)
    fc4[:16, 0] = 0.1
    fc4[:16, 1] = 0.9  # first half: left foot grounded
    fc4[16:, 2] = 0.8  # second half: right foot grounded
    fc4[16:, 3] = 0.2

    soma_meta = {
        "schema_version": "soma77_v1",
        "videoref3d_category": "combat_kick",
        "videoref3d_category_exact": True,
        "tags": ["roundhouse", "kick"],
        "source_path_decoded": "Motion/武术/高鞭腿.iMotion",
        "is_in_place": False,
        "is_pose": False,
    }
    npz_path = _write_synthetic_soma77_npz(
        raw_dir / "clip_0001.npz",
        n_frames=t_in,
        fps=30.0,
        dz_total=0.45,
        left_arm_angle_rad=0.9,
        include_identity_mats=True,
        foot_contacts=fc4,
        metadata_json=soma_meta,
    )

    # 1. Direct extractor check: prefers local_rot_xyzw over identity local_rot_mats,
    #    parses soma77_meta dict, and reduces foot_contacts (T, 4) -> (T, 2).
    raw = KimodoNpzExtractor().extract_file(npz_path)[0]
    left_arm_idx = SOMA77_JOINT_NAMES.index("LeftArm")
    # Last frame LeftArm rotation must be ~0.9 rad around Z, NOT identity from local_rot_mats
    assert abs(float(raw.local_rot_xyzw[-1, left_arm_idx, 2])) > 0.35
    assert isinstance(raw.metadata.get("soma77_meta"), dict)
    assert raw.metadata["soma77_meta"]["videoref3d_category"] == "combat_kick"
    src_fc = raw.metadata.get("source_foot_contacts")
    assert isinstance(src_fc, np.ndarray)
    assert src_fc.shape == (t_in, 2)
    assert np.allclose(src_fc[:16, 0], 0.9, atol=1e-5)
    assert np.allclose(src_fc[16:, 0], 0.0, atol=1e-5)
    assert np.allclose(src_fc[:16, 1], 0.0, atol=1e-5)
    assert np.allclose(src_fc[16:, 1], 0.8, atol=1e-5)

    # 2. Rule captioner uses is_in_place when motion_type is ambiguous
    cap_ambig = rule_caption_clip(
        "clip_0001.npz",
        "",
        {"duration_frames": 25},
        extra_meta={"soma77_meta": soma_meta},
    )
    assert cap_ambig["category"] == "combat_kick"
    assert cap_ambig["motion_type"] == "root_motion"
    assert "root_motion" in cap_ambig["tags"]
    assert "高鞭腿" in cap_ambig["tags"]
    assert "高鞭腿" in cap_ambig["summary_zh"]

    # 3. Full ingest + FTS5 Chinese search for "高鞭腿" + source_foot_contacts propagation
    summary = ingest_directory(raw_dir, lib_dir)
    assert summary.ingested_clips == 1
    assert summary.errors == []

    with MotionStore(lib_dir / "index.sqlite") as store:
        rec = store.get_clip(summary.clip_ids[0])
        assert rec is not None
        assert rec.category == "combat_kick"
        assert "高鞭腿" in rec.tags
        assert "高鞭腿" in rec.summary_zh
        assert "roundhouse" in rec.tags
        fts_hits = store.search_fts("高鞭腿", limit=5)
        assert fts_hits
        assert fts_hits[0][0] == rec.clip_id
        loaded = load_clip(lib_dir / rec.file_path)
        assert loaded.foot_contact.shape == (loaded.num_frames, 2)
        assert loaded.foot_contact[0, 0] == 1 and loaded.foot_contact[0, 1] == 0
        assert loaded.foot_contact[-1, 0] == 0 and loaded.foot_contact[-1, 1] == 1
        assert loaded.metadata["motion_type"] == rec.motion_type
        assert "is_loopable" in loaded.metadata


def test_kimodo_npz_handles_malformed_metadata_json(tmp_path: Path) -> None:
    raw_dir = tmp_path / "malformed_raw"
    lib_dir = tmp_path / "malformed_lib"
    raw_dir.mkdir()

    bad_json_path = _write_synthetic_soma77_npz(
        raw_dir / "karate_kick_bad.npz",
        n_frames=20,
        metadata_json="{bad json",
    )
    non_dict_path = _write_synthetic_soma77_npz(
        raw_dir / "boxing_punch_list.npz",
        n_frames=20,
        metadata_json="[1, 2, 3]",
    )

    raw_bad = KimodoNpzExtractor().extract_file(bad_json_path)[0]
    assert "soma77_meta" not in raw_bad.metadata

    raw_list = KimodoNpzExtractor().extract_file(non_dict_path)[0]
    assert "soma77_meta" not in raw_list.metadata

    summary = ingest_directory(raw_dir, lib_dir)
    assert summary.ingested_clips == 2
    assert summary.errors == []

    with MotionStore(lib_dir / "index.sqlite") as store:
        cats = {rec.category for rec in store.list_clips(limit=10)}
        assert cats == {"combat_kick", "combat_punch"}


def test_ingest_skips_static_poses_by_default_and_supports_include_poses(tmp_path: Path) -> None:
    raw_dir = tmp_path / "poses_raw"
    lib_skip = tmp_path / "lib_skip"
    lib_keep = tmp_path / "lib_keep"
    raw_dir.mkdir()

    _write_synthetic_soma77_npz(
        raw_dir / "pose_lean_wall.npz",
        n_frames=1,
        metadata_json={"is_pose": True, "videoref3d_category": "idle", "tags": ["lean", "wall"]},
    )
    _write_synthetic_soma77_npz(raw_dir / "single_frame_untagged.npz", n_frames=1)
    _write_synthetic_soma77_npz(
        raw_dir / "normal_walk.npz",
        n_frames=24,
        dz_total=1.0,
        metadata_json={"is_pose": False, "videoref3d_category": "locomotion"},
    )

    summary_default = ingest_directory(raw_dir, lib_skip)
    assert summary_default.total_files == 3
    assert summary_default.skipped_poses == 2
    assert summary_default.ingested_clips == 1
    assert summary_default.errors == []

    summary_include = ingest_directory(raw_dir, lib_keep, include_poses=True)
    assert summary_include.total_files == 3
    assert summary_include.skipped_poses == 0
    assert summary_include.ingested_clips == 3
    assert summary_include.errors == []

    with MotionStore(lib_keep / "index.sqlite") as store:
        assert store.count_clips() == 3
        for rec in store.list_clips(limit=10):
            clip = load_clip(lib_keep / rec.file_path)
            assert clip.num_frames >= 1
            assert np.all(np.isfinite(clip.local_rot_xyzw))
            assert np.all(np.isfinite(clip.root_pos))


def test_ingest_streaming_workers_and_incremental_skip(tmp_path: Path) -> None:
    raw_dir = tmp_path / "stream_raw"
    lib_dir = tmp_path / "stream_lib"
    raw_dir.mkdir()

    # 8 clips including an atk/def combat pair
    _write_synthetic_soma77_npz(
        raw_dir / "karate_combo_atk.npz",
        n_frames=24,
        dz_total=0.4,
        right_arm_angle_rad=1.2,
    )
    _write_synthetic_soma77_npz(
        raw_dir / "karate_combo_def.npz",
        n_frames=24,
        dz_total=0.0,
        left_arm_angle_rad=0.5,
    )
    for idx in range(6):
        _write_synthetic_soma77_npz(
            raw_dir / f"walk_stride_{idx:02d}.npz",
            n_frames=24,
            dz_total=0.6 + 0.1 * idx,
            left_arm_angle_rad=0.2 + 0.05 * idx,
        )

    summary1 = ingest_directory(raw_dir, lib_dir, workers=2, pair_rules="auto")
    assert summary1.total_files == 8
    assert summary1.ingested_clips == 8
    assert summary1.skipped_existing == 0
    assert summary1.pairs_created >= 1
    assert summary1.errors == []

    with MotionStore(lib_dir / "index.sqlite") as store:
        assert store.count_clips() == 8
        assert len(store.list_ingest_keys()) == 8
        pairs = store.list_pairs()
        assert len(pairs) >= 1
        assert pairs[0].source == "filename"

    summary2 = ingest_directory(raw_dir, lib_dir, workers=2, pair_rules="auto")
    assert summary2.total_files == 8
    assert summary2.ingested_clips == 0
    assert summary2.skipped_existing == 8
    assert summary2.pairs_created == 0
    assert summary2.errors == []


def test_soma77_is_in_place_propagates_to_record_and_clip_metadata(tmp_path: Path) -> None:
    raw_dir = tmp_path / "ambig_raw"
    lib_dir = tmp_path / "ambig_lib"
    raw_dir.mkdir()

    # Displacement 0.28m is inside the [0.15, 0.35]m ambiguous range (kinematic heuristic says root_motion)
    # while soma77_meta explicitly marks is_in_place=True.
    _write_synthetic_soma77_npz(
        raw_dir / "guard_step.npz",
        n_frames=31,
        fps=30.0,
        dz_total=0.28,
        metadata_json={
            "schema_version": "soma77_v1",
            "videoref3d_category": "combat_block",
            "videoref3d_category_exact": True,
            "is_in_place": True,
            "is_pose": False,
        },
    )

    summary = ingest_directory(raw_dir, lib_dir)
    assert summary.ingested_clips == 1
    assert summary.errors == []

    with MotionStore(lib_dir / "index.sqlite") as store:
        rec = store.get_clip(summary.clip_ids[0])
        assert rec is not None
        assert rec.motion_type == "in_place"
        clip = load_clip(lib_dir / rec.file_path)
        assert clip.metadata["motion_type"] == "in_place"
        assert clip.metadata["is_loopable"] == rec.is_loopable


def test_ingest_duplicate_files_same_batch_and_case_collision(tmp_path: Path) -> None:
    raw_dir = tmp_path / "dup_raw"
    lib_dir = tmp_path / "dup_lib"
    (raw_dir / "sub1").mkdir(parents=True)
    (raw_dir / "sub2").mkdir(parents=True)

    # Identical bytes in different subdirs with case-only stem collision
    first = _write_synthetic_soma77_npz(
        raw_dir / "sub1" / "Kick.npz",
        n_frames=24,
        dz_total=0.4,
        left_arm_angle_rad=0.7,
    )
    (raw_dir / "sub2" / "kick.npz").write_bytes(first.read_bytes())

    # Identical 1-frame poses in the same batch must BOTH count as skipped_poses, not skipped_existing
    pose1 = _write_synthetic_soma77_npz(
        raw_dir / "sub1" / "IdlePose.npz",
        n_frames=1,
        metadata_json={"schema_version": "soma77_v1", "is_pose": True},
    )
    (raw_dir / "sub2" / "IdlePose.npz").write_bytes(pose1.read_bytes())

    summary = ingest_directory(raw_dir, lib_dir, workers=2)
    assert summary.total_files == 4
    assert summary.ingested_clips == 1
    assert summary.skipped_existing == 1
    assert summary.skipped_poses == 2
    assert summary.errors == []

    with MotionStore(lib_dir / "index.sqlite") as store:
        assert store.count_clips() == 1
        rec = store.get_clip(summary.clip_ids[0])
        assert rec is not None
        clip = load_clip(lib_dir / rec.file_path)
        assert clip.num_frames >= 2
