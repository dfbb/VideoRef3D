"""Unit tests for canonical vref22 quaternion math, FK, clip IO, retargeting, and Day-1 starters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from videoref3d.motions.clip_io import (
    ClipCache,
    MotionClip,
    compute_foot_contact,
    load_clip,
    save_clip,
)
from videoref3d.motions.quat import (
    q_angle_deg,
    q_conj,
    q_from_axis_angle,
    q_from_euler_xyz,
    q_from_matrix,
    q_identity,
    q_mul,
    q_normalize,
    q_rotate,
    q_slerp,
    q_swing_twist_roll,
    q_to_matrix,
)
from videoref3d.motions.retarget import (
    HAND_POSE_PRESETS,
    RawSkeletonMotion,
    detect_rig_profile,
    load_rig_profiles,
    resample_motion_slerp,
    retarget_raw_motion,
)
from videoref3d.motions.skeleton import compute_pose_feature, forward_kinematics
from videoref3d.motions.starters import (
    build_builtin_combat_primitives,
    extract_xbot_starter_clips,
    populate_starter_library,
)
from videoref3d.motions.store import MotionStore
from videoref3d.schema.constants import (
    FPS,
    VREF22_CANONICAL_HEIGHT_M,
    VREF22_HIP_HEIGHT_M,
    VREF22_INDEX,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / "assets"
RIG_PROFILES_DIR = ASSETS_DIR / "rig_profiles"
XBOT_GLB = ASSETS_DIR / "mannequins" / "Xbot.glb"


def _quat_close(q1: np.ndarray, q2: np.ndarray, atol: float = 1e-5) -> bool:
    """Compare unit quaternions up to double-cover sign (q == -q)."""
    dots = np.abs(np.sum(q1 * q2, axis=-1))
    return bool(np.all(np.isclose(dots, 1.0, atol=atol)))


def test_quat_xyzw_math_matches_scipy() -> None:
    rng = np.random.default_rng(42)
    r1 = Rotation.random(16, random_state=rng)
    r2 = Rotation.random(16, random_state=rng)
    q1 = r1.as_quat()  # xyzw
    q2 = r2.as_quat()

    # Identity & normalize (including zero-norm safety)
    ident = q_identity((3, 2))
    assert ident.shape == (3, 2, 4)
    np.testing.assert_allclose(ident[..., 3], 1.0)
    zero_safe = q_normalize(np.array([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.5]]))
    assert np.all(np.isfinite(zero_safe))
    np.testing.assert_allclose(zero_safe[0], [0.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(zero_safe[1], [0.0, 0.0, 0.0, 1.0])

    # q_mul vs scipy
    qm = q_mul(q1, q2)
    assert _quat_close(qm, (r1 * r2).as_quat(), atol=1e-5)

    # q_conj
    assert _quat_close(q_conj(q1), r1.inv().as_quat(), atol=1e-5)
    assert _quat_close(q_mul(q1, q_conj(q1)), q_identity((16,), dtype=np.float64), atol=1e-6)

    # q_rotate vs scipy
    vecs = rng.normal(size=(16, 3))
    np.testing.assert_allclose(q_rotate(q1, vecs), r1.apply(vecs), atol=1e-5)

    # q_from_axis_angle
    axes = rng.normal(size=(16, 3))
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    angles = rng.uniform(-np.pi, np.pi, size=(16,))
    q_aa = q_from_axis_angle(axes, angles)
    r_aa = Rotation.from_rotvec(axes * angles[:, None])
    assert _quat_close(q_aa, r_aa.as_quat(), atol=1e-5)

    # q_from_euler_xyz vs scipy extrinsic xyz
    eulers = rng.uniform(-np.pi, np.pi, size=(16, 3))
    assert _quat_close(q_from_euler_xyz(eulers), Rotation.from_euler("xyz", eulers).as_quat(), atol=1e-5)

    # q_to_matrix & q_from_matrix (including 180 deg edge cases)
    mats = q_to_matrix(q1)
    np.testing.assert_allclose(mats, r1.as_matrix(), atol=1e-5)
    assert _quat_close(q_from_matrix(mats), q1, atol=1e-5)
    q180 = q_from_axis_angle(np.eye(3), np.array([np.pi, np.pi, np.pi]))
    assert _quat_close(q_from_matrix(q_to_matrix(q180)), q180, atol=1e-5)

    # q_slerp (including explicit opposite-hemisphere input -q2)
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        qs_pos = q_slerp(q1, q2, t)
        qs_neg = q_slerp(q1, -q2, t)
        assert _quat_close(qs_pos, qs_neg, atol=1e-6)
        # Verify geodesic angle is t * full_angle
        full_deg = q_angle_deg(q1, q2)
        part_deg = q_angle_deg(q1, qs_pos)
        np.testing.assert_allclose(part_deg, full_deg * t, atol=1e-3)

    # q_swing_twist_roll reconstruction q == swing * twist
    axis_x = np.array([1.0, 0.0, 0.0])
    swing, twist, roll = q_swing_twist_roll(q1, axis_x)
    assert _quat_close(q_mul(swing, twist), q1, atol=1e-5)
    assert _quat_close(q_from_axis_angle(axis_x, roll), twist, atol=1e-5)
    assert np.all((roll >= -np.pi - 1e-6) & (roll <= np.pi + 1e-6))


def test_fk_tpose_ground_and_height() -> None:
    root_pos = np.array([[0.0, VREF22_HIP_HEIGHT_M, 0.0], [0.5, VREF22_HIP_HEIGHT_M, -0.3]], dtype=np.float32)
    delta_rot = q_identity((2, 22), dtype=np.float32)

    wpos, wrot = forward_kinematics(root_pos, delta_rot, height_scale=1.0)
    assert wpos.shape == (2, 22, 3)
    assert wrot.shape == (2, 22, 4)
    assert wpos.dtype == np.float32
    assert wrot.dtype == np.float32

    # Real SOMA-77 canonical T-pose joint centers: Head = 1.5983 m, LeftFoot = 0.0619 m, LeftToeBase = 0.0113 m
    assert np.isclose(wpos[0, VREF22_INDEX["Head"], 1], 1.598288, atol=1e-3)
    assert np.isclose(wpos[0, VREF22_INDEX["LeftFoot"], 1], 0.061886, atol=1e-3)
    assert np.isclose(wpos[0, VREF22_INDEX["RightFoot"], 1], 0.062251, atol=1e-3)
    assert np.isclose(wpos[0, VREF22_INDEX["LeftToeBase"], 1], 0.011291, atol=1e-3)

    # height_scale = 1.2 scales root-relative offsets cleanly
    wpos_scaled, _ = forward_kinematics(root_pos, delta_rot, height_scale=1.2)
    rel_base = wpos[0] - wpos[0, 0]
    rel_scaled = wpos_scaled[0] - wpos_scaled[0, 0]
    np.testing.assert_allclose(rel_scaled, rel_base * 1.2, atol=1e-5)

    # Pose feature is (132,) float16, invariant to XZ shift and Y yaw rotation
    feat_a = compute_pose_feature(root_pos, delta_rot, 0, fps=FPS)
    assert feat_a.shape == (132,)
    assert feat_a.dtype == np.float16
    assert np.all(np.isfinite(feat_a))

    yaw = q_from_axis_angle(np.array([0.0, 1.0, 0.0]), np.deg2rad(73.0)).astype(np.float32)
    shifted_root = q_rotate(yaw, root_pos) + np.array([3.2, 0.0, -4.7], dtype=np.float32)
    rotated_delta = delta_rot.copy()
    rotated_delta[:, 0] = q_mul(yaw, rotated_delta[:, 0])
    feat_b = compute_pose_feature(shifted_root, rotated_delta, 0, fps=FPS)
    np.testing.assert_allclose(feat_a.astype(np.float32), feat_b.astype(np.float32), atol=2e-2)


def test_clip_io_fp16_roundtrip_and_lru(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    t_len = 24
    rot = Rotation.random(t_len * 22, random_state=rng).as_quat().reshape(t_len, 22, 4).astype(np.float32)
    root = np.zeros((t_len, 3), dtype=np.float32)
    root[:, 1] = 1.0
    root[:, 2] = np.linspace(0.0, 1.2, t_len, dtype=np.float32)
    wpos, _ = forward_kinematics(root, rot)
    fc = compute_foot_contact(wpos, fps=FPS)
    assert fc.shape == (t_len, 2)
    assert fc.dtype == np.uint8
    assert set(np.unique(fc)).issubset({0, 1})

    clip = MotionClip(
        clip_id="roundtrip_test",
        fps=FPS,
        local_rot_xyzw=rot,
        root_pos=root,
        foot_contact=fc,
        entry_feat=compute_pose_feature(root, rot, 0, fps=FPS),
        exit_feat=compute_pose_feature(root, rot, -1, fps=FPS),
        source_hip_height_m=1.02,
        source_height_m=VREF22_CANONICAL_HEIGHT_M,
        hand_pose="fist",
        metadata={"tag": "test", "zh": "测试"},
    )
    out_path = tmp_path / "ro" / "roundtrip_test.vrefclip.npz"
    save_clip(clip, out_path, precision="fp16")
    assert out_path.exists()

    loaded = load_clip(out_path)
    assert loaded.clip_id == "roundtrip_test"
    assert loaded.fps == FPS
    assert loaded.hand_pose == "fist"
    assert loaded.metadata == {"tag": "test", "zh": "测试"}
    norms = np.linalg.norm(loaded.local_rot_xyzw, axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)
    assert _quat_close(loaded.local_rot_xyzw, rot, atol=2e-3)
    np.testing.assert_allclose(loaded.root_pos, root, atol=1e-6)
    np.testing.assert_array_equal(loaded.foot_contact, fc)
    assert loaded.entry_feat is not None and loaded.entry_feat.dtype == np.float16
    assert loaded.exit_feat is not None and loaded.exit_feat.dtype == np.float16

    # LRU cache hit & eviction
    cache = ClipCache(max_items=2)
    c1 = cache.get_or_load(out_path, clip_id="c1")
    c1_hit = cache.get_or_load(out_path, clip_id="c1")
    assert c1 is c1_hit
    assert cache.hits == 1
    assert cache.misses == 1
    cache.put("c2", loaded)
    cache.put("c3", loaded)
    assert "c1" not in cache
    assert "c2" in cache and "c3" in cache


def test_detect_rig_profile_ue5_suffixes_and_mixamo() -> None:
    profiles = load_rig_profiles(RIG_PROFILES_DIR)
    assert len(profiles) == 7
    assert {"ue5", "mixamo", "soma77", "soma22", "biped", "smplx", "unity_humanoid"} == set(profiles.keys())

    # UE5 with numeric Sketchfab suffixes (_61, _78) AND clean UE5 spine_01
    ue5_sketchfab = [
        "pelvis_78",
        "spine_01_61",
        "spine_02_62",
        "spine_03_63",
        "spine_04_64",
        "spine_05_65",
        "neck_01_10",
        "head_11",
        "clavicle_l_12",
        "upperarm_l_13",
        "lowerarm_l_14",
        "hand_l_15",
        "thigh_l_4",
        "calf_l_5",
        "foot_l_6",
        "ball_l_7",
    ]
    assert detect_rig_profile(ue5_sketchfab, profiles).name == "ue5"

    ue5_clean = ["pelvis", "spine_01", "spine_02", "spine_03", "spine_04", "spine_05", "clavicle_l", "thigh_l", "calf_l"]
    prof_ue5 = detect_rig_profile(ue5_clean, profiles)
    assert prof_ue5.name == "ue5"

    # Retarget clean UE5 5-spine + twist bone: exact match preserves spine_01 (does NOT strip _01!)
    bones = [
        "pelvis",
        "spine_01",
        "spine_02",
        "spine_03",
        "spine_04",
        "spine_05",
        "neck_01",
        "head",
        "clavicle_l",
        "upperarm_l",
        "upperarm_twist_01_l",
        "lowerarm_l",
    ]
    parents = [-1, 0, 1, 2, 3, 4, 5, 6, 5, 8, 9, 9]
    t_len = 6
    rest_pos = np.zeros((len(bones), 3), dtype=np.float32)
    rest_pos[0] = [0.0, 0.0, 1.0]  # Z-up 1.0 m hip height
    rest_rot = q_identity((len(bones),), dtype=np.float32)
    anim_rot = q_identity((t_len, len(bones)), dtype=np.float32)
    bend_10 = q_from_axis_angle(np.array([1.0, 0.0, 0.0]), np.deg2rad(10.0)).astype(np.float32)
    for idx in (1, 2, 3, 4, 5):  # spine_01..05 each bend 10 deg -> total 50 deg
        anim_rot[:, idx] = bend_10
    twist_40 = q_from_axis_angle(np.array([1.0, 0.0, 0.0]), np.deg2rad(40.0)).astype(np.float32)
    anim_rot[:, 10] = twist_40  # upperarm_twist_01_l weight 0.5 -> +20 deg absorbed into LeftArm
    root_pos = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (t_len, 1))
    raw_ue5 = RawSkeletonMotion(
        name="ue5_bend",
        fps=24.0,
        bone_names=bones,
        parent_indices=parents,
        rest_local_pos=rest_pos,
        rest_local_rot_xyzw=rest_rot,
        local_rot_xyzw=anim_rot,
        root_pos=root_pos,
    )
    clip_ue5 = retarget_raw_motion(raw_ue5, prof_ue5, target_fps=24)
    total_spine = q_mul(
        q_mul(clip_ue5.local_rot_xyzw[0, VREF22_INDEX["Spine1"]], clip_ue5.local_rot_xyzw[0, VREF22_INDEX["Spine2"]]),
        clip_ue5.local_rot_xyzw[0, VREF22_INDEX["Chest"]],
    )
    assert np.isclose(q_angle_deg(total_spine), 50.0, atol=0.5)
    assert np.isclose(q_angle_deg(clip_ue5.local_rot_xyzw[0, VREF22_INDEX["LeftArm"]]), 20.0, atol=0.5)
    # Z-up root (0, 0, 1.0) converted to Y-up (0, 1.0, 0)
    np.testing.assert_allclose(clip_ue5.root_pos[0], [0.0, 1.0, 0.0], atol=1e-4)

    # Mixamo & Biped & SOMA-77 vs SOMA-22
    assert detect_rig_profile(["mixamorig:Hips", "mixamorig:LeftUpLeg", "mixamorig:RightUpLeg", "mixamorig:Spine2"], profiles).name == "mixamo"
    assert detect_rig_profile(["Bip001 Pelvis", "Bip001 L Thigh", "Bip001 R Thigh", "Bip001 Spine"], profiles).name == "biped"
    assert detect_rig_profile(["Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "LeftShin", "HeadEnd", "LeftHandIndex1"], profiles).name == "soma77"
    assert detect_rig_profile(["Hips", "Spine1", "Spine2", "Chest", "Neck1", "LeftShin"], profiles).name == "soma22"

    # Resample 60fps -> 24fps sanity
    rot60 = q_identity((61, 2), dtype=np.float32)
    pos60 = np.stack([np.zeros(61), np.ones(61), np.linspace(0, 2.0, 61)], axis=-1).astype(np.float32)
    rot24, pos24 = resample_motion_slerp(rot60, pos60, src_fps=60.0, target_fps=24)
    assert rot24.shape == (25, 2, 4)
    np.testing.assert_allclose(pos24[-1, 2], 2.0, atol=1e-4)

    assert set(HAND_POSE_PRESETS.keys()) == {"fist", "open", "relaxed"}


def test_extract_xbot_7_clips_real_asset() -> None:
    assert XBOT_GLB.exists(), f"Missing real asset {XBOT_GLB}"
    clips = extract_xbot_starter_clips(XBOT_GLB, RIG_PROFILES_DIR)
    assert len(clips) == 7
    expected = {"idle", "walk", "run", "sneak_pose", "sad_pose", "agree", "headShake"}
    names = {c.metadata.get("action_name") for c in clips}
    assert names == expected

    for clip in clips:
        assert clip.fps == FPS
        assert clip.local_rot_xyzw.ndim == 3 and clip.local_rot_xyzw.shape[1:] == (22, 4)
        assert clip.root_pos.shape == (clip.num_frames, 3)
        assert clip.foot_contact.shape == (clip.num_frames, 2)
        assert np.all(np.isfinite(clip.local_rot_xyzw))
        assert np.all(np.isfinite(clip.root_pos))
        # Unit quaternions
        norms = np.linalg.norm(clip.local_rot_xyzw, axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-4)
        # Armature scale=0.01 applied cleanly: root Y ~ 0.5-1.2 m (NOT ~90 m or ~0.01 m!)
        y_vals = clip.root_pos[:, 1]
        assert np.all((y_vals >= 0.5) & (y_vals <= 1.25)), f"{clip.clip_id} bad root Y: {y_vals.min()}..{y_vals.max()}"
        # Frame-0 XZ normalized to zero
        np.testing.assert_allclose(clip.root_pos[0, [0, 2]], [0.0, 0.0], atol=1e-5)
        assert clip.entry_feat is not None and clip.entry_feat.shape == (132,)
        assert clip.exit_feat is not None and clip.exit_feat.shape == (132,)


def test_builtin_12_primitives_and_pairs(tmp_path: Path) -> None:
    clips, pairs = build_builtin_combat_primitives()
    clip_by_id = {c.clip_id: c for c in clips}

    expected_solo = {
        "combat_guard",
        "step_in",
        "step_back",
        "dodge_weave",
        "sprint_stop",
        "knockback_fall",
        "getup",
    }
    expected_pairs = {
        "pair_jab_vs_parry",
        "pair_cross_vs_stagger",
        "pair_roundhouse_vs_block",
        "pair_flying_kick_vs_block",
        "pair_low_sweep_vs_hop",
    }
    assert expected_solo.issubset(clip_by_id.keys())
    assert {p["pair_id"] for p in pairs} == expected_pairs
    assert len(pairs) == 5
    # 7 solo + 5 * 2 paired = 17 valid MotionClip instances
    assert len(clips) == 17

    for clip in clips:
        assert clip.fps == FPS
        assert clip.num_frames >= 16
        assert np.all(np.isfinite(clip.local_rot_xyzw))
        assert np.all(np.isfinite(clip.root_pos))
        np.testing.assert_allclose(np.linalg.norm(clip.local_rot_xyzw, axis=-1), 1.0, atol=1e-4)
        assert clip.foot_contact.dtype == np.uint8
        assert set(np.unique(clip.foot_contact)).issubset({0, 1})
        assert clip.entry_feat is not None and clip.entry_feat.shape == (132,)
        assert clip.exit_feat is not None and clip.exit_feat.shape == (132,)
        # No severe floor sinking across frames
        wpos, _ = forward_kinematics(clip.root_pos, clip.local_rot_xyzw)
        assert wpos[:, :, 1].min() >= -0.05, f"{clip.clip_id} sinks below floor: {wpos[:, :, 1].min()}"

    # Validate each pair references valid clips and realistic contact proximity at hit_frame
    for pair in pairs:
        atk = clip_by_id[pair["attacker_clip_id"]]
        dfn = clip_by_id[pair["defender_clip_id"]]
        hf = pair["hit_frame"]
        assert 0 < hf < min(atk.num_frames, dfn.num_frames)
        assert pair["bone_a"] in VREF22_INDEX
        assert pair["bone_b"] in VREF22_INDEX
        assert atk.hand_pose == "fist"

        atk_wpos, _ = forward_kinematics(atk.root_pos, atk.local_rot_xyzw)
        dfn_wpos, _ = forward_kinematics(dfn.root_pos, dfn.local_rot_xyzw)
        dyaw_q = q_from_axis_angle(np.array([0.0, 1.0, 0.0]), np.deg2rad(pair["rel_dyaw_deg"])).astype(np.float32)
        pa = atk_wpos[hf, VREF22_INDEX[pair["bone_a"]]]
        pb = q_rotate(dyaw_q, dfn_wpos[hf, VREF22_INDEX[pair["bone_b"]]]) + np.array(
            [pair["rel_dx"], 0.0, pair["rel_dz"]], dtype=np.float32
        )
        dist = float(np.linalg.norm(pa - pb))
        assert dist <= 0.45, f"{pair['pair_id']} hit_frame distance too large: {dist:.3f} m"

    # Idempotent populate_starter_library
    summary1 = populate_starter_library(tmp_path / "lib", ASSETS_DIR)
    summary2 = populate_starter_library(tmp_path / "lib", ASSETS_DIR)
    assert summary1["xbot_clips"] == 7
    assert summary1["primitive_clips"] == 17
    assert summary1["pairs"] == 5
    assert summary2["clips_total"] == 24
    store = MotionStore(tmp_path / "lib" / "index.sqlite")
    try:
        assert store.count_clips() == 24
        assert store.get_pair("pair_flying_kick_vs_block") is not None
    finally:
        store.close()
