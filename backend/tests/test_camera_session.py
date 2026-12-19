"""Unit, Gate A, Gate B, and Review Focus #5 tests for camera solver, exporters, and ProjectSession."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from videoref3d.engine.camera import solve_camera_tracks
from videoref3d.engine.exporters import (
    build_camera_json,
    build_cuts_otio,
    build_pose_2d_json,
    compute_camera_matrices,
    project_points_2d,
)
from videoref3d.engine.session import ProjectSession, RevConflictError
from videoref3d.motions.clip_io import MotionClip, compute_foot_contact
from videoref3d.motions.quat import q_from_axis_angle, q_identity
from videoref3d.motions.skeleton import forward_kinematics
from videoref3d.motions.starters import build_builtin_combat_primitives
from videoref3d.motions.store import ClipPairRecord
from videoref3d.schema.constants import (
    CAMERA_PRESETS,
    FPS,
    VREF22_CANONICAL_HEIGHT_M,
    VREF22_HIP_HEIGHT_M,
    VREF22_INDEX,
)
from videoref3d.schema.models import (
    ActorSpec,
    BeatResolution,
    BeatSpec,
    BezierKeyframe,
    CameraCurve,
    CameraRules,
    Command,
    ContactSpec,
    FrameRange,
    LockEntry,
    ManualPoseOverride,
    PatchOp,
    ProjectState,
    PropSpec,
    ShotSpec,
    SpawnSpec,
    StageSpec,
)


def _two_actor_world_pos(num_frames: int = 240) -> dict[str, np.ndarray]:
    rp_a = np.zeros((num_frames, 3), dtype=np.float32)
    rp_a[:, 0] = np.linspace(-1.0, -0.5, num_frames, dtype=np.float32)
    rp_a[:, 1] = VREF22_HIP_HEIGHT_M
    rot_a = q_identity((num_frames, 22), dtype=np.float32)
    rot_a[:, 0] = q_from_axis_angle(np.array([0.0, 1.0, 0.0]), math.pi / 2.0)

    rp_b = np.zeros((num_frames, 3), dtype=np.float32)
    rp_b[:, 0] = np.linspace(1.0, 0.6, num_frames, dtype=np.float32)
    rp_b[:, 1] = VREF22_HIP_HEIGHT_M
    rot_b = q_identity((num_frames, 22), dtype=np.float32)
    rot_b[:, 0] = q_from_axis_angle(np.array([0.0, 1.0, 0.0]), -math.pi / 2.0)

    wpa, _ = forward_kinematics(rp_a, rot_a)
    wpb, _ = forward_kinematics(rp_b, rot_b)
    return {"A": wpa, "B": wpb}


def _make_clip(clip_id: str, n: int = 60, disp_z: float = 0.0) -> MotionClip:
    rp = np.zeros((n, 3), dtype=np.float32)
    rp[:, 1] = VREF22_HIP_HEIGHT_M
    if n > 1 and disp_z != 0.0:
        rp[:, 2] = np.linspace(0.0, disp_z, n, dtype=np.float32)
    rot = q_identity((n, 22), dtype=np.float32)
    wp, _ = forward_kinematics(rp, rot)
    return MotionClip(
        clip_id=clip_id,
        fps=FPS,
        local_rot_xyzw=rot,
        root_pos=rp,
        foot_contact=compute_foot_contact(wp, fps=FPS),
        source_height_m=VREF22_CANONICAL_HEIGHT_M,
        source_hip_height_m=VREF22_HIP_HEIGHT_M,
        metadata={"motion_type": "root_motion" if abs(disp_z) > 0.1 else "in_place", "is_loopable": True},
    )


def _bundle_sha256(bundle) -> str:
    h = hashlib.sha256()
    for arr in (
        bundle.root_pos,
        bundle.delta_rot_xyzw,
        bundle.world_joint_pos,
        bundle.prop_pose,
        bundle.camera,
        bundle.shot_idx,
    ):
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def test_all_32_camera_presets_finite_and_seeded() -> None:
    """Evaluates all 32 CAMERA_PRESETS on a 2-actor 240-frame scene with exact seed determinism."""
    assert len(CAMERA_PRESETS) == 32
    wpos = _two_actor_world_pos(240)
    empty_props = np.zeros((0, 240, 7), dtype=np.float32)
    impulses = np.zeros((240,), dtype=np.float32)
    impulses[100] = 0.35

    for preset in CAMERA_PRESETS:
        proj = ProjectState(
            seed=12345,
            duration_frames=240,
            cast=[
                ActorSpec(id="A", spawn=SpawnSpec(position=(-1.0, 0.0, 0.0), yaw_deg=90.0)),
                ActorSpec(id="B", spawn=SpawnSpec(position=(1.0, 0.0, 0.0), yaw_deg=-90.0)),
            ],
            shots=[
                ShotSpec(
                    id="s1",
                    frames=FrameRange(start=0, end=240),
                    preset=preset,  # type: ignore[arg-type]
                    subject_ids=["A", "B"],
                    shake_intensity=0.15 if preset == "handheld_shake" else 0.05,
                )
            ],
        )
        cam1, sidx1, _ = solve_camera_tracks(proj, wpos, empty_props, impulses)
        cam2, sidx2, _ = solve_camera_tracks(proj, wpos, empty_props, impulses)

        assert cam1.shape == (240, 10), f"preset={preset}"
        assert cam1.dtype == np.float32
        assert sidx1.shape == (240,)
        assert sidx1.dtype == np.uint16
        assert np.all(np.isfinite(cam1)), f"non-finite values in preset={preset}"
        assert np.array_equal(cam1.tobytes(), cam2.tobytes()), f"non-deterministic preset={preset}"
        assert np.array_equal(sidx1, sidx2)

        # Spot check camera matrix finiteness & orthogonality
        K, w2c = compute_camera_matrices(cam1[120], 1280, 720)
        assert np.all(np.isfinite(K)) and np.all(np.isfinite(w2c))
        rot = w2c[:3, :3]
        assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-5)
        assert math.isclose(float(np.linalg.det(rot)), 1.0, abs_tol=1e-5)


def test_bezier_camera_curve_interpolation() -> None:
    """Verifies start/end endpoints, lens->FOV conversion, and tangent bending on CameraCurve."""
    wpos = _two_actor_world_pos(60)
    curve = CameraCurve(
        shot_id="s1",
        pos_x=[
            BezierKeyframe(frame=0, value=0.0, out_tangent=(15.0, 6.0)),
            BezierKeyframe(frame=59, value=6.0, in_tangent=(-15.0, 0.0)),
        ],
        pos_y=[
            BezierKeyframe(frame=0, value=1.5),
            BezierKeyframe(frame=59, value=2.5),
        ],
        pos_z=[
            BezierKeyframe(frame=0, value=5.0),
            BezierKeyframe(frame=59, value=5.0),
        ],
        target_x=[BezierKeyframe(frame=0, value=0.0), BezierKeyframe(frame=59, value=0.0)],
        target_y=[BezierKeyframe(frame=0, value=1.0), BezierKeyframe(frame=59, value=1.0)],
        target_z=[BezierKeyframe(frame=0, value=0.0), BezierKeyframe(frame=59, value=0.0)],
        lens_mm=[BezierKeyframe(frame=0, value=24.0), BezierKeyframe(frame=59, value=50.0)],
        roll_deg=[BezierKeyframe(frame=0, value=0.0), BezierKeyframe(frame=59, value=12.0)],
    )
    proj = ProjectState(
        duration_frames=60,
        cast=[ActorSpec(id="A"), ActorSpec(id="B")],
        camera_rules=CameraRules(enforce_180_axis=False, avoid_occlusion=False, sensor_height_mm=24.0),
        shots=[ShotSpec(id="s1", frames=FrameRange(start=0, end=60), preset="static", use_curve=True)],
        camera_curves={"s1": curve},
    )
    cam, _, _ = solve_camera_tracks(
        proj, wpos, np.zeros((0, 60, 7), dtype=np.float32), np.zeros((60,), dtype=np.float32)
    )
    assert float(cam[0, 0]) == pytest.approx(0.0, abs=1e-4)
    assert float(cam[59, 0]) == pytest.approx(6.0, abs=1e-4)
    # Steep upward out_tangent pushes midpoint pos_x strictly above linear midpoint 3.0
    assert float(cam[29, 0]) > 3.6
    # Verify vertical FOV from lens_mm (24mm on 24mm sensor => 2*atan(0.5) ~= 53.13 deg)
    expected_fov0 = math.degrees(2.0 * math.atan(24.0 / (2.0 * 24.0)))
    expected_fov59 = math.degrees(2.0 * math.atan(24.0 / (2.0 * 50.0)))
    assert float(cam[0, 6]) == pytest.approx(expected_fov0, abs=1e-3)
    assert float(cam[59, 6]) == pytest.approx(expected_fov59, abs=1e-3)
    assert float(cam[59, 7]) == pytest.approx(12.0, abs=1e-3)


def test_180_axis_clamped_and_occlusion_dodged() -> None:
    """Clamps cross-axis camera to axis_side and auto-dodges tall occluding cuboid at hit_frame."""
    num_frames = 60
    wpos = _two_actor_world_pos(num_frames)
    # Actors A (-1.. -0.5, 0) -> B (1..0.6, 0); axis_side = +1 corresponds to +Z side!
    # 1) Place camera deliberately on -Z side (azimuth_deg = 180)
    proj_axis = ProjectState(
        duration_frames=num_frames,
        cast=[ActorSpec(id="A"), ActorSpec(id="B")],
        camera_rules=CameraRules(enforce_180_axis=True, axis_side=1, avoid_occlusion=False),
        shots=[
            ShotSpec(
                id="s_cross",
                frames=FrameRange(start=0, end=num_frames),
                preset="static",
                subject_ids=["A", "B"],
                azimuth_deg=180.0,
                distance_m=4.0,
                cross_axis_allowed=False,
            )
        ],
    )
    cam_axis, _, issues_axis = solve_camera_tracks(
        proj_axis, wpos, np.zeros((0, num_frames, 7), dtype=np.float32), np.zeros((num_frames,), dtype=np.float32)
    )
    # All frames clamped to +Z side (> 0)
    assert float(np.min(cam_axis[:, 2])) > 0.1
    assert any(i.code == "AXIS_180_VIOLATION" and i.auto_fixed for i in issues_axis)

    # 2) Place tall pillar right between camera (+Z=4.0) and hit point (~(0, 1.1, 0)) at frame 30
    blocker = PropSpec(
        id="pillar_block",
        kind="pillar",
        size=(1.2, 2.2, 0.6),
        position=(0.0, 1.1, 2.0),
        mode="static",
    )
    prop_poses = np.zeros((1, num_frames, 7), dtype=np.float32)
    prop_poses[0, :, :3] = [0.0, 1.1, 2.0]
    prop_poses[0, :, 6] = 1.0

    proj_occ = ProjectState(
        duration_frames=num_frames,
        stage=StageSpec(props=[blocker]),
        cast=[ActorSpec(id="A"), ActorSpec(id="B")],
        beats=[
            BeatSpec(
                id="b_hit",
                frames=FrameRange(start=0, end=num_frames),
                mode="paired",
                attacker="A",
                defender="B",
                category="paired_strike",
                contact=ContactSpec(hit_frame=30, bone_a="RightHand", bone_b="LeftForeArm"),
            )
        ],
        camera_rules=CameraRules(enforce_180_axis=True, axis_side=1, avoid_occlusion=True),
        shots=[
            ShotSpec(
                id="s_occ",
                frames=FrameRange(start=0, end=num_frames),
                preset="static",
                subject_ids=["A", "B"],
                azimuth_deg=0.0,
                distance_m=4.0,
                height_m=1.1,
            )
        ],
    )
    cam_occ, _, issues_occ = solve_camera_tracks(
        proj_occ, wpos, prop_poses, np.zeros((num_frames,), dtype=np.float32)
    )
    assert not any(i.code == "CAMERA_OCCLUSION" and i.severity == "error" for i in issues_occ)
    # Verify ray from camera at frame 30 to hit midpoint does NOT intersect pillar AABB
    from videoref3d.engine.camera import ray_intersects_obb

    hit_mid = 0.5 * (
        wpos["A"][30, VREF22_INDEX["RightHand"]] + wpos["B"][30, VREF22_INDEX["LeftForeArm"]]
    )
    assert not ray_intersects_obb(
        cam_occ[30, :3],
        hit_mid,
        prop_poses[0, 30, :3],
        prop_poses[0, 30, 3:7],
        np.array(blocker.size),
    )
    # Must still remain on allowed +Z 180-degree side!
    assert float(cam_occ[30, 2]) > 0.1


def test_projection_roundtrip_under_half_pixel() -> None:
    """Gate A: 3D joints projected via camera.json K & w2c match pose_2d.json within < 1e-4 px."""
    wpos_dict = _two_actor_world_pos(24)
    wpos_arr = np.stack([wpos_dict["A"], wpos_dict["B"]], axis=0)  # (2, 24, 22, 3)
    proj = ProjectState(
        duration_frames=24,
        cast=[ActorSpec(id="A"), ActorSpec(id="B")],
        shots=[
            ShotSpec(
                id="s1",
                frames=FrameRange(start=0, end=24),
                preset="dutch_angle",
                roll_deg=14.0,
                shake_intensity=0.1,
            )
        ],
    )
    cam, sidx, _ = solve_camera_tracks(
        proj, wpos_dict, np.zeros((0, 24, 7), dtype=np.float32), np.zeros((24,), dtype=np.float32)
    )
    cam_json = build_camera_json(cam, sidx, proj, width=1280, height=720)
    pose_json = build_pose_2d_json(wpos_arr, ["A", "B"], cam, width=1280, height=720, fps=FPS)

    max_err = 0.0
    for f in range(24):
        K = np.asarray(cam_json["frames"][f]["K"], dtype=np.float64)
        w2c = np.asarray(cam_json["frames"][f]["w2c"], dtype=np.float64)
        for a_idx, aid in enumerate(("A", "B")):
            pts3d = wpos_arr[a_idx, f]
            proj_uvz = project_points_2d(pts3d, K, w2c)
            ref_kps = np.asarray(pose_json["frames"][f]["actors"][aid]["keypoints_2d"], dtype=np.float64)
            err = float(np.max(np.abs(proj_uvz[:, :2] - ref_kps[:, :2])))
            max_err = max(max_err, err)

    assert max_err < 1e-4


def test_camera_edit_skips_motion_recompute() -> None:
    """Editing a shot increments camera_runs by 1 and motion_runs by 0; beat edit is scoped."""
    c_idle = _make_clip("idle", 60, 0.0)
    c_step = _make_clip("step", 60, 0.5)
    project = ProjectState(
        duration_frames=60,
        cast=[
            ActorSpec(id="A", spawn=SpawnSpec(position=(-1.0, 0.0, 0.0), yaw_deg=90.0)),
            ActorSpec(id="B", spawn=SpawnSpec(position=(1.0, 0.0, 0.0), yaw_deg=-90.0)),
            ActorSpec(id="C", spawn=SpawnSpec(position=(0.0, 0.0, -4.0), yaw_deg=0.0)),
        ],
        beats=[
            BeatSpec(
                id="b_pair",
                frames=FrameRange(start=0, end=60),
                mode="paired",
                attacker="A",
                defender="B",
                category="paired_strike",
                resolution=BeatResolution(clip_id="idle", partner_clip_id="idle", status="matched"),
            ),
            BeatSpec(
                id="b_c",
                frames=FrameRange(start=0, end=60),
                mode="single",
                actor_id="C",
                category="idle",
                resolution=BeatResolution(clip_id="idle", status="matched"),
            ),
        ],
        shots=[ShotSpec(id="s1", frames=FrameRange(start=0, end=60), preset="static")],
    )
    session = ProjectSession(project, clips_override={"idle": c_idle, "step": c_step})
    b0 = session.get_compiled_frame_bundle()
    m0 = session.compile_counts["motion_runs"]
    c0 = session.compile_counts["camera_runs"]

    res_cam = session.apply_command(
        Command(
            base_rev=session.project.rev,
            ops=[PatchOp(op="replace", path="shot.s1.preset", value="dolly_in")],
            reason="Switch camera preset",
        )
    )
    assert res_cam.dirty.camera_only is True
    b1 = session.get_compiled_frame_bundle()
    assert session.compile_counts["motion_runs"] == m0
    assert session.compile_counts["camera_runs"] == c0 + 1
    assert np.array_equal(b0.root_pos, b1.root_pos)
    assert not np.array_equal(b0.camera, b1.camera)

    # Modifying paired beat recomputes only A & B (paired partner), NOT distant C
    res_beat = session.apply_command(
        Command(
            base_rev=session.project.rev,
            ops=[PatchOp(op="replace", path="beat.b_pair.clip", value="step")],
            reason="Swap paired clip",
        )
    )
    assert res_beat.dirty.camera_only is False
    assert set(res_beat.dirty.actor_ids) == {"A", "B"}
    assert set(session.last_compiled_actor_ids) == {"A", "B"}
    assert session.compile_counts["motion_runs"] == m0 + 1


def test_rev_conflict_and_undo_redo_coalesce() -> None:
    """Stale base_rev raises RevConflictError; shared coalesce_key merges into 1 Undo step."""
    c_idle = _make_clip("idle", 48)
    project = ProjectState(
        duration_frames=48,
        stage=StageSpec(props=[PropSpec(id="crate_1", position=(0.0, 0.45, 0.0))]),
        cast=[ActorSpec(id="A")],
        beats=[
            BeatSpec(
                id="b1",
                frames=FrameRange(start=0, end=48),
                mode="single",
                actor_id="A",
                resolution=BeatResolution(clip_id="idle", status="matched"),
            )
        ],
        shots=[ShotSpec(id="s1", frames=FrameRange(start=0, end=48), preset="static")],
    )
    session = ProjectSession(project, clips_override={"idle": c_idle})
    assert session.project.rev == 0

    with pytest.raises(RevConflictError) as exc_info:
        session.apply_command(
            Command(base_rev=99, ops=[PatchOp(op="replace", path="shot.s1.lens_mm", value=50.0)])
        )
    assert exc_info.value.expected_rev == 99
    assert exc_info.value.actual_rev == 0

    # Two consecutive drags sharing coalesce_key collapse into 1 Undo step
    session.apply_command(
        Command(
            base_rev=0,
            coalesce_key="drag_crate_1",
            ops=[PatchOp(op="replace", path="stage.prop.crate_1.position", value=(1.0, 0.45, 0.0))],
        )
    )
    session.apply_command(
        Command(
            base_rev=1,
            coalesce_key="drag_crate_1",
            ops=[PatchOp(op="replace", path="stage.prop.crate_1.position", value=(2.5, 0.45, 0.0))],
        )
    )
    assert session.project.stage.props[0].position == (2.5, 0.45, 0.0)
    assert session.project.rev == 2

    # Single Undo returns all the way back to (0.0, 0.45, 0.0)!
    session.undo()
    assert session.project.stage.props[0].position == (0.0, 0.45, 0.0)

    # Single Redo restores (2.5, 0.45, 0.0)!
    session.redo()
    assert session.project.stage.props[0].position == (2.5, 0.45, 0.0)


def test_locks_survive_patch_and_undo() -> None:
    """Review Focus #5: locked beat.b1 and pose.A.RightHand@50 survive patches & Undo/Redo."""
    c_idle = _make_clip("idle", 80)
    c_alt = _make_clip("alt", 80, 0.4)
    q_orig = tuple(float(v) for v in q_from_axis_angle(np.array([1.0, 0.0, 0.0]), math.radians(30.0)))
    q_new = tuple(float(v) for v in q_from_axis_angle(np.array([0.0, 1.0, 0.0]), math.radians(70.0)))

    project = ProjectState(
        duration_frames=80,
        cast=[ActorSpec(id="A")],
        beats=[
            BeatSpec(
                id="b1",
                frames=FrameRange(start=0, end=80),
                mode="single",
                actor_id="A",
                query="original guard",
                resolution=BeatResolution(clip_id="idle", status="matched"),
            )
        ],
        manual_pose_overrides=[
            ManualPoseOverride(
                id="ov1",
                actor_id="A",
                frame=50,
                joint="RightHand",
                mode="replace",
                quat_xyzw=q_orig,
            )
        ],
        shots=[ShotSpec(id="s1", frames=FrameRange(start=0, end=80), preset="static", lens_mm=35.0)],
        locks=[
            LockEntry(path="beat.b1", locked_by="user"),
            LockEntry(path="pose.A.RightHand@50", locked_by="user"),
        ],
    )
    session = ProjectSession(project, clips_override={"idle": c_idle, "alt": c_alt})

    # Mixed command: 2 locked ops + 1 unlocked op
    res = session.apply_command(
        Command(
            base_rev=session.project.rev,
            ops=[
                PatchOp(op="replace", path="beat.b1.query", value="hijacked"),
                PatchOp(op="replace", path="pose.A.RightHand@50.quat_xyzw", value=q_new),
                PatchOp(op="replace", path="shot.s1.lens_mm", value=55.0),
            ],
            source="llm",
        )
    )
    assert "beat.b1.query" in res.skipped_locked
    assert "pose.A.RightHand@50.quat_xyzw" in res.skipped_locked
    assert session.project.beats[0].query == "original guard"
    assert session.project.manual_pose_overrides[0].quat_xyzw == pytest.approx(q_orig, abs=1e-5)
    assert session.project.shots[0].lens_mm == 55.0

    # Lock also survives set_lock + Undo/Redo deterministically
    session.set_lock(["shot.s1.preset"], locked=True, locked_by="user")
    session.undo()
    assert session.project.shots[0].lens_mm == 35.0
    assert session.project.beats[0].query == "original guard"
    assert session.project.manual_pose_overrides[0].quat_xyzw == pytest.approx(q_orig, abs=1e-5)
    lock_paths = {lk.path for lk in session.project.locks}
    assert {"beat.b1", "pose.A.RightHand@50", "shot.s1.preset"}.issubset(lock_paths)

    session.redo()
    assert session.project.shots[0].lens_mm == 55.0
    assert session.project.beats[0].query == "original guard"
    assert session.project.manual_pose_overrides[0].quat_xyzw == pytest.approx(q_orig, abs=1e-5)
    b_after = session.get_compiled_frame_bundle()
    # Pose override at frame 50 still matches q_orig exactly after QA
    q_compiled = b_after.delta_rot_xyzw[0, 50, VREF22_INDEX["RightHand"]]
    assert abs(float(np.dot(q_compiled, np.asarray(q_orig, dtype=np.float32)))) > 0.9999


def test_cuts_otio_valid_schema_and_determinism() -> None:
    """OTIO Timeline.1 rate 24.0 sums to exact 240 frames; CompiledBundle is byte-deterministic."""
    clips_list, pairs_list = build_builtin_combat_primitives()
    clips = {c.clip_id: c for c in clips_list}
    raw_pair = pairs_list[0]
    pair = ClipPairRecord(
        pair_id=raw_pair["pair_id"],
        attacker_clip_id=raw_pair["attacker_clip_id"],
        defender_clip_id=raw_pair["defender_clip_id"],
        rel_dx=raw_pair["rel_dx"],
        rel_dz=raw_pair["rel_dz"],
        rel_dyaw_deg=raw_pair["rel_dyaw_deg"],
        hit_frame=raw_pair["hit_frame"],
        bone_a=raw_pair["bone_a"],
        bone_b=raw_pair["bone_b"],
    )
    proj = ProjectState(
        name="Hero 10s",
        seed=777,
        duration_frames=240,
        cast=[
            ActorSpec(id="A", spawn=SpawnSpec(position=(0.0, 0.0, 0.0), yaw_deg=0.0)),
            ActorSpec(
                id="B",
                spawn=SpawnSpec(position=(pair.rel_dx, 0.0, pair.rel_dz), yaw_deg=pair.rel_dyaw_deg),
            ),
        ],
        beats=[
            BeatSpec(
                id="b1",
                frames=FrameRange(start=0, end=240),
                mode="paired",
                attacker="A",
                defender="B",
                category="paired_strike",
                contact=ContactSpec(
                    hit_frame=pair.hit_frame,
                    bone_a=pair.bone_a,
                    bone_b=pair.bone_b,
                    hitstop_frames=3,
                    impulse_shake=0.3,
                ),
                resolution=BeatResolution(
                    clip_id=pair.attacker_clip_id,
                    partner_clip_id=pair.defender_clip_id,
                    pair_id=pair.pair_id,
                    status="matched",
                ),
            )
        ],
        shots=[
            ShotSpec(id="s1", frames=FrameRange(start=0, end=72), preset="two_shot"),
            ShotSpec(id="s2", frames=FrameRange(start=72, end=144), preset="low_angle_dolly_in"),
            ShotSpec(id="s3", frames=FrameRange(start=144, end=200), preset="orbit"),
            ShotSpec(id="s4", frames=FrameRange(start=200, end=240), preset="crane_up"),
        ],
    )

    otio = build_cuts_otio(proj)
    assert otio["OTIO_SCHEMA"] == "Timeline.1"
    assert otio["global_start_time"]["rate"] == 24.0
    video_track = otio["tracks"]["children"][0]
    assert video_track["OTIO_SCHEMA"] == "Track.1"
    total_dur = 0.0
    for clip_item in video_track["children"]:
        sr = clip_item["source_range"]
        assert sr["duration"]["rate"] == 24.0
        total_dur += sr["duration"]["value"]
    assert total_dur == pytest.approx(240.0, abs=1e-6)

    # Byte-level determinism (Gate A)
    s1 = ProjectSession(proj.model_copy(deep=True), clips_override=clips, pairs_override={pair.pair_id: pair})
    s2 = ProjectSession(proj.model_copy(deep=True), clips_override=clips, pairs_override={pair.pair_id: pair})
    b1 = s1.get_compiled_frame_bundle()
    b2 = s2.get_compiled_frame_bundle()
    assert b1.duration_frames == 240
    assert _bundle_sha256(b1) == _bundle_sha256(b2)


def test_angular_velocity_warning_and_prop_dirty_path(tmp_path) -> None:
    """Warns on >12 deg/frame view speed (exempting whip_pan), prop edit skips motion_runs, validate filters."""
    from videoref3d.motions.clip_io import ClipCache
    from videoref3d.motions.starters import populate_starter_library
    from videoref3d.motions.store import MotionStore

    wpos = _two_actor_world_pos(20)
    fast_curve = CameraCurve(
        shot_id="s_fast",
        pos_x=[BezierKeyframe(frame=0, value=0.0), BezierKeyframe(frame=19, value=0.0)],
        pos_y=[BezierKeyframe(frame=0, value=1.5), BezierKeyframe(frame=19, value=1.5)],
        pos_z=[BezierKeyframe(frame=0, value=2.0), BezierKeyframe(frame=19, value=2.0)],
        target_x=[
            BezierKeyframe(frame=0, value=-3.0, out_tangent=(0.0, 0.0)),
            BezierKeyframe(frame=2, value=3.0, in_tangent=(0.0, 0.0)),
            BezierKeyframe(frame=19, value=3.0),
        ],
        target_y=[BezierKeyframe(frame=0, value=1.0), BezierKeyframe(frame=19, value=1.0)],
        target_z=[BezierKeyframe(frame=0, value=0.0), BezierKeyframe(frame=19, value=0.0)],
    )
    proj_fast = ProjectState(
        duration_frames=20,
        cast=[ActorSpec(id="A"), ActorSpec(id="B")],
        camera_rules=CameraRules(enforce_180_axis=False, avoid_occlusion=False),
        shots=[ShotSpec(id="s_fast", frames=FrameRange(start=0, end=20), preset="static", use_curve=True)],
        camera_curves={"s_fast": fast_curve},
    )
    _, _, issues_fast = solve_camera_tracks(
        proj_fast, wpos, np.zeros((0, 20, 7), dtype=np.float32), np.zeros((20,), dtype=np.float32)
    )
    assert any(i.code == "CAMERA_ANGULAR_VELOCITY" and i.severity == "warning" for i in issues_fast)

    # Same curve under whip_pan preset is exempt from angular velocity warning
    proj_whip = proj_fast.model_copy(deep=True)
    proj_whip.shots[0].preset = "whip_pan"
    _, _, issues_whip = solve_camera_tracks(
        proj_whip, wpos, np.zeros((0, 20, 7), dtype=np.float32), np.zeros((20,), dtype=np.float32)
    )
    assert not any(i.code == "CAMERA_ANGULAR_VELOCITY" for i in issues_whip)

    # Prop-only edit with real MotionStore + ClipCache skips motion_runs
    lib_dir = tmp_path / "lib"
    empty_assets = tmp_path / "assets"
    empty_assets.mkdir()
    populate_starter_library(lib_dir, empty_assets)
    store = MotionStore(lib_dir / "index.sqlite")
    cache = ClipCache(max_items=64)

    proj_prop = ProjectState(
        duration_frames=48,
        stage=StageSpec(props=[PropSpec(id="c1", position=(2.5, 0.45, 0.0))]),
        cast=[ActorSpec(id="A")],
        beats=[
            BeatSpec(
                id="b1",
                frames=FrameRange(start=0, end=48),
                mode="single",
                actor_id="A",
                resolution=BeatResolution(clip_id="combat_guard", status="matched"),
            )
        ],
        shots=[ShotSpec(id="s1", frames=FrameRange(start=0, end=48), preset="static")],
    )
    sess = ProjectSession(proj_prop, store=store, cache=cache)
    assert "combat_guard" in cache
    m0 = sess.compile_counts["motion_runs"]
    p0 = sess.compile_counts["prop_runs"]
    q0 = sess.compile_counts["qa_runs"]
    c0 = sess.compile_counts["camera_runs"]

    res_p = sess.apply_command(
        Command(
            base_rev=sess.project.rev,
            ops=[PatchOp(op="replace", path="prop.c1.position", value=(3.0, 0.45, 0.0))],
        )
    )
    assert res_p.dirty.props_dirty is True
    assert sess.compile_counts["motion_runs"] == m0
    assert sess.compile_counts["prop_runs"] == p0 + 1
    assert sess.compile_counts["qa_runs"] == q0 + 1
    assert sess.compile_counts["camera_runs"] == c0 + 1
    assert isinstance(sess.validate(FrameRange(start=0, end=24)), list)
    store.close()


def test_camera_stays_smooth_when_actors_cross_and_reverse_subjects() -> None:
    """Regression: crossing/clinching actors, reversed subject_ids, occlusion, and heavy shake never bounce."""
    num_frames = 120
    # Actors cross right past each other around frame 50..70 (sep dips to 0.15m, line-of-action spins ~180 deg)
    wpos_a = np.zeros((num_frames, 22, 3), dtype=np.float32)
    wpos_b = np.zeros((num_frames, 22, 3), dtype=np.float32)
    t = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)
    ax = -2.0 + 4.0 * t
    az = 0.08 * np.sin(np.pi * t)
    bx = 2.0 - 4.0 * t
    bz = -0.08 * np.sin(np.pi * t)
    for j in range(22):
        jy = 0.95 if j == 0 else (1.25 if j == VREF22_INDEX["Chest"] else 1.55)
        wpos_a[:, j, 0] = ax
        wpos_a[:, j, 1] = jy
        wpos_a[:, j, 2] = az
        wpos_b[:, j, 0] = bx
        wpos_b[:, j, 1] = jy
        wpos_b[:, j, 2] = bz
    wpos = {"A": wpos_a, "B": wpos_b}
    empty_props = np.zeros((0, num_frames, 7), dtype=np.float32)
    impulses = np.zeros((num_frames,), dtype=np.float32)
    impulses[40] = 1.6

    # 1) Crossing actors mid-shot must NOT teleport static/orbit/spiral/two_shot/over_the_shoulder cameras
    for preset, az_deg in [
        ("static", 90.0),
        ("orbit", 45.0),
        ("spiral", 70.0),
        ("two_shot", 90.0),
        ("over_the_shoulder", 10.0),
        ("low_angle_dolly_in", 45.0),
    ]:
        proj = ProjectState(
            seed=7,
            duration_frames=num_frames,
            cast=[ActorSpec(id="A"), ActorSpec(id="B")],
            camera_rules=CameraRules(enforce_180_axis=True, axis_side=1, avoid_occlusion=False),
            shots=[
                ShotSpec(
                    id="s1",
                    frames=FrameRange(start=0, end=num_frames),
                    preset=preset,  # type: ignore[arg-type]
                    subject_ids=["A", "B"],
                    azimuth_deg=az_deg,
                    distance_m=4.0,
                    height_m=1.5,
                    shake_intensity=1.6,
                )
            ],
        )
        cam, _, _ = solve_camera_tracks(proj, wpos, empty_props, impulses)
        pos = cam[:, 0:3].astype(np.float64)
        eff_tgt = cam[:, 3:6].astype(np.float64).copy()
        eff_tgt[:, 0] += cam[:, 8]
        eff_tgt[:, 1] += cam[:, 9]
        dpos = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        views = eff_tgt - pos
        views /= np.maximum(np.linalg.norm(views, axis=1, keepdims=True), 1e-6)
        ang = np.degrees(np.arccos(np.clip(np.sum(views[:-1] * views[1:], axis=1), -1.0, 1.0)))
        assert float(dpos.max()) < 0.35, f"preset={preset} teleported dpos={dpos.max():.2f}m/f"
        assert float(ang.max()) < 5.0, f"preset={preset} whipped ang={ang.max():.2f}deg/f"

    # 2) Reversing subject_ids order across consecutive shots must stay on the SAME canonical 180-deg side
    wpos_steady = _two_actor_world_pos(120)
    proj_rev = ProjectState(
        seed=11,
        duration_frames=120,
        cast=[ActorSpec(id="A"), ActorSpec(id="B")],
        camera_rules=CameraRules(enforce_180_axis=True, axis_side=1, avoid_occlusion=False),
        shots=[
            ShotSpec(id="s1", frames=FrameRange(start=0, end=60), preset="dolly_in", subject_ids=["A", "B"], azimuth_deg=20.0),
            ShotSpec(id="s2", frames=FrameRange(start=60, end=120), preset="orbit", subject_ids=["B", "A"], azimuth_deg=20.0),
        ],
    )
    cam_rev, _, _ = solve_camera_tracks(proj_rev, wpos_steady, empty_props, np.zeros((120,), dtype=np.float32))
    assert float(np.min(cam_rev[:60, 2])) > 0.2
    assert float(np.min(cam_rev[60:, 2])) > 0.2, (
        f"Reversed subject_ids flipped camera to -Z side (min z={float(np.min(cam_rev[60:, 2])):.2f})"
    )

    # 3) Static occlusion dodge must NOT create a 6-frame bounce spike
    blocker = PropSpec(id="p1", kind="pillar", size=(1.2, 2.6, 0.6), position=(0.0, 1.3, 2.0), mode="static")
    prop_poses = np.zeros((1, 60, 7), dtype=np.float32)
    prop_poses[0, :, :3] = [0.0, 1.3, 2.0]
    prop_poses[0, :, 6] = 1.0
    proj_occ = ProjectState(
        duration_frames=60,
        stage=StageSpec(props=[blocker]),
        cast=[ActorSpec(id="A"), ActorSpec(id="B")],
        beats=[
            BeatSpec(
                id="b1",
                frames=FrameRange(start=0, end=60),
                mode="paired",
                attacker="A",
                defender="B",
                category="paired_strike",
                contact=ContactSpec(hit_frame=30, bone_a="RightHand", bone_b="LeftForeArm"),
            )
        ],
        camera_rules=CameraRules(enforce_180_axis=True, axis_side=1, avoid_occlusion=True),
        shots=[ShotSpec(id="s_occ", frames=FrameRange(start=0, end=60), preset="static", subject_ids=["A", "B"], distance_m=4.0, height_m=1.1)],
    )
    cam_occ, _, _ = solve_camera_tracks(
        proj_occ, _two_actor_world_pos(60), prop_poses, np.zeros((60,), dtype=np.float32)
    )
    occ_dpos = np.linalg.norm(np.diff(cam_occ[:, 0:3].astype(np.float64), axis=0), axis=1)
    assert float(occ_dpos.max()) < 0.05, f"Static occlusion dodge bounced camera by {occ_dpos.max():.3f}m/f"
