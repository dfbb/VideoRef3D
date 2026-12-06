from __future__ import annotations

import math

import pytest
from pydantic import TypeAdapter, ValidationError


def test_constants_sizes_and_rest_pose() -> None:
    from videoref3d.schema.constants import (
        ACTION_CATEGORIES,
        ACTOR_DEFAULT_COLORS,
        CAMERA_PRESETS,
        DEFAULT_DURATION_FRAMES,
        ERGONOMIC_PROPS,
        FPS,
        VREF22_CANONICAL_HEIGHT_M,
        VREF22_HIP_HEIGHT_M,
        VREF22_INDEX,
        VREF22_JOINTS,
        VREF22_PARENTS,
        VREF22_REST_OFFSETS,
    )

    assert FPS == 24
    assert DEFAULT_DURATION_FRAMES == 240
    assert len(VREF22_JOINTS) == 22
    assert len(set(VREF22_JOINTS)) == 22
    assert VREF22_JOINTS == (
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
    assert len(VREF22_INDEX) == 22
    assert VREF22_INDEX["Hips"] == 0
    assert VREF22_INDEX["RightToeBase"] == 21
    assert len(VREF22_PARENTS) == 22
    assert VREF22_PARENTS[0] == -1
    assert all(0 <= p < i for i, p in enumerate(VREF22_PARENTS) if i > 0)

    assert len(VREF22_REST_OFFSETS) == 22
    assert VREF22_REST_OFFSETS[0] == (0.0, 0.0, 0.0)
    assert 0.90 <= VREF22_HIP_HEIGHT_M <= 1.10
    assert abs(VREF22_CANONICAL_HEIGHT_M - 1.7605) < 0.01

    # Accumulate canonical T-pose world positions and check anatomical sanity.
    world = [(0.0, 0.0, 0.0)] * 22
    world[0] = (0.0, VREF22_HIP_HEIGHT_M, 0.0)
    for i in range(1, 22):
        px, py, pz = world[VREF22_PARENTS[i]]
        ox, oy, oz = VREF22_REST_OFFSETS[i]
        world[i] = (px + ox, py + oy, pz + oz)

    assert 1.55 <= world[VREF22_INDEX["Head"]][1] <= 1.66
    assert 0.04 <= world[VREF22_INDEX["LeftFoot"]][1] <= 0.10
    assert 0.04 <= world[VREF22_INDEX["RightFoot"]][1] <= 0.10
    assert 0.0 <= world[VREF22_INDEX["LeftToeBase"]][1] <= 0.04
    assert 0.0 <= world[VREF22_INDEX["RightToeBase"]][1] <= 0.04
    # T-pose arms extend along +X (left) and -X (right) at shoulder height.
    assert world[VREF22_INDEX["LeftHand"]][0] > 0.65
    assert world[VREF22_INDEX["RightHand"]][0] < -0.65

    assert len(ACTION_CATEGORIES) == 16
    assert len(set(ACTION_CATEGORIES)) == 16
    assert ACTION_CATEGORIES == (
        "idle",
        "locomotion",
        "turn",
        "dodge",
        "combat_punch",
        "combat_kick",
        "combat_block",
        "combat_hit",
        "combat_grapple",
        "combat_fall",
        "getup",
        "acrobatic",
        "prop_interact",
        "gesture",
        "paired_strike",
        "paired_grapple",
    )

    assert len(CAMERA_PRESETS) == 32
    assert len(set(CAMERA_PRESETS)) == 32
    for required_preset in (
        "static",
        "dolly_in",
        "dolly_out",
        "low_angle_dolly_in",
        "truck_follow",
        "tracking_spring",
        "orbit",
        "fast_orbit",
        "crane_up",
        "whip_pan",
        "over_the_shoulder",
        "handheld_shake",
    ):
        assert required_preset in CAMERA_PRESETS

    assert ERGONOMIC_PROPS["crate"] == (1.0, 0.9, 1.0)
    assert {"crate", "table", "bar", "chair", "pillar", "wall", "car"}.issubset(
        ERGONOMIC_PROPS.keys()
    )
    assert len(ACTOR_DEFAULT_COLORS) >= 4
    assert all(c.startswith("#") and len(c) == 7 for c in ACTOR_DEFAULT_COLORS)


def test_invalid_ranges_and_quaternions() -> None:
    """Review Focus #1: degenerate/out-of-bounds frame ranges and bad quaternions fail cleanly."""
    from videoref3d.schema.models import (
        BeatSpec,
        ContactSpec,
        FrameRange,
        ManualPoseOverride,
        ProjectState,
        QuatXYZW,
        ShotDSL,
        ShotSpec,
    )

    # Degenerate and negative FrameRange cases
    with pytest.raises(ValidationError):
        FrameRange(start=50, end=50)
    with pytest.raises(ValidationError):
        FrameRange(start=60, end=40)
    with pytest.raises(ValidationError):
        FrameRange(start=-1, end=10)
    with pytest.raises(ValidationError):
        FrameRange.model_validate([10, 10])
    with pytest.raises(ValidationError):
        FrameRange.model_validate([1.5, 10])
    with pytest.raises(ValidationError):
        FrameRange.model_validate([False, True])

    valid_fr = FrameRange.model_validate([48, 108])
    assert valid_fr.start == 48
    assert valid_fr.end == 108
    assert valid_fr.duration == 60

    # BeatSpec exceeding project.duration_frames
    overflow_beat = BeatSpec(
        id="b_over",
        frames=FrameRange(start=200, end=260),
        mode="single",
        actor_id="A",
        category="idle",
    )
    with pytest.raises(ValidationError):
        ProjectState(duration_frames=240, beats=[overflow_beat])
    with pytest.raises(ValidationError):
        ShotDSL(duration_frames=240, beats=[overflow_beat])

    # ShotSpec exceeding project.duration_frames
    with pytest.raises(ValidationError):
        ProjectState(
            duration_frames=240,
            shots=[ShotSpec(id="s_over", frames=FrameRange(start=180, end=241), preset="static")],
        )

    # Contact hit_frame outside beat [start, end)
    with pytest.raises(ValidationError):
        BeatSpec(
            id="b_bad_hit",
            frames=FrameRange(start=48, end=108),
            mode="paired",
            attacker="A",
            defender="B",
            category="paired_strike",
            contact=ContactSpec(hit_frame=108, bone_a="RightFoot", bone_b="LeftForeArm"),
        )

    # Zero-norm, tiny-norm, and non-finite quaternions rejected
    quat_adapter = TypeAdapter(QuatXYZW)
    for bad_q in (
        (0.0, 0.0, 0.0, 0.0),
        (1e-5, 0.0, 0.0, 0.0),
        (5e-5, 5e-5, 0.0, 0.0),
        (float("nan"), 0.0, 0.0, 1.0),
        (0.0, float("inf"), 0.0, 1.0),
    ):
        with pytest.raises(ValidationError):
            quat_adapter.validate_python(bad_q)

    # Slightly unnormalized valid quaternion normalized to unit length
    normed = quat_adapter.validate_python((0.0, 0.0, 0.0, 1.001))
    assert math.isclose(math.sqrt(sum(c * c for c in normed)), 1.0, abs_tol=1e-9)
    assert math.isclose(normed[3], 1.0, abs_tol=1e-9)

    normed_diag = quat_adapter.validate_python((0.0, 1.0, 0.0, 1.0))
    assert math.isclose(math.sqrt(sum(c * c for c in normed_diag)), 1.0, abs_tol=1e-9)
    assert math.isclose(normed_diag[1], math.sqrt(0.5), abs_tol=1e-9)

    # Invalid override quaternion and non-Hips root_delta_xyz
    with pytest.raises(ValidationError):
        ManualPoseOverride(
            id="ov1", actor_id="A", frame=10, joint="RightHand", quat_xyzw=(0.0, 0.0, 0.0, 0.0)
        )
    with pytest.raises(ValidationError):
        ManualPoseOverride(
            id="ov2", actor_id="A", frame=10, joint="RightHand", root_delta_xyz=(0.1, 0.0, 0.0)
        )
    with pytest.raises(ValidationError):
        ManualPoseOverride(
            id="ov3", actor_id="A", frame=10, joint="NonExistentBone", quat_xyzw=(0.0, 0.0, 0.0, 1.0)
        )


def test_project_state_roundtrip_and_dynamic_props() -> None:
    from videoref3d.schema.models import (
        ActorSpec,
        BeatResolution,
        BeatSpec,
        BezierKeyframe,
        CameraCurve,
        CameraRules,
        ClipCandidate,
        Command,
        ContactSpec,
        DefaultApplied,
        DirtySet,
        FrameRange,
        LockEntry,
        ManualPoseOverride,
        PatchOp,
        ProjectState,
        PropEvent,
        PropSpec,
        QAIssue,
        ShotSpec,
        SpawnSpec,
        StageSpec,
    )

    static_crate = PropSpec(
        id="crate_static",
        label="crate",
        mode="static",
        size=(1.2, 1.0, 1.2),
        position=(-2.0, 0.5, 0.0),
    )
    dynamic_crate = PropSpec(
        id="crate_dyn",
        label="crate",
        mode="dynamic",
        size=(0.8, 0.8, 0.8),
        position=(0.5, 0.4, 0.0),
        prop_events=[
            PropEvent(
                id="ev_attach",
                kind="attach_socket",
                frames=FrameRange(start=10, end=40),
                actor_id="A",
                socket_bone="RightHand",
                local_offset=(0.0, 0.0, 0.35),
            ),
            PropEvent(
                id="ev_impulse",
                kind="impulse",
                frame=66,
                velocity_xyz=(3.5, 1.8, 0.5),
                angular_velocity_xyz=(0.0, 1.2, 4.0),
                restitution=0.3,
                friction=0.65,
            ),
            PropEvent(
                id="ev_kf",
                kind="keyframe",
                frame=150,
                position=(2.5, 0.4, 0.8),
                rotation_xyzw=(0.0, 0.0, 0.0, 1.002),
                interpolation="bezier",
            ),
        ],
    )

    state = ProjectState(
        id="hero_fight_01",
        name="Two-Fighter Crate Clash",
        seed=42,
        source_prompt="两个人在木箱旁近身格斗，飞踢击中箱子飞出",
        stage=StageSpec(props=[static_crate, dynamic_crate]),
        cast=[
            ActorSpec(
                id="A",
                name="Red Fighter",
                color="#D94E4E",
                mannequin_id="kimodo-soma77",
                height_m=1.7605,
                spawn=SpawnSpec(position=(-1.0, 0.0, 0.0), yaw_deg=90.0),
            ),
            ActorSpec(
                id="B",
                name="Blue Fighter",
                color="#3B82C4",
                mannequin_id="ue5-manny",
                height_m=1.805,
                spawn=SpawnSpec(position=(1.0, 0.0, 0.0), yaw_deg=-90.0),
            ),
        ],
        beats=[
            BeatSpec(
                id="b1_rush",
                frames=FrameRange(start=0, end=48),
                mode="single",
                actor_id="A",
                category="locomotion",
                query="sprint forward guard up",
                waypoints_2d=[(-1.0, 0.0), (-0.2, 0.0)],
            ),
            BeatSpec(
                id="b2_clash",
                frames=FrameRange(start=48, end=108),
                mode="paired",
                attacker="A",
                defender="B",
                category="paired_strike",
                query="flying side kick blocked by raised forearm",
                tags=["kick", "block", "high"],
                contact=ContactSpec(
                    hit_frame=66,
                    bone_a="RightFoot",
                    bone_b="LeftForeArm",
                    hitstop_frames=3,
                    impulse_shake=0.35,
                ),
                resolution=BeatResolution(
                    clip_id="pair_flying_kick_atk",
                    partner_clip_id="pair_flying_kick_def",
                    pair_id="pair_01",
                    score=0.92,
                    status="matched",
                    candidates_top5=[
                        ClipCandidate(
                            clip_id="pair_flying_kick_atk",
                            pair_id="pair_01",
                            score=0.92,
                            category="paired_strike",
                            duration_frames=60,
                        )
                    ],
                ),
            ),
        ],
        manual_pose_overrides=[
            ManualPoseOverride(
                id="ov_hand",
                actor_id="A",
                frame=66,
                joint="RightHand",
                mode="replace",
                quat_xyzw=(0.0, 0.0, 0.0, 1.001),
                ease_in_frames=4,
                ease_out_frames=4,
            ),
            ManualPoseOverride(
                id="ov_hips",
                actor_id="B",
                frame=66,
                joint="Hips",
                mode="additive",
                root_delta_xyz=(0.0, 0.05, -0.1),
            ),
        ],
        camera_rules=CameraRules(enforce_180_axis=True, axis_side=1),
        shots=[
            ShotSpec(
                id="s1",
                frames=FrameRange(start=0, end=120),
                preset="low_angle_dolly_in",
                subject_ids=["A", "B"],
            ),
            ShotSpec(
                id="s2",
                frames=FrameRange(start=120, end=240),
                preset="fast_orbit",
                subject_ids=["A", "B"],
                use_curve=True,
            ),
        ],
        camera_curves={
            "s2": CameraCurve(
                shot_id="s2",
                pos_x=[
                    BezierKeyframe(frame=120, value=3.0),
                    BezierKeyframe(frame=239, value=-3.0, in_tangent=(-10.0, 0.5)),
                ],
            )
        },
        locks=[LockEntry(path="beat.b2_clash.clip", reason="approved hero kick")],
        defaults_applied=[
            DefaultApplied(path="stage.prop.crate_dyn.size", value=[0.8, 0.8, 0.8], reason="default")
        ],
    )

    raw_json = state.model_dump_json()
    restored = ProjectState.model_validate_json(raw_json)
    assert restored == state
    assert restored.rev == 0
    assert restored.fps == 24
    assert restored.duration_frames == 240
    kf_q = restored.stage.props[1].prop_events[2].rotation_xyzw
    assert kf_q is not None and math.isclose(kf_q[3], 1.0, abs_tol=1e-9)

    # Check auxiliary models instantiate & validate cleanly
    issue = QAIssue(
        code="FOOT_SKATE",
        severity="warning",
        frame=30,
        actor_id="A",
        value=0.025,
        threshold=0.02,
        auto_fixed=True,
        message="Locked ankle drift",
    )
    assert issue.auto_fixed is True

    cmd = Command(
        cmd_id="c1",
        base_rev=0,
        ops=[PatchOp(op="replace", path="shot.s1.preset", value="orbit")],
        coalesce_key="drag_s1",
    )
    assert cmd.ops[0].path == "shot.s1.preset"

    dirty = DirtySet(camera_only=True, camera_dirty=True)
    assert dirty.camera_only is True


def test_lock_hierarchy_matching() -> None:
    from videoref3d.schema.locks import filter_locked_ops, is_path_locked
    from videoref3d.schema.models import LockEntry, PatchOp

    locks = [
        LockEntry(path="beat.b1"),
        LockEntry(path="beat.b2.clip"),
        LockEntry(path="pose.A.RightHand@50"),
        LockEntry(path="stage.prop.crate_1"),
    ]

    # Exact & hierarchical descendant matches
    assert is_path_locked("beat.b1", locks) is True
    assert is_path_locked("beat.b1.clip", locks) is True
    assert is_path_locked("beat.b1.frames", locks) is True
    assert is_path_locked("beat.b1.contact.hit_frame", locks) is True

    # Prefix collision guard: beat.b1 MUST NOT lock beat.b10 or beat.b1_alt
    assert is_path_locked("beat.b10", locks) is False
    assert is_path_locked("beat.b10.clip", locks) is False
    assert is_path_locked("beat.b1_alt", locks) is False

    # Child lock allows sibling fields
    assert is_path_locked("beat.b2.clip", locks) is True
    assert is_path_locked("beat.b2.frames", locks) is False
    assert is_path_locked("beat.b2", locks) is False

    # Pose frame lock collision guard
    assert is_path_locked("pose.A.RightHand@50", locks) is True
    assert is_path_locked("pose.A.RightHand@50.quat_xyzw", locks) is True
    assert is_path_locked("pose.A.RightHand@500", locks) is False

    ops = [
        PatchOp(op="replace", path="beat.b1.clip", value="other_clip"),
        PatchOp(op="replace", path="beat.b10.clip", value="ok_clip"),
        PatchOp(op="replace", path="beat.b2.clip", value="blocked_clip"),
        PatchOp(op="replace", path="beat.b2.frames", value=[48, 96]),
        PatchOp(op="remove", path="beat.b2"),  # deleting parent of locked child must be skipped
        PatchOp(op="replace", path="stage.prop.crate_1.position", value=[1, 0.5, 0]),
        PatchOp(op="replace", path="shot.s1.preset", value="orbit"),
    ]
    allowed, skipped = filter_locked_ops(ops, locks)
    assert [op.path for op in allowed] == ["beat.b10.clip", "beat.b2.frames", "shot.s1.preset"]
    assert skipped == [
        "beat.b1.clip",
        "beat.b2.clip",
        "beat.b2",
        "stage.prop.crate_1.position",
    ]


def test_json_schema_exports_exact_enums() -> None:
    from typing import get_args

    from videoref3d.schema.constants import ACTION_CATEGORIES, CAMERA_PRESETS
    from videoref3d.schema.models import ActionCategory, CameraPreset, ProjectState, ShotDSL

    assert get_args(ActionCategory) == ACTION_CATEGORIES
    assert get_args(CameraPreset) == CAMERA_PRESETS

    dsl_schema = ShotDSL.model_json_schema()
    proj_schema = ProjectState.model_json_schema()
    assert "properties" in dsl_schema and "beats" in dsl_schema["properties"]
    assert "properties" in proj_schema and "manual_pose_overrides" in proj_schema["properties"]

