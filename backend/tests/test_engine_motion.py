"""Unit & Gate B tests for layout solver, dynamic props, motion compiler, QA, and post-QA overrides."""

from __future__ import annotations

import math

import numpy as np
import pytest

from videoref3d.engine.compiler import build_hitstop_time_map, compile_actor_tracks
from videoref3d.engine.layout import project_from_shot_dsl, resolve_stage_layout
from videoref3d.engine.overrides import apply_manual_pose_overrides
from videoref3d.engine.props import solve_dynamic_props
from videoref3d.engine.qa import run_kinematic_qa
from videoref3d.motions.clip_io import MotionClip, compute_foot_contact
from videoref3d.motions.quat import q_from_axis_angle, q_identity
from videoref3d.motions.retriever import HybridRetriever
from videoref3d.motions.skeleton import forward_kinematics
from videoref3d.motions.starters import build_builtin_combat_primitives, populate_starter_library
from videoref3d.motions.store import ClipPairRecord, MotionStore
from videoref3d.schema.constants import (
    ERGONOMIC_PROPS,
    FPS,
    VREF22_CANONICAL_HEIGHT_M,
    VREF22_HIP_HEIGHT_M,
    VREF22_INDEX,
)
from videoref3d.schema.models import (
    ActorSpec,
    BeatResolution,
    BeatSpec,
    ContactSpec,
    FrameRange,
    LockEntry,
    ManualPoseOverride,
    ProjectState,
    PropEvent,
    PropSpec,
    ShotDSL,
    SpatialRelation,
    SpawnSpec,
    StageSpec,
)


def _make_standing_clip(
    clip_id: str,
    num_frames: int = 48,
    disp_z: float = 0.0,
    hip_y: float = VREF22_HIP_HEIGHT_M,
    motion_type: str | None = None,
    is_loopable: bool = True,
    foot_contact_override: np.ndarray | None = None,
) -> MotionClip:
    root_pos = np.zeros((num_frames, 3), dtype=np.float32)
    root_pos[:, 1] = float(hip_y)
    if num_frames > 1 and abs(disp_z) > 0.0:
        root_pos[:, 2] = np.linspace(0.0, float(disp_z), num_frames, dtype=np.float32)
    local_rot = q_identity((num_frames, 22), dtype=np.float32)
    wpos, _ = forward_kinematics(root_pos, local_rot)
    if foot_contact_override is not None:
        fc = foot_contact_override.astype(np.uint8)
    else:
        fc = compute_foot_contact(wpos, fps=FPS)
    mtype = motion_type or ("root_motion" if abs(disp_z) > 0.1 else "in_place")
    return MotionClip(
        clip_id=clip_id,
        fps=FPS,
        local_rot_xyzw=local_rot,
        root_pos=root_pos,
        foot_contact=fc,
        source_hip_height_m=VREF22_HIP_HEIGHT_M,
        source_height_m=VREF22_CANONICAL_HEIGHT_M,
        metadata={"motion_type": mtype, "is_loopable": is_loopable},
    )


def _make_skating_clip(clip_id: str, num_frames: int = 40, drift_x: float = 0.10) -> MotionClip:
    """Clip with both feet marked grounded while hips slide horizontally by drift_x."""
    root_pos = np.zeros((num_frames, 3), dtype=np.float32)
    root_pos[:, 0] = np.linspace(0.0, drift_x, num_frames, dtype=np.float32)
    root_pos[:, 1] = 0.94  # Slight knee bend headroom for analytical IK
    local_rot = q_identity((num_frames, 22), dtype=np.float32)
    q_hip = q_from_axis_angle(np.array([1.0, 0.0, 0.0]), math.radians(-18.0))
    q_knee = q_from_axis_angle(np.array([1.0, 0.0, 0.0]), math.radians(36.0))
    local_rot[:, VREF22_INDEX["LeftLeg"]] = q_hip
    local_rot[:, VREF22_INDEX["RightLeg"]] = q_hip
    local_rot[:, VREF22_INDEX["LeftShin"]] = q_knee
    local_rot[:, VREF22_INDEX["RightShin"]] = q_knee
    fc = np.ones((num_frames, 2), dtype=np.uint8)
    return MotionClip(
        clip_id=clip_id,
        fps=FPS,
        local_rot_xyzw=local_rot,
        root_pos=root_pos,
        foot_contact=fc,
        metadata={"motion_type": "in_place", "is_loopable": True},
    )


def test_layout_ergonomic_defaults_and_aabb_clearance() -> None:
    """Resolves ergonomic prop sizes, relative spatial relations, >=0.40m clearance, skipping locks."""
    locked_prop = PropSpec(
        id="crate_locked",
        kind="table",
        size=(0.5, 0.5, 0.5),
        position=(0.0, 0.25, 0.0),
        yaw_deg=0.0,
    )
    table_prop = PropSpec(
        id="table_1",
        kind="table",
        position=(0.05, 0.45, 0.05),  # Deliberately overlapping crate_locked
    )
    crate_1 = PropSpec(
        id="crate_1",
        kind="crate",
        size=(1.0, 0.9, 1.0),
        position=(2.5, 0.45, 0.0),
        yaw_deg=0.0,
    )
    actor_a = ActorSpec(
        id="A",
        name="Red",
        spawn=SpawnSpec(
            relation=SpatialRelation(relation="behind", target_id="crate_1"),
            facing_actor_id="B",
        ),
    )
    actor_b = ActorSpec(
        id="B",
        name="Blue",
        spawn=SpawnSpec(
            position=(2.5, 0.0, 2.2),
            relation=SpatialRelation(relation="facing", target_id="A", distance_m=2.0),
        ),
    )
    actor_locked = ActorSpec(
        id="C",
        name="Locked",
        spawn=SpawnSpec(position=(-3.0, 0.0, -3.0), yaw_deg=33.0),
    )
    project = ProjectState(
        stage=StageSpec(props=[locked_prop, table_prop, crate_1]),
        cast=[actor_a, actor_b, actor_locked],
        locks=[
            LockEntry(path="stage.prop.crate_locked", locked_by="user"),
            LockEntry(path="cast.C.spawn", locked_by="user"),
        ],
    )

    resolved, applied = resolve_stage_layout(project)
    assert len(applied) > 0

    props_by_id = {p.id: p for p in resolved.stage.props}
    actors_by_id = {a.id: a for a in resolved.cast}

    # Locked entities strictly untouched
    assert props_by_id["crate_locked"].size == (0.5, 0.5, 0.5)
    assert props_by_id["crate_locked"].position == (0.0, 0.25, 0.0)
    assert actors_by_id["C"].spawn.position == (-3.0, 0.0, -3.0)
    assert actors_by_id["C"].spawn.yaw_deg == 33.0

    # Ergonomic default applied to unlocked table_1
    assert props_by_id["table_1"].size == ERGONOMIC_PROPS["table"]
    assert math.isclose(props_by_id["table_1"].position[1], ERGONOMIC_PROPS["table"][1] / 2.0, abs_tol=1e-4)

    # Prop AABB-vs-AABB clearance >= 0.40 m
    p_lock = props_by_id["crate_locked"]
    p_tab = props_by_id["table_1"]
    gap_x = abs(p_tab.position[0] - p_lock.position[0]) - 0.5 * (p_tab.size[0] + p_lock.size[0])
    gap_z = abs(p_tab.position[2] - p_lock.position[2]) - 0.5 * (p_tab.size[2] + p_lock.size[2])
    assert max(gap_x, gap_z) >= 0.40 - 1e-4

    # Actor A placed behind crate_1 (yaw=0 => -Z) with >= 0.40 m surface clearance
    a_pos = actors_by_id["A"].spawn.position
    c1 = props_by_id["crate_1"]
    assert a_pos[2] < c1.position[2] - 0.5 * c1.size[2] - 0.40 + 1e-4

    # Actor A faces Actor B
    b_pos = actors_by_id["B"].spawn.position
    expected_yaw = math.degrees(math.atan2(b_pos[0] - a_pos[0], b_pos[2] - a_pos[2]))
    yaw_diff = abs((actors_by_id["A"].spawn.yaw_deg - expected_yaw + 180.0) % 360.0 - 180.0)
    assert yaw_diff < 1.0

    # Colocated dual fighters auto-placed ~1.8-2.2 m facing each other
    bare = ProjectState(cast=[ActorSpec(id="A"), ActorSpec(id="B")])
    bare_res, bare_defaults = resolve_stage_layout(bare)
    pa = np.array(bare_res.cast[0].spawn.position)
    pb = np.array(bare_res.cast[1].spawn.position)
    dist_ab = float(np.hypot(pb[0] - pa[0], pb[2] - pa[2]))
    assert 1.8 <= dist_ab <= 2.2
    assert len(bare_defaults) >= 2


def test_project_from_shot_dsl_resolves_beats(tmp_path) -> None:
    """project_from_shot_dsl resolves single & paired beats via HybridRetriever and runs layout."""
    lib_dir = tmp_path / "motion_lib"
    assets_dir = tmp_path / "assets_empty"
    assets_dir.mkdir()
    populate_starter_library(lib_dir, assets_dir)
    store = MotionStore(lib_dir / "index.sqlite")
    retriever = HybridRetriever(store)

    dsl = ShotDSL(
        title="Dual Test",
        duration_frames=120,
        actors=[ActorSpec(id="A"), ActorSpec(id="B")],
        beats=[
            BeatSpec(
                id="b1",
                frames=FrameRange(start=0, end=60),
                mode="single",
                actor_id="A",
                category="idle",
                query="combat guard stance",
            ),
            BeatSpec(
                id="b2",
                frames=FrameRange(start=60, end=120),
                mode="paired",
                attacker="A",
                defender="B",
                category="paired_strike",
                query="jab parry punch",
            ),
        ],
    )
    proj = project_from_shot_dsl(dsl, retriever=retriever, project_id="p_test")
    assert proj.id == "p_test"
    assert proj.name == "Dual Test"
    assert proj.beats[0].resolution is not None
    assert proj.beats[0].resolution.status in ("matched", "placeholder")
    assert len(proj.beats[0].resolution.candidates_top5) >= 1
    assert proj.beats[1].resolution is not None
    assert proj.beats[1].resolution.pair_id is not None
    assert proj.beats[1].resolution.partner_clip_id is not None
    store.close()


def test_hitstop_keeps_exact_beat_duration_240() -> None:
    """build_hitstop_time_map freezes inside beat without shifting global 240-frame duration."""
    tau = build_hitstop_time_map(60, 20, 3)
    assert tau.shape == (60,)
    assert math.isclose(float(tau[0]), 0.0, abs_tol=1e-6)
    assert math.isclose(float(tau[-1]), 59.0, abs_tol=1e-6)
    assert np.all(np.diff(tau) >= -1e-9)
    assert float(tau[22] - tau[20]) <= 0.15

    clip_atk = _make_standing_clip("atk_clip", num_frames=60, disp_z=0.6)
    clip_def = _make_standing_clip("def_clip", num_frames=60, disp_z=-0.3)
    clip_idle = _make_standing_clip("idle_clip", num_frames=60, disp_z=0.0)
    project = ProjectState(
        duration_frames=240,
        cast=[
            ActorSpec(id="A", spawn=SpawnSpec(position=(0.0, 0.0, 0.0), yaw_deg=0.0)),
            ActorSpec(id="B", spawn=SpawnSpec(position=(0.0, 0.0, 1.4), yaw_deg=180.0)),
        ],
        beats=[
            BeatSpec(
                id="b1",
                frames=FrameRange(start=0, end=60),
                mode="single",
                actor_id="A",
                category="idle",
                resolution=BeatResolution(clip_id="idle_clip", status="matched"),
            ),
            BeatSpec(
                id="b2",
                frames=FrameRange(start=60, end=120),
                mode="paired",
                attacker="A",
                defender="B",
                category="paired_strike",
                contact=ContactSpec(
                    hit_frame=80,
                    bone_a="RightHand",
                    bone_b="LeftForeArm",
                    hitstop_frames=3,
                    impulse_shake=0.45,
                ),
                resolution=BeatResolution(
                    clip_id="atk_clip",
                    partner_clip_id="def_clip",
                    pair_id="p1",
                    status="matched",
                ),
            ),
            BeatSpec(
                id="b3",
                frames=FrameRange(start=120, end=240),
                mode="single",
                actor_id="A",
                category="idle",
                resolution=BeatResolution(clip_id="idle_clip", status="matched"),
            ),
        ],
    )
    pair = ClipPairRecord(
        pair_id="p1",
        attacker_clip_id="atk_clip",
        defender_clip_id="def_clip",
        rel_dx=0.0,
        rel_dz=1.4,
        rel_dyaw_deg=180.0,
        hit_frame=20,
    )
    compiled = compile_actor_tracks(
        project,
        clips={"atk_clip": clip_atk, "def_clip": clip_def, "idle_clip": clip_idle},
        pairs={"p1": pair},
    )
    assert compiled.root_pos["A"].shape == (240, 3)
    assert compiled.root_pos["B"].shape == (240, 3)
    assert compiled.delta_rot["A"].shape == (240, 22, 4)
    assert compiled.hit_impulses.shape == (240,)
    assert math.isclose(float(compiled.hit_impulses[80]), 0.45, abs_tol=1e-5)
    assert np.all(np.isfinite(compiled.root_pos["A"]))
    assert np.all(np.isfinite(compiled.world_pos["A"]))


def test_in_place_clip_synthesizes_waypoint_displacement() -> None:
    """in_place clip driven by waypoints_2d reaches target within 0.05 m."""
    clip = _make_standing_clip("walk_ip", num_frames=24, disp_z=0.0, motion_type="in_place", is_loopable=True)
    project = ProjectState(
        duration_frames=72,
        cast=[ActorSpec(id="A", spawn=SpawnSpec(position=(0.0, 0.0, 0.0), yaw_deg=0.0))],
        beats=[
            BeatSpec(
                id="b_walk",
                frames=FrameRange(start=0, end=72),
                mode="single",
                actor_id="A",
                category="locomotion",
                waypoints_2d=[(1.5, 0.0), (1.5, 2.0)],
                resolution=BeatResolution(clip_id="walk_ip", status="matched"),
            )
        ],
    )
    compiled = compile_actor_tracks(project, clips={"walk_ip": clip}, pairs={})
    end_xz = compiled.root_pos["A"][-1, [0, 2]]
    err = float(np.hypot(end_xz[0] - 1.5, end_xz[1] - 2.0))
    assert err < 0.05
    # Verify smooth midpoint progression along polyline (no teleport at frame 0)
    mid_xz = compiled.root_pos["A"][36, [0, 2]]
    assert np.hypot(mid_xz[0], mid_xz[1]) > 0.5


def test_proportional_root_scaling_prevents_skate() -> None:
    """Scaling actor height from 1.76 m to 2.112 m (1.2x) scales root displacement by 1.2x."""
    clip = _make_standing_clip("stride", num_frames=48, disp_z=2.0, motion_type="root_motion")
    clip.source_height_m = 1.76

    def _run(height_m: float) -> float:
        proj = ProjectState(
            duration_frames=48,
            cast=[ActorSpec(id="A", height_m=height_m, spawn=SpawnSpec(position=(0.0, 0.0, 0.0)))],
            beats=[
                BeatSpec(
                    id="b1",
                    frames=FrameRange(start=0, end=48),
                    mode="single",
                    actor_id="A",
                    category="locomotion",
                    resolution=BeatResolution(clip_id="stride", status="matched"),
                )
            ],
        )
        comp = compile_actor_tracks(proj, clips={"stride": clip}, pairs={})
        rp = comp.root_pos["A"]
        return float(np.hypot(rp[-1, 0] - rp[0, 0], rp[-1, 2] - rp[0, 2]))

    d_base = _run(1.76)
    d_tall = _run(2.112)
    assert math.isclose(d_tall / d_base, 1.2, rel_tol=1e-4)

    # Also verify QA foot-locking kills foot skating below 0.02 m
    skate_clip = _make_skating_clip("skate", num_frames=40, drift_x=0.10)
    skate_proj = ProjectState(
        duration_frames=40,
        cast=[ActorSpec(id="A")],
        beats=[
            BeatSpec(
                id="b1",
                frames=FrameRange(start=0, end=40),
                mode="single",
                actor_id="A",
                category="idle",
                resolution=BeatResolution(clip_id="skate", status="matched"),
            )
        ],
    )
    comp_skate = compile_actor_tracks(skate_proj, clips={"skate": skate_clip}, pairs={})
    run_kinematic_qa(skate_proj, comp_skate, np.zeros((0, 40, 7), dtype=np.float32), mutate=True)
    l_foot_xz = comp_skate.world_pos["A"][:, VREF22_INDEX["LeftFoot"], [0, 2]]
    drift = float(np.max(np.linalg.norm(l_foot_xz - l_foot_xz[0], axis=-1)))
    assert drift < 0.02


def test_paired_local_warping_within_threshold() -> None:
    """Gap 0.45 m & 20 deg is smoothly warped in tail <= 24 frames with foot-lock < 0.02 m."""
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
    # Place B shifted by 0.45 m and 20 deg yaw relative to required pair anchor
    b_start_x = pair.rel_dx + 0.27
    b_start_z = pair.rel_dz + 0.36  # hypot(0.27, 0.36) == 0.45 m
    b_start_yaw = pair.rel_dyaw_deg + 20.0

    idle_clip = clips["combat_guard"]
    atk_clip = clips[pair.attacker_clip_id]
    pair_len = atk_clip.num_frames
    total_len = 40 + pair_len

    project = ProjectState(
        duration_frames=total_len,
        cast=[
            ActorSpec(id="A", spawn=SpawnSpec(position=(0.0, 0.0, 0.0), yaw_deg=0.0)),
            ActorSpec(id="B", spawn=SpawnSpec(position=(b_start_x, 0.0, b_start_z), yaw_deg=b_start_yaw)),
        ],
        beats=[
            BeatSpec(
                id="b_a_idle",
                frames=FrameRange(start=0, end=40),
                mode="single",
                actor_id="A",
                category="idle",
                resolution=BeatResolution(clip_id=idle_clip.clip_id, status="matched"),
            ),
            BeatSpec(
                id="b_b_idle",
                frames=FrameRange(start=0, end=40),
                mode="single",
                actor_id="B",
                category="idle",
                resolution=BeatResolution(clip_id=idle_clip.clip_id, status="matched"),
            ),
            BeatSpec(
                id="b_pair",
                frames=FrameRange(start=40, end=total_len),
                mode="paired",
                attacker="A",
                defender="B",
                category="paired_strike",
                contact=ContactSpec(
                    hit_frame=40 + pair.hit_frame,
                    bone_a=pair.bone_a,
                    bone_b=pair.bone_b,
                    hitstop_frames=2,
                    impulse_shake=0.25,
                ),
                resolution=BeatResolution(
                    clip_id=pair.attacker_clip_id,
                    partner_clip_id=pair.defender_clip_id,
                    pair_id=pair.pair_id,
                    status="matched",
                ),
            ),
        ],
    )
    compiled = compile_actor_tracks(project, clips=clips, pairs={pair.pair_id: pair})
    assert not any(iss.code == "PAIR_ANCHOR_GAP" for iss in compiled.issues)

    # First 16 frames (before tail 24 frames [16..40)) should remain unwarped at initial spawn
    b_rp = compiled.root_pos["B"]
    assert math.hypot(float(b_rp[10, 0] - b_start_x), float(b_rp[10, 2] - b_start_z)) < 0.05
    # Frame 39 (end of tail warp) should land close to required anchor
    assert math.hypot(float(b_rp[39, 0] - pair.rel_dx), float(b_rp[39, 2] - pair.rel_dz)) < 0.05

    # Step velocity during warp tail is smooth (no teleport)
    tail_steps = np.linalg.norm(np.diff(b_rp[16:40, [0, 2]], axis=0), axis=-1)
    assert float(np.max(tail_steps)) < 0.06

    # Run auto-QA & verify locked stance foot-skate < 0.02 m
    run_kinematic_qa(project, compiled, np.zeros((0, total_len, 7), dtype=np.float32), mutate=True)
    # Check read-only re-check reports no unfixed foot skate on B's grounded frames
    recheck = run_kinematic_qa(project, compiled, np.zeros((0, total_len, 7), dtype=np.float32), mutate=False)
    unfixed_skate = [i for i in recheck if i.code == "FOOT_SKATE" and i.value >= 0.02]
    assert unfixed_skate == []


def test_paired_gap_warns_without_teleport() -> None:
    """Review Focus #4: gap 2.5 m emits PAIR_ANCHOR_GAP warning, zero NaNs, no teleport."""
    idle = _make_standing_clip("idle", num_frames=40, disp_z=0.0)
    atk = _make_standing_clip("atk", num_frames=40, disp_z=0.2)
    dfn = _make_standing_clip("dfn", num_frames=40, disp_z=0.0)
    pair = ClipPairRecord(
        pair_id="p_far",
        attacker_clip_id="atk",
        defender_clip_id="dfn",
        rel_dx=0.0,
        rel_dz=1.2,
        rel_dyaw_deg=180.0,
        hit_frame=15,
    )
    project = ProjectState(
        duration_frames=80,
        cast=[
            ActorSpec(id="A", spawn=SpawnSpec(position=(0.0, 0.0, 0.0), yaw_deg=0.0)),
            ActorSpec(id="B", spawn=SpawnSpec(position=(0.0, 0.0, 3.7), yaw_deg=180.0)),  # 2.5 m gap!
        ],
        beats=[
            BeatSpec(
                id="b0_a",
                frames=FrameRange(start=0, end=40),
                mode="single",
                actor_id="A",
                category="idle",
                resolution=BeatResolution(clip_id="idle", status="matched"),
            ),
            BeatSpec(
                id="b0_b",
                frames=FrameRange(start=0, end=40),
                mode="single",
                actor_id="B",
                category="idle",
                resolution=BeatResolution(clip_id="idle", status="matched"),
            ),
            BeatSpec(
                id="b1_pair",
                frames=FrameRange(start=40, end=80),
                mode="paired",
                attacker="A",
                defender="B",
                category="paired_strike",
                blend_in_frames=6,
                resolution=BeatResolution(
                    clip_id="atk",
                    partner_clip_id="dfn",
                    pair_id="p_far",
                    status="matched",
                ),
            ),
        ],
    )
    compiled = compile_actor_tracks(project, clips={"idle": idle, "atk": atk, "dfn": dfn}, pairs={"p_far": pair})
    gap_issues = [i for i in compiled.issues if i.code == "PAIR_ANCHOR_GAP"]
    assert len(gap_issues) == 1
    assert gap_issues[0].severity == "warning"
    assert gap_issues[0].value == pytest.approx(2.5, abs=0.05)

    for aid in ("A", "B"):
        assert np.all(np.isfinite(compiled.root_pos[aid]))
        assert np.all(np.isfinite(compiled.delta_rot[aid]))
        steps = np.linalg.norm(np.diff(compiled.root_pos[aid][:, [0, 2]], axis=0), axis=-1)
        # No single-frame teleport anywhere!
        assert float(np.max(steps)) < 0.15


def test_dynamic_prop_attach_impulse_and_keyframe() -> None:
    """Verifies attach_socket tracking, ballistic impulse arc + settle, and keyframe interpolation."""
    num_frames = 96
    # Actor A moves RightHand linearly along +X
    wpos_a = np.zeros((num_frames, 22, 3), dtype=np.float32)
    rhand = VREF22_INDEX["RightHand"]
    wpos_a[:, rhand, 0] = np.linspace(0.0, 2.0, num_frames, dtype=np.float32)
    wpos_a[:, rhand, 1] = 1.2
    wpos_a[:, rhand, 2] = 0.5
    wrot_a = q_identity((num_frames, 22), dtype=np.float32)

    p_attach = PropSpec(
        id="box_carry",
        size=(0.4, 0.4, 0.4),
        position=(0.0, 0.2, 0.0),
        mode="dynamic",
        prop_events=[
            PropEvent(
                id="ev_grab",
                kind="attach_socket",
                frames=FrameRange(start=10, end=40),
                actor_id="A",
                socket_bone="RightHand",
                local_offset=(0.0, 0.1, 0.0),
            )
        ],
    )
    p_impulse = PropSpec(
        id="box_kick",
        size=(0.8, 0.6, 0.8),
        position=(0.0, 0.3, 0.0),
        mode="dynamic",
        prop_events=[
            PropEvent(
                id="ev_kick",
                kind="impulse",
                frame=10,
                velocity_xyz=(3.5, 4.0, 0.0),
                angular_velocity_xyz=(0.0, 0.0, -3.0),
                restitution=0.25,
                friction=0.85,
            )
        ],
    )
    q_rot90 = tuple(float(v) for v in q_from_axis_angle(np.array([0.0, 1.0, 0.0]), math.pi / 2.0))
    p_key = PropSpec(
        id="box_kf",
        size=(0.5, 0.5, 0.5),
        position=(0.0, 0.25, 0.0),
        mode="dynamic",
        prop_events=[
            PropEvent(
                id="kf0",
                kind="keyframe",
                frame=0,
                position=(0.0, 0.25, 0.0),
                rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                interpolation="bezier",
            ),
            PropEvent(
                id="kf1",
                kind="keyframe",
                frame=40,
                position=(4.0, 1.25, 2.0),
                rotation_xyzw=q_rot90,
                interpolation="bezier",
            ),
        ],
    )

    poses = solve_dynamic_props(
        [p_attach, p_impulse, p_key],
        {"A": wpos_a},
        {"A": wrot_a},
        num_frames=num_frames,
    )
    assert poses.shape == (3, num_frames, 7)
    assert poses.dtype == np.float32
    assert np.all(np.isfinite(poses))

    # attach_socket strictly tracks RightHand + (0, 0.1, 0) on [10, 40)
    expected_attach = wpos_a[10:40, rhand] + np.array([0.0, 0.1, 0.0], dtype=np.float32)
    assert np.allclose(poses[0, 10:40, :3], expected_attach, atol=1e-4)
    # After release at frame 40, gravity brings it down to rest y == size.y/2 = 0.2
    assert float(poses[0, -1, 1]) == pytest.approx(0.2, abs=1e-3)
    assert float(np.min(poses[0, :, 1])) >= 0.2 - 1e-4

    # impulse launches along arc (peak > 0.8 m), zero floor penetration, settles at y == 0.3
    imp_y = poses[1, :, 1]
    assert float(np.max(imp_y)) > 0.8
    assert float(np.min(imp_y)) >= 0.3 - 1e-4
    assert float(imp_y[-1]) == pytest.approx(0.3, abs=1e-3)
    assert float(poses[1, -1, 0]) > 1.5

    # keyframe interpolates smoothly between endpoints and SLERPs rotation
    assert np.allclose(poses[2, 0, :3], [0.0, 0.25, 0.0], atol=1e-4)
    assert np.allclose(poses[2, 40, :3], [4.0, 1.25, 2.0], atol=1e-4)
    assert np.allclose(poses[2, 20, :3], [2.0, 0.75, 1.0], atol=1e-2)
    q_norms = np.linalg.norm(poses[:, :, 3:7], axis=-1)
    assert np.allclose(q_norms, 1.0, atol=1e-4)


def test_standing_on_crate_not_pushed_off() -> None:
    """Review Focus #4: standing on crate lifted vertically to y=1.0, NOT pushed off XZ; side IS pushed out."""
    num_frames = 30
    crate = PropSpec(
        id="crate_tall",
        size=(1.2, 1.0, 1.2),
        position=(0.0, 0.5, 0.0),
        mode="static",
        walkable_top=True,
    )
    # T-pose LeftFoot is ~0.0619 m when root_y = 1.0; so root_y = 1.0 + (0.96 - 0.0619) puts foot_y = 0.96 m
    clip_top = _make_standing_clip("stand_top", num_frames=num_frames, hip_y=1.0 - 0.061886 + 0.96)
    clip_side = _make_standing_clip("stand_side", num_frames=num_frames, hip_y=VREF22_HIP_HEIGHT_M)

    project = ProjectState(
        duration_frames=num_frames,
        stage=StageSpec(props=[crate]),
        cast=[
            ActorSpec(id="TOP", spawn=SpawnSpec(position=(0.0, 0.0, 0.0), yaw_deg=0.0)),
            ActorSpec(id="SIDE", spawn=SpawnSpec(position=(0.64, 0.0, 0.0), yaw_deg=-90.0)),  # Inside +X face (0.60)
        ],
        beats=[
            BeatSpec(
                id="b_top",
                frames=FrameRange(start=0, end=num_frames),
                mode="single",
                actor_id="TOP",
                category="idle",
                resolution=BeatResolution(clip_id="stand_top", status="matched"),
            ),
            BeatSpec(
                id="b_side",
                frames=FrameRange(start=0, end=num_frames),
                mode="single",
                actor_id="SIDE",
                category="idle",
                resolution=BeatResolution(clip_id="stand_side", status="matched"),
            ),
        ],
    )
    compiled = compile_actor_tracks(project, clips={"stand_top": clip_top, "stand_side": clip_side}, pairs={})
    prop_poses = solve_dynamic_props(project.stage.props, compiled.world_pos, compiled.world_rot, num_frames)
    run_kinematic_qa(project, compiled, prop_poses, mutate=True)

    # TOP actor remains centered inside crate XZ footprint (NOT pushed off!) and feet lifted to y >= 1.0 m
    top_rp = compiled.root_pos["TOP"]
    assert float(np.max(np.abs(top_rp[:, 0]))) < 0.05
    assert float(np.max(np.abs(top_rp[:, 2]))) < 0.05
    lfoot_y = compiled.world_pos["TOP"][:, VREF22_INDEX["LeftFoot"], 1]
    rfoot_y = compiled.world_pos["TOP"][:, VREF22_INDEX["RightFoot"], 1]
    assert float(np.min(lfoot_y)) >= 1.0 - 0.01
    assert float(np.min(rfoot_y)) >= 1.0 - 0.01
    assert float(np.max(lfoot_y)) <= 1.08

    # SIDE actor pushed outward horizontally beyond crate +X face (0.60 m) with penetration < 0.03 m
    side_rp = compiled.root_pos["SIDE"]
    assert float(np.min(side_rp[:, 0])) > 0.72
    recheck = run_kinematic_qa(project, compiled, prop_poses, mutate=False)
    side_col = [i for i in recheck if i.actor_id == "SIDE" and i.code == "COLLISION_PENETRATION"]
    assert side_col == []


def test_manual_pose_override_applied_after_auto_qa() -> None:
    """Manual override runs strictly AFTER auto-QA; exact quat preserved while read-only re-check warns."""
    num_frames = 120
    clip = _make_standing_clip("idle", num_frames=num_frames)
    crate = PropSpec(
        id="wall_crate",
        size=(0.8, 2.0, 0.8),
        position=(-0.80, 1.0, 0.0),
        mode="static",
        walkable_top=False,
    )
    # Deliberate manual arm rotation + hip drop into floor at frame 100
    q_manual = tuple(float(v) for v in q_from_axis_angle(np.array([0.0, 0.0, 1.0]), math.radians(55.0)))
    overrides = [
        ManualPoseOverride(
            id="ov_arm",
            actor_id="A",
            frame=100,
            joint="RightArm",
            mode="replace",
            quat_xyzw=q_manual,
            ease_in_frames=4,
            ease_out_frames=4,
        ),
        ManualPoseOverride(
            id="ov_hip_sink",
            actor_id="A",
            frame=100,
            joint="Hips",
            mode="additive",
            root_delta_xyz=(0.0, -0.25, 0.0),
            ease_in_frames=4,
            ease_out_frames=4,
        ),
    ]
    project = ProjectState(
        duration_frames=num_frames,
        stage=StageSpec(props=[crate]),
        cast=[ActorSpec(id="A", spawn=SpawnSpec(position=(0.2, 0.0, 0.0)))],
        beats=[
            BeatSpec(
                id="b1",
                frames=FrameRange(start=0, end=num_frames),
                mode="single",
                actor_id="A",
                category="idle",
                resolution=BeatResolution(clip_id="idle", status="matched"),
            )
        ],
        manual_pose_overrides=overrides,
    )
    compiled = compile_actor_tracks(project, clips={"idle": clip}, pairs={})
    prop_poses = solve_dynamic_props(project.stage.props, compiled.world_pos, compiled.world_rot, num_frames)

    # Step 3: Auto-QA (mutating)
    run_kinematic_qa(project, compiled, prop_poses, mutate=True)
    hip_y_before = float(compiled.root_pos["A"][100, 1])

    # Step 4: Post-QA manual overrides
    apply_manual_pose_overrides(compiled, project.manual_pose_overrides, num_frames)
    q_after = compiled.delta_rot["A"][100, VREF22_INDEX["RightArm"]]
    dot = abs(float(np.dot(q_after, np.asarray(q_manual, dtype=np.float32))))
    assert dot > 0.9999
    assert float(compiled.root_pos["A"][100, 1]) == pytest.approx(hip_y_before - 0.25, abs=1e-4)

    # Outside ease window [96..104], frame 90 stays untouched
    q_far = compiled.delta_rot["A"][90, VREF22_INDEX["RightArm"]]
    assert abs(float(np.dot(q_far, np.array([0.0, 0.0, 0.0, 1.0])))) > 0.9999

    # Step 5: Read-only QA re-check detects issue WITHOUT mutating manual override!
    final_issues = run_kinematic_qa(project, compiled, prop_poses, mutate=False)
    assert any(i.code == "GROUND_PENETRATION" and i.frame == 100 and not i.auto_fixed for i in final_issues)
    q_after_recheck = compiled.delta_rot["A"][100, VREF22_INDEX["RightArm"]]
    assert abs(float(np.dot(q_after_recheck, np.asarray(q_manual, dtype=np.float32)))) > 0.9999
    assert float(compiled.root_pos["A"][100, 1]) == pytest.approx(hip_y_before - 0.25, abs=1e-4)


def test_actor_collision_impulse_skip_airborne_and_ik_lengths() -> None:
    """Verifies actor-actor push-out, impulse ±2 frame skip, airborne warning, and IK limb-length preservation."""
    n = 30
    idle = _make_standing_clip("idle", num_frames=n)
    air_fc = np.zeros((n, 2), dtype=np.uint8)
    floating = _make_standing_clip("float", num_frames=n, hip_y=1.6, foot_contact_override=air_fc)

    # Actor-actor overlap pushed apart to penetration < 0.03 m
    proj_aa = ProjectState(
        duration_frames=n,
        cast=[
            ActorSpec(id="A", spawn=SpawnSpec(position=(0.0, 0.0, 0.0), yaw_deg=0.0)),
            ActorSpec(id="B", spawn=SpawnSpec(position=(0.0, 0.0, 0.10), yaw_deg=180.0)),
        ],
        beats=[
            BeatSpec(
                id="ba",
                frames=FrameRange(start=0, end=n),
                mode="single",
                actor_id="A",
                resolution=BeatResolution(clip_id="idle", status="matched"),
            ),
            BeatSpec(
                id="bb",
                frames=FrameRange(start=0, end=n),
                mode="single",
                actor_id="B",
                resolution=BeatResolution(clip_id="idle", status="matched"),
            ),
        ],
    )
    comp_aa = compile_actor_tracks(proj_aa, {"idle": idle}, {})
    run_kinematic_qa(proj_aa, comp_aa, np.zeros((0, n, 7), dtype=np.float32), mutate=True)
    recheck_aa = run_kinematic_qa(proj_aa, comp_aa, np.zeros((0, n, 7), dtype=np.float32), mutate=False)
    assert not any(i.code == "COLLISION_PENETRATION" for i in recheck_aa)

    # Dynamic crate on impulse frame ±2 does NOT push striker backward
    kicked_crate = PropSpec(
        id="kicked",
        size=(0.8, 0.8, 0.8),
        position=(0.0, 0.4, 0.44),
        mode="dynamic",
        prop_events=[PropEvent(id="imp", kind="impulse", frame=10, velocity_xyz=(0.0, 1.0, 4.0))],
    )
    proj_imp = ProjectState(
        duration_frames=n,
        stage=StageSpec(props=[kicked_crate]),
        cast=[ActorSpec(id="A", spawn=SpawnSpec(position=(0.0, 0.0, 0.0)))],
        beats=[
            BeatSpec(
                id="b1",
                frames=FrameRange(start=0, end=n),
                mode="single",
                actor_id="A",
                resolution=BeatResolution(clip_id="idle", status="matched"),
            )
        ],
    )
    comp_imp = compile_actor_tracks(proj_imp, {"idle": idle}, {})
    p_poses = np.zeros((1, n, 7), dtype=np.float32)
    p_poses[0, :, :3] = [0.0, 0.4, 0.44]
    p_poses[0, :, 6] = 1.0
    # Only frames 8..12 are inside impulse ±2; put crate far away outside 8..12
    p_poses[0, :8, 2] = 5.0
    p_poses[0, 13:, 2] = 5.0
    run_kinematic_qa(proj_imp, comp_imp, p_poses, mutate=True)
    assert float(np.max(np.abs(comp_imp.root_pos["A"][:, 2]))) < 1e-4

    # Unexpected airborne balance warning (>= 6 consecutive frames without jump/kick/fall tag)
    proj_air = ProjectState(
        duration_frames=n,
        cast=[ActorSpec(id="A")],
        beats=[
            BeatSpec(
                id="b_air",
                frames=FrameRange(start=0, end=n),
                mode="single",
                actor_id="A",
                category="idle",
                resolution=BeatResolution(clip_id="float", status="matched"),
            )
        ],
    )
    comp_air = compile_actor_tracks(proj_air, {"float": floating}, {})
    air_issues = run_kinematic_qa(proj_air, comp_air, np.zeros((0, n, 7), dtype=np.float32), mutate=False)
    assert any(i.code == "AIRBORNE_UNEXPECTED" and i.severity == "warning" for i in air_issues)

    # All 5 built-in starter paired combat primitives achieve Gate B contact [0.02, 0.15] m & bone lengths intact
    clips_list, pairs_list = build_builtin_combat_primitives()
    clips_map = {c.clip_id: c for c in clips_list}
    for rp in pairs_list:
        pair = ClipPairRecord(
            pair_id=rp["pair_id"],
            attacker_clip_id=rp["attacker_clip_id"],
            defender_clip_id=rp["defender_clip_id"],
            rel_dx=rp["rel_dx"],
            rel_dz=rp["rel_dz"],
            rel_dyaw_deg=rp["rel_dyaw_deg"],
            hit_frame=rp["hit_frame"],
            bone_a=rp["bone_a"],
            bone_b=rp["bone_b"],
        )
        t_len = clips_map[pair.attacker_clip_id].num_frames
        proj_p = ProjectState(
            duration_frames=t_len,
            cast=[
                ActorSpec(id="A", spawn=SpawnSpec(position=(0.0, 0.0, 0.0), yaw_deg=0.0)),
                ActorSpec(
                    id="B",
                    spawn=SpawnSpec(position=(pair.rel_dx, 0.0, pair.rel_dz), yaw_deg=pair.rel_dyaw_deg),
                ),
            ],
            beats=[
                BeatSpec(
                    id="bp",
                    frames=FrameRange(start=0, end=t_len),
                    mode="paired",
                    attacker="A",
                    defender="B",
                    category="paired_strike",
                    contact=ContactSpec(
                        hit_frame=pair.hit_frame,
                        bone_a=pair.bone_a,
                        bone_b=pair.bone_b,
                        hitstop_frames=2,
                    ),
                    resolution=BeatResolution(
                        clip_id=pair.attacker_clip_id,
                        partner_clip_id=pair.defender_clip_id,
                        pair_id=pair.pair_id,
                        status="matched",
                    ),
                )
            ],
        )
        comp_p = compile_actor_tracks(proj_p, clips_map, {pair.pair_id: pair})
        r_arm_len_before = float(
            np.linalg.norm(
                comp_p.world_pos["A"][0, VREF22_INDEX["RightForeArm"]]
                - comp_p.world_pos["A"][0, VREF22_INDEX["RightArm"]]
            )
        )
        run_kinematic_qa(proj_p, comp_p, np.zeros((0, t_len, 7), dtype=np.float32), mutate=True)
        r_arm_len_after = float(
            np.linalg.norm(
                comp_p.world_pos["A"][pair.hit_frame, VREF22_INDEX["RightForeArm"]]
                - comp_p.world_pos["A"][pair.hit_frame, VREF22_INDEX["RightArm"]]
            )
        )
        assert r_arm_len_after == pytest.approx(r_arm_len_before, abs=1e-4)
        pa = comp_p.world_pos["A"][pair.hit_frame, VREF22_INDEX[pair.bone_a]]
        pb = comp_p.world_pos["B"][pair.hit_frame, VREF22_INDEX[pair.bone_b]]
        dist = float(np.linalg.norm(pa - pb))
        assert 0.02 <= dist <= 0.15, f"{pair.pair_id}: dist={dist}"
        recheck_p = run_kinematic_qa(proj_p, comp_p, np.zeros((0, t_len, 7), dtype=np.float32), mutate=False)
        assert not any(i.code in ("GROUND_PENETRATION", "FOOT_SKATE") for i in recheck_p), (
            f"{pair.pair_id}: {recheck_p}"
        )


def test_bollo_quintic_inertialize_zero_overshoot_and_c1_continuity() -> None:
    """Bollo quintic inertialization never overshoots, preserves C1 continuity, and handles edge cases."""
    from videoref3d.engine.inertialize import (
        inertialize_quat_track,
        inertialize_scalar_offset,
        inertialize_vec3_track,
        quat_to_axis_angle,
    )
    from videoref3d.motions.quat import q_angle_deg

    rng = np.random.default_rng(20261207)
    duration = 0.25
    t_grid = np.linspace(0.0, duration + 0.1, 200, dtype=np.float64)

    # 50 random (x0, v0) pairs: 25 opposing (x0 * v0 < 0) + 25 same-sign (x0 * v0 > 0)
    pairs: list[tuple[float, float]] = []
    for i in range(50):
        x0 = float(rng.uniform(0.05, 2.5)) * (1.0 if (i % 2 == 0) else -1.0)
        mag_v = float(rng.uniform(0.2, 40.0))
        if i < 25:
            # Opposing initial velocity (heading toward 0)
            v0 = -math.copysign(mag_v, x0)
        else:
            # Same-sign initial velocity (heading away from 0 -> clamped to 0)
            v0 = math.copysign(mag_v, x0)
        pairs.append((x0, v0))

    for x0, v0 in pairs:
        vals = inertialize_scalar_offset(np.array(x0), np.array(v0), duration, t_grid)
        assert vals.shape == t_grid.shape
        assert np.all(np.isfinite(vals))
        # Starts at exact x0
        assert float(vals[0]) == pytest.approx(x0, abs=1e-9)
        # Decays to exact 0 for t >= duration
        assert np.allclose(vals[t_grid >= duration], 0.0, atol=1e-9)
        # Never crosses 0 (zero overshoot)
        signed = vals * math.copysign(1.0, x0)
        assert float(np.min(signed)) >= -1e-9

        # C1 continuity at t=0 for opposing velocity (when not clamped)
        if x0 * v0 < 0.0:
            eps = 1e-6
            t_eps = np.array([0.0, eps], dtype=np.float64)
            y_eps = inertialize_scalar_offset(np.array(x0), np.array(v0), duration, t_eps)
            slope = float((y_eps[1] - y_eps[0]) / eps)
            assert slope == pytest.approx(v0, rel=1e-2, abs=1e-2)

    # Guard edge cases: x0 == 0, duration_sec == 0, arbitrary trailing shape (3,) with K == 3
    zero_vals = inertialize_scalar_offset(np.zeros(3), np.array([1.0, -2.0, 0.0]), duration, t_grid)
    assert zero_vals.shape == (t_grid.shape[0], 3)
    assert np.all(zero_vals == 0.0)
    assert np.all(np.isfinite(zero_vals))

    zero_dur = inertialize_scalar_offset(np.array([1.0, -0.5, 0.2]), np.zeros(3), 0.0, np.array([0.0, 0.04, 0.08]))
    assert zero_dur.shape == (3, 3)
    assert np.all(zero_dur == 0.0)
    assert np.all(np.isfinite(zero_dur))

    # quat_to_axis_angle: shortest-arc w >= 0, unit axis, safe at angle ~ 0 and pi
    q_edge = np.stack(
        [
            np.array([0.0, 0.0, 0.0, 1.0]),
            np.array([0.0, 0.0, 0.0, -1.0]),
            q_from_axis_angle(np.array([0.0, 1.0, 0.0]), 1e-10),
            -q_from_axis_angle(np.array([0.0, 1.0, 0.0]), math.radians(60.0)),
            q_from_axis_angle(np.array([1.0, 0.0, 0.0]), math.pi),
        ],
        axis=0,
    )
    axes, angles = quat_to_axis_angle(q_edge)
    assert axes.shape == (5, 3)
    assert angles.shape == (5,)
    assert np.all(np.isfinite(axes))
    assert np.all(np.isfinite(angles))
    assert np.allclose(np.linalg.norm(axes, axis=-1), 1.0, atol=1e-6)
    assert np.all((angles >= 0.0) & (angles <= math.pi + 1e-6))
    assert float(angles[0]) == pytest.approx(0.0, abs=1e-9)
    assert float(angles[3]) == pytest.approx(math.radians(60.0), abs=1e-6)
    assert float(angles[4]) == pytest.approx(math.pi, abs=1e-6)

    # inertialize_quat_track continuity, prev_q0=None, blend_frames=0
    n_src = 20
    src_q = q_identity((n_src, 22), dtype=np.float64)
    prev_q1 = q_identity((22,), dtype=np.float64)
    prev_q0 = q_identity((22,), dtype=np.float64)
    prev_q1[0] = q_from_axis_angle(np.array([0.0, 1.0, 0.0]), math.radians(50.0))
    prev_q0[0] = q_from_axis_angle(np.array([0.0, 1.0, 0.0]), math.radians(58.0))

    blended = inertialize_quat_track(prev_q1, prev_q0, src_q, blend_frames=6, fps=24.0)
    assert blended.shape == src_q.shape
    assert np.all(np.isfinite(blended))
    # Entry frame smoothly continues from prev_q1 (much closer to prev_q1 than a hard snap to src_q[0])
    ang_entry = float(q_angle_deg(blended[0, 0], prev_q1[0]))
    assert ang_entry < 12.0
    # After blend_frames, matches src_q
    assert float(q_angle_deg(blended[6, 0], src_q[6, 0])) < 1e-5

    # prev_q0=None (start == 1)
    blended_no_vel = inertialize_quat_track(prev_q1, None, src_q, blend_frames=6, fps=24.0)
    assert np.all(np.isfinite(blended_no_vel))
    assert float(q_angle_deg(blended_no_vel[0, 0], prev_q1[0])) < 10.0

    # blend_frames=0 -> exact src_q
    blended_zero = inertialize_quat_track(prev_q1, prev_q0, src_q, blend_frames=0, fps=24.0)
    assert np.allclose(blended_zero, src_q, atol=1e-6)

    # Single-joint (N, 4) shape, opposite-hemisphere src, and 1-frame src_track
    blended_single = inertialize_quat_track(prev_q1[0], prev_q0[0], -src_q[:, 0], blend_frames=6, fps=24.0)
    assert blended_single.shape == (n_src, 4)
    assert np.all(np.isfinite(blended_single))
    assert float(np.dot(prev_q1[0], blended_single[0])) >= 0.0
    blended_1f = inertialize_quat_track(prev_q1, prev_q0, src_q[:1], blend_frames=6, fps=24.0)
    assert blended_1f.shape == (1, 22, 4)
    assert np.all(np.isfinite(blended_1f))

    # inertialize_vec3_track with prev_p0=None, blend_frames=0, and 1-frame src_track
    src_p = np.zeros((10, 3), dtype=np.float64)
    prev_p1 = np.array([1.0, 0.9, -0.5], dtype=np.float64)
    p_no_vel = inertialize_vec3_track(prev_p1, None, src_p, blend_frames=4, fps=24.0)
    assert np.all(np.isfinite(p_no_vel))
    assert float(np.linalg.norm(p_no_vel[0] - prev_p1)) < 0.25
    assert np.allclose(p_no_vel[4:], 0.0, atol=1e-9)
    p_zero = inertialize_vec3_track(prev_p1, prev_p1, src_p, blend_frames=0, fps=24.0)
    assert np.allclose(p_zero, src_p, atol=1e-9)
    p_1f = inertialize_vec3_track(prev_p1, prev_p1, src_p[:1], blend_frames=4, fps=24.0)
    assert p_1f.shape == (1, 3)
    assert np.all(np.isfinite(p_1f))

    # Compiler edge cases (Review Focus #4): start==0, 1-frame prior beat (start==1), blend_in_frames==0
    clip_a = _make_standing_clip("clip_a", num_frames=16, disp_z=0.3)
    clip_a.finger_rot_xyzw = q_identity((16, 30), dtype=np.float32)
    clip_b = _make_standing_clip("clip_b", num_frames=16, disp_z=0.4)
    clip_b.finger_rot_xyzw = q_identity((16, 30), dtype=np.float32)
    proj_edge = ProjectState(
        duration_frames=20,
        cast=[ActorSpec(id="A")],
        beats=[
            BeatSpec(
                id="b0",
                frames=FrameRange(start=0, end=1),
                mode="single",
                actor_id="A",
                category="idle",
                blend_in_frames=6,
                resolution=BeatResolution(clip_id="clip_a", status="matched"),
            ),
            BeatSpec(
                id="b1",
                frames=FrameRange(start=1, end=12),
                mode="single",
                actor_id="A",
                category="locomotion",
                blend_in_frames=6,
                resolution=BeatResolution(clip_id="clip_b", status="matched"),
            ),
            BeatSpec(
                id="b2",
                frames=FrameRange(start=12, end=20),
                mode="single",
                actor_id="A",
                category="idle",
                blend_in_frames=0,
                resolution=BeatResolution(clip_id="clip_a", status="matched"),
            ),
        ],
    )
    comp_edge = compile_actor_tracks(proj_edge, clips={"clip_a": clip_a, "clip_b": clip_b}, pairs={})
    assert np.all(np.isfinite(comp_edge.root_pos["A"]))
    assert np.all(np.isfinite(comp_edge.delta_rot["A"]))
    assert comp_edge.finger_rot is not None
    assert np.all(np.isfinite(comp_edge.finger_rot["A"]))


def test_enforce_quat_hemisphere_eliminates_sign_flips() -> None:
    """Negated quaternion spans are flipped back to hemisphere continuity with identical rotation matrices."""
    from videoref3d.engine.inertialize import enforce_quat_hemisphere
    from videoref3d.motions.quat import q_to_matrix

    t_len, n_joints = 40, 22
    angles = np.linspace(0.0, math.radians(120.0), t_len, dtype=np.float64)
    quats = q_identity((t_len, n_joints), dtype=np.float32)
    for j in range(n_joints):
        axis = np.array([math.sin(j + 1.0), math.cos(j + 1.0), 0.5], dtype=np.float64)
        axis /= float(np.linalg.norm(axis))
        quats[:, j] = q_from_axis_angle(
            np.broadcast_to(axis, (t_len, 3)),
            angles * (0.2 + 0.03 * j),
        ).astype(np.float32)

    corrupted = quats.copy()
    corrupted[10:20] = -corrupted[10:20]

    fixed, flips = enforce_quat_hemisphere(corrupted)
    assert flips > 0
    assert fixed.shape == corrupted.shape
    dots = np.sum(fixed[:-1].astype(np.float64) * fixed[1:].astype(np.float64), axis=-1)
    assert float(np.min(dots)) >= 0.0

    mats_orig = q_to_matrix(corrupted.astype(np.float64))
    mats_fixed = q_to_matrix(fixed.astype(np.float64))
    assert np.allclose(mats_fixed, mats_orig, atol=1e-6)

    # Idempotent on already-continuous track
    fixed2, flips2 = enforce_quat_hemisphere(fixed)
    assert flips2 == 0
    assert np.allclose(fixed2, fixed, atol=1e-7)


def test_qa_jerk_spike_detects_glitch_and_exempts_hitstop() -> None:
    """QA enforces hemisphere continuity, flags 0.45 m hand teleport glitch, and exempts hitstop & manual overrides."""
    clips_list, pairs_list = build_builtin_combat_primitives()
    clips_map = {c.clip_id: c for c in clips_list}
    # Use pair_cross_vs_stagger (whose hitstop=3 naturally has sharp deceleration on hitstop frames)
    raw_pair = next(p for p in pairs_list if p["pair_id"] == "pair_cross_vs_stagger")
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
    guard_len = 24
    pair_len = clips_map[pair.attacker_clip_id].num_frames
    total_len = guard_len + pair_len
    hit_abs = guard_len + pair.hit_frame

    project = ProjectState(
        duration_frames=total_len,
        cast=[
            ActorSpec(id="A", spawn=SpawnSpec(position=(0.0, 0.0, 0.0), yaw_deg=0.0)),
            ActorSpec(
                id="B",
                spawn=SpawnSpec(position=(pair.rel_dx, 0.0, pair.rel_dz), yaw_deg=pair.rel_dyaw_deg),
            ),
        ],
        beats=[
            BeatSpec(
                id="b_a_guard",
                frames=FrameRange(start=0, end=guard_len),
                mode="single",
                actor_id="A",
                category="idle",
                resolution=BeatResolution(clip_id="combat_guard", status="matched"),
            ),
            BeatSpec(
                id="b_b_guard",
                frames=FrameRange(start=0, end=guard_len),
                mode="single",
                actor_id="B",
                category="idle",
                resolution=BeatResolution(clip_id="combat_guard", status="matched"),
            ),
            BeatSpec(
                id="b_fight",
                frames=FrameRange(start=guard_len, end=total_len),
                mode="paired",
                attacker="A",
                defender="B",
                category="paired_strike",
                blend_in_frames=6,
                contact=ContactSpec(
                    hit_frame=hit_abs,
                    bone_a=pair.bone_a,
                    bone_b=pair.bone_b,
                    hitstop_frames=3,
                    impulse_shake=0.35,
                ),
                resolution=BeatResolution(
                    clip_id=pair.attacker_clip_id,
                    partner_clip_id=pair.defender_clip_id,
                    pair_id=pair.pair_id,
                    status="matched",
                ),
            ),
        ],
    )
    compiled = compile_actor_tracks(project, clips=clips_map, pairs={pair.pair_id: pair})
    # Inject quaternion sign flips on both delta_rot and finger_rot to confirm hemisphere fix
    compiled.delta_rot["A"][8:14] = -compiled.delta_rot["A"][8:14]
    compiled.finger_rot = {
        "A": q_identity((total_len, 30), dtype=np.float32),
        "B": q_identity((total_len, 30), dtype=np.float32),
    }
    compiled.finger_rot["A"][10:15] = -compiled.finger_rot["A"][10:15]

    empty_props = np.zeros((0, total_len, 7), dtype=np.float32)
    issues_clean = run_kinematic_qa(project, compiled, empty_props, mutate=True)

    # Hemisphere continuity enforced across all adjacent frames for both delta_rot and finger_rot
    for aid in ("A", "B"):
        dr = compiled.delta_rot[aid].astype(np.float64)
        dots = np.sum(dr[:-1] * dr[1:], axis=-1)
        assert float(np.min(dots)) >= 0.0, f"Actor {aid} still has quat sign flip"
        fg = compiled.finger_rot[aid].astype(np.float64)
        fg_dots = np.sum(fg[:-1] * fg[1:], axis=-1)
        assert float(np.min(fg_dots)) >= 0.0, f"Actor {aid} finger_rot still has quat sign flip"

    # Normal fight clip with hitstop=3 and beat seam emits NO false JERK_SPIKE warning
    jerk_clean = [i for i in issues_clean if i.code == "JERK_SPIKE"]
    assert jerk_clean == [], f"Unexpected JERK_SPIKE on clean fight clip: {jerk_clean}"

    # Inject a 1-frame 0.45 m RightHand teleport glitch on a normal non-exempt frame
    glitched = compiled.copy()
    glitch_frame = 10
    glitched.world_pos["A"][glitch_frame, VREF22_INDEX["RightHand"], 0] += 0.45
    issues_glitch = run_kinematic_qa(project, glitched, empty_props, mutate=False)
    jerk_glitch = [i for i in issues_glitch if i.code == "JERK_SPIKE" and i.actor_id == "A"]
    assert len(jerk_glitch) == 1
    assert jerk_glitch[0].severity == "warning"
    assert jerk_glitch[0].auto_fixed is False
    assert jerk_glitch[0].value > 1800.0
    assert abs(jerk_glitch[0].frame - glitch_frame) <= 1

    # Two glitches in the same beat window cap to the single worst frame
    glitched2 = compiled.copy()
    glitched2.world_pos["A"][6, VREF22_INDEX["RightHand"], 0] += 0.35
    glitched2.world_pos["A"][14, VREF22_INDEX["RightHand"], 0] += 0.55
    issues_glitch2 = run_kinematic_qa(project, glitched2, empty_props, mutate=False)
    jerk_glitch2 = [i for i in issues_glitch2 if i.code == "JERK_SPIKE" and i.actor_id == "A"]
    assert len(jerk_glitch2) == 1
    assert abs(jerk_glitch2[0].frame - 14) <= 1

    # Manual pose overrides & locks: exempt from JERK_SPIKE and strictly untouched post-QA
    q_snap = tuple(float(v) for v in q_from_axis_angle(np.array([0.0, 0.0, 1.0]), math.radians(110.0)))
    proj_ov = project.model_copy(
        update={
            "manual_pose_overrides": [
                ManualPoseOverride(
                    id="ov_snap",
                    actor_id="A",
                    frame=10,
                    joint="RightArm",
                    mode="replace",
                    quat_xyzw=q_snap,
                    ease_in_frames=0,
                    ease_out_frames=0,
                )
            ],
            "locks": [LockEntry(path="beat.b_b_guard", locked_by="user")],
        }
    )
    comp_ov = compiled.copy()
    # Mark a locked frame on B with a distinct sign to verify lock protection too
    comp_ov.delta_rot["B"][5] = -comp_ov.delta_rot["B"][5]
    locked_b5_before = comp_ov.delta_rot["B"][5].copy()

    apply_manual_pose_overrides(comp_ov, proj_ov.manual_pose_overrides, total_len)
    ov_arm_before = comp_ov.delta_rot["A"][10, VREF22_INDEX["RightArm"]].copy()

    issues_ov = run_kinematic_qa(proj_ov, comp_ov, empty_props, mutate=False)
    assert not any(i.code == "JERK_SPIKE" and i.actor_id == "A" for i in issues_ov)
    assert np.array_equal(comp_ov.delta_rot["A"][10, VREF22_INDEX["RightArm"]], ov_arm_before)
    assert np.array_equal(comp_ov.delta_rot["B"][5], locked_b5_before)

    # Even if mutate=True runs, locked & manual override frames stay strictly untouched
    run_kinematic_qa(proj_ov, comp_ov, empty_props, mutate=True)
    assert np.array_equal(comp_ov.delta_rot["A"][10, VREF22_INDEX["RightArm"]], ov_arm_before)
    assert np.array_equal(comp_ov.delta_rot["B"][5], locked_b5_before)


def test_two_bone_ik_reaches_target_within_tolerance() -> None:
    """Analytical 2-Bone IK reaches a feasible 3D hand target within 1.5 cm with zero NaNs."""
    from videoref3d.engine.contact_ik import solve_two_bone_ik_frame

    rp = np.array([[0.0, 0.95, 0.0]], dtype=np.float32)
    dr = q_identity((1, 22), dtype=np.float32)
    wp, wr = forward_kinematics(rp, dr)

    shoulder = wp[0, VREF22_INDEX["RightArm"]].astype(np.float64)
    # Feasible target 0.42m forward and slightly below shoulder
    target = shoulder + np.array([0.05, -0.05, 0.42], dtype=np.float64)

    dr_new = solve_two_bone_ik_frame(dr[0], wp[0], wr[0], end_bone="RightHand", target_world_pos=target, weight=1.0)
    assert dr_new is not None
    assert np.all(np.isfinite(dr_new))

    wp_new, _ = forward_kinematics(rp, dr_new[np.newaxis, :, :].astype(np.float32))
    err_m = float(np.linalg.norm(wp_new[0, VREF22_INDEX["RightHand"]] - target))
    assert err_m < 0.015, f"2-Bone IK residual error too large: {err_m:.4f} m"


def test_contact_refinement_closes_air_punch_and_respects_locks() -> None:
    """Contact refinement closes wide air-punch gaps smoothly and strictly skips locked beats."""
    clip_a = _make_standing_clip("stand_a", num_frames=48, disp_z=0.1)
    clip_b = _make_standing_clip("stand_b", num_frames=48, disp_z=0.0)
    clips_map = {"stand_a": clip_a, "stand_b": clip_b}

    proj = ProjectState(
        id="proj_ik_test",
        name="IK Close Test",
        duration_frames=48,
        cast=[
            ActorSpec(id="A", spawn=SpawnSpec(position=(-0.9, 0.0, 0.0), yaw_deg=90.0)),
            ActorSpec(id="B", spawn=SpawnSpec(position=(0.9, 0.0, 0.0), yaw_deg=-90.0)),
        ],
        beats=[
            BeatSpec(
                id="b_strike",
                frames=FrameRange(start=0, end=48),
                mode="paired",
                attacker="A",
                defender="B",
                category="paired_strike",
                contact=ContactSpec(
                    hit_frame=24,
                    bone_a="RightHand",
                    bone_b="Head",
                    target_dist_m=0.08,
                    impulse_shake=0.4,
                ),
                resolution=BeatResolution(clip_id="stand_a", partner_clip_id="stand_b", status="matched"),
            )
        ],
    )

    compiled = compile_actor_tracks(proj, clips_map, {})
    dist_refined = float(
        np.linalg.norm(
            compiled.world_pos["A"][24, VREF22_INDEX["RightHand"]]
            - compiled.world_pos["B"][24, VREF22_INDEX["Head"]]
        )
    )
    assert dist_refined < 0.35, f"Expected air-punch gap closed into reach envelope, got {dist_refined:.3f} m"

    # When beat is locked, contact refinement must leave actors at their original wide separation
    proj_locked = proj.model_copy(update={"locks": [LockEntry(path="beat.b_strike", locked_by="user")]})
    compiled_locked = compile_actor_tracks(proj_locked, clips_map, {})
    dist_locked = float(
        np.linalg.norm(
            compiled_locked.world_pos["A"][24, VREF22_INDEX["RightHand"]]
            - compiled_locked.world_pos["B"][24, VREF22_INDEX["Head"]]
        )
    )
    assert dist_locked > 1.2, f"Locked beat should not be shifted by contact refinement, got {dist_locked:.3f} m"


def test_altitude_y_trajectory_and_auto_air_to_ground_descent() -> None:
    """Explicit altitude_y smoothly animates flight/dive/takeoff, and aerial paired contact auto-descends."""
    clip_a = _make_standing_clip("stand_a", num_frames=48, disp_z=0.1)
    clip_b = _make_standing_clip("stand_b", num_frames=48, disp_z=0.0)
    clips_map = {"stand_a": clip_a, "stand_b": clip_b}

    proj = ProjectState(
        id="proj_alt_test",
        name="Air to Ground",
        duration_frames=120,
        cast=[
            ActorSpec(id="A", spawn=SpawnSpec(position=(-1.0, 5.0, 0.0), yaw_deg=90.0)),
            ActorSpec(id="B", spawn=SpawnSpec(position=(1.0, 0.0, 0.0), yaw_deg=-90.0)),
        ],
        beats=[
            BeatSpec(
                id="b_hover",
                frames=FrameRange(start=0, end=24),
                mode="single",
                actor_id="A",
                category="idle",
                altitude_y=[5.0, 5.0],
                resolution=BeatResolution(clip_id="stand_a", status="matched"),
            ),
            BeatSpec(
                id="b_dive",
                frames=FrameRange(start=24, end=72),
                mode="paired",
                attacker="A",
                defender="B",
                category="paired_strike",
                altitude_y=[5.0, 0.0],
                contact=ContactSpec(hit_frame=56, bone_a="RightHand", bone_b="Chest", target_dist_m=0.08),
                resolution=BeatResolution(clip_id="stand_a", partner_clip_id="stand_b", status="matched"),
            ),
            BeatSpec(
                id="b_ascend",
                frames=FrameRange(start=72, end=120),
                mode="single",
                actor_id="A",
                category="acrobatic",
                altitude_y=[0.0, 3.0],
                resolution=BeatResolution(clip_id="stand_a", status="matched"),
            ),
        ],
    )
    compiled = compile_actor_tracks(proj, clips_map, {})
    ay = compiled.root_pos["A"][:, 1]
    assert float(ay[10]) == pytest.approx(6.0, abs=0.15)
    assert float(ay[71]) == pytest.approx(1.0, abs=0.15)
    assert float(ay[119]) == pytest.approx(4.0, abs=0.15)

    # Even without explicit altitude_y, an aerial attacker in a paired contact beat descends to defender height
    proj_auto = ProjectState(
        id="proj_auto_dive",
        name="Auto Air to Ground",
        duration_frames=72,
        cast=[
            ActorSpec(id="A", spawn=SpawnSpec(position=(-1.0, 5.0, 0.0), yaw_deg=90.0)),
            ActorSpec(id="B", spawn=SpawnSpec(position=(1.0, 0.0, 0.0), yaw_deg=-90.0)),
        ],
        beats=[
            BeatSpec(
                id="b_hover",
                frames=FrameRange(start=0, end=24),
                mode="single",
                actor_id="A",
                category="idle",
                resolution=BeatResolution(clip_id="stand_a", status="matched"),
            ),
            BeatSpec(
                id="b_clash",
                frames=FrameRange(start=24, end=72),
                mode="paired",
                attacker="A",
                defender="B",
                category="paired_strike",
                contact=ContactSpec(hit_frame=48, bone_a="RightHand", bone_b="Chest", target_dist_m=0.08),
                resolution=BeatResolution(clip_id="stand_a", partner_clip_id="stand_b", status="matched"),
            ),
        ],
    )
    compiled_auto = compile_actor_tracks(proj_auto, clips_map, {})
    ay_auto = compiled_auto.root_pos["A"][:, 1]
    assert float(ay_auto[10]) > 5.5
    assert float(ay_auto[48]) < 1.5, f"Expected aerial attacker to descend to ground by hit_frame, got y={ay_auto[48]:.2f}"
    assert float(ay_auto[71]) < 1.5


def test_altitude_y_does_not_double_stack_high_dive_clip() -> None:
    """Clips whose native root_pos already starts airborne (e.g. 8.5m dive) must not double-stack altitude_y."""
    clip_hover = _make_standing_clip("hover", num_frames=24, disp_z=0.0)
    clip_dive = _make_standing_clip("high_dive", num_frames=48, disp_z=0.5)
    clip_dive.metadata["is_loopable"] = False
    # Simulate HY-Motion dive clip starting at 8.5m and landing at 0.7m
    clip_dive.root_pos[:, 1] = np.linspace(8.5, 0.7, 48, dtype=np.float32)
    clip_def = _make_standing_clip("defend", num_frames=48, disp_z=0.0)
    proj = ProjectState(
        id="proj_no_double_stack",
        name="No Double Stack",
        duration_frames=72,
        cast=[
            ActorSpec(id="A", spawn=SpawnSpec(position=(0.0, 5.0, 0.0), yaw_deg=0.0)),
            ActorSpec(id="B", spawn=SpawnSpec(position=(0.0, 0.0, 2.0), yaw_deg=180.0)),
        ],
        beats=[
            BeatSpec(
                id="b1",
                frames=FrameRange(start=0, end=24),
                mode="single",
                actor_id="A",
                category="idle",
                altitude_y=[5.0, 5.0],
                resolution=BeatResolution(clip_id="hover", status="matched"),
            ),
            BeatSpec(
                id="b2",
                frames=FrameRange(start=24, end=72),
                mode="paired",
                attacker="A",
                defender="B",
                category="paired_strike",
                altitude_y=[5.0, 0.0],
                contact=ContactSpec(hit_frame=56, bone_a="RightHand", bone_b="Chest", target_dist_m=0.08),
                resolution=BeatResolution(clip_id="high_dive", partner_clip_id="defend", status="matched"),
            ),
        ],
    )
    compiled = compile_actor_tracks(proj, {"hover": clip_hover, "high_dive": clip_dive, "defend": clip_def}, {})
    ay = compiled.root_pos["A"][:, 1]
    assert float(ay.max()) < 7.2, f"altitude_y double-stacked clip height to {ay.max():.2f}m"
    assert float(ay[71]) < 1.5, f"Expected dive to land near ground, got {ay[71]:.2f}m"
