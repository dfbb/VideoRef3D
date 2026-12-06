"""Deterministic compilation, dynamic props, kinematic QA, camera solver, and session engine."""

from videoref3d.engine.camera import (
    SUPPORTED_CAMERA_PRESETS,
    eval_bezier_channel,
    lens_to_vertical_fov_deg,
    ray_intersects_obb,
    solve_camera_tracks,
)
from videoref3d.engine.compiler import (
    CompiledActors,
    build_hitstop_time_map,
    compile_actor_tracks,
)
from videoref3d.engine.exporters import (
    build_camera_json,
    build_cuts_otio,
    build_pose_2d_json,
    compute_camera_matrices,
    project_points_2d,
)
from videoref3d.engine.layout import (
    project_from_shot_dsl,
    resolve_stage_layout,
)
from videoref3d.engine.overrides import apply_manual_pose_overrides
from videoref3d.engine.props import solve_dynamic_props
from videoref3d.engine.qa import run_kinematic_qa
from videoref3d.engine.session import (
    ApplyResult,
    CompiledBundle,
    ProjectSession,
    RevConflictError,
)

__all__ = [
    "SUPPORTED_CAMERA_PRESETS",
    "ApplyResult",
    "CompiledActors",
    "CompiledBundle",
    "ProjectSession",
    "RevConflictError",
    "apply_manual_pose_overrides",
    "build_camera_json",
    "build_cuts_otio",
    "build_hitstop_time_map",
    "build_pose_2d_json",
    "compile_actor_tracks",
    "compute_camera_matrices",
    "eval_bezier_channel",
    "lens_to_vertical_fov_deg",
    "project_from_shot_dsl",
    "project_points_2d",
    "ray_intersects_obb",
    "resolve_stage_layout",
    "run_kinematic_qa",
    "solve_camera_tracks",
    "solve_dynamic_props",
]
