"""Pydantic v2 data contracts for VideoRef3D Shot DSL, ProjectState, and transaction commands."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, Field, StrictInt, field_validator, model_validator

from videoref3d.schema.constants import (
    DEFAULT_DURATION_FRAMES,
    FPS,
    QUAT_MIN_NORM,
    SCHEMA_VERSION,
    VREF22_CANONICAL_HEIGHT_M,
    VREF22_INDEX,
)


def _check_finite_float(value: float, label: str = "value") -> float:
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return float(value)


def _validate_vec3(v: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z = v
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise ValueError(f"Vec3 components must be finite, got {v!r}")
    return (float(x), float(y), float(z))


def _validate_vec2(v: tuple[float, float]) -> tuple[float, float]:
    a, b = v
    if not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError(f"Vec2 components must be finite, got {v!r}")
    return (float(a), float(b))


def normalize_quat_xyzw(
    q: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Validate finiteness + non-degenerate norm (>= 1e-4) and return unit (x, y, z, w)."""
    x, y, z, w = q
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z) and math.isfinite(w)):
        raise ValueError(f"Quaternion components must be finite, got {q!r}")
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < QUAT_MIN_NORM:
        raise ValueError(
            f"Quaternion norm {norm:.3e} is below minimum threshold {QUAT_MIN_NORM:.1e}"
        )
    return (float(x / norm), float(y / norm), float(z / norm), float(w / norm))


def _validate_vref22_joint(name: str) -> str:
    if name not in VREF22_INDEX:
        raise ValueError(f"Unknown vref22 joint {name!r}")
    return name


FiniteFloat = Annotated[float, AfterValidator(_check_finite_float)]
Vec2 = Annotated[tuple[float, float], AfterValidator(_validate_vec2)]
Vec3 = Annotated[tuple[float, float, float], AfterValidator(_validate_vec3)]
QuatXYZW = Annotated[tuple[float, float, float, float], AfterValidator(normalize_quat_xyzw)]

ActionCategory = Literal[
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
]

CameraPreset = Literal[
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
    "crash_zoom",
    "dolly_zoom",
    "shot_reverse_shot",
    "dutch_angle",
    "drone_chase",
    "spiral",
    "birdseye",
    "wormseye",
    "arc_push",
    "arc_pull",
    "crane_down",
    "low_angle_static",
    "high_angle_static",
    "pan_left",
    "pan_right",
    "tilt_up",
    "tilt_down",
    "two_shot",
    "close_up_impact",
    "side_scroller",
]


class FrameRange(BaseModel):
    """Half-open integer frame interval [start, end) at 24 FPS."""

    start: StrictInt = Field(ge=0)
    end: StrictInt = Field(gt=0)

    @model_validator(mode="before")
    @classmethod
    def _coerce_pair(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            if len(value) != 2:
                raise ValueError(f"FrameRange sequence must have length 2, got {len(value)}")
            return {"start": value[0], "end": value[1]}
        return value

    @model_validator(mode="after")
    def _check_order(self) -> FrameRange:
        if self.end <= self.start:
            raise ValueError(
                f"FrameRange end ({self.end}) must be strictly greater than start ({self.start})"
            )
        return self

    @property
    def duration(self) -> int:
        return self.end - self.start


class SpatialRelation(BaseModel):
    """Relative stage placement hint emitted by LLM layout planning."""

    relation: str = Field(min_length=1)
    target_id: str | None = None
    distance_m: FiniteFloat | None = Field(default=None, ge=0.0)


class SpawnSpec(BaseModel):
    """Actor world spawn position (meters, Y-up) and yaw heading (deg)."""

    position: Vec3 = (0.0, 0.0, 0.0)
    yaw_deg: FiniteFloat = 0.0
    relation: SpatialRelation | None = None
    facing_actor_id: str | None = None


class PropEvent(BaseModel):
    """Dynamic cuboid prop motion event: socket attachment, ballistic impulse, or keyframe."""

    id: str = ""
    kind: Literal["attach_socket", "impulse", "keyframe"]
    frames: FrameRange | None = None
    frame: StrictInt | None = Field(default=None, ge=0)
    actor_id: str | None = None
    socket_bone: str | None = None
    local_offset: Vec3 = (0.0, 0.0, 0.0)
    local_rot_xyzw: QuatXYZW = (0.0, 0.0, 0.0, 1.0)
    velocity_xyz: Vec3 | None = None
    angular_velocity_xyz: Vec3 = (0.0, 0.0, 0.0)
    restitution: FiniteFloat = Field(default=0.25, ge=0.0, le=1.0)
    friction: FiniteFloat = Field(default=0.6, ge=0.0, le=2.0)
    position: Vec3 | None = None
    rotation_xyzw: QuatXYZW | None = None
    interpolation: Literal["linear", "bezier"] = "linear"

    @field_validator("socket_bone")
    @classmethod
    def _check_socket_bone(cls, v: str | None) -> str | None:
        if v is not None:
            return _validate_vref22_joint(v)
        return v

    @model_validator(mode="after")
    def _check_kind_fields(self) -> PropEvent:
        if self.kind == "attach_socket":
            if self.frames is None:
                raise ValueError("attach_socket PropEvent requires 'frames'")
            if not self.actor_id:
                raise ValueError("attach_socket PropEvent requires 'actor_id'")
            if not self.socket_bone:
                raise ValueError("attach_socket PropEvent requires 'socket_bone'")
        elif self.kind == "impulse":
            if self.frame is None:
                raise ValueError("impulse PropEvent requires 'frame'")
            if self.velocity_xyz is None:
                raise ValueError("impulse PropEvent requires 'velocity_xyz'")
        elif self.kind == "keyframe":
            if self.frame is None:
                raise ValueError("keyframe PropEvent requires 'frame'")
            if self.position is None:
                raise ValueError("keyframe PropEvent requires 'position'")
        return self


class PropSpec(BaseModel):
    """Cuboid OBB prop in static or dynamic mode."""

    id: str = Field(min_length=1)
    label: str = "crate"
    kind: str = "crate"
    size: Vec3 = (1.0, 0.9, 1.0)
    position: Vec3 = (0.0, 0.45, 0.0)
    rotation_xyzw: QuatXYZW = (0.0, 0.0, 0.0, 1.0)
    yaw_deg: FiniteFloat = 0.0
    color: str = "#8C929A"
    display_mode: Literal["solid", "wireframe", "ghost"] = "solid"
    mode: Literal["static", "dynamic"] = "static"
    walkable_top: bool = True
    relation: SpatialRelation | None = None
    prop_events: list[PropEvent] = Field(default_factory=list)

    @field_validator("size")
    @classmethod
    def _check_positive_size(cls, v: tuple[float, float, float]) -> tuple[float, float, float]:
        if any(c <= 0.0 for c in v):
            raise ValueError(f"PropSpec.size dimensions must be strictly positive, got {v!r}")
        return v


class StageSpec(BaseModel):
    """Stage geometry bounds and cuboid prop list."""

    floor_y: FiniteFloat = 0.0
    bounds_xz: Vec2 = (12.0, 12.0)
    props: list[PropSpec] = Field(default_factory=list)

    @field_validator("bounds_xz")
    @classmethod
    def _check_positive_bounds(cls, v: tuple[float, float]) -> tuple[float, float]:
        if v[0] <= 0.0 or v[1] <= 0.0:
            raise ValueError(f"StageSpec.bounds_xz must be strictly positive, got {v!r}")
        return v


class ActorSpec(BaseModel):
    """Cast character specification with stable ID, identity color, mannequin, and height."""

    id: str = Field(min_length=1)
    name: str = ""
    color: str = "#D94E4E"
    mannequin_id: str = "kimodo-soma77"
    height_m: FiniteFloat = Field(default=VREF22_CANONICAL_HEIGHT_M, ge=0.8, le=2.6)
    spawn: SpawnSpec = Field(default_factory=SpawnSpec)
    hand_pose: Literal["relaxed", "fist", "open"] = "relaxed"


class ContactSpec(BaseModel):
    """Strike / interaction contact constraint anchored on an integer hit_frame."""

    hit_frame: StrictInt = Field(ge=0)
    bone_a: str
    bone_b: str
    hitstop_frames: StrictInt = Field(default=0, ge=0, le=12)
    impulse_shake: FiniteFloat = Field(default=0.0, ge=0.0, le=2.0)
    target_dist_m: FiniteFloat = Field(default=0.06, ge=0.0, le=0.5)

    @field_validator("bone_a", "bone_b")
    @classmethod
    def _check_bone(cls, v: str) -> str:
        return _validate_vref22_joint(v)


class ClipCandidate(BaseModel):
    """Ranked retrieval candidate returned by HybridRetriever."""

    clip_id: str = Field(min_length=1)
    pair_id: str | None = None
    score: FiniteFloat
    title: str = ""
    category: str = ""
    duration_frames: StrictInt = Field(default=0, ge=0)
    motion_type: Literal["root_motion", "in_place"] = "root_motion"
    tags: list[str] = Field(default_factory=list)


class BeatResolution(BaseModel):
    """Resolved motion library clip binding and Top-5 alternatives for a beat."""

    clip_id: str | None = None
    partner_clip_id: str | None = None
    pair_id: str | None = None
    score: FiniteFloat = 0.0
    status: Literal["unresolved", "matched", "placeholder", "manual"] = "unresolved"
    candidates_top5: list[ClipCandidate] = Field(default_factory=list)
    trim_start: StrictInt = Field(default=0, ge=0)
    trim_end: StrictInt | None = Field(default=None, ge=1)
    speed: FiniteFloat = Field(default=1.0, ge=0.25, le=4.0)

    @model_validator(mode="after")
    def _check_trim(self) -> BeatResolution:
        if self.trim_end is not None and self.trim_end <= self.trim_start:
            raise ValueError("BeatResolution.trim_end must be greater than trim_start")
        return self


class BeatSpec(BaseModel):
    """Single-actor or paired two-actor action beat over [start, end)."""

    id: str = Field(min_length=1)
    frames: FrameRange
    mode: Literal["single", "paired"] = "single"
    actor_id: str | None = None
    attacker: str | None = None
    defender: str | None = None
    category: ActionCategory = "idle"
    query: str = ""
    defender_query: str = ""
    generator: Literal["auto", "hymotion", "kimodo", "library"] = "auto"
    tags: list[str] = Field(default_factory=list)
    waypoints_2d: list[Vec2] = Field(default_factory=list)
    altitude_y: list[float] = Field(default_factory=list)
    blend_in_frames: StrictInt = Field(default=6, ge=0, le=30)
    hand_pose: Literal["relaxed", "fist", "open"] | None = None
    contact: ContactSpec | None = None
    resolution: BeatResolution | None = None

    @model_validator(mode="after")
    def _check_beat(self) -> BeatSpec:
        for alt in self.altitude_y:
            _check_finite_float(alt, "altitude_y")
        if self.mode == "paired":
            if not self.attacker or not self.defender:
                raise ValueError("paired BeatSpec requires both 'attacker' and 'defender'")
            if self.attacker == self.defender:
                raise ValueError("paired BeatSpec 'attacker' and 'defender' must differ")
        else:
            if not self.actor_id:
                raise ValueError("single BeatSpec requires 'actor_id'")

        if self.contact is not None and not (
            self.frames.start <= self.contact.hit_frame < self.frames.end
        ):
            raise ValueError(
                f"contact.hit_frame ({self.contact.hit_frame}) must lie inside "
                f"[{self.frames.start}, {self.frames.end})"
            )
        return self


class ManualPoseOverride(BaseModel):
    """Post-QA manual FK joint rotation and/or Hips root translation override."""

    id: str = Field(min_length=1)
    actor_id: str = Field(min_length=1)
    frame: StrictInt = Field(ge=0)
    joint: str
    mode: Literal["additive", "replace"] = "additive"
    quat_xyzw: QuatXYZW | None = None
    root_delta_xyz: Vec3 | None = None
    ease_in_frames: StrictInt = Field(default=4, ge=0, le=60)
    ease_out_frames: StrictInt = Field(default=4, ge=0, le=60)

    @field_validator("joint")
    @classmethod
    def _check_joint(cls, v: str) -> str:
        return _validate_vref22_joint(v)

    @model_validator(mode="after")
    def _check_payload(self) -> ManualPoseOverride:
        if self.quat_xyzw is None and self.root_delta_xyz is None:
            raise ValueError("ManualPoseOverride requires 'quat_xyzw' or 'root_delta_xyz'")
        if self.root_delta_xyz is not None and self.joint != "Hips":
            raise ValueError("root_delta_xyz is only valid when joint == 'Hips'")
        return self


class CameraRules(BaseModel):
    """Global camera solver constraint configuration."""

    enforce_180_axis: bool = True
    axis_side: Literal[1, -1] = 1
    avoid_occlusion: bool = True
    max_angular_vel_deg_per_frame: FiniteFloat = Field(default=12.0, gt=0.0)
    default_lens_mm: FiniteFloat = Field(default=35.0, ge=10.0, le=200.0)
    sensor_height_mm: FiniteFloat = Field(default=24.0, gt=0.0)


class BezierKeyframe(BaseModel):
    """Single scalar cubic Bezier keyframe (tangents as (dt_frames, dv))."""

    frame: StrictInt = Field(ge=0)
    value: FiniteFloat
    in_tangent: Vec2 = (-4.0, 0.0)
    out_tangent: Vec2 = (4.0, 0.0)


class CameraCurve(BaseModel):
    """Editable cubic Bezier camera channel curves overriding a shot preset."""

    shot_id: str = Field(min_length=1)
    pos_x: list[BezierKeyframe] = Field(default_factory=list)
    pos_y: list[BezierKeyframe] = Field(default_factory=list)
    pos_z: list[BezierKeyframe] = Field(default_factory=list)
    target_x: list[BezierKeyframe] = Field(default_factory=list)
    target_y: list[BezierKeyframe] = Field(default_factory=list)
    target_z: list[BezierKeyframe] = Field(default_factory=list)
    lens_mm: list[BezierKeyframe] = Field(default_factory=list)
    roll_deg: list[BezierKeyframe] = Field(default_factory=list)


class ShotSpec(BaseModel):
    """Camera cut segment over [start, end) using one of the 32 CAMERA_PRESETS."""

    id: str = Field(min_length=1)
    frames: FrameRange
    preset: CameraPreset = "static"
    subject_ids: list[str] = Field(default_factory=list)
    lens_mm: FiniteFloat = Field(default=35.0, ge=10.0, le=200.0)
    distance_m: FiniteFloat = Field(default=4.2, ge=0.5, le=40.0)
    height_m: FiniteFloat = Field(default=1.5, ge=0.1, le=20.0)
    azimuth_deg: FiniteFloat = 0.0
    roll_deg: FiniteFloat = 0.0
    shake_intensity: FiniteFloat = Field(default=0.0, ge=0.0, le=2.0)
    cross_axis_allowed: bool = False
    use_curve: bool = False
    notes: str = ""


class LockEntry(BaseModel):
    """Explicit path-granular lock protecting state from LLM patches or auto-layout."""

    path: str = Field(min_length=1)
    reason: str = ""
    locked_by: Literal["user", "mcp", "system"] = "user"

    @field_validator("path")
    @classmethod
    def _check_path(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("LockEntry.path must not be blank")
        return stripped


class QAIssue(BaseModel):
    """Structured kinematic or camera QA diagnostic item."""

    code: str = Field(min_length=1)
    severity: Literal["info", "warning", "error"]
    frame: StrictInt = Field(ge=0)
    actor_id: str | None = None
    value: FiniteFloat
    threshold: FiniteFloat
    auto_fixed: bool = False
    message: str
    suggestion: str | None = None


class DefaultApplied(BaseModel):
    """Audit record describing a deterministic default filled for an underspecified field."""

    path: str = Field(min_length=1)
    value: Any
    reason: str


def _validate_timeline_bounds(
    duration_frames: int,
    beats: list[BeatSpec],
    shots: list[ShotSpec],
    props: list[PropSpec],
    overrides: list[ManualPoseOverride] | None = None,
) -> None:
    for beat in beats:
        if beat.frames.end > duration_frames:
            raise ValueError(
                f"Beat {beat.id!r} end frame ({beat.frames.end}) exceeds "
                f"duration_frames ({duration_frames})"
            )
    for shot in shots:
        if shot.frames.end > duration_frames:
            raise ValueError(
                f"Shot {shot.id!r} end frame ({shot.frames.end}) exceeds "
                f"duration_frames ({duration_frames})"
            )
    for prop in props:
        for ev in prop.prop_events:
            if ev.frames is not None and ev.frames.end > duration_frames:
                raise ValueError(
                    f"Prop {prop.id!r} event {ev.id!r} end frame ({ev.frames.end}) exceeds "
                    f"duration_frames ({duration_frames})"
                )
            if ev.frame is not None and ev.frame >= duration_frames:
                raise ValueError(
                    f"Prop {prop.id!r} event {ev.id!r} frame ({ev.frame}) must be < "
                    f"duration_frames ({duration_frames})"
                )
    if overrides:
        for ov in overrides:
            if ov.frame >= duration_frames:
                raise ValueError(
                    f"ManualPoseOverride {ov.id!r} frame ({ov.frame}) must be < "
                    f"duration_frames ({duration_frames})"
                )


class ShotDSL(BaseModel):
    """Compact LLM director planning output contract (pre-resolution)."""

    title: str = ""
    duration_frames: StrictInt = Field(default=DEFAULT_DURATION_FRAMES, gt=0)
    fps: StrictInt = Field(default=FPS, ge=1, le=120)
    props: list[PropSpec] = Field(default_factory=list)
    actors: list[ActorSpec] = Field(default_factory=list)
    beats: list[BeatSpec] = Field(default_factory=list)
    camera_rules: CameraRules = Field(default_factory=CameraRules)
    shots: list[ShotSpec] = Field(default_factory=list)
    defaults_applied: list[DefaultApplied] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_bounds(self) -> ShotDSL:
        _validate_timeline_bounds(self.duration_frames, self.beats, self.shots, self.props)
        return self


class ProjectState(BaseModel):
    """Single-source-of-truth resolved project state (`project.vref.json`)."""

    id: str = "default"
    name: str = "Untitled Project"
    schema_version: str = SCHEMA_VERSION
    rev: StrictInt = Field(default=0, ge=0)
    seed: StrictInt = 42
    fps: StrictInt = Field(default=FPS, ge=1, le=120)
    duration_frames: StrictInt = Field(default=DEFAULT_DURATION_FRAMES, gt=0)
    source_prompt: str = ""
    stage: StageSpec = Field(default_factory=StageSpec)
    cast: list[ActorSpec] = Field(default_factory=list)
    beats: list[BeatSpec] = Field(default_factory=list)
    manual_pose_overrides: list[ManualPoseOverride] = Field(default_factory=list)
    camera_rules: CameraRules = Field(default_factory=CameraRules)
    shots: list[ShotSpec] = Field(default_factory=list)
    camera_curves: dict[str, CameraCurve] = Field(default_factory=dict)
    locks: list[LockEntry] = Field(default_factory=list)
    defaults_applied: list[DefaultApplied] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_bounds(self) -> ProjectState:
        _validate_timeline_bounds(
            self.duration_frames,
            self.beats,
            self.shots,
            self.stage.props,
            self.manual_pose_overrides,
        )
        return self


class PatchOp(BaseModel):
    """Atomic state mutation targeting a dot-delimited canonical path."""

    op: Literal["add", "replace", "remove", "set"]
    path: str = Field(min_length=1)
    value: Any = None

    @field_validator("path")
    @classmethod
    def _check_path(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("PatchOp.path must not be blank")
        return stripped


class Command(BaseModel):
    """Transactional editing command wrapping one or more PatchOp items."""

    cmd_id: str = ""
    base_rev: StrictInt | None = Field(default=None, ge=0)
    ops: list[PatchOp] = Field(default_factory=list)
    reason: str = ""
    source: Literal["ui", "llm", "mcp", "system"] = "ui"
    coalesce_key: str | None = None


class DirtySet(BaseModel):
    """Tracks which compilation outputs require incremental recomputation."""

    full: bool = False
    camera_only: bool = False
    actor_ids: list[str] = Field(default_factory=list)
    prop_ids: list[str] = Field(default_factory=list)
    frame_range: FrameRange | None = None
    props_dirty: bool = False
    camera_dirty: bool = False
    qa_dirty: bool = False
