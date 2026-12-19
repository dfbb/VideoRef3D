export const SCHEMA_VERSION = '1.0.0' as const;

export const FPS = 24 as const;
export const DEFAULT_DURATION_FRAMES = 240 as const;

export const QUAT_MIN_NORM = 1e-4 as const;

export const VREF22_JOINTS = [
  'Hips',
  'Spine1',
  'Spine2',
  'Chest',
  'Neck1',
  'Head',
  'LeftShoulder',
  'LeftArm',
  'LeftForeArm',
  'LeftHand',
  'RightShoulder',
  'RightArm',
  'RightForeArm',
  'RightHand',
  'LeftLeg',
  'LeftShin',
  'LeftFoot',
  'LeftToeBase',
  'RightLeg',
  'RightShin',
  'RightFoot',
  'RightToeBase',
] as const;

export type Vref22JointName = (typeof VREF22_JOINTS)[number];

export const VREF22_INDEX: Readonly<Record<Vref22JointName, number>> =
  Object.fromEntries(VREF22_JOINTS.map((name, idx) => [name, idx])) as Record<
    Vref22JointName,
    number
  >;

export const VREF22_PARENTS: readonly number[] = [
  -1, // 0: Hips
  0, // 1: Spine1
  1, // 2: Spine2
  2, // 3: Chest
  3, // 4: Neck1
  4, // 5: Head (Neck2 folded into Neck1 -> Head offset)
  3, // 6: LeftShoulder
  6, // 7: LeftArm
  7, // 8: LeftForeArm
  8, // 9: LeftHand
  3, // 10: RightShoulder
  10, // 11: RightArm
  11, // 12: RightForeArm
  12, // 13: RightHand
  0, // 14: LeftLeg
  14, // 15: LeftShin
  15, // 16: LeftFoot
  16, // 17: LeftToeBase
  0, // 18: RightLeg
  18, // 19: RightShin
  19, // 20: RightFoot
  20, // 21: RightToeBase
] as const;

export type Vec2 = [number, number];
export type Vec3 = [number, number, number];
export type QuatXYZW = [number, number, number, number];

/**
 * Canonical T-pose parent-to-child offsets in meters, frozen from
 * `somaskel77_standard_tpose.bvh` (matches `backend/src/videoref3d/schema/constants.py`).
 */
export const VREF22_REST_OFFSETS: readonly Vec3[] = [
  [0.0, 0.0, 0.0], // 0: Hips
  [-0.000137, 0.050038, -0.000537], // 1: Spine1
  [0.0, 0.071253, -0.000298], // 2: Spine2
  [0.0, 0.075501, -0.00816], // 3: Chest
  [-0.001817, 0.263113, -0.005533], // 4: Neck1
  [0.0, 0.138383, 0.042563], // 5: Head
  [0.016217, 0.232372, 0.051134], // 6: LeftShoulder
  [0.149198, 0.0, -0.055023], // 7: LeftArm
  [0.287393, 0.0, -2.6e-5], // 8: LeftForeArm
  [0.27094, 0.0, 2.6e-5], // 9: LeftHand
  [-0.013801, 0.231803, 0.052142], // 10: RightShoulder
  [-0.150372, 0.0, -0.055456], // 11: RightArm
  [-0.287366, 0.0, -2.6e-5], // 12: RightForeArm
  [-0.271336, 0.0, 2.6e-5], // 13: RightHand
  [0.100432, -0.084345, 0.025957], // 14: LeftLeg
  [0.0, -0.432218, -0.008029], // 15: LeftShin
  [0.0, -0.421551, -0.034815], // 16: LeftFoot
  [0.0, -0.050595, 0.132315], // 17: LeftToeBase
  [-0.100473, -0.082953, 0.026203], // 18: RightLeg
  [0.0, -0.433622, -0.008056], // 19: RightShin
  [0.0, -0.421174, -0.034784], // 20: RightFoot
  [0.0, -0.050796, 0.132842], // 21: RightToeBase
] as const;

export const VREF22_HIP_HEIGHT_M = 1.0 as const;
export const VREF22_CANONICAL_HEIGHT_M = 1.760515 as const;

/** Exact 16 canonical action categories from spec §8. */
export const ACTION_CATEGORIES = [
  'idle',
  'locomotion',
  'turn',
  'dodge',
  'combat_punch',
  'combat_kick',
  'combat_block',
  'combat_hit',
  'combat_grapple',
  'combat_fall',
  'getup',
  'acrobatic',
  'prop_interact',
  'gesture',
  'paired_strike',
  'paired_grapple',
] as const;

export type ActionCategory = (typeof ACTION_CATEGORIES)[number];

/** Exact 32 camera presets (12 M1 core + 9 M2 spec §9.3 + 11 previs presets). */
export const CAMERA_PRESETS = [
  'static',
  'dolly_in',
  'dolly_out',
  'low_angle_dolly_in',
  'truck_follow',
  'tracking_spring',
  'orbit',
  'fast_orbit',
  'crane_up',
  'whip_pan',
  'over_the_shoulder',
  'handheld_shake',
  'crash_zoom',
  'dolly_zoom',
  'shot_reverse_shot',
  'dutch_angle',
  'drone_chase',
  'spiral',
  'birdseye',
  'wormseye',
  'arc_push',
  'arc_pull',
  'crane_down',
  'low_angle_static',
  'high_angle_static',
  'pan_left',
  'pan_right',
  'tilt_up',
  'tilt_down',
  'two_shot',
  'close_up_impact',
  'side_scroller',
] as const;

export type CameraPreset = (typeof CAMERA_PRESETS)[number];

export const ERGONOMIC_PROPS: Readonly<Record<string, Vec3>> = {
  crate: [1.0, 0.9, 1.0],
  table: [1.6, 0.75, 0.8],
  bar: [2.4, 1.05, 0.6],
  chair: [0.5, 0.85, 0.5],
  pillar: [0.6, 3.0, 0.6],
  wall: [4.0, 2.8, 0.25],
  car: [4.4, 1.45, 1.85],
} as const;

export const ACTOR_DEFAULT_COLORS = [
  '#D94E4E', // Red (Actor A default)
  '#3B82C4', // Blue (Actor B default)
  '#2E9E6B', // Green
  '#D99B26', // Amber
  '#8B5CF6', // Violet
  '#E06C9F', // Rose
] as const;

export const MANNEQUIN_IDS = [
  'kimodo-soma77',
  'Xbot',
  'ue5-manny',
  'soma-robot',
] as const;

export type MannequinId = (typeof MANNEQUIN_IDS)[number] | (string & {});

export const SPATIAL_RELATIONS = [
  'facing',
  'behind',
  'in_front_of',
  'left_of',
  'right_of',
  'near',
  'flanking',
  'on_top_of',
] as const;

export type SpatialRelationName = (typeof SPATIAL_RELATIONS)[number];

export type PropDisplayMode = 'solid' | 'wireframe' | 'ghost';
export type MotionType = 'root_motion' | 'in_place';
export type HandPosePreset = 'relaxed' | 'fist' | 'open';

/** Half-open integer 24 FPS frame interval `[start, end)` (`end > start`). */
export interface FrameRange {
  start: number;
  end: number;
}

/** Relative stage placement hint emitted by LLM layout planning. */
export interface SpatialRelation {
  relation: string;
  target_id?: string | null;
  distance_m?: number | null;
}

/** Actor world spawn position (meters, Y-up) and yaw heading (deg). */
export interface SpawnSpec {
  position: Vec3;
  yaw_deg: number;
  relation?: SpatialRelation | null;
  facing_actor_id?: string | null;
}

export type PropEventKind = 'attach_socket' | 'impulse' | 'keyframe';

interface PropEventCommonFields {
  id?: string;
  frames?: FrameRange | null;
  frame?: number | null;
  actor_id?: string | null;
  socket_bone?: Vref22JointName | null;
  local_offset?: Vec3;
  local_rot_xyzw?: QuatXYZW;
  velocity_xyz?: Vec3 | null;
  angular_velocity_xyz?: Vec3;
  restitution?: number;
  friction?: number;
  position?: Vec3 | null;
  rotation_xyzw?: QuatXYZW | null;
  interpolation?: 'linear' | 'bezier';
}

export interface PropAttachSocketEvent extends PropEventCommonFields {
  kind: 'attach_socket';
  frames: FrameRange;
  actor_id: string;
  socket_bone: Vref22JointName;
}

export interface PropImpulseEvent extends PropEventCommonFields {
  kind: 'impulse';
  frame: number;
  velocity_xyz: Vec3;
}

export interface PropKeyframeEvent extends PropEventCommonFields {
  kind: 'keyframe';
  frame: number;
  position: Vec3;
}

/** Dynamic cuboid prop motion event matching backend Pydantic `PropEvent`. */
export type PropEvent =
  | PropAttachSocketEvent
  | PropImpulseEvent
  | PropKeyframeEvent;

/** Cuboid OBB prop in static or dynamic mode matching Pydantic `PropSpec`. */
export interface PropSpec {
  id: string;
  label: string;
  kind: string;
  size: Vec3;
  position: Vec3;
  rotation_xyzw: QuatXYZW;
  yaw_deg: number;
  color: string;
  display_mode: PropDisplayMode;
  mode: 'static' | 'dynamic';
  walkable_top: boolean;
  relation?: SpatialRelation | null;
  prop_events: PropEvent[];
}

/** Stage geometry bounds and cuboid prop list matching Pydantic `StageSpec`. */
export interface StageSpec {
  floor_y: number;
  bounds_xz: Vec2;
  props: PropSpec[];
}

/** Cast character specification matching Pydantic `ActorSpec`. */
export interface ActorSpec {
  id: string;
  name: string;
  color: string;
  mannequin_id: MannequinId;
  height_m: number;
  spawn: SpawnSpec;
  hand_pose: HandPosePreset;
}

/** Strike / interaction contact constraint anchored on an integer `hit_frame`. */
export interface ContactSpec {
  hit_frame: number;
  bone_a: Vref22JointName;
  bone_b: Vref22JointName;
  hitstop_frames: number;
  impulse_shake: number;
  target_dist_m: number;
}

/** Ranked retrieval candidate returned by `HybridRetriever`. */
export interface ClipCandidate {
  clip_id: string;
  pair_id?: string | null;
  score: number;
  title: string;
  category: string;
  duration_frames: number;
  motion_type: MotionType;
  tags: string[];
}

export type BeatResolutionStatus =
  | 'unresolved'
  | 'matched'
  | 'placeholder'
  | 'manual';

/** Resolved motion library clip binding and Top-5 alternatives for a beat. */
export interface BeatResolution {
  clip_id: string | null;
  partner_clip_id?: string | null;
  pair_id?: string | null;
  score: number;
  status: BeatResolutionStatus;
  candidates_top5: ClipCandidate[];
  trim_start: number;
  trim_end?: number | null;
  speed: number;
}

/** Single-actor or paired two-actor action beat over `[start, end)`. */
export interface BeatSpec {
  id: string;
  frames: FrameRange;
  mode: 'single' | 'paired';
  actor_id?: string | null;
  attacker?: string | null;
  defender?: string | null;
  category: ActionCategory;
  query: string;
  defender_query?: string;
  generator?: 'auto' | 'hymotion' | 'kimodo' | 'library';
  tags: string[];
  waypoints_2d: Vec2[];
  altitude_y?: number[];
  blend_in_frames: number;
  hand_pose?: HandPosePreset | null;
  contact?: ContactSpec | null;
  resolution?: BeatResolution | null;
}

/** Post-QA manual FK joint rotation and/or `Hips` root translation override. */
export interface ManualPoseOverride {
  id: string;
  actor_id: string;
  frame: number;
  joint: Vref22JointName;
  mode: 'additive' | 'replace';
  quat_xyzw?: QuatXYZW | null;
  root_delta_xyz?: Vec3 | null;
  ease_in_frames: number;
  ease_out_frames: number;
}

/** Global camera solver constraint configuration matching Pydantic `CameraRules`. */
export interface CameraRules {
  enforce_180_axis: boolean;
  axis_side: 1 | -1;
  avoid_occlusion: boolean;
  max_angular_vel_deg_per_frame: number;
  default_lens_mm: number;
  sensor_height_mm: number;
}

/** Single scalar cubic Bezier keyframe (tangents as `(dt_frames, dv)`). */
export interface BezierKeyframe {
  frame: number;
  value: number;
  in_tangent: Vec2;
  out_tangent: Vec2;
}

export type CameraCurveChannel =
  | 'pos_x'
  | 'pos_y'
  | 'pos_z'
  | 'target_x'
  | 'target_y'
  | 'target_z'
  | 'lens_mm'
  | 'roll_deg';

/** Editable cubic Bezier camera channel curves overriding a shot preset. */
export interface CameraCurve {
  shot_id: string;
  pos_x: BezierKeyframe[];
  pos_y: BezierKeyframe[];
  pos_z: BezierKeyframe[];
  target_x: BezierKeyframe[];
  target_y: BezierKeyframe[];
  target_z: BezierKeyframe[];
  lens_mm: BezierKeyframe[];
  roll_deg: BezierKeyframe[];
}

/** Camera cut segment over `[start, end)` using one of the 32 `CAMERA_PRESETS`. */
export interface ShotSpec {
  id: string;
  frames: FrameRange;
  preset: CameraPreset;
  subject_ids: string[];
  lens_mm: number;
  distance_m: number;
  height_m: number;
  azimuth_deg: number;
  roll_deg: number;
  shake_intensity: number;
  cross_axis_allowed: boolean;
  use_curve: boolean;
  notes: string;
}

/** Explicit path-granular lock protecting state from LLM patches or auto-layout. */
export interface LockEntry {
  path: string;
  reason?: string;
  locked_by?: 'user' | 'mcp' | 'system';
}

export type QASeverity = 'info' | 'warning' | 'error';

/** Structured kinematic or camera QA diagnostic item matching Pydantic `QAIssue`. */
export interface QAIssue {
  code: string;
  severity: QASeverity;
  frame: number;
  actor_id?: string | null;
  value: number;
  threshold: number;
  auto_fixed: boolean;
  message: string;
  suggestion?: string | null;
}

/** Audit record describing a deterministic default filled for an underspecified field. */
export interface DefaultApplied {
  path: string;
  value: unknown;
  reason: string;
}

/** Compact LLM director planning output contract (pre-resolution). */
export interface ShotDSL {
  title: string;
  duration_frames: number;
  fps: number;
  props: PropSpec[];
  actors: ActorSpec[];
  beats: BeatSpec[];
  camera_rules: CameraRules;
  shots: ShotSpec[];
  defaults_applied: DefaultApplied[];
}

/** Single-source-of-truth resolved project state (`project.vref.json`). */
export interface ProjectState {
  id: string;
  name: string;
  schema_version: string;
  rev: number;
  seed: number;
  fps: number;
  duration_frames: number;
  source_prompt: string;
  stage: StageSpec;
  cast: ActorSpec[];
  beats: BeatSpec[];
  manual_pose_overrides: ManualPoseOverride[];
  camera_rules: CameraRules;
  shots: ShotSpec[];
  camera_curves: Record<string, CameraCurve>;
  locks: LockEntry[];
  defaults_applied: DefaultApplied[];
}

/** Atomic state mutation targeting a dot-delimited canonical path. */
export interface PatchOp {
  op: 'add' | 'replace' | 'remove' | 'set';
  path: string;
  value?: unknown;
}

export type CommandSource = 'ui' | 'llm' | 'mcp' | 'system';

/** Transactional editing command matching Pydantic `Command` (`POST /api/projects/{id}/command`). */
export interface Command {
  cmd_id?: string;
  base_rev?: number | null;
  ops: PatchOp[];
  reason?: string;
  source?: CommandSource;
  coalesce_key?: string | null;
}

/** WebSocket text-frame command envelope (`WS /ws/session/{project_id}`, spec §10). */
export interface CommandMessage {
  op: string;
  cmd_id: string;
  base_rev: number;
  coalesce_key?: string;
  reason?: string;
  payload: Record<string, unknown>;
}

/** Tracks which compilation outputs require incremental recomputation. */
export interface DirtySet {
  full: boolean;
  camera_only: boolean;
  actor_ids: string[];
  prop_ids: string[];
  frame_range?: FrameRange | null;
  props_dirty: boolean;
  camera_dirty: boolean;
  qa_dirty: boolean;
}

export interface RigProfile {
  name: string;
  detect_patterns: string[];
  strip_suffix_regex: string | null;
  source_up_axis: 'Y' | 'Z';
  default_scale: number;
  joint_map: Record<Vref22JointName, string[]>;
  spine_split: Record<string, Record<string, number>>;
  twist_bones: Record<string, [string, number]>;
  is_rigid_flat: boolean;
}

export type LLMWireType =
  | 'openai_completion'
  | 'openai_response'
  | 'anthropic_message';

export type ThinkingMode = 'none' | 'max';

/** Redacted public model metadata from `GET /api/settings` (never contains tokens). */
export interface PublicLLMModel {
  model: string;
  llm_type: LLMWireType;
  base_url: string;
  max_output_tokens?: number | null;
  thinking?: ThinkingMode | null;
  is_default?: boolean;
}

export interface MissingClipRecord {
  id: number;
  query: string;
  category: string;
  pair_mode: boolean;
  count: number;
  suggested_prompt: string;
  source_prompt: string;
  created_at?: string;
  updated_at?: string;
}

export interface MotionSearchItem {
  clip_id: string;
  name: string;
  category: ActionCategory | string;
  tags: string[];
  summary_zh: string;
  summary_en: string;
  duration_frames: number;
  fps: number;
  motion_type: MotionType;
  displacement_xz: number;
  delta_yaw_deg: number;
  is_loopable: boolean;
  has_airtime: boolean;
  strike_candidates: number[];
  has_fingers: boolean;
  source_height_m: number;
  pair_id?: string | null;
  role?: 'attacker' | 'defender' | 'single' | null;
  score?: number;
}

export type ExportPassName =
  | 'color_clay'
  | 'true_grey'
  | 'depth'
  | 'normal'
  | 'id_mask'
  | 'pose_2d'
  | 'camera_json'
  | 'storyboard'
  | 'cuts_otio'
  | 'project_json';

export type RenderPassMode =
  | 'color_clay'
  | 'true_grey'
  | 'depth'
  | 'normal'
  | 'id_mask';

export type StudioMode = 'stage' | 'move' | 'shoot' | 'export';

export type SelectionTarget =
  | { kind: 'actor'; id: string }
  | { kind: 'joint'; actorId: string; joint: Vref22JointName; frame?: number }
  | { kind: 'prop'; id: string }
  | { kind: 'prop_event'; propId: string; eventIndex: number; eventId?: string }
  | { kind: 'beat'; id: string }
  | { kind: 'shot'; id: string }
  | { kind: 'pose_override'; id: string }
  | null;

export interface ExportRequestJob {
  job_id: string;
  project_id?: string;
  passes: ExportPassName[];
  width?: number;
  height?: number;
  output_dir?: string | null;
  requested_at?: string;
}

export interface ProjectSummary {
  id: string;
  name: string;
  rev: number;
  duration_frames: number;
  fps: number;
  source_prompt: string;
  updated_at?: string;
}

export interface AppSettings {
  models: PublicLLMModel[];
  default_model: string | null;
  thinking: ThinkingMode;
  default_export?: {
    width?: number;
    height?: number;
    bitrate_mbps?: number;
    passes?: ExportPassName[];
  };
}
