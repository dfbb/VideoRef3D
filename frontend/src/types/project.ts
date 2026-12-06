export const FPS = 24 as const;
export const DEFAULT_DURATION_FRAMES = 240 as const;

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

export const VREF22_PARENTS: readonly number[] = [
  -1, // 0: Hips
  0, // 1: Spine1
  1, // 2: Spine2
  2, // 3: Chest
  3, // 4: Neck1
  4, // 5: Head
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

export const VREF22_INDEX: Readonly<Record<Vref22JointName, number>> =
  Object.fromEntries(VREF22_JOINTS.map((name, idx) => [name, idx])) as Record<
    Vref22JointName,
    number
  >;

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

/** Exact 32 camera presets covering M1 core 12 + M2 expansion (spec §9.3 / plan Task 8). */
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

export const ACTOR_DEFAULT_COLORS = [
  '#E05A4F', // Red / Terracotta (Actor A)
  '#4A90D9', // Blue / Cobalt (Actor B)
  '#4FB286', // Sage / Emerald (Actor C)
  '#E6A23C', // Amber / Ochre (Actor D)
  '#9B6BD6', // Violet (Actor E)
  '#3FB8C4', // Teal (Actor F)
  '#D96BA0', // Rose (Actor G)
  '#9FA866', // Olive (Actor H)
] as const;

export const MANNEQUIN_IDS = [
  'kimodo-soma77',
  'Xbot',
  'ue5-manny',
  'soma-robot',
] as const;

export type MannequinId = (typeof MANNEQUIN_IDS)[number] | (string & {});

export type Vec3 = [number, number, number];
export type QuatXYZW = [number, number, number, number];

export const ERGONOMIC_PROPS: Readonly<Record<string, Vec3>> = {
  crate: [1.0, 0.9, 1.0],
  table: [1.6, 0.75, 0.8],
  bar: [2.4, 1.05, 0.6],
  chair: [0.5, 0.85, 0.5],
  pillar: [0.6, 3.0, 0.6],
  wall: [4.0, 2.8, 0.25],
  car: [4.4, 1.45, 1.85],
} as const;

/** Half-open integer 24 FPS frame interval `[start, end)` (`end > start`). */
export interface FrameRange {
  start: number;
  end: number;
}

export type PropEventType = 'attach_socket' | 'impulse' | 'keyframe';

export interface PropAttachSocketEvent {
  id?: string;
  kind: 'attach_socket';
  frames: FrameRange;
  actor_id: string;
  socket_joint: Vref22JointName;
  local_offset?: Vec3;
  local_rot_xyzw?: QuatXYZW;
  inherit_velocity?: boolean;
}

export interface PropImpulseEvent {
  id?: string;
  kind: 'impulse';
  trigger_frame: number;
  velocity_xyz: Vec3;
  angular_velocity_rad?: Vec3;
  restitution?: number;
  friction?: number;
  source_actor_id?: string | null;
}

export interface PropKeyframeEvent {
  id?: string;
  kind: 'keyframe';
  frame: number;
  position: Vec3;
  rot_xyzw: QuatXYZW;
  easing?: 'linear' | 'cubic_bezier' | 'step';
}

export type PropEvent =
  | PropAttachSocketEvent
  | PropImpulseEvent
  | PropKeyframeEvent;

export interface PropSpec {
  id: string;
  name: string;
  preset?: string | null;
  mode: 'static' | 'dynamic';
  size: Vec3;
  position: Vec3;
  rot_xyzw?: QuatXYZW;
  yaw_deg?: number;
  color?: string;
  mass_kg?: number;
  walkable?: boolean;
  relation?: string | null;
  target_id?: string | null;
  prop_events: PropEvent[];
}

export interface ActorSpawn {
  position: Vec3;
  yaw_deg: number;
  relation?: string | null;
  target_id?: string | null;
}

export interface ActorSpec {
  id: string;
  name: string;
  color: string;
  mannequin_id: MannequinId;
  height_m: number;
  spawn: ActorSpawn;
  numeric_id?: number;
}

export interface ContactSpec {
  hit_frame: number;
  bone_a: Vref22JointName;
  bone_b: Vref22JointName;
  hitstop_frames: number;
  impulse_shake: number;
}

export type MotionType = 'root_motion' | 'in_place';
export type HandPosePreset = 'fist' | 'open' | 'relaxed';

export interface ClipCandidate {
  clip_id: string;
  pair_id?: string | null;
  defender_clip_id?: string | null;
  role?: 'attacker' | 'defender' | 'single' | null;
  name?: string;
  category?: ActionCategory | string;
  score: number;
  duration_frames?: number;
  motion_type?: MotionType;
  summary_zh?: string;
  summary_en?: string;
  tags?: string[];
}

export type BeatResolutionStatus = 'matched' | 'placeholder' | 'manual';

export interface BeatResolution {
  clip_id: string;
  pair_id?: string | null;
  defender_clip_id?: string | null;
  score: number;
  status: BeatResolutionStatus;
  candidates_top5: ClipCandidate[];
  trim: [number, number];
  speed: number;
  hand_pose?: HandPosePreset;
}

export interface BeatSpec {
  id: string;
  frames: FrameRange;
  mode: 'single' | 'paired';
  actor_id?: string | null;
  attacker?: string | null;
  defender?: string | null;
  category: ActionCategory | string;
  query: string;
  tags: string[];
  waypoints_2d?: [number, number][];
  blend_frames?: number;
  contact?: ContactSpec | null;
  resolution?: BeatResolution | null;
}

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

export interface CameraRules {
  enforce_180_axis: boolean;
  axis_side?: 1 | -1;
  avoid_occlusion: boolean;
  max_angular_vel_deg_per_frame: number;
  default_lens_mm: number;
  sensor_height_mm?: number;
}

export interface BezierKeyframe {
  frame: number;
  value: number;
  handle_in: [number, number];
  handle_out: [number, number];
  interpolation?: 'bezier' | 'linear' | 'step';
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

export interface CameraCurve {
  shot_id: string;
  channels: Partial<Record<CameraCurveChannel, BezierKeyframe[]>>;
}

export interface ShotSpec {
  id: string;
  name?: string;
  frames: FrameRange;
  preset: CameraPreset | (string & {});
  focus_actors: string[];
  lens_mm: number;
  fov_deg?: number;
  roll_deg?: number;
  cross_axis_allowed: boolean;
  distance_m?: number;
  height_m?: number;
  orbit_deg?: number;
  shake_amount?: number;
  use_curve?: boolean;
  params?: Record<string, number | string | boolean>;
}

export interface LockEntry {
  path: string;
  reason?: string;
  locked_by?: string;
  locked_at?: string;
}

export type QASeverity = 'info' | 'warning' | 'error';

export interface QAIssue {
  code: string;
  severity: QASeverity;
  frame: number;
  actor_id?: string | null;
  prop_id?: string | null;
  shot_id?: string | null;
  beat_id?: string | null;
  value: number;
  threshold: number;
  auto_fixed: boolean;
  message: string;
  suggestion?: string | null;
}

export interface DefaultApplied {
  path: string;
  value: unknown;
  reason: string;
}

export interface StageSpec {
  props: PropSpec[];
  floor_size_m?: [number, number];
}

export interface CastSpec {
  actors: ActorSpec[];
}

export interface ProjectState {
  id?: string;
  name?: string;
  schema_version: string;
  rev: number;
  seed: number;
  fps: number;
  duration_frames: number;
  source_prompt: string;
  stage: StageSpec;
  cast: CastSpec;
  beats: BeatSpec[];
  manual_pose_overrides: ManualPoseOverride[];
  camera_rules: CameraRules;
  shots: ShotSpec[];
  camera_curves: Record<string, CameraCurve>;
  locks: LockEntry[];
  defaults_applied: DefaultApplied[];
}

export interface PatchOp {
  op: 'add' | 'replace' | 'remove' | 'set_lock';
  path: string;
  value?: unknown;
}

export interface CommandMessage {
  op: string;
  cmd_id: string;
  base_rev: number;
  coalesce_key?: string;
  reason?: string;
  payload: Record<string, unknown>;
}

export interface DirtySet {
  full_recompute?: boolean;
  camera_only: boolean;
  actor_ids: string[];
  prop_ids: string[];
  frame_range?: FrameRange | null;
  props_dirty?: boolean;
  camera_dirty?: boolean;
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

export type PropDisplayMode = 'solid' | 'wireframe' | 'ghost';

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
