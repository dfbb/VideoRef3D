import {
  ACTOR_DEFAULT_COLORS,
  DEFAULT_DURATION_FRAMES,
  FPS,
  SCHEMA_VERSION,
  type ActorSpec,
  type BeatSpec,
  type BezierKeyframe,
  type CameraCurve,
  type CameraCurveChannel,
  type LockEntry,
  type ManualPoseOverride,
  type PatchOp,
  type ProjectState,
  type PropSpec,
  type QuatXYZW,
  type ShotSpec,
  type Vec3,
} from '../types/project';
import type { FrameBuffer } from '../net/vrf1';
import { filterLockedOps } from '../store/studioStore';
import { resolveCameraRow } from '../export/projection';

export type DispatchPatchFn = (
  ops: PatchOp[],
  options?: { coalesceKey?: string; reason?: string; throttled?: boolean },
) => void;

export type ToggleLockFn = (path: string, reason?: string) => void;

export const CAMERA_CURVE_CHANNELS: readonly {
  key: CameraCurveChannel;
  label: string;
  color: string;
  unit: string;
  min: number;
  max: number;
}[] = [
  { key: 'pos_x', label: 'Pos X', color: '#f87171', unit: 'm', min: -12, max: 12 },
  { key: 'pos_y', label: 'Pos Y', color: '#4ade80', unit: 'm', min: 0.1, max: 10 },
  { key: 'pos_z', label: 'Pos Z', color: '#60a5fa', unit: 'm', min: -12, max: 12 },
  { key: 'target_x', label: 'Tgt X', color: '#fca5a5', unit: 'm', min: -10, max: 10 },
  { key: 'target_y', label: 'Tgt Y', color: '#86efac', unit: 'm', min: 0, max: 6 },
  { key: 'target_z', label: 'Tgt Z', color: '#93c5fd', unit: 'm', min: -10, max: 10 },
  { key: 'lens_mm', label: 'Lens', color: '#fbbf24', unit: 'mm', min: 14, max: 135 },
  { key: 'roll_deg', label: 'Roll', color: '#c084fc', unit: '°', min: -45, max: 45 },
] as const;

let idCounter = 1;
export function makeId(prefix: string): string {
  idCounter += 1;
  return `${prefix}_${Date.now().toString(36).slice(-4)}${idCounter.toString(36)}`;
}

export function formatTimecode(frame: number, fps: number = FPS): string {
  const safeFps = Math.max(1, Math.round(fps || FPS));
  const f = Math.max(0, Math.round(frame));
  const ff = f % safeFps;
  const totalSec = Math.floor(f / safeFps);
  const ss = totalSec % 60;
  const mm = Math.floor(totalSec / 60);
  return `${String(mm).padStart(2, '0')}:${String(ss).padStart(2, '0')}:${String(ff).padStart(2, '0')}`;
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function yawDegToQuatXYZW(yawDeg: number): QuatXYZW {
  const half = ((yawDeg * Math.PI) / 180) * 0.5;
  return [0, Math.sin(half), 0, Math.cos(half)];
}

export function poseOverrideLockPath(ov: Pick<ManualPoseOverride, 'actor_id' | 'joint' | 'frame'>): string {
  return `pose.${ov.actor_id}.${ov.joint}@${Math.round(ov.frame)}`;
}

export function isExactPathLocked(path: string, locks: readonly LockEntry[]): boolean {
  const target = path.trim();
  return locks.some((l) => l.path.trim() === target);
}

export function makeDemoProject(): ProjectState {
  return {
    id: 'demo_duel',
    name: 'Demo — Crate Alley Duel (Offline)',
    schema_version: SCHEMA_VERSION,
    rev: 1,
    seed: 42,
    fps: FPS,
    duration_frames: DEFAULT_DURATION_FRAMES,
    source_prompt: '红蓝两名武者绕过中央木箱疾步逼近，中段右勾拳对拼带3帧顿帧，随后低机位快速环绕收尾。',
    stage: {
      floor_y: 0,
      bounds_xz: [12, 12],
      props: [
        {
          id: 'prop_crate_1',
          label: 'Supply Crate',
          kind: 'crate',
          size: [1.0, 0.9, 1.0],
          position: [0, 0.45, -1.6],
          rotation_xyzw: [0, 0, 0, 1],
          yaw_deg: 0,
          color: '#71717a',
          display_mode: 'solid',
          mode: 'dynamic',
          walkable_top: true,
          prop_events: [
            {
              id: 'ev_kick_1',
              kind: 'impulse',
              frame: 148,
              velocity_xyz: [2.4, 1.8, -1.6],
              angular_velocity_xyz: [0.5, 1.4, -0.8],
              restitution: 0.3,
              friction: 0.65,
            },
          ],
        },
        {
          id: 'prop_pillar_1',
          label: 'Concrete Pillar',
          kind: 'pillar',
          size: [0.6, 3.0, 0.6],
          position: [-3.2, 1.5, -2.5],
          rotation_xyzw: [0, 0, 0, 1],
          yaw_deg: 0,
          color: '#52525b',
          display_mode: 'solid',
          mode: 'static',
          walkable_top: false,
          prop_events: [],
        },
      ],
    },
    cast: [
      {
        id: 'actor_a',
        name: 'Actor A (Red)',
        color: ACTOR_DEFAULT_COLORS[0],
        mannequin_id: 'kimodo-soma77',
        height_m: 1.76,
        spawn: { position: [-1.4, 0, 0.1], yaw_deg: 90 },
        hand_pose: 'fist',
      },
      {
        id: 'actor_b',
        name: 'Actor B (Blue)',
        color: ACTOR_DEFAULT_COLORS[1],
        mannequin_id: 'kimodo-soma77',
        height_m: 1.78,
        spawn: { position: [1.4, 0, -0.1], yaw_deg: -90 },
        hand_pose: 'relaxed',
      },
    ],
    beats: [
      {
        id: 'b1_rush',
        frames: { start: 0, end: 72 },
        mode: 'single',
        actor_id: 'actor_a',
        category: 'locomotion',
        query: 'fast combat rush forward',
        tags: ['rush', 'combat', 'step'],
        waypoints_2d: [[-1.4, 0.1], [-0.55, 0.05]],
        blend_in_frames: 6,
        hand_pose: 'fist',
        resolution: {
          clip_id: 'starter_rush_01',
          score: 0.89,
          status: 'matched',
          trim_start: 0,
          trim_end: null,
          speed: 1.0,
          candidates_top5: [
            {
              clip_id: 'starter_rush_01',
              score: 0.89,
              title: 'Combat Rush Forward',
              category: 'locomotion',
              duration_frames: 64,
              motion_type: 'root_motion',
              tags: ['rush', 'forward'],
            },
            {
              clip_id: 'starter_dash_02',
              score: 0.78,
              title: 'Low Guard Dash Step',
              category: 'locomotion',
              duration_frames: 48,
              motion_type: 'in_place',
              tags: ['dash', 'guard'],
            },
          ],
        },
      },
      {
        id: 'b1_guard',
        frames: { start: 0, end: 72 },
        mode: 'single',
        actor_id: 'actor_b',
        category: 'combat_block',
        query: 'defensive boxing guard idle',
        tags: ['guard', 'ready'],
        waypoints_2d: [[1.4, -0.1], [0.65, -0.05]],
        blend_in_frames: 6,
        hand_pose: 'fist',
        resolution: {
          clip_id: 'starter_guard_01',
          score: 0.84,
          status: 'matched',
          trim_start: 0,
          trim_end: null,
          speed: 1.0,
          candidates_top5: [],
        },
      },
      {
        id: 'b2_clash',
        frames: { start: 72, end: 168 },
        mode: 'paired',
        attacker: 'actor_a',
        defender: 'actor_b',
        category: 'paired_strike',
        query: 'right hook strike blocked and countered',
        tags: ['punch', 'hook', 'paired'],
        waypoints_2d: [],
        blend_in_frames: 6,
        hand_pose: 'fist',
        contact: {
          hit_frame: 118,
          bone_a: 'RightHand',
          bone_b: 'Chest',
          hitstop_frames: 3,
          impulse_shake: 0.3,
          target_dist_m: 0.08,
        },
        resolution: {
          clip_id: 'starter_hook_a',
          partner_clip_id: 'starter_hook_b',
          pair_id: 'pair_hook_01',
          score: 0.91,
          status: 'matched',
          trim_start: 0,
          trim_end: null,
          speed: 1.0,
          candidates_top5: [
            {
              clip_id: 'starter_hook_a',
              pair_id: 'pair_hook_01',
              score: 0.91,
              title: 'Paired Right Hook Clash',
              category: 'paired_strike',
              duration_frames: 96,
              motion_type: 'root_motion',
              tags: ['paired', 'hook'],
            },
            {
              clip_id: 'starter_cross_a',
              pair_id: 'pair_cross_02',
              score: 0.74,
              title: 'Paired Straight Cross Parry',
              category: 'paired_strike',
              duration_frames: 84,
              motion_type: 'root_motion',
              tags: ['paired', 'cross'],
            },
          ],
        },
      },
      {
        id: 'b3_kick',
        frames: { start: 168, end: 240 },
        mode: 'single',
        actor_id: 'actor_b',
        category: 'combat_kick',
        query: 'spinning back kick follow-through',
        tags: ['kick', 'spin'],
        waypoints_2d: [],
        blend_in_frames: 6,
        resolution: {
          clip_id: null,
          score: 0.32,
          status: 'placeholder',
          trim_start: 0,
          trim_end: null,
          speed: 1.0,
          candidates_top5: [],
        },
      },
    ],
    manual_pose_overrides: [],
    camera_rules: {
      enforce_180_axis: true,
      axis_side: 1,
      avoid_occlusion: true,
      max_angular_vel_deg_per_frame: 12,
      default_lens_mm: 35,
      sensor_height_mm: 24,
    },
    shots: [
      {
        id: 's1',
        frames: { start: 0, end: 72 },
        preset: 'low_angle_dolly_in',
        subject_ids: ['actor_a', 'actor_b'],
        lens_mm: 35,
        distance_m: 4.6,
        height_m: 1.35,
        azimuth_deg: -18,
        roll_deg: 0,
        shake_intensity: 0.05,
        cross_axis_allowed: false,
        use_curve: false,
        notes: 'Opening establishing push-in',
      },
      {
        id: 's2',
        frames: { start: 72, end: 168 },
        preset: 'fast_orbit',
        subject_ids: ['actor_a', 'actor_b'],
        lens_mm: 50,
        distance_m: 3.4,
        height_m: 1.45,
        azimuth_deg: 16,
        roll_deg: 4,
        shake_intensity: 0.18,
        cross_axis_allowed: false,
        use_curve: false,
        notes: 'Impact orbit on clash',
      },
      {
        id: 's3',
        frames: { start: 168, end: 240 },
        preset: 'over_the_shoulder',
        subject_ids: ['actor_b', 'actor_a'],
        lens_mm: 42,
        distance_m: 3.2,
        height_m: 1.55,
        azimuth_deg: 32,
        roll_deg: -2,
        shake_intensity: 0.08,
        cross_axis_allowed: false,
        use_curve: false,
        notes: 'Counter kick OTS',
      },
    ],
    camera_curves: {},
    locks: [],
    defaults_applied: [],
  };
}

/** Creates an editable 3-keyframe `CameraCurve` sampled from the current shot frames. */
export function createDefaultCameraCurve(
  shot: ShotSpec,
  project: ProjectState,
  frameBuffer: FrameBuffer | null,
): CameraCurve {
  const start = Math.max(0, Math.round(shot.frames.start));
  const end = Math.max(start + 1, Math.round(shot.frames.end) - 1);
  const mid = Math.round((start + end) / 2);
  const sampleFrames = start === end ? [start] : mid === start || mid === end ? [start, end] : [start, mid, end];
  const sensorH = project.camera_rules.sensor_height_mm || 24;

  const samples = sampleFrames.map((f) => {
    const row = resolveCameraRow(project, frameBuffer, f);
    const fovRad = (Math.max(8, Math.min(120, row[6] || 39.6)) * Math.PI) / 180;
    const lensMm = sensorH / (2 * Math.tan(fovRad / 2));
    return {
      frame: f,
      pos_x: Number(row[0].toFixed(3)),
      pos_y: Number(row[1].toFixed(3)),
      pos_z: Number(row[2].toFixed(3)),
      target_x: Number(row[3].toFixed(3)),
      target_y: Number(row[4].toFixed(3)),
      target_z: Number(row[5].toFixed(3)),
      lens_mm: Number(Math.max(12, Math.min(150, lensMm)).toFixed(1)),
      roll_deg: Number((row[7] || shot.roll_deg || 0).toFixed(2)),
    };
  });

  const buildChannel = (ch: CameraCurveChannel): BezierKeyframe[] =>
    samples.map((s, idx) => {
      const prevF = idx > 0 ? samples[idx - 1].frame : s.frame;
      const nextF = idx < samples.length - 1 ? samples[idx + 1].frame : s.frame;
      const dtIn = idx > 0 ? -(s.frame - prevF) * 0.33 : -4;
      const dtOut = idx < samples.length - 1 ? (nextF - s.frame) * 0.33 : 4;
      return {
        frame: s.frame,
        value: s[ch],
        in_tangent: [Number(dtIn.toFixed(2)), 0],
        out_tangent: [Number(dtOut.toFixed(2)), 0],
      };
    });

  return {
    shot_id: shot.id,
    pos_x: buildChannel('pos_x'),
    pos_y: buildChannel('pos_y'),
    pos_z: buildChannel('pos_z'),
    target_x: buildChannel('target_x'),
    target_y: buildChannel('target_y'),
    target_z: buildChannel('target_z'),
    lens_mm: buildChannel('lens_mm'),
    roll_deg: buildChannel('roll_deg'),
  };
}

/** Evaluates a sorted `BezierKeyframe[]` scalar channel at continuous `frame` via Newton solve. */
export function sampleBezierChannel(keys: readonly BezierKeyframe[], frame: number): number {
  if (keys.length === 0) return 0;
  const sorted = [...keys].sort((a, b) => a.frame - b.frame);
  if (frame <= sorted[0].frame) return sorted[0].value;
  if (frame >= sorted[sorted.length - 1].frame) return sorted[sorted.length - 1].value;

  for (let i = 0; i < sorted.length - 1; i++) {
    const k0 = sorted[i];
    const k1 = sorted[i + 1];
    if (frame < k0.frame || frame > k1.frame) continue;
    const span = Math.max(1e-6, k1.frame - k0.frame);
    const x0 = k0.frame;
    const x1 = k0.frame + Math.max(0, Math.min(span, k0.out_tangent[0]));
    const x2 = k1.frame + Math.min(0, Math.max(-span, k1.in_tangent[0]));
    const x3 = k1.frame;

    const y0 = k0.value;
    const y1 = k0.value + k0.out_tangent[1];
    const y2 = k1.value + k1.in_tangent[1];
    const y3 = k1.value;

    let t = (frame - x0) / span;
    for (let iter = 0; iter < 6; iter++) {
      const mt = 1 - t;
      const bx = mt * mt * mt * x0 + 3 * mt * mt * t * x1 + 3 * mt * t * t * x2 + t * t * t * x3;
      const dbx =
        3 * mt * mt * (x1 - x0) + 6 * mt * t * (x2 - x1) + 3 * t * t * (x3 - x2);
      const err = bx - frame;
      if (Math.abs(err) < 1e-4 || Math.abs(dbx) < 1e-6) break;
      t = Math.max(0, Math.min(1, t - err / dbx));
    }
    const mt = 1 - t;
    return mt * mt * mt * y0 + 3 * mt * mt * t * y1 + 3 * mt * t * t * y2 + t * t * t * y3;
  }
  return sorted[sorted.length - 1].value;
}

function setNestedField(obj: Record<string, unknown>, parts: string[], value: unknown): void {
  let cursor = obj;
  for (let i = 0; i < parts.length - 1; i++) {
    const key = parts[i];
    const next = cursor[key];
    if (next && typeof next === 'object') {
      cursor = next as Record<string, unknown>;
    } else {
      const created: Record<string, unknown> = {};
      cursor[key] = created;
      cursor = created;
    }
  }
  cursor[parts[parts.length - 1]] = value;
}

/**
 * Local immutable patch interpreter used for offline/demo interaction and immediate
 * responsive preview while waiting for server `state_sync`. Honors `filterLockedOps`.
 */
export function applyLocalPatchOps(
  project: ProjectState,
  ops: readonly PatchOp[],
): { next: ProjectState; skippedLocked: string[]; applied: number } {
  const { allowed, skippedLocked } = filterLockedOps(ops, project.locks);
  if (allowed.length === 0) {
    return { next: project, skippedLocked, applied: 0 };
  }

  const next = structuredClone(project);
  let applied = 0;

  for (const op of allowed) {
    const path = op.path.trim();
    const parts = path.split('.');
    if (parts.length === 0) continue;

    // stage.props / stage.prop.<id>
    if (parts[0] === 'stage' && (parts[1] === 'prop' || parts[1] === 'props')) {
      const propId = parts[2];
      if (!propId && op.op === 'add' && op.value && typeof op.value === 'object') {
        next.stage.props.push(op.value as PropSpec);
        applied++;
        continue;
      }
      if (propId) {
        const idx = next.stage.props.findIndex((p) => p.id === propId);
        if (parts.length === 3) {
          if (op.op === 'remove') {
            if (idx >= 0) {
              next.stage.props.splice(idx, 1);
              applied++;
            }
          } else if (op.value && typeof op.value === 'object') {
            if (idx >= 0) next.stage.props[idx] = op.value as PropSpec;
            else next.stage.props.push(op.value as PropSpec);
            applied++;
          }
        } else if (idx >= 0) {
          setNestedField(next.stage.props[idx] as unknown as Record<string, unknown>, parts.slice(3), op.value);
          applied++;
        }
      }
      continue;
    }

    // cast.<actorId>
    if (parts[0] === 'cast') {
      const actorId = parts[1];
      if (!actorId && op.op === 'add' && op.value && typeof op.value === 'object') {
        next.cast.push(op.value as ActorSpec);
        applied++;
        continue;
      }
      if (actorId) {
        const idx = next.cast.findIndex((a) => a.id === actorId);
        if (parts.length === 2) {
          if (op.op === 'remove') {
            if (idx >= 0) {
              next.cast.splice(idx, 1);
              applied++;
            }
          } else if (op.value && typeof op.value === 'object') {
            if (idx >= 0) next.cast[idx] = op.value as ActorSpec;
            else next.cast.push(op.value as ActorSpec);
            applied++;
          }
        } else if (idx >= 0) {
          setNestedField(next.cast[idx] as unknown as Record<string, unknown>, parts.slice(2), op.value);
          applied++;
        }
      }
      continue;
    }

    // beat.<beatId> / beats
    if (parts[0] === 'beat' || parts[0] === 'beats') {
      const beatId = parts[1];
      if (!beatId && op.op === 'add' && op.value && typeof op.value === 'object') {
        next.beats.push(op.value as BeatSpec);
        applied++;
        continue;
      }
      if (beatId) {
        const idx = next.beats.findIndex((b) => b.id === beatId);
        if (parts.length === 2) {
          if (op.op === 'remove') {
            if (idx >= 0) {
              next.beats.splice(idx, 1);
              applied++;
            }
          } else if (op.value && typeof op.value === 'object') {
            if (idx >= 0) next.beats[idx] = op.value as BeatSpec;
            else next.beats.push(op.value as BeatSpec);
            applied++;
          }
        } else if (idx >= 0) {
          if (parts[2] === 'clip' && parts.length === 3 && op.value && typeof op.value === 'object') {
            next.beats[idx].resolution = {
              ...(next.beats[idx].resolution ?? {
                clip_id: null,
                score: 1,
                status: 'manual',
                candidates_top5: [],
                trim_start: 0,
                trim_end: null,
                speed: 1,
              }),
              ...(op.value as Partial<NonNullable<BeatSpec['resolution']>>),
            };
          } else {
            setNestedField(next.beats[idx] as unknown as Record<string, unknown>, parts.slice(2), op.value);
          }
          applied++;
        }
      }
      continue;
    }

    // shot.<shotId> / shots
    if (parts[0] === 'shot' || parts[0] === 'shots') {
      const shotId = parts[1];
      if (!shotId && op.op === 'add' && op.value && typeof op.value === 'object') {
        next.shots.push(op.value as ShotSpec);
        applied++;
        continue;
      }
      if (shotId) {
        const idx = next.shots.findIndex((s) => s.id === shotId);
        if (parts.length === 2) {
          if (op.op === 'remove') {
            if (idx >= 0) {
              next.shots.splice(idx, 1);
              delete next.camera_curves[shotId];
              applied++;
            }
          } else if (op.value && typeof op.value === 'object') {
            if (idx >= 0) next.shots[idx] = op.value as ShotSpec;
            else next.shots.push(op.value as ShotSpec);
            applied++;
          }
        } else if (idx >= 0) {
          setNestedField(next.shots[idx] as unknown as Record<string, unknown>, parts.slice(2), op.value);
          applied++;
        }
      }
      continue;
    }

    // camera_curve.<shotId>[.<channel>]
    if (parts[0] === 'camera_curve' || parts[0] === 'camera_curves') {
      const shotId = parts[1];
      if (shotId) {
        if (parts.length === 2) {
          if (op.op === 'remove') {
            delete next.camera_curves[shotId];
            applied++;
          } else if (op.value && typeof op.value === 'object') {
            next.camera_curves[shotId] = op.value as CameraCurve;
            applied++;
          }
        } else if (next.camera_curves[shotId]) {
          setNestedField(
            next.camera_curves[shotId] as unknown as Record<string, unknown>,
            parts.slice(2),
            op.value,
          );
          applied++;
        }
      }
      continue;
    }

    // pose.<actor>.<joint>@<frame> or manual_pose_overrides[.<id>]
    if (parts[0] === 'pose' || parts[0] === 'manual_pose_overrides') {
      if (op.op === 'remove') {
        const targetId = parts[1];
        const before = next.manual_pose_overrides.length;
        next.manual_pose_overrides = next.manual_pose_overrides.filter(
          (ov) => ov.id !== targetId && poseOverrideLockPath(ov) !== path,
        );
        if (next.manual_pose_overrides.length !== before) applied++;
      } else if (op.value && typeof op.value === 'object') {
        const incoming = op.value as ManualPoseOverride;
        const idx = next.manual_pose_overrides.findIndex(
          (ov) =>
            ov.id === incoming.id ||
            (ov.actor_id === incoming.actor_id &&
              ov.joint === incoming.joint &&
              ov.frame === incoming.frame),
        );
        if (idx >= 0) next.manual_pose_overrides[idx] = incoming;
        else next.manual_pose_overrides.push(incoming);
        applied++;
      } else if (parts[0] === 'manual_pose_overrides' && parts.length >= 3) {
        const idx = next.manual_pose_overrides.findIndex((ov) => ov.id === parts[1]);
        if (idx >= 0) {
          setNestedField(
            next.manual_pose_overrides[idx] as unknown as Record<string, unknown>,
            parts.slice(2),
            op.value,
          );
          applied++;
        }
      }
      continue;
    }

    // camera_rules.*
    if (parts[0] === 'camera_rules') {
      if (parts.length === 1 && op.value && typeof op.value === 'object') {
        next.camera_rules = op.value as ProjectState['camera_rules'];
      } else {
        setNestedField(next.camera_rules as unknown as Record<string, unknown>, parts.slice(1), op.value);
      }
      applied++;
      continue;
    }

    // locks
    if (parts[0] === 'locks') {
      if (op.op === 'replace' || op.op === 'set') {
        if (Array.isArray(op.value)) {
          next.locks = op.value as LockEntry[];
          applied++;
        }
      } else if (op.op === 'add' && op.value && typeof op.value === 'object') {
        const entry = op.value as LockEntry;
        if (!next.locks.some((l) => l.path === entry.path)) {
          next.locks.push(entry);
          applied++;
        }
      } else if (op.op === 'remove') {
        const targetPath = typeof op.value === 'string' ? op.value : parts.slice(1).join('.');
        next.locks = next.locks.filter((l) => l.path !== targetPath);
        applied++;
      }
      continue;
    }

    // Top-level scalar fields
    if (parts.length === 1 && (parts[0] === 'name' || parts[0] === 'source_prompt' || parts[0] === 'seed')) {
      (next as unknown as Record<string, unknown>)[parts[0]] = op.value;
      applied++;
    }
  }

  if (applied > 0) {
    next.rev += 1;
  }
  return { next, skippedLocked, applied };
}

export function roundVec3(v: Vec3, digits = 3): Vec3 {
  const m = Math.pow(10, digits);
  return [
    Math.round(v[0] * m) / m,
    Math.round(v[1] * m) / m,
    Math.round(v[2] * m) / m,
  ];
}
