import {
  DEFAULT_DURATION_FRAMES,
  FPS,
  VREF22_CANONICAL_HEIGHT_M,
  VREF22_HIP_HEIGHT_M,
  VREF22_JOINTS,
  VREF22_PARENTS,
  VREF22_REST_OFFSETS,
  type ActorSpec,
  type ProjectState,
  type QuatXYZW,
  type ShotSpec,
  type Vec3,
  type Vref22JointName,
} from '../types/project';
import type { FrameBuffer } from '../net/vrf1';
import {
  quatFromAxisAngle,
  quatMultiply,
  quatNormalize,
  quatRotateVec3,
} from '../viewport/mannequinMath';

export interface CameraMatrices {
  /** 3x3 OpenCV camera intrinsics (square pixels, top-left origin, +u right, +v down). */
  K: number[][];
  /** 4x4 world-to-camera extrinsics mapping Y-up world coordinates into OpenCV camera space (+X right, +Y down, +Z forward). */
  w2c: number[][];
}

export interface CameraJsonFrame {
  frame: number;
  shot_id: string | null;
  shot_idx: number;
  position: Vec3;
  target: Vec3;
  fov_deg: number;
  roll_deg: number;
  shake_xy: [number, number];
  K: number[][];
  w2c: number[][];
}

export interface CameraJsonDocument {
  schema_version: string;
  project_id: string;
  rev: number;
  fps: number;
  duration_frames: number;
  width: number;
  height: number;
  convention: 'opencv';
  frames: CameraJsonFrame[];
}

export interface Pose2DActorFrame {
  actor_id: string;
  name: string;
  color: string;
  /** Length-22 array of `[u, v, z_cam]` entries aligned with `VREF22_JOINTS`. */
  keypoints: Array<[number, number, number]>;
  visible: boolean[];
}

export interface Pose2DFrame {
  frame: number;
  actors: Record<string, Pose2DActorFrame>;
}

export interface Pose2DJsonDocument {
  schema_version: string;
  project_id: string;
  rev: number;
  fps: number;
  duration_frames: number;
  width: number;
  height: number;
  convention: 'opencv';
  joint_names: Vref22JointName[];
  parents: number[];
  frames: Pose2DFrame[];
}

export interface OtioRationalTime {
  OTIO_SCHEMA: 'RationalTime.1';
  value: number;
  rate: number;
}

export interface OtioTimeRange {
  OTIO_SCHEMA: 'TimeRange.1';
  start_time: OtioRationalTime;
  duration: OtioRationalTime;
}

export interface OtioClip {
  OTIO_SCHEMA: 'Clip.1';
  name: string;
  source_range: OtioTimeRange;
  media_reference: {
    OTIO_SCHEMA: 'ExternalReference.1';
    target_url: string;
    available_range: OtioTimeRange;
  };
  metadata: Record<string, unknown>;
}

export interface OtioTrack {
  OTIO_SCHEMA: 'Track.1';
  name: string;
  kind: 'Video';
  children: OtioClip[];
  metadata: Record<string, unknown>;
}

export interface OtioTimeline {
  OTIO_SCHEMA: 'Timeline.1';
  name: string;
  global_start_time: OtioRationalTime;
  tracks: {
    OTIO_SCHEMA: 'Stack.1';
    name: string;
    children: OtioTrack[];
    metadata: Record<string, unknown>;
  };
  metadata: Record<string, unknown>;
}

function dot3(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross3(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function normalize3(v: Vec3, fallback: Vec3): Vec3 {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (!Number.isFinite(len) || len < 1e-8) return [fallback[0], fallback[1], fallback[2]];
  return [v[0] / len, v[1] / len, v[2] / len];
}

export function computeVerticalFovDeg(lensMm: number, sensorHeightMm = 24): number {
  const safeLens = Math.max(8, Number.isFinite(lensMm) && lensMm > 0 ? lensMm : 35);
  const safeSensor = Math.max(4, Number.isFinite(sensorHeightMm) && sensorHeightMm > 0 ? sensorHeightMm : 24);
  return (2 * Math.atan(safeSensor / (2 * safeLens)) * 180) / Math.PI;
}

export function clampFovDeg(fovDeg: number): number {
  return Number.isFinite(fovDeg) && fovDeg >= 8 && fovDeg <= 120 ? fovDeg : 39.6;
}

/**
 * Computes exact OpenCV camera intrinsics `K (3x3)` and extrinsics `w2c (4x4)`
 * matching Three.js right-handed Y-up `PerspectiveCamera.lookAt` + local `rotateZ(roll)`.
 *
 * `camRow` layout (`VRF1_CAMERA_STRIDE = 10`):
 * `[px, py, pz, tx, ty, tz, fov_deg, roll_deg, shake_x, shake_y]`
 *
 * Pixel convention: top-left `(0, 0)`, `+u` right, `+v` down, OpenCV camera looks down `+Z`.
 */
export function computeCameraMatrices(
  camRow: ArrayLike<number>,
  width: number,
  height: number,
): CameraMatrices {
  const w = Math.max(1, width);
  const h = Math.max(1, height);

  const px = Number(camRow[0] ?? 0);
  const py = Number(camRow[1] ?? 1.5);
  const pz = Number(camRow[2] ?? 4.5);
  const tx = Number(camRow[3] ?? 0);
  const ty = Number(camRow[4] ?? 1.0);
  const tz = Number(camRow[5] ?? 0);
  const fovDeg = clampFovDeg(Number(camRow[6] ?? 39.6));
  const rollDeg = Number.isFinite(camRow[7]) ? Number(camRow[7]) : 0;
  const shakeX = Number.isFinite(camRow[8]) ? Number(camRow[8]) : 0;
  const shakeY = Number.isFinite(camRow[9]) ? Number(camRow[9]) : 0;

  const pos: Vec3 = [px, py, pz];
  const lookTarget: Vec3 = [tx + shakeX, ty + shakeY, tz];

  // Three.js camera looks along -zGl, so +zGl points from target toward camera
  let zGl = normalize3(
    [pos[0] - lookTarget[0], pos[1] - lookTarget[1], pos[2] - lookTarget[2]],
    [0, 0, 1],
  );
  const upWorld: Vec3 = [0, 1, 0];
  let xGlRaw = cross3(upWorld, zGl);
  if (Math.hypot(xGlRaw[0], xGlRaw[1], xGlRaw[2]) < 1e-8) {
    // Match Three.js Matrix4.lookAt collinear fallback
    zGl = normalize3([zGl[0], zGl[1], zGl[2] + 1e-4], [0, 0, 1]);
    xGlRaw = cross3(upWorld, zGl);
  }
  let xGl = normalize3(xGlRaw, [1, 0, 0]);
  let yGl = normalize3(cross3(zGl, xGl), [0, 1, 0]);

  // Apply local rotateZ(rollDeg) around +zGl (matches shotCamera.rotateZ)
  if (Math.abs(rollDeg) > 1e-4) {
    const rollRad = (rollDeg * Math.PI) / 180;
    const c = Math.cos(rollRad);
    const s = Math.sin(rollRad);
    const rx: Vec3 = [
      c * xGl[0] + s * yGl[0],
      c * xGl[1] + s * yGl[1],
      c * xGl[2] + s * yGl[2],
    ];
    const ry: Vec3 = [
      -s * xGl[0] + c * yGl[0],
      -s * xGl[1] + c * yGl[1],
      -s * xGl[2] + c * yGl[2],
    ];
    xGl = rx;
    yGl = ry;
  }

  // Convert OpenGL camera frame (+X right, +Y up, -Z forward)
  // to OpenCV camera frame (+X right, +Y down, +Z forward)
  const xCv: Vec3 = xGl;
  const yCv: Vec3 = [-yGl[0], -yGl[1], -yGl[2]];
  const zCv: Vec3 = [-zGl[0], -zGl[1], -zGl[2]];

  const w2c: number[][] = [
    [xCv[0], xCv[1], xCv[2], -dot3(xCv, pos)],
    [yCv[0], yCv[1], yCv[2], -dot3(yCv, pos)],
    [zCv[0], zCv[1], zCv[2], -dot3(zCv, pos)],
    [0, 0, 0, 1],
  ];

  const halfFovRad = (fovDeg * Math.PI) / 360;
  const fy = (h * 0.5) / Math.tan(halfFovRad);
  const fx = fy; // square pixels, matches Three.js PerspectiveCamera(fov, w / h)
  const cx = w * 0.5;
  const cy = h * 0.5;

  const K: number[][] = [
    [fx, 0, cx],
    [0, fy, cy],
    [0, 0, 1],
  ];

  return { K, w2c };
}

/**
 * Projects a 3D world-space point into OpenCV pixel coordinates `[u, v, z_cam]`.
 * `z_cam > 0` means strictly in front of the camera.
 */
export function projectPoint2D(
  point3d: Vec3,
  K: number[][],
  w2c: number[][],
): [number, number, number] {
  const [x, y, z] = point3d;
  const xc = w2c[0][0] * x + w2c[0][1] * y + w2c[0][2] * z + w2c[0][3];
  const yc = w2c[1][0] * x + w2c[1][1] * y + w2c[1][2] * z + w2c[1][3];
  const zc = w2c[2][0] * x + w2c[2][1] * y + w2c[2][2] * z + w2c[2][3];
  const denom = Math.abs(zc) < 1e-8 ? (zc >= 0 ? 1e-8 : -1e-8) : zc;
  const u = (K[0][0] * xc + K[0][1] * yc) / denom + K[0][2];
  const v = (K[1][0] * xc + K[1][1] * yc) / denom + K[1][2];
  return [u, v, zc];
}

function findActiveShot(
  project: ProjectState,
  frame: number,
): { shot: ShotSpec | null; index: number } {
  for (let i = 0; i < project.shots.length; i++) {
    const s = project.shots[i];
    if (frame >= s.frames.start && frame < s.frames.end) {
      return { shot: s, index: i };
    }
  }
  if (project.shots.length > 0) {
    const lastIdx = project.shots.length - 1;
    return { shot: project.shots[lastIdx], index: lastIdx };
  }
  return { shot: null, index: 0 };
}

/**
 * Reads the compiled 10-float camera row for `frame` from `frameBuffer`,
 * falling back to the active `ShotSpec` heuristic matching `SceneController.updateShotCamera`.
 */
export function resolveCameraRow(
  project: ProjectState,
  frameBuffer: FrameBuffer | null,
  frame: number,
): Float32Array {
  const camBuf = frameBuffer?.getCamera(frame) ?? null;
  if (camBuf && camBuf.length >= 10) {
    return camBuf;
  }

  const { shot } = findActiveShot(project, frame);
  const sensorH = project.camera_rules.sensor_height_mm ?? 24;
  const lensMm = shot?.lens_mm ?? project.camera_rules.default_lens_mm ?? 35;
  const fovDeg = computeVerticalFovDeg(lensMm, sensorH);

  const subjectIds =
    shot && shot.subject_ids.length > 0
      ? shot.subject_ids
      : project.cast.map((a) => a.id);

  let cx = 0;
  let cy = 0;
  let cz = 0;
  let count = 0;

  for (const id of subjectIds) {
    const idx = project.cast.findIndex((a) => a.id === id);
    if (idx < 0) continue;
    const actor = project.cast[idx];
    const root = frameBuffer?.getActorRoot(idx, frame) ?? null;
    if (root && (frameBuffer?.rev ?? 0) > 0) {
      cx += root[0];
      cy += root[1];
      cz += root[2];
    } else {
      const scale = (actor.height_m || VREF22_CANONICAL_HEIGHT_M) / VREF22_CANONICAL_HEIGHT_M;
      cx += actor.spawn.position[0];
      cy += actor.spawn.position[1] + VREF22_HIP_HEIGHT_M * scale;
      cz += actor.spawn.position[2];
    }
    count += 1;
  }

  const tx = count > 0 ? cx / count : 0;
  const ty = count > 0 ? cy / count : 1.0;
  const tz = count > 0 ? cz / count : 0;

  const dist = shot?.distance_m ?? 4.2;
  const height = shot?.height_m ?? 1.5;
  const azRad = ((shot?.azimuth_deg ?? 0) * Math.PI) / 180;
  const side = project.camera_rules.axis_side ?? 1;

  return new Float32Array([
    tx + Math.sin(azRad) * dist,
    height,
    tz + Math.cos(azRad) * dist * side,
    tx,
    ty,
    tz,
    fovDeg,
    shot?.roll_deg ?? 0,
    0,
    0,
  ]);
}

function computeFallbackWorldJoints(
  actor: ActorSpec,
  root: Float32Array | null,
  deltas: Float32Array | null,
  hasCompiled: boolean,
): Vec3[] {
  const numJoints = VREF22_JOINTS.length;
  const scale = (actor.height_m || VREF22_CANONICAL_HEIGHT_M) / VREF22_CANONICAL_HEIGHT_M;
  const worldPos: Vec3[] = new Array<Vec3>(numJoints);
  const worldRot: QuatXYZW[] = new Array<QuatXYZW>(numJoints);

  const yawRad = ((actor.spawn.yaw_deg ?? 0) * Math.PI) / 180;
  const spawnRoot: Vec3 = [
    actor.spawn.position[0],
    actor.spawn.position[1] + VREF22_HIP_HEIGHT_M * scale,
    actor.spawn.position[2],
  ];

  const useCompiledRoot =
    root !== null &&
    (hasCompiled ||
      Math.abs(root[0]) > 1e-6 ||
      Math.abs(root[1]) > 1e-6 ||
      Math.abs(root[2]) > 1e-6);

  for (let j = 0; j < numJoints; j++) {
    const parent = VREF22_PARENTS[j];
    let localQ: QuatXYZW;
    if (deltas && useCompiledRoot) {
      const off = j * 4;
      localQ = quatNormalize([
        deltas[off],
        deltas[off + 1],
        deltas[off + 2],
        deltas[off + 3],
      ]);
    } else if (j === 0) {
      localQ = quatFromAxisAngle([0, 1, 0], yawRad);
    } else {
      localQ = [0, 0, 0, 1];
    }

    if (parent < 0) {
      worldRot[j] = localQ;
      worldPos[j] = useCompiledRoot && root ? [root[0], root[1], root[2]] : spawnRoot;
    } else {
      const pRot = worldRot[parent];
      const pPos = worldPos[parent];
      const off = VREF22_REST_OFFSETS[j];
      const rotated = quatRotateVec3(pRot, [off[0] * scale, off[1] * scale, off[2] * scale]);
      worldPos[j] = [pPos[0] + rotated[0], pPos[1] + rotated[1], pPos[2] + rotated[2]];
      worldRot[j] = quatNormalize(quatMultiply(pRot, localQ));
    }
  }
  return worldPos;
}

/** Builds per-frame `camera.json` (OpenCV `K` intrinsics + `w2c` 4x4 extrinsics). */
export function buildCameraJson(
  project: ProjectState,
  frameBuffer: FrameBuffer | null,
  width: number,
  height: number,
): CameraJsonDocument {
  const durationFrames = Math.max(1, Math.round(project.duration_frames || DEFAULT_DURATION_FRAMES));
  const fps = project.fps || FPS;
  const frames: CameraJsonFrame[] = new Array<CameraJsonFrame>(durationFrames);

  for (let f = 0; f < durationFrames; f++) {
    const camRow = resolveCameraRow(project, frameBuffer, f);
    const { K, w2c } = computeCameraMatrices(camRow, width, height);
    const bufShotIdx = frameBuffer?.getShotIdx(f) ?? -1;
    const active =
      bufShotIdx >= 0 && bufShotIdx < project.shots.length
        ? { shot: project.shots[bufShotIdx], index: bufShotIdx }
        : findActiveShot(project, f);

    const shakeX = Number.isFinite(camRow[8]) ? camRow[8] : 0;
    const shakeY = Number.isFinite(camRow[9]) ? camRow[9] : 0;

    frames[f] = {
      frame: f,
      shot_id: active.shot?.id ?? null,
      shot_idx: active.index,
      position: [camRow[0], camRow[1], camRow[2]],
      target: [camRow[3] + shakeX, camRow[4] + shakeY, camRow[5]],
      fov_deg: clampFovDeg(camRow[6]),
      roll_deg: Number.isFinite(camRow[7]) ? camRow[7] : 0,
      shake_xy: [shakeX, shakeY],
      K,
      w2c,
    };
  }

  return {
    schema_version: project.schema_version,
    project_id: project.id,
    rev: project.rev,
    fps,
    duration_frames: durationFrames,
    width,
    height,
    convention: 'opencv',
    frames,
  };
}

/**
 * Builds per-frame `pose_2d.json` by projecting `worldJointPos` directly through
 * `computeCameraMatrices` (guaranteeing `< 0.001 px` Gate A self-consistency with `camera.json`).
 */
export function buildPose2DJson(
  project: ProjectState,
  frameBuffer: FrameBuffer | null,
  width: number,
  height: number,
): Pose2DJsonDocument {
  const durationFrames = Math.max(1, Math.round(project.duration_frames || DEFAULT_DURATION_FRAMES));
  const fps = project.fps || FPS;
  const numJoints = VREF22_JOINTS.length;
  const hasCompiled = (frameBuffer?.rev ?? 0) > 0;
  const frames: Pose2DFrame[] = new Array<Pose2DFrame>(durationFrames);

  for (let f = 0; f < durationFrames; f++) {
    const camRow = resolveCameraRow(project, frameBuffer, f);
    const { K, w2c } = computeCameraMatrices(camRow, width, height);
    const actors: Record<string, Pose2DActorFrame> = {};

    for (let a = 0; a < project.cast.length; a++) {
      const actor = project.cast[a];
      const worldBuf = frameBuffer?.getActorWorldJoints(a, f) ?? null;
      const keypoints: Array<[number, number, number]> = new Array(numJoints);
      const visible: boolean[] = new Array(numJoints);

      if (worldBuf && worldBuf.length >= numJoints * 3) {
        for (let j = 0; j < numJoints; j++) {
          const off = j * 3;
          const pt = projectPoint2D(
            [worldBuf[off], worldBuf[off + 1], worldBuf[off + 2]],
            K,
            w2c,
          );
          keypoints[j] = pt;
          visible[j] =
            pt[2] > 0.01 &&
            Number.isFinite(pt[0]) &&
            Number.isFinite(pt[1]) &&
            pt[0] >= 0 &&
            pt[0] < width &&
            pt[1] >= 0 &&
            pt[1] < height;
        }
      } else {
        const root = frameBuffer?.getActorRoot(a, f) ?? null;
        const deltas = frameBuffer?.getActorDeltaQuats(a, f) ?? null;
        const fallbackJoints = computeFallbackWorldJoints(actor, root, deltas, hasCompiled);
        for (let j = 0; j < numJoints; j++) {
          const pt = projectPoint2D(fallbackJoints[j], K, w2c);
          keypoints[j] = pt;
          visible[j] =
            pt[2] > 0.01 &&
            Number.isFinite(pt[0]) &&
            Number.isFinite(pt[1]) &&
            pt[0] >= 0 &&
            pt[0] < width &&
            pt[1] >= 0 &&
            pt[1] < height;
        }
      }

      actors[actor.id] = {
        actor_id: actor.id,
        name: actor.name,
        color: actor.color,
        keypoints,
        visible,
      };
    }

    frames[f] = { frame: f, actors };
  }

  return {
    schema_version: project.schema_version,
    project_id: project.id,
    rev: project.rev,
    fps,
    duration_frames: durationFrames,
    width,
    height,
    convention: 'opencv',
    joint_names: [...VREF22_JOINTS],
    parents: [...VREF22_PARENTS],
    frames,
  };
}

function makeRationalTime(value: number, rate: number): OtioRationalTime {
  return { OTIO_SCHEMA: 'RationalTime.1', value, rate };
}

function makeTimeRange(start: number, duration: number, rate: number): OtioTimeRange {
  return {
    OTIO_SCHEMA: 'TimeRange.1',
    start_time: makeRationalTime(start, rate),
    duration: makeRationalTime(duration, rate),
  };
}

/**
 * Builds an OpenTimelineIO `Timeline.1` JSON document at `24.0` FPS whose video
 * track clips strictly cover `[0, duration_frames)` with summed duration `=== duration_frames`.
 */
export function buildCutsOtio(project: ProjectState): OtioTimeline {
  const rate = Number(project.fps || FPS);
  const totalFrames = Math.max(1, Math.round(project.duration_frames || DEFAULT_DURATION_FRAMES));
  const fullRange = makeTimeRange(0, totalFrames, rate);

  const sortedShots = [...project.shots].sort(
    (a, b) => a.frames.start - b.frames.start || a.frames.end - b.frames.end,
  );

  const clips: OtioClip[] = [];
  let cursor = 0;

  const pushClip = (
    name: string,
    start: number,
    end: number,
    metadata: Record<string, unknown>,
  ) => {
    const dur = Math.max(0, end - start);
    if (dur <= 0) return;
    clips.push({
      OTIO_SCHEMA: 'Clip.1',
      name,
      source_range: makeTimeRange(start, dur, rate),
      media_reference: {
        OTIO_SCHEMA: 'ExternalReference.1',
        target_url: 'color_clay.mp4',
        available_range: fullRange,
      },
      metadata,
    });
  };

  for (const shot of sortedShots) {
    const clampedStart = Math.max(cursor, Math.min(totalFrames, Math.round(shot.frames.start)));
    const clampedEnd = Math.max(clampedStart, Math.min(totalFrames, Math.round(shot.frames.end)));

    if (clampedStart > cursor) {
      pushClip(`gap_${cursor}_${clampedStart}`, cursor, clampedStart, {
        kind: 'gap_fill',
        preset: 'static',
      });
      cursor = clampedStart;
    }

    if (clampedEnd > clampedStart) {
      pushClip(`${shot.id}:${shot.preset}`, clampedStart, clampedEnd, {
        shot_id: shot.id,
        preset: shot.preset,
        lens_mm: shot.lens_mm,
        distance_m: shot.distance_m,
        height_m: shot.height_m,
        azimuth_deg: shot.azimuth_deg,
        roll_deg: shot.roll_deg,
        subject_ids: shot.subject_ids,
        use_curve: shot.use_curve,
        notes: shot.notes,
      });
      cursor = clampedEnd;
    }
  }

  if (cursor < totalFrames) {
    pushClip(
      clips.length === 0 ? 's0:default' : `tail_${cursor}_${totalFrames}`,
      cursor,
      totalFrames,
      {
        kind: clips.length === 0 ? 'default_shot' : 'tail_fill',
        preset: 'static',
      },
    );
  }

  return {
    OTIO_SCHEMA: 'Timeline.1',
    name: project.name || project.id || 'VideoRef3D Timeline',
    global_start_time: makeRationalTime(0, rate),
    tracks: {
      OTIO_SCHEMA: 'Stack.1',
      name: 'tracks',
      children: [
        {
          OTIO_SCHEMA: 'Track.1',
          name: 'Camera Shots',
          kind: 'Video',
          children: clips,
          metadata: {
            fps: rate,
            duration_frames: totalFrames,
          },
        },
      ],
      metadata: {},
    },
    metadata: {
      project_id: project.id,
      schema_version: project.schema_version,
      rev: project.rev,
      seed: project.seed,
      source_prompt: project.source_prompt,
    },
  };
}

const KEY_JOINT_INDICES = new Set([0, 5, 9, 13, 16, 20]);

function adjustHexBrightness(hex: string, factor: number): string {
  const clean = hex.replace('#', '');
  if (!/^[0-9a-fA-F]{6}$/.test(clean)) return hex;
  const r = Math.max(0, Math.min(255, Math.round(parseInt(clean.slice(0, 2), 16) * factor)));
  const g = Math.max(0, Math.min(255, Math.round(parseInt(clean.slice(2, 4), 16) * factor)));
  const b = Math.max(0, Math.min(255, Math.round(parseInt(clean.slice(4, 6), 16) * factor)));
  return `rgb(${r}, ${g}, ${b})`;
}

/**
 * Renders color-coded per-actor 2D skeleton sticks and joint dots using `VREF22_PARENTS`
 * onto `canvas` with a pure `#000000` background.
 */
export function renderPose2DCanvas(
  frameJoints: Pose2DFrame | Record<string, Pose2DActorFrame>,
  width: number,
  height: number,
  canvas: HTMLCanvasElement,
): void {
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;

  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, width, height);

  const actorMap: Record<string, Pose2DActorFrame> =
    'actors' in frameJoints && typeof frameJoints.frame === 'number'
      ? (frameJoints as Pose2DFrame).actors
      : (frameJoints as Record<string, Pose2DActorFrame>);

  const scaleFactor = Math.max(1, Math.min(width, height) / 720);
  const stickWidth = Math.max(2, 3.2 * scaleFactor);
  const dotRadius = Math.max(2.5, 4.0 * scaleFactor);
  const keyDotRadius = Math.max(3.5, 5.5 * scaleFactor);

  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  for (const actor of Object.values(actorMap)) {
    const baseColor = actor.color || '#ffffff';
    const leftColor = adjustHexBrightness(baseColor, 1.18);
    const rightColor = adjustHexBrightness(baseColor, 0.8);
    const kp = actor.keypoints;

    // Skeleton sticks
    ctx.lineWidth = stickWidth;
    for (let j = 1; j < VREF22_PARENTS.length && j < kp.length; j++) {
      const p = VREF22_PARENTS[j];
      if (p < 0 || p >= kp.length) continue;
      const a = kp[p];
      const b = kp[j];
      if (
        !Number.isFinite(a[0]) ||
        !Number.isFinite(a[1]) ||
        !Number.isFinite(b[0]) ||
        !Number.isFinite(b[1]) ||
        a[2] <= 0.05 ||
        b[2] <= 0.05
      ) {
        continue;
      }
      const jointName = VREF22_JOINTS[j];
      ctx.strokeStyle = jointName.startsWith('Left')
        ? leftColor
        : jointName.startsWith('Right')
          ? rightColor
          : baseColor;
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.stroke();
    }

    // Joint dots
    for (let j = 0; j < kp.length; j++) {
      const pt = kp[j];
      if (!Number.isFinite(pt[0]) || !Number.isFinite(pt[1]) || pt[2] <= 0.05) continue;
      const jointName = VREF22_JOINTS[j] ?? '';
      ctx.fillStyle = KEY_JOINT_INDICES.has(j)
        ? '#f8fafc'
        : jointName.startsWith('Left')
          ? leftColor
          : jointName.startsWith('Right')
            ? rightColor
            : baseColor;
      ctx.beginPath();
      ctx.arc(pt[0], pt[1], KEY_JOINT_INDICES.has(j) ? keyDotRadius : dotRadius, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}
