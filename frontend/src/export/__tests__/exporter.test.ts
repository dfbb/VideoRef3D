import * as THREE from 'three';
import { afterEach, describe, expect, it, test, vi } from 'vitest';
import {
  DEFAULT_DURATION_FRAMES,
  FPS,
  SCHEMA_VERSION,
  VREF22_JOINTS,
  VREF22_PARENTS,
  type ProjectState,
  type RenderPassMode,
  type Vec3,
} from '../../types/project';
import {
  FLAG_CAMERA_DIRTY,
  FLAG_HAS_WORLD_POS,
  FrameBuffer,
  VRF1_CAMERA_STRIDE,
  type Vrf1Packet,
} from '../../net/vrf1';
import type { ExportFrameSource } from '../../viewport/sceneController';
import type { DepthQuantileStats } from '../../viewport/shaders';
import {
  buildCameraJson,
  buildCutsOtio,
  buildPose2DJson,
  computeCameraMatrices,
  projectPoint2D,
} from '../projection';
import {
  runMultiPassExport,
  type VideoEncoderFactory,
  type VideoEncoderSessionConfig,
} from '../exporter';

function makeTestProject(durationFrames: number = DEFAULT_DURATION_FRAMES): ProjectState {
  return {
    id: 'proj_gate_a',
    name: 'Gate A Duel',
    schema_version: SCHEMA_VERSION,
    rev: 3,
    seed: 42,
    fps: FPS,
    duration_frames: durationFrames,
    source_prompt: '两名武者绕木箱对决',
    stage: {
      floor_y: 0,
      bounds_xz: [12, 12],
      props: [
        {
          id: 'crate_1',
          label: 'Wooden Crate',
          kind: 'crate',
          size: [1.0, 0.9, 1.0],
          position: [0, 0.45, -1.2],
          rotation_xyzw: [0, 0, 0, 1],
          yaw_deg: 0,
          color: '#71717a',
          display_mode: 'solid',
          mode: 'static',
          walkable_top: true,
          prop_events: [],
        },
      ],
    },
    cast: [
      {
        id: 'actor_a',
        name: 'Actor A',
        color: '#D94E4E',
        mannequin_id: 'kimodo-soma77',
        height_m: 1.76,
        spawn: { position: [-1.0, 0, 0], yaw_deg: 90 },
        hand_pose: 'fist',
      },
      {
        id: 'actor_b',
        name: 'Actor B',
        color: '#3B82C4',
        mannequin_id: 'kimodo-soma77',
        height_m: 1.78,
        spawn: { position: [1.0, 0, 0], yaw_deg: -90 },
        hand_pose: 'relaxed',
      },
    ],
    beats: [
      {
        id: 'b1',
        frames: { start: 0, end: 120 },
        mode: 'single',
        actor_id: 'actor_a',
        category: 'locomotion',
        query: 'approach step',
        tags: ['walk'],
        waypoints_2d: [[-1, 0], [-0.4, 0]],
        blend_in_frames: 6,
        resolution: null,
      },
      {
        id: 'b2',
        frames: { start: 120, end: durationFrames },
        mode: 'paired',
        attacker: 'actor_a',
        defender: 'actor_b',
        category: 'paired_strike',
        query: 'right hook clash',
        tags: ['punch'],
        waypoints_2d: [],
        blend_in_frames: 6,
        contact: {
          hit_frame: 156,
          bone_a: 'RightHand',
          bone_b: 'Chest',
          hitstop_frames: 3,
          impulse_shake: 0.25,
          target_dist_m: 0.08,
        },
        resolution: null,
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
        frames: { start: 0, end: 80 },
        preset: 'low_angle_dolly_in',
        subject_ids: ['actor_a', 'actor_b'],
        lens_mm: 35,
        distance_m: 4.5,
        height_m: 1.4,
        azimuth_deg: -15,
        roll_deg: 0,
        shake_intensity: 0.05,
        cross_axis_allowed: false,
        use_curve: false,
        notes: 'Opening push-in',
      },
      {
        id: 's2',
        frames: { start: 80, end: 170 },
        preset: 'fast_orbit',
        subject_ids: ['actor_a', 'actor_b'],
        lens_mm: 50,
        distance_m: 3.6,
        height_m: 1.5,
        azimuth_deg: 20,
        roll_deg: 6,
        shake_intensity: 0.15,
        cross_axis_allowed: false,
        use_curve: false,
        notes: 'Impact orbit',
      },
      {
        id: 's3',
        frames: { start: 170, end: durationFrames },
        preset: 'over_the_shoulder',
        subject_ids: ['actor_b'],
        lens_mm: 40,
        distance_m: 3.2,
        height_m: 1.6,
        azimuth_deg: 35,
        roll_deg: -3,
        shake_intensity: 0.08,
        cross_axis_allowed: false,
        use_curve: false,
        notes: 'Recovery OTS',
      },
    ],
    camera_curves: {},
    locks: [],
    defaults_applied: [],
  };
}

function makeTestFrameBuffer(durationFrames: number = DEFAULT_DURATION_FRAMES): FrameBuffer {
  const numActors = 2;
  const numJoints = 22;
  const rootPos = new Float32Array(numActors * durationFrames * 3);
  const deltaRot = new Float32Array(numActors * durationFrames * numJoints * 4);
  const worldPos = new Float32Array(numActors * durationFrames * numJoints * 3);
  const camera = new Float32Array(durationFrames * VRF1_CAMERA_STRIDE);
  const shotIdx = new Uint16Array(durationFrames);

  for (let i = 0; i < deltaRot.length; i += 4) {
    deltaRot[i + 3] = 1;
  }

  for (let a = 0; a < numActors; a++) {
    const side = a === 0 ? -1 : 1;
    for (let f = 0; f < durationFrames; f++) {
      const t = f / Math.max(1, durationFrames - 1);
      const rx = side * (1.0 - 0.35 * t);
      const ry = 0.98 + 0.05 * Math.sin(f * 0.12 + a);
      const rz = 0.2 * Math.sin(f * 0.05) * side;
      const rOff = (a * durationFrames + f) * 3;
      rootPos[rOff] = rx;
      rootPos[rOff + 1] = ry;
      rootPos[rOff + 2] = rz;

      for (let j = 0; j < numJoints; j++) {
        const wOff = ((a * durationFrames + f) * numJoints + j) * 3;
        const jFrac = j / numJoints;
        worldPos[wOff] = rx + Math.cos(j * 0.9 + f * 0.03) * 0.28;
        worldPos[wOff + 1] = 0.1 + jFrac * 1.6 + 0.04 * Math.sin(f * 0.1 + j);
        worldPos[wOff + 2] = rz + Math.sin(j * 0.7 - f * 0.02) * 0.22;
      }
    }
  }

  for (let f = 0; f < durationFrames; f++) {
    const t = f / Math.max(1, durationFrames - 1);
    const angle = -0.35 + t * 0.9;
    const cOff = f * VRF1_CAMERA_STRIDE;
    camera[cOff + 0] = Math.sin(angle) * 4.4;
    camera[cOff + 1] = 1.45 + 0.25 * Math.sin(t * Math.PI);
    camera[cOff + 2] = Math.cos(angle) * 4.4;
    camera[cOff + 3] = 0.05 * Math.cos(t * Math.PI);
    camera[cOff + 4] = 1.02;
    camera[cOff + 5] = -0.04;
    camera[cOff + 6] = 39.6 + 6 * Math.sin(t * Math.PI);
    camera[cOff + 7] = f >= 80 && f < 170 ? 7.5 : -2.5;
    camera[cOff + 8] = 0.015 * Math.sin(f * 0.8);
    camera[cOff + 9] = -0.01 * Math.cos(f * 0.6);
    shotIdx[f] = f < 80 ? 0 : f < 170 ? 1 : 2;
  }

  const fb = new FrameBuffer();
  const pkt: Vrf1Packet = {
    version: 1,
    flags: FLAG_HAS_WORLD_POS | FLAG_CAMERA_DIRTY,
    rev: 3,
    startFrame: 0,
    numFrames: durationFrames,
    numActors,
    numJoints,
    numProps: 0,
    numFingerJoints: 0,
    payloadBytes: 0,
    actorIds: new Uint32Array([0, 1]),
    rootPos,
    deltaRotXyzw: deltaRot,
    worldJointPos: worldPos,
    fingerRotXyzw: null,
    propIds: null,
    propPose: null,
    camera,
    shotIdx,
  };
  fb.mergePacket(pkt);
  return fb;
}

function makeFakeCanvas(width: number, height: number): HTMLCanvasElement {
  return {
    width,
    height,
    getContext: () => ({
      fillStyle: '#000000',
      strokeStyle: '#ffffff',
      lineWidth: 2,
      lineCap: 'round',
      lineJoin: 'round',
      font: '12px sans-serif',
      fillRect: vi.fn(),
      clearRect: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      stroke: vi.fn(),
      arc: vi.fn(),
      fill: vi.fn(),
      fillText: vi.fn(),
      drawImage: vi.fn(),
    }),
  } as unknown as HTMLCanvasElement;
}

function makeMockFrameSource() {
  const renderedCalls: Array<{ frame: number; passMode: RenderPassMode; width: number; height: number }> = [];
  const depthRangeSetCalls: Array<{ near: number | null; far: number | null }> = [];
  let lockedRange: { near: number; far: number } | null = null;
  let lastDepthStats: DepthQuantileStats | null = null;

  const source: ExportFrameSource = {
    renderFrameForExport(frame, passMode, width, height) {
      renderedCalls.push({ frame, passMode, width, height });
      if (passMode === 'depth') {
        const range = lockedRange ?? { near: 0.8, far: 12.0 };
        lastDepthStats = {
          near: range.near,
          far: range.far,
          p01: 0.14 + (frame % 5) * 0.002,
          p99: 0.88 + (frame % 4) * 0.005,
          min: 0.08,
          max: 0.96,
          sampleCount: 4096,
        };
      }
      return makeFakeCanvas(width, height);
    },
    getDepthRange(frame = 0) {
      if (lockedRange) return { ...lockedRange };
      return {
        near: frame === 10 ? 0.65 : 1.1,
        far: frame === 200 ? 14.5 : 10.2,
      };
    },
    setExportDepthRange(near, far) {
      depthRangeSetCalls.push({ near, far });
      lockedRange = near !== null && far !== null ? { near, far } : null;
    },
    getLastDepthStats() {
      return lastDepthStats ? { ...lastDepthStats } : null;
    },
    getEntityIdMap() {
      return {
        'actor:actor_a': '#d44268',
        'actor:actor_b': '#42a8d4',
        'prop:crate_1': '#7ed442',
      };
    },
  };

  return { source, renderedCalls, depthRangeSetCalls };
}

function makeMockEncoderFactory() {
  const sessions: Array<{
    config: VideoEncoderSessionConfig;
    frames: Array<{ frameIndex: number; timestampSec: number; durationSec: number }>;
    finalized: boolean;
  }> = [];

  const factory: VideoEncoderFactory = (config) => {
    const record = {
      config,
      frames: [] as Array<{ frameIndex: number; timestampSec: number; durationSec: number }>,
      finalized: false,
    };
    sessions.push(record);
    return {
      async addFrame(_canvas, frameIndex, timestampSec, durationSec) {
        record.frames.push({ frameIndex, timestampSec, durationSec });
      },
      async finalize() {
        record.finalized = true;
        // Minimal fake ISO BMFF ftyp header bytes for blob inspection
        const payload = new Uint8Array([
          0x00, 0x00, 0x00, 0x10, 0x66, 0x74, 0x79, 0x70,
          0x69, 0x73, 0x6f, 0x6d, 0x00, 0x00, 0x02, 0x00,
        ]);
        return new Blob([payload], { type: 'video/mp4' });
      },
    };
  };

  return { factory, sessions };
}

describe('projection & multi-pass WebCodecs exporter', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('steps exactly 240 frames (0..239) at 24fps through mock WebCodecs encoder and produces color_clay.mp4 blob', async () => {
    const project = makeTestProject(240);
    const fb = makeTestFrameBuffer(240);
    const { source, renderedCalls } = makeMockFrameSource();
    const { factory, sessions } = makeMockEncoderFactory();

    const result = await runMultiPassExport(
      {
        width: 1280,
        height: 720,
        fps: 24,
        bitrateMbps: 6,
        passes: ['color_clay'],
      },
      source,
      project,
      fb,
      { encoderFactory: factory },
    );

    expect(result.ok).toBe(true);
    expect(result.error).toBeUndefined();
    expect(renderedCalls).toHaveLength(240);
    expect(renderedCalls[0]).toEqual({ frame: 0, passMode: 'color_clay', width: 1280, height: 720 });
    expect(renderedCalls[239]).toEqual({ frame: 239, passMode: 'color_clay', width: 1280, height: 720 });

    expect(sessions).toHaveLength(1);
    expect(sessions[0].config.fps).toBe(24);
    expect(sessions[0].config.totalFrames).toBe(240);
    expect(sessions[0].frames).toHaveLength(240);
    expect(sessions[0].frames[0].frameIndex).toBe(0);
    expect(sessions[0].frames[0].timestampSec).toBeCloseTo(0, 10);
    expect(sessions[0].frames[239].frameIndex).toBe(239);
    expect(sessions[0].frames[239].timestampSec).toBeCloseTo(239 / 24, 10);
    expect(sessions[0].frames[239].durationSec).toBeCloseTo(1 / 24, 10);
    expect(sessions[0].finalized).toBe(true);

    const mp4 = result.artifacts.find((a) => a.filename === 'color_clay.mp4');
    expect(mp4).toBeDefined();
    expect(mp4?.blob).toBeInstanceOf(Blob);
    expect(mp4?.blob.type).toBe('video/mp4');
    expect(mp4?.blob.size).toBeGreaterThan(0);
  });

  it('computes normalized inverse depth 1/z quantiles (p01, p99, near, far) in depth_meta.json and locks global range', async () => {
    const project = makeTestProject(240);
    const fb = makeTestFrameBuffer(240);
    const { source, depthRangeSetCalls } = makeMockFrameSource();
    const { factory } = makeMockEncoderFactory();

    const result = await runMultiPassExport(
      {
        width: 854,
        height: 480,
        passes: ['depth'],
      },
      source,
      project,
      fb,
      { encoderFactory: factory },
    );

    expect(result.ok).toBe(true);
    // Locked to global min(near)=0.65 and max(far)=14.5 across frames 0..239, then cleared in finally
    expect(depthRangeSetCalls[0]).toEqual({ near: 0.65, far: 14.5 });
    expect(depthRangeSetCalls[depthRangeSetCalls.length - 1]).toEqual({ near: null, far: null });

    const depthMp4 = result.artifacts.find((a) => a.filename === 'depth.mp4');
    const depthMetaArtifact = result.artifacts.find((a) => a.filename === 'depth_meta.json');
    expect(depthMp4).toBeDefined();
    expect(depthMetaArtifact).toBeDefined();

    const meta = JSON.parse(await depthMetaArtifact!.blob.text()) as {
      near: number;
      far: number;
      p01: number;
      p99: number;
      min: number;
      max: number;
      duration_frames: number;
      fps: number;
      sample_count: number;
    };
    expect(meta.near).toBeCloseTo(0.65, 6);
    expect(meta.far).toBeCloseTo(14.5, 6);
    expect(meta.min).toBeCloseTo(0.08, 6);
    expect(meta.max).toBeCloseTo(0.96, 6);
    expect(meta.p01).toBeGreaterThanOrEqual(0.14);
    expect(meta.p01).toBeLessThanOrEqual(0.15);
    expect(meta.p99).toBeGreaterThanOrEqual(0.88);
    expect(meta.p99).toBeLessThanOrEqual(0.9);
    expect(meta.duration_frames).toBe(240);
    expect(meta.fps).toBe(24);
    expect(meta.sample_count).toBeGreaterThan(0);
  });

  it('projects 3D worldJointPos to 2D keypoints matching camera.json K and w2c within 0.001 px (Gate A) and matches Three.js camera', () => {
    const project = makeTestProject(240);
    const fb = makeTestFrameBuffer(240);
    const width = 1280;
    const height = 720;

    const camJson = buildCameraJson(project, fb, width, height);
    const poseJson = buildPose2DJson(project, fb, width, height);

    expect(camJson.frames).toHaveLength(240);
    expect(poseJson.frames).toHaveLength(240);
    expect(poseJson.joint_names).toEqual([...VREF22_JOINTS]);
    expect(poseJson.parents).toEqual([...VREF22_PARENTS]);

    let maxErrPx = 0;
    let maxThreeErrPx = 0;
    const threeCam = new THREE.PerspectiveCamera(39.6, width / height, 0.1, 120);
    const tmpVec = new THREE.Vector3();

    for (const f of [0, 37, 80, 120, 156, 200, 239]) {
      const camFrame = camJson.frames[f];
      const poseFrame = poseJson.frames[f];
      const camRow = fb.getCamera(f)!;
      const { K, w2c } = computeCameraMatrices(camRow, width, height);

      // Sync Three.js camera identically to SceneController.updateShotCamera
      const [px, py, pz, tx, ty, tz, fovDeg, rollDeg, shakeX, shakeY] = camRow;
      threeCam.position.set(px, py, pz);
      threeCam.fov = fovDeg;
      threeCam.aspect = width / height;
      threeCam.updateProjectionMatrix();
      threeCam.up.set(0, 1, 0);
      threeCam.lookAt(tx + shakeX, ty + shakeY, tz);
      if (Math.abs(rollDeg) > 1e-4) {
        threeCam.rotateZ((rollDeg * Math.PI) / 180);
      }
      threeCam.updateMatrixWorld(true);

      project.cast.forEach((actor, actorIdx) => {
        const wj = fb.getActorWorldJoints(actorIdx, f)!;
        const kp = poseFrame.actors[actor.id].keypoints;
        expect(kp).toHaveLength(22);

        for (let j = 0; j < 22; j++) {
          const p3: Vec3 = [wj[j * 3], wj[j * 3 + 1], wj[j * 3 + 2]];
          const [u, v, zCam] = projectPoint2D(p3, camFrame.K, camFrame.w2c);
          const [u2, v2] = projectPoint2D(p3, K, w2c);
          const err = Math.hypot(u - kp[j][0], v - kp[j][1]);
          const err2 = Math.hypot(u2 - kp[j][0], v2 - kp[j][1]);
          maxErrPx = Math.max(maxErrPx, err, err2);
          expect(zCam).toBeGreaterThan(0);

          // Cross-check against Three.js PerspectiveCamera projection
          tmpVec.set(p3[0], p3[1], p3[2]).project(threeCam);
          const uThree = (tmpVec.x * 0.5 + 0.5) * width;
          const vThree = (-tmpVec.y * 0.5 + 0.5) * height;
          maxThreeErrPx = Math.max(maxThreeErrPx, Math.hypot(u - uThree, v - vThree));
        }
      });
    }

    expect(maxErrPx).toBeLessThan(0.001);
    expect(maxThreeErrPx).toBeLessThan(0.001);
  });

  it('builds valid cuts.otio with OTIO_SCHEMA Timeline.1, rate 24, and clip duration sum === 240', () => {
    const project = makeTestProject(240);
    const otio = buildCutsOtio(project);

    expect(otio.OTIO_SCHEMA).toBe('Timeline.1');
    expect(otio.global_start_time.rate).toBe(24);
    expect(otio.tracks.OTIO_SCHEMA).toBe('Stack.1');
    const videoTrack = otio.tracks.children[0];
    expect(videoTrack.OTIO_SCHEMA).toBe('Track.1');
    expect(videoTrack.kind).toBe('Video');

    const total = videoTrack.children.reduce((acc, item) => {
      expect(item.source_range.duration.rate).toBe(24);
      expect(item.source_range.start_time.rate).toBe(24);
      return acc + item.source_range.duration.value;
    }, 0);
    expect(total).toBe(240);

    // Also verify gap/empty shot handling still sums to exact duration_frames
    const emptyProject = { ...project, shots: [] };
    const emptyOtio = buildCutsOtio(emptyProject);
    const emptySum = emptyOtio.tracks.children[0].children.reduce(
      (acc, item) => acc + item.source_range.duration.value,
      0,
    );
    expect(emptySum).toBe(240);
  });

  it('uploads exported artifacts via injected uploader when uploadToServer is enabled', async () => {
    const project = makeTestProject(24);
    const fb = makeTestFrameBuffer(24);
    const { source } = makeMockFrameSource();
    const { factory } = makeMockEncoderFactory();
    const uploadedCalls: Array<{ jobId: string; filename: string; size: number; contentType: string }> = [];

    const result = await runMultiPassExport(
      {
        width: 640,
        height: 360,
        passes: ['color_clay', 'id_mask', 'pose_2d', 'camera_json', 'cuts_otio', 'project_json'],
        uploadToServer: true,
        jobId: 'job_mcp_42',
      },
      source,
      project,
      fb,
      {
        encoderFactory: factory,
        createCanvas: makeFakeCanvas,
        uploader: async (jobId, filename, blob, contentType) => {
          uploadedCalls.push({ jobId, filename, size: blob.size, contentType });
          return { job_id: jobId, filename, bytes_written: blob.size };
        },
      },
    );

    expect(result.ok).toBe(true);
    const expectedFiles = [
      'color_clay.mp4',
      'id_mask.mp4',
      'id_mask_meta.json',
      'pose_2d.mp4',
      'pose_2d.json',
      'camera.json',
      'cuts.otio',
      'project.vref.json',
    ];
    expect(uploadedCalls.map((c) => c.filename).sort()).toEqual([...expectedFiles].sort());
    expect(uploadedCalls.every((c) => c.jobId === 'job_mcp_42' && c.size > 0)).toBe(true);
    expect(result.uploaded.sort()).toEqual([...expectedFiles].sort());
    expect(result.entityIds).toEqual({
      'actor:actor_a': '#d44268',
      'actor:actor_b': '#42a8d4',
      'prop:crate_1': '#7ed442',
    });
  });

  test('uses a single resolved jobId across all uploaded artifacts when options.jobId is omitted', async () => {
    let now = 1_700_000_000_000;
    vi.spyOn(Date, 'now').mockImplementation(() => {
      now += 10;
      return now;
    });

    const project = makeTestProject(24);
    const fb = makeTestFrameBuffer(24);
    const { source } = makeMockFrameSource();
    const { factory } = makeMockEncoderFactory();
    const uploadedJobIds: string[] = [];

    const result = await runMultiPassExport(
      {
        width: 640,
        height: 360,
        passes: ['color_clay', 'camera_json', 'cuts_otio'],
        uploadToServer: true,
        jobId: undefined,
      },
      source,
      project,
      fb,
      {
        encoderFactory: factory,
        createCanvas: makeFakeCanvas,
        uploader: async (jobId, filename, blob) => {
          uploadedJobIds.push(jobId);
          return { job_id: jobId, filename, bytes_written: blob.size };
        },
      },
    );

    expect(result.ok).toBe(true);
    expect(uploadedJobIds).toHaveLength(3);
    expect(new Set(uploadedJobIds).size).toBe(1);
    expect(uploadedJobIds[0]).toMatch(/^local_proj_gate_a_\d+$/);
  });

  it('returns clear error message when WebCodecs VideoEncoder is unavailable instead of throwing unhandled rejection', async () => {
    vi.stubGlobal('VideoEncoder', undefined);

    const project = makeTestProject(24);
    const fb = makeTestFrameBuffer(24);
    const { source } = makeMockFrameSource();

    const result = await runMultiPassExport(
      {
        width: 1280,
        height: 720,
        passes: ['color_clay'],
      },
      source,
      project,
      fb,
    );

    expect(result.ok).toBe(false);
    expect(result.error).toBeDefined();
    expect(result.error).toMatch(/VideoEncoder|WebCodecs/i);
  });
});
