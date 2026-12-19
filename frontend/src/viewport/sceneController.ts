import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { TransformControls } from 'three/examples/jsm/controls/TransformControls.js';
import {
  FPS,
  VREF22_INDEX,
  VREF22_JOINTS,
  type ActorSpec,
  type BeatSpec,
  type ProjectState,
  type PropDisplayMode,
  type PropSpec,
  type QuatXYZW,
  type RenderPassMode,
  type RigProfile,
  type SelectionTarget,
  type ShotSpec,
  type StudioMode,
  type Vec3,
  type Vref22JointName,
} from '../types/project';
import type { FrameBuffer } from '../net/vrf1';
import {
  IDENTITY_QUAT,
  accumulateWorldRotations,
  applyDeltaConjugation,
  quatConjugate,
  quatMultiply,
  quatNormalize,
} from './mannequinMath';
import {
  DEFAULT_RIG_PROFILES,
  MannequinInstance,
  resolveMannequinUrl,
} from './mannequinRig';
import {
  computeInverseDepthQuantiles,
  createCameraNormalMaterial,
  createIdMaskMaterial,
  createInverseDepthMaterial,
  createPropMaterial,
  createTrueGreyMaterial,
  disposeOwnedMaterial,
  encodeEntityIdColor,
  updateInverseDepthRange,
  type DepthQuantileStats,
} from './shaders';
import { getPropPrototypeGeometry } from './propFactory';

/** Deterministic frame renderer contract consumed by the WebCodecs multi-pass exporter (Task 12). */
export interface ExportFrameSource {
  renderFrameForExport(
    frame: number,
    passMode: RenderPassMode,
    width: number,
    height: number,
  ): HTMLCanvasElement;
  getDepthRange(frame?: number): { near: number; far: number };
  setExportDepthRange(near: number | null, far: number | null): void;
  getLastDepthStats(): DepthQuantileStats | null;
  getEntityIdMap(): Record<string, string>;
}

export type GizmoMode = 'translate' | 'rotate' | 'scale';
export type GizmoSpace = 'world' | 'local';
export type PipPosition = 'top-right' | 'bottom-right';

export type TransformEvent =
  | {
      kind: 'prop';
      propId: string;
      position: Vec3;
      rotation_xyzw: QuatXYZW;
      yaw_deg: number;
      size: Vec3;
      mode: GizmoMode;
      coalesceKey: string;
    }
  | {
      kind: 'actor_spawn';
      actorId: string;
      position: Vec3;
      yaw_deg: number;
      mode: GizmoMode;
      coalesceKey: string;
    }
  | {
      kind: 'joint_root';
      actorId: string;
      frame: number;
      root_pos: Vec3;
      root_delta_xyz: Vec3;
      coalesceKey: string;
    }
  | {
      kind: 'joint_fk';
      actorId: string;
      frame: number;
      joint: Vref22JointName;
      quat_xyzw: QuatXYZW;
      coalesceKey: string;
    };

export interface SceneControllerCallbacks {
  onSelect?: (target: SelectionTarget) => void;
  onTransformPreview?: (event: TransformEvent) => void;
  onTransformCommit?: (event: TransformEvent) => void;
  /** Invoked during imperative playback only when the integer 24fps frame index advances. */
  onFrameTick?: (frame: number) => void;
  onMannequinLoaded?: (actorId: string, mannequinId: string, usedFallback: boolean) => void;
}

export interface ViewportDisplayOptions {
  mode: StudioMode;
  propDisplayMode: PropDisplayMode;
  limbLuminance: boolean;
  showMarks: boolean;
  showAxis180: boolean;
  showSafeFrames: boolean;
  showVisor: boolean;
  showPiP: boolean;
  pipPosition: PipPosition;
  passPreview: RenderPassMode;
  useShotCameraAsMain: boolean;
  gizmoMode: GizmoMode;
  gizmoSpace: GizmoSpace;
  includeFloorInDepth: boolean;
}

export interface SceneControllerOptions {
  assetBaseUrl?: string;
  maxPixelRatio?: number;
  initialDisplay?: Partial<ViewportDisplayOptions>;
}

interface ActorRecord {
  id: string;
  numericId: number;
  spec: ActorSpec;
  instance: MannequinInstance;
  idColor: string;
}

interface PropRecord {
  id: string;
  numericId: number;
  spec: PropSpec;
  mesh: THREE.Mesh;
  edges: THREE.LineSegments;
  edgeMat: THREE.LineBasicMaterial;
  solidMat: THREE.Material;
  wireframeMat: THREE.Material;
  ghostMat: THREE.Material;
  trueGreyMat: THREE.Material;
  depthMat: THREE.MeshDepthMaterial;
  normalMat: THREE.MeshNormalMaterial;
  idMaskMat: THREE.MeshBasicMaterial;
  idColor: string;
}

type GizmoAttachment =
  | { kind: 'none' }
  | { kind: 'prop'; propId: string }
  | { kind: 'actor_spawn'; actorId: string }
  | { kind: 'joint_root'; actorId: string; frame: number; baseRootPos: Vec3 }
  | {
      kind: 'joint_fk';
      actorId: string;
      frame: number;
      joint: Vref22JointName;
      baseDeltaQuat: QuatXYZW;
      parentWorldDelta: QuatXYZW;
      startProxyQuat: QuatXYZW;
    };

const PREVIEW_BG_HEX = '#18181b';
const TRUE_GREY_BG_HEX = '#808080';
const NORMAL_BG_HEX = '#8080ff';
const BLACK_BG_HEX = '#000000';

const DEFAULT_DISPLAY_OPTIONS: ViewportDisplayOptions = {
  mode: 'stage',
  propDisplayMode: 'solid',
  limbLuminance: true,
  showMarks: true,
  showAxis180: true,
  showSafeFrames: false,
  showVisor: true,
  showPiP: true,
  pipPosition: 'top-right',
  passPreview: 'color_clay',
  useShotCameraAsMain: false,
  gizmoMode: 'translate',
  gizmoSpace: 'world',
  includeFloorInDepth: true,
};

function computeVerticalFovDeg(lensMm: number, sensorHeightMm = 24): number {
  const safeLens = Math.max(8, lensMm || 35);
  const safeSensor = Math.max(4, sensorHeightMm || 24);
  const rad = 2 * Math.atan(safeSensor / (2 * safeLens));
  return Math.max(8, Math.min(120, (rad * 180) / Math.PI));
}

function yawDegFromQuaternion(q: THREE.Quaternion): number {
  const euler = new THREE.Euler().setFromQuaternion(q, 'YXZ');
  return (euler.y * 180) / Math.PI;
}

function isIdentityQuat(q: QuatXYZW): boolean {
  return (
    Math.abs(q[0]) < 1e-5 &&
    Math.abs(q[1]) < 1e-5 &&
    Math.abs(q[2]) < 1e-5 &&
    Math.abs(Math.abs(q[3]) - 1) < 1e-5
  );
}

/**
 * Pure imperative single-loop Three.js viewport controller.
 * Keeps 60fps rendering, 24fps playback stepping, raycast picking, `TransformControls`
 * manipulation, PiP camera inset, and deterministic multi-pass export completely
 * outside React reconciliation.
 */
export class SceneController implements ExportFrameSource {
  private readonly canvas: HTMLCanvasElement;
  private readonly callbacks: SceneControllerCallbacks;
  private readonly assetBaseUrl: string;
  private readonly maxPixelRatio: number;

  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly directorCamera: THREE.PerspectiveCamera;
  private readonly shotCamera: THREE.PerspectiveCamera;
  private readonly orbitControls: OrbitControls;
  private readonly transformControls: TransformControls;
  private readonly transformHelper: THREE.Object3D;
  private readonly gizmoProxy: THREE.Group;

  // Stage environment
  private readonly envGroup: THREE.Group;
  private floorMesh: THREE.Mesh;
  private floorPreviewMat: THREE.MeshBasicMaterial;
  private floorTrueGreyMat: THREE.Material;
  private floorDepthMat: THREE.MeshDepthMaterial;
  private floorNormalMat: THREE.MeshNormalMaterial;
  private gridHelper: THREE.GridHelper;

  // Entity containers
  private readonly actorsGroup: THREE.Group;
  private readonly propsGroup: THREE.Group;
  private readonly unitBoxGeom: THREE.BoxGeometry;
  private readonly unitEdgesGeom: THREE.EdgesGeometry;

  // Editor overlay containers (all hidden during export)
  private readonly overlayGroup: THREE.Group;
  private readonly marksGroup: THREE.Group;
  private readonly pathsGroup: THREE.Group;
  private readonly axis180Group: THREE.Group;
  private readonly occlusionGroup: THREE.Group;
  private readonly shotCamHelper: THREE.CameraHelper;

  // Dynamic overlay instances for 180° axis and occlusion ray
  private axisLine: THREE.Line;
  private axisLineMat: THREE.LineDashedMaterial;
  private axisSideArrow: THREE.ArrowHelper;
  private occlusionLine: THREE.Line;
  private occlusionClearMat: THREE.LineBasicMaterial;
  private occlusionBlockedMat: THREE.LineBasicMaterial;
  private occlusionHitDot: THREE.Mesh;

  // Active state
  private display: ViewportDisplayOptions;
  private project: ProjectState | null = null;
  private rigProfiles: RigProfile[] = [...DEFAULT_RIG_PROFILES];
  private frameBuffer: FrameBuffer | null = null;
  private currentFrame = 0;
  private selection: SelectionTarget = null;
  private gizmoAttachment: GizmoAttachment = { kind: 'none' };
  private isDraggingGizmo = false;

  private actors = new Map<string, ActorRecord>();
  private props = new Map<string, PropRecord>();
  private marksDisposables: Array<{ dispose(): void }> = [];
  private pathsDisposables: Array<{ dispose(): void }> = [];

  // Playback loop
  private rafId: number | null = null;
  private playing = false;
  private loop = true;
  private lastTickMs = 0;
  private playbackAccumSec = 0;
  private viewportWidth = 1280;
  private viewportHeight = 720;
  private disposed = false;

  // Pointer picking state
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointerNdc = new THREE.Vector2();
  private pointerDownPos: { x: number; y: number } | null = null;

  // Export reusable offscreen buffers
  private exportCanvas: HTMLCanvasElement | null = null;
  private exportCtx: CanvasRenderingContext2D | null = null;
  private exportTarget: THREE.WebGLRenderTarget | null = null;
  private exportPixelBuf: Uint8Array | null = null;
  private exportDepthOverride: { near: number; far: number } | null = null;
  private lastDepthStats: DepthQuantileStats | null = null;

  // Reusable math scratch
  private readonly _bgColor = new THREE.Color(PREVIEW_BG_HEX);
  private readonly _tmpV1 = new THREE.Vector3();
  private readonly _tmpV2 = new THREE.Vector3();
  private readonly _tmpV3 = new THREE.Vector3();
  private readonly _tmpV4 = new THREE.Vector3();
  private readonly _tmpQ1 = new THREE.Quaternion();
  private readonly _tmpBox = new THREE.Box3();
  private readonly _savedSize = new THREE.Vector2();

  constructor(
    canvas: HTMLCanvasElement,
    callbacks: SceneControllerCallbacks = {},
    options: SceneControllerOptions = {},
  ) {
    this.canvas = canvas;
    this.callbacks = callbacks;
    this.assetBaseUrl = options.assetBaseUrl ?? '/api/assets/mannequins';
    this.maxPixelRatio = options.maxPixelRatio ?? 2;
    this.display = { ...DEFAULT_DISPLAY_OPTIONS, ...options.initialDisplay };

    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false,
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.NoToneMapping;
    this.renderer.autoClear = false;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(PREVIEW_BG_HEX);

    this.directorCamera = new THREE.PerspectiveCamera(45, 16 / 9, 0.08, 160);
    this.directorCamera.position.set(4.5, 3.2, 6.5);
    this.directorCamera.lookAt(0, 1.0, 0);

    this.shotCamera = new THREE.PerspectiveCamera(39.6, 16 / 9, 0.1, 120);
    this.shotCamera.position.set(0, 1.5, 4.5);
    this.shotCamera.lookAt(0, 1.0, 0);

    this.orbitControls = new OrbitControls(this.directorCamera, canvas);
    this.orbitControls.enableDamping = true;
    this.orbitControls.dampingFactor = 0.08;
    this.orbitControls.target.set(0, 1.0, 0);
    this.orbitControls.maxPolarAngle = Math.PI * 0.495;
    this.orbitControls.minDistance = 0.6;
    this.orbitControls.maxDistance = 60;
    this.orbitControls.update();

    this.gizmoProxy = new THREE.Group();
    this.gizmoProxy.name = 'vref3d_gizmo_proxy';
    this.scene.add(this.gizmoProxy);

    this.transformControls = new TransformControls(this.directorCamera, canvas);
    this.transformControls.setMode(this.display.gizmoMode);
    this.transformControls.setSpace(this.display.gizmoSpace);
    this.transformControls.setSize(0.85);
    // Three.js r169+: TransformControls attaches to scene via getHelper()
    this.transformHelper = this.transformControls.getHelper();
    this.transformHelper.visible = false;
    this.scene.add(this.transformHelper);

    this.transformControls.addEventListener('dragging-changed', this.handleGizmoDraggingChanged);
    this.transformControls.addEventListener('objectChange', this.handleGizmoObjectChange);

    // Stage floor & grid
    this.envGroup = new THREE.Group();
    this.envGroup.name = 'vref3d_env';
    this.scene.add(this.envGroup);

    const floorGeom = new THREE.PlaneGeometry(40, 40);
    floorGeom.rotateX(-Math.PI / 2);
    this.floorPreviewMat = new THREE.MeshBasicMaterial({
      color: '#202026',
      toneMapped: false,
    });
    this.floorTrueGreyMat = createTrueGreyMaterial({ flat: true });
    this.floorDepthMat = createInverseDepthMaterial(0.25, 30.0);
    this.floorNormalMat = createCameraNormalMaterial();
    this.floorMesh = new THREE.Mesh(floorGeom, this.floorPreviewMat);
    this.floorMesh.position.y = -0.002;
    this.floorMesh.name = 'vref3d_floor';
    this.envGroup.add(this.floorMesh);

    this.gridHelper = new THREE.GridHelper(16, 16, '#52525b', '#303038');
    this.gridHelper.position.y = 0.001;
    this.envGroup.add(this.gridHelper);

    // Entity groups & shared unit cuboid geometries
    this.actorsGroup = new THREE.Group();
    this.actorsGroup.name = 'vref3d_actors';
    this.scene.add(this.actorsGroup);

    this.propsGroup = new THREE.Group();
    this.propsGroup.name = 'vref3d_props';
    this.scene.add(this.propsGroup);

    this.unitBoxGeom = new THREE.BoxGeometry(1, 1, 1);
    this.unitEdgesGeom = new THREE.EdgesGeometry(this.unitBoxGeom);

    // Editor overlay groups
    this.overlayGroup = new THREE.Group();
    this.overlayGroup.name = 'vref3d_overlays';
    this.scene.add(this.overlayGroup);

    this.marksGroup = new THREE.Group();
    this.marksGroup.name = 'vref3d_spike_tape';
    this.overlayGroup.add(this.marksGroup);

    this.pathsGroup = new THREE.Group();
    this.pathsGroup.name = 'vref3d_motion_paths';
    this.overlayGroup.add(this.pathsGroup);

    this.axis180Group = new THREE.Group();
    this.axis180Group.name = 'vref3d_axis_180';
    this.overlayGroup.add(this.axis180Group);

    const axisGeom = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-4, 0.012, 0),
      new THREE.Vector3(4, 0.012, 0),
    ]);
    this.axisLineMat = new THREE.LineDashedMaterial({
      color: '#f59e0b',
      dashSize: 0.28,
      gapSize: 0.14,
      toneMapped: false,
    });
    this.axisLine = new THREE.Line(axisGeom, this.axisLineMat);
    this.axisLine.computeLineDistances();
    this.axis180Group.add(this.axisLine);

    this.axisSideArrow = new THREE.ArrowHelper(
      new THREE.Vector3(0, 0, 1),
      new THREE.Vector3(0, 0.02, 0),
      1.1,
      0x22c55e,
      0.24,
      0.14,
    );
    this.axis180Group.add(this.axisSideArrow);
    this.axis180Group.visible = false;

    this.occlusionGroup = new THREE.Group();
    this.occlusionGroup.name = 'vref3d_occlusion_ray';
    this.overlayGroup.add(this.occlusionGroup);

    const occGeom = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0, 0, -1),
    ]);
    this.occlusionClearMat = new THREE.LineBasicMaterial({
      color: '#22c55e',
      toneMapped: false,
    });
    this.occlusionBlockedMat = new THREE.LineBasicMaterial({
      color: '#ef4444',
      toneMapped: false,
    });
    this.occlusionLine = new THREE.Line(occGeom, this.occlusionClearMat);
    this.occlusionGroup.add(this.occlusionLine);

    this.occlusionHitDot = new THREE.Mesh(
      new THREE.SphereGeometry(0.08, 12, 10),
      new THREE.MeshBasicMaterial({ color: '#ef4444', toneMapped: false }),
    );
    this.occlusionHitDot.visible = false;
    this.occlusionGroup.add(this.occlusionHitDot);
    this.occlusionGroup.visible = false;

    this.shotCamHelper = new THREE.CameraHelper(this.shotCamera);
    this.shotCamHelper.visible = false;
    this.overlayGroup.add(this.shotCamHelper);

    // Pointer listeners for raycast selection
    canvas.addEventListener('pointerdown', this.handlePointerDown);
    canvas.addEventListener('pointerup', this.handlePointerUp);

    this.resize();
    this.syncOverlayVisibility();
  }

  /** Resizes the renderer and cameras to explicit CSS pixel dimensions or container bounds. */
  resize(width?: number, height?: number): void {
    if (this.disposed) return;
    const parent = this.canvas.parentElement;
    const w = Math.max(
      1,
      Math.floor(width ?? (parent?.clientWidth || this.canvas.clientWidth || this.viewportWidth)),
    );
    const h = Math.max(
      1,
      Math.floor(height ?? (parent?.clientHeight || this.canvas.clientHeight || this.viewportHeight)),
    );
    this.viewportWidth = w;
    this.viewportHeight = h;

    const dpr = Math.min(
      this.maxPixelRatio,
      typeof window !== 'undefined' && window.devicePixelRatio ? window.devicePixelRatio : 1,
    );
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(w, h, false);

    const aspect = w / h;
    this.directorCamera.aspect = aspect;
    this.directorCamera.updateProjectionMatrix();
    this.shotCamera.aspect = aspect;
    this.shotCamera.updateProjectionMatrix();
  }

  /** Synchronizes scene actors, cuboid props, floor grid, and spike-tape marks with `ProjectState`. */
  syncProject(project: ProjectState | null, rigProfiles?: readonly RigProfile[]): void {
    if (this.disposed) return;
    if (rigProfiles && rigProfiles.length > 0) {
      this.rigProfiles = [...rigProfiles];
    }
    this.project = project;

    if (!project) {
      this.clearActors();
      this.clearProps();
      this.clearMarks();
      this.clearMotionPaths();
      this.detachGizmo();
      this.axis180Group.visible = false;
      this.occlusionGroup.visible = false;
      return;
    }

    // Update floor Y & grid size
    const floorY = project.stage.floor_y ?? 0;
    const [bx, bz] = project.stage.bounds_xz ?? [12, 12];
    const gridSize = Math.max(8, Math.ceil(Math.max(bx, bz) / 2) * 2 + 4);
    this.floorMesh.position.y = floorY - 0.002;
    this.envGroup.remove(this.gridHelper);
    this.gridHelper.dispose();
    this.gridHelper = new THREE.GridHelper(gridSize, gridSize, '#52525b', '#303038');
    this.gridHelper.position.y = floorY + 0.001;
    this.envGroup.add(this.gridHelper);

    // Sync actors (entity ID slots: 0 .. cast.length - 1)
    const nextActorIds = new Set(project.cast.map((a) => a.id));
    for (const [id, rec] of this.actors.entries()) {
      if (!nextActorIds.has(id)) {
        rec.instance.dispose();
        this.actors.delete(id);
      }
    }

    project.cast.forEach((actor, idx) => {
      const idColor = encodeEntityIdColor(idx);
      const existing = this.actors.get(actor.id);
      if (existing) {
        const mannequinChanged = existing.spec.mannequin_id !== actor.mannequin_id;
        existing.numericId = idx;
        existing.spec = actor;
        existing.idColor = idColor;
        existing.instance.setColor(actor.color);
        existing.instance.setHeight(actor.height_m);
        existing.instance.setIdColor(idColor);
        existing.instance.setSpawnPose(actor.spawn.position, actor.spawn.yaw_deg);
        existing.instance.setVisorVisible(this.display.showVisor);
        existing.instance.setLimbLuminance(this.display.limbLuminance);
        if (mannequinChanged) {
          existing.instance.setMannequinId(actor.mannequin_id);
          this.triggerMannequinLoad(existing.instance, actor.mannequin_id);
        }
      } else {
        const instance = new MannequinInstance({
          actorId: actor.id,
          mannequinId: actor.mannequin_id,
          color: actor.color,
          heightM: actor.height_m,
          idColor,
          limbLuminance: this.display.limbLuminance,
          visorVisible: this.display.showVisor,
          spawnPosition: actor.spawn.position,
          spawnYawDeg: actor.spawn.yaw_deg,
        });
        this.actorsGroup.add(instance.group);
        const rec: ActorRecord = {
          id: actor.id,
          numericId: idx,
          spec: actor,
          instance,
          idColor,
        };
        this.actors.set(actor.id, rec);
        this.triggerMannequinLoad(instance, actor.mannequin_id);
      }
    });

    // Sync cuboid props (entity ID slots follow actors to guarantee zero ID collision)
    const propOffset = project.cast.length;
    const nextPropIds = new Set(project.stage.props.map((p) => p.id));
    for (const [id, rec] of this.props.entries()) {
      if (!nextPropIds.has(id)) {
        this.disposePropRecord(rec);
        this.props.delete(id);
      }
    }

    project.stage.props.forEach((prop, idx) => {
      const idColor = encodeEntityIdColor(propOffset + idx);
      const existing = this.props.get(prop.id);
      if (existing) {
        const proto = getPropPrototypeGeometry(prop.kind, prop.label);
        if (existing.mesh.geometry !== proto.geometry) {
          existing.mesh.geometry = proto.geometry;
          existing.edges.geometry = proto.edgesGeometry;
        }
        existing.numericId = idx;
        existing.spec = prop;
        existing.idColor = idColor;
        existing.idMaskMat.color.set(idColor);
        existing.mesh.scale.set(prop.size[0], prop.size[1], prop.size[2]);
        this.updatePropColors(existing, prop.color || '#8C929A');
        this.applyPropStaticTransform(existing);
      } else {
        const rec = this.createPropRecord(prop, idx, idColor);
        this.propsGroup.add(rec.mesh);
        this.props.set(prop.id, rec);
      }
    });

    this.applyPreviewPassMaterials();
    this.rebuildSpikeTapeMarks();
    if (this.frameBuffer) {
      this.rebuildMotionPaths(this.frameBuffer);
      this.applyFrame(this.currentFrame, this.frameBuffer);
    } else {
      this.updateShotCamera(this.currentFrame);
      this.updateAxis180AndOcclusion(this.currentFrame);
    }
    this.refreshGizmoAttachment();
  }

  private triggerMannequinLoad(instance: MannequinInstance, mannequinId: string): void {
    const url = resolveMannequinUrl(mannequinId, this.assetBaseUrl);
    void instance.loadGlb(url, this.rigProfiles).then((loaded) => {
      if (this.disposed) return;
      this.applyPreviewPassMaterials();
      this.refreshGizmoAttachment();
      this.callbacks.onMannequinLoaded?.(instance.actorId, mannequinId, !loaded);
    });
  }

  /** Attaches or replaces the active binary `FrameBuffer` and rebuilds motion paths. */
  setFrameBuffer(frameBuffer: FrameBuffer | null): void {
    this.frameBuffer = frameBuffer;
    if (frameBuffer) {
      this.rebuildMotionPaths(frameBuffer);
      this.rebuildSpikeTapeMarks();
      this.applyFrame(this.currentFrame, frameBuffer);
    } else {
      this.clearMotionPaths();
    }
  }

  /** Updates viewport display toggles and mode without recreating WebGL resources. */
  setDisplayOptions(partial: Partial<ViewportDisplayOptions>): void {
    const prev = this.display;
    this.display = { ...this.display, ...partial };

    if (prev.showVisor !== this.display.showVisor) {
      for (const rec of this.actors.values()) {
        rec.instance.setVisorVisible(this.display.showVisor);
      }
    }
    if (prev.limbLuminance !== this.display.limbLuminance) {
      for (const rec of this.actors.values()) {
        rec.instance.setLimbLuminance(this.display.limbLuminance);
      }
    }
    if (
      prev.passPreview !== this.display.passPreview ||
      prev.propDisplayMode !== this.display.propDisplayMode
    ) {
      this.applyPreviewPassMaterials();
    }
    if (prev.gizmoMode !== this.display.gizmoMode) {
      this.transformControls.setMode(this.display.gizmoMode);
    }
    if (prev.gizmoSpace !== this.display.gizmoSpace) {
      this.transformControls.setSpace(this.display.gizmoSpace);
    }
    if (prev.useShotCameraAsMain !== this.display.useShotCameraAsMain) {
      this.orbitControls.enabled = !this.display.useShotCameraAsMain && !this.isDraggingGizmo;
      this.transformControls.camera = this.display.useShotCameraAsMain
        ? this.shotCamera
        : this.directorCamera;
    }

    this.syncOverlayVisibility();
    if (prev.mode !== this.display.mode) {
      this.refreshGizmoAttachment();
    }
  }

  setGizmoMode(mode: GizmoMode): void {
    this.setDisplayOptions({ gizmoMode: mode });
  }

  setGizmoSpace(space: GizmoSpace): void {
    this.setDisplayOptions({ gizmoSpace: space });
  }

  /** Updates the active selected entity and attaches/detaches `TransformControls`. */
  setSelection(selection: SelectionTarget): void {
    this.selection = selection;
    this.refreshGizmoAttachment();
  }

  /** Enables or pauses imperative 24 FPS playback inside the single RAF loop. */
  setPlayback(playing: boolean, loop = this.loop): void {
    this.playing = playing;
    this.loop = loop;
    this.lastTickMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
    this.playbackAccumSec = 0;
  }

  getCurrentFrame(): number {
    return this.currentFrame;
  }

  /** Smoothly frames the director camera around all current actors and props. */
  focusCameraOnScene(): void {
    this._tmpBox.makeEmpty();
    for (const rec of this.actors.values()) {
      this._tmpBox.expandByObject(rec.instance.group);
    }
    for (const rec of this.props.values()) {
      this._tmpBox.expandByObject(rec.mesh);
    }
    if (this._tmpBox.isEmpty()) {
      this.orbitControls.target.set(0, 1.0, 0);
      this.directorCamera.position.set(4.5, 3.2, 6.5);
      this.orbitControls.update();
      return;
    }
    const center = this._tmpBox.getCenter(this._tmpV1);
    const size = this._tmpBox.getSize(this._tmpV2);
    const radius = Math.max(1.5, size.length() * 0.55);
    this.orbitControls.target.copy(center);
    this.directorCamera.position.set(
      center.x + radius * 1.15,
      center.y + Math.max(1.4, radius * 0.72),
      center.z + radius * 1.55,
    );
    this.orbitControls.update();
  }

  /**
   * Imperatively applies compiled pose, dynamic prop pose, and camera buffers
   * for integer `frame` without triggering React state churn.
   */
  applyFrame(frame: number, frameBuffer?: FrameBuffer | null): void {
    if (this.disposed) return;
    if (frameBuffer !== undefined) {
      this.frameBuffer = frameBuffer;
    }

    const total = this.getDurationFrames();
    const clamped = Math.max(0, Math.min(Math.max(0, total - 1), Math.round(frame)));
    this.currentFrame = clamped;

    const fb = this.frameBuffer;
    const hasCompiledPacket = fb !== null && fb.rev > 0;
    for (const rec of this.actors.values()) {
      const root = fb?.getActorRoot(rec.numericId, clamped) ?? null;
      const deltas = fb?.getActorDeltaQuats(rec.numericId, clamped) ?? null;
      const hasActorPose =
        root !== null &&
        deltas !== null &&
        (hasCompiledPacket ||
          Math.abs(root[0]) > 1e-6 ||
          Math.abs(root[1]) > 1e-6 ||
          Math.abs(root[2]) > 1e-6);
      if (hasActorPose) {
        const worldPos = fb?.getActorWorldJoints(rec.numericId, clamped) ?? null;
        const fingers = fb?.getActorFingerQuats(rec.numericId, clamped) ?? null;
        rec.instance.applyFrame(root, deltas, worldPos, fingers);
      } else {
        rec.instance.applySpawnPose();
      }
    }

    for (const rec of this.props.values()) {
      const pose = fb?.getPropPose(rec.numericId, clamped) ?? null;
      if (pose && ((hasCompiledPacket && rec.spec.mode === 'dynamic') || this.hasNonZeroPropPose(pose))) {
        rec.mesh.position.set(pose[0], pose[1], pose[2]);
        rec.mesh.quaternion.set(pose[3], pose[4], pose[5], pose[6]).normalize();
      } else {
        this.applyPropStaticTransform(rec);
      }
    }

    this.updateShotCamera(clamped);
    this.updateAxis180AndOcclusion(clamped);

    if (!this.isDraggingGizmo) {
      this.syncGizmoProxyToCurrentPose();
    }

    if (this.display.passPreview === 'depth') {
      const { near, far } = this.getDepthRange(clamped);
      this.updateAllDepthUniforms(near, far);
    }
  }

  /** Rebuilds trajectory path ribbons from the latest `FrameBuffer` data. */
  rebuildMotionPaths(frameBuffer: FrameBuffer): void {
    this.clearMotionPaths();
    if (!this.project || frameBuffer.totalFrames < 2) return;

    const floorY = (this.project.stage.floor_y ?? 0) + 0.008;
    const total = Math.min(this.project.duration_frames, frameBuffer.totalFrames);
    const step = total > 240 ? Math.max(1, Math.floor(total / 240)) : 1;

    for (const rec of this.actors.values()) {
      const pts: THREE.Vector3[] = [];
      for (let f = 0; f < total; f += step) {
        const r = frameBuffer.getActorRoot(rec.numericId, f);
        if (!r) continue;
        pts.push(new THREE.Vector3(r[0], floorY, r[2]));
      }
      if (pts.length < 2) continue;

      // Measure total planar travel to skip empty static trajectories
      let travel = 0;
      for (let i = 1; i < pts.length; i++) {
        travel += pts[i].distanceTo(pts[i - 1]);
      }
      if (travel < 0.05) continue;

      // Flat translucent floor ribbon
      const halfWidth = 0.045;
      const positions = new Float32Array(pts.length * 2 * 3);
      const indices: number[] = [];
      const tangent = new THREE.Vector3();
      const perp = new THREE.Vector3();

      for (let i = 0; i < pts.length; i++) {
        const prev = pts[Math.max(0, i - 1)];
        const next = pts[Math.min(pts.length - 1, i + 1)];
        tangent.subVectors(next, prev);
        tangent.y = 0;
        if (tangent.lengthSq() < 1e-8) tangent.set(0, 0, 1);
        else tangent.normalize();
        perp.set(-tangent.z, 0, tangent.x).multiplyScalar(halfWidth);

        const base = i * 6;
        positions[base] = pts[i].x - perp.x;
        positions[base + 1] = floorY;
        positions[base + 2] = pts[i].z - perp.z;
        positions[base + 3] = pts[i].x + perp.x;
        positions[base + 4] = floorY;
        positions[base + 5] = pts[i].z + perp.z;

        if (i < pts.length - 1) {
          const a = i * 2;
          const b = a + 1;
          const c = a + 2;
          const d = a + 3;
          indices.push(a, c, b, b, c, d);
        }
      }

      const ribbonGeom = new THREE.BufferGeometry();
      ribbonGeom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      ribbonGeom.setIndex(indices);
      const ribbonMat = new THREE.MeshBasicMaterial({
        color: rec.spec.color,
        transparent: true,
        opacity: 0.28,
        side: THREE.DoubleSide,
        depthWrite: false,
        toneMapped: false,
      });
      const ribbon = new THREE.Mesh(ribbonGeom, ribbonMat);
      this.pathsGroup.add(ribbon);

      // Crisp center line on top of ribbon
      const lineGeom = new THREE.BufferGeometry().setFromPoints(
        pts.map((p) => new THREE.Vector3(p.x, floorY + 0.003, p.z)),
      );
      const lineMat = new THREE.LineBasicMaterial({
        color: rec.spec.color,
        transparent: true,
        opacity: 0.85,
        toneMapped: false,
      });
      const line = new THREE.Line(lineGeom, lineMat);
      this.pathsGroup.add(line);

      this.pathsDisposables.push(ribbonGeom, ribbonMat, lineGeom, lineMat);
    }
  }

  /** Rebuilds colored gaffer `spike-tape` floor marks for spawns, waypoints, and hit marks. */
  rebuildSpikeTapeMarks(): void {
    this.clearMarks();
    if (!this.project) return;
    const floorY = (this.project.stage.floor_y ?? 0) + 0.005;

    const addTapeTMark = (x: number, z: number, yawRad: number, colorHex: string, scale = 1.0) => {
      const g = new THREE.Group();
      g.position.set(x, floorY, z);
      g.rotation.y = yawRad;

      const mat = new THREE.MeshBasicMaterial({
        color: colorHex,
        side: THREE.DoubleSide,
        toneMapped: false,
      });
      const barGeom = new THREE.PlaneGeometry(0.42 * scale, 0.045 * scale);
      barGeom.rotateX(-Math.PI / 2);
      const stemGeom = new THREE.PlaneGeometry(0.045 * scale, 0.26 * scale);
      stemGeom.rotateX(-Math.PI / 2);

      const bar = new THREE.Mesh(barGeom, mat);
      const stem = new THREE.Mesh(stemGeom, mat);
      stem.position.z = 0.13 * scale; // points forward along +Z heading
      g.add(bar, stem);
      this.marksGroup.add(g);
      this.marksDisposables.push(barGeom, stemGeom, mat);
    };

    const addTapeXMark = (x: number, z: number, colorHex: string, scale = 0.85) => {
      const g = new THREE.Group();
      g.position.set(x, floorY + 0.001, z);
      const mat = new THREE.MeshBasicMaterial({
        color: colorHex,
        side: THREE.DoubleSide,
        toneMapped: false,
      });
      const stripGeom = new THREE.PlaneGeometry(0.32 * scale, 0.036 * scale);
      stripGeom.rotateX(-Math.PI / 2);
      const s1 = new THREE.Mesh(stripGeom, mat);
      s1.rotation.y = Math.PI / 4;
      const s2 = new THREE.Mesh(stripGeom, mat);
      s2.rotation.y = -Math.PI / 4;
      g.add(s1, s2);
      this.marksGroup.add(g);
      this.marksDisposables.push(stripGeom, mat);
    };

    // Actor spawn T-marks
    for (const actor of this.project.cast) {
      addTapeTMark(
        actor.spawn.position[0],
        actor.spawn.position[2],
        (actor.spawn.yaw_deg * Math.PI) / 180,
        actor.color,
        1.0,
      );
    }

    // Beat waypoints & hit-frame X-marks
    for (const beat of this.project.beats) {
      const ownerId = beat.mode === 'paired' ? beat.attacker : beat.actor_id;
      const ownerColor = ownerId ? (this.actors.get(ownerId)?.spec.color ?? '#eab308') : '#eab308';
      for (const wp of beat.waypoints_2d) {
        addTapeXMark(wp[0], wp[1], ownerColor, 0.7);
      }
      if (beat.contact && this.frameBuffer && beat.attacker && beat.defender) {
        const atk = this.actors.get(beat.attacker);
        const def = this.actors.get(beat.defender);
        if (atk && def) {
          const rA = this.frameBuffer.getActorRoot(atk.numericId, beat.contact.hit_frame);
          const rB = this.frameBuffer.getActorRoot(def.numericId, beat.contact.hit_frame);
          if (rA && rB) {
            addTapeXMark((rA[0] + rB[0]) * 0.5, (rA[2] + rB[2]) * 0.5, '#facc15', 1.15);
          }
        }
      }
    }
  }

  /** Starts the single `requestAnimationFrame` render & playback loop. */
  startLoop(): void {
    if (this.disposed || this.rafId !== null) return;
    this.lastTickMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const tick = (nowMs: number) => {
      if (this.disposed) {
        this.rafId = null;
        return;
      }
      this.rafId = requestAnimationFrame(tick);

      const dtSec = Math.min(0.1, Math.max(0, (nowMs - this.lastTickMs) / 1000));
      this.lastTickMs = nowMs;

      if (this.playing) {
        const fps = this.project?.fps || FPS;
        const frameDur = 1 / fps;
        this.playbackAccumSec += dtSec;
        if (this.playbackAccumSec >= frameDur) {
          const stepCount = Math.floor(this.playbackAccumSec / frameDur);
          this.playbackAccumSec -= stepCount * frameDur;
          const total = this.getDurationFrames();
          let next = this.currentFrame + stepCount;
          if (next >= total) {
            if (this.loop) {
              next = next % Math.max(1, total);
            } else {
              next = Math.max(0, total - 1);
              this.playing = false;
            }
          }
          if (next !== this.currentFrame) {
            this.applyFrame(next);
            this.callbacks.onFrameTick?.(next);
          }
        }
      }

      if (!this.display.useShotCameraAsMain) {
        this.orbitControls.update();
      }
      this.renderPreview();
    };
    this.rafId = requestAnimationFrame(tick);
  }

  /** Stops the `requestAnimationFrame` loop. */
  stopLoop(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  /** Renders a single interactive preview frame (main camera + optional PiP shot inset). */
  renderPreview(): void {
    if (this.disposed) return;
    const w = this.viewportWidth;
    const h = this.viewportHeight;

    this.scene.background = this.getBackgroundColor(this.display.passPreview);
    this.renderer.setScissorTest(false);
    this.renderer.setViewport(0, 0, w, h);
    this.renderer.clear(true, true, true);

    const mainCam = this.display.useShotCameraAsMain
      ? this.shotCamera
      : this.directorCamera;

    const prevHelperVis = this.shotCamHelper.visible;
    if (this.display.useShotCameraAsMain) {
      this.shotCamHelper.visible = false;
    }
    this.renderer.render(this.scene, mainCam);
    this.shotCamHelper.visible = prevHelperVis;

    // PiP active shot camera inset (top-right by default, configurable bottom-right)
    if (
      this.display.showPiP &&
      !this.display.useShotCameraAsMain &&
      w >= 320 &&
      h >= 200
    ) {
      const margin = 14;
      const pipW = Math.round(Math.max(160, Math.min(360, w * 0.27)));
      const pipH = Math.round(pipW * (9 / 16));
      if (pipW + margin * 2 < w && pipH + margin * 2 < h) {
        const pipX = w - pipW - margin;
        const pipY =
          this.display.pipPosition === 'bottom-right'
            ? margin
            : h - pipH - margin;

        const savedAspect = this.shotCamera.aspect;
        const savedOverlay = this.overlayGroup.visible;
        const savedGizmo = this.transformHelper.visible;
        const savedMarkers: boolean[] = [];
        for (const rec of this.actors.values()) {
          const mg = rec.instance.group.getObjectByName(`actor_joint_markers:${rec.id}`);
          savedMarkers.push(mg ? mg.visible : false);
          if (mg) mg.visible = false;
        }

        this.overlayGroup.visible = false;
        this.transformHelper.visible = false;
        this.shotCamera.aspect = pipW / pipH;
        this.shotCamera.updateProjectionMatrix();

        // Dark 2px frame border via slightly larger scissor clear
        this.renderer.setScissorTest(true);
        this.renderer.setScissor(pipX - 2, pipY - 2, pipW + 4, pipH + 4);
        this.renderer.setClearColor('#3f3f46', 1);
        this.renderer.clear(true, true, false);

        this.renderer.setViewport(pipX, pipY, pipW, pipH);
        this.renderer.setScissor(pipX, pipY, pipW, pipH);
        this.renderer.clear(true, true, true);
        this.renderer.render(this.scene, this.shotCamera);
        this.renderer.setScissorTest(false);

        // Restore preview state
        this.shotCamera.aspect = savedAspect;
        this.shotCamera.updateProjectionMatrix();
        this.overlayGroup.visible = savedOverlay;
        this.transformHelper.visible = savedGizmo;
        let mi = 0;
        for (const rec of this.actors.values()) {
          const mg = rec.instance.group.getObjectByName(`actor_joint_markers:${rec.id}`);
          if (mg) mg.visible = savedMarkers[mi];
          mi += 1;
        }
      }
    }
  }

  /** Locks or clears explicit global `near`/`far` range for multi-frame `depth.mp4` exports. */
  setExportDepthRange(near: number | null, far: number | null): void {
    if (near !== null && far !== null && far > near && near > 0) {
      this.exportDepthOverride = { near, far };
    } else {
      this.exportDepthOverride = null;
    }
  }

  /** Computes a stable normalized inverse-depth `[near, far]` bracket around active entities. */
  getDepthRange(frame?: number): { near: number; far: number } {
    if (this.exportDepthOverride) {
      return { ...this.exportDepthOverride };
    }
    if (frame !== undefined && frame !== this.currentFrame) {
      this.updateShotCamera(frame);
    }
    this.shotCamera.updateMatrixWorld(true);
    const camPos = this.shotCamera.position;
    this.shotCamera.getWorldDirection(this._tmpV3);

    let minZ = Number.POSITIVE_INFINITY;
    let maxZ = 0;

    for (const rec of this.actors.values()) {
      const root = rec.instance.getRootWorldPosition(this._tmpV1);
      const z = this._tmpV2.subVectors(root, camPos).dot(this._tmpV3);
      minZ = Math.min(minZ, z - 1.2);
      maxZ = Math.max(maxZ, z + 1.5);
    }
    for (const rec of this.props.values()) {
      const z = this._tmpV2.subVectors(rec.mesh.position, camPos).dot(this._tmpV3);
      const pad = Math.max(rec.spec.size[0], rec.spec.size[1], rec.spec.size[2]) * 0.85;
      minZ = Math.min(minZ, z - pad);
      maxZ = Math.max(maxZ, z + pad);
    }

    if (!Number.isFinite(minZ) || maxZ <= 0.5) {
      return { near: 0.25, far: 25.0 };
    }
    const near = Math.max(0.15, Math.min(minZ, 5.0));
    const far = Math.max(near + 2.0, Math.min(80.0, maxZ + 3.0));
    return { near, far };
  }

  /** Returns inverse-depth quantile statistics from the most recent `depth` export render. */
  getLastDepthStats(): DepthQuantileStats | null {
    return this.lastDepthStats ? { ...this.lastDepthStats } : null;
  }

  /** Returns deterministic entity-to-hex map used by the `id_mask` export pass. */
  getEntityIdMap(): Record<string, string> {
    const out: Record<string, string> = {};
    for (const rec of this.actors.values()) {
      out[`actor:${rec.id}`] = rec.idColor;
    }
    for (const rec of this.props.values()) {
      out[`prop:${rec.id}`] = rec.idColor;
    }
    return out;
  }

  /**
   * Deterministically renders `frame` at exact `(width, height)` for the requested
   * `RenderPassMode` using the active shot camera and returns an upright `HTMLCanvasElement`.
   *
   * - Hides all editor overlays (grid, gizmos, joint markers, spike-tape, paths, 180° axis, rays).
   * - For `id_mask`: renders into an un-antialiased offscreen `WebGLRenderTarget` (`samples: 0`,
   *   `NearestFilter`, `#000000` background) so silhouettes have zero blended halo colors.
   * - For `depth`: renders normalized inverse depth `1/z` and populates `getLastDepthStats()`.
   * - Restores full preview state inside `finally`.
   */
  renderFrameForExport(
    frame: number,
    passMode: RenderPassMode,
    width: number,
    height: number,
  ): HTMLCanvasElement {
    const w = Math.max(2, Math.round(width));
    const h = Math.max(2, Math.round(height));
    const { canvas: outCanvas, ctx } = this.ensureExportCanvas(w, h);

    // Snapshot preview state
    const savedFrame = this.currentFrame;
    const savedPass = this.display.passPreview;
    const savedPixelRatio = this.renderer.getPixelRatio();
    this.renderer.getSize(this._savedSize);
    const savedBg = this.scene.background;
    const savedOverlayVis = this.overlayGroup.visible;
    const savedGridVis = this.gridHelper.visible;
    const savedFloorVis = this.floorMesh.visible;
    const savedGizmoVis = this.transformHelper.visible;
    const savedShotAspect = this.shotCamera.aspect;
    const savedScissor = this.renderer.getScissorTest();
    const savedRenderTarget = this.renderer.getRenderTarget();

    const savedMarkerVis: boolean[] = [];
    for (const rec of this.actors.values()) {
      const mg = rec.instance.group.getObjectByName(`actor_joint_markers:${rec.id}`);
      savedMarkerVis.push(mg ? mg.visible : false);
      if (mg) mg.visible = false;
    }

    try {
      this.applyFrame(frame);
      const { near, far } = this.getDepthRange(frame);
      this.applyPassMaterialsForMode(passMode, near, far, true);

      this.overlayGroup.visible = false;
      this.gridHelper.visible = false;
      this.transformHelper.visible = false;
      this.floorMesh.visible =
        passMode === 'id_mask'
          ? false
          : passMode === 'depth'
            ? this.display.includeFloorInDepth
            : true;

      this.scene.background = this.getBackgroundColor(passMode);
      this.shotCamera.aspect = w / h;
      this.shotCamera.updateProjectionMatrix();
      this.renderer.setScissorTest(false);

      if (passMode === 'id_mask' || passMode === 'depth') {
        // Un-antialiased offscreen render target (samples = 0, NearestFilter) guarantees:
        //  - zero MSAA blended edge colors on `id_mask` (strict anti-ID-swap)
        //  - exact pixel readback for `depth_meta.json` p01/p99 inverse-depth quantiles
        const rt = this.ensureExportRenderTarget(w, h);
        this.renderer.setRenderTarget(rt);
        this.renderer.setViewport(0, 0, w, h);
        this.renderer.clear(true, true, true);
        this.renderer.render(this.scene, this.shotCamera);

        const byteLen = w * h * 4;
        if (!this.exportPixelBuf || this.exportPixelBuf.length !== byteLen) {
          this.exportPixelBuf = new Uint8Array(byteLen);
        }
        this.renderer.readRenderTargetPixels(rt, 0, 0, w, h, this.exportPixelBuf);
        this.renderer.setRenderTarget(null);

        if (passMode === 'depth') {
          this.lastDepthStats = computeInverseDepthQuantiles(
            this.exportPixelBuf,
            near,
            far,
            { channelStride: 4, excludeZeroBackground: true },
          );
        }

        // WebGL readPixels is bottom-up; flip rows upright into 2D export canvas
        const imageData = ctx.createImageData(w, h);
        const dst = imageData.data;
        const src = this.exportPixelBuf;
        const rowBytes = w * 4;
        for (let y = 0; y < h; y++) {
          const srcOff = (h - 1 - y) * rowBytes;
          dst.set(src.subarray(srcOff, srcOff + rowBytes), y * rowBytes);
        }
        ctx.putImageData(imageData, 0, 0);
      } else {
        this.renderer.setRenderTarget(null);
        this.renderer.setPixelRatio(1);
        this.renderer.setSize(w, h, false);
        this.renderer.setViewport(0, 0, w, h);
        this.renderer.clear(true, true, true);
        this.renderer.render(this.scene, this.shotCamera);
        ctx.clearRect(0, 0, w, h);
        ctx.drawImage(this.canvas, 0, 0, w, h);
      }

      return outCanvas;
    } finally {
      this.renderer.setRenderTarget(savedRenderTarget);
      this.renderer.setPixelRatio(savedPixelRatio);
      this.renderer.setSize(
        Math.max(1, this._savedSize.x),
        Math.max(1, this._savedSize.y),
        false,
      );
      this.renderer.setScissorTest(savedScissor);

      this.scene.background = savedBg;
      this.overlayGroup.visible = savedOverlayVis;
      this.gridHelper.visible = savedGridVis;
      this.floorMesh.visible = savedFloorVis;
      this.transformHelper.visible = savedGizmoVis;
      this.shotCamera.aspect = savedShotAspect;
      this.shotCamera.updateProjectionMatrix();

      let mi = 0;
      for (const rec of this.actors.values()) {
        const mg = rec.instance.group.getObjectByName(`actor_joint_markers:${rec.id}`);
        if (mg) mg.visible = savedMarkerVis[mi];
        mi += 1;
      }

      const { near, far } = this.getDepthRange(savedFrame);
      this.applyPassMaterialsForMode(savedPass, near, far, false);
      if (savedFrame !== this.currentFrame) {
        this.applyFrame(savedFrame);
      }
    }
  }

  /** Disposes all Three.js resources, DOM listeners, and offscreen targets. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.stopLoop();

    this.canvas.removeEventListener('pointerdown', this.handlePointerDown);
    this.canvas.removeEventListener('pointerup', this.handlePointerUp);
    this.transformControls.removeEventListener(
      'dragging-changed',
      this.handleGizmoDraggingChanged,
    );
    this.transformControls.removeEventListener('objectChange', this.handleGizmoObjectChange);
    this.transformControls.detach();
    this.transformControls.dispose();
    this.orbitControls.dispose();

    this.clearActors();
    this.clearProps();
    this.clearMarks();
    this.clearMotionPaths();

    this.unitBoxGeom.dispose();
    this.unitEdgesGeom.dispose();

    this.floorMesh.geometry.dispose();
    this.floorPreviewMat.dispose();
    disposeOwnedMaterial(this.floorTrueGreyMat);
    disposeOwnedMaterial(this.floorDepthMat);
    disposeOwnedMaterial(this.floorNormalMat);
    this.gridHelper.dispose();

    this.axisLine.geometry.dispose();
    this.axisLineMat.dispose();
    this.axisSideArrow.dispose();
    this.occlusionLine.geometry.dispose();
    this.occlusionClearMat.dispose();
    this.occlusionBlockedMat.dispose();
    this.occlusionHitDot.geometry.dispose();
    (this.occlusionHitDot.material as THREE.Material).dispose();
    this.shotCamHelper.dispose();

    if (this.exportTarget) {
      this.exportTarget.dispose();
      this.exportTarget = null;
    }
    this.exportPixelBuf = null;
    this.exportCanvas = null;
    this.exportCtx = null;

    this.renderer.dispose();
  }

  // ---------------------------------------------------------------------------
  // Private helpers
  // ---------------------------------------------------------------------------

  private getDurationFrames(): number {
    return Math.max(
      1,
      this.project?.duration_frames ?? this.frameBuffer?.totalFrames ?? 240,
    );
  }

  private getBackgroundColor(mode: RenderPassMode): THREE.Color {
    switch (mode) {
      case 'id_mask':
      case 'depth':
        return this._bgColor.set(BLACK_BG_HEX);
      case 'true_grey':
        return this._bgColor.set(TRUE_GREY_BG_HEX);
      case 'normal':
        return this._bgColor.set(NORMAL_BG_HEX);
      default:
        return this._bgColor.set(PREVIEW_BG_HEX);
    }
  }

  private ensureExportCanvas(
    width: number,
    height: number,
  ): { canvas: HTMLCanvasElement; ctx: CanvasRenderingContext2D } {
    if (!this.exportCanvas) {
      this.exportCanvas = document.createElement('canvas');
    }
    if (this.exportCanvas.width !== width || this.exportCanvas.height !== height) {
      this.exportCanvas.width = width;
      this.exportCanvas.height = height;
    }
    if (!this.exportCtx) {
      const ctx = this.exportCanvas.getContext('2d', { willReadFrequently: false });
      if (!ctx) {
        throw new Error('Failed to acquire 2D canvas context for multi-pass export');
      }
      this.exportCtx = ctx;
    }
    return { canvas: this.exportCanvas, ctx: this.exportCtx };
  }

  private ensureExportRenderTarget(width: number, height: number): THREE.WebGLRenderTarget {
    if (
      this.exportTarget &&
      this.exportTarget.width === width &&
      this.exportTarget.height === height
    ) {
      return this.exportTarget;
    }
    if (this.exportTarget) {
      this.exportTarget.dispose();
    }
    this.exportTarget = new THREE.WebGLRenderTarget(width, height, {
      samples: 0,
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      generateMipmaps: false,
      depthBuffer: true,
      stencilBuffer: false,
      type: THREE.UnsignedByteType,
      format: THREE.RGBAFormat,
    });
    return this.exportTarget;
  }

  private createPropRecord(prop: PropSpec, numericId: number, idColor: string): PropRecord {
    const color = prop.color || '#8C929A';
    const solidMat = createPropMaterial('solid', color);
    const wireframeMat = createPropMaterial('wireframe', color);
    const ghostMat = createPropMaterial('ghost', color);
    const edgeMat = new THREE.LineBasicMaterial({
      color: '#e4e4e7',
      transparent: true,
      opacity: 0.72,
      toneMapped: false,
    });
    const trueGreyMat = createTrueGreyMaterial();
    const depthMat = createInverseDepthMaterial(0.25, 30.0);
    const normalMat = createCameraNormalMaterial();
    const idMaskMat = createIdMaskMaterial(idColor);

    const proto = getPropPrototypeGeometry(prop.kind, prop.label);
    const mesh = new THREE.Mesh(proto.geometry, solidMat);
    mesh.name = `prop:${prop.id}`;
    mesh.scale.set(prop.size[0], prop.size[1], prop.size[2]);
    mesh.userData = { entityKind: 'prop', propId: prop.id };

    const edges = new THREE.LineSegments(proto.edgesGeometry, edgeMat);
    edges.name = `prop_edges:${prop.id}`;
    mesh.add(edges);

    const rec: PropRecord = {
      id: prop.id,
      numericId,
      spec: prop,
      mesh,
      edges,
      edgeMat,
      solidMat,
      wireframeMat,
      ghostMat,
      trueGreyMat,
      depthMat,
      normalMat,
      idMaskMat,
      idColor,
    };
    this.applyPropStaticTransform(rec);
    return rec;
  }

  private updatePropColors(rec: PropRecord, colorHex: string): void {
    (rec.solidMat as THREE.MeshMatcapMaterial).color.set(colorHex);
    (rec.wireframeMat as THREE.MeshBasicMaterial).color.set(colorHex);
    (rec.ghostMat as THREE.MeshMatcapMaterial).color.set(colorHex);
  }

  private applyPropStaticTransform(rec: PropRecord): void {
    const p = rec.spec;
    rec.mesh.position.set(p.position[0], p.position[1], p.position[2]);
    if (p.rotation_xyzw && !isIdentityQuat(p.rotation_xyzw)) {
      rec.mesh.quaternion
        .set(p.rotation_xyzw[0], p.rotation_xyzw[1], p.rotation_xyzw[2], p.rotation_xyzw[3])
        .normalize();
    } else {
      const rad = ((p.yaw_deg ?? 0) * Math.PI) / 180;
      rec.mesh.quaternion.set(0, Math.sin(rad * 0.5), 0, Math.cos(rad * 0.5));
    }
  }

  private hasNonZeroPropPose(pose: Float32Array): boolean {
    return (
      Math.abs(pose[0]) > 1e-6 ||
      Math.abs(pose[1]) > 1e-6 ||
      Math.abs(pose[2]) > 1e-6 ||
      Math.abs(pose[3]) > 1e-6 ||
      Math.abs(pose[4]) > 1e-6 ||
      Math.abs(pose[5]) > 1e-6
    );
  }

  private disposePropRecord(rec: PropRecord): void {
    rec.mesh.removeFromParent();
    disposeOwnedMaterial(rec.solidMat);
    disposeOwnedMaterial(rec.wireframeMat);
    disposeOwnedMaterial(rec.ghostMat);
    rec.edgeMat.dispose();
    disposeOwnedMaterial(rec.trueGreyMat);
    disposeOwnedMaterial(rec.depthMat);
    disposeOwnedMaterial(rec.normalMat);
    disposeOwnedMaterial(rec.idMaskMat);
  }

  private applyPreviewPassMaterials(): void {
    const { near, far } = this.getDepthRange(this.currentFrame);
    this.applyPassMaterialsForMode(this.display.passPreview, near, far, false);
  }

  private applyPassMaterialsForMode(
    mode: RenderPassMode,
    near: number,
    far: number,
    isExport: boolean,
  ): void {
    for (const rec of this.actors.values()) {
      rec.instance.setPassMode(mode, rec.idColor, near, far);
    }

    for (const rec of this.props.values()) {
      switch (mode) {
        case 'color_clay': {
          const dm = this.display.propDisplayMode;
          rec.mesh.material =
            dm === 'wireframe'
              ? rec.wireframeMat
              : dm === 'ghost'
                ? rec.ghostMat
                : rec.solidMat;
          rec.edges.visible = dm === 'wireframe' || (!isExport && dm === 'ghost') || (!isExport && this.isPropSelected(rec.id));
          rec.edgeMat.color.set(this.isPropSelected(rec.id) && !isExport ? '#38bdf8' : '#d4d4d8');
          rec.edgeMat.opacity = dm === 'wireframe' ? 0.92 : 0.45;
          break;
        }
        case 'true_grey':
          rec.mesh.material = rec.trueGreyMat;
          rec.edges.visible = false;
          break;
        case 'depth':
          updateInverseDepthRange(rec.depthMat, near, far);
          rec.mesh.material = rec.depthMat;
          rec.edges.visible = false;
          break;
        case 'normal':
          rec.mesh.material = rec.normalMat;
          rec.edges.visible = false;
          break;
        case 'id_mask':
          rec.mesh.material = rec.idMaskMat;
          rec.edges.visible = false;
          break;
      }
    }

    switch (mode) {
      case 'true_grey':
        this.floorMesh.material = this.floorTrueGreyMat;
        break;
      case 'depth':
        updateInverseDepthRange(this.floorDepthMat, near, far);
        this.floorMesh.material = this.floorDepthMat;
        break;
      case 'normal':
        this.floorMesh.material = this.floorNormalMat;
        break;
      default:
        this.floorMesh.material = this.floorPreviewMat;
        break;
    }
    this.floorMesh.visible = mode !== 'id_mask';
  }

  private updateAllDepthUniforms(near: number, far: number): void {
    updateInverseDepthRange(this.floorDepthMat, near, far);
    for (const rec of this.actors.values()) {
      rec.instance.setPassMode('depth', rec.idColor, near, far);
    }
    for (const rec of this.props.values()) {
      updateInverseDepthRange(rec.depthMat, near, far);
    }
  }

  private isPropSelected(propId: string): boolean {
    return (
      (this.selection?.kind === 'prop' && this.selection.id === propId) ||
      (this.selection?.kind === 'prop_event' && this.selection.propId === propId)
    );
  }

  private syncOverlayVisibility(): void {
    this.marksGroup.visible = this.display.showMarks;
    this.pathsGroup.visible = this.display.showMarks;
    this.shotCamHelper.visible =
      this.display.mode === 'shoot' && !this.display.useShotCameraAsMain;
    this.updateAxis180AndOcclusion(this.currentFrame);

    const showJointMarkers = this.display.mode === 'move';
    const selectedActorForJoint =
      this.selection?.kind === 'joint'
        ? this.selection.actorId
        : this.selection?.kind === 'actor'
          ? this.selection.id
          : null;
    const selectedJoint =
      this.selection?.kind === 'joint' ? this.selection.joint : null;

    for (const rec of this.actors.values()) {
      const visible =
        showJointMarkers &&
        (selectedActorForJoint === null || selectedActorForJoint === rec.id);
      rec.instance.setJointMarkersVisible(
        visible,
        rec.id === selectedActorForJoint ? selectedJoint : null,
      );
    }
  }

  private findActiveShot(frame: number): ShotSpec | null {
    if (!this.project || this.project.shots.length === 0) return null;
    const shotIdx = this.frameBuffer?.getShotIdx(frame) ?? -1;
    if (shotIdx >= 0 && shotIdx < this.project.shots.length) {
      return this.project.shots[shotIdx];
    }
    for (const shot of this.project.shots) {
      if (frame >= shot.frames.start && frame < shot.frames.end) {
        return shot;
      }
    }
    return this.project.shots[0] ?? null;
  }

  private updateShotCamera(frame: number): void {
    const camBuf = this.frameBuffer?.getCamera(frame) ?? null;
    if (camBuf && camBuf.length >= 10) {
      const [px, py, pz, tx, ty, tz, fovDeg, rollDeg, shakeX, shakeY] = camBuf;
      this.shotCamera.position.set(px, py, pz);
      const clampedFov =
        Number.isFinite(fovDeg) && fovDeg >= 8 && fovDeg <= 120 ? fovDeg : 39.6;
      if (Math.abs(this.shotCamera.fov - clampedFov) > 1e-4) {
        this.shotCamera.fov = clampedFov;
        this.shotCamera.updateProjectionMatrix();
      }
      this.shotCamera.up.set(0, 1, 0);
      this.shotCamera.lookAt(tx + shakeX, ty + shakeY, tz);
      if (Number.isFinite(rollDeg) && Math.abs(rollDeg) > 1e-4) {
        this.shotCamera.rotateZ((rollDeg * Math.PI) / 180);
      }
      this.shotCamera.updateMatrixWorld(true);
      this.shotCamHelper.update();
      return;
    }

    // Fallback: position from active ShotSpec and subject centroid
    const shot = this.findActiveShot(frame);
    const sensorH = this.project?.camera_rules.sensor_height_mm ?? 24;
    const lensMm = shot?.lens_mm ?? this.project?.camera_rules.default_lens_mm ?? 35;
    const fov = computeVerticalFovDeg(lensMm, sensorH);
    if (Math.abs(this.shotCamera.fov - fov) > 1e-4) {
      this.shotCamera.fov = fov;
      this.shotCamera.updateProjectionMatrix();
    }

    const focusCenter = this._tmpV1.set(0, 1.0, 0);
    const subjectIds =
      shot && shot.subject_ids.length > 0
        ? shot.subject_ids
        : (this.project?.cast.map((a) => a.id) ?? []);
    let count = 0;
    this._tmpV2.set(0, 0, 0);
    for (const id of subjectIds) {
      const rec = this.actors.get(id);
      if (!rec) continue;
      rec.instance.getRootWorldPosition(this._tmpV3);
      this._tmpV2.add(this._tmpV3);
      count += 1;
    }
    if (count > 0) {
      focusCenter.copy(this._tmpV2).divideScalar(count);
    }

    const dist = shot?.distance_m ?? 4.2;
    const height = shot?.height_m ?? 1.5;
    const azRad = ((shot?.azimuth_deg ?? 0) * Math.PI) / 180;
    const side = this.project?.camera_rules.axis_side ?? 1;
    this.shotCamera.position.set(
      focusCenter.x + Math.sin(azRad) * dist,
      height,
      focusCenter.z + Math.cos(azRad) * dist * side,
    );
    this.shotCamera.up.set(0, 1, 0);
    this.shotCamera.lookAt(focusCenter);
    if (shot?.roll_deg) {
      this.shotCamera.rotateZ((shot.roll_deg * Math.PI) / 180);
    }
    this.shotCamera.updateMatrixWorld(true);
    this.shotCamHelper.update();
  }

  private updateAxis180AndOcclusion(frame: number): void {
    if (!this.project || !this.display.showAxis180) {
      this.axis180Group.visible = false;
      this.occlusionGroup.visible = false;
      return;
    }

    const floorY = (this.project.stage.floor_y ?? 0) + 0.014;
    const activeShot = this.findActiveShot(frame);

    // Pick 2 primary actors for the 180° Line-of-Action
    const candidateIds =
      activeShot && activeShot.subject_ids.length >= 2
        ? activeShot.subject_ids
        : this.project.cast.map((a) => a.id);

    const aRec = candidateIds[0] ? this.actors.get(candidateIds[0]) : undefined;
    const bRec = candidateIds[1] ? this.actors.get(candidateIds[1]) : undefined;

    if (aRec && bRec) {
      const pA = aRec.instance.getRootWorldPosition(this._tmpV1);
      const pB = bRec.instance.getRootWorldPosition(this._tmpV2);
      const dir = this._tmpV3.set(pB.x - pA.x, 0, pB.z - pA.z);
      if (dir.lengthSq() > 1e-4) {
        dir.normalize();
        const midX = (pA.x + pB.x) * 0.5;
        const midZ = (pA.z + pB.z) * 0.5;
        const halfLen = pA.distanceTo(pB) * 0.5 + 3.5;

        const posAttr = this.axisLine.geometry.getAttribute('position') as THREE.BufferAttribute;
        posAttr.setXYZ(0, midX - dir.x * halfLen, floorY, midZ - dir.z * halfLen);
        posAttr.setXYZ(1, midX + dir.x * halfLen, floorY, midZ + dir.z * halfLen);
        posAttr.needsUpdate = true;
        this.axisLine.computeLineDistances();

        const side = this.project.camera_rules.axis_side ?? 1;
        // Right-hand perpendicular vector on XZ floor indicating kept 180° camera side
        const perp = this._tmpV4.set(-dir.z * side, 0, dir.x * side).normalize();
        this.axisSideArrow.position.set(midX, floorY + 0.01, midZ);
        this.axisSideArrow.setDirection(perp);
        this.axis180Group.visible = true;
      } else {
        this.axis180Group.visible = false;
      }
    } else {
      this.axis180Group.visible = false;
    }

    // Hit-frame occlusion ray from active shot camera to contact midpoint
    const hitBeat = this.findNearestContactBeat(frame);
    if (!hitBeat || !hitBeat.contact || !hitBeat.attacker || !hitBeat.defender) {
      this.occlusionGroup.visible = false;
      return;
    }

    const atk = this.actors.get(hitBeat.attacker);
    const def = this.actors.get(hitBeat.defender);
    if (!atk || !def) {
      this.occlusionGroup.visible = false;
      return;
    }

    const nearHit =
      this.display.mode === 'shoot' ||
      Math.abs(frame - hitBeat.contact.hit_frame) <= 12;
    if (!nearHit) {
      this.occlusionGroup.visible = false;
      return;
    }

    const posA =
      atk.instance.getJointWorldPosition(hitBeat.contact.bone_a, this._tmpV1) ??
      atk.instance.getRootWorldPosition(this._tmpV1);
    const posB =
      def.instance.getJointWorldPosition(hitBeat.contact.bone_b, this._tmpV2) ??
      def.instance.getRootWorldPosition(this._tmpV2);
    const hitMid = this._tmpV3.addVectors(posA, posB).multiplyScalar(0.5);

    const origin = this.shotCamera.position;
    const rayDir = this._tmpV4.subVectors(hitMid, origin);
    const dist = rayDir.length();
    if (dist < 0.05) {
      this.occlusionGroup.visible = false;
      return;
    }
    rayDir.divideScalar(dist);

    // Raycast against all prop boxes and any non-participant actors
    const occluders: THREE.Object3D[] = [];
    for (const p of this.props.values()) {
      occluders.push(p.mesh);
    }
    for (const a of this.actors.values()) {
      if (a.id !== atk.id && a.id !== def.id) {
        occluders.push(...a.instance.getPickableBodyMeshes());
      }
    }

    this.raycaster.set(origin, rayDir);
    this.raycaster.near = 0.05;
    this.raycaster.far = Math.max(0.06, dist - 0.12);
    const hits = occluders.length > 0 ? this.raycaster.intersectObjects(occluders, false) : [];
    const occluded = hits.length > 0;

    const linePos = this.occlusionLine.geometry.getAttribute('position') as THREE.BufferAttribute;
    linePos.setXYZ(0, origin.x, origin.y, origin.z);
    linePos.setXYZ(1, hitMid.x, hitMid.y, hitMid.z);
    linePos.needsUpdate = true;
    this.occlusionLine.material = occluded
      ? this.occlusionBlockedMat
      : this.occlusionClearMat;

    if (occluded) {
      this.occlusionHitDot.position.copy(hits[0].point);
      this.occlusionHitDot.visible = true;
    } else {
      this.occlusionHitDot.visible = false;
    }
    this.occlusionGroup.visible = true;
  }

  private findNearestContactBeat(frame: number): BeatSpec | null {
    if (!this.project) return null;
    let best: BeatSpec | null = null;
    let bestDist = Number.POSITIVE_INFINITY;
    for (const beat of this.project.beats) {
      if (!beat.contact) continue;
      if (frame >= beat.frames.start && frame < beat.frames.end) {
        return beat;
      }
      const d = Math.abs(frame - beat.contact.hit_frame);
      if (d < bestDist) {
        bestDist = d;
        best = beat;
      }
    }
    return best;
  }

  // ---------------------------------------------------------------------------
  // Gizmo attachment & pointer picking
  // ---------------------------------------------------------------------------

  private detachGizmo(): void {
    this.gizmoAttachment = { kind: 'none' };
    this.transformControls.detach();
    this.transformHelper.visible = false;
  }

  private refreshGizmoAttachment(): void {
    this.syncOverlayVisibility();
    this.applyPreviewPassMaterials();

    const sel = this.selection;
    if (!sel || this.display.mode === 'export' || this.display.mode === 'shoot') {
      this.detachGizmo();
      return;
    }

    if (this.display.mode === 'stage') {
      if (sel.kind === 'prop' || sel.kind === 'prop_event') {
        const propId = sel.kind === 'prop' ? sel.id : sel.propId;
        const rec = this.props.get(propId);
        if (!rec) {
          this.detachGizmo();
          return;
        }
        this.gizmoAttachment = { kind: 'prop', propId };
        this.transformControls.setMode(this.display.gizmoMode);
        this.transformControls.attach(rec.mesh);
        this.transformHelper.visible = true;
        return;
      }
      if (sel.kind === 'actor') {
        const rec = this.actors.get(sel.id);
        if (!rec) {
          this.detachGizmo();
          return;
        }
        this.gizmoAttachment = { kind: 'actor_spawn', actorId: sel.id };
        const mode: GizmoMode =
          this.display.gizmoMode === 'rotate' ? 'rotate' : 'translate';
        this.transformControls.setMode(mode);
        this.syncGizmoProxyToCurrentPose();
        this.transformControls.attach(this.gizmoProxy);
        this.transformHelper.visible = true;
        return;
      }
      this.detachGizmo();
      return;
    }

    // Move mode: Hips root translation OR FK joint rotation ring
    if (this.display.mode === 'move') {
      if (sel.kind === 'joint') {
        const rec = this.actors.get(sel.actorId);
        if (!rec) {
          this.detachGizmo();
          return;
        }
        if (sel.joint === 'Hips' && this.display.gizmoMode === 'translate') {
          const rootPos = rec.instance.getRootWorldPosition(this._tmpV1);
          this.gizmoAttachment = {
            kind: 'joint_root',
            actorId: sel.actorId,
            frame: this.currentFrame,
            baseRootPos: [rootPos.x, rootPos.y, rootPos.z],
          };
          this.transformControls.setMode('translate');
          this.syncGizmoProxyToCurrentPose();
          this.transformControls.attach(this.gizmoProxy);
          this.transformHelper.visible = true;
          return;
        }
        // FK joint rotation ring (including Hips rotate when gizmoMode === 'rotate')
        this.attachFkRotationGizmo(rec, sel.joint);
        return;
      }
      if (sel.kind === 'actor') {
        const rec = this.actors.get(sel.id);
        if (!rec) {
          this.detachGizmo();
          return;
        }
        const rootPos = rec.instance.getRootWorldPosition(this._tmpV1);
        this.gizmoAttachment = {
          kind: 'joint_root',
          actorId: sel.id,
          frame: this.currentFrame,
          baseRootPos: [rootPos.x, rootPos.y, rootPos.z],
        };
        this.transformControls.setMode('translate');
        this.syncGizmoProxyToCurrentPose();
        this.transformControls.attach(this.gizmoProxy);
        this.transformHelper.visible = true;
        return;
      }
      if (sel.kind === 'prop' || sel.kind === 'prop_event') {
        const propId = sel.kind === 'prop' ? sel.id : sel.propId;
        const rec = this.props.get(propId);
        if (rec) {
          this.gizmoAttachment = { kind: 'prop', propId };
          this.transformControls.setMode(
            this.display.gizmoMode === 'scale' ? 'translate' : this.display.gizmoMode,
          );
          this.transformControls.attach(rec.mesh);
          this.transformHelper.visible = true;
          return;
        }
      }
    }

    this.detachGizmo();
  }

  private attachFkRotationGizmo(rec: ActorRecord, joint: Vref22JointName): void {
    const deltas = this.frameBuffer?.getActorDeltaQuats(rec.numericId, this.currentFrame);
    const worldDeltas = deltas ? accumulateWorldRotations(deltas) : null;
    const jIdx = VREF22_INDEX[joint];
    const baseDeltaQuat = rec.instance.getCanonicalDeltaQuat(joint);
    const worldJointDelta = worldDeltas ? worldDeltas[jIdx] : baseDeltaQuat;
    const parentWorldDelta = quatNormalize(
      quatMultiply(worldJointDelta, quatConjugate(baseDeltaQuat)),
    );

    this.gizmoAttachment = {
      kind: 'joint_fk',
      actorId: rec.id,
      frame: this.currentFrame,
      joint,
      baseDeltaQuat,
      parentWorldDelta,
      startProxyQuat: worldJointDelta,
    };
    this.transformControls.setMode('rotate');
    this.syncGizmoProxyToCurrentPose();
    this.transformControls.attach(this.gizmoProxy);
    this.transformHelper.visible = true;
  }

  private syncGizmoProxyToCurrentPose(): void {
    const att = this.gizmoAttachment;
    if (att.kind === 'actor_spawn') {
      const rec = this.actors.get(att.actorId);
      if (!rec) return;
      this.gizmoProxy.position.set(
        rec.spec.spawn.position[0],
        rec.spec.spawn.position[1],
        rec.spec.spawn.position[2],
      );
      const rad = (rec.spec.spawn.yaw_deg * Math.PI) / 180;
      this.gizmoProxy.quaternion.set(0, Math.sin(rad * 0.5), 0, Math.cos(rad * 0.5));
      this.gizmoProxy.scale.set(1, 1, 1);
    } else if (att.kind === 'joint_root') {
      const rec = this.actors.get(att.actorId);
      if (!rec) return;
      const p = rec.instance.getRootWorldPosition(this._tmpV1);
      this.gizmoProxy.position.copy(p);
      this.gizmoProxy.quaternion.identity();
      this.gizmoProxy.scale.set(1, 1, 1);
      att.frame = this.currentFrame;
      att.baseRootPos = [p.x, p.y, p.z];
    } else if (att.kind === 'joint_fk') {
      const rec = this.actors.get(att.actorId);
      if (!rec) return;
      const p =
        rec.instance.getJointWorldPosition(att.joint, this._tmpV1) ??
        rec.instance.getRootWorldPosition(this._tmpV1);
      this.gizmoProxy.position.copy(p);
      const deltas = this.frameBuffer?.getActorDeltaQuats(rec.numericId, this.currentFrame);
      const worldDeltas = deltas ? accumulateWorldRotations(deltas) : null;
      const q = worldDeltas ? worldDeltas[VREF22_INDEX[att.joint]] : IDENTITY_QUAT;
      this.gizmoProxy.quaternion.set(q[0], q[1], q[2], q[3]).normalize();
      this.gizmoProxy.scale.set(1, 1, 1);
      att.frame = this.currentFrame;
      att.baseDeltaQuat = rec.instance.getCanonicalDeltaQuat(att.joint);
      att.parentWorldDelta = quatNormalize(
        quatMultiply(q, quatConjugate(att.baseDeltaQuat)),
      );
      att.startProxyQuat = q;
    }
  }

  private buildTransformEvent(): TransformEvent | null {
    const att = this.gizmoAttachment;
    if (att.kind === 'none') return null;

    if (att.kind === 'prop') {
      const rec = this.props.get(att.propId);
      if (!rec) return null;
      const pos: Vec3 = [rec.mesh.position.x, rec.mesh.position.y, rec.mesh.position.z];
      const q = this._tmpQ1.copy(rec.mesh.quaternion).normalize();
      const size: Vec3 = [
        Math.max(0.05, rec.mesh.scale.x),
        Math.max(0.05, rec.mesh.scale.y),
        Math.max(0.05, rec.mesh.scale.z),
      ];
      rec.mesh.scale.set(size[0], size[1], size[2]);
      return {
        kind: 'prop',
        propId: rec.id,
        position: pos,
        rotation_xyzw: [q.x, q.y, q.z, q.w],
        yaw_deg: yawDegFromQuaternion(q),
        size,
        mode: this.display.gizmoMode,
        coalesceKey: `prop:${rec.id}:transform`,
      };
    }

    if (att.kind === 'actor_spawn') {
      const rec = this.actors.get(att.actorId);
      if (!rec) return null;
      const floorY = this.project?.stage.floor_y ?? 0;
      const pos: Vec3 = [this.gizmoProxy.position.x, floorY, this.gizmoProxy.position.z];
      this.gizmoProxy.position.y = floorY;
      const yawDeg = yawDegFromQuaternion(this.gizmoProxy.quaternion);
      rec.instance.setSpawnPose(pos, yawDeg);
      return {
        kind: 'actor_spawn',
        actorId: rec.id,
        position: pos,
        yaw_deg: yawDeg,
        mode: this.display.gizmoMode,
        coalesceKey: `actor:${rec.id}:spawn`,
      };
    }

    if (att.kind === 'joint_root') {
      const rec = this.actors.get(att.actorId);
      if (!rec) return null;
      const cur: Vec3 = [
        this.gizmoProxy.position.x,
        this.gizmoProxy.position.y,
        this.gizmoProxy.position.z,
      ];
      const delta: Vec3 = [
        cur[0] - att.baseRootPos[0],
        cur[1] - att.baseRootPos[1],
        cur[2] - att.baseRootPos[2],
      ];
      // Immediate visual feedback on local mannequin while WS patch is in flight
      const deltas = this.frameBuffer?.getActorDeltaQuats(rec.numericId, att.frame);
      if (deltas) {
        rec.instance.applyFrame(cur, deltas, null, null);
      }
      return {
        kind: 'joint_root',
        actorId: rec.id,
        frame: att.frame,
        root_pos: cur,
        root_delta_xyz: delta,
        coalesceKey: `pose:${rec.id}:${att.frame}:Hips`,
      };
    }

    if (att.kind === 'joint_fk') {
      const rec = this.actors.get(att.actorId);
      if (!rec) return null;
      const pq = this._tmpQ1.copy(this.gizmoProxy.quaternion).normalize();
      const currentWorldDelta: QuatXYZW = [pq.x, pq.y, pq.z, pq.w];
      // Convert canonical world delta back into local canonical bone delta
      const nextLocalDelta = quatNormalize(
        quatMultiply(quatConjugate(att.parentWorldDelta), currentWorldDelta),
      );
      // Immediate local preview on the target bone (skinned or flat rigid)
      const basis = rec.instance.getJointRestBasis(att.joint);
      const boneObj = rec.instance.getJointObject(att.joint);
      if (boneObj && basis) {
        if (rec.instance.isRigidFlat) {
          const worldQ = quatNormalize(quatMultiply(currentWorldDelta, basis.restWorld));
          boneObj.quaternion.set(worldQ[0], worldQ[1], worldQ[2], worldQ[3]);
        } else {
          const localQ = applyDeltaConjugation(
            basis.restLocal,
            nextLocalDelta,
            basis.parentRestWorld,
          );
          boneObj.quaternion.set(localQ[0], localQ[1], localQ[2], localQ[3]);
        }
      }
      return {
        kind: 'joint_fk',
        actorId: rec.id,
        frame: att.frame,
        joint: att.joint,
        quat_xyzw: nextLocalDelta,
        coalesceKey: `pose:${rec.id}:${att.frame}:${att.joint}`,
      };
    }

    return null;
  }

  private readonly handleGizmoDraggingChanged = (event: { value: unknown }): void => {
    const dragging = Boolean(event.value);
    const wasDragging = this.isDraggingGizmo;
    this.isDraggingGizmo = dragging;
    this.orbitControls.enabled = !dragging && !this.display.useShotCameraAsMain;

    if (wasDragging && !dragging) {
      const commitEvent = this.buildTransformEvent();
      if (commitEvent) {
        this.callbacks.onTransformCommit?.(commitEvent);
      }
      if (this.gizmoAttachment.kind === 'joint_root' || this.gizmoAttachment.kind === 'joint_fk') {
        this.syncGizmoProxyToCurrentPose();
      }
    }
  };

  private readonly handleGizmoObjectChange = (): void => {
    if (!this.isDraggingGizmo) return;
    const previewEvent = this.buildTransformEvent();
    if (previewEvent) {
      this.callbacks.onTransformPreview?.(previewEvent);
    }
  };

  private readonly handlePointerDown = (e: PointerEvent): void => {
    if (e.button !== 0) return;
    this.pointerDownPos = { x: e.clientX, y: e.clientY };
  };

  private readonly handlePointerUp = (e: PointerEvent): void => {
    if (e.button !== 0 || !this.pointerDownPos) return;
    const dx = e.clientX - this.pointerDownPos.x;
    const dy = e.clientY - this.pointerDownPos.y;
    this.pointerDownPos = null;

    if (this.isDraggingGizmo || Math.hypot(dx, dy) > 5) {
      return;
    }

    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    this.pointerNdc.set(
      ((e.clientX - rect.left) / rect.width) * 2 - 1,
      -((e.clientY - rect.top) / rect.height) * 2 + 1,
    );

    const pickCam = this.display.useShotCameraAsMain
      ? this.shotCamera
      : this.directorCamera;
    this.raycaster.setFromCamera(this.pointerNdc, pickCam);
    this.raycaster.near = 0.05;
    this.raycaster.far = 150;

    // 1. In Move mode, prioritize FK joint hit marker spheres so joint selection is effortless
    if (this.display.mode === 'move') {
      const jointTargets: THREE.Object3D[] = [];
      for (const rec of this.actors.values()) {
        const mg = rec.instance.group.getObjectByName(`actor_joint_markers:${rec.id}`);
        if (mg?.visible) {
          jointTargets.push(...rec.instance.getPickableJointMarkers());
        }
      }
      if (jointTargets.length > 0) {
        const jHits = this.raycaster.intersectObjects(jointTargets, false);
        if (jHits.length > 0) {
          const ud = jHits[0].object.userData as {
            actorId?: string;
            joint?: Vref22JointName;
          };
          if (ud.actorId && ud.joint) {
            const target: SelectionTarget = {
              kind: 'joint',
              actorId: ud.actorId,
              joint: ud.joint,
              frame: this.currentFrame,
            };
            this.setSelection(target);
            this.callbacks.onSelect?.(target);
            return;
          }
        }
      }
    }

    // 2. Pick actors and stage cuboid props
    const pickables: THREE.Object3D[] = [];
    for (const rec of this.props.values()) {
      pickables.push(rec.mesh);
    }
    for (const rec of this.actors.values()) {
      pickables.push(...rec.instance.getPickableBodyMeshes());
    }

    const hits = this.raycaster.intersectObjects(pickables, false);
    if (hits.length > 0) {
      const ud = hits[0].object.userData as {
        entityKind?: string;
        propId?: string;
        actorId?: string;
        joint?: Vref22JointName;
      };
      if (ud.entityKind === 'prop' && ud.propId) {
        const target: SelectionTarget = { kind: 'prop', id: ud.propId };
        this.setSelection(target);
        this.callbacks.onSelect?.(target);
        return;
      }
      if (ud.entityKind === 'actor' && ud.actorId) {
        if (this.display.mode === 'move' && ud.joint && VREF22_JOINTS.includes(ud.joint)) {
          const target: SelectionTarget = {
            kind: 'joint',
            actorId: ud.actorId,
            joint: ud.joint,
            frame: this.currentFrame,
          };
          this.setSelection(target);
          this.callbacks.onSelect?.(target);
          return;
        }
        const target: SelectionTarget = { kind: 'actor', id: ud.actorId };
        this.setSelection(target);
        this.callbacks.onSelect?.(target);
        return;
      }
    }

    // Clicked empty floor/sky -> clear selection
    this.setSelection(null);
    this.callbacks.onSelect?.(null);
  };

  private clearActors(): void {
    for (const rec of this.actors.values()) {
      rec.instance.dispose();
    }
    this.actors.clear();
  }

  private clearProps(): void {
    for (const rec of this.props.values()) {
      this.disposePropRecord(rec);
    }
    this.props.clear();
  }

  private clearMarks(): void {
    for (const child of [...this.marksGroup.children]) {
      this.marksGroup.remove(child);
    }
    for (const d of this.marksDisposables) {
      d.dispose();
    }
    this.marksDisposables = [];
  }

  private clearMotionPaths(): void {
    for (const child of [...this.pathsGroup.children]) {
      this.pathsGroup.remove(child);
    }
    for (const d of this.pathsDisposables) {
      d.dispose();
    }
    this.pathsDisposables = [];
  }
}
