import * as THREE from 'three';
import { GLTFLoader, type GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js';
import * as SkeletonUtils from 'three/examples/jsm/utils/SkeletonUtils.js';
import {
  VREF22_INDEX,
  VREF22_JOINTS,
  VREF22_PARENTS,
  type QuatXYZW,
  type RenderPassMode,
  type RigProfile,
  type Vec3,
  type Vref22JointName,
} from '../types/project';
import {
  IDENTITY_QUAT,
  VREF22_CANONICAL_HEIGHT_M,
  VREF22_HIP_HEIGHT_M,
  VREF22_REST_OFFSETS,
  accumulateWorldRotations,
  applyDeltaConjugation,
  classifyLimbSide,
  computeCanonicalWorldPositions,
  detectRigProfile,
  distributeSpineByProfile,
  findBoneByStrippedName,
  findCanonicalBoneMapping,
  normalizeRootScale,
  quatConjugate,
  quatFromUnitVectors,
  quatMultiply,
  quatNormalize,
  splitTwistRoll,
} from './mannequinMath';
import {
  applyLimbLuminance,
  createCameraNormalMaterial,
  createClayMaterial,
  createIdMaskMaterial,
  createInverseDepthMaterial,
  createTrueGreyMaterial,
  disposeOwnedMaterial,
  pickVisorContrastColor,
  updateInverseDepthRange,
} from './shaders';

/** Canonical finger joint naming order (SOMA-77 subset for optional `fingerRotXyzw`). */
const FINGER_CHAIN_NAMES = [
  'LeftHandThumb1',
  'LeftHandThumb2',
  'LeftHandThumb3',
  'LeftHandIndex1',
  'LeftHandIndex2',
  'LeftHandIndex3',
  'LeftHandMiddle1',
  'LeftHandMiddle2',
  'LeftHandMiddle3',
  'LeftHandRing1',
  'LeftHandRing2',
  'LeftHandRing3',
  'LeftHandPinky1',
  'LeftHandPinky2',
  'LeftHandPinky3',
  'RightHandThumb1',
  'RightHandThumb2',
  'RightHandThumb3',
  'RightHandIndex1',
  'RightHandIndex2',
  'RightHandIndex3',
  'RightHandMiddle1',
  'RightHandMiddle2',
  'RightHandMiddle3',
  'RightHandRing1',
  'RightHandRing2',
  'RightHandRing3',
  'RightHandPinky1',
  'RightHandPinky2',
  'RightHandPinky3',
] as const;

const SOMA_IDENTITY_MAP = Object.fromEntries(
  VREF22_JOINTS.map((j) => [j, [j]]),
) as Record<Vref22JointName, string[]>;

/**
 * Built-in offline fallback profiles matching `assets/rig_profiles/{soma77,soma22,mixamo,ue5}.json`
 * so `MannequinInstance` works immediately even before `/api/assets/rig-profiles` resolves.
 */
export const DEFAULT_RIG_PROFILES: readonly RigProfile[] = [
  {
    name: 'soma77',
    detect_patterns: ['^Hips$', '^Neck2$', '^LeftShin$', '^HeadEnd$', '^LeftHandIndex1$'],
    strip_suffix_regex: null,
    source_up_axis: 'Y',
    default_scale: 1.0,
    joint_map: SOMA_IDENTITY_MAP,
    spine_split: {},
    twist_bones: {},
    is_rigid_flat: false,
  },
  {
    name: 'mixamo',
    detect_patterns: [
      '^mixamorig[:_]?Hips$',
      '^mixamorig[:_]?LeftUpLeg$',
      '^mixamorig[:_]?RightUpLeg$',
      '^mixamorig[:_]?Spine2$',
    ],
    strip_suffix_regex: null,
    source_up_axis: 'Y',
    default_scale: 0.01,
    joint_map: {
      Hips: ['mixamorig:Hips', 'mixamorig_Hips', 'mixamorigHips', 'Hips'],
      Spine1: ['mixamorig:Spine', 'mixamorig_Spine', 'mixamorigSpine', 'Spine'],
      Spine2: ['mixamorig:Spine1', 'mixamorig_Spine1', 'mixamorigSpine1', 'Spine1'],
      Chest: ['mixamorig:Spine2', 'mixamorig_Spine2', 'mixamorigSpine2', 'Spine2'],
      Neck1: ['mixamorig:Neck', 'mixamorig_Neck', 'mixamorigNeck', 'Neck'],
      Head: ['mixamorig:Head', 'mixamorig_Head', 'mixamorigHead', 'Head'],
      LeftShoulder: ['mixamorig:LeftShoulder', 'mixamorig_LeftShoulder', 'mixamorigLeftShoulder'],
      LeftArm: ['mixamorig:LeftArm', 'mixamorig_LeftArm', 'mixamorigLeftArm'],
      LeftForeArm: ['mixamorig:LeftForeArm', 'mixamorig_LeftForeArm', 'mixamorigLeftForeArm'],
      LeftHand: ['mixamorig:LeftHand', 'mixamorig_LeftHand', 'mixamorigLeftHand'],
      RightShoulder: ['mixamorig:RightShoulder', 'mixamorig_RightShoulder', 'mixamorigRightShoulder'],
      RightArm: ['mixamorig:RightArm', 'mixamorig_RightArm', 'mixamorigRightArm'],
      RightForeArm: ['mixamorig:RightForeArm', 'mixamorig_RightForeArm', 'mixamorigRightForeArm'],
      RightHand: ['mixamorig:RightHand', 'mixamorig_RightHand', 'mixamorigRightHand'],
      LeftLeg: ['mixamorig:LeftUpLeg', 'mixamorig_LeftUpLeg', 'mixamorigLeftUpLeg'],
      LeftShin: ['mixamorig:LeftLeg', 'mixamorig_LeftLeg', 'mixamorigLeftLeg'],
      LeftFoot: ['mixamorig:LeftFoot', 'mixamorig_LeftFoot', 'mixamorigLeftFoot'],
      LeftToeBase: ['mixamorig:LeftToeBase', 'mixamorig_LeftToeBase', 'mixamorigLeftToeBase'],
      RightLeg: ['mixamorig:RightUpLeg', 'mixamorig_RightUpLeg', 'mixamorigRightUpLeg'],
      RightShin: ['mixamorig:RightLeg', 'mixamorig_RightLeg', 'mixamorigRightLeg'],
      RightFoot: ['mixamorig:RightFoot', 'mixamorig_RightFoot', 'mixamorigRightFoot'],
      RightToeBase: ['mixamorig:RightToeBase', 'mixamorig_RightToeBase', 'mixamorigRightToeBase'],
    },
    spine_split: {},
    twist_bones: {},
    is_rigid_flat: false,
  },
  {
    name: 'ue5',
    detect_patterns: [
      '^pelvis(_\\d+)?$',
      '^spine_01(_\\d+)?$',
      '^clavicle_l(_\\d+)?$',
      '^thigh_l(_\\d+)?$',
      '^calf_l(_\\d+)?$',
    ],
    strip_suffix_regex: '_\\d+$',
    source_up_axis: 'Z',
    default_scale: 1.0,
    joint_map: {
      Hips: ['pelvis', 'Pelvis'],
      Spine1: ['spine_01', 'Spine_01'],
      Spine2: ['spine_03', 'spine_02', 'Spine_03', 'Spine_02'],
      Chest: ['spine_05', 'spine_04', 'spine_03', 'Spine_05', 'Spine_04'],
      Neck1: ['neck_01', 'Neck_01'],
      Head: ['head', 'Head'],
      LeftShoulder: ['clavicle_l', 'Clavicle_L'],
      LeftArm: ['upperarm_l', 'UpperArm_L'],
      LeftForeArm: ['lowerarm_l', 'LowerArm_L'],
      LeftHand: ['hand_l', 'Hand_L'],
      RightShoulder: ['clavicle_r', 'Clavicle_R'],
      RightArm: ['upperarm_r', 'UpperArm_R'],
      RightForeArm: ['lowerarm_r', 'LowerArm_R'],
      RightHand: ['hand_r', 'Hand_R'],
      LeftLeg: ['thigh_l', 'Thigh_L'],
      LeftShin: ['calf_l', 'Calf_L'],
      LeftFoot: ['foot_l', 'Foot_L'],
      LeftToeBase: ['ball_l', 'Ball_L'],
      RightLeg: ['thigh_r', 'Thigh_R'],
      RightShin: ['calf_r', 'Calf_R'],
      RightFoot: ['foot_r', 'Foot_R'],
      RightToeBase: ['ball_r', 'Ball_R'],
    },
    spine_split: {
      Spine1: { spine_01: 0.5, spine_02: 0.5 },
      Spine2: { spine_03: 1.0 },
      Chest: { spine_04: 0.5, spine_05: 0.5 },
    },
    twist_bones: {
      upperarm_twist_01_l: ['upperarm_l', 0.5],
      lowerarm_twist_01_l: ['lowerarm_l', 0.5],
      upperarm_twist_01_r: ['upperarm_r', 0.5],
      lowerarm_twist_01_r: ['lowerarm_r', 0.5],
    },
    is_rigid_flat: false,
  },
  {
    name: 'soma22',
    detect_patterns: ['^Hips$', '^Spine1$', '^Spine2$', '^Chest$', '^Neck1$', '^LeftShin$'],
    strip_suffix_regex: null,
    source_up_axis: 'Y',
    default_scale: 1.0,
    joint_map: SOMA_IDENTITY_MAP,
    spine_split: {},
    twist_bones: {},
    is_rigid_flat: true,
  },
];

const MANNEQUIN_FILENAME_MAP: Record<string, string> = {
  'kimodo-soma77': 'kimodo-soma77.glb',
  soma77: 'kimodo-soma77.glb',
  Xbot: 'Xbot.glb',
  xbot: 'Xbot.glb',
  'ue5-manny': 'ue5-manny.glb',
  ue5: 'ue5-manny.glb',
  'soma-robot': 'soma-robot.glb',
  soma22: 'soma-robot.glb',
};

/** Resolves a `mannequin_id` to its static GLB endpoint path. */
export function resolveMannequinUrl(
  mannequinId: string,
  assetBaseUrl = '/api/assets/mannequins',
): string {
  const base = assetBaseUrl.replace(/\/+$/, '');
  if (mannequinId.endsWith('.glb') || mannequinId.startsWith('http://') || mannequinId.startsWith('https://')) {
    return mannequinId.startsWith('http') ? mannequinId : `${base}/${mannequinId.replace(/^\/+/, '')}`;
  }
  const filename = MANNEQUIN_FILENAME_MAP[mannequinId] ?? `${mannequinId}.glb`;
  return `${base}/${encodeURIComponent(filename)}`;
}

interface BoundBone {
  node: THREE.Object3D;
  restLocalQuat: QuatXYZW;
  restLocalPos: Vec3;
  parentRestWorldQuat: QuatXYZW;
  restWorldQuat: QuatXYZW;
  side: 'left' | 'right' | 'center';
}

interface BoundTwistBone {
  sourceCanon: Vref22JointName;
  twistBone: BoundBone;
  ratio: number;
  /** Roll axis in canonical rest-pose world space (unit length). */
  canonicalAxis: Vec3;
  /** Optional sibling distal canonical child that must inherit the split twist so world orientation stays exact. */
  distalCanonChild: Vref22JointName | null;
}

interface SkinnedVertexLuminanceCache {
  mesh: THREE.SkinnedMesh;
  /** Per-vertex side: -1 = right, 0 = center, +1 = left. */
  vertexSides: Int8Array;
  colorAttr: THREE.BufferAttribute;
}

export interface MannequinInitOptions {
  actorId: string;
  mannequinId: string;
  color: string;
  heightM: number;
  idColor: string;
  limbLuminance?: boolean;
  limbLuminanceDelta?: number;
  visorVisible?: boolean;
  spawnPosition?: Vec3;
  spawnYawDeg?: number;
}

const DEFAULT_LIMB_DELTA = 0.06;

const sharedGlbPromiseCache = new Map<string, Promise<GLTF>>();

/** Loads and caches a GLB file once per URL so multiple actors share parsed assets. */
export function loadCachedGlb(url: string, loader?: GLTFLoader): Promise<GLTF> {
  if (loader) {
    return loader.loadAsync(url);
  }
  let promise = sharedGlbPromiseCache.get(url);
  if (!promise) {
    const gltfLoader = new GLTFLoader();
    promise = gltfLoader.loadAsync(url).catch((err) => {
      sharedGlbPromiseCache.delete(url);
      throw err;
    });
    sharedGlbPromiseCache.set(url, promise);
  }
  return promise;
}

/** Clears the shared GLB loader cache (mainly for tests or full reload). */
export function clearSharedGlbCache(): void {
  sharedGlbPromiseCache.clear();
}

function readQuatFromBuffer(buf: Float32Array | readonly number[], jointIdx: number): QuatXYZW {
  const base = jointIdx * 4;
  if (base + 3 >= buf.length) return IDENTITY_QUAT;
  return quatNormalize([buf[base], buf[base + 1], buf[base + 2], buf[base + 3]]);
}

function toQuatTuple(q: THREE.Quaternion): QuatXYZW {
  return quatNormalize([q.x, q.y, q.z, q.w]);
}

/**
 * Runtime 3D mannequin controller supporting all 4 downloaded reference rigs
 * (`kimodo-soma77.glb`, `Xbot.glb` w/ `scale=0.01`, `ue5-manny.glb` w/ 5-spine
 * & twist bones, `soma-robot.glb` flat rigid nodes) plus an articulated procedural
 * capsule fallback rig used while loading or when offline.
 */
export class MannequinInstance {
  readonly actorId: string;
  readonly group: THREE.Group;

  private _mannequinId: string;
  private _color: string;
  private _heightM: number;
  private _idColor: string;
  private _limbLuminanceEnabled: boolean;
  private _limbLuminanceDelta: number;
  private _visorVisible: boolean;
  private _passMode: RenderPassMode = 'color_clay';
  private _depthNear = 0.25;
  private _depthFar = 30.0;

  private _isFallback = true;
  private _isLoaded = false;
  private _isRigidFlat = false;
  private _disposed = false;
  private _loadToken = 0;

  private _profile: RigProfile | null = null;
  private _rigContainer: THREE.Group;
  private _restHeightM: number = VREF22_CANONICAL_HEIGHT_M;
  private _armatureScale = 1.0;

  private _bodyMeshes: Array<{ mesh: THREE.Mesh; side: 'left' | 'right' | 'center'; isSkinned: boolean }> = [];
  private _skinnedLumaCaches: SkinnedVertexLuminanceCache[] = [];
  private _ownedGeometries: THREE.BufferGeometry[] = [];

  private _jointBones = new Map<Vref22JointName, BoundBone>();
  private _spineSplitBones = new Map<string, BoundBone>();
  private _twistBones: BoundTwistBone[] = [];
  private _fingerBones: BoundBone[] = [];

  // Procedural +Z head orientation visor strip
  private _visorAnchor: THREE.Group | null = null;
  private _visorMesh: THREE.Mesh | null = null;
  private _visorBackingMesh: THREE.Mesh | null = null;

  // Interactive FK joint hit proxies (only visible in Move mode)
  private _markerGroup: THREE.Group;
  private _jointMarkers = new Map<Vref22JointName, THREE.Mesh>();
  private _markerGeometry: THREE.SphereGeometry;
  private _markerDefaultMat: THREE.MeshBasicMaterial;
  private _markerSelectedMat: THREE.MeshBasicMaterial;
  private _selectedJoint: Vref22JointName | null = null;

  // Pass materials owned by this actor instance
  private _clayCenterMat: THREE.MeshMatcapMaterial;
  private _clayLeftMat: THREE.MeshMatcapMaterial;
  private _clayRightMat: THREE.MeshMatcapMaterial;
  private _claySkinnedMat: THREE.MeshMatcapMaterial;
  private _visorClayMat: THREE.MeshBasicMaterial;
  private _visorBackingMat: THREE.MeshBasicMaterial;
  private _trueGreyMat: THREE.Material;
  private _depthMat: THREE.MeshDepthMaterial;
  private _normalMat: THREE.MeshNormalMaterial;
  private _idMaskMat: THREE.MeshBasicMaterial;

  // Cached spawn & last frame pose so async GLB swap preserves current frame immediately
  private _spawnPos: Vec3;
  private _spawnYawDeg: number;
  private _hasAppliedFrame = false;
  private _lastRootPos: Float32Array = new Float32Array([0, VREF22_HIP_HEIGHT_M, 0]);
  private _lastDeltaRot: Float32Array = new Float32Array(VREF22_JOINTS.length * 4);
  private _lastWorldPos: Float32Array | null = null;
  private _lastFingerRot: Float32Array | null = null;

  // Scratch vectors to avoid per-frame GC allocations
  private readonly _tmpVec = new THREE.Vector3();
  private readonly _tmpVec2 = new THREE.Vector3();
  private readonly _tmpQuat = new THREE.Quaternion();

  constructor(options: MannequinInitOptions) {
    this.actorId = options.actorId;
    this._mannequinId = options.mannequinId;
    this._color = options.color;
    this._heightM = options.heightM > 0.2 ? options.heightM : VREF22_CANONICAL_HEIGHT_M;
    this._idColor = options.idColor;
    this._limbLuminanceEnabled = options.limbLuminance ?? true;
    this._limbLuminanceDelta = options.limbLuminanceDelta ?? DEFAULT_LIMB_DELTA;
    this._visorVisible = options.visorVisible ?? true;
    this._spawnPos = options.spawnPosition ? [...options.spawnPosition] : [0, 0, 0];
    this._spawnYawDeg = options.spawnYawDeg ?? 0;

    for (let i = 0; i < VREF22_JOINTS.length; i++) {
      this._lastDeltaRot[i * 4 + 3] = 1;
    }

    this.group = new THREE.Group();
    this.group.name = `actor:${this.actorId}`;
    this.group.userData = { entityKind: 'actor', actorId: this.actorId };

    this._rigContainer = new THREE.Group();
    this._rigContainer.name = `actor_rig:${this.actorId}`;
    this.group.add(this._rigContainer);

    // Owned materials
    const delta = this._limbLuminanceEnabled ? this._limbLuminanceDelta : 0;
    this._clayCenterMat = createClayMaterial(this._color, { limbLuminanceDelta: 0 });
    this._clayLeftMat = createClayMaterial(this._color, { limbLuminanceDelta: delta });
    this._clayRightMat = createClayMaterial(this._color, { limbLuminanceDelta: -delta });
    this._claySkinnedMat = createClayMaterial(this._color, {
      limbLuminanceDelta: 0,
      vertexColors: true,
    });
    this._visorClayMat = new THREE.MeshBasicMaterial({
      color: pickVisorContrastColor(this._color),
      toneMapped: false,
    });
    this._visorBackingMat = new THREE.MeshBasicMaterial({
      color: '#18181b',
      toneMapped: false,
    });
    this._trueGreyMat = createTrueGreyMaterial();
    this._depthMat = createInverseDepthMaterial(this._depthNear, this._depthFar);
    this._normalMat = createCameraNormalMaterial();
    this._idMaskMat = createIdMaskMaterial(this._idColor);

    // Joint picking proxy spheres (hidden outside Move mode & always hidden on export)
    this._markerGroup = new THREE.Group();
    this._markerGroup.name = `actor_joint_markers:${this.actorId}`;
    this._markerGroup.visible = false;
    this._markerGeometry = new THREE.SphereGeometry(0.036, 10, 8);
    this._markerDefaultMat = new THREE.MeshBasicMaterial({
      color: '#facc15',
      transparent: true,
      opacity: 0.55,
      depthTest: false,
      toneMapped: false,
    });
    this._markerSelectedMat = new THREE.MeshBasicMaterial({
      color: '#38bdf8',
      transparent: true,
      opacity: 0.95,
      depthTest: false,
      toneMapped: false,
    });

    for (const joint of VREF22_JOINTS) {
      const marker = new THREE.Mesh(this._markerGeometry, this._markerDefaultMat);
      marker.name = `joint_marker:${this.actorId}:${joint}`;
      marker.renderOrder = 999;
      marker.userData = {
        entityKind: 'joint',
        actorId: this.actorId,
        joint,
      };
      this._markerGroup.add(marker);
      this._jointMarkers.set(joint, marker);
    }
    this.group.add(this._markerGroup);

    // Start with immediate articulated procedural fallback rig
    this.buildProceduralFallback();
    this.applySpawnPose();
  }

  get mannequinId(): string {
    return this._mannequinId;
  }

  get isFallback(): boolean {
    return this._isFallback;
  }

  get isLoaded(): boolean {
    return this._isLoaded;
  }

  get idColor(): string {
    return this._idColor;
  }

  get heightM(): number {
    return this._heightM;
  }

  get profile(): RigProfile | null {
    return this._profile;
  }

  get isRigidFlat(): boolean {
    return this._isRigidFlat;
  }

  /**
   * Asynchronously loads a GLB mannequin from `url` and swaps it over the
   * procedural fallback rig while preserving current pose and pass materials.
   * Returns `true` if the GLB loaded, `false` if aborted or fell back gracefully.
   */
  async loadGlb(
    url: string,
    rigProfiles?: readonly RigProfile[],
    loader?: GLTFLoader,
  ): Promise<boolean> {
    const token = ++this._loadToken;
    try {
      const gltf = await loadCachedGlb(url, loader);
      if (this._disposed || token !== this._loadToken) {
        return false;
      }
      const cloned = SkeletonUtils.clone(gltf.scene);
      this.attachLoadedScene(cloned, rigProfiles);
      return true;
    } catch {
      if (!this._disposed && token === this._loadToken) {
        this._isLoaded = true;
        this._isFallback = true;
      }
      return false;
    }
  }

  /**
   * Binds an already-parsed/cloned Three.js scene graph (GLB root) to this
   * mannequin instance using the best matching `RigProfile`.
   */
  attachLoadedScene(
    sceneRoot: THREE.Object3D,
    rigProfiles?: readonly RigProfile[],
  ): void {
    this.clearCurrentRig();

    this._rigContainer.add(sceneRoot);
    this._rigContainer.scale.set(1, 1, 1);
    this._rigContainer.position.set(0, 0, 0);
    this._rigContainer.quaternion.identity();
    sceneRoot.updateMatrixWorld(true);

    // Gather all nodes and bones
    const allNodes: THREE.Object3D[] = [];
    const nodeByName = new Map<string, THREE.Object3D>();
    const skinnedMeshes: THREE.SkinnedMesh[] = [];
    const rigidMeshes: THREE.Mesh[] = [];

    sceneRoot.traverse((obj) => {
      allNodes.push(obj);
      if (obj.name && !nodeByName.has(obj.name)) {
        nodeByName.set(obj.name, obj);
      }
      if ((obj as THREE.SkinnedMesh).isSkinnedMesh) {
        skinnedMeshes.push(obj as THREE.SkinnedMesh);
      } else if ((obj as THREE.Mesh).isMesh) {
        rigidMeshes.push(obj as THREE.Mesh);
      }
    });

    // Prefer skin joint names when available; otherwise fall back to all named nodes
    const boneNameSet = new Set<string>();
    for (const sm of skinnedMeshes) {
      if (sm.skeleton) {
        for (const b of sm.skeleton.bones) {
          if (b.name) boneNameSet.add(b.name);
        }
      }
    }
    if (boneNameSet.size === 0) {
      for (const n of allNodes) {
        if (n.name) boneNameSet.add(n.name);
      }
    }
    const boneNames = Array.from(boneNameSet);

    const candidateProfiles =
      rigProfiles && rigProfiles.length > 0
        ? [...rigProfiles, ...DEFAULT_RIG_PROFILES]
        : [...DEFAULT_RIG_PROFILES];

    let detected = detectRigProfile(boneNames, candidateProfiles);
    // Disambiguate soma77 (skinned) vs soma22 (flat rigid 22 meshes, no skins)
    if (skinnedMeshes.length === 0 && rigidMeshes.length >= 18) {
      const soma22 = candidateProfiles.find((p) => p.is_rigid_flat);
      if (soma22 && findCanonicalBoneMapping(boneNames, soma22).size >= 18) {
        detected = soma22;
      }
    }
    this._profile = detected;
    this._isRigidFlat = Boolean(detected?.is_rigid_flat && skinnedMeshes.length === 0);

    // Measure actual rest-pose bounding height in meters (guard unskinned or partial bone weights)
    const bbox = new THREE.Box3();
    for (const sm of skinnedMeshes) {
      const g = sm.geometry;
      if (g.getAttribute('skinIndex') && g.getAttribute('skinWeight') && sm.skeleton) {
        bbox.expandByObject(sm);
      } else {
        g.computeBoundingBox();
        if (g.boundingBox) {
          bbox.union(g.boundingBox.clone().applyMatrix4(sm.matrixWorld));
        }
      }
    }
    for (const rm of rigidMeshes) {
      bbox.expandByObject(rm);
    }
    const measuredHeight = bbox.isEmpty() ? 0 : bbox.max.y - bbox.min.y;
    this._restHeightM =
      Number.isFinite(measuredHeight) && measuredHeight > 0.3 && measuredHeight < 10.0
        ? measuredHeight
        : VREF22_CANONICAL_HEIGHT_M;

    // Bind canonical vref22 bones
    const mapping = detected
      ? findCanonicalBoneMapping(boneNames, detected)
      : new Map<string, string>();

    // Calibrate A-pose skinned rigs (e.g. kimodo-soma77.glb, ue5-manny.glb) to canonical T-pose
    // BEFORE sampling restLocalQuat / parentRestWorldQuat. GLTF inverseBindMatrices stay untouched
    // so Three.js LBS skinning stays exact while T-pose canonical deltas never double-rotate arms.
    if (!this._isRigidFlat && detected) {
      this.calibrateRigToCanonicalTPose(sceneRoot, detected, mapping, nodeByName, skinnedMeshes);
    }

    const makeBoundBone = (node: THREE.Object3D): BoundBone => {
      const parentWorldQ = new THREE.Quaternion();
      if (node.parent) {
        node.parent.getWorldQuaternion(parentWorldQ);
      }
      const worldQ = new THREE.Quaternion();
      node.getWorldQuaternion(worldQ);
      return {
        node,
        restLocalQuat: toQuatTuple(node.quaternion),
        restLocalPos: [node.position.x, node.position.y, node.position.z],
        parentRestWorldQuat: toQuatTuple(parentWorldQ),
        restWorldQuat: toQuatTuple(worldQ),
        side: classifyLimbSide(node.name),
      };
    };

    for (const canon of VREF22_JOINTS) {
      const rawName = mapping.get(canon);
      if (!rawName) continue;
      const node = nodeByName.get(rawName);
      if (!node) continue;
      this._jointBones.set(canon, makeBoundBone(node));
    }

    // Detect effective armature scale above Hips (handles Xbot.glb Armature.scale = 0.01)
    const hipsBound = this._jointBones.get('Hips');
    if (hipsBound?.node.parent && !this._isRigidFlat) {
      const parentScale = new THREE.Vector3();
      hipsBound.node.parent.getWorldScale(parentScale);
      const avgParentScale = (Math.abs(parentScale.x) + Math.abs(parentScale.y) + Math.abs(parentScale.z)) / 3;
      this._armatureScale =
        Number.isFinite(avgParentScale) && avgParentScale > 1e-6
          ? avgParentScale
          : (detected?.default_scale ?? 1.0);
    } else {
      this._armatureScale = detected?.default_scale ?? 1.0;
    }

    // Bind UE5 5-spine split bones if configured
    if (detected && Object.keys(detected.spine_split).length > 0 && !this._isRigidFlat) {
      for (const targetDict of Object.values(detected.spine_split)) {
        for (const targetKey of Object.keys(targetDict)) {
          if (this._spineSplitBones.has(targetKey)) continue;
          const rawName = findBoneByStrippedName(
            boneNames,
            targetKey,
            detected.strip_suffix_regex,
          );
          if (!rawName) continue;
          const node = nodeByName.get(rawName);
          if (node) {
            this._spineSplitBones.set(targetKey, makeBoundBone(node));
          }
        }
      }
    }

    // Bind UE5 twist bones (upperarm_twist_01_l/r, lowerarm_twist_01_l/r)
    if (detected && Object.keys(detected.twist_bones).length > 0 && !this._isRigidFlat) {
      const distalMap: Partial<Record<Vref22JointName, Vref22JointName>> = {
        LeftArm: 'LeftForeArm',
        LeftForeArm: 'LeftHand',
        RightArm: 'RightForeArm',
        RightForeArm: 'RightHand',
        LeftLeg: 'LeftShin',
        LeftShin: 'LeftFoot',
        RightLeg: 'RightShin',
        RightShin: 'RightFoot',
      };

      for (const [twistKey, [sourceKey, ratio]] of Object.entries(detected.twist_bones)) {
        const twistRaw = findBoneByStrippedName(
          boneNames,
          twistKey,
          detected.strip_suffix_regex,
        );
        const sourceRaw = findBoneByStrippedName(
          boneNames,
          sourceKey,
          detected.strip_suffix_regex,
        );
        if (!twistRaw || !sourceRaw) continue;
        const twistNode = nodeByName.get(twistRaw);
        const sourceNode = nodeByName.get(sourceRaw);
        if (!twistNode || !sourceNode) continue;

        let sourceCanon: Vref22JointName | null = null;
        for (const [cName, bound] of this._jointBones.entries()) {
          if (bound.node === sourceNode) {
            sourceCanon = cName;
            break;
          }
        }
        if (!sourceCanon) continue;

        // Determine canonical rest-pose longitudinal bone axis pointing from source to distal child
        const distalCanon = distalMap[sourceCanon] ?? null;
        const distalBound = distalCanon ? this._jointBones.get(distalCanon) : undefined;
        let canonicalAxis: Vec3 = sourceCanon.startsWith('Left')
          ? [1, 0, 0]
          : sourceCanon.startsWith('Right')
            ? [-1, 0, 0]
            : [0, 1, 0];

        if (distalBound) {
          const p0 = new THREE.Vector3();
          const p1 = new THREE.Vector3();
          sourceNode.getWorldPosition(p0);
          distalBound.node.getWorldPosition(p1);
          p1.sub(p0);
          if (p1.lengthSq() > 1e-6) {
            p1.normalize();
            canonicalAxis = [p1.x, p1.y, p1.z];
          }
        }

        // Only compensate distal sibling if it is directly parented under sourceNode (not under twistNode)
        const needsDistalComp = Boolean(
          distalBound && distalBound.node.parent === sourceNode && twistNode.parent === sourceNode,
        );

        this._twistBones.push({
          sourceCanon,
          twistBone: makeBoundBone(twistNode),
          ratio,
          canonicalAxis,
          distalCanonChild: needsDistalComp ? distalCanon : null,
        });
      }
    }

    // Bind optional finger bones for `fingerRotXyzw`
    const isSoma77Profile = detected?.name === 'soma77';
    for (const fName of FINGER_CHAIN_NAMES) {
      const rawName =
        findBoneByStrippedName(boneNames, fName, detected?.strip_suffix_regex) ??
        findBoneByStrippedName(boneNames, `mixamorig:${fName}`, null);
      if (rawName) {
        const node = nodeByName.get(rawName);
        if (node) {
          const bound = makeBoundBone(node);
          if (isSoma77Profile) {
            // Keep natural curved A-pose fingers untouched when fingerRotXyzw is absent,
            // but apply canonical T-pose finger presets relative to SOMA-77 neutral T-pose.
            bound.restLocalQuat = IDENTITY_QUAT;
            bound.parentRestWorldQuat = IDENTITY_QUAT;
            bound.restWorldQuat = IDENTITY_QUAT;
          }
          this._fingerBones.push(bound);
        }
      }
    }

    // Register meshes, tag picking metadata, and compute per-vertex L/R limb luminance for skinned meshes
    for (const sm of skinnedMeshes) {
      sm.frustumCulled = false;
      sm.userData = { entityKind: 'actor', actorId: this.actorId };
      // Clone geometry so per-actor vertex color attribute never mutates a shared GLB cache
      const geom = sm.geometry.clone();
      sm.geometry = geom;
      this._ownedGeometries.push(geom);
      const lumaCache = this.buildSkinnedVertexLuminance(sm);
      if (lumaCache) {
        this._skinnedLumaCaches.push(lumaCache);
      }
      this._bodyMeshes.push({ mesh: sm, side: 'center', isSkinned: true });
    }

    for (const rm of rigidMeshes) {
      rm.userData = {
        entityKind: 'actor',
        actorId: this.actorId,
        joint: VREF22_JOINTS.includes(rm.name as Vref22JointName) ? rm.name : undefined,
      };
      this._bodyMeshes.push({
        mesh: rm,
        side: classifyLimbSide(rm.name),
        isSkinned: false,
      });
    }

    // Attach procedural +Z head orientation visor strip normalized to world meters & +Z forward
    const headBound = this._jointBones.get('Head');
    if (headBound) {
      this.attachVisorToHead(headBound.node);
    }

    this._isFallback = false;
    this._isLoaded = true;

    this.applyHeightScale();
    this.updateSkinnedLuminanceBuffers();
    this.applyPassMaterials();

    if (this._hasAppliedFrame) {
      this.applyFrame(
        this._lastRootPos,
        this._lastDeltaRot,
        this._lastWorldPos,
        this._lastFingerRot,
      );
    } else {
      this.applySpawnPose();
    }
  }

  /**
   * Aligns skinned rigs authored in an A-pose bind pose (`kimodo-soma77.glb`, `ue5-manny.glb`,
   * external A-pose glTF assets) into canonical Y-up `+Z`-forward T-pose before capturing
   * `restLocalQuat` / `parentRestWorldQuat`. Leaves `SkinnedMesh.skeleton.boneInverses` intact
   * so LBS skinning remains exact against the mesh's original bind pose.
   */
  private calibrateRigToCanonicalTPose(
    sceneRoot: THREE.Object3D,
    profile: RigProfile,
    mapping: Map<string, string>,
    nodeByName: Map<string, THREE.Object3D>,
    skinnedMeshes: readonly THREE.SkinnedMesh[],
  ): void {
    if (profile.name === 'soma77') {
      // SOMA-77's canonical T-pose (`somaskel77_standard_tpose.bvh`) has identity local rotations
      // on every joint (verified <= 1e-6 m against VREF22_REST_OFFSETS). Reset all non-finger
      // body joints (including intermediate `Neck2` and legs) from skin_standard A-pose to T-pose.
      const isFingerName = (name: string): boolean =>
        /(Thumb|Index|Middle|Ring|Pinky)/i.test(name);
      const bonesToReset = new Set<THREE.Object3D>();
      for (const sm of skinnedMeshes) {
        if (sm.skeleton) {
          for (const b of sm.skeleton.bones) {
            if (!isFingerName(b.name)) {
              bonesToReset.add(b);
            }
          }
        }
      }
      if (bonesToReset.size === 0) {
        for (const rawName of mapping.values()) {
          const node = nodeByName.get(rawName);
          if (node) bonesToReset.add(node);
        }
        const neck2 = nodeByName.get('Neck2');
        if (neck2) bonesToReset.add(neck2);
      }
      for (const bone of bonesToReset) {
        bone.quaternion.identity();
      }
      sceneRoot.updateMatrixWorld(true);
      return;
    }

    // General geometric A-pose -> T-pose alignment for non-SOMA skinned rigs (UE5 Manny, etc.).
    // Calibrates genuine A-pose deviations in (8 deg, 115 deg), leaving T-pose rigs (Mixamo Xbot)
    // and opposite-facing/synthetic test rigs untouched.
    const ALIGN_MIN_ANGLE_COS = Math.cos((8 * Math.PI) / 180);
    const ALIGN_MAX_ANGLE_COS = Math.cos((115 * Math.PI) / 180);
    const limbTargets: ReadonlyArray<readonly [Vref22JointName, Vref22JointName, Vec3]> = [
      ['LeftArm', 'LeftForeArm', [1, 0, 0]],
      ['LeftForeArm', 'LeftHand', [1, 0, 0]],
      ['RightArm', 'RightForeArm', [-1, 0, 0]],
      ['RightForeArm', 'RightHand', [-1, 0, 0]],
      ['LeftLeg', 'LeftShin', [0, -1, 0]],
      ['LeftShin', 'LeftFoot', [0, -1, 0]],
      ['RightLeg', 'RightShin', [0, -1, 0]],
      ['RightShin', 'RightFoot', [0, -1, 0]],
    ];

    const p0 = new THREE.Vector3();
    const p1 = new THREE.Vector3();
    const parentWorldQ = new THREE.Quaternion();
    let changed = false;

    for (const [startCanon, endCanon, targetDir] of limbTargets) {
      const startRaw = mapping.get(startCanon);
      const endRaw = mapping.get(endCanon);
      if (!startRaw || !endRaw) continue;
      const startNode = nodeByName.get(startRaw);
      const endNode = nodeByName.get(endRaw);
      if (!startNode || !endNode) continue;

      sceneRoot.updateMatrixWorld(true);
      startNode.getWorldPosition(p0);
      endNode.getWorldPosition(p1);
      p1.sub(p0);
      const len = p1.length();
      if (len < 1e-4) continue;
      p1.divideScalar(len);

      const dot = p1.x * targetDir[0] + p1.y * targetDir[1] + p1.z * targetDir[2];
      if (dot >= ALIGN_MIN_ANGLE_COS || dot <= ALIGN_MAX_ANGLE_COS) continue;

      const qAlign = quatFromUnitVectors([p1.x, p1.y, p1.z], targetDir);
      if (startNode.parent) {
        startNode.parent.getWorldQuaternion(parentWorldQ);
      } else {
        parentWorldQ.identity();
      }
      const alignedLocal = applyDeltaConjugation(
        toQuatTuple(startNode.quaternion),
        qAlign,
        toQuatTuple(parentWorldQ),
      );
      startNode.quaternion.set(alignedLocal[0], alignedLocal[1], alignedLocal[2], alignedLocal[3]);
      changed = true;
    }

    if (changed) {
      sceneRoot.updateMatrixWorld(true);
    }
  }

  /**
   * Builds an immediate, clean articulated capsule-and-block fallback mannequin
   * matching exact `VREF22_REST_OFFSETS` (no external assets required).
   */
  private buildProceduralFallback(): void {
    this.clearCurrentRig();

    this._isFallback = true;
    this._isRigidFlat = false;
    this._profile = DEFAULT_RIG_PROFILES[0];
    this._restHeightM = VREF22_CANONICAL_HEIGHT_M;
    this._armatureScale = 1.0;

    const nodes = new Array<THREE.Group>(VREF22_JOINTS.length);
    for (let i = 0; i < VREF22_JOINTS.length; i++) {
      const g = new THREE.Group();
      g.name = VREF22_JOINTS[i];
      const off = VREF22_REST_OFFSETS[i];
      if (i === 0) {
        g.position.set(0, VREF22_HIP_HEIGHT_M, 0);
        this._rigContainer.add(g);
      } else {
        g.position.set(off[0], off[1], off[2]);
        nodes[VREF22_PARENTS[i]].add(g);
      }
      nodes[i] = g;
    }

    const addPart = (
      parent: THREE.Object3D,
      geom: THREE.BufferGeometry,
      side: 'left' | 'right' | 'center',
      jointName: Vref22JointName,
      pos?: Vec3,
      quat?: THREE.Quaternion,
    ): THREE.Mesh => {
      this._ownedGeometries.push(geom);
      const mesh = new THREE.Mesh(geom, this.getClayMaterialForSide(side, false));
      if (pos) mesh.position.set(pos[0], pos[1], pos[2]);
      if (quat) mesh.quaternion.copy(quat);
      mesh.userData = { entityKind: 'actor', actorId: this.actorId, joint: jointName };
      parent.add(mesh);
      this._bodyMeshes.push({ mesh, side, isSkinned: false });
      return mesh;
    };

    const up = new THREE.Vector3(0, 1, 0);
    const addBoneCapsule = (
      parentIdx: number,
      childIdx: number,
      radius: number,
    ): void => {
      const off = VREF22_REST_OFFSETS[childIdx];
      const v = new THREE.Vector3(off[0], off[1], off[2]);
      const len = v.length();
      if (len < 1e-4) return;
      const bodyLen = Math.max(0.01, len - radius * 1.4);
      const geom = new THREE.CapsuleGeometry(radius, bodyLen, 6, 12);
      const q = new THREE.Quaternion().setFromUnitVectors(up, v.clone().normalize());
      const jointName = VREF22_JOINTS[parentIdx];
      addPart(
        nodes[parentIdx],
        geom,
        classifyLimbSide(VREF22_JOINTS[childIdx]),
        jointName,
        [off[0] * 0.5, off[1] * 0.5, off[2] * 0.5],
        q,
      );
    };

    // Pelvis / torso / head proportions (~1.76 m stature)
    addPart(nodes[VREF22_INDEX.Hips], new THREE.BoxGeometry(0.27, 0.14, 0.17), 'center', 'Hips', [0, -0.02, 0]);
    addPart(nodes[VREF22_INDEX.Spine1], new THREE.CapsuleGeometry(0.115, 0.08, 6, 12), 'center', 'Spine1', [0, 0.04, 0]);
    addPart(nodes[VREF22_INDEX.Spine2], new THREE.CapsuleGeometry(0.125, 0.09, 6, 12), 'center', 'Spine2', [0, 0.04, 0]);
    addPart(nodes[VREF22_INDEX.Chest], new THREE.BoxGeometry(0.32, 0.25, 0.19), 'center', 'Chest', [0, 0.13, 0.01]);
    addPart(nodes[VREF22_INDEX.Neck1], new THREE.CapsuleGeometry(0.048, 0.06, 6, 10), 'center', 'Neck1', [0, 0.06, 0.01]);
    addPart(nodes[VREF22_INDEX.Head], new THREE.SphereGeometry(0.105, 16, 12), 'center', 'Head', [0, 0.065, 0.0]);

    // Limbs
    addBoneCapsule(VREF22_INDEX.LeftShoulder, VREF22_INDEX.LeftArm, 0.052);
    addBoneCapsule(VREF22_INDEX.LeftArm, VREF22_INDEX.LeftForeArm, 0.046);
    addBoneCapsule(VREF22_INDEX.LeftForeArm, VREF22_INDEX.LeftHand, 0.036);
    addPart(nodes[VREF22_INDEX.LeftHand], new THREE.BoxGeometry(0.09, 0.035, 0.075), 'left', 'LeftHand', [0.045, 0, 0]);

    addBoneCapsule(VREF22_INDEX.RightShoulder, VREF22_INDEX.RightArm, 0.052);
    addBoneCapsule(VREF22_INDEX.RightArm, VREF22_INDEX.RightForeArm, 0.046);
    addBoneCapsule(VREF22_INDEX.RightForeArm, VREF22_INDEX.RightHand, 0.036);
    addPart(nodes[VREF22_INDEX.RightHand], new THREE.BoxGeometry(0.09, 0.035, 0.075), 'right', 'RightHand', [-0.045, 0, 0]);

    addBoneCapsule(VREF22_INDEX.LeftLeg, VREF22_INDEX.LeftShin, 0.068);
    addBoneCapsule(VREF22_INDEX.LeftShin, VREF22_INDEX.LeftFoot, 0.048);
    addPart(nodes[VREF22_INDEX.LeftFoot], new THREE.BoxGeometry(0.09, 0.055, 0.21), 'left', 'LeftFoot', [0, -0.03, 0.065]);

    addBoneCapsule(VREF22_INDEX.RightLeg, VREF22_INDEX.RightShin, 0.068);
    addBoneCapsule(VREF22_INDEX.RightShin, VREF22_INDEX.RightFoot, 0.048);
    addPart(nodes[VREF22_INDEX.RightFoot], new THREE.BoxGeometry(0.09, 0.055, 0.21), 'right', 'RightFoot', [0, -0.03, 0.065]);

    this._rigContainer.updateMatrixWorld(true);
    for (let i = 0; i < VREF22_JOINTS.length; i++) {
      const name = VREF22_JOINTS[i];
      const node = nodes[i];
      this._jointBones.set(name, {
        node,
        restLocalQuat: IDENTITY_QUAT,
        restLocalPos: [node.position.x, node.position.y, node.position.z],
        parentRestWorldQuat: IDENTITY_QUAT,
        restWorldQuat: IDENTITY_QUAT,
        side: classifyLimbSide(name),
      });
    }

    this.attachVisorToHead(nodes[VREF22_INDEX.Head]);
    this.applyHeightScale();
    this.applyPassMaterials();
  }

  /**
   * Attaches the high-contrast procedural `+Z` head orientation visor strip
   * to the `Head` bone using an inverse rest-world orientation & scale anchor,
   * so `+Z` forward and physical meter dimensions stay exact across all 4 rigs
   * (including Xbot `0.01` cm scale and UE5 rotated `head_0` axes).
   */
  private attachVisorToHead(headNode: THREE.Object3D): void {
    headNode.updateMatrixWorld(true);
    const headWorldQuat = new THREE.Quaternion();
    const headWorldScale = new THREE.Vector3();
    headNode.getWorldQuaternion(headWorldQuat);
    headNode.getWorldScale(headWorldScale);

    const anchor = new THREE.Group();
    anchor.name = `head_visor_anchor:${this.actorId}`;
    anchor.quaternion.copy(headWorldQuat).invert();

    const safeInv = (s: number) => (Math.abs(s) > 1e-5 ? 1 / s : 1);
    anchor.scale.set(
      safeInv(headWorldScale.x),
      safeInv(headWorldScale.y),
      safeInv(headWorldScale.z),
    );

    const backingGeom = new THREE.BoxGeometry(0.148, 0.036, 0.022);
    const stripGeom = new THREE.BoxGeometry(0.136, 0.022, 0.028);
    this._ownedGeometries.push(backingGeom, stripGeom);

    const backing = new THREE.Mesh(backingGeom, this._visorBackingMat);
    backing.position.set(0, 0.072, 0.094);
    backing.userData = { entityKind: 'actor', actorId: this.actorId, joint: 'Head' };

    const strip = new THREE.Mesh(stripGeom, this._visorClayMat);
    strip.position.set(0, 0.072, 0.099);
    strip.userData = { entityKind: 'actor', actorId: this.actorId, joint: 'Head' };

    anchor.add(backing);
    anchor.add(strip);
    anchor.visible = this._visorVisible;
    headNode.add(anchor);

    this._visorAnchor = anchor;
    this._visorBackingMesh = backing;
    this._visorMesh = strip;
  }

  private buildSkinnedVertexLuminance(
    sm: THREE.SkinnedMesh,
  ): SkinnedVertexLuminanceCache | null {
    const geom = sm.geometry;
    const posAttr = geom.getAttribute('position');
    const skinIdx = geom.getAttribute('skinIndex');
    const skinWgt = geom.getAttribute('skinWeight');
    if (!posAttr || !skinIdx || !skinWgt || !sm.skeleton) {
      return null;
    }

    const boneSides = sm.skeleton.bones.map((b) => {
      const s = classifyLimbSide(b.name);
      return s === 'left' ? 1 : s === 'right' ? -1 : 0;
    });

    const vCount = posAttr.count;
    const vertexSides = new Int8Array(vCount);
    for (let v = 0; v < vCount; v++) {
      let leftW = 0;
      let rightW = 0;
      for (let k = 0; k < 4; k++) {
        const w =
          k === 0
            ? skinWgt.getX(v)
            : k === 1
              ? skinWgt.getY(v)
              : k === 2
                ? skinWgt.getZ(v)
                : skinWgt.getW(v);
        if (w <= 0) continue;
        const bi = Math.round(
          k === 0
            ? skinIdx.getX(v)
            : k === 1
              ? skinIdx.getY(v)
              : k === 2
                ? skinIdx.getZ(v)
                : skinIdx.getW(v),
        );
        const s = boneSides[bi] ?? 0;
        if (s > 0) leftW += w;
        else if (s < 0) rightW += w;
      }
      if (leftW > 0.45 && leftW > rightW) vertexSides[v] = 1;
      else if (rightW > 0.45 && rightW > leftW) vertexSides[v] = -1;
      else vertexSides[v] = 0;
    }

    const colors = new Float32Array(vCount * 3);
    colors.fill(1.0);
    const colorAttr = new THREE.BufferAttribute(colors, 3);
    geom.setAttribute('color', colorAttr);
    return { mesh: sm, vertexSides, colorAttr };
  }

  private updateSkinnedLuminanceBuffers(): void {
    const delta = this._limbLuminanceEnabled ? this._limbLuminanceDelta : 0;
    const leftGain = Math.min(1.3, 1 + delta * 1.4);
    const rightGain = Math.max(0.7, 1 - delta * 1.4);

    for (const cache of this._skinnedLumaCaches) {
      const arr = cache.colorAttr.array as Float32Array;
      const sides = cache.vertexSides;
      for (let v = 0; v < sides.length; v++) {
        const s = sides[v];
        const g = s > 0 ? leftGain : s < 0 ? rightGain : 1.0;
        const base = v * 3;
        arr[base] = g;
        arr[base + 1] = g;
        arr[base + 2] = g;
      }
      cache.colorAttr.needsUpdate = true;
    }
  }

  private clearCurrentRig(): void {
    for (const child of [...this._rigContainer.children]) {
      this._rigContainer.remove(child);
    }
    for (const geom of this._ownedGeometries) {
      geom.dispose();
    }
    this._ownedGeometries = [];
    this._bodyMeshes = [];
    this._skinnedLumaCaches = [];
    this._jointBones.clear();
    this._spineSplitBones.clear();
    this._twistBones = [];
    this._fingerBones = [];
    this._visorAnchor = null;
    this._visorMesh = null;
    this._visorBackingMesh = null;
  }

  private getHeightScale(): number {
    return this._heightM / Math.max(0.2, this._restHeightM);
  }

  private applyHeightScale(): void {
    const hs = this.getHeightScale();
    if (this._isRigidFlat) {
      // Flat rigid nodes (soma-robot.glb) receive world meter positions directly;
      // scale individual mesh nodes so positions are NOT double-scaled.
      this._rigContainer.scale.set(1, 1, 1);
      for (const bound of this._jointBones.values()) {
        bound.node.scale.set(hs, hs, hs);
      }
    } else {
      this._rigContainer.scale.set(hs, hs, hs);
    }
  }

  private getClayMaterialForSide(
    side: 'left' | 'right' | 'center',
    isSkinned: boolean,
  ): THREE.Material {
    if (isSkinned) return this._claySkinnedMat;
    if (side === 'left') return this._clayLeftMat;
    if (side === 'right') return this._clayRightMat;
    return this._clayCenterMat;
  }

  private applyPassMaterials(): void {
    for (const entry of this._bodyMeshes) {
      switch (this._passMode) {
        case 'color_clay':
          entry.mesh.material = this.getClayMaterialForSide(entry.side, entry.isSkinned);
          break;
        case 'true_grey':
          entry.mesh.material = this._trueGreyMat;
          break;
        case 'depth':
          entry.mesh.material = this._depthMat;
          break;
        case 'normal':
          entry.mesh.material = this._normalMat;
          break;
        case 'id_mask':
          entry.mesh.material = this._idMaskMat;
          break;
      }
    }

    if (this._visorMesh && this._visorBackingMesh) {
      if (this._passMode === 'color_clay') {
        this._visorMesh.material = this._visorClayMat;
        this._visorBackingMesh.material = this._visorBackingMat;
      } else if (this._passMode === 'id_mask') {
        this._visorMesh.material = this._idMaskMat;
        this._visorBackingMesh.material = this._idMaskMat;
      } else if (this._passMode === 'true_grey') {
        this._visorMesh.material = this._trueGreyMat;
        this._visorBackingMesh.material = this._trueGreyMat;
      } else if (this._passMode === 'depth') {
        this._visorMesh.material = this._depthMat;
        this._visorBackingMesh.material = this._depthMat;
      } else {
        this._visorMesh.material = this._normalMat;
        this._visorBackingMesh.material = this._normalMat;
      }
    }
  }

  setVisorVisible(visible: boolean): void {
    this._visorVisible = visible;
    if (this._visorAnchor) {
      this._visorAnchor.visible = visible;
    }
  }

  setLimbLuminance(enabled: boolean, delta = DEFAULT_LIMB_DELTA): void {
    this._limbLuminanceEnabled = enabled;
    this._limbLuminanceDelta = delta;
    const d = enabled ? delta : 0;
    this._clayLeftMat.color.copy(applyLimbLuminance(this._color, d));
    this._clayRightMat.color.copy(applyLimbLuminance(this._color, -d));
    this.updateSkinnedLuminanceBuffers();
  }

  setColor(colorHex: string): void {
    this._color = colorHex;
    const d = this._limbLuminanceEnabled ? this._limbLuminanceDelta : 0;
    this._clayCenterMat.color.set(colorHex);
    this._claySkinnedMat.color.set(colorHex);
    this._clayLeftMat.color.copy(applyLimbLuminance(colorHex, d));
    this._clayRightMat.color.copy(applyLimbLuminance(colorHex, -d));
    this._visorClayMat.color.set(pickVisorContrastColor(colorHex));
  }

  setHeight(heightM: number): void {
    if (!Number.isFinite(heightM) || heightM <= 0.2) return;
    this._heightM = heightM;
    this.applyHeightScale();
    if (this._hasAppliedFrame) {
      this.applyFrame(
        this._lastRootPos,
        this._lastDeltaRot,
        this._lastWorldPos,
        this._lastFingerRot,
      );
    } else {
      this.applySpawnPose();
    }
  }

  setMannequinId(mannequinId: string): void {
    this._mannequinId = mannequinId;
  }

  setIdColor(idColor: string): void {
    this._idColor = idColor;
    this._idMaskMat.color.set(idColor);
  }

  setSpawnPose(position: Vec3, yawDeg: number): void {
    this._spawnPos = [position[0], position[1], position[2]];
    this._spawnYawDeg = yawDeg;
    if (!this._hasAppliedFrame) {
      this.applySpawnPose();
    }
  }

  /** Resets mannequin to rest pose placed at `spawn.position` / `spawn.yaw_deg`. */
  applySpawnPose(): void {
    this._hasAppliedFrame = false;
    const yawRad = (this._spawnYawDeg * Math.PI) / 180;
    const yawQuat: QuatXYZW = [0, Math.sin(yawRad * 0.5), 0, Math.cos(yawRad * 0.5)];
    const deltas = new Float32Array(VREF22_JOINTS.length * 4);
    for (let i = 0; i < VREF22_JOINTS.length; i++) {
      if (i === 0) {
        deltas[0] = yawQuat[0];
        deltas[1] = yawQuat[1];
        deltas[2] = yawQuat[2];
        deltas[3] = yawQuat[3];
      } else {
        deltas[i * 4 + 3] = 1;
      }
    }
    const hipY = VREF22_HIP_HEIGHT_M * (this._heightM / VREF22_CANONICAL_HEIGHT_M);
    const root: Vec3 = [this._spawnPos[0], this._spawnPos[1] + hipY, this._spawnPos[2]];
    this.applyPoseInternal(root, deltas, null, null);
  }

  setPassMode(
    mode: RenderPassMode,
    idColor?: string,
    near?: number,
    far?: number,
  ): void {
    this._passMode = mode;
    if (idColor) {
      this._idColor = idColor;
      this._idMaskMat.color.set(idColor);
    }
    if (near !== undefined && far !== undefined) {
      this._depthNear = near;
      this._depthFar = far;
      updateInverseDepthRange(this._depthMat, near, far);
    }
    this.applyPassMaterials();
  }

  /**
   * Drives the mannequin for a single compiled `VRF1` frame:
   * - `rootPos`: canonical world `Hips` position in meters `[x, y, z]`.
   * - `deltaRotXyzw`: `22 * 4` unit `(x, y, z, w)` canonical T-pose relative deltas.
   * - `worldJointPos`: optional `22 * 3` world joint positions in meters (drives `soma-robot.glb`).
   * - `fingerRotXyzw`: optional `F * 4` finger local delta quaternions.
   */
  applyFrame(
    rootPos: Float32Array | Vec3,
    deltaRotXyzw: Float32Array,
    worldJointPos?: Float32Array | null,
    fingerRotXyzw?: Float32Array | null,
  ): void {
    this._hasAppliedFrame = true;
    this._lastRootPos[0] = rootPos[0];
    this._lastRootPos[1] = rootPos[1];
    this._lastRootPos[2] = rootPos[2];

    if (deltaRotXyzw.length >= this._lastDeltaRot.length) {
      this._lastDeltaRot.set(deltaRotXyzw.subarray(0, this._lastDeltaRot.length));
    }
    if (worldJointPos && worldJointPos.length >= VREF22_JOINTS.length * 3) {
      if (!this._lastWorldPos || this._lastWorldPos.length !== worldJointPos.length) {
        this._lastWorldPos = new Float32Array(worldJointPos.length);
      }
      this._lastWorldPos.set(worldJointPos);
    } else {
      this._lastWorldPos = null;
    }
    if (fingerRotXyzw && fingerRotXyzw.length > 0) {
      if (!this._lastFingerRot || this._lastFingerRot.length !== fingerRotXyzw.length) {
        this._lastFingerRot = new Float32Array(fingerRotXyzw.length);
      }
      this._lastFingerRot.set(fingerRotXyzw);
    } else {
      this._lastFingerRot = null;
    }

    this.applyPoseInternal(rootPos, deltaRotXyzw, worldJointPos ?? null, fingerRotXyzw ?? null);
  }

  private applyPoseInternal(
    rootPos: Float32Array | Vec3,
    deltaRotXyzw: Float32Array,
    worldJointPos: Float32Array | null,
    fingerRotXyzw: Float32Array | null,
  ): void {
    if (this._isRigidFlat) {
      this.applyRigidFlatPose(rootPos, deltaRotXyzw, worldJointPos);
      this.syncJointMarkers();
      return;
    }

    const hs = this.getHeightScale();
    const effectiveScale = this._armatureScale * hs;

    // 1. Root Hips translation normalized against Armature.scale (e.g. Xbot 0.01) & heightScale
    const hipsBound = this._jointBones.get('Hips');
    if (hipsBound) {
      const localRoot = normalizeRootScale(
        [rootPos[0], rootPos[1], rootPos[2]],
        effectiveScale,
      );
      hipsBound.node.position.set(localRoot[0], localRoot[1], localRoot[2]);
    }

    // 2. Collect per-joint canonical delta rotations (mutable for twist compensation)
    const effectiveDeltas = new Array<QuatXYZW>(VREF22_JOINTS.length);
    for (let i = 0; i < VREF22_JOINTS.length; i++) {
      effectiveDeltas[i] = readQuatFromBuffer(deltaRotXyzw, i);
    }

    // 3. Swing-twist roll split for UE5 upperarm/lowerarm twist bones
    for (const tb of this._twistBones) {
      const srcIdx = VREF22_INDEX[tb.sourceCanon];
      const { main, twist } = splitTwistRoll(
        effectiveDeltas[srcIdx],
        tb.canonicalAxis,
        tb.ratio,
      );
      effectiveDeltas[srcIdx] = main;

      const twistLocal = applyDeltaConjugation(
        tb.twistBone.restLocalQuat,
        twist,
        tb.twistBone.parentRestWorldQuat,
      );
      tb.twistBone.node.quaternion.set(
        twistLocal[0],
        twistLocal[1],
        twistLocal[2],
        twistLocal[3],
      );

      // Compensate sibling distal child (e.g. hand_l) so it inherits full parent twist
      if (tb.distalCanonChild) {
        const dstIdx = VREF22_INDEX[tb.distalCanonChild];
        effectiveDeltas[dstIdx] = quatNormalize(quatMultiply(twist, effectiveDeltas[dstIdx]));
      }
    }

    // 4. Optional UE5 3-spine -> 5-spine split
    const hasSpineSplit =
      this._profile !== null &&
      this._spineSplitBones.size > 0 &&
      Object.keys(this._profile.spine_split).length > 0;

    if (hasSpineSplit && this._profile) {
      const splitMap = distributeSpineByProfile(
        effectiveDeltas[VREF22_INDEX.Spine1],
        effectiveDeltas[VREF22_INDEX.Spine2],
        effectiveDeltas[VREF22_INDEX.Chest],
        this._profile.spine_split,
      );
      for (const [boneKey, deltaPart] of splitMap.entries()) {
        const bound = this._spineSplitBones.get(boneKey);
        if (!bound) continue;
        const q = applyDeltaConjugation(
          bound.restLocalQuat,
          deltaPart,
          bound.parentRestWorldQuat,
        );
        bound.node.quaternion.set(q[0], q[1], q[2], q[3]);
      }
    }

    // 5. Apply remaining canonical joints via rest-pose delta conjugation
    for (let i = 0; i < VREF22_JOINTS.length; i++) {
      const canon = VREF22_JOINTS[i];
      if (hasSpineSplit && (canon === 'Spine1' || canon === 'Spine2' || canon === 'Chest')) {
        continue;
      }
      const bound = this._jointBones.get(canon);
      if (!bound) continue;
      const q = applyDeltaConjugation(
        bound.restLocalQuat,
        effectiveDeltas[i],
        bound.parentRestWorldQuat,
      );
      bound.node.quaternion.set(q[0], q[1], q[2], q[3]);
    }

    // 6. Optional finger deltas (`FLAG_HAS_FINGERS`)
    if (fingerRotXyzw && this._fingerBones.length > 0) {
      const count = Math.min(this._fingerBones.length, Math.floor(fingerRotXyzw.length / 4));
      for (let f = 0; f < count; f++) {
        const bound = this._fingerBones[f];
        const fq = readQuatFromBuffer(fingerRotXyzw, f);
        const q = applyDeltaConjugation(bound.restLocalQuat, fq, bound.parentRestWorldQuat);
        bound.node.quaternion.set(q[0], q[1], q[2], q[3]);
      }
    }

    this.syncJointMarkers();
  }

  /**
   * Drives `soma-robot.glb` (22 flat rigid mesh nodes, zero skin weights) directly
   * from `worldJointPos` + accumulated world canonical rotations `D_i * restWorld_i`.
   */
  private applyRigidFlatPose(
    rootPos: Float32Array | Vec3,
    deltaRotXyzw: Float32Array,
    worldJointPos: Float32Array | null,
  ): void {
    const hs = this._heightM / VREF22_CANONICAL_HEIGHT_M;
    let worldRot: QuatXYZW[];
    let fallbackPos: Vec3[] | null = null;

    if (worldJointPos && worldJointPos.length >= VREF22_JOINTS.length * 3) {
      worldRot = accumulateWorldRotations(deltaRotXyzw);
    } else {
      const fk = computeCanonicalWorldPositions(rootPos, deltaRotXyzw, hs);
      worldRot = fk.rotations;
      fallbackPos = fk.positions;
    }

    for (let i = 0; i < VREF22_JOINTS.length; i++) {
      const canon = VREF22_JOINTS[i];
      const bound = this._jointBones.get(canon);
      if (!bound) continue;

      if (worldJointPos && !fallbackPos) {
        const base = i * 3;
        bound.node.position.set(
          worldJointPos[base],
          worldJointPos[base + 1],
          worldJointPos[base + 2],
        );
      } else if (fallbackPos) {
        const p = fallbackPos[i];
        bound.node.position.set(p[0], p[1], p[2]);
      }

      const q = quatNormalize(quatMultiply(worldRot[i], bound.restWorldQuat));
      bound.node.quaternion.set(q[0], q[1], q[2], q[3]);
    }
  }

  private syncJointMarkers(): void {
    if (!this._markerGroup.visible) return;
    this.group.updateMatrixWorld(true);
    for (const [joint, marker] of this._jointMarkers.entries()) {
      const bound = this._jointBones.get(joint);
      if (!bound) {
        marker.visible = false;
        continue;
      }
      marker.visible = true;
      bound.node.getWorldPosition(this._tmpVec);
      this.group.worldToLocal(this._tmpVec);
      marker.position.copy(this._tmpVec);
    }
  }

  /** Shows or hides interactive FK joint hit spheres (Move mode). */
  setJointMarkersVisible(visible: boolean, selectedJoint?: Vref22JointName | null): void {
    this._markerGroup.visible = visible;
    this._selectedJoint = selectedJoint ?? null;
    for (const [joint, marker] of this._jointMarkers.entries()) {
      marker.material =
        joint === this._selectedJoint ? this._markerSelectedMat : this._markerDefaultMat;
      const scale = joint === this._selectedJoint ? 1.45 : 1.0;
      marker.scale.set(scale, scale, scale);
    }
    if (visible) {
      this.syncJointMarkers();
    }
  }

  getPickableJointMarkers(): THREE.Object3D[] {
    return Array.from(this._jointMarkers.values());
  }

  getPickableBodyMeshes(): THREE.Object3D[] {
    return this._bodyMeshes.map((m) => m.mesh);
  }

  /** Returns the underlying Three.js bone/node for a canonical `vref22` joint. */
  getJointObject(jointName: Vref22JointName): THREE.Object3D | null {
    return this._jointBones.get(jointName)?.node ?? null;
  }

  /** Returns rest-pose local & parent-world quaternions for FK delta inversion. */
  getJointRestBasis(
    jointName: Vref22JointName,
  ): { restLocal: QuatXYZW; parentRestWorld: QuatXYZW; restWorld: QuatXYZW } | null {
    const b = this._jointBones.get(jointName);
    if (!b) return null;
    return {
      restLocal: b.restLocalQuat,
      parentRestWorld: b.parentRestWorldQuat,
      restWorld: b.restWorldQuat,
    };
  }

  /** Reads the joint's current world-space position in meters. */
  getJointWorldPosition(
    jointName: Vref22JointName,
    target = new THREE.Vector3(),
  ): THREE.Vector3 | null {
    const bound = this._jointBones.get(jointName);
    if (!bound) return null;
    bound.node.updateWorldMatrix(true, false);
    return bound.node.getWorldPosition(target);
  }

  /** Reads the joint's current canonical delta quaternion in `(x, y, z, w)` order. */
  getCanonicalDeltaQuat(jointName: Vref22JointName): QuatXYZW {
    const idx = VREF22_INDEX[jointName];
    return readQuatFromBuffer(this._lastDeltaRot, idx);
  }

  /**
   * Computes a world-space rotation adjustment applied to a canonical FK joint proxy
   * and returns the updated canonical local delta quaternion `quat_xyzw`.
   */
  worldQuatToCanonicalDelta(jointName: Vref22JointName, proxyWorldQuat: THREE.Quaternion): QuatXYZW {
    const bound = this._jointBones.get(jointName);
    const parentIdx = VREF22_PARENTS[VREF22_INDEX[jointName]];
    const parentWorldDelta =
      parentIdx >= 0
        ? this.getAccumulatedParentDelta(VREF22_JOINTS[parentIdx])
        : IDENTITY_QUAT;

    const restWorld = bound ? bound.restWorldQuat : IDENTITY_QUAT;
    // proxyWorldQuat aligns with D_joint * restWorld when attached to bone, or directly D_joint when attached to canonical proxy
    this._tmpQuat.copy(proxyWorldQuat).normalize();
    const dJoint = quatMultiply(toQuatTuple(this._tmpQuat), quatConjugate(restWorld));
    return quatNormalize(quatMultiply(quatConjugate(parentWorldDelta), dJoint));
  }

  private getAccumulatedParentDelta(jointName: Vref22JointName): QuatXYZW {
    const worldRots = accumulateWorldRotations(this._lastDeltaRot);
    return worldRots[VREF22_INDEX[jointName]] ?? IDENTITY_QUAT;
  }

  /** Gets the current actor root world position in meters (`Hips`). */
  getRootWorldPosition(target = new THREE.Vector3()): THREE.Vector3 {
    const hipsPos = this.getJointWorldPosition('Hips', this._tmpVec2);
    if (hipsPos) {
      return target.copy(hipsPos);
    }
    return target.set(this._lastRootPos[0], this._lastRootPos[1], this._lastRootPos[2]);
  }

  dispose(): void {
    this._disposed = true;
    this._loadToken += 1;
    this.clearCurrentRig();

    this._markerGeometry.dispose();
    this._markerDefaultMat.dispose();
    this._markerSelectedMat.dispose();

    disposeOwnedMaterial(this._clayCenterMat);
    disposeOwnedMaterial(this._clayLeftMat);
    disposeOwnedMaterial(this._clayRightMat);
    disposeOwnedMaterial(this._claySkinnedMat);
    disposeOwnedMaterial(this._visorClayMat);
    disposeOwnedMaterial(this._visorBackingMat);
    disposeOwnedMaterial(this._trueGreyMat);
    disposeOwnedMaterial(this._depthMat);
    disposeOwnedMaterial(this._normalMat);
    disposeOwnedMaterial(this._idMaskMat);

    this.group.removeFromParent();
  }
}
