export const VRF1_MAGIC = 'VRF1' as const;
export const VRF1_VERSION = 1 as const;
export const VRF1_HEADER_BYTES = 32 as const;

export const FLAG_HAS_FINGERS = 1 as const;
export const FLAG_HAS_WORLD_POS = 2 as const;
export const FLAG_CAMERA_DIRTY = 4 as const;
export const FLAG_PROPS_DIRTY = 8 as const;

export const VRF1_CAMERA_STRIDE = 10 as const;
export const VRF1_PROP_POSE_STRIDE = 7 as const;

const IS_LITTLE_ENDIAN =
  new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

const MAGIC_BYTES = [0x56, 0x52, 0x46, 0x31] as const; // "VRF1"
const MAX_U16 = 0xffff;
const MAX_U32 = 0xffffffff;

export interface Vrf1Packet {
  version: number;
  flags: number;
  rev: number;
  startFrame: number;
  numFrames: number;
  numActors: number;
  numJoints: number;
  numProps: number;
  numFingerJoints: number;
  payloadBytes: number;
  actorIds: Uint32Array | null;
  rootPos: Float32Array | null;
  deltaRotXyzw: Float32Array | null;
  worldJointPos: Float32Array | null;
  fingerRotXyzw: Float32Array | null;
  propIds: Uint32Array | null;
  propPose: Float32Array | null;
  camera: Float32Array | null;
  shotIdx: Uint16Array | null;
}

interface PayloadLayout {
  hasActors: boolean;
  hasWorldPos: boolean;
  hasFingers: boolean;
  hasProps: boolean;
  hasCamera: boolean;
  unpaddedBytes: number;
  paddedBytes: number;
  rootPosCount: number;
  deltaRotCount: number;
  worldPosCount: number;
  fingerRotCount: number;
  propPoseCount: number;
  cameraCount: number;
}

function computePayloadLayout(
  flags: number,
  numFrames: number,
  numActors: number,
  numJoints: number,
  numProps: number,
  numFingerJoints: number,
): PayloadLayout {
  const hasActors = numActors > 0 && numFrames > 0;
  const hasWorldPos = hasActors && (flags & FLAG_HAS_WORLD_POS) !== 0;
  const hasFingers =
    hasActors && (flags & FLAG_HAS_FINGERS) !== 0 && numFingerJoints > 0;
  const hasProps =
    (flags & FLAG_PROPS_DIRTY) !== 0 && numProps > 0 && numFrames > 0;
  const hasCamera = (flags & FLAG_CAMERA_DIRTY) !== 0 && numFrames > 0;

  const rootPosCount = hasActors ? numActors * numFrames * 3 : 0;
  const deltaRotCount = hasActors ? numActors * numFrames * numJoints * 4 : 0;
  const worldPosCount = hasWorldPos ? numActors * numFrames * numJoints * 3 : 0;
  const fingerRotCount = hasFingers
    ? numActors * numFrames * numFingerJoints * 4
    : 0;
  const propPoseCount = hasProps
    ? numProps * numFrames * VRF1_PROP_POSE_STRIDE
    : 0;
  const cameraCount = hasCamera ? numFrames * VRF1_CAMERA_STRIDE : 0;

  let unpaddedBytes = 0;
  if (hasActors) {
    unpaddedBytes += numActors * 4;
    unpaddedBytes += rootPosCount * 4;
    unpaddedBytes += deltaRotCount * 4;
    if (hasWorldPos) unpaddedBytes += worldPosCount * 4;
    if (hasFingers) unpaddedBytes += fingerRotCount * 4;
  }
  if (hasProps) {
    unpaddedBytes += numProps * 4;
    unpaddedBytes += propPoseCount * 4;
  }
  if (hasCamera) {
    unpaddedBytes += cameraCount * 4;
    unpaddedBytes += numFrames * 2;
  }

  const oddShotPad = hasCamera && numFrames % 2 === 1 ? 2 : 0;
  const paddedBytes = unpaddedBytes + oddShotPad;

  if (!Number.isSafeInteger(paddedBytes) || paddedBytes > MAX_U32) {
    throw new Error(`VRF1 payload size overflow: ${paddedBytes}`);
  }

  return {
    hasActors,
    hasWorldPos,
    hasFingers,
    hasProps,
    hasCamera,
    unpaddedBytes,
    paddedBytes,
    rootPosCount,
    deltaRotCount,
    worldPosCount,
    fingerRotCount,
    propPoseCount,
    cameraCount,
  };
}

function readUint32ArrayLE(
  buffer: ArrayBuffer,
  dv: DataView,
  offset: number,
  count: number,
): Uint32Array {
  if (IS_LITTLE_ENDIAN && offset % 4 === 0) {
    return new Uint32Array(buffer, offset, count);
  }
  const out = new Uint32Array(count);
  for (let i = 0; i < count; i++) {
    out[i] = dv.getUint32(offset + i * 4, true);
  }
  return out;
}

function readFloat32ArrayLE(
  buffer: ArrayBuffer,
  dv: DataView,
  offset: number,
  count: number,
): Float32Array {
  if (IS_LITTLE_ENDIAN && offset % 4 === 0) {
    return new Float32Array(buffer, offset, count);
  }
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    out[i] = dv.getFloat32(offset + i * 4, true);
  }
  return out;
}

function readUint16ArrayLE(
  buffer: ArrayBuffer,
  dv: DataView,
  offset: number,
  count: number,
): Uint16Array {
  if (IS_LITTLE_ENDIAN && offset % 2 === 0) {
    return new Uint16Array(buffer, offset, count);
  }
  const out = new Uint16Array(count);
  for (let i = 0; i < count; i++) {
    out[i] = dv.getUint16(offset + i * 2, true);
  }
  return out;
}

function writeUint32ArrayLE(
  buffer: ArrayBuffer,
  dv: DataView,
  offset: number,
  src: Uint32Array,
): number {
  if (IS_LITTLE_ENDIAN && offset % 4 === 0) {
    new Uint32Array(buffer, offset, src.length).set(src);
  } else {
    for (let i = 0; i < src.length; i++) {
      dv.setUint32(offset + i * 4, src[i], true);
    }
  }
  return offset + src.length * 4;
}

function writeFloat32ArrayLE(
  buffer: ArrayBuffer,
  dv: DataView,
  offset: number,
  src: Float32Array,
): number {
  if (IS_LITTLE_ENDIAN && offset % 4 === 0) {
    new Float32Array(buffer, offset, src.length).set(src);
  } else {
    for (let i = 0; i < src.length; i++) {
      dv.setFloat32(offset + i * 4, src[i], true);
    }
  }
  return offset + src.length * 4;
}

function writeUint16ArrayLE(
  buffer: ArrayBuffer,
  dv: DataView,
  offset: number,
  src: Uint16Array,
): number {
  if (IS_LITTLE_ENDIAN && offset % 2 === 0) {
    new Uint16Array(buffer, offset, src.length).set(src);
  } else {
    for (let i = 0; i < src.length; i++) {
      dv.setUint16(offset + i * 2, src[i], true);
    }
  }
  return offset + src.length * 2;
}

function assertUintRange(name: string, value: number, max: number): void {
  if (!Number.isInteger(value) || value < 0 || value > max) {
    throw new Error(`VRF1 invalid ${name}: ${value} (expected integer 0..${max})`);
  }
}

function assertArrayLength<T extends { length: number }>(
  name: string,
  arr: T | null,
  expected: number,
): T {
  if (!arr) {
    throw new Error(`VRF1 missing required segment "${name}" (expected length ${expected})`);
  }
  if (arr.length !== expected) {
    throw new Error(
      `VRF1 segment "${name}" length mismatch: got ${arr.length}, expected ${expected}`,
    );
  }
  return arr;
}

/**
 * Zero-copy (on little-endian hosts) decoder for 32-byte-header, 4-byte-aligned
 * VRF1 binary packets (`<4sHHIIIHHHHI`).
 */
export function decodeVrf1(buffer: ArrayBuffer): Vrf1Packet {
  if (buffer.byteLength < VRF1_HEADER_BYTES) {
    throw new Error(
      `VRF1 buffer too short for header: got ${buffer.byteLength} bytes, expected at least ${VRF1_HEADER_BYTES}`,
    );
  }

  const dv = new DataView(buffer);
  if (
    dv.getUint8(0) !== MAGIC_BYTES[0] ||
    dv.getUint8(1) !== MAGIC_BYTES[1] ||
    dv.getUint8(2) !== MAGIC_BYTES[2] ||
    dv.getUint8(3) !== MAGIC_BYTES[3]
  ) {
    const got = String.fromCharCode(
      dv.getUint8(0),
      dv.getUint8(1),
      dv.getUint8(2),
      dv.getUint8(3),
    );
    throw new Error(`VRF1 invalid magic header: expected "VRF1", got ${JSON.stringify(got)}`);
  }

  const version = dv.getUint16(4, true);
  if (version !== VRF1_VERSION) {
    throw new Error(`VRF1 unsupported version: ${version} (expected ${VRF1_VERSION})`);
  }

  const flags = dv.getUint16(6, true);
  const rev = dv.getUint32(8, true);
  const startFrame = dv.getUint32(12, true);
  const numFrames = dv.getUint32(16, true);
  const numActors = dv.getUint16(20, true);
  const numJoints = dv.getUint16(22, true);
  const numProps = dv.getUint16(24, true);
  const numFingerJoints = dv.getUint16(26, true);
  const payloadBytes = dv.getUint32(28, true);

  const layout = computePayloadLayout(
    flags,
    numFrames,
    numActors,
    numJoints,
    numProps,
    numFingerJoints,
  );

  if (payloadBytes !== layout.unpaddedBytes && payloadBytes !== layout.paddedBytes) {
    throw new Error(
      `VRF1 payloadBytes header mismatch: got ${payloadBytes}, expected ${layout.unpaddedBytes}` +
        (layout.paddedBytes !== layout.unpaddedBytes ? ` or ${layout.paddedBytes}` : ''),
    );
  }

  const actualPayloadBytes = buffer.byteLength - VRF1_HEADER_BYTES;
  if (actualPayloadBytes < payloadBytes) {
    throw new Error(
      `VRF1 truncated payload: got ${actualPayloadBytes} bytes, header requires ${payloadBytes}`,
    );
  }

  let offset: number = VRF1_HEADER_BYTES;
  let actorIds: Uint32Array | null = null;
  let rootPos: Float32Array | null = null;
  let deltaRotXyzw: Float32Array | null = null;
  let worldJointPos: Float32Array | null = null;
  let fingerRotXyzw: Float32Array | null = null;
  let propIds: Uint32Array | null = null;
  let propPose: Float32Array | null = null;
  let camera: Float32Array | null = null;
  let shotIdx: Uint16Array | null = null;

  if (layout.hasActors) {
    actorIds = readUint32ArrayLE(buffer, dv, offset, numActors);
    offset += numActors * 4;

    rootPos = readFloat32ArrayLE(buffer, dv, offset, layout.rootPosCount);
    offset += layout.rootPosCount * 4;

    deltaRotXyzw = readFloat32ArrayLE(buffer, dv, offset, layout.deltaRotCount);
    offset += layout.deltaRotCount * 4;

    if (layout.hasWorldPos) {
      worldJointPos = readFloat32ArrayLE(buffer, dv, offset, layout.worldPosCount);
      offset += layout.worldPosCount * 4;
    }

    if (layout.hasFingers) {
      fingerRotXyzw = readFloat32ArrayLE(buffer, dv, offset, layout.fingerRotCount);
      offset += layout.fingerRotCount * 4;
    }
  }

  if (layout.hasProps) {
    propIds = readUint32ArrayLE(buffer, dv, offset, numProps);
    offset += numProps * 4;

    propPose = readFloat32ArrayLE(buffer, dv, offset, layout.propPoseCount);
    offset += layout.propPoseCount * 4;
  }

  if (layout.hasCamera) {
    camera = readFloat32ArrayLE(buffer, dv, offset, layout.cameraCount);
    offset += layout.cameraCount * 4;

    shotIdx = readUint16ArrayLE(buffer, dv, offset, numFrames);
  }

  return {
    version,
    flags,
    rev,
    startFrame,
    numFrames,
    numActors,
    numJoints,
    numProps,
    numFingerJoints,
    payloadBytes,
    actorIds,
    rootPos,
    deltaRotXyzw,
    worldJointPos,
    fingerRotXyzw,
    propIds,
    propPose,
    camera,
    shotIdx,
  };
}

/**
 * Encodes a `Vrf1Packet` into a little-endian, strictly 4-byte-aligned `ArrayBuffer`
 * (including 2 trailing zero bytes after `shotIdx` when `cameraDirty && numFrames % 2 === 1`).
 */
export function encodeVrf1(packet: Vrf1Packet): ArrayBuffer {
  const version = packet.version ?? VRF1_VERSION;
  if (version !== VRF1_VERSION) {
    throw new Error(`VRF1 unsupported version: ${version} (expected ${VRF1_VERSION})`);
  }

  assertUintRange('flags', packet.flags, MAX_U16);
  assertUintRange('rev', packet.rev, MAX_U32);
  assertUintRange('startFrame', packet.startFrame, MAX_U32);
  assertUintRange('numFrames', packet.numFrames, MAX_U32);
  assertUintRange('numActors', packet.numActors, MAX_U16);
  assertUintRange('numJoints', packet.numJoints, MAX_U16);
  assertUintRange('numProps', packet.numProps, MAX_U16);
  assertUintRange('numFingerJoints', packet.numFingerJoints, MAX_U16);

  const layout = computePayloadLayout(
    packet.flags,
    packet.numFrames,
    packet.numActors,
    packet.numJoints,
    packet.numProps,
    packet.numFingerJoints,
  );

  const buffer = new ArrayBuffer(VRF1_HEADER_BYTES + layout.paddedBytes);
  const dv = new DataView(buffer);

  dv.setUint8(0, MAGIC_BYTES[0]);
  dv.setUint8(1, MAGIC_BYTES[1]);
  dv.setUint8(2, MAGIC_BYTES[2]);
  dv.setUint8(3, MAGIC_BYTES[3]);
  dv.setUint16(4, version, true);
  dv.setUint16(6, packet.flags, true);
  dv.setUint32(8, packet.rev, true);
  dv.setUint32(12, packet.startFrame, true);
  dv.setUint32(16, packet.numFrames, true);
  dv.setUint16(20, packet.numActors, true);
  dv.setUint16(22, packet.numJoints, true);
  dv.setUint16(24, packet.numProps, true);
  dv.setUint16(26, packet.numFingerJoints, true);
  dv.setUint32(28, layout.paddedBytes, true);

  let offset: number = VRF1_HEADER_BYTES;

  if (layout.hasActors) {
    const actorIds = assertArrayLength('actorIds', packet.actorIds, packet.numActors);
    const rootPos = assertArrayLength('rootPos', packet.rootPos, layout.rootPosCount);
    const deltaRot = assertArrayLength(
      'deltaRotXyzw',
      packet.deltaRotXyzw,
      layout.deltaRotCount,
    );

    offset = writeUint32ArrayLE(buffer, dv, offset, actorIds);
    offset = writeFloat32ArrayLE(buffer, dv, offset, rootPos);
    offset = writeFloat32ArrayLE(buffer, dv, offset, deltaRot);

    if (layout.hasWorldPos) {
      const worldPos = assertArrayLength(
        'worldJointPos',
        packet.worldJointPos,
        layout.worldPosCount,
      );
      offset = writeFloat32ArrayLE(buffer, dv, offset, worldPos);
    }

    if (layout.hasFingers) {
      const fingerRot = assertArrayLength(
        'fingerRotXyzw',
        packet.fingerRotXyzw,
        layout.fingerRotCount,
      );
      offset = writeFloat32ArrayLE(buffer, dv, offset, fingerRot);
    }
  }

  if (layout.hasProps) {
    const propIds = assertArrayLength('propIds', packet.propIds, packet.numProps);
    const propPose = assertArrayLength('propPose', packet.propPose, layout.propPoseCount);
    offset = writeUint32ArrayLE(buffer, dv, offset, propIds);
    offset = writeFloat32ArrayLE(buffer, dv, offset, propPose);
  }

  if (layout.hasCamera) {
    const camera = assertArrayLength('camera', packet.camera, layout.cameraCount);
    const shotIdx = assertArrayLength('shotIdx', packet.shotIdx, packet.numFrames);
    offset = writeFloat32ArrayLE(buffer, dv, offset, camera);
    writeUint16ArrayLE(buffer, dv, offset, shotIdx);
    // Any odd-frame trailing 2 bytes are already zero-initialized in ArrayBuffer.
  }

  return buffer;
}

interface ActorTrackData {
  rootPos: Float32Array;
  deltaRotXyzw: Float32Array;
  worldJointPos: Float32Array | null;
  fingerRotXyzw: Float32Array | null;
  numFingerJoints: number;
}

function initIdentityQuats(buf: Float32Array, startQuatIdx = 0): void {
  for (let i = startQuatIdx * 4 + 3; i < buf.length; i += 4) {
    buf[i] = 1;
  }
}

function initIdentityPropPoses(buf: Float32Array, startFrame = 0): void {
  for (let f = startFrame; f * VRF1_PROP_POSE_STRIDE + 6 < buf.length; f++) {
    buf[f * VRF1_PROP_POSE_STRIDE + 6] = 1;
  }
}

function createActorTrack(
  totalFrames: number,
  numJoints: number,
  numFingerJoints = 0,
): ActorTrackData {
  const deltaRotXyzw = new Float32Array(totalFrames * numJoints * 4);
  initIdentityQuats(deltaRotXyzw);
  let fingerRotXyzw: Float32Array | null = null;
  if (numFingerJoints > 0) {
    fingerRotXyzw = new Float32Array(totalFrames * numFingerJoints * 4);
    initIdentityQuats(fingerRotXyzw);
  }
  return {
    rootPos: new Float32Array(totalFrames * 3),
    deltaRotXyzw,
    worldJointPos: null,
    fingerRotXyzw,
    numFingerJoints,
  };
}

function createPropTrack(totalFrames: number): Float32Array {
  const buf = new Float32Array(totalFrames * VRF1_PROP_POSE_STRIDE);
  initIdentityPropPoses(buf);
  return buf;
}

/**
 * Client-side per-track frame buffer supporting zero-copy reads and partial
 * dirty-range merges from `Vrf1Packet` without reallocating untouched actors/frames.
 */
export class FrameBuffer {
  private _totalFrames = 0;
  private _numJoints = 22;
  private _numFingerJoints = 0;
  private _rev = 0;
  private _hasCamera = false;
  private _actors = new Map<number, ActorTrackData>();
  private _props = new Map<number, Float32Array>();
  private _camera: Float32Array | null = null;
  private _shotIdx: Uint16Array | null = null;

  get totalFrames(): number {
    return this._totalFrames;
  }

  get numJoints(): number {
    return this._numJoints;
  }

  get numFingerJoints(): number {
    return this._numFingerJoints;
  }

  get rev(): number {
    return this._rev;
  }

  get hasCamera(): boolean {
    return this._hasCamera;
  }

  get actorIds(): number[] {
    return Array.from(this._actors.keys());
  }

  get propIds(): number[] {
    return Array.from(this._props.keys());
  }

  clear(): void {
    this._totalFrames = 0;
    this._numFingerJoints = 0;
    this._rev = 0;
    this._hasCamera = false;
    this._actors.clear();
    this._props.clear();
    this._camera = null;
    this._shotIdx = null;
  }

  configure(
    totalFrames: number,
    actorIds: readonly number[],
    propIds: readonly number[],
    numJoints = 22,
    numFingerJoints = 0,
  ): void {
    if (!Number.isInteger(totalFrames) || totalFrames < 0) {
      throw new Error(`Invalid totalFrames: ${totalFrames}`);
    }
    if (!Number.isInteger(numJoints) || numJoints <= 0) {
      throw new Error(`Invalid numJoints: ${numJoints}`);
    }

    const geometryChanged =
      totalFrames !== this._totalFrames || numJoints !== this._numJoints;

    this._totalFrames = totalFrames;
    this._numJoints = numJoints;
    this._numFingerJoints = numFingerJoints;

    const nextActorSet = new Set(actorIds);
    const nextActors = new Map<number, ActorTrackData>();
    for (const id of nextActorSet) {
      const existing = geometryChanged ? undefined : this._actors.get(id);
      if (existing) {
        nextActors.set(id, existing);
      } else {
        nextActors.set(id, createActorTrack(totalFrames, numJoints, numFingerJoints));
      }
    }
    this._actors = nextActors;

    const nextPropSet = new Set(propIds);
    const nextProps = new Map<number, Float32Array>();
    for (const id of nextPropSet) {
      const existing = geometryChanged ? undefined : this._props.get(id);
      if (existing) {
        nextProps.set(id, existing);
      } else {
        nextProps.set(id, createPropTrack(totalFrames));
      }
    }
    this._props = nextProps;

    if (geometryChanged || !this._camera || !this._shotIdx) {
      this._camera = new Float32Array(totalFrames * VRF1_CAMERA_STRIDE);
      this._shotIdx = new Uint16Array(totalFrames);
      this._hasCamera = false;
    }
  }

  private ensureCapacity(requiredFrames: number, numJoints: number): void {
    if (this._totalFrames === 0) {
      this._totalFrames = requiredFrames;
      this._numJoints = numJoints || 22;
      this._camera = new Float32Array(requiredFrames * VRF1_CAMERA_STRIDE);
      this._shotIdx = new Uint16Array(requiredFrames);
      return;
    }

    if (requiredFrames <= this._totalFrames) {
      return;
    }

    const oldFrames = this._totalFrames;
    this._totalFrames = requiredFrames;

    for (const [id, track] of this._actors.entries()) {
      const nextRoot = new Float32Array(requiredFrames * 3);
      nextRoot.set(track.rootPos);

      const nextDelta = new Float32Array(requiredFrames * this._numJoints * 4);
      nextDelta.set(track.deltaRotXyzw);
      initIdentityQuats(nextDelta, oldFrames * this._numJoints);

      let nextWorld: Float32Array | null = null;
      if (track.worldJointPos) {
        nextWorld = new Float32Array(requiredFrames * this._numJoints * 3);
        nextWorld.set(track.worldJointPos);
      }

      let nextFinger: Float32Array | null = null;
      if (track.fingerRotXyzw && track.numFingerJoints > 0) {
        nextFinger = new Float32Array(requiredFrames * track.numFingerJoints * 4);
        nextFinger.set(track.fingerRotXyzw);
        initIdentityQuats(nextFinger, oldFrames * track.numFingerJoints);
      }

      this._actors.set(id, {
        rootPos: nextRoot,
        deltaRotXyzw: nextDelta,
        worldJointPos: nextWorld,
        fingerRotXyzw: nextFinger,
        numFingerJoints: track.numFingerJoints,
      });
    }

    for (const [id, pose] of this._props.entries()) {
      const nextPose = new Float32Array(requiredFrames * VRF1_PROP_POSE_STRIDE);
      nextPose.set(pose);
      initIdentityPropPoses(nextPose, oldFrames);
      this._props.set(id, nextPose);
    }

    const nextCam = new Float32Array(requiredFrames * VRF1_CAMERA_STRIDE);
    if (this._camera) nextCam.set(this._camera);
    this._camera = nextCam;

    const nextShot = new Uint16Array(requiredFrames);
    if (this._shotIdx) nextShot.set(this._shotIdx);
    this._shotIdx = nextShot;
  }

  mergePacket(pkt: Vrf1Packet): void {
    this._rev = pkt.rev;
    if (pkt.numFrames === 0) {
      return;
    }

    const endFrame = pkt.startFrame + pkt.numFrames;
    if (
      this._totalFrames > 0 &&
      pkt.numActors > 0 &&
      pkt.numJoints !== this._numJoints
    ) {
      throw new Error(
        `FrameBuffer joint count mismatch: buffer has ${this._numJoints}, packet has ${pkt.numJoints}`,
      );
    }
    this.ensureCapacity(endFrame, pkt.numJoints);

    const T = pkt.numFrames;
    const start = pkt.startFrame;
    const J = this._numJoints;

    if (pkt.numActors > 0 && pkt.actorIds && pkt.rootPos && pkt.deltaRotXyzw) {
      const rootSpan = T * 3;
      const deltaSpan = T * J * 4;
      const worldSpan = T * J * 3;
      const hasWorld = (pkt.flags & FLAG_HAS_WORLD_POS) !== 0 && pkt.worldJointPos !== null;
      const hasFingers =
        (pkt.flags & FLAG_HAS_FINGERS) !== 0 &&
        pkt.numFingerJoints > 0 &&
        pkt.fingerRotXyzw !== null;
      const fingerSpan = hasFingers ? T * pkt.numFingerJoints * 4 : 0;

      if (hasFingers) {
        this._numFingerJoints = pkt.numFingerJoints;
      }

      for (let a = 0; a < pkt.numActors; a++) {
        const actorId = pkt.actorIds[a];
        let track = this._actors.get(actorId);
        if (!track) {
          track = createActorTrack(
            this._totalFrames,
            J,
            hasFingers ? pkt.numFingerJoints : 0,
          );
          this._actors.set(actorId, track);
        }

        track.rootPos.set(
          pkt.rootPos.subarray(a * rootSpan, (a + 1) * rootSpan),
          start * 3,
        );
        track.deltaRotXyzw.set(
          pkt.deltaRotXyzw.subarray(a * deltaSpan, (a + 1) * deltaSpan),
          start * J * 4,
        );

        if (hasWorld && pkt.worldJointPos) {
          if (!track.worldJointPos) {
            track.worldJointPos = new Float32Array(this._totalFrames * J * 3);
          }
          track.worldJointPos.set(
            pkt.worldJointPos.subarray(a * worldSpan, (a + 1) * worldSpan),
            start * J * 3,
          );
        }

        if (hasFingers && pkt.fingerRotXyzw) {
          if (
            !track.fingerRotXyzw ||
            track.numFingerJoints !== pkt.numFingerJoints
          ) {
            track.numFingerJoints = pkt.numFingerJoints;
            track.fingerRotXyzw = new Float32Array(
              this._totalFrames * pkt.numFingerJoints * 4,
            );
            initIdentityQuats(track.fingerRotXyzw);
          }
          track.fingerRotXyzw.set(
            pkt.fingerRotXyzw.subarray(a * fingerSpan, (a + 1) * fingerSpan),
            start * pkt.numFingerJoints * 4,
          );
        }
      }
    }

    if (
      (pkt.flags & FLAG_PROPS_DIRTY) !== 0 &&
      pkt.numProps > 0 &&
      pkt.propIds &&
      pkt.propPose
    ) {
      const propSpan = T * VRF1_PROP_POSE_STRIDE;
      for (let p = 0; p < pkt.numProps; p++) {
        const propId = pkt.propIds[p];
        let pose = this._props.get(propId);
        if (!pose) {
          pose = createPropTrack(this._totalFrames);
          this._props.set(propId, pose);
        }
        pose.set(
          pkt.propPose.subarray(p * propSpan, (p + 1) * propSpan),
          start * VRF1_PROP_POSE_STRIDE,
        );
      }
    }

    if ((pkt.flags & FLAG_CAMERA_DIRTY) !== 0 && pkt.camera && pkt.shotIdx) {
      if (!this._camera || !this._shotIdx) {
        this._camera = new Float32Array(this._totalFrames * VRF1_CAMERA_STRIDE);
        this._shotIdx = new Uint16Array(this._totalFrames);
      }
      this._camera.set(pkt.camera, start * VRF1_CAMERA_STRIDE);
      this._shotIdx.set(pkt.shotIdx, start);
      this._hasCamera = true;
    }
  }

  private isValidFrame(frame: number): boolean {
    return Number.isInteger(frame) && frame >= 0 && frame < this._totalFrames;
  }

  getActorRoot(actorId: number, frame: number): Float32Array | null {
    if (!this.isValidFrame(frame)) return null;
    const track = this._actors.get(actorId);
    if (!track) return null;
    const base = frame * 3;
    return track.rootPos.subarray(base, base + 3);
  }

  getActorDeltaQuats(actorId: number, frame: number): Float32Array | null {
    if (!this.isValidFrame(frame)) return null;
    const track = this._actors.get(actorId);
    if (!track) return null;
    const stride = this._numJoints * 4;
    const base = frame * stride;
    return track.deltaRotXyzw.subarray(base, base + stride);
  }

  getActorWorldJoints(actorId: number, frame: number): Float32Array | null {
    if (!this.isValidFrame(frame)) return null;
    const track = this._actors.get(actorId);
    if (!track || !track.worldJointPos) return null;
    const stride = this._numJoints * 3;
    const base = frame * stride;
    return track.worldJointPos.subarray(base, base + stride);
  }

  getActorFingerQuats(actorId: number, frame: number): Float32Array | null {
    if (!this.isValidFrame(frame)) return null;
    const track = this._actors.get(actorId);
    if (!track || !track.fingerRotXyzw || track.numFingerJoints === 0) return null;
    const stride = track.numFingerJoints * 4;
    const base = frame * stride;
    return track.fingerRotXyzw.subarray(base, base + stride);
  }

  getPropPose(propId: number, frame: number): Float32Array | null {
    if (!this.isValidFrame(frame)) return null;
    const pose = this._props.get(propId);
    if (!pose) return null;
    const base = frame * VRF1_PROP_POSE_STRIDE;
    return pose.subarray(base, base + VRF1_PROP_POSE_STRIDE);
  }

  getCamera(frame: number): Float32Array | null {
    if (!this.isValidFrame(frame) || !this._camera || !this._hasCamera) return null;
    const base = frame * VRF1_CAMERA_STRIDE;
    return this._camera.subarray(base, base + VRF1_CAMERA_STRIDE);
  }

  getShotIdx(frame: number): number {
    if (!this.isValidFrame(frame) || !this._shotIdx || !this._hasCamera) return -1;
    return this._shotIdx[frame];
  }
}
