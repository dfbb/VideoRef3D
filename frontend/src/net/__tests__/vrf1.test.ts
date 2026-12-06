import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  FLAG_CAMERA_DIRTY,
  FLAG_HAS_FINGERS,
  FLAG_HAS_WORLD_POS,
  FLAG_PROPS_DIRTY,
  FrameBuffer,
  VRF1_HEADER_BYTES,
  decodeVrf1,
  encodeVrf1,
  type Vrf1Packet,
} from '../vrf1.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const IS_LE = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

function buildRawVrf1Buffer(options: {
  rev: number;
  startFrame: number;
  numFrames: number;
  numActors: number;
  numJoints: number;
  numProps: number;
  numFingerJoints?: number;
  includeWorldPos: boolean;
  includeProps: boolean;
  includeCamera: boolean;
  includeFingers?: boolean;
  padOddShotIdx: boolean;
}): ArrayBuffer {
  const {
    rev,
    startFrame,
    numFrames,
    numActors,
    numJoints,
    numProps,
    numFingerJoints = 0,
    includeWorldPos,
    includeProps,
    includeCamera,
    includeFingers = false,
    padOddShotIdx,
  } = options;

  let flags = 0;
  if (includeFingers) flags |= FLAG_HAS_FINGERS;
  if (includeWorldPos) flags |= FLAG_HAS_WORLD_POS;
  if (includeCamera) flags |= FLAG_CAMERA_DIRTY;
  if (includeProps) flags |= FLAG_PROPS_DIRTY;

  let payloadBytes = 0;
  if (numActors > 0 && numFrames > 0) {
    payloadBytes += numActors * 4;
    payloadBytes += numActors * numFrames * 3 * 4;
    payloadBytes += numActors * numFrames * numJoints * 4 * 4;
    if (includeWorldPos) {
      payloadBytes += numActors * numFrames * numJoints * 3 * 4;
    }
    if (includeFingers && numFingerJoints > 0) {
      payloadBytes += numActors * numFrames * numFingerJoints * 4 * 4;
    }
  }
  if (includeProps && numProps > 0 && numFrames > 0) {
    payloadBytes += numProps * 4;
    payloadBytes += numProps * numFrames * 7 * 4;
  }
  if (includeCamera && numFrames > 0) {
    payloadBytes += numFrames * 10 * 4;
    payloadBytes += numFrames * 2;
    if (padOddShotIdx && numFrames % 2 === 1) {
      payloadBytes += 2;
    }
  }

  const buf = new ArrayBuffer(VRF1_HEADER_BYTES + payloadBytes);
  const dv = new DataView(buf);

  // <4sHHIIIHHHHI (32 bytes exact)
  dv.setUint8(0, 0x56); // V
  dv.setUint8(1, 0x52); // R
  dv.setUint8(2, 0x46); // F
  dv.setUint8(3, 0x31); // 1
  dv.setUint16(4, 1, true); // version
  dv.setUint16(6, flags, true); // flags
  dv.setUint32(8, rev, true); // rev
  dv.setUint32(12, startFrame, true); // startFrame
  dv.setUint32(16, numFrames, true); // numFrames
  dv.setUint16(20, numActors, true); // numActors
  dv.setUint16(22, numJoints, true); // numJoints
  dv.setUint16(24, numProps, true); // numProps
  dv.setUint16(26, numFingerJoints, true); // numFingerJoints
  dv.setUint32(28, payloadBytes, true); // payloadBytes

  let off = VRF1_HEADER_BYTES;
  if (numActors > 0 && numFrames > 0) {
    for (let a = 0; a < numActors; a++) {
      dv.setUint32(off, 100 + a, true);
      off += 4;
    }
    for (let i = 0; i < numActors * numFrames * 3; i++) {
      dv.setFloat32(off, (i + 1) * 0.1, true);
      off += 4;
    }
    for (let i = 0; i < numActors * numFrames * numJoints; i++) {
      dv.setFloat32(off, 0, true);
      dv.setFloat32(off + 4, 0, true);
      dv.setFloat32(off + 8, 0, true);
      dv.setFloat32(off + 12, 1, true);
      off += 16;
    }
    if (includeWorldPos) {
      for (let i = 0; i < numActors * numFrames * numJoints * 3; i++) {
        dv.setFloat32(off, i * 0.005, true);
        off += 4;
      }
    }
    if (includeFingers && numFingerJoints > 0) {
      for (let i = 0; i < numActors * numFrames * numFingerJoints; i++) {
        dv.setFloat32(off, 0, true);
        dv.setFloat32(off + 4, 0, true);
        dv.setFloat32(off + 8, 0, true);
        dv.setFloat32(off + 12, 1, true);
        off += 16;
      }
    }
  }
  if (includeProps && numProps > 0 && numFrames > 0) {
    for (let p = 0; p < numProps; p++) {
      dv.setUint32(off, 500 + p, true);
      off += 4;
    }
    for (let i = 0; i < numProps * numFrames; i++) {
      dv.setFloat32(off, i * 0.25, true);
      dv.setFloat32(off + 4, 0.5, true);
      dv.setFloat32(off + 8, -1.0, true);
      dv.setFloat32(off + 12, 0, true);
      dv.setFloat32(off + 16, 0, true);
      dv.setFloat32(off + 20, 0, true);
      dv.setFloat32(off + 24, 1, true);
      off += 28;
    }
  }
  if (includeCamera && numFrames > 0) {
    for (let f = 0; f < numFrames; f++) {
      dv.setFloat32(off, f * 0.5, true);
      dv.setFloat32(off + 4, 1.6, true);
      dv.setFloat32(off + 8, 4.0, true);
      dv.setFloat32(off + 12, 0, true);
      dv.setFloat32(off + 16, 1.0, true);
      dv.setFloat32(off + 20, 0, true);
      dv.setFloat32(off + 24, 39.6, true);
      dv.setFloat32(off + 28, 0, true);
      dv.setFloat32(off + 32, 0.01, true);
      dv.setFloat32(off + 36, -0.02, true);
      off += 40;
    }
    for (let f = 0; f < numFrames; f++) {
      dv.setUint16(off, f % 4, true);
      off += 2;
    }
  }

  return buf;
}

describe('VRF1 binary codec', () => {
  it('uses exact 32-byte header and round-trips odd counts (N=1, P=3, T=5) with 4-byte alignment', () => {
    expect(VRF1_HEADER_BYTES).toBe(32);

    const rawPadded = buildRawVrf1Buffer({
      rev: 7,
      startFrame: 12,
      numFrames: 5,
      numActors: 1,
      numJoints: 22,
      numProps: 3,
      includeWorldPos: true,
      includeProps: true,
      includeCamera: true,
      padOddShotIdx: true,
    });
    expect(rawPadded.byteLength % 4).toBe(0);

    const decoded = decodeVrf1(rawPadded);
    expect(decoded.version).toBe(1);
    expect(decoded.rev).toBe(7);
    expect(decoded.startFrame).toBe(12);
    expect(decoded.numFrames).toBe(5);
    expect(decoded.numActors).toBe(1);
    expect(decoded.numJoints).toBe(22);
    expect(decoded.numProps).toBe(3);
    expect(decoded.numFingerJoints).toBe(0);
    expect(Array.from(decoded.actorIds!)).toEqual([100]);
    expect(Array.from(decoded.propIds!)).toEqual([500, 501, 502]);
    expect(Array.from(decoded.shotIdx!)).toEqual([0, 1, 2, 3, 0]);

    // Check 4-byte alignment & zero-copy views on little-endian hosts
    expect(decoded.actorIds!.byteOffset % 4).toBe(0);
    expect(decoded.rootPos!.byteOffset % 4).toBe(0);
    expect(decoded.deltaRotXyzw!.byteOffset % 4).toBe(0);
    expect(decoded.worldJointPos!.byteOffset % 4).toBe(0);
    expect(decoded.propIds!.byteOffset % 4).toBe(0);
    expect(decoded.propPose!.byteOffset % 4).toBe(0);
    expect(decoded.camera!.byteOffset % 4).toBe(0);
    if (IS_LE) {
      expect(decoded.rootPos!.buffer).toBe(rawPadded);
      expect(decoded.propPose!.buffer).toBe(rawPadded);
      expect(decoded.camera!.buffer).toBe(rawPadded);
    }

    // Re-encode and verify byte-for-byte identity with padded buffer
    const reencoded = encodeVrf1(decoded);
    expect(reencoded.byteLength).toBe(rawPadded.byteLength);
    expect(new Uint8Array(reencoded)).toEqual(new Uint8Array(rawPadded));

    // Also accept unpadded exact shotIdx length when numFrames is odd
    const rawUnpadded = buildRawVrf1Buffer({
      rev: 7,
      startFrame: 12,
      numFrames: 5,
      numActors: 1,
      numJoints: 22,
      numProps: 3,
      includeWorldPos: true,
      includeProps: true,
      includeCamera: true,
      padOddShotIdx: false,
    });
    expect(rawUnpadded.byteLength).toBe(rawPadded.byteLength - 2);
    const decodedUnpadded = decodeVrf1(rawUnpadded);
    expect(Array.from(decodedUnpadded.shotIdx!)).toEqual([0, 1, 2, 3, 0]);
    expect(decodedUnpadded.camera![6]).toBeCloseTo(39.6, 5);
  });

  it('round-trips full 240-frame packet (N=2, P=3, T=240) at ~324 KiB', () => {
    const raw = buildRawVrf1Buffer({
      rev: 1,
      startFrame: 0,
      numFrames: 240,
      numActors: 2,
      numJoints: 22,
      numProps: 3,
      includeWorldPos: true,
      includeProps: true,
      includeCamera: true,
      padOddShotIdx: true,
    });

    // 32 + 8 + 5760 + 168960 + 126720 + 12 + 20160 + 9600 + 480 = 331,732 bytes (~323.96 KiB)
    expect(raw.byteLength).toBe(331_732);
    const kib = raw.byteLength / 1024;
    expect(kib).toBeGreaterThan(320);
    expect(kib).toBeLessThan(328);

    const decoded = decodeVrf1(raw);
    const reencoded = encodeVrf1(decoded);
    expect(reencoded.byteLength).toBe(331_732);
    expect(Buffer.from(reencoded).equals(Buffer.from(raw))).toBe(true);
  });

  it('round-trips optional finger channel block (48 joints) and camera-only packets', () => {
    const withFingers = buildRawVrf1Buffer({
      rev: 3,
      startFrame: 0,
      numFrames: 4,
      numActors: 1,
      numJoints: 22,
      numProps: 0,
      numFingerJoints: 48,
      includeWorldPos: false,
      includeProps: false,
      includeCamera: false,
      includeFingers: true,
      padOddShotIdx: true,
    });
    const decodedF = decodeVrf1(withFingers);
    expect(decodedF.flags & FLAG_HAS_FINGERS).toBeTruthy();
    expect(decodedF.numFingerJoints).toBe(48);
    expect(decodedF.fingerRotXyzw?.length).toBe(1 * 4 * 48 * 4);
    expect(decodedF.worldJointPos).toBeNull();
    expect(decodedF.propPose).toBeNull();
    expect(decodedF.camera).toBeNull();
    expect(new Uint8Array(encodeVrf1(decodedF))).toEqual(new Uint8Array(withFingers));

    // Camera-only packet (numActors = 0, numProps = 0)
    const camOnly: Vrf1Packet = {
      version: 1,
      flags: FLAG_CAMERA_DIRTY,
      rev: 9,
      startFrame: 20,
      numFrames: 3,
      numActors: 0,
      numJoints: 22,
      numProps: 0,
      numFingerJoints: 0,
      payloadBytes: 0,
      actorIds: null,
      rootPos: null,
      deltaRotXyzw: null,
      worldJointPos: null,
      fingerRotXyzw: null,
      propIds: null,
      propPose: null,
      camera: new Float32Array(30).fill(2.5),
      shotIdx: new Uint16Array([1, 1, 2]),
    };
    const enc = encodeVrf1(camOnly);
    expect(enc.byteLength).toBe(32 + 30 * 4 + 3 * 2 + 2);
    const dec = decodeVrf1(enc);
    expect(dec.actorIds).toBeNull();
    expect(dec.camera?.[0]).toBeCloseTo(2.5, 5);
    expect(Array.from(dec.shotIdx!)).toEqual([1, 1, 2]);
  });

  it('merges partial dirty-range packet into 240-frame FrameBuffer without mutating untouched actors or frames', () => {
    const fb = new FrameBuffer();
    fb.configure(240, [100, 101], [500, 501, 502], 22);

    const fullBuf = buildRawVrf1Buffer({
      rev: 1,
      startFrame: 0,
      numFrames: 240,
      numActors: 2,
      numJoints: 22,
      numProps: 3,
      includeWorldPos: true,
      includeProps: true,
      includeCamera: true,
      padOddShotIdx: true,
    });
    fb.mergePacket(decodeVrf1(fullBuf));

    const actor100Frame47Before = Float32Array.from(fb.getActorRoot(100, 47)!);
    const actor100Frame108Before = Float32Array.from(fb.getActorRoot(100, 108)!);
    const actor101Frame60Before = Float32Array.from(fb.getActorRoot(101, 60)!);
    const actor101Quat60Before = Float32Array.from(fb.getActorDeltaQuats(101, 60)!);
    const actor100World47Before = Float32Array.from(fb.getActorWorldJoints(100, 47)!);
    const prop501Frame60Before = Float32Array.from(fb.getPropPose(501, 60)!);
    const camFrame60Before = Float32Array.from(fb.getCamera(60)!);
    const shotFrame60Before = fb.getShotIdx(60);

    // Partial update: only actor 100 and prop 500 over frames [48, 108) (60 frames), camera NOT dirty
    const T = 60;
    const newRoots = new Float32Array(T * 3);
    const newQuats = new Float32Array(T * 22 * 4);
    const newWorld = new Float32Array(T * 22 * 3);
    for (let f = 0; f < T; f++) {
      newRoots[f * 3] = 9.0 + f;
      newRoots[f * 3 + 1] = 1.05;
      newRoots[f * 3 + 2] = -3.0;
      for (let j = 0; j < 22; j++) {
        const qBase = (f * 22 + j) * 4;
        newQuats[qBase] = 0;
        newQuats[qBase + 1] = Math.SQRT1_2;
        newQuats[qBase + 2] = 0;
        newQuats[qBase + 3] = Math.SQRT1_2;
        const wBase = (f * 22 + j) * 3;
        newWorld[wBase] = 7.7;
        newWorld[wBase + 1] = 1.2;
        newWorld[wBase + 2] = -2.2;
      }
    }
    const newPropPose = new Float32Array(T * 7);
    for (let f = 0; f < T; f++) {
      newPropPose[f * 7] = 4.2;
      newPropPose[f * 7 + 1] = 0.9;
      newPropPose[f * 7 + 2] = 1.1;
      newPropPose[f * 7 + 6] = 1.0;
    }

    const partialBuf = encodeVrf1({
      version: 1,
      flags: FLAG_HAS_WORLD_POS | FLAG_PROPS_DIRTY,
      rev: 2,
      startFrame: 48,
      numFrames: T,
      numActors: 1,
      numJoints: 22,
      numProps: 1,
      numFingerJoints: 0,
      payloadBytes: 0,
      actorIds: new Uint32Array([100]),
      rootPos: newRoots,
      deltaRotXyzw: newQuats,
      worldJointPos: newWorld,
      fingerRotXyzw: null,
      propIds: new Uint32Array([500]),
      propPose: newPropPose,
      camera: null,
      shotIdx: null,
    });
    fb.mergePacket(decodeVrf1(partialBuf));

    expect(fb.rev).toBe(2);

    // Updated slices
    const updatedRoot60 = fb.getActorRoot(100, 60)!;
    expect(updatedRoot60[0]).toBeCloseTo(9.0 + (60 - 48), 5);
    expect(updatedRoot60[1]).toBeCloseTo(1.05, 5);
    expect(fb.getActorDeltaQuats(100, 60)![1]).toBeCloseTo(Math.SQRT1_2, 5);
    expect(fb.getActorWorldJoints(100, 60)![0]).toBeCloseTo(7.7, 5);
    expect(fb.getPropPose(500, 60)![0]).toBeCloseTo(4.2, 5);

    // Untouched slices preserved identically
    expect(fb.getActorRoot(100, 47)).toEqual(actor100Frame47Before);
    expect(fb.getActorRoot(100, 108)).toEqual(actor100Frame108Before);
    expect(fb.getActorRoot(101, 60)).toEqual(actor101Frame60Before);
    expect(fb.getActorDeltaQuats(101, 60)).toEqual(actor101Quat60Before);
    expect(fb.getActorWorldJoints(100, 47)).toEqual(actor100World47Before);
    expect(fb.getPropPose(501, 60)).toEqual(prop501Frame60Before);
    expect(fb.getCamera(60)).toEqual(camFrame60Before);
    expect(fb.getShotIdx(60)).toBe(shotFrame60Before);

    // Out-of-range queries return null cleanly
    expect(fb.getActorRoot(999, 0)).toBeNull();
    expect(fb.getActorRoot(100, -1)).toBeNull();
    expect(fb.getActorRoot(100, 240)).toBeNull();
    expect(fb.getPropPose(999, 0)).toBeNull();
    expect(fb.getCamera(240)).toBeNull();
  });

  it('rejects wrong magic, unsupported version, truncated buffer, and mismatched payloadBytes', () => {
    const valid = buildRawVrf1Buffer({
      rev: 1,
      startFrame: 0,
      numFrames: 4,
      numActors: 1,
      numJoints: 22,
      numProps: 1,
      includeWorldPos: true,
      includeProps: true,
      includeCamera: true,
      padOddShotIdx: true,
    });

    // Too short for header
    expect(() => decodeVrf1(new ArrayBuffer(16))).toThrow(/header|short|truncat/i);

    // Wrong magic
    const badMagic = valid.slice(0);
    new Uint8Array(badMagic)[0] = 0x58; // 'X'
    expect(() => decodeVrf1(badMagic)).toThrow(/magic/i);

    // Unsupported version
    const badVersion = valid.slice(0);
    new DataView(badVersion).setUint16(4, 2, true);
    expect(() => decodeVrf1(badVersion)).toThrow(/version/i);

    // Truncated payload
    const truncated = valid.slice(0, valid.byteLength - 8);
    expect(() => decodeVrf1(truncated)).toThrow(/truncat|length|short/i);

    // Header payloadBytes tampered
    const badLen = valid.slice(0);
    new DataView(badLen).setUint32(28, 12, true);
    expect(() => decodeVrf1(badLen)).toThrow(/payload/i);
  });

  it('decodes cross-language vrf1_fixture.bin when present', () => {
    const fixturePath = path.join(__dirname, 'vrf1_fixture.bin');
    if (!fs.existsSync(fixturePath)) {
      return;
    }
    const rawNodeBuf = fs.readFileSync(fixturePath);
    const arrayBuf = rawNodeBuf.buffer.slice(
      rawNodeBuf.byteOffset,
      rawNodeBuf.byteOffset + rawNodeBuf.byteLength,
    );
    const pkt = decodeVrf1(arrayBuf);
    expect(pkt.version).toBe(1);
    expect(pkt.numJoints).toBe(22);
    expect(pkt.numFrames).toBeGreaterThan(0);

    if (pkt.rootPos) {
      for (let i = 0; i < pkt.rootPos.length; i++) {
        expect(Number.isFinite(pkt.rootPos[i])).toBe(true);
      }
    }
    if (pkt.deltaRotXyzw) {
      for (let i = 0; i < pkt.deltaRotXyzw.length; i += 4) {
        const x = pkt.deltaRotXyzw[i];
        const y = pkt.deltaRotXyzw[i + 1];
        const z = pkt.deltaRotXyzw[i + 2];
        const w = pkt.deltaRotXyzw[i + 3];
        const norm = Math.hypot(x, y, z, w);
        expect(norm).toBeCloseTo(1.0, 2);
      }
    }
    if (pkt.camera) {
      for (let i = 0; i < pkt.camera.length; i++) {
        expect(Number.isFinite(pkt.camera[i])).toBe(true);
      }
    }
  });
});
