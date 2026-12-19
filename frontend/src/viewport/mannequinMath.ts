import {
  VREF22_CANONICAL_HEIGHT_M,
  VREF22_HIP_HEIGHT_M,
  VREF22_JOINTS,
  VREF22_PARENTS,
  VREF22_REST_OFFSETS,
  type QuatXYZW,
  type RigProfile,
  type Vec3,
  type Vref22JointName,
} from '../types/project';

/** Canonical unit identity quaternion in `(x, y, z, w)` order. */
export const IDENTITY_QUAT: QuatXYZW = [0, 0, 0, 1];

export { VREF22_CANONICAL_HEIGHT_M, VREF22_HIP_HEIGHT_M, VREF22_REST_OFFSETS };

const regexCache = new Map<string, RegExp>();

function getCompiledRegex(pattern: string): RegExp {
  let compiled = regexCache.get(pattern);
  if (!compiled) {
    compiled = new RegExp(pattern);
    regexCache.set(pattern, compiled);
  }
  return compiled;
}

/** Normalizes a `(x, y, z, w)` quaternion, returning identity on near-zero norm. */
export function quatNormalize(q: QuatXYZW): QuatXYZW {
  const len = Math.hypot(q[0], q[1], q[2], q[3]);
  if (!Number.isFinite(len) || len < 1e-12) {
    return [0, 0, 0, 1];
  }
  const inv = 1 / len;
  return [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv];
}

/** Ensures shortest-arc positive scalar hemisphere (`w >= 0`). */
export function quatEnsurePositiveW(q: QuatXYZW): QuatXYZW {
  const n = quatNormalize(q);
  return n[3] < 0 ? [-n[0], -n[1], -n[2], -n[3]] : n;
}

/** Returns the conjugate (inverse for unit quaternions) of `q`. */
export function quatConjugate(q: QuatXYZW): QuatXYZW {
  return [-q[0], -q[1], -q[2], q[3]];
}

/** Hamilton product `a * b` in `(x, y, z, w)` convention. */
export function quatMultiply(a: QuatXYZW, b: QuatXYZW): QuatXYZW {
  const [ax, ay, az, aw] = a;
  const [bx, by, bz, bw] = b;
  return [
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  ];
}

/** Constructs a unit quaternion from an axis (normalized internally) and angle in radians. */
export function quatFromAxisAngle(axis: Vec3, angleRad: number): QuatXYZW {
  const len = Math.hypot(axis[0], axis[1], axis[2]);
  if (!Number.isFinite(len) || len < 1e-12 || !Number.isFinite(angleRad)) {
    return [0, 0, 0, 1];
  }
  const half = angleRad * 0.5;
  const s = Math.sin(half) / len;
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(half)];
}

/** Returns the shortest-arc unit quaternion rotating vector `from` onto vector `to`. */
export function quatFromUnitVectors(from: Vec3, to: Vec3): QuatXYZW {
  const fl = Math.hypot(from[0], from[1], from[2]);
  const tl = Math.hypot(to[0], to[1], to[2]);
  if (!Number.isFinite(fl) || !Number.isFinite(tl) || fl < 1e-12 || tl < 1e-12) {
    return [0, 0, 0, 1];
  }
  const fx = from[0] / fl;
  const fy = from[1] / fl;
  const fz = from[2] / fl;
  const tx = to[0] / tl;
  const ty = to[1] / tl;
  const tz = to[2] / tl;

  const dot = Math.max(-1, Math.min(1, fx * tx + fy * ty + fz * tz));
  if (dot > 1 - 1e-7) {
    return [0, 0, 0, 1];
  }
  if (dot < -1 + 1e-7) {
    // 180-degree flip: pick any stable orthogonal axis
    let ax = -fz;
    let ay = 0;
    let az = fx;
    if (Math.hypot(ax, ay, az) < 1e-5) {
      ax = 0;
      ay = fz;
      az = -fy;
    }
    return quatFromAxisAngle([ax, ay, az], Math.PI);
  }
  const cx = fy * tz - fz * ty;
  const cy = fz * tx - fx * tz;
  const cz = fx * ty - fy * tx;
  return quatFromAxisAngle([cx, cy, cz], Math.acos(dot));
}

/** Rotates 3D vector `v` by unit quaternion `q` (`q * (v, 0) * conj(q)`). */
export function quatRotateVec3(q: QuatXYZW, v: Vec3): Vec3 {
  const [qx, qy, qz, qw] = quatNormalize(q);
  const [vx, vy, vz] = v;
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx + qw * tx + (qy * tz - qz * ty),
    vy + qw * ty + (qz * tx - qx * tz),
    vz + qw * tz + (qx * ty - qy * tx),
  ];
}

/** Geodesic angular distance between two unit quaternions in radians (`[0, pi]`). */
export function quatAngleBetween(a: QuatXYZW, b: QuatXYZW): number {
  const na = quatNormalize(a);
  const nb = quatNormalize(b);
  const dot = Math.abs(na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2] + na[3] * nb[3]);
  return 2 * Math.acos(Math.min(1, dot));
}

/**
 * Raises unit quaternion `q` to a real scalar power along its shortest arc
 * (`exp(power * log(q))`). Guarantees `quatPow(q, a) * quatPow(q, b) == quatPow(q, a + b)`.
 */
export function quatPow(q: QuatXYZW, power: number): QuatXYZW {
  if (!Number.isFinite(power) || Math.abs(power) < 1e-15) {
    return [0, 0, 0, 1];
  }
  const n = quatEnsurePositiveW(q);
  const vLen = Math.hypot(n[0], n[1], n[2]);
  if (vLen < 1e-12) {
    return [0, 0, 0, 1];
  }
  const halfAngle = Math.atan2(vLen, n[3]);
  const scaledHalf = halfAngle * power;
  const scale = Math.sin(scaledHalf) / vLen;
  return quatNormalize([n[0] * scale, n[1] * scale, n[2] * scale, Math.cos(scaledHalf)]);
}

/** Spherical linear interpolation between `a` and `b` along the shortest arc. */
export function quatSlerp(a: QuatXYZW, b: QuatXYZW, t: number): QuatXYZW {
  const na = quatNormalize(a);
  let nb = quatNormalize(b);
  let dot = na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2] + na[3] * nb[3];
  if (dot < 0) {
    dot = -dot;
    nb = [-nb[0], -nb[1], -nb[2], -nb[3]];
  }
  if (dot > 0.999995) {
    return quatNormalize([
      na[0] + (nb[0] - na[0]) * t,
      na[1] + (nb[1] - na[1]) * t,
      na[2] + (nb[2] - na[2]) * t,
      na[3] + (nb[3] - na[3]) * t,
    ]);
  }
  const theta = Math.acos(Math.min(1, dot));
  const sinTheta = Math.sin(theta);
  const wa = Math.sin((1 - t) * theta) / sinTheta;
  const wb = Math.sin(t * theta) / sinTheta;
  return quatNormalize([
    na[0] * wa + nb[0] * wb,
    na[1] * wa + nb[1] * wb,
    na[2] * wa + nb[2] * wb,
    na[3] * wa + nb[3] * wb,
  ]);
}

/**
 * Strips an exporter numeric or namespace suffix using the given regex string.
 * E.g. `stripBoneSuffix('pelvis_78', '_\\d+$') === 'pelvis'`,
 * `stripBoneSuffix('spine_01_61', '_\\d+$') === 'spine_01'`.
 */
export function stripBoneSuffix(name: string, regex?: string | null): string {
  if (!regex) {
    return name;
  }
  return name.replace(getCompiledRegex(regex), '');
}

/**
 * Resolves a single stripped bone name (such as a UE5 `spine_02` or
 * `lowerarm_twist_01_l` entry) back to the exact bone name in `boneNames`.
 * Checks exact match BEFORE applying `stripRegex` so clean names like
 * `spine_01` are never over-stripped to `spine`.
 */
export function findBoneByStrippedName(
  boneNames: readonly string[],
  targetName: string,
  stripRegex?: string | null,
): string | null {
  const lowerTarget = targetName.toLowerCase();

  // Pass 1: exact raw match
  for (const raw of boneNames) {
    if (raw === targetName) return raw;
  }
  // Pass 2: case-insensitive raw match
  for (const raw of boneNames) {
    if (raw.toLowerCase() === lowerTarget) return raw;
  }
  if (!stripRegex) {
    return null;
  }
  // Pass 3: exact stripped match
  for (const raw of boneNames) {
    if (stripBoneSuffix(raw, stripRegex) === targetName) return raw;
  }
  // Pass 4: case-insensitive stripped match
  for (const raw of boneNames) {
    if (stripBoneSuffix(raw, stripRegex).toLowerCase() === lowerTarget) return raw;
  }
  return null;
}

/**
 * Maps canonical `vref22` joint names to actual bone names present in `boneNames`
 * according to `profile.joint_map` and `profile.strip_suffix_regex`.
 * Exact candidate names are checked prior to regex suffix stripping so clean
 * UE5 names (`spine_01`) are never mis-stripped into `spine`.
 */
export function findCanonicalBoneMapping(
  boneNames: readonly string[],
  profile: RigProfile,
): Map<string, string> {
  const mapping = new Map<string, string>();
  const rawExact = new Map<string, string>();
  const rawLower = new Map<string, string>();
  const strippedExact = new Map<string, string>();
  const strippedLower = new Map<string, string>();

  for (const raw of boneNames) {
    if (!rawExact.has(raw)) rawExact.set(raw, raw);
    const rl = raw.toLowerCase();
    if (!rawLower.has(rl)) rawLower.set(rl, raw);
    if (profile.strip_suffix_regex) {
      const stripped = stripBoneSuffix(raw, profile.strip_suffix_regex);
      if (!strippedExact.has(stripped)) strippedExact.set(stripped, raw);
      const sl = stripped.toLowerCase();
      if (!strippedLower.has(sl)) strippedLower.set(sl, raw);
    }
  }

  for (const canon of VREF22_JOINTS) {
    const candidates = profile.joint_map[canon];
    if (!candidates || candidates.length === 0) continue;

    let matched: string | undefined;
    for (const candidate of candidates) {
      matched = rawExact.get(candidate) ?? rawLower.get(candidate.toLowerCase());
      if (matched) break;
    }
    if (!matched && profile.strip_suffix_regex) {
      for (const candidate of candidates) {
        matched =
          strippedExact.get(candidate) ?? strippedLower.get(candidate.toLowerCase());
        if (matched) break;
      }
    }
    if (matched) {
      mapping.set(canon, matched);
    }
  }

  return mapping;
}

/**
 * Picks the best matching `RigProfile` for a loaded skeleton's node/bone names
 * using `detect_patterns` hit ratio and `joint_map` coverage as tiebreaker.
 */
export function detectRigProfile(
  boneNames: readonly string[],
  profiles: readonly RigProfile[],
): RigProfile | null {
  let best: RigProfile | null = null;
  let bestScore = -1;

  for (const profile of profiles) {
    const patterns = profile.detect_patterns ?? [];
    let patternHits = 0;
    for (const pat of patterns) {
      const re = getCompiledRegex(pat);
      if (boneNames.some((n) => re.test(n))) {
        patternHits += 1;
      }
    }
    const patternRatio = patterns.length > 0 ? patternHits / patterns.length : 0;
    const mappedCount = findCanonicalBoneMapping(boneNames, profile).size;
    // Prefer full pattern hit + high canonical joint coverage
    const score = patternRatio * 100 + mappedCount;
    if (score > bestScore && (patternHits > 0 || mappedCount >= 12)) {
      bestScore = score;
      best = profile;
    }
  }

  return best;
}

/**
 * Distributes the 3 canonical spine delta rotations (`Spine1`, `Spine2`, `Chest`)
 * across UE5's 5-spine chain (`spine_01..spine_05`, or `weights.length` bones).
 *
 * - When `weights` is omitted: uses UE5 segment-preserving split
 *   `[spine1^0.5, spine1^0.5, spine2, chest^0.5, chest^0.5]`, so each canonical
 *   segment AND the full product `q0 * q1 * q2 * q3 * q4 === spine1 * spine2 * chest`
 *   match to floating-point precision even for non-commuting multi-axis rotations.
 * - When `weights` is supplied: normalizes positive weights and splits the exact
 *   composed rotation `qTotal = spine1 * spine2 * chest` via `quatPow(qTotal, w_i)`,
 *   guaranteeing `prod(q_i) === spine1 * spine2 * chest` within `< 1e-12` (<< `1e-4`).
 */
export function distributeSpineDelta(
  spine1: QuatXYZW,
  spine2: QuatXYZW,
  chest: QuatXYZW,
  weights?: readonly number[],
): QuatXYZW[] {
  const s1 = quatNormalize(spine1);
  const s2 = quatNormalize(spine2);
  const ch = quatNormalize(chest);

  if (!weights || weights.length === 0) {
    const s1Half = quatPow(s1, 0.5);
    const chHalf = quatPow(ch, 0.5);
    return [s1Half, s1Half, s2, chHalf, chHalf];
  }

  const clamped = weights.map((w) => (Number.isFinite(w) && w > 0 ? w : 0));
  const sum = clamped.reduce((acc, w) => acc + w, 0);
  const normalized =
    sum > 1e-12
      ? clamped.map((w) => w / sum)
      : clamped.map(() => 1 / clamped.length);

  const total = quatNormalize(quatMultiply(quatMultiply(s1, s2), ch));
  return normalized.map((w) => quatPow(total, w));
}

/**
 * Profile-driven spine distributor matching `RigProfile.spine_split`
 * (e.g. `ue5.json`: `Spine1 -> {spine_01: 0.5, spine_02: 0.5}`, `Spine2 -> {spine_03: 1.0}`,
 * `Chest -> {spine_04: 0.5, spine_05: 0.5}`). Normalizes weights per canonical segment
 * and composes duplicate target bones cleanly if any overlap.
 */
export function distributeSpineByProfile(
  spine1: QuatXYZW,
  spine2: QuatXYZW,
  chest: QuatXYZW,
  spineSplit: RigProfile['spine_split'],
): Map<string, QuatXYZW> {
  const out = new Map<string, QuatXYZW>();
  const sources: ReadonlyArray<[string, QuatXYZW]> = [
    ['Spine1', quatNormalize(spine1)],
    ['Spine2', quatNormalize(spine2)],
    ['Chest', quatNormalize(chest)],
  ];

  for (const [canonName, q] of sources) {
    const splitSpec = spineSplit[canonName];
    if (!splitSpec) continue;
    const entries = Object.entries(splitSpec).filter(
      ([, w]) => Number.isFinite(w) && w > 0,
    );
    if (entries.length === 0) continue;
    const totalWeight = entries.reduce((acc, [, w]) => acc + w, 0);
    for (const [targetBone, weight] of entries) {
      const part = quatPow(q, weight / totalWeight);
      const prev = out.get(targetBone);
      out.set(targetBone, prev ? quatNormalize(quatMultiply(prev, part)) : part);
    }
  }

  return out;
}

/**
 * Swing-twist decomposition of `q` around `axis`, splitting `ratio` of the twist
 * (roll) rotation into `twist` while keeping the entire swing component and
 * `(1 - ratio)` of the twist in `main`.
 *
 * Invariants:
 * - `main * twist === q` (up to quaternion double-cover sign)
 * - `main` rotates `axis` to the exact same direction as `q` (swing axis unaltered)
 * - `twist` is a pure rotation around unit `axis` by `ratio * twistAngle`.
 */
export function splitTwistRoll(
  q: QuatXYZW,
  axis: Vec3,
  ratio: number,
): { main: QuatXYZW; twist: QuatXYZW } {
  const qn = quatEnsurePositiveW(q);
  const axisLen = Math.hypot(axis[0], axis[1], axis[2]);
  if (!Number.isFinite(axisLen) || axisLen < 1e-12 || !Number.isFinite(ratio)) {
    return { main: qn, twist: [0, 0, 0, 1] };
  }

  const ax = axis[0] / axisLen;
  const ay = axis[1] / axisLen;
  const az = axis[2] / axisLen;

  const proj = qn[0] * ax + qn[1] * ay + qn[2] * az;
  const twistNorm = Math.hypot(proj * ax, proj * ay, proj * az, qn[3]);

  if (twistNorm < 1e-8) {
    // Pure 180-degree swing orthogonal to `axis`: zero twist component.
    return { main: qn, twist: [0, 0, 0, 1] };
  }

  const twistFull: QuatXYZW = [
    (proj * ax) / twistNorm,
    (proj * ay) / twistNorm,
    (proj * az) / twistNorm,
    qn[3] / twistNorm,
  ];
  const swing = quatNormalize(quatMultiply(qn, quatConjugate(twistFull)));

  const r = Math.max(0, Math.min(1, ratio));
  const twist = quatPow(twistFull, r);
  const twistRemain = quatPow(twistFull, 1 - r);
  const main = quatNormalize(quatMultiply(swing, twistRemain));

  return { main, twist };
}

/**
 * Conjugates a canonical Y-up `+Z`-forward delta rotation into a target bone's
 * parent-local coordinate frame and multiplies onto `restLocal`:
 *
 *   `deltaLocal = conj(basis) * deltaCanon * basis`
 *   `result     = deltaLocal * restLocal`
 *
 * Where `basis` is the parent bone's rest-pose world rotation (`local -> canonical`),
 * defaulting to identity `[0, 0, 0, 1]`. Across any kinematic chain this preserves
 * `W_i = D_i * W_{i,rest}` regardless of arbitrary exporter bone axes (e.g. UE5).
 */
export function applyDeltaConjugation(
  restLocal: QuatXYZW,
  deltaCanon: QuatXYZW,
  basis?: QuatXYZW,
): QuatXYZW {
  const r = quatNormalize(restLocal);
  const d = quatNormalize(deltaCanon);
  if (!basis) {
    return quatNormalize(quatMultiply(d, r));
  }
  const b = quatNormalize(basis);
  const deltaLocal = quatMultiply(quatMultiply(quatConjugate(b), d), b);
  return quatNormalize(quatMultiply(deltaLocal, r));
}

/**
 * Inverse of `applyDeltaConjugation`: recovers canonical delta rotation `deltaCanon`
 * given a bone's current local rotation, its rest local rotation, and its parent's
 * rest world `basis`. Used when committing FK Gizmo rotations back to Python.
 */
export function extractCanonicalDelta(
  currentLocal: QuatXYZW,
  restLocal: QuatXYZW,
  basis?: QuatXYZW,
): QuatXYZW {
  const cur = quatNormalize(currentLocal);
  const rest = quatNormalize(restLocal);
  const deltaLocal = quatMultiply(cur, quatConjugate(rest));
  if (!basis) {
    return quatEnsurePositiveW(deltaLocal);
  }
  const b = quatNormalize(basis);
  return quatEnsurePositiveW(quatMultiply(quatMultiply(b, deltaLocal), quatConjugate(b)));
}

/**
 * Converts a canonical world-space root position in meters into a scaled armature's
 * local space (`pos / defaultScale`). For `Xbot.glb` (`Armature.scale = 0.01`),
 * `[1.2, 1.0, -0.5] m -> [120, 100, -50] cm`.
 */
export function normalizeRootScale(pos: Vec3, defaultScale: number): Vec3 {
  if (!Number.isFinite(defaultScale) || Math.abs(defaultScale) < 1e-8) {
    throw new RangeError(`Invalid defaultScale: ${defaultScale}`);
  }
  const inv = 1 / defaultScale;
  return [pos[0] * inv, pos[1] * inv, pos[2] * inv];
}

/**
 * Converts a scaled armature's local root position back into canonical world meters
 * (`localPos * defaultScale`). Exact inverse of `normalizeRootScale`.
 */
export function denormalizeRootScale(localPos: Vec3, defaultScale: number): Vec3 {
  if (!Number.isFinite(defaultScale) || Math.abs(defaultScale) < 1e-8) {
    throw new RangeError(`Invalid defaultScale: ${defaultScale}`);
  }
  return [
    localPos[0] * defaultScale,
    localPos[1] * defaultScale,
    localPos[2] * defaultScale,
  ];
}

/**
 * Accumulates world-space canonical delta rotations `D_i = D_parent * delta_i`
 * for all 22 `vref22` joints (used to orient flat rigid nodes in `soma-robot.glb`).
 */
export function accumulateWorldRotations(
  deltaRotXyzw: Float32Array | readonly number[],
): QuatXYZW[] {
  const count = VREF22_JOINTS.length;
  const world = new Array<QuatXYZW>(count);
  for (let i = 0; i < count; i++) {
    const base = i * 4;
    const local: QuatXYZW =
      base + 3 < deltaRotXyzw.length
        ? quatNormalize([
            deltaRotXyzw[base],
            deltaRotXyzw[base + 1],
            deltaRotXyzw[base + 2],
            deltaRotXyzw[base + 3],
          ])
        : IDENTITY_QUAT;
    const parentIdx = VREF22_PARENTS[i];
    world[i] = parentIdx < 0 ? local : quatNormalize(quatMultiply(world[parentIdx], local));
  }
  return world;
}

/**
 * Computes simple canonical forward kinematics positions in meters from
 * `rootPos`, `deltaRotXyzw`, and optional `heightScale` (`height_m / VREF22_CANONICAL_HEIGHT_M`).
 * Used as fallback when a `VRF1` packet omits `worldJointPos`.
 */
export function computeCanonicalWorldPositions(
  rootPos: Float32Array | readonly number[],
  deltaRotXyzw: Float32Array | readonly number[],
  heightScale = 1.0,
): { positions: Vec3[]; rotations: QuatXYZW[] } {
  const rotations = accumulateWorldRotations(deltaRotXyzw);
  const count = VREF22_JOINTS.length;
  const positions = new Array<Vec3>(count);
  positions[0] = [rootPos[0] ?? 0, rootPos[1] ?? VREF22_HIP_HEIGHT_M * heightScale, rootPos[2] ?? 0];

  for (let i = 1; i < count; i++) {
    const p = VREF22_PARENTS[i];
    const off = VREF22_REST_OFFSETS[i];
    const scaledOff: Vec3 = [off[0] * heightScale, off[1] * heightScale, off[2] * heightScale];
    const rotOff = quatRotateVec3(rotations[p], scaledOff);
    const parentPos = positions[p];
    positions[i] = [
      parentPos[0] + rotOff[0],
      parentPos[1] + rotOff[1],
      parentPos[2] + rotOff[2],
    ];
  }
  return { positions, rotations };
}

/** Classifies a canonical or raw bone name as left limb, right limb, or center torso/head. */
export function classifyLimbSide(boneName: string): 'left' | 'right' | 'center' {
  const lower = boneName.toLowerCase();
  if (
    lower.includes('left') ||
    /(^|[_:])l($|[_:])/.test(lower) ||
    /_l_\d+$/.test(lower) ||
    lower.endsWith('_l')
  ) {
    // Exclude eye/ear bones so head stays uniform
    if (lower.includes('eye') || lower.includes('ear')) return 'center';
    return 'left';
  }
  if (
    lower.includes('right') ||
    /(^|[_:])r($|[_:])/.test(lower) ||
    /_r_\d+$/.test(lower) ||
    lower.endsWith('_r')
  ) {
    if (lower.includes('eye') || lower.includes('ear')) return 'center';
    return 'right';
  }
  return 'center';
}

export type { Vref22JointName };
