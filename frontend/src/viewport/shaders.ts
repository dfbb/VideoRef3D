import * as THREE from 'three';
import type { PropDisplayMode, RenderPassMode } from '../types/project';

export type { RenderPassMode };

export interface ClayMaterialOptions {
  /** Relative HSL lightness shift applied to `colorHex` (e.g. `+0.06` left, `-0.06` right). */
  limbLuminanceDelta?: number;
  /** Subtle camera-space Fresnel rim intensity in `[0, 1]` (default `0.26`). */
  rimStrength?: number;
  /** Rim tint hex (default `'#ffffff'`). */
  rimColor?: string;
  /** Enable per-vertex RGB multiplier (used for single-mesh L/R limb luminance). */
  vertexColors?: boolean;
  /** Opacity in `[0, 1]` (default `1.0`). */
  opacity?: number;
  /** Optional flat shading for rigid debug meshes. */
  flatShading?: boolean;
  /** Render both faces when needed. */
  doubleSided?: boolean;
}

export interface TrueGreyMaterialOptions {
  /** If true, returns strictly unshaded flat `RGB(128,128,128)` without diffuse angle shading. */
  flat?: boolean;
  doubleSided?: boolean;
}

export interface DepthQuantileStats {
  near: number;
  far: number;
  p01: number;
  p99: number;
  min: number;
  max: number;
  sampleCount: number;
}

interface ClayUniformBag {
  uRimStrength: { value: number };
  uRimColor: { value: THREE.Color };
}

interface InverseDepthUniformBag {
  uInvDepthNear: { value: number };
  uInvDepthFar: { value: number };
}

let cachedClayMatcap: THREE.DataTexture | null = null;
let cachedTrueGreyMatcap: THREE.DataTexture | null = null;

/**
 * Generates a neutral studio clay `DataTexture` matcap (DOM/canvas-free so it is
 * safe in Vitest Node environments and runs with zero scene lights in WebGL2).
 * Combines a soft overhead key, cool-neutral fill, subtle ground bounce, and gentle
 * velvet edge wrap without harsh specular highlights.
 */
function createProceduralClayMatcap(size = 128): THREE.DataTexture {
  const data = new Uint8Array(size * size * 4);
  const keyDir = [0.34, 0.72, 0.6];
  const keyLen = Math.hypot(keyDir[0], keyDir[1], keyDir[2]);
  const kx = keyDir[0] / keyLen;
  const ky = keyDir[1] / keyLen;
  const kz = keyDir[2] / keyLen;

  const fillDir = [-0.62, 0.28, 0.73];
  const fillLen = Math.hypot(fillDir[0], fillDir[1], fillDir[2]);
  const fx = fillDir[0] / fillLen;
  const fy = fillDir[1] / fillLen;
  const fz = fillDir[2] / fillLen;

  for (let y = 0; y < size; y++) {
    const ny = (y / (size - 1)) * 2 - 1;
    for (let x = 0; x < size; x++) {
      const nx = (x / (size - 1)) * 2 - 1;
      const r2 = nx * nx + ny * ny;
      let sx = nx;
      let sy = ny;
      let sz: number;
      if (r2 >= 1) {
        const inv = 1 / Math.sqrt(r2);
        sx *= inv;
        sy *= inv;
        sz = 0;
      } else {
        sz = Math.sqrt(1 - r2);
      }

      // Wrapped half-Lambert clay shading for readable self-occlusion without pitch-black troughs
      const key = Math.max(0, sx * kx + sy * ky + sz * kz);
      const wrapKey = Math.pow(key * 0.68 + 0.32, 1.15);
      const fill = Math.max(0, sx * fx + sy * fy + sz * fz) * 0.28;
      const bounce = Math.max(0, -sy) * 0.14;
      const hemi = (sy * 0.5 + 0.5) * 0.12;
      // Very broad satin clay sheen (no crisp plastic specular hotspot)
      const sheen = Math.pow(Math.max(0, sz), 3.0) * 0.08;

      const base = Math.min(1, Math.max(0, 0.18 + wrapKey * 0.64 + fill + bounce + hemi + sheen));
      // Subtle warm highlight / cool shadow split (< 2% shift) keeps actor identity hues pure
      const r = Math.min(1, base * 1.015);
      const g = Math.min(1, base);
      const b = Math.min(1, base * (0.985 + (1 - key) * 0.03));

      const idx = (y * size + x) * 4;
      data[idx] = Math.round(r * 255);
      data[idx + 1] = Math.round(g * 255);
      data[idx + 2] = Math.round(b * 255);
      data[idx + 3] = 255;
    }
  }

  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Generates a strictly achromatic (`R === G === B`), zero-specular, zero-AO
 * flat-diffuse matcap centered at 50% neutral grey (`RGB(128,128,128)`).
 */
function createProceduralTrueGreyMatcap(size = 64): THREE.DataTexture {
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    const ny = (y / (size - 1)) * 2 - 1;
    for (let x = 0; x < size; x++) {
      const nx = (x / (size - 1)) * 2 - 1;
      const r2 = nx * nx + ny * ny;
      const sz = r2 >= 1 ? 0 : Math.sqrt(1 - r2);
      const sy = r2 >= 1 ? ny / Math.sqrt(r2) : ny;
      // Soft pure-diffuse modulation centered right at 0.502 (128/255), zero specular, zero AO
      const ndotl = Math.max(0, sz * 0.85 + sy * 0.35);
      const val = Math.min(1, Math.max(0, 0.36 + ndotl * 0.28));
      const byte = Math.round(val * 255);
      const idx = (y * size + x) * 4;
      data[idx] = byte;
      data[idx + 1] = byte;
      data[idx + 2] = byte;
      data[idx + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.colorSpace = THREE.NoColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

export function getSharedClayMatcap(): THREE.DataTexture {
  if (!cachedClayMatcap) {
    cachedClayMatcap = createProceduralClayMatcap(128);
  }
  return cachedClayMatcap;
}

export function getSharedTrueGreyMatcap(): THREE.DataTexture {
  if (!cachedTrueGreyMatcap) {
    cachedTrueGreyMatcap = createProceduralTrueGreyMatcap(64);
  }
  return cachedTrueGreyMatcap;
}

/** Shifts `colorHex` lightness by `delta` (e.g. `±0.06` for L/R limbs). */
export function applyLimbLuminance(colorHex: string, delta: number): THREE.Color {
  const color = new THREE.Color(colorHex);
  if (Math.abs(delta) < 1e-6) return color;
  const hsl = { h: 0, s: 0, l: 0 };
  color.getHSL(hsl);
  const nextL = Math.max(0.08, Math.min(0.92, hsl.l + delta));
  color.setHSL(hsl.h, hsl.s, nextL);
  return color;
}

/**
 * Picks a high-contrast visor color (`#F8FAFC` or `#0F172A`) against an actor's base hue
 * so the `+Z` head orientation strip stays unmistakably readable on every mannequin tint.
 */
export function pickVisorContrastColor(actorColorHex: string): string {
  const c = new THREE.Color(actorColorHex);
  const luma = 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
  return luma > 0.58 ? '#111827' : '#F8FAFC';
}

/**
 * Creates a zero-light camera-space clay `MeshMatcapMaterial` with subtle Fresnel rim.
 * Works natively on BOTH `SkinnedMesh` (WebGL2 `boneTexture` GPU skinning) and rigid `Mesh`.
 */
export function createClayMaterial(
  colorHex: string,
  options: ClayMaterialOptions = {},
): THREE.MeshMatcapMaterial {
  const {
    limbLuminanceDelta = 0,
    rimStrength = 0.26,
    rimColor = '#ffffff',
    vertexColors = false,
    opacity = 1.0,
    flatShading = false,
    doubleSided = false,
  } = options;

  const tinted = applyLimbLuminance(colorHex, limbLuminanceDelta);
  const transparent = opacity < 0.999;

  const mat = new THREE.MeshMatcapMaterial({
    color: tinted,
    matcap: getSharedClayMatcap(),
    vertexColors,
    opacity,
    transparent,
    flatShading,
    side: doubleSided ? THREE.DoubleSide : THREE.FrontSide,
  });

  const uniforms: ClayUniformBag = {
    uRimStrength: { value: Math.max(0, Math.min(1, rimStrength)) },
    uRimColor: { value: new THREE.Color(rimColor) },
  };
  mat.userData.clayUniforms = uniforms;
  mat.customProgramCacheKey = () => 'vref3d_clay_matcap_fresnel_v1';

  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uRimStrength = uniforms.uRimStrength;
    shader.uniforms.uRimColor = uniforms.uRimColor;
    shader.fragmentShader = shader.fragmentShader
      .replace(
        'varying vec3 vViewPosition;',
        'varying vec3 vViewPosition;\nuniform float uRimStrength;\nuniform vec3 uRimColor;',
      )
      .replace(
        'vec3 outgoingLight = diffuseColor.rgb * matcapColor.rgb;',
        [
          'vec3 outgoingLight = diffuseColor.rgb * matcapColor.rgb;',
          'float vrefNdotV = clamp( dot( normalize( normal ), viewDir ), 0.0, 1.0 );',
          'float vrefFresnel = pow( 1.0 - vrefNdotV, 2.5 ) * uRimStrength;',
          'outgoingLight = mix( outgoingLight, uRimColor, vrefFresnel );',
        ].join('\n'),
      );
  };

  return mat;
}

/**
 * Neutral 50% grey `RGB(128,128,128)` (`#808080`) material with zero specular,
 * zero AO, and zero color cast (prevents V2V cross-color bleeding in `true_grey.mp4`).
 * Supports GPU skinning on `SkinnedMesh` and rigid `Mesh` with zero scene lights.
 */
export function createTrueGreyMaterial(
  options: TrueGreyMaterialOptions = {},
): THREE.Material {
  const side = options.doubleSided ? THREE.DoubleSide : THREE.FrontSide;
  if (options.flat) {
    return new THREE.MeshBasicMaterial({
      color: '#808080',
      toneMapped: false,
      fog: false,
      side,
    });
  }
  return new THREE.MeshMatcapMaterial({
    color: '#ffffff',
    matcap: getSharedTrueGreyMatcap(),
    toneMapped: false,
    fog: false,
    side,
  });
}

/**
 * Normalized inverse depth `1/z` material (`(1/z - 1/far) / (1/near - 1/far)` clamped `[0, 1]`),
 * where near foreground maps to bright white (`1.0`) and far plane maps to black (`0.0`).
 * Built on `THREE.MeshDepthMaterial` + `onBeforeCompile` so Three.js `0.174` GPU skinning
 * (`USE_SKINNING` + `boneTexture`) operates identically on skinned and static meshes.
 */
export function createInverseDepthMaterial(
  near: number,
  far: number,
  doubleSided = false,
): THREE.MeshDepthMaterial {
  const safeNear = Math.max(1e-3, near);
  const safeFar = Math.max(safeNear + 1e-3, far);

  const mat = new THREE.MeshDepthMaterial({
    depthPacking: THREE.BasicDepthPacking,
    side: doubleSided ? THREE.DoubleSide : THREE.FrontSide,
  });
  mat.toneMapped = false;

  const uniforms: InverseDepthUniformBag = {
    uInvDepthNear: { value: safeNear },
    uInvDepthFar: { value: safeFar },
  };
  mat.userData.inverseDepthUniforms = uniforms;
  mat.customProgramCacheKey = () => 'vref3d_inverse_depth_v1';

  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uInvDepthNear = uniforms.uInvDepthNear;
    shader.uniforms.uInvDepthFar = uniforms.uInvDepthFar;
    shader.vertexShader = shader.vertexShader
      .replace(
        'varying vec2 vHighPrecisionZW;',
        'varying vec2 vHighPrecisionZW;\nvarying float vLinearViewZ;',
      )
      .replace(
        'vHighPrecisionZW = gl_Position.zw;',
        'vHighPrecisionZW = gl_Position.zw;\nvLinearViewZ = -mvPosition.z;',
      );
    shader.fragmentShader = shader.fragmentShader
      .replace(
        'varying vec2 vHighPrecisionZW;',
        'varying vec2 vHighPrecisionZW;\nuniform float uInvDepthNear;\nuniform float uInvDepthFar;\nvarying float vLinearViewZ;',
      )
      .replace(
        'gl_FragColor = vec4( vec3( 1.0 - fragCoordZ ), opacity );',
        [
          'float vrefZ = max( vLinearViewZ, 1e-4 );',
          'float vrefInvNear = 1.0 / max( uInvDepthNear, 1e-4 );',
          'float vrefInvFar = 1.0 / max( uInvDepthFar, uInvDepthNear + 1e-4 );',
          'float vrefInvDepth = clamp( ( ( 1.0 / vrefZ ) - vrefInvFar ) / max( vrefInvNear - vrefInvFar, 1e-6 ), 0.0, 1.0 );',
          'gl_FragColor = vec4( vec3( vrefInvDepth ), opacity );',
        ].join('\n'),
      );
  };

  return mat;
}

/** Alias matching Task 11 plan naming. */
export const createDepthMaterial = createInverseDepthMaterial;

/** Updates `near` / `far` uniforms on a material returned by `createInverseDepthMaterial`. */
export function updateInverseDepthRange(
  material: THREE.Material,
  near: number,
  far: number,
): void {
  const bag = material.userData?.inverseDepthUniforms as
    | InverseDepthUniformBag
    | undefined;
  if (!bag) return;
  const safeNear = Math.max(1e-3, near);
  const safeFar = Math.max(safeNear + 1e-3, far);
  bag.uInvDepthNear.value = safeNear;
  bag.uInvDepthFar.value = safeFar;
}

/** Pure CPU equivalent of the inverse depth `1/z` formula used in `createInverseDepthMaterial`. */
export function computeInverseDepth(viewZ: number, near: number, far: number): number {
  const safeNear = Math.max(1e-4, near);
  const safeFar = Math.max(safeNear + 1e-4, far);
  const safeZ = Math.max(1e-4, viewZ);
  const invNear = 1 / safeNear;
  const invFar = 1 / safeFar;
  const raw = (1 / safeZ - invFar) / (invNear - invFar);
  return Math.max(0, Math.min(1, raw));
}

function linearQuantile(sorted: Float32Array, q: number): number {
  const n = sorted.length;
  if (n === 0) return 0;
  if (n === 1) return sorted[0];
  const pos = Math.max(0, Math.min(1, q)) * (n - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(n - 1, lo + 1);
  const frac = pos - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

/**
 * Computes `p01` / `p99` / `min` / `max` quantiles for normalized inverse depth values
 * (suitable for `depth_meta.json`). Pass either `Float32Array` values in `[0, 1]` or
 * `Uint8Array` RGBA/single-channel pixel buffers (`channelStride = 4` for RGBA readPixels).
 * Zero pixels (`<= 0`) are excluded as background by default.
 */
export function computeInverseDepthQuantiles(
  values: Float32Array | Uint8Array | readonly number[],
  near: number,
  far: number,
  options: { channelStride?: number; excludeZeroBackground?: boolean; maxSamples?: number } = {},
): DepthQuantileStats {
  const {
    channelStride = 1,
    excludeZeroBackground = true,
    maxSamples = 65536,
  } = options;
  const isByte = values instanceof Uint8Array;
  const totalPixels = Math.floor(values.length / channelStride);
  const pixelStep = Math.max(1, Math.floor(totalPixels / maxSamples));

  const collected: number[] = [];
  for (let p = 0; p < totalPixels; p += pixelStep) {
    const raw = values[p * channelStride];
    const norm = isByte ? raw / 255 : raw;
    if (!Number.isFinite(norm)) continue;
    if (excludeZeroBackground && norm <= 0) continue;
    collected.push(Math.max(0, Math.min(1, norm)));
  }

  if (collected.length === 0) {
    return { near, far, p01: 0, p99: 0, min: 0, max: 0, sampleCount: 0 };
  }

  const sorted = Float32Array.from(collected);
  sorted.sort();
  return {
    near,
    far,
    p01: linearQuantile(sorted, 0.01),
    p99: linearQuantile(sorted, 0.99),
    min: sorted[0],
    max: sorted[sorted.length - 1],
    sampleCount: sorted.length,
  };
}

/** Camera-space RGB normal material (`normal * 0.5 + 0.5`) with native GPU skinning. */
export function createCameraNormalMaterial(doubleSided = false): THREE.MeshNormalMaterial {
  const mat = new THREE.MeshNormalMaterial({
    flatShading: false,
    side: doubleSided ? THREE.DoubleSide : THREE.FrontSide,
  });
  mat.toneMapped = false;
  return mat;
}

/** Alias matching Task 11 plan naming. */
export const createNormalMaterial = createCameraNormalMaterial;

/** Flat unlit solid RGB instance ID mask material (tone-mapping disabled, anti-ID-swap). */
export function createIdMaskMaterial(
  idHex: string,
  doubleSided = false,
): THREE.MeshBasicMaterial {
  return new THREE.MeshBasicMaterial({
    color: new THREE.Color(idHex),
    toneMapped: false,
    fog: false,
    side: doubleSided ? THREE.DoubleSide : THREE.FrontSide,
  });
}

// 7-level per-channel grid (min channel spacing = 42/255 ≈ 16.5%) so ID masks survive
// slight video codec chroma subsampling while maintaining exact uniqueness.
const ID_LEVELS = [0, 42, 85, 128, 170, 212, 255] as const;

// Build all 7*7*7 = 343 lattice points, excluding dark corners (max(r,g,b) < 85, incl. #000000).
// Leaves 335 bright, distinct, high-contrast colors; prime modulus 331 guarantees a
// collision-free bijection covering well over 256 entities.
const ID_PALETTE: readonly string[] = (() => {
  const raw: string[] = [];
  for (let ri = 0; ri < ID_LEVELS.length; ri++) {
    for (let gi = 0; gi < ID_LEVELS.length; gi++) {
      for (let bi = 0; bi < ID_LEVELS.length; bi++) {
        const r = ID_LEVELS[ri];
        const g = ID_LEVELS[gi];
        const b = ID_LEVELS[bi];
        if (Math.max(r, g, b) < 85) continue; // skips #000000 and near-black
        const hex =
          '#' +
          r.toString(16).padStart(2, '0') +
          g.toString(16).padStart(2, '0') +
          b.toString(16).padStart(2, '0');
        raw.push(hex.toUpperCase());
      }
    }
  }
  return raw;
})();

const ID_PRIME_MOD = 331; // largest prime <= ID_PALETTE.length (335)
const ID_STRIDE = 137; // coprime with 331, maximizes perceptual jump between consecutive indices
const ID_OFFSET = 29;

/**
 * Deterministic high-contrast unique RGB `#RRGGBB` hex encoder for instance ID masks.
 * - Guarantees zero collisions for all `index` in `[0, 330]` (covers 256+ entities)
 *   with >= 42/255 channel spacing between every pair.
 * - Never emits `#000000` (reserved strictly for background) or near-black colors.
 */
export function encodeEntityIdColor(index: number): string {
  if (!Number.isInteger(index) || index < 0) {
    throw new RangeError(`Entity index must be a non-negative integer, got ${index}`);
  }
  if (index < ID_PRIME_MOD) {
    const slot = (index * ID_STRIDE + ID_OFFSET) % ID_PRIME_MOD;
    return ID_PALETTE[slot];
  }
  // Extended deterministic fallback for indices >= 331 (never #000000)
  const code = ((index - ID_PRIME_MOD + 1) * 10177) % 0xfffffe;
  const val = code + 1;
  return '#' + val.toString(16).padStart(6, '0').toUpperCase();
}

/** Creates a preview material for stage cuboid props (`solid | wireframe | ghost`). */
export function createPropMaterial(
  displayMode: PropDisplayMode,
  colorHex = '#9CA3AF',
): THREE.Material {
  if (displayMode === 'wireframe') {
    return new THREE.MeshBasicMaterial({
      color: colorHex,
      wireframe: false,
      transparent: true,
      opacity: 0.08,
      depthWrite: false,
    });
  }
  if (displayMode === 'ghost') {
    return createClayMaterial(colorHex, {
      rimStrength: 0.35,
      opacity: 0.34,
      flatShading: true,
    });
  }
  // 'solid': matte light-grey clay box
  return createClayMaterial(colorHex, {
    rimStrength: 0.16,
    opacity: 1.0,
    flatShading: true,
  });
}

/**
 * Disposes a Three.js material while preserving module-shared procedural matcap textures.
 */
export function disposeOwnedMaterial(material: THREE.Material): void {
  const matcapMat = material as THREE.MeshMatcapMaterial;
  if (
    matcapMat.matcap &&
    matcapMat.matcap !== cachedClayMatcap &&
    matcapMat.matcap !== cachedTrueGreyMatcap
  ) {
    matcapMat.matcap.dispose();
  }
  material.dispose();
}
