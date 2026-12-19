import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import type { QuatXYZW, RigProfile, Vec3 } from '../../types/project';
import { VREF22_INDEX, VREF22_JOINTS } from '../../types/project';
import {
  IDENTITY_QUAT,
  applyDeltaConjugation,
  computeCanonicalWorldPositions,
  denormalizeRootScale,
  distributeSpineByProfile,
  distributeSpineDelta,
  extractCanonicalDelta,
  findBoneByStrippedName,
  findCanonicalBoneMapping,
  normalizeRootScale,
  quatAngleBetween,
  quatFromAxisAngle,
  quatMultiply,
  quatNormalize,
  quatRotateVec3,
  splitTwistRoll,
  stripBoneSuffix,
} from '../mannequinMath';
import { DEFAULT_RIG_PROFILES, MannequinInstance } from '../mannequinRig';
import {
  computeInverseDepth,
  computeInverseDepthQuantiles,
  createCameraNormalMaterial,
  createClayMaterial,
  createIdMaskMaterial,
  createInverseDepthMaterial,
  createTrueGreyMaterial,
  disposeOwnedMaterial,
  encodeEntityIdColor,
  updateInverseDepthRange,
} from '../shaders';

const UE5_PROFILE_FIXTURE: RigProfile = {
  name: 'ue5',
  detect_patterns: ['^pelvis(_\\d+)?$', '^spine_01(_\\d+)?$'],
  strip_suffix_regex: '_\\d+$',
  source_up_axis: 'Z',
  default_scale: 1.0,
  joint_map: {
    Hips: ['pelvis', 'Pelvis'],
    Spine1: ['spine_01'],
    Spine2: ['spine_03', 'spine_02'],
    Chest: ['spine_05', 'spine_04'],
    Neck1: ['neck_01'],
    Head: ['head'],
    LeftShoulder: ['clavicle_l'],
    LeftArm: ['upperarm_l'],
    LeftForeArm: ['lowerarm_l'],
    LeftHand: ['hand_l'],
    RightShoulder: ['clavicle_r'],
    RightArm: ['upperarm_r'],
    RightForeArm: ['lowerarm_r'],
    RightHand: ['hand_r'],
    LeftLeg: ['thigh_l'],
    LeftShin: ['calf_l'],
    LeftFoot: ['foot_l'],
    LeftToeBase: ['ball_l'],
    RightLeg: ['thigh_r'],
    RightShin: ['calf_r'],
    RightFoot: ['foot_r'],
    RightToeBase: ['ball_r'],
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
};

function vecDot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function vecLen(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}

function expectVecClose(actual: Vec3, expected: Vec3, eps = 1e-5): void {
  expect(Math.abs(actual[0] - expected[0])).toBeLessThan(eps);
  expect(Math.abs(actual[1] - expected[1])).toBeLessThan(eps);
  expect(Math.abs(actual[2] - expected[2])).toBeLessThan(eps);
}

describe('mannequinMath & shaders', () => {
  it('strips UE5 Sketchfab numeric suffixes (pelvis_78 -> pelvis, spine_01_61 -> spine_01)', () => {
    expect(stripBoneSuffix('pelvis_78', '_\\d+$')).toBe('pelvis');
    expect(stripBoneSuffix('spine_01_61', '_\\d+$')).toBe('spine_01');
    expect(stripBoneSuffix('lowerarm_twist_01_l_4', '_\\d+$')).toBe('lowerarm_twist_01_l');
    expect(stripBoneSuffix('head_0', '_\\d+$')).toBe('head');
    expect(stripBoneSuffix('pelvis_78', null)).toBe('pelvis_78');
    expect(stripBoneSuffix('mixamorig:Hips', '_\\d+$')).toBe('mixamorig:Hips');

    const ue5Bones = [
      'pelvis_78',
      'spine_01_61',
      'spine_02_60',
      'spine_03_59',
      'spine_04_58',
      'spine_05_57',
      'neck_01_2',
      'head_0',
      'clavicle_l_29',
      'upperarm_l_28',
      'lowerarm_l_25',
      'hand_l_24',
      'clavicle_r_56',
      'upperarm_r_55',
      'lowerarm_r_52',
      'hand_r_51',
      'thigh_l_77',
      'calf_l_75',
      'foot_l_73',
      'ball_l_72',
      'thigh_r_69',
      'calf_r_66',
      'foot_r_63',
      'ball_r_62',
      'lowerarm_twist_01_l_4',
    ];
    const mapping = findCanonicalBoneMapping(ue5Bones, UE5_PROFILE_FIXTURE);
    expect(mapping.size).toBe(VREF22_JOINTS.length);
    expect(mapping.get('Hips')).toBe('pelvis_78');
    expect(mapping.get('Spine1')).toBe('spine_01_61');
    expect(mapping.get('Spine2')).toBe('spine_03_59');
    expect(mapping.get('Chest')).toBe('spine_05_57');
    expect(mapping.get('Head')).toBe('head_0');
    expect(findBoneByStrippedName(ue5Bones, 'lowerarm_twist_01_l', '_\\d+$')).toBe(
      'lowerarm_twist_01_l_4',
    );
  });

  it('distributes canonical 3-spine delta across UE5 5-spine joints preserving total composed rotation within 1e-4', () => {
    const spine1 = quatFromAxisAngle([1, 0.2, -0.1], 0.35);
    const spine2 = quatFromAxisAngle([0.1, 1, 0.15], -0.48);
    const chest = quatFromAxisAngle([-0.2, 0.3, 1], 0.42);
    const expectedTotal = quatMultiply(quatMultiply(spine1, spine2), chest);

    // Default UE5 5-spine split: [0.5, 0.5] for spine1, [1.0] for spine2, [0.5, 0.5] for chest
    const fiveDefault = distributeSpineDelta(spine1, spine2, chest);
    expect(fiveDefault).toHaveLength(5);

    let composedDefault: QuatXYZW = IDENTITY_QUAT;
    for (const q of fiveDefault) {
      composedDefault = quatMultiply(composedDefault, q);
    }
    expect(quatAngleBetween(composedDefault, expectedTotal)).toBeLessThan(1e-4);
    expect(quatAngleBetween(quatMultiply(fiveDefault[0], fiveDefault[1]), spine1)).toBeLessThan(1e-5);
    expect(quatAngleBetween(fiveDefault[2], spine2)).toBeLessThan(1e-5);
    expect(quatAngleBetween(quatMultiply(fiveDefault[3], fiveDefault[4]), chest)).toBeLessThan(1e-5);

    // Custom 5-bone weights
    const customWeights = [0.1, 0.15, 0.25, 0.3, 0.2];
    const fiveCustom = distributeSpineDelta(spine1, spine2, chest, customWeights);
    expect(fiveCustom).toHaveLength(5);
    let composedCustom: QuatXYZW = IDENTITY_QUAT;
    for (const q of fiveCustom) {
      composedCustom = quatMultiply(composedCustom, q);
    }
    expect(quatAngleBetween(composedCustom, expectedTotal)).toBeLessThan(1e-4);

    // Profile-driven map output
    const byName = distributeSpineByProfile(spine1, spine2, chest, UE5_PROFILE_FIXTURE.spine_split);
    const composedMap = ['spine_01', 'spine_02', 'spine_03', 'spine_04', 'spine_05'].reduce<QuatXYZW>(
      (acc, name) => quatMultiply(acc, byName.get(name) ?? IDENTITY_QUAT),
      IDENTITY_QUAT,
    );
    expect(quatAngleBetween(composedMap, expectedTotal)).toBeLessThan(1e-4);
  });

  it('splits forearm roll 50% into twist bone without altering swing axis', () => {
    const forearmAxis: Vec3 = [1, 0, 0];
    const swingAxis: Vec3 = [0, 0.6, 0.8]; // orthogonal to forearmAxis
    const swingAngle = 0.72;
    const rollAngle = 1.1;

    const pureSwing = quatFromAxisAngle(swingAxis, swingAngle);
    const pureTwist = quatFromAxisAngle(forearmAxis, rollAngle);
    const combined = quatMultiply(pureSwing, pureTwist);

    const { main, twist } = splitTwistRoll(combined, forearmAxis, 0.5);

    // Recomposition reproduces the exact input rotation
    const recomposed = quatMultiply(main, twist);
    expect(quatAngleBetween(recomposed, combined)).toBeLessThan(1e-5);

    // Twist carries exactly 50% of roll strictly around forearmAxis
    const expectedHalfTwist = quatFromAxisAngle(forearmAxis, rollAngle * 0.5);
    expect(quatAngleBetween(twist, expectedHalfTwist)).toBeLessThan(1e-5);

    // Swing axis & bone tip direction remain unaltered by twist splitting
    const tipOrig = quatRotateVec3(combined, forearmAxis);
    const tipMain = quatRotateVec3(main, forearmAxis);
    expectVecClose(tipMain, tipOrig, 1e-5);

    // Twist part of `twist` is parallel to forearmAxis
    const twistImag: Vec3 = [twist[0], twist[1], twist[2]];
    const imagLen = vecLen(twistImag);
    expect(imagLen).toBeGreaterThan(0.1);
    expect(Math.abs(vecDot(twistImag, forearmAxis) / imagLen)).toBeCloseTo(1.0, 5);

    // Negative roll & non-unit axis input
    const negCombined = quatMultiply(
      quatFromAxisAngle([0, 0, 1], -0.5),
      quatFromAxisAngle([0, 1, 0], -0.9),
    );
    const splitNeg = splitTwistRoll(negCombined, [0, 3, 0], 0.5);
    expect(quatAngleBetween(quatMultiply(splitNeg.main, splitNeg.twist), negCombined)).toBeLessThan(1e-5);
    expect(quatAngleBetween(splitNeg.twist, quatFromAxisAngle([0, 1, 0], -0.45))).toBeLessThan(1e-5);
  });

  it('encodes distinct unlit ID mask RGB colors per entity index with zero collisions up to 256 entities and never #000000', () => {
    const seen64 = new Set<string>();
    for (let i = 0; i < 64; i++) {
      const hex = encodeEntityIdColor(i);
      expect(hex).toMatch(/^#[0-9A-F]{6}$/);
      expect(hex).not.toBe('#000000');
      seen64.add(hex);
    }
    expect(seen64.size).toBe(64);

    const seen256 = new Set<string>();
    for (let i = 0; i < 256; i++) {
      const hex = encodeEntityIdColor(i);
      expect(hex).toMatch(/^#[0-9A-F]{6}$/);
      expect(hex).not.toBe('#000000');
      seen256.add(hex);
    }
    expect(seen256.size).toBe(256);

    // Deterministic across repeated calls
    expect(encodeEntityIdColor(0)).toBe(encodeEntityIdColor(0));
    expect(encodeEntityIdColor(42)).toBe(encodeEntityIdColor(42));
  });

  it('normalizes Xbot cm scale (0.01) accurately in both directions (round-trip)', () => {
    const worldMeters: Vec3 = [1.25, 0.999, -2.4];
    const xbotLocal = normalizeRootScale(worldMeters, 0.01);
    expectVecClose(xbotLocal, [125, 99.9, -240], 1e-4);

    const roundTrip = denormalizeRootScale(xbotLocal, 0.01);
    expectVecClose(roundTrip, worldMeters, 1e-6);

    // Unit scale (1.0) is identity
    const unitLocal = normalizeRootScale(worldMeters, 1.0);
    expectVecClose(unitLocal, worldMeters, 1e-6);

    // Rejects degenerate zero/NaN scale
    expect(() => normalizeRootScale(worldMeters, 0)).toThrow();
    expect(() => normalizeRootScale(worldMeters, Number.NaN)).toThrow();
  });

  it('applies delta conjugation cleanly with identity and rotated parent basis', () => {
    const restLocal = quatFromAxisAngle([1, 0, 0], 0.3);
    const deltaCanon = quatFromAxisAngle([0, 0, 1], 0.8);

    // Identity basis => deltaCanon * restLocal
    const resIdentity = applyDeltaConjugation(restLocal, deltaCanon);
    const expectedIdentity = quatNormalize(quatMultiply(deltaCanon, restLocal));
    expect(quatAngleBetween(resIdentity, expectedIdentity)).toBeLessThan(1e-6);

    // Rotated basis (like UE5 pelvis_78 ~90deg yaw around Y):
    // Verify kinematic chain invariant: basis * applyDeltaConjugation(restLocal, deltaCanon, basis) === deltaCanon * (basis * restLocal)
    const basis = quatFromAxisAngle([0, 1, 0], Math.PI / 2);
    const resRotated = applyDeltaConjugation(restLocal, deltaCanon, basis);
    const worldViaLocal = quatMultiply(basis, resRotated);
    const worldDirect = quatMultiply(deltaCanon, quatMultiply(basis, restLocal));
    expect(quatAngleBetween(worldViaLocal, worldDirect)).toBeLessThan(1e-6);

    // Arbitrary 3D rotated basis
    const arbitraryBasis = quatFromAxisAngle([0.3, -0.7, 0.65], 1.37);
    const resArb = applyDeltaConjugation(restLocal, deltaCanon, arbitraryBasis);
    const wArbLocal = quatMultiply(arbitraryBasis, resArb);
    const wArbDirect = quatMultiply(deltaCanon, quatMultiply(arbitraryBasis, restLocal));
    expect(quatAngleBetween(wArbLocal, wArbDirect)).toBeLessThan(1e-6);
  });

  it('computes normalized inverse depth 1/z and quantile stats accurately', () => {
    const near = 0.5;
    const far = 20.0;
    expect(computeInverseDepth(near, near, far)).toBeCloseTo(1.0, 6);
    expect(computeInverseDepth(far, near, far)).toBeCloseTo(0.0, 6);
    expect(computeInverseDepth(0.1, near, far)).toBe(1.0);
    expect(computeInverseDepth(100.0, near, far)).toBe(0.0);

    // Inverse depth gives much more resolution to foreground than linear depth
    const mid = computeInverseDepth(1.0, near, far);
    expect(mid).toBeGreaterThan(0.45);
    expect(mid).toBeCloseTo((1 / 1 - 1 / far) / (1 / near - 1 / far), 6);

    const samples = new Float32Array([0, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]);
    const stats = computeInverseDepthQuantiles(samples, near, far);
    expect(stats.near).toBe(near);
    expect(stats.far).toBe(far);
    expect(stats.sampleCount).toBe(10); // excludes 0 background
    expect(stats.min).toBeCloseTo(0.1, 5);
    expect(stats.max).toBeCloseTo(1.0, 5);
    expect(stats.p01).toBeGreaterThanOrEqual(0.1);
    expect(stats.p99).toBeLessThanOrEqual(1.0);
    expect(stats.p99).toBeGreaterThan(stats.p01);
  });

  it('matches clean unsuffixed UE5 bone names without over-stripping spine_01 -> spine', () => {
    const cleanUe5Bones = [
      'pelvis',
      'spine_01',
      'spine_02',
      'spine_03',
      'spine_04',
      'spine_05',
      'neck_01',
      'head',
      'clavicle_l',
      'upperarm_l',
      'lowerarm_l',
      'hand_l',
      'clavicle_r',
      'upperarm_r',
      'lowerarm_r',
      'hand_r',
      'thigh_l',
      'calf_l',
      'foot_l',
      'ball_l',
      'thigh_r',
      'calf_r',
      'foot_r',
      'ball_r',
    ];
    const mapping = findCanonicalBoneMapping(cleanUe5Bones, UE5_PROFILE_FIXTURE);
    expect(mapping.size).toBe(VREF22_JOINTS.length);
    expect(mapping.get('Spine1')).toBe('spine_01');
    expect(mapping.get('Spine2')).toBe('spine_03');
    expect(mapping.get('Chest')).toBe('spine_05');
    expect(findBoneByStrippedName(cleanUe5Bones, 'spine_02', '_\\d+$')).toBe('spine_02');
  });

  it('inverts delta conjugation cleanly via extractCanonicalDelta', () => {
    const restLocal = quatFromAxisAngle([0.2, 0.9, -0.3], 0.61);
    const deltaCanon = quatFromAxisAngle([-0.5, 0.4, 0.76], 0.94);
    const basis = quatFromAxisAngle([0, 1, 0], Math.PI / 2);
    const applied = applyDeltaConjugation(restLocal, deltaCanon, basis);
    const recovered = extractCanonicalDelta(applied, restLocal, basis);
    expect(quatAngleBetween(recovered, deltaCanon)).toBeLessThan(1e-6);
  });

  it('instantiates procedural fallback, Xbot 0.01 scale, and soma-robot flat rigid rigs without WebGL', () => {
    // 1. Procedural fallback + pass switching + visor toggle
    const inst = new MannequinInstance({
      actorId: 'a1',
      mannequinId: 'kimodo-soma77',
      color: '#D94E4E',
      heightM: 1.760515,
      idColor: encodeEntityIdColor(0),
    });
    expect(inst.isFallback).toBe(true);
    expect(inst.getJointObject('Head')).not.toBeNull();

    const deltas = new Float32Array(VREF22_JOINTS.length * 4);
    for (let i = 0; i < VREF22_JOINTS.length; i++) deltas[i * 4 + 3] = 1;
    const headYaw = quatFromAxisAngle([0, 1, 0], 0.5);
    deltas.set(headYaw, VREF22_INDEX.Head * 4);

    inst.applyFrame([1.5, 1.0, -0.8], deltas);
    const hipsPos = inst.getRootWorldPosition();
    expectVecClose([hipsPos.x, hipsPos.y, hipsPos.z], [1.5, 1.0, -0.8], 1e-4);

    inst.setVisorVisible(false);
    inst.setVisorVisible(true);
    inst.setLimbLuminance(false);
    inst.setLimbLuminance(true, 0.06);
    for (const mode of ['color_clay', 'true_grey', 'depth', 'normal', 'id_mask'] as const) {
      inst.setPassMode(mode, encodeEntityIdColor(1), 0.3, 18.0);
    }

    // 2. Synthetic soma-robot flat 22 rigid nodes driven directly by worldJointPos
    const flatScene = new THREE.Group();
    const box = new THREE.BoxGeometry(0.1, 0.1, 0.1);
    for (const j of VREF22_JOINTS) {
      const m = new THREE.Mesh(box);
      m.name = j;
      flatScene.add(m);
    }
    inst.attachLoadedScene(flatScene, DEFAULT_RIG_PROFILES);
    expect(inst.isRigidFlat).toBe(true);
    expect(inst.isFallback).toBe(false);

    const worldPos = new Float32Array(VREF22_JOINTS.length * 3);
    worldPos.set([2.2, 1.62, -1.1], VREF22_INDEX.Head * 3);
    inst.applyFrame([2.2, 1.0, -1.1], deltas, worldPos);
    const flatHead = inst.getJointWorldPosition('Head');
    expect(flatHead).not.toBeNull();
    expectVecClose([flatHead!.x, flatHead!.y, flatHead!.z], [2.2, 1.62, -1.1], 1e-4);

    // 3. Synthetic Xbot cm Armature (scale = 0.01) converts meter rootPos -> cm local Hips
    const xbotScene = new THREE.Group();
    const armature = new THREE.Group();
    armature.name = 'Armature';
    armature.scale.set(0.01, 0.01, 0.01);
    const hips = new THREE.Bone();
    hips.name = 'mixamorig:Hips';
    hips.position.set(0, 100, 0);
    const head = new THREE.Bone();
    head.name = 'mixamorig:Head';
    head.position.set(0, 60, 0);
    const leftUpLeg = new THREE.Bone();
    leftUpLeg.name = 'mixamorig:LeftUpLeg';
    const rightUpLeg = new THREE.Bone();
    rightUpLeg.name = 'mixamorig:RightUpLeg';
    const spine2 = new THREE.Bone();
    spine2.name = 'mixamorig:Spine2';
    hips.add(spine2, leftUpLeg, rightUpLeg);
    spine2.add(head);
    armature.add(hips);
    const dummyGeom = new THREE.BoxGeometry(40, 176.0515, 25);
    dummyGeom.translate(0, 88.02575, 0);
    const vCount = dummyGeom.getAttribute('position').count;
    const skinIdx = new Uint16Array(vCount * 4);
    const skinWgt = new Float32Array(vCount * 4);
    for (let v = 0; v < vCount; v++) {
      // Assign half to leftUpLeg (bone 3), half to rightUpLeg (bone 4) to test ±6% vertex luminance
      skinIdx[v * 4] = v % 2 === 0 ? 3 : 4;
      skinWgt[v * 4] = 1;
    }
    dummyGeom.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(skinIdx, 4));
    dummyGeom.setAttribute('skinWeight', new THREE.Float32BufferAttribute(skinWgt, 4));
    const skinMesh = new THREE.SkinnedMesh(dummyGeom);
    skinMesh.bind(new THREE.Skeleton([hips, spine2, head, leftUpLeg, rightUpLeg]));
    armature.add(skinMesh);
    xbotScene.add(armature);

    inst.attachLoadedScene(xbotScene, DEFAULT_RIG_PROFILES);
    expect(inst.isRigidFlat).toBe(false);
    expect(inst.profile?.name).toBe('mixamo');
    // Verify per-vertex ±6% L/R limb luminance color attribute populated
    const colorAttr = skinMesh.geometry.getAttribute('color');
    expect(colorAttr).toBeDefined();
    expect(colorAttr.getX(0)).toBeGreaterThan(colorAttr.getX(1));
    inst.applyFrame([1.2, 1.0, -0.5], deltas);
    expectVecClose([hips.position.x, hips.position.y, hips.position.z], [120, 100, -50], 0.2);

    // 4. Synthetic UE5 5-spine + forearm twist bone rig check
    const ue5Scene = new THREE.Group();
    const pelvis = new THREE.Bone();
    pelvis.name = 'pelvis_78';
    pelvis.position.set(0, 0.96, 0);
    pelvis.quaternion.setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.PI / 2);
    const s1 = new THREE.Bone();
    s1.name = 'spine_01_61';
    const s2 = new THREE.Bone();
    s2.name = 'spine_02_60';
    const s3 = new THREE.Bone();
    s3.name = 'spine_03_59';
    const s4 = new THREE.Bone();
    s4.name = 'spine_04_58';
    const s5 = new THREE.Bone();
    s5.name = 'spine_05_57';
    const clavL = new THREE.Bone();
    clavL.name = 'clavicle_l_29';
    const uArmL = new THREE.Bone();
    uArmL.name = 'upperarm_l_28';
    const lArmL = new THREE.Bone();
    lArmL.name = 'lowerarm_l_25';
    lArmL.position.set(0, 0, -0.28); // maps to canonical +X under pelvis +90deg yaw
    const lTwistL = new THREE.Bone();
    lTwistL.name = 'lowerarm_twist_01_l_4';
    const handL = new THREE.Bone();
    handL.name = 'hand_l_24';
    handL.position.set(0, 0, -0.27);
    const thighL = new THREE.Bone();
    thighL.name = 'thigh_l_77';
    const calfL = new THREE.Bone();
    calfL.name = 'calf_l_75';
    const headU = new THREE.Bone();
    headU.name = 'head_0';
    pelvis.add(s1, thighL);
    thighL.add(calfL);
    s1.add(s2);
    s2.add(s3);
    s3.add(s4);
    s4.add(s5);
    s5.add(clavL, headU);
    clavL.add(uArmL);
    uArmL.add(lArmL);
    lArmL.add(lTwistL, handL);
    ue5Scene.add(pelvis);

    const ue5Geom = new THREE.BoxGeometry(0.4, 1.760515, 0.25);
    ue5Geom.translate(0, 0.8802575, 0);
    const ue5Skin = new THREE.SkinnedMesh(ue5Geom);
    ue5Skin.bind(
      new THREE.Skeleton([
        pelvis,
        s1,
        s2,
        s3,
        s4,
        s5,
        clavL,
        uArmL,
        lArmL,
        lTwistL,
        handL,
        thighL,
        calfL,
        headU,
      ]),
    );
    ue5Scene.add(ue5Skin);

    inst.attachLoadedScene(ue5Scene, DEFAULT_RIG_PROFILES);
    expect(inst.profile?.name).toBe('ue5');
    const ue5Deltas = new Float32Array(VREF22_JOINTS.length * 4);
    for (let i = 0; i < VREF22_JOINTS.length; i++) ue5Deltas[i * 4 + 3] = 1;
    // Apply 60deg forearm roll around canonical +X on LeftForeArm
    const roll60 = quatFromAxisAngle([1, 0, 0], Math.PI / 3);
    ue5Deltas.set(roll60, VREF22_INDEX.LeftForeArm * 4);
    inst.applyFrame([0, 0.96, 0], ue5Deltas);
    ue5Scene.updateMatrixWorld(true);
    // Twist bone received half the roll (30deg) and hand_l preserved full 60deg world rotation
    const twistAngle = quatAngleBetween(
      [lTwistL.quaternion.x, lTwistL.quaternion.y, lTwistL.quaternion.z, lTwistL.quaternion.w],
      IDENTITY_QUAT,
    );
    expect(twistAngle).toBeCloseTo(Math.PI / 6, 3);
    const handWorld = new THREE.Quaternion();
    handL.getWorldQuaternion(handWorld);
    const expectedHandWorld = quatMultiply(
      roll60,
      quatFromAxisAngle([0, 1, 0], Math.PI / 2),
    );
    expect(
      quatAngleBetween(
        [handWorld.x, handWorld.y, handWorld.z, handWorld.w],
        expectedHandWorld,
      ),
    ).toBeLessThan(1e-3);
    ue5Geom.dispose();

    // 4. Shader factory smoke check & disposal
    const mats = [
      createClayMaterial('#3B82C4', { limbLuminanceDelta: 0.06, rimStrength: 0.3 }),
      createTrueGreyMaterial(),
      createTrueGreyMaterial({ flat: true }),
      createInverseDepthMaterial(0.5, 25),
      createCameraNormalMaterial(),
      createIdMaskMaterial(encodeEntityIdColor(5)),
    ];
    updateInverseDepthRange(mats[3], 0.2, 40);
    for (const m of mats) disposeOwnedMaterial(m);

    box.dispose();
    dummyGeom.dispose();
    inst.dispose();
  });

  it('calibrates A-pose kimodo-soma77 skinned rig to canonical T-pose so hands never double-rotate or cross behind back', () => {
    // Reproduces the exact A-pose node rotations stored in assets/mannequins/kimodo-soma77.glb
    // (derived from NVIDIA SOMA skin_standard.npz bind_rig_transform).
    const somaScene = new THREE.Group();
    const makeBone = (name: string, pos: Vec3, rot: QuatXYZW): THREE.Bone => {
      const b = new THREE.Bone();
      b.name = name;
      b.position.set(pos[0], pos[1], pos[2]);
      b.quaternion.set(rot[0], rot[1], rot[2], rot[3]);
      return b;
    };

    const hips = makeBone('Hips', [0, 0.999, -0.051], [0.011, 0, 0.001, 0.9999]);
    const spine1 = makeBone('Spine1', [-0.000137, 0.050038, -0.000537], [0.003, 0, -0.001, 1]);
    const spine2 = makeBone('Spine2', [0, 0.071253, -0.000298], [-0.04, -0.001, -0.004, 0.999]);
    const chest = makeBone('Chest', [0, 0.075501, -0.00816], [0.031, -0.018, 0, 0.999]);
    const neck1 = makeBone('Neck1', [-0.001817, 0.263113, -0.005533], [0.025, 0.023, 0.006, 0.999]);
    const neck2 = makeBone('Neck2', [0, 0.077, 0.022], [-0.031, 0.002, -0.006, 0.9995]);
    const head = makeBone('Head', [0, 0.061383, 0.020563], [0.002, -0.005, 0.001, 1]);
    const headEnd = makeBone('HeadEnd', [0, 0.16, 0], [0, 0, 0, 1]);

    const lShoulder = makeBone('LeftShoulder', [0.016217, 0.232372, 0.051134], [-0.014, 0.027, -0.082, 0.996]);
    const lArm = makeBone('LeftArm', [0.149198, 0, -0.055023], [-0.202, 0.054, -0.351, 0.913]);
    const lForeArm = makeBone('LeftForeArm', [0.287393, 0, -0.000026], [0, -0.218, 0, 0.976]);
    const lHand = makeBone('LeftHand', [0.27094, 0, 0.000026], [0.154, -0.057, -0.071, 0.984]);
    const lThumb1 = makeBone('LeftHandThumb1', [0.023, -0.014, 0.032], [-0.042, 0.028, -0.005, 0.999]);
    const lIndex1 = makeBone('LeftHandIndex1', [0.032, -0.005, 0.023], [-0.022, 0.022, -0.016, 0.999]);

    const rShoulder = makeBone('RightShoulder', [-0.013801, 0.231803, 0.052142], [-0.007, 0.013, 0.085, 0.996]);
    const rArm = makeBone('RightArm', [-0.150372, 0, -0.055456], [-0.209, -0.057, 0.354, 0.910]);
    const rForeArm = makeBone('RightForeArm', [-0.287366, 0, -0.000026], [0, 0.220, 0, 0.975]);
    const rHand = makeBone('RightHand', [-0.271336, 0, 0.000026], [0.157, 0.053, 0.071, 0.984]);

    const lLeg = makeBone('LeftLeg', [0.100432, -0.084345, 0.025957], [-0.048, 0.009, 0.033, 0.998]);
    const lShin = makeBone('LeftShin', [0, -0.432218, -0.008029], [0.11, 0, 0, 0.994]);
    const lFoot = makeBone('LeftFoot', [0, -0.421551, -0.034815], [-0.066, 0.089, -0.05, 0.993]);
    const lToe = makeBone('LeftToeBase', [0, -0.050595, 0.132315], [-0.005, -0.017, 0.014, 1]);

    const rLeg = makeBone('RightLeg', [-0.100473, -0.082953, 0.026203], [-0.047, -0.011, -0.037, 0.998]);
    const rShin = makeBone('RightShin', [0, -0.433622, -0.008056], [0.11, 0, 0, 0.994]);
    const rFoot = makeBone('RightFoot', [0, -0.421174, -0.034784], [-0.067, -0.084, 0.051, 0.993]);
    const rToe = makeBone('RightToeBase', [0, -0.050796, 0.132842], [-0.004, 0.009, -0.012, 1]);

    hips.add(spine1, lLeg, rLeg);
    spine1.add(spine2);
    spine2.add(chest);
    chest.add(neck1, lShoulder, rShoulder);
    neck1.add(neck2);
    neck2.add(head);
    head.add(headEnd);
    lShoulder.add(lArm);
    lArm.add(lForeArm);
    lForeArm.add(lHand);
    lHand.add(lThumb1, lIndex1);
    rShoulder.add(rArm);
    rArm.add(rForeArm);
    rForeArm.add(rHand);
    lLeg.add(lShin);
    lShin.add(lFoot);
    lFoot.add(lToe);
    rLeg.add(rShin);
    rShin.add(rFoot);
    rFoot.add(rToe);
    somaScene.add(hips);

    const geom = new THREE.BoxGeometry(0.4, 1.760515, 0.25);
    geom.translate(0, 0.8802575, 0);
    const skin = new THREE.SkinnedMesh(geom);
    skin.bind(
      new THREE.Skeleton([
        hips, spine1, spine2, chest, neck1, neck2, head, headEnd,
        lShoulder, lArm, lForeArm, lHand, lThumb1, lIndex1,
        rShoulder, rArm, rForeArm, rHand,
        lLeg, lShin, lFoot, lToe,
        rLeg, rShin, rFoot, rToe,
      ]),
    );
    somaScene.add(skin);

    const inst = new MannequinInstance({
      actorId: 'soma_a_pose_test',
      mannequinId: 'kimodo-soma77',
      color: '#D94E4E',
      heightM: 1.760515,
      idColor: encodeEntityIdColor(2),
    });
    inst.attachLoadedScene(somaScene, DEFAULT_RIG_PROFILES);
    expect(inst.profile?.name).toBe('soma77');

    // 1. Identity canonical deltas must produce exact canonical T-pose (matches vref22 FK < 1mm)
    const idDeltas = new Float32Array(VREF22_JOINTS.length * 4);
    for (let i = 0; i < VREF22_JOINTS.length; i++) idDeltas[i * 4 + 3] = 1;
    inst.applyFrame([0, 1.0, 0], idDeltas);
    somaScene.updateMatrixWorld(true);
    const expectedTpose = computeCanonicalWorldPositions([0, 1.0, 0], idDeltas, 1.0);
    const tLeftHand = inst.getJointWorldPosition('LeftHand')!;
    const tRightHand = inst.getJointWorldPosition('RightHand')!;
    expectVecClose([tLeftHand.x, tLeftHand.y, tLeftHand.z], expectedTpose.positions[VREF22_INDEX.LeftHand], 0.002);
    expectVecClose([tRightHand.x, tRightHand.y, tRightHand.z], expectedTpose.positions[VREF22_INDEX.RightHand], 0.002);

    // 2. Real sitting/guard arm pose from soma77_v1 sitting_idle_03: hands must stay forward on their own sides
    const poseDeltas = new Float32Array(idDeltas);
    poseDeltas.set(quatNormalize([0.020, -0.116, -0.033, 0.993]), VREF22_INDEX.LeftShoulder * 4);
    poseDeltas.set(quatNormalize([0.123, -0.190, -0.480, 0.847]), VREF22_INDEX.LeftArm * 4);
    poseDeltas.set(quatNormalize([0.0, -0.482, 0.0, 0.876]), VREF22_INDEX.LeftForeArm * 4);
    poseDeltas.set(quatNormalize([0.244, -0.067, 0.366, 0.896]), VREF22_INDEX.LeftHand * 4);
    poseDeltas.set(quatNormalize([0.023, -0.039, 0.073, 0.996]), VREF22_INDEX.RightShoulder * 4);
    poseDeltas.set(quatNormalize([0.139, 0.291, 0.497, 0.806]), VREF22_INDEX.RightArm * 4);
    poseDeltas.set(quatNormalize([0.0, 0.451, 0.0, 0.892]), VREF22_INDEX.RightForeArm * 4);
    poseDeltas.set(quatNormalize([0.339, 0.156, -0.271, 0.887]), VREF22_INDEX.RightHand * 4);

    inst.applyFrame([0, 1.0, 0], poseDeltas);
    somaScene.updateMatrixWorld(true);

    const expectedFk = computeCanonicalWorldPositions([0, 1.0, 0], poseDeltas, 1.0);
    const lh = inst.getJointWorldPosition('LeftHand')!;
    const rh = inst.getJointWorldPosition('RightHand')!;
    const le = inst.getJointWorldPosition('LeftForeArm')!;
    const re = inst.getJointWorldPosition('RightForeArm')!;

    expectVecClose([lh.x, lh.y, lh.z], expectedFk.positions[VREF22_INDEX.LeftHand], 0.005);
    expectVecClose([rh.x, rh.y, rh.z], expectedFk.positions[VREF22_INDEX.RightHand], 0.005);
    // Left hand stays on +X (actor left) and forward (+Z); right hand stays on -X (actor right) and forward (+Z)
    expect(lh.x).toBeGreaterThan(0.15);
    expect(lh.z).toBeGreaterThan(0.25);
    expect(rh.x).toBeLessThan(-0.12);
    expect(rh.z).toBeGreaterThan(0.22);
    expect(le.z).toBeGreaterThan(0.05);
    expect(re.z).toBeGreaterThan(0.03);

    // 3. Gizmo round-trip (`worldQuatToCanonicalDelta`) recovers exact applied LeftArm delta
    const lArmWorldQ = new THREE.Quaternion();
    lArm.getWorldQuaternion(lArmWorldQ);
    const recovered = inst.worldQuatToCanonicalDelta('LeftArm', lArmWorldQ);
    expect(
      quatAngleBetween(recovered, quatNormalize([0.123, -0.190, -0.480, 0.847])),
    ).toBeLessThan(1e-3);

    geom.dispose();
    inst.dispose();
  });

  it('calibrates A-pose UE5 skinned rig limbs to canonical T-pose so hands match vref22 FK', () => {
    const ue5Scene = new THREE.Group();
    const makeBone = (name: string, pos: Vec3, rot: QuatXYZW): THREE.Bone => {
      const b = new THREE.Bone();
      b.name = name;
      b.position.set(pos[0], pos[1], pos[2]);
      b.quaternion.set(rot[0], rot[1], rot[2], rot[3]);
      return b;
    };

    // Exact hierarchy & A-pose bind rotations from assets/mannequins/ue5-manny.glb
    const pelvis = makeBone('pelvis_78', [0, 0.959, 0.023], [-0.022, 0.707, -0.022, 0.706]);
    const s1 = makeBone('spine_01_61', [0, 0.037, 0], [0, -0.001, 0.126, 0.992]);
    const s2 = makeBone('spine_02_60', [0, 0.068, 0], [0, 0, -0.03, 1]);
    const s3 = makeBone('spine_03_59', [0, 0.072, 0], [0, 0, -0.095, 0.995]);
    const s4 = makeBone('spine_04_58', [0, 0.085, 0], [0, 0, -0.051, 0.999]);
    const s5 = makeBone('spine_05_57', [0, 0.194, 0], [0, 0, -0.006, 1]);
    const clavL = makeBone('clavicle_l_29', [0.013, 0.055, 0.014], [0.755, 0.083, 0.041, 0.65]);
    const uArmL = makeBone('upperarm_l_28', [0, 0.178, 0], [0.392, -0.02, 0.02, 0.92]);
    const lArmL = makeBone('lowerarm_l_25', [0, 0.278, 0], [0, 0, 0.334, 0.943]);
    const handL = makeBone('hand_l_24', [0, 0.273, 0], [0.035, -0.555, 0.026, 0.831]);
    const clavR = makeBone('clavicle_r_56', [0.013, 0.055, -0.014], [-0.041, 0.65, -0.755, 0.083]);
    const uArmR = makeBone('upperarm_r_55', [0, 0.178, 0], [0.392, 0.02, -0.02, 0.92]);
    const lArmR = makeBone('lowerarm_r_52', [0, 0.278, 0], [0, 0, -0.334, 0.943]);
    const handR = makeBone('hand_r_51', [0, 0.273, 0], [0.035, 0.555, -0.026, 0.831]);
    const head = makeBone('head_0', [0, 0.18, 0], [0, 0, 0, 1]);

    pelvis.add(s1);
    s1.add(s2);
    s2.add(s3);
    s3.add(s4);
    s4.add(s5);
    s5.add(clavL, clavR, head);
    clavL.add(uArmL);
    uArmL.add(lArmL);
    lArmL.add(handL);
    clavR.add(uArmR);
    uArmR.add(lArmR);
    lArmR.add(handR);
    ue5Scene.add(pelvis);

    const geom = new THREE.BoxGeometry(0.4, 1.760515, 0.25);
    geom.translate(0, 0.8802575, 0);
    const skin = new THREE.SkinnedMesh(geom);
    skin.bind(
      new THREE.Skeleton([
        pelvis, s1, s2, s3, s4, s5, clavL, uArmL, lArmL, handL, clavR, uArmR, lArmR, handR, head,
      ]),
    );
    ue5Scene.add(skin);

    const inst = new MannequinInstance({
      actorId: 'ue5_a_pose_test',
      mannequinId: 'ue5-manny',
      color: '#3B82C4',
      heightM: 1.760515,
      idColor: encodeEntityIdColor(3),
    });
    inst.attachLoadedScene(ue5Scene, DEFAULT_RIG_PROFILES);
    expect(inst.profile?.name).toBe('ue5');

    const poseDeltas = new Float32Array(VREF22_JOINTS.length * 4);
    for (let i = 0; i < VREF22_JOINTS.length; i++) poseDeltas[i * 4 + 3] = 1;
    poseDeltas.set(quatNormalize([0.123, -0.190, -0.480, 0.847]), VREF22_INDEX.LeftArm * 4);
    poseDeltas.set(quatNormalize([0.0, -0.482, 0.0, 0.876]), VREF22_INDEX.LeftForeArm * 4);
    poseDeltas.set(quatNormalize([0.139, 0.291, 0.497, 0.806]), VREF22_INDEX.RightArm * 4);
    poseDeltas.set(quatNormalize([0.0, 0.451, 0.0, 0.892]), VREF22_INDEX.RightForeArm * 4);

    inst.applyFrame([0, 1.0, 0], poseDeltas);
    ue5Scene.updateMatrixWorld(true);

    const lh = inst.getJointWorldPosition('LeftHand')!;
    const rh = inst.getJointWorldPosition('RightHand')!;
    expect(lh.x).toBeGreaterThan(0.12);
    expect(lh.z).toBeGreaterThan(0.18);
    expect(rh.x).toBeLessThan(-0.10);
    expect(rh.z).toBeGreaterThan(0.15);

    geom.dispose();
    inst.dispose();
  });
});
