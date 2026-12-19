import * as THREE from 'three';

export type PropPrototypeKey =
  | 'box'
  | 'sword'
  | 'blade'
  | 'staff'
  | 'pistol'
  | 'pan'
  | 'car'
  | 'table'
  | 'stool'
  | 'pillar'
  | 'ring'
  | 'bag';

interface UnitPart {
  geom: THREE.BufferGeometry;
  pos?: [number, number, number];
  rot?: [number, number, number];
  scale?: [number, number, number];
}

function mergeNormalizedParts(parts: UnitPart[]): THREE.BufferGeometry {
  const transformed: THREE.BufferGeometry[] = [];
  let totalVerts = 0;

  for (const part of parts) {
    const g = part.geom.index ? part.geom.toNonIndexed() : part.geom.clone();
    const m = new THREE.Matrix4();
    const q = new THREE.Quaternion().setFromEuler(
      new THREE.Euler(part.rot?.[0] ?? 0, part.rot?.[1] ?? 0, part.rot?.[2] ?? 0),
    );
    const p = new THREE.Vector3(part.pos?.[0] ?? 0, part.pos?.[1] ?? 0, part.pos?.[2] ?? 0);
    const s = new THREE.Vector3(part.scale?.[0] ?? 1, part.scale?.[1] ?? 1, part.scale?.[2] ?? 1);
    m.compose(p, q, s);
    g.applyMatrix4(m);
    if (!g.getAttribute('normal')) g.computeVertexNormals();
    totalVerts += g.getAttribute('position').count;
    transformed.push(g);
    part.geom.dispose();
  }

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  let offset = 0;
  for (const g of transformed) {
    const posAttr = g.getAttribute('position');
    const normAttr = g.getAttribute('normal');
    for (let i = 0; i < posAttr.count; i += 1) {
      positions[offset * 3] = posAttr.getX(i);
      positions[offset * 3 + 1] = posAttr.getY(i);
      positions[offset * 3 + 2] = posAttr.getZ(i);
      normals[offset * 3] = normAttr.getX(i);
      normals[offset * 3 + 1] = normAttr.getY(i);
      normals[offset * 3 + 2] = normAttr.getZ(i);
      offset += 1;
    }
    g.dispose();
  }

  const merged = new THREE.BufferGeometry();
  merged.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  merged.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  merged.computeBoundingBox();
  merged.computeBoundingSphere();
  return merged;
}

export function resolvePropPrototypeKey(kind: string, label = ''): PropPrototypeKey {
  const hay = `${kind} ${label}`.toLowerCase();
  if (/(sword|jian|katana|rapier|长剑|细剑|剑)/.test(hay)) return 'sword';
  if (/(blade|saber|knife|machete|弯刀|单刀|刀)/.test(hay)) return 'blade';
  if (/(staff|pole|bo_staff|rod|stick|rolling_pin|长棍|棍|擀面杖|横管|pipe|bar)/.test(hay)) return 'staff';
  if (/(pistol|gun|handgun|revolver|手枪|枪)/.test(hay)) return 'pistol';
  if (/(pan|wok|skillet|平底锅|锅)/.test(hay)) return 'pan';
  if (/(car|taxi|sedan|truck|van|vehicle|出租车|轿车|汽车|车)/.test(hay)) return 'car';
  if (/(stool|chair|bench|凳|椅)/.test(hay)) return 'stool';
  if (/(table|desk|counter|料理台|餐桌|石桌|桌|台)/.test(hay) && !/(高台|中台|低台|石台|platform|stage|ring)/.test(hay)) {
    return 'table';
  }
  if (/(ring|cage|octagon|擂台|八角笼)/.test(hay)) return 'ring';
  if (/(pillar|column|post|censer|方柱|立柱|柱|香炉)/.test(hay)) return 'pillar';
  if (/(bag|sack|flour|面粉袋|沙袋|袋)/.test(hay)) return 'bag';
  return 'box';
}

function buildPrototypeGeometry(key: PropPrototypeKey): THREE.BufferGeometry {
  switch (key) {
    case 'sword':
      return mergeNormalizedParts([
        // Blade (+Y upward, fits inside [-0.5, 0.5]^3)
        { geom: new THREE.BoxGeometry(0.18, 0.72, 0.08), pos: [0, 0.14, 0] },
        // Crossguard
        { geom: new THREE.BoxGeometry(0.95, 0.06, 0.18), pos: [0, -0.22, 0] },
        // Grip + pommel
        { geom: new THREE.CylinderGeometry(0.08, 0.08, 0.24, 8), pos: [0, -0.37, 0] },
      ]);

    case 'blade':
      return mergeNormalizedParts([
        { geom: new THREE.BoxGeometry(0.28, 0.68, 0.08), pos: [0.05, 0.14, 0], rot: [0, 0, -0.08] },
        { geom: new THREE.BoxGeometry(0.65, 0.06, 0.16), pos: [0, -0.22, 0] },
        { geom: new THREE.CylinderGeometry(0.08, 0.08, 0.24, 8), pos: [0, -0.37, 0] },
      ]);

    case 'staff':
      return mergeNormalizedParts([
        { geom: new THREE.CylinderGeometry(0.32, 0.32, 1.0, 10), pos: [0, 0, 0] },
      ]);

    case 'pistol':
      return mergeNormalizedParts([
        // Slide / barrel (+Z forward)
        { geom: new THREE.BoxGeometry(0.28, 0.30, 0.92), pos: [0, 0.24, 0.04] },
        // Grip
        { geom: new THREE.BoxGeometry(0.26, 0.58, 0.30), pos: [0, -0.18, -0.26], rot: [0.22, 0, 0] },
      ]);

    case 'pan':
      return mergeNormalizedParts([
        // Flat circular pan body
        { geom: new THREE.CylinderGeometry(0.46, 0.40, 0.22, 14), pos: [0, 0, 0.12] },
        // Handle along -Z
        { geom: new THREE.BoxGeometry(0.16, 0.12, 0.52), pos: [0, 0.04, -0.24] },
      ]);

    case 'car':
      return mergeNormalizedParts([
        // Lower chassis
        { geom: new THREE.BoxGeometry(0.98, 0.44, 0.94), pos: [0, -0.14, 0] },
        // Cabin roof
        { geom: new THREE.BoxGeometry(0.54, 0.38, 0.84), pos: [-0.04, 0.26, 0] },
        // 4 wheels
        { geom: new THREE.CylinderGeometry(0.18, 0.18, 0.16, 12), pos: [0.30, -0.32, 0.44], rot: [Math.PI / 2, 0, 0] },
        { geom: new THREE.CylinderGeometry(0.18, 0.18, 0.16, 12), pos: [-0.30, -0.32, 0.44], rot: [Math.PI / 2, 0, 0] },
        { geom: new THREE.CylinderGeometry(0.18, 0.18, 0.16, 12), pos: [0.30, -0.32, -0.44], rot: [Math.PI / 2, 0, 0] },
        { geom: new THREE.CylinderGeometry(0.18, 0.18, 0.16, 12), pos: [-0.30, -0.32, -0.44], rot: [Math.PI / 2, 0, 0] },
      ]);

    case 'table':
      return mergeNormalizedParts([
        // Tabletop
        { geom: new THREE.BoxGeometry(1.0, 0.12, 1.0), pos: [0, 0.44, 0] },
        // 4 legs
        { geom: new THREE.BoxGeometry(0.10, 0.88, 0.10), pos: [0.42, -0.06, 0.42] },
        { geom: new THREE.BoxGeometry(0.10, 0.88, 0.10), pos: [-0.42, -0.06, 0.42] },
        { geom: new THREE.BoxGeometry(0.10, 0.88, 0.10), pos: [0.42, -0.06, -0.42] },
        { geom: new THREE.BoxGeometry(0.10, 0.88, 0.10), pos: [-0.42, -0.06, -0.42] },
      ]);

    case 'stool':
      return mergeNormalizedParts([
        { geom: new THREE.CylinderGeometry(0.48, 0.48, 0.14, 14), pos: [0, 0.43, 0] },
        { geom: new THREE.CylinderGeometry(0.10, 0.14, 0.86, 10), pos: [0, -0.07, 0] },
        { geom: new THREE.CylinderGeometry(0.36, 0.40, 0.08, 12), pos: [0, -0.46, 0] },
      ]);

    case 'pillar':
      return mergeNormalizedParts([
        { geom: new THREE.CylinderGeometry(0.42, 0.46, 0.90, 12), pos: [0, 0, 0] },
        { geom: new THREE.BoxGeometry(0.98, 0.10, 0.98), pos: [0, -0.45, 0] },
        { geom: new THREE.BoxGeometry(0.98, 0.10, 0.98), pos: [0, 0.45, 0] },
      ]);

    case 'ring':
      return mergeNormalizedParts([
        // Raised mat deck
        { geom: new THREE.BoxGeometry(1.0, 0.18, 1.0), pos: [0, -0.41, 0] },
        // 4 corner posts
        { geom: new THREE.CylinderGeometry(0.035, 0.035, 0.84, 8), pos: [0.47, 0.08, 0.47] },
        { geom: new THREE.CylinderGeometry(0.035, 0.035, 0.84, 8), pos: [-0.47, 0.08, 0.47] },
        { geom: new THREE.CylinderGeometry(0.035, 0.035, 0.84, 8), pos: [0.47, 0.08, -0.47] },
        { geom: new THREE.CylinderGeometry(0.035, 0.035, 0.84, 8), pos: [-0.47, 0.08, -0.47] },
        // Top & mid ropes (4 sides)
        { geom: new THREE.BoxGeometry(0.94, 0.025, 0.025), pos: [0, 0.42, 0.47] },
        { geom: new THREE.BoxGeometry(0.94, 0.025, 0.025), pos: [0, 0.42, -0.47] },
        { geom: new THREE.BoxGeometry(0.025, 0.025, 0.94), pos: [0.47, 0.42, 0] },
        { geom: new THREE.BoxGeometry(0.025, 0.025, 0.94), pos: [-0.47, 0.42, 0] },
        { geom: new THREE.BoxGeometry(0.94, 0.025, 0.025), pos: [0, 0.12, 0.47] },
        { geom: new THREE.BoxGeometry(0.94, 0.025, 0.025), pos: [0, 0.12, -0.47] },
        { geom: new THREE.BoxGeometry(0.025, 0.025, 0.94), pos: [0.47, 0.12, 0] },
        { geom: new THREE.BoxGeometry(0.025, 0.025, 0.94), pos: [-0.47, 0.12, 0] },
      ]);

    case 'bag':
      return mergeNormalizedParts([
        { geom: new THREE.CylinderGeometry(0.36, 0.48, 0.82, 12), pos: [0, -0.06, 0] },
        { geom: new THREE.CylinderGeometry(0.24, 0.32, 0.18, 10), pos: [0, 0.40, 0] },
      ]);

    case 'box':
    default:
      return new THREE.BoxGeometry(1, 1, 1);
  }
}

const _geomCache = new Map<PropPrototypeKey, THREE.BufferGeometry>();
const _edgesCache = new Map<PropPrototypeKey, THREE.EdgesGeometry>();

export function getPropPrototypeGeometry(kind: string, label = ''): {
  key: PropPrototypeKey;
  geometry: THREE.BufferGeometry;
  edgesGeometry: THREE.EdgesGeometry;
} {
  const key = resolvePropPrototypeKey(kind, label);
  let geometry = _geomCache.get(key);
  let edgesGeometry = _edgesCache.get(key);
  if (!geometry || !edgesGeometry) {
    geometry = buildPrototypeGeometry(key);
    edgesGeometry = new THREE.EdgesGeometry(geometry, 24);
    _geomCache.set(key, geometry);
    _edgesCache.set(key, edgesGeometry);
  }
  return { key, geometry, edgesGeometry };
}
