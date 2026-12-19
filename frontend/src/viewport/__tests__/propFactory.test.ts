import { describe, expect, it } from 'vitest';
import { getPropPrototypeGeometry, resolvePropPrototypeKey } from '../propFactory';

describe('propFactory low-poly prototypes', () => {
  it('maps English and Chinese prop kinds/labels to dedicated prototypes', () => {
    expect(resolvePropPrototypeKey('sword', '钢剑')).toBe('sword');
    expect(resolvePropPrototypeKey('crate', '平底锅')).toBe('pan');
    expect(resolvePropPrototypeKey('car', '红色出租车')).toBe('car');
    expect(resolvePropPrototypeKey('table', '料理台')).toBe('table');
    expect(resolvePropPrototypeKey('stool', '圆凳')).toBe('stool');
    expect(resolvePropPrototypeKey('staff', '2米长棍')).toBe('staff');
    expect(resolvePropPrototypeKey('pistol', '手枪')).toBe('pistol');
    expect(resolvePropPrototypeKey('ring', '拳击擂台')).toBe('ring');
    expect(resolvePropPrototypeKey('crate', '木箱')).toBe('box');
  });

  it('builds finite normalized unit-scale BufferGeometry with normals and cached edges', () => {
    for (const kind of ['sword', 'blade', 'staff', 'pistol', 'pan', 'car', 'table', 'stool', 'pillar', 'ring', 'bag', 'crate']) {
      const { geometry, edgesGeometry } = getPropPrototypeGeometry(kind);
      const pos = geometry.getAttribute('position');
      const norm = geometry.getAttribute('normal');
      expect(pos.count).toBeGreaterThan(0);
      expect(norm.count).toBe(pos.count);
      expect(edgesGeometry.getAttribute('position').count).toBeGreaterThan(0);
      geometry.computeBoundingBox();
      const bb = geometry.boundingBox!;
      expect(bb.max.x - bb.min.x).toBeLessThanOrEqual(1.1);
      expect(bb.max.y - bb.min.y).toBeLessThanOrEqual(1.1);
      expect(bb.max.z - bb.min.z).toBeLessThanOrEqual(1.1);
    }
  });
});
