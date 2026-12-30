import { describe, expect, it } from 'vitest';
import { labelConnectedComponents } from '../../experiments/e1-detection/candidates/shared/connected-components';

function makeMask(width: number, height: number, coords: readonly (readonly [number, number])[]): Uint8Array {
  const mask = new Uint8Array(width * height);
  for (const [x, y] of coords) {
    mask[y * width + x] = 255;
  }
  return mask;
}

describe('Connected-component labelling', () => {
  it('returns zero components for an empty mask and never mutates the input buffer', () => {
    const empty = new Uint8Array(20);
    const snap = new Uint8Array(empty);
    const res = labelConnectedComponents(empty, 5, 4);

    expect(res.width).toBe(5);
    expect(res.height).toBe(4);
    expect(res.connectivity).toBe(8);
    expect(res.foregroundMode).toBe('nonzero');
    expect(res.components).toEqual([]);
    expect(res.labels.every((l) => l === 0)).toBe(true);
    expect(Array.from(empty)).toEqual(Array.from(snap));
  });

  it('handles isolated pixels and multiple adjacent components with exact pixel-centre centroids', () => {
    // Component 1: isolated pixel at (1, 1) -> centroid (1.5, 1.5), area 1, boundary 1.
    // Component 2: 2x2 block at (3..4, 2..3) -> centroid (4.0, 3.0), area 4, boundary 4.
    const mask = makeMask(6, 5, [
      [1, 1],
      [3, 2],
      [4, 2],
      [3, 3],
      [4, 3],
    ]);
    const res = labelConnectedComponents(mask, 6, 5);

    expect(res.components.length).toBe(2);
    const c1 = res.components[0]!;
    expect(c1.id).toBe(1);
    expect(c1.areaPx).toBe(1);
    expect(c1.bbox).toEqual({ minX: 1, minY: 1, maxX: 1, maxY: 1, width: 1, height: 1 });
    expect(c1.centroid).toEqual({ x: 1.5, y: 1.5 });
    expect(c1.touchesBorder).toBe(false);
    expect(c1.boundaryPixelCount).toBe(1);

    const c2 = res.components[1]!;
    expect(c2.id).toBe(2);
    expect(c2.areaPx).toBe(4);
    expect(c2.bbox).toEqual({ minX: 3, minY: 2, maxX: 4, maxY: 3, width: 2, height: 2 });
    expect(c2.centroid).toEqual({ x: 4.0, y: 3.0 });
    expect(c2.touchesBorder).toBe(false);
    expect(c2.boundaryPixelCount).toBe(4);
  });

  it('distinguishes 8-connectivity and 4-connectivity on diagonal neighbors', () => {
    const diag = makeMask(4, 4, [
      [0, 0],
      [1, 1],
      [2, 2],
    ]);
    const r8 = labelConnectedComponents(diag, 4, 4, { connectivity: 8 });
    expect(r8.components.length).toBe(1);
    expect(r8.components[0]!.areaPx).toBe(3);
    expect(r8.components[0]!.touchesBorder).toBe(true);

    const r4 = labelConnectedComponents(diag, 4, 4, { connectivity: 4 });
    expect(r4.components.length).toBe(3);
    expect(r4.components.map((c) => c.areaPx)).toEqual([1, 1, 1]);
  });

  it('counts interior vs boundary pixels correctly and supports zero-foreground (enclosed region) mode', () => {
    // 3x3 filled square inside a 5x5 mask -> 9 total pixels, 8 boundary, 1 interior.
    const coords: [number, number][] = [];
    for (let y = 1; y <= 3; y += 1) {
      for (let x = 1; x <= 3; x += 1) {
        coords.push([x, y]);
      }
    }
    const mask = makeMask(5, 5, coords);
    const res = labelConnectedComponents(mask, 5, 5);
    expect(res.components.length).toBe(1);
    expect(res.components[0]!.areaPx).toBe(9);
    expect(res.components[0]!.boundaryPixelCount).toBe(8);
    expect(res.components[0]!.touchesBorder).toBe(false);

    // Build an enclosed 2x2 zero cavity surrounded by 255 edges inside a 6x6 frame.
    const edgeMask = new Uint8Array(6 * 6);
    for (let y = 1; y <= 4; y += 1) {
      for (let x = 1; x <= 4; x += 1) {
        if (x === 1 || x === 4 || y === 1 || y === 4) {
          edgeMask[y * 6 + x] = 255;
        }
      }
    }
    const regions = labelConnectedComponents(edgeMask, 6, 6, {
      connectivity: 4,
      foregroundMode: 'zero',
    });
    const interior = regions.components.filter((c) => !c.touchesBorder);
    expect(interior.length).toBe(1);
    expect(interior[0]!.areaPx).toBe(4);
    expect(interior[0]!.centroid).toEqual({ x: 3.0, y: 3.0 });
  });

  it('rejects invalid masks, dimensions, and options', () => {
    const valid = new Uint8Array(12);
    expect(() => labelConnectedComponents(null as unknown as Uint8Array, 4, 3)).toThrow();
    expect(() => labelConnectedComponents(valid, 0, 3)).toThrow();
    expect(() => labelConnectedComponents(valid, 4, -1)).toThrow();
    expect(() => labelConnectedComponents(valid, 3.5, 3)).toThrow();
    expect(() => labelConnectedComponents(new Uint8Array(5), 4, 3)).toThrow();
    expect(() =>
      labelConnectedComponents(valid, 4, 3, { connectivity: 6 as 4 }),
    ).toThrow();
    expect(() =>
      labelConnectedComponents(valid, 4, 3, { foregroundMode: 'invalid' as 'nonzero' }),
    ).toThrow();
  });
});
