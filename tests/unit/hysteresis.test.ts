import { describe, expect, it } from 'vitest';
import { applyHysteresisThreshold, type MagnitudeMap } from '../../src/vision/detection';

function makeMap(width: number, height: number, pixels: Record<string, number>): MagnitudeMap {
  const magnitude = new Float32Array(width * height);
  for (const [key, value] of Object.entries(pixels)) {
    const [x, y] = key.split(',').map(Number);
    magnitude[y! * width + x!] = value;
  }
  return { width, height, magnitude };
}

describe('Hysteresis dual-threshold edge tracing', () => {
  it('retains strong pixels, traces connected weak chains, and rejects isolated weak pixels', () => {
    // Strong pixel at (1, 1) -> weak chain (2, 1) -> (3, 1) -> (3, 2).
    // Isolated weak pixel at (0, 4) and disconnected weak pair (4, 4)-(5, 4).
    const map = makeMap(6, 5, {
      '1,1': 100, // strong
      '2,1': 50, // weak, connected
      '3,1': 45, // weak, connected via (2,1)
      '3,2': 40, // weak, connected via (3,1)
      '1,2': 39.9, // below low -> discarded
      '0,4': 60, // isolated weak -> discarded
      '4,4': 70, // disconnected weak -> discarded
      '5,4': 55, // disconnected weak -> discarded
    });

    const res = applyHysteresisThreshold(map, { lowThreshold: 40, highThreshold: 100 });

    expect(res.connectivity).toBe(8);
    expect(res.strongCount).toBe(1);
    expect(res.weakCount).toBe(6);
    expect(res.retainedWeakCount).toBe(3);
    expect(res.retainedCount).toBe(4);

    // Pre-propagation classification preserves strong (2) vs weak (1) vs suppressed (0).
    expect(res.classification[1 * 6 + 1]).toBe(2);
    expect(res.classification[1 * 6 + 2]).toBe(1);
    expect(res.classification[4 * 6 + 0]).toBe(1);
    expect(res.classification[2 * 6 + 1]).toBe(0);

    // Final binary edges map.
    expect(res.edges[1 * 6 + 1]).toBe(255);
    expect(res.edges[1 * 6 + 2]).toBe(255);
    expect(res.edges[1 * 6 + 3]).toBe(255);
    expect(res.edges[2 * 6 + 3]).toBe(255);
    expect(res.edges[2 * 6 + 1]).toBe(0);
    expect(res.edges[4 * 6 + 0]).toBe(0);
    expect(res.edges[4 * 6 + 4]).toBe(0);
    expect(res.edges[4 * 6 + 5]).toBe(0);
  });

  it('distinguishes 4-connectivity and 8-connectivity on diagonal weak links', () => {
    // Diagonal chain: strong (0,0) -> weak (1,1) -> weak (2,2).
    const map = makeMap(4, 4, {
      '0,0': 100,
      '1,1': 50,
      '2,2': 50,
    });

    const r4 = applyHysteresisThreshold(map, {
      lowThreshold: 40,
      highThreshold: 80,
      connectivity: 4,
    });
    expect(r4.edges[0]).toBe(255);
    expect(r4.edges[1 * 4 + 1]).toBe(0);
    expect(r4.edges[2 * 4 + 2]).toBe(0);
    expect(r4.retainedWeakCount).toBe(0);
    expect(r4.retainedCount).toBe(1);

    const r8 = applyHysteresisThreshold(map, {
      lowThreshold: 40,
      highThreshold: 80,
      connectivity: 8,
    });
    expect(r8.edges[0]).toBe(255);
    expect(r8.edges[1 * 4 + 1]).toBe(255);
    expect(r8.edges[2 * 4 + 2]).toBe(255);
    expect(r8.retainedWeakCount).toBe(2);
    expect(r8.retainedCount).toBe(3);
  });

  it('supports equal low and high thresholds as a degenerate single-threshold check', () => {
    const map = makeMap(3, 3, { '0,0': 49, '1,1': 50, '2,2': 51 });
    const res = applyHysteresisThreshold(map, { lowThreshold: 50, highThreshold: 50 });

    expect(res.strongCount).toBe(2);
    expect(res.weakCount).toBe(0);
    expect(res.retainedWeakCount).toBe(0);
    expect(res.edges[0]).toBe(0);
    expect(res.edges[4]).toBe(255);
    expect(res.edges[8]).toBe(255);
  });

  it('rejects invalid inputs, thresholds, and connectivity and never mutates input magnitude', () => {
    const map = makeMap(4, 3, { '1,1': 90, '2,1': 45 });
    const snapshot = new Float32Array(map.magnitude);

    applyHysteresisThreshold(map, { lowThreshold: 30, highThreshold: 80, connectivity: 8 });
    expect(Array.from(map.magnitude)).toEqual(Array.from(snapshot));

    expect(() =>
      applyHysteresisThreshold(null as unknown as MagnitudeMap, {
        lowThreshold: 10,
        highThreshold: 20,
      }),
    ).toThrow();
    expect(() =>
      applyHysteresisThreshold({ ...map, width: 0 }, { lowThreshold: 10, highThreshold: 20 }),
    ).toThrow();
    expect(() =>
      applyHysteresisThreshold(
        { ...map, magnitude: new Float32Array(5) },
        { lowThreshold: 10, highThreshold: 20 },
      ),
    ).toThrow();
    expect(() =>
      applyHysteresisThreshold(map, { lowThreshold: -1, highThreshold: 20 }),
    ).toThrow();
    expect(() =>
      applyHysteresisThreshold(map, { lowThreshold: 50, highThreshold: 40 }),
    ).toThrow();
    expect(() =>
      applyHysteresisThreshold(map, { lowThreshold: Number.NaN, highThreshold: 40 }),
    ).toThrow();
    expect(() =>
      applyHysteresisThreshold(map, { lowThreshold: 10, highThreshold: Number.POSITIVE_INFINITY }),
    ).toThrow();
    expect(() =>
      applyHysteresisThreshold(map, {
        lowThreshold: 10,
        highThreshold: 20,
        connectivity: 6 as 4,
      }),
    ).toThrow();
  });
});
