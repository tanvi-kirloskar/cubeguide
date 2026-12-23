import { describe, expect, it } from 'vitest';
import type { Point2D, Quad } from '../../src/core/types';
import {
  applyHomography,
  computeHomography,
  deriveStickerRegions,
  distance2D,
  estimateCellWidthFromQuad,
  isClockwiseQuad,
  isConvexQuad,
  normalizeCornerOrder,
  projectFacePoint,
  projectStickerCenters,
  quadGeometry,
  rotateQuadIndices,
  signedQuadArea,
  unprojectImagePoint,
} from '../../src/vision/geometry';
import { E1_FIXTURE_SPECS, generateE1Fixture } from '../fixtures/synthetic/generator';

function buildRotatedSquare(center: Point2D, halfSize: number, angleDeg: number): Quad {
  const rad = (angleDeg * Math.PI) / 180;
  const cos = Math.cos(rad);
  const sin = Math.sin(rad);
  const base: readonly [Point2D, Point2D, Point2D, Point2D] = [
    { x: -halfSize, y: -halfSize },
    { x: halfSize, y: -halfSize },
    { x: halfSize, y: halfSize },
    { x: -halfSize, y: halfSize },
  ];
  const pts = base.map((p) => ({
    x: center.x + p.x * cos - p.y * sin,
    y: center.y + p.x * sin + p.y * cos,
  }));
  return [pts[0]!, pts[1]!, pts[2]!, pts[3]!];
}

const SKEWED_QUAD: Quad = [
  { x: 108, y: 48 },
  { x: 226, y: 62 },
  { x: 246, y: 194 },
  { x: 74, y: 180 },
];

describe('convexity and winding helpers', () => {
  it('accepts strictly convex clockwise quads and rejects CCW/concave/degenerate shapes', () => {
    expect(isConvexQuad(SKEWED_QUAD)).toBe(true);
    expect(isClockwiseQuad(SKEWED_QUAD)).toBe(true);
    expect(signedQuadArea(SKEWED_QUAD)).toBeGreaterThan(0);

    // Counter-clockwise reversal is still convex, but NOT clockwise.
    const ccw: Quad = [SKEWED_QUAD[0], SKEWED_QUAD[3], SKEWED_QUAD[2], SKEWED_QUAD[1]];
    expect(isConvexQuad(ccw)).toBe(true);
    expect(isClockwiseQuad(ccw)).toBe(false);
    expect(signedQuadArea(ccw)).toBeLessThan(0);

    // Concave dart polygon.
    const concave: Quad = [
      { x: 0, y: 0 },
      { x: 100, y: 0 },
      { x: 30, y: 30 },
      { x: 0, y: 100 },
    ];
    expect(isConvexQuad(concave)).toBe(false);

    // Self-intersecting bowtie.
    const bowtie: Quad = [
      { x: 0, y: 0 },
      { x: 100, y: 100 },
      { x: 100, y: 0 },
      { x: 0, y: 100 },
    ];
    expect(isConvexQuad(bowtie)).toBe(false);

    // Collinear degenerate quad.
    const collinear: Quad = [
      { x: 0, y: 0 },
      { x: 50, y: 0 },
      { x: 100, y: 0 },
      { x: 150, y: 0 },
    ];
    expect(isConvexQuad(collinear)).toBe(false);

    // Non-finite coordinates must be rejected (never silently pass convexity/winding).
    const nanQuad: Quad = [
      { x: Number.NaN, y: 0 },
      { x: 10, y: 0 },
      { x: 10, y: 10 },
      { x: 0, y: 10 },
    ];
    expect(isConvexQuad(nanQuad)).toBe(false);
    expect(isClockwiseQuad(nanQuad)).toBe(false);
    expect(Number.isNaN(signedQuadArea(nanQuad))).toBe(true);
    expect(computeHomography(nanQuad)).toBeNull();

    const infQuad: Quad = [
      { x: 0, y: 0 },
      { x: Number.POSITIVE_INFINITY, y: 0 },
      { x: 10, y: 10 },
      { x: 0, y: 10 },
    ];
    expect(isConvexQuad(infQuad)).toBe(false);
    expect(computeHomography(infQuad)).toBeNull();
  });
});

describe('canonical corner ordering (rotated and near-45° quads)', () => {
  it('normalizes all 4 clockwise shifts and CCW reversals to identical canonical order', () => {
    const canonical = normalizeCornerOrder(SKEWED_QUAD);
    expect(isClockwiseQuad(canonical)).toBe(true);

    for (const shift of [0, 1, 2, 3]) {
      const shifted = rotateQuadIndices(SKEWED_QUAD, shift);
      expect(normalizeCornerOrder(shifted)).toEqual(canonical);
    }

    const ccw: Quad = [SKEWED_QUAD[0], SKEWED_QUAD[3], SKEWED_QUAD[2], SKEWED_QUAD[1]];
    expect(normalizeCornerOrder(ccw)).toEqual(canonical);
  });

  it('handles rotated and near-45° quadrilaterals deterministically', () => {
    const angles = [0, 18, 42, 44.9, 45.0, 45.1, 89.5, -44.9, -45.0, -45.1];
    for (const angle of angles) {
      const quad = buildRotatedSquare({ x: 160, y: 120 }, 64, angle);
      const norm = normalizeCornerOrder(quad);
      expect(isConvexQuad(norm)).toBe(true);
      expect(isClockwiseQuad(norm)).toBe(true);

      // Canonical corner[0] must have minimal y (tie-broken by minimal x).
      for (let i = 1; i < 4; i += 1) {
        expect(norm[0].y).toBeLessThanOrEqual(norm[i]!.y + 1e-9);
        if (Math.abs(norm[0].y - norm[i]!.y) <= 1e-9) {
          expect(norm[0].x).toBeLessThanOrEqual(norm[i]!.x + 1e-9);
        }
      }

      // Every cyclic shift must normalize back to the exact same vertex sequence.
      for (const shift of [1, 2, 3]) {
        const shifted = rotateQuadIndices(quad, shift);
        const normShifted = normalizeCornerOrder(shifted);
        for (let i = 0; i < 4; i += 1) {
          expect(distance2D(normShifted[i]!, norm[i]!)).toBeLessThan(1e-9);
        }
      }
    }

    // At 44.9° vs 45.1°, the topmost vertex stays the same diamond apex while
    // edge length and clockwise convexity remain preserved.
    const q449 = normalizeCornerOrder(buildRotatedSquare({ x: 160, y: 120 }, 64, 44.9));
    const q450 = normalizeCornerOrder(buildRotatedSquare({ x: 160, y: 120 }, 64, 45.0));
    const q451 = normalizeCornerOrder(buildRotatedSquare({ x: 160, y: 120 }, 64, 45.1));
    expect(estimateCellWidthFromQuad(q449)).toBeCloseTo(128 / 3, 6);
    expect(estimateCellWidthFromQuad(q451)).toBeCloseTo(128 / 3, 6);
    // Tiny perturbation around 45° keeps apex corner[0] near the same top apex.
    expect(distance2D(q449[0], q450[0])).toBeLessThan(1);
    expect(distance2D(q450[0], q451[0])).toBeLessThan(1);

    // Near 0° (-0.01° vs +0.01°), a square's two top corners cross the y-tie so
    // canonical corner[0] can legitimately switch by 1 cyclic step.
    const qNeg = normalizeCornerOrder(buildRotatedSquare({ x: 160, y: 120 }, 64, -0.01));
    const qPos = normalizeCornerOrder(buildRotatedSquare({ x: 160, y: 120 }, 64, 0.01));
    expect(distance2D(qNeg[0], qPos[0])).toBeGreaterThan(100);
    // Yet both represent the same clockwise square (corner[0] of qNeg matches corner[1] of qPos).
    expect(distance2D(qNeg[0], qPos[1])).toBeLessThan(0.1);

    // Tiny y-tie perturbation (1e-6 > EPS=1e-9) swaps start corner deterministically.
    const tieA: Quad = [
      { x: 10, y: 10 },
      { x: 110, y: 10 - 1e-6 },
      { x: 110, y: 110 },
      { x: 10, y: 110 },
    ];
    const tieB: Quad = [
      { x: 10, y: 10 - 1e-6 },
      { x: 110, y: 10 },
      { x: 110, y: 110 },
      { x: 10, y: 110 },
    ];
    expect(normalizeCornerOrder(tieA)[0]).toEqual(tieA[1]);
    expect(normalizeCornerOrder(tieB)[0]).toEqual(tieB[0]);
  });
});

describe('homography round-trip and sticker regions', () => {
  it('round-trips unit coordinates <-> image coordinates accurately on skewed quads', () => {
    const sampleUnitPoints: readonly Point2D[] = [
      { x: 0, y: 0 },
      { x: 1, y: 0 },
      { x: 1, y: 1 },
      { x: 0, y: 1 },
      { x: 0.5, y: 0.5 },
      { x: 1 / 6, y: 5 / 6 },
      { x: 0.73, y: 0.29 },
    ];

    for (const u of sampleUnitPoints) {
      const img = projectFacePoint(SKEWED_QUAD, u.x, u.y);
      const back = unprojectImagePoint(SKEWED_QUAD, img);
      expect(back).not.toBeNull();
      expect(back!.x).toBeCloseTo(u.x, 8);
      expect(back!.y).toBeCloseTo(u.y, 8);
    }

    // Degenerate quad returns null homography and throws on projection.
    const degenerate: Quad = [
      { x: 0, y: 0 },
      { x: 10, y: 0 },
      { x: 20, y: 0 },
      { x: 30, y: 0 },
    ];
    expect(computeHomography(degenerate)).toBeNull();
    expect(() => projectFacePoint(degenerate, 0.5, 0.5)).toThrow();
  });

  it('derives 9 convex clockwise inset sticker quads strictly inside the face', () => {
    const regions = deriveStickerRegions(SKEWED_QUAD, 0.2);
    expect(regions).toHaveLength(9);

    for (const region of regions) {
      expect(isConvexQuad(region)).toBe(true);
      expect(isClockwiseQuad(region)).toBe(true);
      for (const corner of region) {
        const unit = unprojectImagePoint(SKEWED_QUAD, corner);
        expect(unit).not.toBeNull();
        expect(unit!.x).toBeGreaterThan(0);
        expect(unit!.x).toBeLessThan(1);
        expect(unit!.y).toBeGreaterThan(0);
        expect(unit!.y).toBeLessThan(1);
      }
    }

    expect(() => deriveStickerRegions(SKEWED_QUAD, -0.1)).toThrow();
    expect(() => deriveStickerRegions(SKEWED_QUAD, 0.5)).toThrow();
    expect(quadGeometry.isConvexQuad(SKEWED_QUAD)).toBe(true);
  });

  it('maintains finite round-trips on narrow and strongly skewed quads and rejects near-degenerate slivers', () => {
    const narrowQuad: Quad = [
      { x: 20, y: 100 },
      { x: 220, y: 100 },
      { x: 220, y: 102 },
      { x: 20, y: 102 },
    ];
    const extremeSkewQuad: Quad = [
      { x: 140, y: 20 },
      { x: 185, y: 22 },
      { x: 300, y: 230 },
      { x: 18, y: 215 },
    ];
    const testPoints: readonly Point2D[] = [
      { x: 0.1, y: 0.2 },
      { x: 0.5, y: 0.5 },
      { x: 0.85, y: 0.9 },
    ];

    for (const q of [narrowQuad, extremeSkewQuad]) {
      const h = computeHomography(q);
      expect(h).not.toBeNull();
      for (const u of testPoints) {
        const img = applyHomography(h!.forward, u);
        expect(img).not.toBeNull();
        expect(Number.isFinite(img!.x)).toBe(true);
        expect(Number.isFinite(img!.y)).toBe(true);
        const back = applyHomography(h!.inverse, img!);
        expect(back).not.toBeNull();
        expect(back!.x).toBeCloseTo(u.x, 6);
        expect(back!.y).toBeCloseTo(u.y, 6);
      }
      // Non-finite input returns null cleanly instead of NaN.
      expect(applyHomography(h!.forward, { x: Number.NaN, y: 0.5 })).toBeNull();
    }

    // Near-zero-area sliver quad must fail cleanly rather than clamping into fake geometry.
    const sliver: Quad = [
      { x: 0, y: 0 },
      { x: 1, y: 0 },
      { x: 1, y: 1e-12 },
      { x: 0, y: 1e-12 },
    ];
    expect(isConvexQuad(sliver)).toBe(false);
    expect(computeHomography(sliver)).toBeNull();
    expect(() => projectFacePoint(sliver, 0.5, 0.5)).toThrow();
    expect(() => deriveStickerRegions(sliver, 0.1)).toThrow();
  });

  it('matches ground-truth corners and all 9 projected sticker centres across all 14 synthetic E1 fixtures', () => {
    expect(E1_FIXTURE_SPECS).toHaveLength(14);

    for (const spec of E1_FIXTURE_SPECS) {
      const generated = generateE1Fixture(spec);
      expect(isConvexQuad(spec.quad)).toBe(true);
      expect(isClockwiseQuad(spec.quad)).toBe(true);

      // Corners round-trip to exact unit-square vertices.
      const unitCorners: readonly Point2D[] = [
        { x: 0, y: 0 },
        { x: 1, y: 0 },
        { x: 1, y: 1 },
        { x: 0, y: 1 },
      ];
      for (let i = 0; i < 4; i += 1) {
        const proj = projectFacePoint(spec.quad, unitCorners[i]!.x, unitCorners[i]!.y);
        expect(distance2D(proj, spec.quad[i]!)).toBeLessThan(1e-6);
      }

      // All 9 projected sticker centres match generator.ts ground truth (rounded to 0.01 px).
      const projectedCenters = projectStickerCenters(spec.quad);
      expect(projectedCenters).toHaveLength(9);
      for (let i = 0; i < 9; i += 1) {
        expect(distance2D(projectedCenters[i]!, generated.stickerCentersPx[i]!)).toBeLessThan(
          0.02,
        );
      }
    }
  });
});
