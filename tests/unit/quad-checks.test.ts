import { describe, expect, it } from 'vitest';
import type { Quad } from '../../src/core/types';
import {
  checkCandidateQuad,
  DEFAULT_QUAD_CHECK_OPTIONS,
} from '../../experiments/e1-detection/candidates/shared/quad-checks';

describe('Candidate quadrilateral plausibility checks', () => {
  it('accepts valid convex clockwise square, rotated, and perspective quads', () => {
    const square: Quad = [
      { x: 100, y: 80 },
      { x: 300, y: 80 },
      { x: 300, y: 280 },
      { x: 100, y: 280 },
    ];
    const rSquare = checkCandidateQuad(square, 640, 360);
    expect(rSquare.ok).toBe(true);
    expect(rSquare.rejectionReasons).toEqual([]);
    expect(rSquare.metrics.isConvex).toBe(true);
    expect(rSquare.metrics.isClockwise).toBe(true);
    expect(rSquare.metrics.homographyValid).toBe(true);
    expect(rSquare.metrics.isWithinBounds).toBe(true);
    expect(rSquare.metrics.areaPx2).toBeCloseTo(40000, 5);
    expect(rSquare.metrics.edgeLengthRatio).toBeCloseTo(1, 5);
    expect(rSquare.metrics.interiorAnglesDeg?.[0]).toBeCloseTo(90, 5);

    // Moderate perspective trapezoid.
    const persp: Quad = [
      { x: 180, y: 60 },
      { x: 420, y: 80 },
      { x: 460, y: 290 },
      { x: 150, y: 270 },
    ];
    expect(checkCandidateQuad(persp, 640, 360).ok).toBe(true);
  });

  it('rejects non-finite, non-convex, counter-clockwise, and degenerate quads', () => {
    const nonFinite: Quad = [
      { x: Number.NaN, y: 0 },
      { x: 100, y: 0 },
      { x: 100, y: 100 },
      { x: 0, y: 100 },
    ];
    expect(checkCandidateQuad(nonFinite, 640, 360).rejectionReasons).toContain(
      'non_finite_coordinates',
    );

    // Counter-clockwise reversal.
    const ccw: Quad = [
      { x: 100, y: 80 },
      { x: 100, y: 280 },
      { x: 300, y: 280 },
      { x: 300, y: 80 },
    ];
    expect(checkCandidateQuad(ccw, 640, 360).rejectionReasons).toContain('not_clockwise');

    // Concave dart / non-convex quad.
    const concave: Quad = [
      { x: 100, y: 80 },
      { x: 300, y: 80 },
      { x: 160, y: 160 },
      { x: 100, y: 280 },
    ];
    const rConcave = checkCandidateQuad(concave, 640, 360);
    expect(rConcave.ok).toBe(false);
    expect(rConcave.rejectionReasons).toContain('non_convex_or_degenerate');
    expect(rConcave.rejectionReasons).toContain('invalid_homography');
  });

  it('rejects tiny specks, full-frame outlines, mullion-like slivers, and sharp angles', () => {
    const tiny: Quad = [
      { x: 10, y: 10 },
      { x: 20, y: 10 },
      { x: 20, y: 20 },
      { x: 10, y: 20 },
    ];
    expect(checkCandidateQuad(tiny, 640, 360).rejectionReasons).toContain('area_below_min');

    const fullFrame: Quad = [
      { x: 0, y: 0 },
      { x: 640, y: 0 },
      { x: 640, y: 360 },
      { x: 0, y: 360 },
    ];
    expect(checkCandidateQuad(fullFrame, 640, 360).rejectionReasons).toContain('area_above_max');

    // Thin vertical window-mullion-like strip (edge ratio 10 > default 4).
    const mullion: Quad = [
      { x: 200, y: 20 },
      { x: 230, y: 20 },
      { x: 230, y: 320 },
      { x: 200, y: 320 },
    ];
    expect(checkCandidateQuad(mullion, 640, 360).rejectionReasons).toContain(
      'edge_length_ratio_exceeded',
    );

    // Extreme diamond sliver (sharp angle < 25°, obtuse angle > 155°).
    const diamondSliver: Quad = [
      { x: 320, y: 140 },
      { x: 520, y: 180 },
      { x: 320, y: 220 },
      { x: 120, y: 180 },
    ];
    const rAngle = checkCandidateQuad(diamondSliver, 640, 360);
    expect(rAngle.rejectionReasons).toContain('interior_angle_below_min');
    expect(rAngle.rejectionReasons).toContain('interior_angle_above_max');
  });

  it('exposes tunable options and keeps out-of-bounds diagnostic unless requireInBounds is set', () => {
    expect(Object.isFrozen(DEFAULT_QUAD_CHECK_OPTIONS)).toBe(true);
    const clipped: Quad = [
      { x: -10, y: 80 },
      { x: 190, y: 80 },
      { x: 190, y: 280 },
      { x: -10, y: 280 },
    ];
    const diag = checkCandidateQuad(clipped, 640, 360);
    expect(diag.ok).toBe(true);
    expect(diag.metrics.isWithinBounds).toBe(false);

    const strict = checkCandidateQuad(clipped, 640, 360, { requireInBounds: true });
    expect(strict.ok).toBe(false);
    expect(strict.rejectionReasons).toContain('out_of_image_bounds');

    expect(() => checkCandidateQuad(clipped, 0, 360)).toThrow();
    expect(() => checkCandidateQuad(clipped, 640, -1)).toThrow();
  });
});
