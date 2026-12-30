import { describe, expect, it } from 'vitest';
import type { Quad } from '../../src/core/types';
import {
  CUBE_FACE_DETECTOR_NAME,
  createCubeFaceDetector,
  polygonIoU,
  validateDetectedQuad,
  type ImageFrame,
} from '../../src/vision/detection';
import { computeHomography, isClockwiseQuad, isConvexQuad } from '../../src/vision/geometry';
import { E1_FIXTURE_SPECS, generateE1Fixture } from '../fixtures/synthetic/generator';
import {
  E1_NEGATIVE_FIXTURE_SPECS,
  generateE1NegativeFixture,
} from '../fixtures/synthetic/negatives';

function makeDualCubeFrame(): ImageFrame {
  const base = generateE1Fixture(E1_FIXTURE_SPECS[0]!);
  const w = base.frame.width;
  const h = base.frame.height;
  // Place two identical synthetic cube faces side by side in a wider frame to induce ambiguity.
  const outW = w * 2;
  const data = new Uint8ClampedArray(outW * h * 4);
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const srcIdx = (y * w + x) * 4;
      const leftIdx = (y * outW + x) * 4;
      const rightIdx = (y * outW + (x + w)) * 4;
      for (let c = 0; c < 4; c += 1) {
        const value = base.frame.data[srcIdx + c]!;
        data[leftIdx + c] = value;
        data[rightIdx + c] = value;
      }
    }
  }
  return { width: outW, height: h, data, timestampMs: 250, sourceId: 'dual-cube-synthetic' };
}

function makeSolidFrame(width: number, height: number, value = 128): ImageFrame {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < data.length; i += 4) {
    data[i] = value;
    data[i + 1] = value;
    data[i + 2] = value;
    data[i + 3] = 255;
  }
  return { width, height, data, timestampMs: 100 };
}

describe('production classical cube-face detector', () => {
  it('validates face-like quads and rejects invalid, degenerate, wrong-winding, and out-of-frame candidates', () => {
    const valid: Quad = [
      { x: 100, y: 80 },
      { x: 260, y: 85 },
      { x: 255, y: 245 },
      { x: 95, y: 240 },
    ];
    expect(validateDetectedQuad(valid, 480, 360).valid).toBe(true);

    // Self-intersecting bow-tie.
    const bowtie: Quad = [
      { x: 100, y: 100 },
      { x: 240, y: 240 },
      { x: 240, y: 100 },
      { x: 100, y: 240 },
    ];
    expect(validateDetectedQuad(bowtie, 480, 360).reasons).toContain('non_convex_or_degenerate');

    // Counter-clockwise winding.
    const ccw: Quad = [
      { x: 100, y: 100 },
      { x: 100, y: 240 },
      { x: 240, y: 240 },
      { x: 240, y: 100 },
    ];
    expect(validateDetectedQuad(ccw, 480, 360).reasons).toContain('not_clockwise');

    // Out of frame.
    const outOfBounds: Quad = [
      { x: -20, y: 40 },
      { x: 180, y: 40 },
      { x: 180, y: 200 },
      { x: -20, y: 200 },
    ];
    expect(validateDetectedQuad(outOfBounds, 480, 360).reasons).toContain('out_of_image_bounds');

    // Too small.
    const tiny: Quad = [
      { x: 10, y: 10 },
      { x: 20, y: 10 },
      { x: 20, y: 20 },
      { x: 10, y: 20 },
    ];
    expect(validateDetectedQuad(tiny, 480, 360).reasons).toContain('area_below_min');

    // Too large (full-frame outline).
    const fullFrame: Quad = [
      { x: 1, y: 1 },
      { x: 479, y: 1 },
      { x: 479, y: 359 },
      { x: 1, y: 359 },
    ];
    expect(validateDetectedQuad(fullFrame, 480, 360).reasons).toContain('area_above_max');

    // Degenerate sliver / edge ratio exceeded.
    const sliver: Quad = [
      { x: 50, y: 50 },
      { x: 350, y: 50 },
      { x: 350, y: 90 },
      { x: 50, y: 90 },
    ];
    expect(validateDetectedQuad(sliver, 480, 360).reasons).toContain('edge_length_ratio_exceeded');

    // Non-finite coordinates.
    const nonFinite: Quad = [
      { x: Number.NaN, y: 0 },
      { x: 100, y: 0 },
      { x: 100, y: 100 },
      { x: 0, y: 100 },
    ];
    expect(validateDetectedQuad(nonFinite, 480, 360).reasons).toContain('non_finite_coordinates');
  });

  it('computes convex polygon IoU accurately for identical, disjoint, and overlapping quads', () => {
    const a: Quad = [
      { x: 0, y: 0 },
      { x: 100, y: 0 },
      { x: 100, y: 100 },
      { x: 0, y: 100 },
    ];
    const b: Quad = [
      { x: 50, y: 0 },
      { x: 150, y: 0 },
      { x: 150, y: 100 },
      { x: 50, y: 100 },
    ];
    const c: Quad = [
      { x: 200, y: 200 },
      { x: 300, y: 200 },
      { x: 300, y: 300 },
      { x: 200, y: 300 },
    ];
    expect(polygonIoU(a, a)).toBeCloseTo(1, 6);
    expect(polygonIoU(a, b)).toBeCloseTo(5000 / 15000, 6);
    expect(polygonIoU(a, c)).toBe(0);
  });

  it('returns error status for invalid ImageFrame inputs without throwing', () => {
    const detector = createCubeFaceDetector();
    expect(detector.name).toBe(CUBE_FACE_DETECTOR_NAME);

    const invalid: ImageFrame = {
      width: 10,
      height: 10,
      data: new Uint8ClampedArray(5),
      timestampMs: 0,
    };
    const result = detector.detect(invalid);
    expect(result.status).toBe('error');
    expect(result.quad).toBeNull();
    expect(result.confidence).toBe(0);
  });

  it('returns not_detected on blank frames and all synthetic non-cube negatives', () => {
    const detector = createCubeFaceDetector();
    const blank = detector.detect(makeSolidFrame(320, 240));
    expect(blank.status).toBe('not_detected');
    expect(blank.quad).toBeNull();

    for (const spec of E1_NEGATIVE_FIXTURE_SPECS) {
      const fx = generateE1NegativeFixture(spec);
      const res = detector.detect(fx.frame);
      expect(res.status, `Negative fixture ${spec.id}`).toBe('not_detected');
      expect(res.quad, `Negative fixture ${spec.id}`).toBeNull();
    }
  });

  it('detects a valid front-facing synthetic cube face with valid geometry and conservative metadata', () => {
    const detector = createCubeFaceDetector();
    const fx = generateE1Fixture(E1_FIXTURE_SPECS[0]!);
    const res = detector.detect(fx.frame);

    expect(res.status === 'detected' || res.status === 'low_confidence').toBe(true);
    expect(res.quad).not.toBeNull();
    expect(res.confidence).toBeGreaterThan(0);
    expect(res.confidence).toBeLessThanOrEqual(1);
    expect(isConvexQuad(res.quad!)).toBe(true);
    expect(isClockwiseQuad(res.quad!)).toBe(true);
    expect(computeHomography(res.quad!)).not.toBeNull();
    expect(polygonIoU(res.quad!, fx.spec.quad)).toBeGreaterThan(0.75);
  });

  it('returns low_confidence (never detected) when two identical cube faces make detection ambiguous', () => {
    const detector = createCubeFaceDetector();
    const res = detector.detect(makeDualCubeFrame());
    expect(res.status).not.toBe('detected');
    if (res.status === 'low_confidence') {
      expect(res.confidence).toBeLessThan(0.62);
      expect(res.message).toMatch(/ambiguous/i);
    }
  });

  it('returns valid conservative DetectionResult statuses across synthetic fixtures without throwing', () => {
    const detector = createCubeFaceDetector();
    for (const spec of E1_FIXTURE_SPECS) {
      const fx = generateE1Fixture(spec);
      const res = detector.detect(fx.frame);
      expect(['detected', 'low_confidence', 'not_detected']).toContain(res.status);
      if (res.quad) {
        expect(isConvexQuad(res.quad)).toBe(true);
        expect(isClockwiseQuad(res.quad)).toBe(true);
      }
    }
  });
});
