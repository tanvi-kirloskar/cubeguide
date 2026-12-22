import { describe, expect, it } from 'vitest';
import { validatePoint2D, validateQuad, validateRGBColor } from '../../src/core';
import catalog from '../fixtures/synthetic/catalog.json';
import {
  DEFAULT_SYNTHETIC_PALETTE,
  E1_FIXTURE_SPECS,
  E2_FIXTURE_SPECS,
  generateAllE1Fixtures,
  generateAllE2Fixtures,
  generateE1Fixture,
} from '../fixtures/synthetic/generator';

function sampleLumaStats(data: Uint8ClampedArray): {
  mean: number;
  range: number;
} {
  let sum = 0;
  let min = 255;
  let max = 0;
  const pixels = data.length / 4;
  for (let i = 0; i < data.length; i += 4) {
    const luma = 0.299 * data[i]! + 0.587 * data[i + 1]! + 0.114 * data[i + 2]!;
    sum += luma;
    if (luma < min) min = luma;
    if (luma > max) max = luma;
  }
  return { mean: sum / pixels, range: max - min };
}

function getPixelRGB(
  data: Uint8ClampedArray,
  width: number,
  x: number,
  y: number,
): { r: number; g: number; b: number } {
  const idx = (Math.floor(y) * width + Math.floor(x)) * 4;
  return { r: data[idx]!, g: data[idx + 1]!, b: data[idx + 2]! };
}

function maxHorizontalGradient(
  data: Uint8ClampedArray,
  width: number,
  height: number,
): number {
  let maxGrad = 0;
  for (let y = 0; y < height; y += 1) {
    for (let x = 1; x < width; x += 1) {
      const i0 = (y * width + x - 1) * 4;
      const i1 = (y * width + x) * 4;
      const l0 = 0.299 * data[i0]! + 0.587 * data[i0 + 1]! + 0.114 * data[i0 + 2]!;
      const l1 = 0.299 * data[i1]! + 0.587 * data[i1 + 1]! + 0.114 * data[i1 + 2]!;
      const grad = Math.abs(l1 - l0);
      if (grad > maxGrad) maxGrad = grad;
    }
  }
  return maxGrad;
}

describe('synthetic fixture catalog integrity', () => {
  it('labels catalog and every fixture as synthetic and matches generator IDs', () => {
    expect(catalog.synthetic).toBe(true);
    expect(catalog.e1Fixtures.map((f) => f.id)).toEqual(
      E1_FIXTURE_SPECS.map((f) => f.id),
    );
    expect(catalog.e2Fixtures.map((f) => f.id)).toEqual(
      E2_FIXTURE_SPECS.map((f) => f.id),
    );
  });

  it('covers all required E1 and E2 fixture categories', () => {
    const e1Categories = new Set(E1_FIXTURE_SPECS.map((s) => s.category));
    expect(e1Categories).toEqual(
      new Set([
        'front-facing',
        'perspective',
        'rotation',
        'lighting',
        'occlusion',
        'noise',
        'ambiguous-boundary',
        'scale-translation',
        'blur',
        'outliers',
        'stickerless',
      ]),
    );

    const e2Categories = new Set(E2_FIXTURE_SPECS.map((s) => s.category));
    expect(e2Categories).toEqual(new Set(['layout', 'illumination-shift']));
  });
});

describe('synthetic E1 fixtures', () => {
  it('generates valid RGBA ImageFrames, ground-truth quads, and 9 sticker centres', () => {
    const fixtures = generateAllE1Fixtures();
    expect(fixtures).toHaveLength(14);

    for (const fixture of fixtures) {
      expect(fixture.spec.synthetic).toBe(true);
      expect(fixture.spec.stickers).toHaveLength(9);
      expect(validateQuad(fixture.spec.quad).ok).toBe(true);
      expect(fixture.stickerCentersPx).toHaveLength(9);
      for (const center of fixture.stickerCentersPx) {
        expect(validatePoint2D(center).ok).toBe(true);
        expect(center.x).toBeGreaterThanOrEqual(0);
        expect(center.x).toBeLessThan(fixture.frame.width);
        expect(center.y).toBeGreaterThanOrEqual(0);
        expect(center.y).toBeLessThan(fixture.frame.height);
      }
      expect(fixture.frame.data.length).toBe(
        fixture.frame.width * fixture.frame.height * 4,
      );
      expect(fixture.frame.sourceId).toBe(fixture.spec.id);
    }
  });

  it('is byte-for-byte deterministic including seeded noise fixtures', () => {
    const noisySpec = E1_FIXTURE_SPECS.find((s) => s.id === 'SYN-E1-009');
    expect(noisySpec).toBeDefined();
    const runA = generateE1Fixture(noisySpec!);
    const runB = generateE1Fixture(noisySpec!);
    expect(Array.from(runA.frame.data)).toEqual(Array.from(runB.frame.data));
  });

  it('reflects low-light darkening, occlusion, glare, and distractor rendering', () => {
    const baseline = generateE1Fixture(
      E1_FIXTURE_SPECS.find((s) => s.id === 'SYN-E1-001')!,
    );
    const lowLight = generateE1Fixture(
      E1_FIXTURE_SPECS.find((s) => s.id === 'SYN-E1-006')!,
    );
    const occluded = generateE1Fixture(
      E1_FIXTURE_SPECS.find((s) => s.id === 'SYN-E1-008')!,
    );
    const distractor = generateE1Fixture(
      E1_FIXTURE_SPECS.find((s) => s.id === 'SYN-E1-010')!,
    );

    const baselineStats = sampleLumaStats(baseline.frame.data);
    const lowLightStats = sampleLumaStats(lowLight.frame.data);
    expect(lowLightStats.mean).toBeLessThan(baselineStats.mean);
    expect(lowLightStats.range).toBeLessThan(baselineStats.range);

    // Bottom-right corner of baseline quad (225, 185) should be overwritten by occluder colour.
    expect(getPixelRGB(occluded.frame.data, occluded.frame.width, 225, 185)).toEqual({
      r: 176,
      g: 138,
      b: 112,
    });

    // Distractor rectangle region should contain bright neutral grey.
    expect(
      getPixelRGB(distractor.frame.data, distractor.frame.width, 240, 100),
    ).toEqual({
      r: 235,
      g: 235,
      b: 235,
    });
  });

  it('verifies scale/translation, blur, outlier squares, and stickerless gap-free boundary', () => {
    const baseline = generateE1Fixture(
      E1_FIXTURE_SPECS.find((s) => s.id === 'SYN-E1-001')!,
    );
    const scaled = generateE1Fixture(
      E1_FIXTURE_SPECS.find((s) => s.id === 'SYN-E1-011')!,
    );
    const blurred = generateE1Fixture(
      E1_FIXTURE_SPECS.find((s) => s.id === 'SYN-E1-012')!,
    );
    const outliers = generateE1Fixture(
      E1_FIXTURE_SPECS.find((s) => s.id === 'SYN-E1-013')!,
    );
    const stickerless = generateE1Fixture(
      E1_FIXTURE_SPECS.find((s) => s.id === 'SYN-E1-014')!,
    );

    // Off-centre smaller face stays in upper-left quadrant.
    expect(scaled.stickerCentersPx[4].x).toBeLessThan(80);
    expect(scaled.stickerCentersPx[4].y).toBeLessThan(80);

    // Box blur reduces peak horizontal luminance edge gradient relative to sharp baseline.
    expect(
      maxHorizontalGradient(blurred.frame.data, blurred.frame.width, blurred.frame.height),
    ).toBeLessThan(
      maxHorizontalGradient(baseline.frame.data, baseline.frame.width, baseline.frame.height),
    );

    // Outlier sticker squares render at their declared background coordinates.
    expect(getPixelRGB(outliers.frame.data, outliers.frame.width, 35, 55)).toEqual(
      DEFAULT_SYNTHETIC_PALETTE.red,
    );
    expect(getPixelRGB(outliers.frame.data, outliers.frame.width, 270, 90)).toEqual(
      DEFAULT_SYNTHETIC_PALETTE.blue,
    );
    expect(getPixelRGB(outliers.frame.data, outliers.frame.width, 265, 170)).toEqual(
      DEFAULT_SYNTHETIC_PALETTE.yellow,
    );

    // Stickerless face has no dark inter-sticker gap between col 0 ('white') and col 1 ('red').
    // Border sits around x = 90 + 140/3 ≈ 136.7; verify no dark gap pixel appears on row 0 centre.
    const row0Y = stickerless.stickerCentersPx[0].y;
    const leftOfBoundary = getPixelRGB(
      stickerless.frame.data,
      stickerless.frame.width,
      135,
      row0Y,
    );
    const rightOfBoundary = getPixelRGB(
      stickerless.frame.data,
      stickerless.frame.width,
      138,
      row0Y,
    );
    expect(leftOfBoundary).toEqual(DEFAULT_SYNTHETIC_PALETTE.white);
    expect(rightOfBoundary).toEqual(DEFAULT_SYNTHETIC_PALETTE.red);
  });
});

describe('synthetic E2 fixtures', () => {
  it('generates valid 9-sticker layouts and RGB ground truth under illumination shifts', () => {
    const fixtures = generateAllE2Fixtures();
    expect(fixtures).toHaveLength(6);

    for (const fixture of fixtures) {
      expect(fixture.spec.synthetic).toBe(true);
      expect(fixture.spec.stickers).toHaveLength(9);
      expect(fixture.expectedStickerRGBs).toHaveLength(9);
      expect(fixture.stickerCentersPx).toHaveLength(9);
      expect(fixture.frame.data.length).toBe(
        fixture.frame.width * fixture.frame.height * 4,
      );

      for (const rgb of fixture.expectedStickerRGBs) {
        expect(validateRGBColor(rgb).ok).toBe(true);
      }
    }

    // Standard fixture centre pixel matches its expected nominal RGB.
    const standard = fixtures[0]!;
    const center = standard.stickerCentersPx[4]!;
    expect(
      getPixelRGB(standard.frame.data, standard.frame.width, center.x, center.y),
    ).toEqual(standard.expectedStickerRGBs[4]);

    // Warm shift boosts red relative to blue compared to neutral fixture.
    const warm = fixtures.find((f) => f.spec.id === 'SYN-E2-004')!;
    const cool = fixtures.find((f) => f.spec.id === 'SYN-E2-005')!;
    expect(warm.expectedStickerRGBs[0].r).toBeGreaterThan(
      cool.expectedStickerRGBs[0].r,
    );
    expect(cool.expectedStickerRGBs[0].b).toBeGreaterThan(
      warm.expectedStickerRGBs[0].b,
    );
  });
});
