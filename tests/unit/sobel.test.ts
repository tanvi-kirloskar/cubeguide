import { describe, expect, it } from 'vitest';
import {
  computeSobelGradients,
  toGrayscale,
  validateGrayscaleImage,
  type GrayscaleImage,
  type ImageFrame,
} from '../../src/vision/detection';

function makeGrayscale(
  width: number,
  height: number,
  pixelFn: (x: number, y: number) => number,
): GrayscaleImage {
  const data = new Uint8Array(width * height);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      data[y * width + x] = pixelFn(x, y);
    }
  }
  return { width, height, data };
}

describe('Sobel gradient operator', () => {
  it('returns strictly zero gradients and magnitude for a uniform grayscale image', () => {
    const gray = makeGrayscale(6, 5, () => 128);
    const result = computeSobelGradients(gray);

    expect(result.width).toBe(6);
    expect(result.height).toBe(5);
    expect(result.borderPolicy).toBe('zero');
    expect(result.gx).toBeInstanceOf(Int16Array);
    expect(result.gy).toBeInstanceOf(Int16Array);
    expect(result.magnitude).toBeInstanceOf(Float32Array);
    expect(result.gx.length).toBe(30);
    expect(result.gy.length).toBe(30);
    expect(result.magnitude.length).toBe(30);
    expect(result.gx.every((v) => v === 0)).toBe(true);
    expect(result.gy.every((v) => v === 0)).toBe(true);
    expect(result.magnitude.every((v) => v === 0)).toBe(true);
  });

  it('produces strong horizontal gradient Gx and zero Gy on a vertical brightness transition', () => {
    // Dark left (0) -> bright right (100) at x = 3.
    const gray = makeGrayscale(6, 5, (x) => (x < 3 ? 0 : 100));
    const result = computeSobelGradients(gray);

    // At x = 2 and x = 3 (adjacent to the step), left col is 0 and right col is 100.
    // Gx = (100 - 0) + 2*(100 - 0) + (100 - 0) = +400, Gy = 0.
    for (let y = 1; y < 4; y += 1) {
      for (const x of [2, 3]) {
        const idx = y * 6 + x;
        expect(result.gx[idx]).toBe(400);
        expect(result.gy[idx]).toBe(0);
        expect(result.magnitude[idx]).toBeCloseTo(400, 5);
      }
      // Pixels away from the step have zero gradient.
      expect(result.magnitude[y * 6 + 1]).toBe(0);
      expect(result.magnitude[y * 6 + 4]).toBe(0);
    }

    // Reversed transition (bright left -> dark right) yields negative Gx = -400.
    const reversed = computeSobelGradients(makeGrayscale(6, 5, (x) => (x < 3 ? 100 : 0)));
    expect(reversed.gx[2 * 6 + 2]).toBe(-400);
    expect(reversed.gy[2 * 6 + 2]).toBe(0);
    expect(reversed.magnitude[2 * 6 + 2]).toBeCloseTo(400, 5);
  });

  it('produces strong vertical gradient Gy and zero Gx on a horizontal brightness transition', () => {
    // Dark top (0) -> bright bottom (100) at y = 3.
    const gray = makeGrayscale(5, 6, (_x, y) => (y < 3 ? 0 : 100));
    const result = computeSobelGradients(gray);

    for (let x = 1; x < 4; x += 1) {
      for (const y of [2, 3]) {
        const idx = y * 5 + x;
        expect(result.gx[idx]).toBe(0);
        expect(result.gy[idx]).toBe(400);
        expect(result.magnitude[idx]).toBeCloseTo(400, 5);
      }
      expect(result.magnitude[1 * 5 + x]).toBe(0);
      expect(result.magnitude[4 * 5 + x]).toBe(0);
    }

    // Reversed transition (bright top -> dark bottom) yields negative Gy = -400.
    const reversed = computeSobelGradients(makeGrayscale(5, 6, (_x, y) => (y < 3 ? 100 : 0)));
    expect(reversed.gx[2 * 5 + 2]).toBe(0);
    expect(reversed.gy[2 * 5 + 2]).toBe(-400);
    expect(reversed.magnitude[2 * 5 + 2]).toBeCloseTo(400, 5);
  });

  it('matches analytical Gx, Gy, and magnitude on a linear diagonal ramp and diagonal step', () => {
    // Linear ramp: I(x, y) = 20*x + 15*y -> exact Sobel: Gx = 8*20 = 160, Gy = 8*15 = 120, mag = 200.
    const ramp = makeGrayscale(5, 5, (x, y) => 20 * x + 15 * y);
    const rampRes = computeSobelGradients(ramp);
    for (let y = 1; y < 4; y += 1) {
      for (let x = 1; x < 4; x += 1) {
        const idx = y * 5 + x;
        expect(rampRes.gx[idx]).toBe(160);
        expect(rampRes.gy[idx]).toBe(120);
        expect(rampRes.magnitude[idx]).toBeCloseTo(200, 5);
      }
    }

    // Diagonal step edge: I(x, y) = 255 if x + y >= 4 else 0.
    const step = makeGrayscale(5, 5, (x, y) => (x + y >= 4 ? 255 : 0));
    const stepRes = computeSobelGradients(step);
    const centerIdx = 2 * 5 + 2;
    // Around (2, 2): TL=0, T=0, TR=255, L=0, R=255, BL=255, B=255, BR=255.
    // Gx = (255 - 0) + 2*(255 - 0) + (255 - 255) = 765
    // Gy = (255 - 0) + 2*(255 - 0) + (255 - 255) = 765
    expect(stepRes.gx[centerIdx]).toBe(765);
    expect(stepRes.gy[centerIdx]).toBe(765);
    expect(stepRes.magnitude[centerIdx]).toBeCloseTo(Math.hypot(765, 765), 3);
  });

  it('zero-fills the 1-pixel image boundary and handles images smaller than 3x3', () => {
    // High-contrast checkerboard maximizes interior gradients while borders must remain strictly 0.
    const checker = makeGrayscale(7, 6, (x, y) => ((x + y) % 2 === 0 ? 0 : 255));
    const result = computeSobelGradients(checker);

    for (let x = 0; x < 7; x += 1) {
      expect(result.gx[x]).toBe(0);
      expect(result.gy[x]).toBe(0);
      expect(result.magnitude[x]).toBe(0);
      const botIdx = 5 * 7 + x;
      expect(result.gx[botIdx]).toBe(0);
      expect(result.gy[botIdx]).toBe(0);
      expect(result.magnitude[botIdx]).toBe(0);
    }
    for (let y = 0; y < 6; y += 1) {
      const leftIdx = y * 7;
      const rightIdx = y * 7 + 6;
      expect(result.gx[leftIdx]).toBe(0);
      expect(result.gy[leftIdx]).toBe(0);
      expect(result.magnitude[leftIdx]).toBe(0);
      expect(result.gx[rightIdx]).toBe(0);
      expect(result.gy[rightIdx]).toBe(0);
      expect(result.magnitude[rightIdx]).toBe(0);
    }

    // Small images (< 3 in either dimension) return all zeros safely.
    for (const [w, h] of [
      [1, 1],
      [2, 2],
      [2, 5],
      [5, 2],
    ] as const) {
      const small = computeSobelGradients(makeGrayscale(w, h, () => 255));
      expect(small.borderPolicy).toBe('zero');
      expect(small.gx.length).toBe(w * h);
      expect(small.magnitude.every((v) => v === 0)).toBe(true);
    }
  });

  it('handles maximum 8-bit contrast without Int16 overflow', () => {
    const vertical = makeGrayscale(4, 3, (x) => (x < 2 ? 0 : 255));
    const vRes = computeSobelGradients(vertical);
    expect(vRes.gx[1 * 4 + 1]).toBe(1020);
    expect(vRes.magnitude[1 * 4 + 1]).toBeCloseTo(1020, 4);

    const horizontal = makeGrayscale(3, 4, (_x, y) => (y < 2 ? 255 : 0));
    const hRes = computeSobelGradients(horizontal);
    expect(hRes.gy[1 * 3 + 1]).toBe(-1020);
    expect(hRes.magnitude[1 * 3 + 1]).toBeCloseTo(1020, 4);
  });

  it('rejects invalid dimensions, malformed buffers, and null/undefined inputs', () => {
    const valid = makeGrayscale(4, 4, () => 10);
    expect(validateGrayscaleImage(valid).ok).toBe(true);

    expect(validateGrayscaleImage(null as unknown as GrayscaleImage).ok).toBe(false);
    expect(validateGrayscaleImage(undefined as unknown as GrayscaleImage).ok).toBe(false);
    expect(validateGrayscaleImage({ ...valid, width: 0 }).ok).toBe(false);
    expect(validateGrayscaleImage({ ...valid, height: -3 }).ok).toBe(false);
    expect(validateGrayscaleImage({ ...valid, width: 3.5 }).ok).toBe(false);
    expect(validateGrayscaleImage({ ...valid, data: new Uint8Array(15) }).ok).toBe(false);
    expect(
      validateGrayscaleImage({
        width: 4,
        height: 4,
        data: new Uint8ClampedArray(16) as unknown as Uint8Array,
      }).ok,
    ).toBe(false);

    expect(() => computeSobelGradients({ ...valid, width: 0 })).toThrow();
    expect(() => computeSobelGradients({ ...valid, data: new Uint8Array(4) })).toThrow();
    expect(() => computeSobelGradients(null as unknown as GrayscaleImage)).toThrow();
  });

  it('never mutates the input GrayscaleImage buffer and integrates directly with toGrayscale', () => {
    const data = new Uint8ClampedArray(5 * 5 * 4);
    for (let y = 0; y < 5; y += 1) {
      for (let x = 0; x < 5; x += 1) {
        const o = (y * 5 + x) * 4;
        data[o] = x < 2 ? 255 : 0; // red on left -> BT.601 luma ~76
        data[o + 1] = x < 2 ? 0 : 255; // green on right -> BT.601 luma ~150
        data[o + 2] = 0;
        data[o + 3] = 255;
      }
    }
    const frame: ImageFrame = { width: 5, height: 5, data, timestampMs: 0 };
    const gray = toGrayscale(frame);
    const snapshot = new Uint8Array(gray.data);

    const result = computeSobelGradients(gray);

    expect(Array.from(gray.data)).toEqual(Array.from(snapshot));
    // Step from ~76 (left) to ~150 (right): Gx = 4 * (150 - 76) = 296.
    expect(result.gx[2 * 5 + 1]).toBe(296);
    expect(result.gy[2 * 5 + 1]).toBe(0);
    expect(result.magnitude[2 * 5 + 1]).toBeCloseTo(296, 4);
  });
});
