import { describe, expect, it } from 'vitest';
import {
  applyNonMaximumSuppression,
  validateSobelGradients,
  type SobelGradients,
} from '../../src/vision/detection';

function makeSobel(width: number, height: number): SobelGradients {
  const n = width * height;
  return {
    width,
    height,
    gx: new Int16Array(n),
    gy: new Int16Array(n),
    magnitude: new Float32Array(n),
    borderPolicy: 'zero',
  };
}

describe('Non-Maximum Suppression (NMS)', () => {
  it('retains a local maximum and suppresses neighbors along the horizontal gradient (bin 0)', () => {
    const sobel = makeSobel(5, 5);
    // Horizontal gradient (vertical edge) across x = 1, 2, 3 at y = 2.
    const row = 2 * 5;
    sobel.gx[row + 1] = 50;
    sobel.magnitude[row + 1] = 50;
    sobel.gx[row + 2] = 120;
    sobel.magnitude[row + 2] = 120;
    sobel.gx[row + 3] = 70;
    sobel.magnitude[row + 3] = 70;

    const result = applyNonMaximumSuppression(sobel);

    expect(result.width).toBe(5);
    expect(result.height).toBe(5);
    expect(result.strategy).toBe('quantized_4bin');
    expect(result.borderPolicy).toBe('zero');
    expect(result.directionBins[row + 2]).toBe(0);
    expect(result.magnitude[row + 1]).toBe(0);
    expect(result.magnitude[row + 2]).toBe(120);
    expect(result.magnitude[row + 3]).toBe(0);
  });

  it('retains local maxima and suppresses neighbors across vertical (bin 2) and both diagonals (bins 1 & 3)', () => {
    // Bin 2: vertical gradient (horizontal edge) compares top & bottom.
    const sVert = makeSobel(5, 5);
    for (const [y, val] of [
      [1, 40],
      [2, 100],
      [3, 60],
    ] as const) {
      sVert.gy[y * 5 + 2] = -val; // negative sign must map to the same undirected axis
      sVert.magnitude[y * 5 + 2] = val;
    }
    const rVert = applyNonMaximumSuppression(sVert);
    expect(rVert.directionBins[2 * 5 + 2]).toBe(2);
    expect(rVert.magnitude[1 * 5 + 2]).toBe(0);
    expect(rVert.magnitude[2 * 5 + 2]).toBe(100);
    expect(rVert.magnitude[3 * 5 + 2]).toBe(0);

    // Bin 1: NW-SE diagonal (gx * gy > 0) compares (x-1, y-1) and (x+1, y+1).
    const sDiag1 = makeSobel(5, 5);
    sDiag1.gx[1 * 5 + 1] = 30;
    sDiag1.gy[1 * 5 + 1] = 30;
    sDiag1.magnitude[1 * 5 + 1] = 42;
    sDiag1.gx[2 * 5 + 2] = 80;
    sDiag1.gy[2 * 5 + 2] = 80;
    sDiag1.magnitude[2 * 5 + 2] = 113;
    sDiag1.gx[3 * 5 + 3] = 50;
    sDiag1.gy[3 * 5 + 3] = 50;
    sDiag1.magnitude[3 * 5 + 3] = 71;
    // Strong off-axis neighbor at (3, 1) must NOT suppress (2, 2) under bin 1.
    sDiag1.magnitude[1 * 5 + 3] = 999;

    const rDiag1 = applyNonMaximumSuppression(sDiag1);
    expect(rDiag1.directionBins[2 * 5 + 2]).toBe(1);
    expect(rDiag1.magnitude[1 * 5 + 1]).toBe(0);
    expect(rDiag1.magnitude[2 * 5 + 2]).toBe(113);
    expect(rDiag1.magnitude[3 * 5 + 3]).toBe(0);

    // Bin 3: NE-SW anti-diagonal (gx * gy < 0) compares (x+1, y-1) and (x-1, y+1).
    const sDiag3 = makeSobel(5, 5);
    sDiag3.gx[1 * 5 + 3] = 40;
    sDiag3.gy[1 * 5 + 3] = -40;
    sDiag3.magnitude[1 * 5 + 3] = 56;
    sDiag3.gx[2 * 5 + 2] = 90;
    sDiag3.gy[2 * 5 + 2] = -90;
    sDiag3.magnitude[2 * 5 + 2] = 127;
    sDiag3.gx[3 * 5 + 1] = 60;
    sDiag3.gy[3 * 5 + 1] = -60;
    sDiag3.magnitude[3 * 5 + 1] = 85;
    // Strong off-axis neighbor at (1, 1) must NOT suppress (2, 2) under bin 3.
    sDiag3.magnitude[1 * 5 + 1] = 999;

    const rDiag3 = applyNonMaximumSuppression(sDiag3);
    expect(rDiag3.directionBins[2 * 5 + 2]).toBe(3);
    expect(rDiag3.magnitude[1 * 5 + 3]).toBe(0);
    expect(rDiag3.magnitude[2 * 5 + 2]).toBe(127);
    expect(rDiag3.magnitude[3 * 5 + 1]).toBe(0);
  });

  it('preserves equal-value plateau ridges and leaves zero-magnitude pixels zero', () => {
    const sobel = makeSobel(6, 5);
    const row = 2 * 6;
    sobel.gx[row + 2] = 100;
    sobel.magnitude[row + 2] = 100;
    sobel.gx[row + 3] = 100;
    sobel.magnitude[row + 3] = 100;

    const result = applyNonMaximumSuppression(sobel);
    expect(result.magnitude[row + 2]).toBe(100);
    expect(result.magnitude[row + 3]).toBe(100);
    expect(result.magnitude[row + 1]).toBe(0);
    expect(result.magnitude[row + 4]).toBe(0);
  });

  it('zero-fills the 1-pixel border and handles images smaller than 3x3', () => {
    const sobel = makeSobel(5, 5);
    sobel.gx.fill(100);
    sobel.magnitude.fill(100);
    const result = applyNonMaximumSuppression(sobel);

    for (let x = 0; x < 5; x += 1) {
      expect(result.magnitude[x]).toBe(0);
      expect(result.magnitude[4 * 5 + x]).toBe(0);
    }
    for (let y = 0; y < 5; y += 1) {
      expect(result.magnitude[y * 5]).toBe(0);
      expect(result.magnitude[y * 5 + 4]).toBe(0);
    }

    for (const [w, h] of [
      [1, 1],
      [2, 2],
      [2, 5],
    ] as const) {
      const tiny = makeSobel(w, h);
      tiny.magnitude.fill(50);
      const rTiny = applyNonMaximumSuppression(tiny);
      expect(rTiny.magnitude.every((v) => v === 0)).toBe(true);
    }
  });

  it('validates dimensions and buffers and never mutates input arrays', () => {
    const sobel = makeSobel(5, 5);
    sobel.gx[12] = 80;
    sobel.gy[12] = 20;
    sobel.magnitude[12] = Math.hypot(80, 20);
    const gxSnap = new Int16Array(sobel.gx);
    const gySnap = new Int16Array(sobel.gy);
    const magSnap = new Float32Array(sobel.magnitude);

    expect(validateSobelGradients(sobel).ok).toBe(true);
    applyNonMaximumSuppression(sobel);

    expect(Array.from(sobel.gx)).toEqual(Array.from(gxSnap));
    expect(Array.from(sobel.gy)).toEqual(Array.from(gySnap));
    expect(Array.from(sobel.magnitude)).toEqual(Array.from(magSnap));

    expect(() => applyNonMaximumSuppression(null as unknown as SobelGradients)).toThrow();
    expect(() => applyNonMaximumSuppression({ ...sobel, width: 0 })).toThrow();
    expect(() => applyNonMaximumSuppression({ ...sobel, height: 2.5 })).toThrow();
    expect(() =>
      applyNonMaximumSuppression({ ...sobel, gx: new Int16Array(3) }),
    ).toThrow();
    expect(() =>
      applyNonMaximumSuppression({ ...sobel, gy: new Int16Array(3) }),
    ).toThrow();
    expect(() =>
      applyNonMaximumSuppression({ ...sobel, magnitude: new Float32Array(3) }),
    ).toThrow();
  });
});
