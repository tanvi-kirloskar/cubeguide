import { describe, expect, it } from 'vitest';
import {
  applyGaussianBlur,
  GAUSSIAN_KERNELS,
  type GaussianKernelSize,
  type GrayscaleImage,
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

function naive2DGaussian(gray: GrayscaleImage, size: GaussianKernelSize): Uint8Array {
  const spec = GAUSSIAN_KERNELS[size];
  const radius = Math.floor(size / 2);
  const wSum2D = spec.sum * spec.sum;
  const out = new Uint8Array(gray.width * gray.height);

  for (let y = 0; y < gray.height; y += 1) {
    for (let x = 0; x < gray.width; x += 1) {
      let acc = 0;
      for (let ky = -radius; ky <= radius; ky += 1) {
        const sy = Math.min(gray.height - 1, Math.max(0, y + ky));
        const wy = spec.weights[ky + radius]!;
        for (let kx = -radius; kx <= radius; kx += 1) {
          const sx = Math.min(gray.width - 1, Math.max(0, x + kx));
          const wx = spec.weights[kx + radius]!;
          acc += gray.data[sy * gray.width + sx]! * wy * wx;
        }
      }
      out[y * gray.width + x] = Math.round(acc / wSum2D);
    }
  }
  return out;
}

describe('Separable Gaussian blur', () => {
  it('preserves uniform grayscale images identically across interior and borders', () => {
    for (const kernelSize of [3, 5] as const) {
      for (const value of [0, 73, 128, 255]) {
        const gray = makeGrayscale(8, 6, () => value);
        const blurred = applyGaussianBlur(gray, kernelSize);

        expect(blurred.width).toBe(8);
        expect(blurred.height).toBe(6);
        expect(blurred.data).toBeInstanceOf(Uint8Array);
        expect(blurred.data.every((px) => px === value)).toBe(true);
      }
    }
  });

  it('produces the exact normalized 2D binomial impulse response for 3x3 and 5x5', () => {
    const impulse = makeGrayscale(9, 9, (x, y) => (x === 4 && y === 4 ? 255 : 0));

    const b3 = applyGaussianBlur(impulse, 3);
    expect(b3.data[4 * 9 + 4]).toBe(Math.round((4 / 16) * 255)); // 64
    expect(b3.data[3 * 9 + 4]).toBe(Math.round((2 / 16) * 255)); // 32
    expect(b3.data[5 * 9 + 4]).toBe(Math.round((2 / 16) * 255));
    expect(b3.data[4 * 9 + 3]).toBe(Math.round((2 / 16) * 255));
    expect(b3.data[4 * 9 + 5]).toBe(Math.round((2 / 16) * 255));
    expect(b3.data[3 * 9 + 3]).toBe(Math.round((1 / 16) * 255)); // 16
    expect(b3.data[3 * 9 + 5]).toBe(Math.round((1 / 16) * 255));
    expect(b3.data[5 * 9 + 3]).toBe(Math.round((1 / 16) * 255));
    expect(b3.data[5 * 9 + 5]).toBe(Math.round((1 / 16) * 255));
    // Strictly zero outside radius 1.
    expect(b3.data[2 * 9 + 4]).toBe(0);
    expect(b3.data[4 * 9 + 6]).toBe(0);

    const b5 = applyGaussianBlur(impulse, 5);
    expect(b5.data[4 * 9 + 4]).toBe(Math.round((36 / 256) * 255)); // 36
    expect(b5.data[3 * 9 + 4]).toBe(Math.round((24 / 256) * 255)); // 24
    expect(b5.data[2 * 9 + 4]).toBe(Math.round((6 / 256) * 255)); // 6
    expect(b5.data[2 * 9 + 2]).toBe(Math.round((1 / 256) * 255)); // 1
    // Strictly zero outside radius 2.
    expect(b5.data[1 * 9 + 4]).toBe(0);
    expect(b5.data[4 * 9 + 7]).toBe(0);

    // Total mass stays close to the input impulse (255) within integer rounding.
    const sum3 = b3.data.reduce((a, b) => a + b, 0);
    const sum5 = b5.data.reduce((a, b) => a + b, 0);
    expect(Math.abs(sum3 - 255)).toBeLessThanOrEqual(4);
    expect(Math.abs(sum5 - 255)).toBeLessThanOrEqual(12);
  });

  it('maintains horizontal, vertical, and diagonal symmetry and matches naive 2D convolution', () => {
    const impulse = makeGrayscale(9, 9, (x, y) => (x === 4 && y === 4 ? 255 : 0));

    for (const kernelSize of [3, 5] as const) {
      const blurred = applyGaussianBlur(impulse, kernelSize);
      for (let y = 0; y < 9; y += 1) {
        for (let x = 0; x < 9; x += 1) {
          const val = blurred.data[y * 9 + x];
          expect(blurred.data[y * 9 + (8 - x)]).toBe(val); // horizontal mirror
          expect(blurred.data[(8 - y) * 9 + x]).toBe(val); // vertical mirror
          expect(blurred.data[x * 9 + y]).toBe(val); // transpose / diagonal symmetry
        }
      }
    }

    // Asymmetric pattern verified byte-for-byte against direct 2D convolution.
    const pattern = makeGrayscale(7, 6, (x, y) => (x * 37 + y * 53 + (x === 2 ? 90 : 0)) % 256);
    for (const kernelSize of [3, 5] as const) {
      const sep = applyGaussianBlur(pattern, kernelSize);
      const ref = naive2DGaussian(pattern, kernelSize);
      expect(Array.from(sep.data)).toEqual(Array.from(ref));
    }
  });

  it('applies replicate border clamping consistently including on tiny images', () => {
    // Corner impulse at (0, 0): replicate clamping weights (1+2)*1/4 = 3/4 per axis -> 9/16 * 255 = 143.
    const corner = makeGrayscale(5, 5, (x, y) => (x === 0 && y === 0 ? 255 : 0));
    const c3 = applyGaussianBlur(corner, 3);
    expect(c3.data[0]).toBe(Math.round((9 / 16) * 255)); // 143
    expect(c3.data[1]).toBe(Math.round((3 / 16) * 255)); // 48
    expect(c3.data[5]).toBe(Math.round((3 / 16) * 255)); // 48

    // Vertical stripe: replicate top/bottom borders must keep every row identical.
    const stripe = makeGrayscale(6, 5, (x) => (x === 0 ? 200 : 40));
    for (const kernelSize of [3, 5] as const) {
      const blurred = applyGaussianBlur(stripe, kernelSize);
      for (let y = 1; y < 5; y += 1) {
        for (let x = 0; x < 6; x += 1) {
          expect(blurred.data[y * 6 + x]).toBe(blurred.data[x]);
        }
      }
    }

    // Small images (< kernel size) stay exact-sized and match naive 2D replicate convolution.
    for (const [w, h] of [
      [1, 1],
      [2, 2],
      [1, 5],
      [5, 1],
    ] as const) {
      const tiny = makeGrayscale(w, h, (x, y) => (x * 80 + y * 50) % 256);
      for (const kernelSize of [3, 5] as const) {
        const blurred = applyGaussianBlur(tiny, kernelSize);
        expect(blurred.width).toBe(w);
        expect(blurred.height).toBe(h);
        expect(Array.from(blurred.data)).toEqual(Array.from(naive2DGaussian(tiny, kernelSize)));
      }
    }
  });

  it('rejects invalid images, invalid kernel sizes, and never mutates the input buffer', () => {
    const valid = makeGrayscale(6, 6, (x, y) => (x + y) * 15);
    const snapshot = new Uint8Array(valid.data);

    applyGaussianBlur(valid, 3);
    applyGaussianBlur(valid, 5);
    expect(Array.from(valid.data)).toEqual(Array.from(snapshot));

    expect(() => applyGaussianBlur(null as unknown as GrayscaleImage, 3)).toThrow();
    expect(() => applyGaussianBlur(undefined as unknown as GrayscaleImage, 5)).toThrow();
    expect(() => applyGaussianBlur({ ...valid, width: 0 }, 3)).toThrow();
    expect(() => applyGaussianBlur({ ...valid, height: -2 }, 3)).toThrow();
    expect(() => applyGaussianBlur({ ...valid, width: 2.5 }, 3)).toThrow();
    expect(() => applyGaussianBlur({ ...valid, data: new Uint8Array(10) }, 3)).toThrow();
    expect(() =>
      applyGaussianBlur(
        {
          width: 6,
          height: 6,
          data: new Uint8ClampedArray(36) as unknown as Uint8Array,
        },
        3,
      ),
    ).toThrow();
    expect(() => applyGaussianBlur(valid, 1 as GaussianKernelSize)).toThrow();
    expect(() => applyGaussianBlur(valid, 4 as GaussianKernelSize)).toThrow();
    expect(() => applyGaussianBlur(valid, 7 as GaussianKernelSize)).toThrow();
    expect(() => applyGaussianBlur(valid, Number.NaN as GaussianKernelSize)).toThrow();
  });
});
