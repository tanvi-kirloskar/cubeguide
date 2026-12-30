import type { GrayscaleImage } from './image-ops';
import { validateGrayscaleImage } from './sobel';

/**
 * Pure TypeScript separable Gaussian blur for `GrayscaleImage` luma buffers.
 *
 * Explicit binomial kernel configurations (exact symmetric integer weights,
 * normalized by their exact sum for unit DC gain):
 * - `3x3`: 1D weights `[1, 2, 1]`, sum `4` (2D sum `16`, approx. sigma ~0.85 px).
 * - `5x5`: 1D weights `[1, 4, 6, 4, 1]`, sum `16` (2D sum `256`, approx. sigma ~1.1 px).
 *
 * Separable execution:
 * 1. Horizontal 1D pass into a `Float32Array` intermediate buffer (avoids
 *    double-rounding error between passes).
 * 2. Vertical 1D pass rounded (`Math.round`) and clamped to `[0, 255]` into
 *    a new `Uint8Array` of identical `width x height`.
 *
 * Border policy (`'replicate'`):
 * - Out-of-bounds sample coordinates are clamped to `[0, width - 1]` and
 *   `[0, height - 1]`. This preserves constant regions at image borders and
 *   avoids introducing artificial dark-halo edges before Sobel gradients.
 *
 * Immutability: never modifies `gray.data`.
 */

export type GaussianKernelSize = 3 | 5;
export type GaussianBorderPolicy = 'replicate';

export interface GaussianKernelSpec {
  readonly size: GaussianKernelSize;
  readonly weights: readonly number[];
  readonly sum: number;
  readonly approximateSigma: number;
  readonly borderPolicy: GaussianBorderPolicy;
}

export const GAUSSIAN_KERNELS: Readonly<Record<GaussianKernelSize, GaussianKernelSpec>> = {
  3: {
    size: 3,
    weights: [1, 2, 1],
    sum: 4,
    approximateSigma: 0.85,
    borderPolicy: 'replicate',
  },
  5: {
    size: 5,
    weights: [1, 4, 6, 4, 1],
    sum: 16,
    approximateSigma: 1.1,
    borderPolicy: 'replicate',
  },
};

function assertValidKernelSize(kernelSize: unknown): asserts kernelSize is GaussianKernelSize {
  if (kernelSize !== 3 && kernelSize !== 5) {
    throw new Error(
      `Unsupported Gaussian kernel size: ${String(kernelSize)}. Expected 3 or 5.`,
    );
  }
}

function clampIndex(index: number, maxIndex: number): number {
  if (index < 0) return 0;
  if (index > maxIndex) return maxIndex;
  return index;
}

/**
 * Applies a separable 3x3 or 5x5 Gaussian blur to a `GrayscaleImage`.
 * Input and output dimensions match exactly; the input buffer is never mutated.
 */
export function applyGaussianBlur(
  gray: GrayscaleImage,
  kernelSize: GaussianKernelSize,
): GrayscaleImage {
  const validation = validateGrayscaleImage(gray);
  if (!validation.ok) {
    throw new Error(`Invalid GrayscaleImage: ${validation.errors.join(' ')}`);
  }
  assertValidKernelSize(kernelSize);

  const { width, height, data } = gray;
  const pixelCount = width * height;
  const maxX = width - 1;
  const maxY = height - 1;

  const temp = new Float32Array(pixelCount);
  const out = new Uint8Array(pixelCount);

  if (kernelSize === 3) {
    const invSum = 1 / 4;
    // Horizontal pass: [1, 2, 1] / 4
    for (let y = 0; y < height; y += 1) {
      const row = y * width;
      for (let x = 0; x < width; x += 1) {
        const xm1 = x > 0 ? x - 1 : 0;
        const xp1 = x < maxX ? x + 1 : maxX;
        temp[row + x] = (data[row + xm1]! + 2 * data[row + x]! + data[row + xp1]!) * invSum;
      }
    }
    // Vertical pass: [1, 2, 1] / 4
    for (let y = 0; y < height; y += 1) {
      const row = y * width;
      const rowM1 = (y > 0 ? y - 1 : 0) * width;
      const rowP1 = (y < maxY ? y + 1 : maxY) * width;
      for (let x = 0; x < width; x += 1) {
        const v = (temp[rowM1 + x]! + 2 * temp[row + x]! + temp[rowP1 + x]!) * invSum;
        const rounded = Math.round(v);
        out[row + x] = rounded < 0 ? 0 : rounded > 255 ? 255 : rounded;
      }
    }
  } else {
    const invSum = 1 / 16;
    // Horizontal pass: [1, 4, 6, 4, 1] / 16
    for (let y = 0; y < height; y += 1) {
      const row = y * width;
      for (let x = 0; x < width; x += 1) {
        const xm2 = clampIndex(x - 2, maxX);
        const xm1 = clampIndex(x - 1, maxX);
        const xp1 = clampIndex(x + 1, maxX);
        const xp2 = clampIndex(x + 2, maxX);
        temp[row + x] =
          (data[row + xm2]! +
            4 * data[row + xm1]! +
            6 * data[row + x]! +
            4 * data[row + xp1]! +
            data[row + xp2]!) *
          invSum;
      }
    }
    // Vertical pass: [1, 4, 6, 4, 1] / 16
    for (let y = 0; y < height; y += 1) {
      const row = y * width;
      const rowM2 = clampIndex(y - 2, maxY) * width;
      const rowM1 = clampIndex(y - 1, maxY) * width;
      const rowP1 = clampIndex(y + 1, maxY) * width;
      const rowP2 = clampIndex(y + 2, maxY) * width;
      for (let x = 0; x < width; x += 1) {
        const v =
          (temp[rowM2 + x]! +
            4 * temp[rowM1 + x]! +
            6 * temp[row + x]! +
            4 * temp[rowP1 + x]! +
            temp[rowP2 + x]!) *
          invSum;
        const rounded = Math.round(v);
        out[row + x] = rounded < 0 ? 0 : rounded > 255 ? 255 : rounded;
      }
    }
  }

  return { width, height, data: out };
}
