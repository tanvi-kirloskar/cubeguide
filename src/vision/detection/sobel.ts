import type { ValidationResult } from '../../core/validation';
import type { GrayscaleImage } from './image-ops';

/**
 * Pure TypeScript 3x3 Sobel gradient operator operating on `GrayscaleImage`
 * luma buffers (ITU-R BT.601 from `toGrayscale`).
 *
 * Coordinate convention (matches `image-ops.ts`):
 * - Origin (0, 0) at top-left, +x right, +y down.
 * - Pixel index `y * width + x` corresponds to the pixel covering
 *   `[x, x + 1) x [y, y + 1)` with pixel centre `(x + 0.5, y + 0.5)`.
 *
 * Standard 3x3 kernels:
 *   Gx = [-1, 0, +1]    Gy = [-1, -2, -1]
 *        [-2, 0, +2]         [ 0,  0,  0]
 *        [-1, 0, +1]         [+1, +2, +1]
 *
 * - `gx > 0` when intensity increases left -> right.
 * - `gy > 0` when intensity increases top -> bottom.
 * - For 8-bit luma inputs in [0, 255], `gx` and `gy` lie strictly in
 *   [-1020, +1020] (exact fit for `Int16Array`), and `magnitude` lies in
 *   [0, sqrt(1020^2 + 1020^2)] (~1442.50, stored in `Float32Array`).
 *
 * Border policy (`'zero'`):
 * - The 1-pixel outer boundary (`x = 0`, `x = width - 1`, `y = 0`,
 *   `y = height - 1`) is explicitly zero-filled and never read out of bounds.
 * - Images smaller than 3x3 return all-zero typed arrays with `borderPolicy: 'zero'`.
 *
 * Scope note: Sobel only measures local intensity changes. It does not detect
 * cube faces, sticker tiles, contours, or object semantics.
 */

export type SobelBorderPolicy = 'zero';

export interface SobelGradients {
  readonly width: number;
  readonly height: number;
  /** Horizontal gradient Gx in [-1020, +1020], length width * height. */
  readonly gx: Int16Array;
  /** Vertical gradient Gy in [-1020, +1020], length width * height. */
  readonly gy: Int16Array;
  /** Gradient magnitude sqrt(Gx^2 + Gy^2), length width * height. */
  readonly magnitude: Float32Array;
  /** Outer 1-pixel border handling policy. */
  readonly borderPolicy: SobelBorderPolicy;
}

function isPositiveInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value > 0;
}

/** Validates a `GrayscaleImage`'s dimensions and single-channel buffer length. */
export function validateGrayscaleImage(image: GrayscaleImage): ValidationResult<GrayscaleImage> {
  if (typeof image !== 'object' || image === null) {
    return { ok: false, errors: ['GrayscaleImage must be a non-null object.'] };
  }
  const errors: string[] = [];
  if (!isPositiveInteger(image.width)) {
    errors.push(
      `GrayscaleImage.width must be a positive integer, received ${String(image.width)}.`,
    );
  }
  if (!isPositiveInteger(image.height)) {
    errors.push(
      `GrayscaleImage.height must be a positive integer, received ${String(image.height)}.`,
    );
  }
  if (!(image.data instanceof Uint8Array)) {
    errors.push('GrayscaleImage.data must be a Uint8Array.');
  } else if (isPositiveInteger(image.width) && isPositiveInteger(image.height)) {
    const expectedLength = image.width * image.height;
    if (image.data.length !== expectedLength) {
      errors.push(
        `GrayscaleImage.data length (${image.data.length}) does not match width * height (${expectedLength}).`,
      );
    }
  }
  if (errors.length > 0) {
    return { ok: false, errors };
  }
  return { ok: true, value: image };
}

/**
 * Computes 3x3 Sobel gradients (`gx`, `gy`, and Euclidean `magnitude`) from a
 * validated `GrayscaleImage` without mutating the input buffer.
 */
export function computeSobelGradients(gray: GrayscaleImage): SobelGradients {
  const validation = validateGrayscaleImage(gray);
  if (!validation.ok) {
    throw new Error(`Invalid GrayscaleImage: ${validation.errors.join(' ')}`);
  }

  const { width, height, data } = gray;
  const pixelCount = width * height;
  // Typed arrays are zero-initialized, satisfying the 1-px zero-border policy.
  const gx = new Int16Array(pixelCount);
  const gy = new Int16Array(pixelCount);
  const magnitude = new Float32Array(pixelCount);

  if (width < 3 || height < 3) {
    return { width, height, gx, gy, magnitude, borderPolicy: 'zero' };
  }

  const lastRow = height - 1;
  const lastCol = width - 1;

  for (let y = 1; y < lastRow; y += 1) {
    const rowMid = y * width;
    const rowTop = rowMid - width;
    const rowBot = rowMid + width;

    for (let x = 1; x < lastCol; x += 1) {
      const p00 = data[rowTop + x - 1]!;
      const p01 = data[rowTop + x]!;
      const p02 = data[rowTop + x + 1]!;
      const p10 = data[rowMid + x - 1]!;
      const p12 = data[rowMid + x + 1]!;
      const p20 = data[rowBot + x - 1]!;
      const p21 = data[rowBot + x]!;
      const p22 = data[rowBot + x + 1]!;

      const sx = p02 - p00 + 2 * (p12 - p10) + (p22 - p20);
      const sy = p20 - p00 + 2 * (p21 - p01) + (p22 - p02);

      const idx = rowMid + x;
      gx[idx] = sx;
      gy[idx] = sy;
      magnitude[idx] = Math.sqrt(sx * sx + sy * sy);
    }
  }

  return { width, height, gx, gy, magnitude, borderPolicy: 'zero' };
}
