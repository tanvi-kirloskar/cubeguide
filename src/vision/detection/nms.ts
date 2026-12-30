import type { ValidationResult } from '../../core/validation';
import type { SobelGradients } from './sobel';

/**
 * Pure TypeScript Non-Maximum Suppression (NMS) operating on `SobelGradients`.
 *
 * Direction quantization strategy (`'quantized_4bin'`):
 * Uses exact slope comparisons against tan(22.5°) = sqrt(2) - 1 and
 * tan(67.5°) = sqrt(2) + 1 (zero `atan2` calls) in image coordinates
 * (`+x` right, `+y` down):
 * - Bin 0 (E-W / horizontal gradient, vertical edge):
 *     `|gy| <= |gx| * (sqrt(2) - 1)` -> compares `(x - 1, y)` and `(x + 1, y)`.
 * - Bin 2 (N-S / vertical gradient, horizontal edge):
 *     `|gy| >= |gx| * (sqrt(2) + 1)` -> compares `(x, y - 1)` and `(x, y + 1)`.
 * - Bin 1 (NW-SE / diagonal, `gx * gy >= 0`):
 *     compares `(x - 1, y - 1)` and `(x + 1, y + 1)`.
 * - Bin 3 (NE-SW / anti-diagonal, `gx * gy < 0`):
 *     compares `(x + 1, y - 1)` and `(x - 1, y + 1)`.
 *
 * Retention rule (plateau-preserving):
 * A pixel with `magnitude > 0` is retained iff `mag >= neighbor1 && mag >= neighbor2`.
 * Using `>=` prevents flat 2-pixel ridges from disappearing completely.
 *
 * Border policy (`'zero'`):
 * Outer 1-pixel ring (`x = 0`, `x = width - 1`, `y = 0`, `y = height - 1`) is
 * zero-filled, matching `SobelGradients`. Images smaller than 3x3 return all zeros.
 *
 * Immutability: never mutates the input `SobelGradients` typed arrays.
 */

export type NmsStrategy = 'quantized_4bin';
export type NmsBorderPolicy = 'zero';

export interface NmsResult {
  readonly width: number;
  readonly height: number;
  /** Suppressed gradient magnitude map (non-maxima zeroed), length width * height. */
  readonly magnitude: Float32Array;
  /** Diagnostic quantized direction bin (0=E-W, 1=NW-SE, 2=N-S, 3=NE-SW). */
  readonly directionBins: Uint8Array;
  readonly strategy: NmsStrategy;
  readonly borderPolicy: NmsBorderPolicy;
}

const TAN_22_5 = Math.SQRT2 - 1;
const TAN_67_5 = Math.SQRT2 + 1;

function isPositiveInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value > 0;
}

/** Validates a `SobelGradients` bundle's dimensions and typed-array buffers. */
export function validateSobelGradients(sobel: SobelGradients): ValidationResult<SobelGradients> {
  if (typeof sobel !== 'object' || sobel === null) {
    return { ok: false, errors: ['SobelGradients must be a non-null object.'] };
  }
  const errors: string[] = [];
  if (!isPositiveInteger(sobel.width)) {
    errors.push(
      `SobelGradients.width must be a positive integer, received ${String(sobel.width)}.`,
    );
  }
  if (!isPositiveInteger(sobel.height)) {
    errors.push(
      `SobelGradients.height must be a positive integer, received ${String(sobel.height)}.`,
    );
  }
  const expectedLength =
    isPositiveInteger(sobel.width) && isPositiveInteger(sobel.height)
      ? sobel.width * sobel.height
      : null;

  if (!(sobel.gx instanceof Int16Array)) {
    errors.push('SobelGradients.gx must be an Int16Array.');
  } else if (expectedLength !== null && sobel.gx.length !== expectedLength) {
    errors.push(
      `SobelGradients.gx length (${sobel.gx.length}) does not match width * height (${expectedLength}).`,
    );
  }

  if (!(sobel.gy instanceof Int16Array)) {
    errors.push('SobelGradients.gy must be an Int16Array.');
  } else if (expectedLength !== null && sobel.gy.length !== expectedLength) {
    errors.push(
      `SobelGradients.gy length (${sobel.gy.length}) does not match width * height (${expectedLength}).`,
    );
  }

  if (!(sobel.magnitude instanceof Float32Array)) {
    errors.push('SobelGradients.magnitude must be a Float32Array.');
  } else if (expectedLength !== null && sobel.magnitude.length !== expectedLength) {
    errors.push(
      `SobelGradients.magnitude length (${sobel.magnitude.length}) does not match width * height (${expectedLength}).`,
    );
  }

  if (errors.length > 0) {
    return { ok: false, errors };
  }
  return { ok: true, value: sobel };
}

/**
 * Applies 4-bin quantized Non-Maximum Suppression along the Sobel gradient
 * direction without mutating the input arrays.
 */
export function applyNonMaximumSuppression(sobel: SobelGradients): NmsResult {
  const validation = validateSobelGradients(sobel);
  if (!validation.ok) {
    throw new Error(`Invalid SobelGradients: ${validation.errors.join(' ')}`);
  }

  const { width, height, gx, gy, magnitude } = sobel;
  const pixelCount = width * height;
  const suppressed = new Float32Array(pixelCount);
  const directionBins = new Uint8Array(pixelCount);

  if (width < 3 || height < 3) {
    return {
      width,
      height,
      magnitude: suppressed,
      directionBins,
      strategy: 'quantized_4bin',
      borderPolicy: 'zero',
    };
  }

  const lastRow = height - 1;
  const lastCol = width - 1;

  for (let y = 1; y < lastRow; y += 1) {
    const rowMid = y * width;
    for (let x = 1; x < lastCol; x += 1) {
      const idx = rowMid + x;
      const mag = magnitude[idx]!;
      if (mag <= 0) {
        continue;
      }

      const sx = gx[idx]!;
      const sy = gy[idx]!;
      const absX = sx < 0 ? -sx : sx;
      const absY = sy < 0 ? -sy : sy;

      let n1: number;
      let n2: number;
      let bin: number;

      if (absY <= absX * TAN_22_5) {
        // Horizontal gradient (vertical edge): left & right neighbors.
        bin = 0;
        n1 = magnitude[idx - 1]!;
        n2 = magnitude[idx + 1]!;
      } else if (absY >= absX * TAN_67_5) {
        // Vertical gradient (horizontal edge): top & bottom neighbors.
        bin = 2;
        n1 = magnitude[idx - width]!;
        n2 = magnitude[idx + width]!;
      } else if ((sx >= 0 && sy >= 0) || (sx <= 0 && sy <= 0)) {
        // NW-SE diagonal gradient: top-left & bottom-right neighbors.
        bin = 1;
        n1 = magnitude[idx - width - 1]!;
        n2 = magnitude[idx + width + 1]!;
      } else {
        // NE-SW anti-diagonal gradient: top-right & bottom-left neighbors.
        bin = 3;
        n1 = magnitude[idx - width + 1]!;
        n2 = magnitude[idx + width - 1]!;
      }

      directionBins[idx] = bin;
      if (mag >= n1 && mag >= n2) {
        suppressed[idx] = mag;
      }
    }
  }

  return {
    width,
    height,
    magnitude: suppressed,
    directionBins,
    strategy: 'quantized_4bin',
    borderPolicy: 'zero',
  };
}
