import { isFiniteNumber } from '../../core/validation';

/**
 * Pure TypeScript dual-threshold hysteresis edge tracing.
 *
 * Operates on any single-channel `Float32Array` magnitude map (typically
 * `NmsResult.magnitude`) with explicit `lowThreshold` and `highThreshold`:
 * - `magnitude >= highThreshold` -> strong edge (2), always retained.
 * - `lowThreshold <= magnitude < highThreshold` -> weak edge (1), retained
 *   ONLY if reachable from a strong edge under the selected connectivity rule.
 * - `magnitude < lowThreshold` -> suppressed (0), always discarded.
 *
 * Connectivity rule:
 * - `8` (default, standard Canny): horizontal, vertical, and diagonal neighbors.
 * - `4`: horizontal and vertical neighbors only.
 *
 * Algorithm: iterative typed-array stack flood fill (zero recursion, deterministic
 * output independent of traversal order, never mutates the input buffer).
 */

export type EdgeConnectivity = 4 | 8;

export interface MagnitudeMap {
  readonly width: number;
  readonly height: number;
  readonly magnitude: Float32Array;
}

export interface HysteresisOptions {
  readonly lowThreshold: number;
  readonly highThreshold: number;
  readonly connectivity?: EdgeConnectivity;
}

export interface HysteresisResult {
  readonly width: number;
  readonly height: number;
  /** Final binary edge map: 255 = retained edge, 0 = discarded. */
  readonly edges: Uint8Array;
  /** Pre-propagation diagnostic map: 0 = suppressed, 1 = weak, 2 = strong. */
  readonly classification: Uint8Array;
  readonly lowThreshold: number;
  readonly highThreshold: number;
  readonly connectivity: EdgeConnectivity;
  readonly strongCount: number;
  readonly weakCount: number;
  readonly retainedWeakCount: number;
  readonly retainedCount: number;
}

const OFFSETS_4: readonly (readonly [number, number])[] = [
  [-1, 0],
  [1, 0],
  [0, -1],
  [0, 1],
];

const OFFSETS_8: readonly (readonly [number, number])[] = [
  [-1, -1],
  [0, -1],
  [1, -1],
  [-1, 0],
  [1, 0],
  [-1, 1],
  [0, 1],
  [1, 1],
];

function isPositiveInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value > 0;
}

/**
 * Applies dual-threshold hysteresis tracing to a magnitude map without
 * mutating the input buffer.
 */
export function applyHysteresisThreshold(
  input: MagnitudeMap,
  options: HysteresisOptions,
): HysteresisResult {
  if (typeof input !== 'object' || input === null) {
    throw new Error('MagnitudeMap must be a non-null object.');
  }
  if (!isPositiveInteger(input.width)) {
    throw new Error(
      `MagnitudeMap.width must be a positive integer, received ${String(input.width)}.`,
    );
  }
  if (!isPositiveInteger(input.height)) {
    throw new Error(
      `MagnitudeMap.height must be a positive integer, received ${String(input.height)}.`,
    );
  }
  const pixelCount = input.width * input.height;
  if (!(input.magnitude instanceof Float32Array)) {
    throw new Error('MagnitudeMap.magnitude must be a Float32Array.');
  }
  if (input.magnitude.length !== pixelCount) {
    throw new Error(
      `MagnitudeMap.magnitude length (${input.magnitude.length}) does not match width * height (${pixelCount}).`,
    );
  }
  if (typeof options !== 'object' || options === null) {
    throw new Error('HysteresisOptions must be a non-null object.');
  }
  const { lowThreshold, highThreshold, connectivity = 8 } = options;
  if (!isFiniteNumber(lowThreshold) || lowThreshold < 0) {
    throw new Error(
      `lowThreshold must be a non-negative finite number, received ${String(lowThreshold)}.`,
    );
  }
  if (!isFiniteNumber(highThreshold) || highThreshold < 0) {
    throw new Error(
      `highThreshold must be a non-negative finite number, received ${String(highThreshold)}.`,
    );
  }
  if (highThreshold < lowThreshold) {
    throw new Error(
      `highThreshold (${highThreshold}) must be >= lowThreshold (${lowThreshold}).`,
    );
  }
  if (connectivity !== 4 && connectivity !== 8) {
    throw new Error(`connectivity must be 4 or 8, received ${String(connectivity)}.`);
  }

  const { width, height, magnitude } = input;
  const classification = new Uint8Array(pixelCount);
  const edges = new Uint8Array(pixelCount);
  // Worst case: every pixel is pushed at most once.
  const stack = new Int32Array(pixelCount);
  let stackTop = 0;

  let strongCount = 0;
  let weakCount = 0;

  for (let i = 0; i < pixelCount; i += 1) {
    const m = magnitude[i]!;
    if (m >= highThreshold) {
      classification[i] = 2;
      edges[i] = 255;
      stack[stackTop] = i;
      stackTop += 1;
      strongCount += 1;
    } else if (m >= lowThreshold) {
      classification[i] = 1;
      weakCount += 1;
    }
  }

  const offsets = connectivity === 4 ? OFFSETS_4 : OFFSETS_8;
  let retainedWeakCount = 0;

  while (stackTop > 0) {
    stackTop -= 1;
    const idx = stack[stackTop]!;
    const y = Math.floor(idx / width);
    const x = idx - y * width;

    for (let k = 0; k < offsets.length; k += 1) {
      const [dx, dy] = offsets[k]!;
      const nx = x + dx;
      const ny = y + dy;
      if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
        continue;
      }
      const nIdx = ny * width + nx;
      if (classification[nIdx] === 1 && edges[nIdx] === 0) {
        edges[nIdx] = 255;
        stack[stackTop] = nIdx;
        stackTop += 1;
        retainedWeakCount += 1;
      }
    }
  }

  return {
    width,
    height,
    edges,
    classification,
    lowThreshold,
    highThreshold,
    connectivity,
    strongCount,
    weakCount,
    retainedWeakCount,
    retainedCount: strongCount + retainedWeakCount,
  };
}
