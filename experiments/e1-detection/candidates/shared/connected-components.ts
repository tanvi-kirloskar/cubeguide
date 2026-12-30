import type { Point2D } from '../../../../src/core/types';
import type { EdgeConnectivity } from '../../../../src/vision/detection';

/**
 * Pure TypeScript iterative connected-component labelling for binary masks.
 *
 * Coordinate convention:
 * - Working-image pixel coordinates, origin (0, 0) top-left, +x right, +y down.
 * - Bounding-box bounds `[minX, maxX]` and `[minY, maxY]` are inclusive integer
 *   pixel indices (`width = maxX - minX + 1`, `height = maxY - minY + 1`).
 * - Centroid coordinates use pixel centres `(x + 0.5, y + 0.5)` so continuous
 *   scaling via `workingPointToNatural` avoids the half-pixel shift noted in
 *   `image-ops.ts`.
 *
 * Determinism & safety:
 * - Row-major scan assigns stable 1-based component IDs (`1..N`).
 * - Uses an iterative `Int32Array` stack (zero recursion; safe at 1280x720+).
 * - Never mutates the input `mask` buffer.
 */

export type ForegroundMode = 'nonzero' | 'zero';

export interface ConnectedComponentBBox {
  readonly minX: number;
  readonly minY: number;
  readonly maxX: number;
  readonly maxY: number;
  readonly width: number;
  readonly height: number;
}

export interface ConnectedComponent {
  /** Stable 1-based component label matching `labels[idx]`. */
  readonly id: number;
  /** Area in `working_px^2` (pixel count). */
  readonly areaPx: number;
  /** Inclusive integer bounding box in `working_px`. */
  readonly bbox: ConnectedComponentBBox;
  /** Pixel-centre centroid `(x + 0.5, y + 0.5)` in `working_px`. */
  readonly centroid: Point2D;
  /** True when at least one component pixel touches the image boundary. */
  readonly touchesBorder: boolean;
  /**
   * Count of component pixels that are 4-adjacent to background or the image border.
   * Useful as a lightweight perimeter proxy for Candidate B shape filtering.
   */
  readonly boundaryPixelCount: number;
}

export interface ConnectedComponentsOptions {
  readonly connectivity?: EdgeConnectivity;
  /** `'nonzero'` labels `mask[i] !== 0` (edges); `'zero'` labels `mask[i] === 0` (enclosed regions). */
  readonly foregroundMode?: ForegroundMode;
}

export interface ConnectedComponentsResult {
  readonly width: number;
  readonly height: number;
  readonly connectivity: EdgeConnectivity;
  readonly foregroundMode: ForegroundMode;
  /** Label map (`0` = background, `1..components.length` = component ID). */
  readonly labels: Int32Array;
  readonly components: readonly ConnectedComponent[];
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
 * Labels connected components in a binary `Uint8Array` mask using iterative
 * flood fill (default 8-connectivity, nonzero foreground).
 */
export function labelConnectedComponents(
  mask: Uint8Array,
  width: number,
  height: number,
  options?: ConnectedComponentsOptions,
): ConnectedComponentsResult {
  if (!(mask instanceof Uint8Array)) {
    throw new Error('mask must be a Uint8Array.');
  }
  if (!isPositiveInteger(width)) {
    throw new Error(`width must be a positive integer, received ${String(width)}.`);
  }
  if (!isPositiveInteger(height)) {
    throw new Error(`height must be a positive integer, received ${String(height)}.`);
  }
  const pixelCount = width * height;
  if (mask.length !== pixelCount) {
    throw new Error(
      `mask length (${mask.length}) does not match width * height (${pixelCount}).`,
    );
  }

  const connectivity = options?.connectivity ?? 8;
  const foregroundMode = options?.foregroundMode ?? 'nonzero';
  if (connectivity !== 4 && connectivity !== 8) {
    throw new Error(`connectivity must be 4 or 8, received ${String(connectivity)}.`);
  }
  if (foregroundMode !== 'nonzero' && foregroundMode !== 'zero') {
    throw new Error(
      `foregroundMode must be "nonzero" or "zero", received ${String(foregroundMode)}.`,
    );
  }

  const isForeground = (idx: number): boolean =>
    foregroundMode === 'nonzero' ? mask[idx]! !== 0 : mask[idx]! === 0;

  const labels = new Int32Array(pixelCount);
  const stack = new Int32Array(pixelCount);
  const offsets = connectivity === 4 ? OFFSETS_4 : OFFSETS_8;
  const components: ConnectedComponent[] = [];

  const lastX = width - 1;
  const lastY = height - 1;
  let nextId = 1;

  for (let startIdx = 0; startIdx < pixelCount; startIdx += 1) {
    if (labels[startIdx] !== 0 || !isForeground(startIdx)) {
      continue;
    }

    const id = nextId;
    nextId += 1;

    let stackTop = 0;
    stack[stackTop] = startIdx;
    stackTop += 1;
    labels[startIdx] = id;

    let areaPx = 0;
    let sumX = 0;
    let sumY = 0;
    let minX = lastX;
    let minY = lastY;
    let maxX = 0;
    let maxY = 0;
    let touchesBorder = false;
    let boundaryPixelCount = 0;

    while (stackTop > 0) {
      stackTop -= 1;
      const idx = stack[stackTop]!;
      const y = Math.floor(idx / width);
      const x = idx - y * width;

      areaPx += 1;
      sumX += x + 0.5;
      sumY += y + 0.5;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;

      const onBorder = x === 0 || y === 0 || x === lastX || y === lastY;
      if (onBorder) {
        touchesBorder = true;
        boundaryPixelCount += 1;
      } else if (
        !isForeground(idx - 1) ||
        !isForeground(idx + 1) ||
        !isForeground(idx - width) ||
        !isForeground(idx + width)
      ) {
        boundaryPixelCount += 1;
      }

      for (let k = 0; k < offsets.length; k += 1) {
        const [dx, dy] = offsets[k]!;
        const nx = x + dx;
        const ny = y + dy;
        if (nx < 0 || nx > lastX || ny < 0 || ny > lastY) {
          continue;
        }
        const nIdx = ny * width + nx;
        if (labels[nIdx] === 0 && isForeground(nIdx)) {
          labels[nIdx] = id;
          stack[stackTop] = nIdx;
          stackTop += 1;
        }
      }
    }

    components.push({
      id,
      areaPx,
      bbox: {
        minX,
        minY,
        maxX,
        maxY,
        width: maxX - minX + 1,
        height: maxY - minY + 1,
      },
      centroid: {
        x: sumX / areaPx,
        y: sumY / areaPx,
      },
      touchesBorder,
      boundaryPixelCount,
    });
  }

  return {
    width,
    height,
    connectivity,
    foregroundMode,
    labels,
    components,
  };
}
