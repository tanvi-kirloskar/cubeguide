import type { Point2D, Quad } from '../../core/types';
import type { QuadGeometry } from './index';

/**
 * Pure TypeScript 2D quadrilateral geometry and planar homography utilities.
 *
 * Coordinate convention: image space with +x right and +y down.
 * Corner convention: [topLeft, topRight, bottomRight, bottomLeft] in clockwise
 * winding order (positive signed area in image coordinates).
 *
 * Note: Canonical corner ordering is strictly an image-space indexing
 * convention for reproducibility. It does NOT identify the cube's physical
 * 3D orientation (which colour face is Up/Front).
 */

/** Row-major 3x3 homogeneous transformation matrix. */
export type Matrix3x3 = readonly [
  readonly [number, number, number],
  readonly [number, number, number],
  readonly [number, number, number],
];

/** Forward (unit [0,1]^2 -> image) and inverse (image -> unit) homographies. */
export interface QuadHomography {
  readonly forward: Matrix3x3;
  readonly inverse: Matrix3x3;
}

const EPS = 1e-9;

function isFinitePoint(point: Point2D): boolean {
  return Number.isFinite(point.x) && Number.isFinite(point.y);
}

function isFiniteQuad(quad: Quad): boolean {
  return (
    isFinitePoint(quad[0]) &&
    isFinitePoint(quad[1]) &&
    isFinitePoint(quad[2]) &&
    isFinitePoint(quad[3])
  );
}

function cross2D(a: Point2D, b: Point2D, c: Point2D): number {
  return (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
}

/**
 * Signed polygon area via shoelace formula (divided by 2).
 * Positive for clockwise winding in image coordinates (+y down);
 * negative for counter-clockwise winding.
 * Returns `NaN` if any corner coordinate is non-finite.
 */
export function signedQuadArea(quad: Quad): number {
  if (!isFiniteQuad(quad)) {
    return Number.NaN;
  }
  let sum = 0;
  for (let i = 0; i < 4; i += 1) {
    const curr = quad[i]!;
    const next = quad[(i + 1) % 4]!;
    sum += curr.x * next.y - next.x * curr.y;
  }
  return sum * 0.5;
}

/** Returns true when corners are finite and ordered clockwise in image coordinates (+y down). */
export function isClockwiseQuad(quad: Quad): boolean {
  const area = signedQuadArea(quad);
  return Number.isFinite(area) && area > EPS;
}

/**
 * Returns true when `quad` has finite coordinates, is strictly convex, and is
 * non-degenerate (all four vertex turn cross-products share the same non-zero sign).
 */
export function isConvexQuad(quad: Quad): boolean {
  if (!isFiniteQuad(quad)) {
    return false;
  }
  const area = signedQuadArea(quad);
  if (!Number.isFinite(area) || Math.abs(area) <= EPS) {
    return false;
  }

  let hasPositive = false;
  let hasNegative = false;
  for (let i = 0; i < 4; i += 1) {
    const a = quad[i]!;
    const b = quad[(i + 1) % 4]!;
    const c = quad[(i + 2) % 4]!;
    const turn = cross2D(a, b, c);
    if (!Number.isFinite(turn) || Math.abs(turn) <= EPS) {
      return false;
    }
    if (turn > 0) {
      hasPositive = true;
    } else {
      hasNegative = true;
    }
    if (hasPositive && hasNegative) {
      return false;
    }
  }
  return true;
}

/** Cyclically shifts a quad by `shift` clockwise steps (`shift in 0..3`). */
export function rotateQuadIndices(quad: Quad, shift: number): Quad {
  const k = ((shift % 4) + 4) % 4;
  return [
    quad[k]!,
    quad[(k + 1) % 4]!,
    quad[(k + 2) % 4]!,
    quad[(k + 3) % 4]!,
  ];
}

/** Ensures clockwise winding order without changing corner identity beyond reversal. */
export function ensureClockwiseQuad(quad: Quad): Quad {
  if (signedQuadArea(quad) >= 0) {
    return [quad[0], quad[1], quad[2], quad[3]];
  }
  return [quad[0], quad[3], quad[2], quad[1]];
}

/**
 * Returns a deterministic canonical image-space ordering:
 * 1. Clockwise winding in image coordinates (+y down).
 * 2. Cyclic shift so corner[0] is the vertex with smallest `y`
 *    (tie-broken deterministically by smallest `x` within `EPS`).
 *
 * This does NOT identify the cube's physical 3D face orientation.
 */
export function normalizeCornerOrder(quad: Quad): Quad {
  const cw = ensureClockwiseQuad(quad);
  let bestIndex = 0;
  for (let i = 1; i < 4; i += 1) {
    const candidate = cw[i]!;
    const best = cw[bestIndex]!;
    if (
      candidate.y < best.y - EPS ||
      (Math.abs(candidate.y - best.y) <= EPS && candidate.x < best.x - EPS)
    ) {
      bestIndex = i;
    }
  }
  return rotateQuadIndices(cw, bestIndex);
}

/**
 * Computes closed-form planar homographies between the unit face square [0, 1]^2
 * and `quad` corners [TL, TR, BR, BL]. Returns `null` for degenerate quads.
 */
export function computeHomography(quad: Quad): QuadHomography | null {
  if (!isConvexQuad(quad)) {
    return null;
  }

  const [p0, p1, p2, p3] = quad;
  const dx1 = p1.x - p2.x;
  const dy1 = p1.y - p2.y;
  const dx2 = p3.x - p2.x;
  const dy2 = p3.y - p2.y;
  const sx = p0.x - p1.x + p2.x - p3.x;
  const sy = p0.y - p1.y + p2.y - p3.y;

  let g = 0;
  let h = 0;
  const denom = dx1 * dy2 - dx2 * dy1;
  if (Math.abs(sx) > EPS || Math.abs(sy) > EPS) {
    if (!Number.isFinite(denom) || Math.abs(denom) <= EPS) {
      return null;
    }
    g = (sx * dy2 - sy * dx2) / denom;
    h = (dx1 * sy - dy1 * sx) / denom;
    if (!Number.isFinite(g) || !Number.isFinite(h)) {
      return null;
    }
  }

  const a = p1.x - p0.x + g * p1.x;
  const b = p3.x - p0.x + h * p3.x;
  const c = p0.x;
  const d = p1.y - p0.y + g * p1.y;
  const e = p3.y - p0.y + h * p3.y;
  const f = p0.y;

  const forward: Matrix3x3 = [
    [a, b, c],
    [d, e, f],
    [g, h, 1],
  ];

  // Exact 3x3 adjugate of forward (scale-invariant in homogeneous coordinates).
  const inverse: Matrix3x3 = [
    [e - f * h, c * h - b, b * f - c * e],
    [f * g - d, a - c * g, c * d - a * f],
    [d * h - e * g, b * g - a * h, a * e - b * d],
  ];

  const allEntriesFinite = [...forward.flat(), ...inverse.flat()].every(Number.isFinite);
  const det =
    a * inverse[0][0] + b * inverse[1][0] + c * inverse[2][0];
  if (!allEntriesFinite || !Number.isFinite(det) || Math.abs(det) <= EPS) {
    return null;
  }

  return { forward, inverse };
}

/** Applies a 3x3 homogeneous transform to a 2D point. Returns `null` if non-finite or near infinity. */
export function applyHomography(
  matrix: Matrix3x3,
  point: Point2D,
): Point2D | null {
  if (!isFinitePoint(point)) {
    return null;
  }
  const w = matrix[2][0] * point.x + matrix[2][1] * point.y + matrix[2][2];
  if (!Number.isFinite(w) || Math.abs(w) <= EPS) {
    return null;
  }
  const x = (matrix[0][0] * point.x + matrix[0][1] * point.y + matrix[0][2]) / w;
  const y = (matrix[1][0] * point.x + matrix[1][1] * point.y + matrix[1][2]) / w;
  if (!Number.isFinite(x) || !Number.isFinite(y)) {
    return null;
  }
  return { x, y };
}

/**
 * Projects a unit-square coordinate (u, v) in [0, 1]^2 into image coordinates.
 * Throws if `quad` is degenerate or the projection divisor vanishes.
 */
export function projectFacePoint(quad: Quad, u: number, v: number): Point2D {
  const homography = computeHomography(quad);
  if (homography === null) {
    throw new Error('Cannot project face point: quad is degenerate or non-convex.');
  }
  const projected = applyHomography(homography.forward, { x: u, y: v });
  if (projected === null) {
    throw new Error('Cannot project face point: homogeneous divisor is zero.');
  }
  return projected;
}

/** Projects an image-space point back into unit face coordinates [0, 1]^2. */
export function unprojectImagePoint(quad: Quad, point: Point2D): Point2D | null {
  const homography = computeHomography(quad);
  if (homography === null) {
    return null;
  }
  return applyHomography(homography.inverse, point);
}

/** Returns the 9 ideal unit-square cell centres in row-major order (0..8). */
export const UNIT_STICKER_CENTERS: readonly Point2D[] = [
  { x: 1 / 6, y: 1 / 6 },
  { x: 3 / 6, y: 1 / 6 },
  { x: 5 / 6, y: 1 / 6 },
  { x: 1 / 6, y: 3 / 6 },
  { x: 3 / 6, y: 3 / 6 },
  { x: 5 / 6, y: 3 / 6 },
  { x: 1 / 6, y: 5 / 6 },
  { x: 3 / 6, y: 5 / 6 },
  { x: 5 / 6, y: 5 / 6 },
];

/** Projects all 9 ideal 3x3 sticker centres into image pixel space. */
export function projectStickerCenters(quad: Quad): readonly Point2D[] {
  const homography = computeHomography(quad);
  if (homography === null) {
    throw new Error('Cannot project sticker centres: quad is degenerate or non-convex.');
  }
  return UNIT_STICKER_CENTERS.map((center) => {
    const projected = applyHomography(homography.forward, center);
    if (projected === null) {
      throw new Error('Cannot project sticker centre: homogeneous divisor is zero.');
    }
    return projected;
  });
}

/**
 * Derives 9 row-major inset sticker sampling quads within `quad`.
 * `insetRatio` is the margin removed from each side of a 1/3 cell (must be in [0, 0.5)).
 */
export function deriveStickerRegions(quad: Quad, insetRatio: number): readonly Quad[] {
  if (!Number.isFinite(insetRatio) || insetRatio < 0 || insetRatio >= 0.5) {
    throw new Error(`insetRatio must be a finite number in [0, 0.5), received ${insetRatio}.`);
  }
  const homography = computeHomography(quad);
  if (homography === null) {
    throw new Error('Cannot derive sticker regions: quad is degenerate or non-convex.');
  }

  const regions: Quad[] = [];
  for (let row = 0; row < 3; row += 1) {
    for (let col = 0; col < 3; col += 1) {
      const u0 = (col + insetRatio) / 3;
      const u1 = (col + 1 - insetRatio) / 3;
      const v0 = (row + insetRatio) / 3;
      const v1 = (row + 1 - insetRatio) / 3;
      const tl = applyHomography(homography.forward, { x: u0, y: v0 });
      const tr = applyHomography(homography.forward, { x: u1, y: v0 });
      const br = applyHomography(homography.forward, { x: u1, y: v1 });
      const bl = applyHomography(homography.forward, { x: u0, y: v1 });
      if (tl === null || tr === null || br === null || bl === null) {
        throw new Error('Homography projection vanished while deriving sticker regions.');
      }
      regions.push([tl, tr, br, bl]);
    }
  }
  return regions;
}

/** Edge length between two 2D points. */
export function distance2D(a: Point2D, b: Point2D): number {
  return Math.hypot(b.x - a.x, b.y - a.y);
}

/** Mean sticker-cell width estimated from all 4 outer edges divided by 12. */
export function estimateCellWidthFromQuad(quad: Quad): number {
  const perimeter =
    distance2D(quad[0], quad[1]) +
    distance2D(quad[1], quad[2]) +
    distance2D(quad[2], quad[3]) +
    distance2D(quad[3], quad[0]);
  return perimeter / 12;
}

/** Concrete pure-TypeScript implementation of the `QuadGeometry` contract. */
export const quadGeometry: QuadGeometry = {
  normalizeCornerOrder,
  isConvexQuad,
  projectFacePoint,
  deriveStickerRegions,
};
