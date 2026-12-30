import type { Quad } from '../../../../src/core/types';
import {
  computeHomography,
  distance2D,
  isClockwiseQuad,
  isConvexQuad,
  signedQuadArea,
} from '../../../../src/vision/geometry';

/**
 * Reusable geometric plausibility checks for candidate quadrilaterals.
 *
 * Reuses `src/vision/geometry` primitives directly rather than duplicating math.
 * All threshold parameters are explicit, configurable, and documented as
 * conservative experiment-level sanity bounds (NOT tuned to fixtures).
 *
 * Coordinate-space note: pass `imageWidth` / `imageHeight` in the EXACT same
 * pixel space as `quad` (`working_px` with working dims, or `natural_px` with
 * natural dims).
 */

export interface QuadCheckOptions {
  /** Minimum quad area / image area (default `0.01` = 1%, filters tiny edge specks). */
  readonly minAreaRatio?: number;
  /** Maximum quad area / image area (default `0.95` = 95%, filters full-frame window outlines). */
  readonly maxAreaRatio?: number;
  /** Maximum `longestEdge / shortestEdge` ratio (default `4.0`, permits steep perspective while rejecting bars/mullions). */
  readonly maxEdgeLengthRatio?: number;
  /** Minimum interior vertex angle in degrees (default `25°`, rejects near-degenerate slivers). */
  readonly minInteriorAngleDeg?: number;
  /** Maximum interior vertex angle in degrees (default `155°`, rejects near-collinear corners). */
  readonly maxInteriorAngleDeg?: number;
  /** Require `computeHomography(quad) !== null` (default `true`). */
  readonly requireHomography?: boolean;
  /** Require all four vertices within `[0, imageWidth] x [0, imageHeight]` (default `false` — reported diagnostically). */
  readonly requireInBounds?: boolean;
}

export const DEFAULT_QUAD_CHECK_OPTIONS: Required<QuadCheckOptions> = Object.freeze({
  minAreaRatio: 0.01,
  maxAreaRatio: 0.95,
  maxEdgeLengthRatio: 4.0,
  minInteriorAngleDeg: 25,
  maxInteriorAngleDeg: 155,
  requireHomography: true,
  requireInBounds: false,
});

export interface QuadCheckMetrics {
  readonly isFinite: boolean;
  readonly isConvex: boolean;
  readonly isClockwise: boolean;
  readonly homographyValid: boolean;
  readonly isWithinBounds: boolean;
  /** Signed area magnitude in the quad's pixel space (`px^2`), or `null` if non-finite. */
  readonly areaPx2: number | null;
  /** `areaPx2 / (imageWidth * imageHeight)` (dimensionless), or `null`. */
  readonly areaRatio: number | null;
  /** Edge lengths `[top, right, bottom, left]` in the quad's pixel space, or `null`. */
  readonly edgeLengthsPx: readonly [number, number, number, number] | null;
  /** `max(edgeLength) / min(edgeLength)` (dimensionless), or `null`. */
  readonly edgeLengthRatio: number | null;
  /** Interior vertex angles in degrees `[c0, c1, c2, c3]`, or `null`. */
  readonly interiorAnglesDeg: readonly [number, number, number, number] | null;
}

export interface QuadCheckResult {
  readonly ok: boolean;
  readonly rejectionReasons: readonly string[];
  readonly metrics: QuadCheckMetrics;
}

function interiorAngleDeg(prev: { x: number; y: number }, curr: { x: number; y: number }, next: { x: number; y: number }): number {
  const v1x = prev.x - curr.x;
  const v1y = prev.y - curr.y;
  const v2x = next.x - curr.x;
  const v2y = next.y - curr.y;
  const len1 = Math.hypot(v1x, v1y);
  const len2 = Math.hypot(v2x, v2y);
  if (len1 === 0 || len2 === 0) {
    return Number.NaN;
  }
  const cosTheta = Math.min(1, Math.max(-1, (v1x * v2x + v1y * v2y) / (len1 * len2)));
  return (Math.acos(cosTheta) * 180) / Math.PI;
}

/**
 * Evaluates structural and geometric plausibility of a candidate `Quad`
 * against the dimensions of its matching coordinate space.
 */
export function checkCandidateQuad(
  quad: Quad,
  imageWidth: number,
  imageHeight: number,
  options?: QuadCheckOptions,
): QuadCheckResult {
  if (!Number.isFinite(imageWidth) || imageWidth <= 0) {
    throw new Error(`imageWidth must be a positive finite number, received ${String(imageWidth)}.`);
  }
  if (!Number.isFinite(imageHeight) || imageHeight <= 0) {
    throw new Error(
      `imageHeight must be a positive finite number, received ${String(imageHeight)}.`,
    );
  }

  const opts: Required<QuadCheckOptions> = {
    minAreaRatio: options?.minAreaRatio ?? DEFAULT_QUAD_CHECK_OPTIONS.minAreaRatio,
    maxAreaRatio: options?.maxAreaRatio ?? DEFAULT_QUAD_CHECK_OPTIONS.maxAreaRatio,
    maxEdgeLengthRatio:
      options?.maxEdgeLengthRatio ?? DEFAULT_QUAD_CHECK_OPTIONS.maxEdgeLengthRatio,
    minInteriorAngleDeg:
      options?.minInteriorAngleDeg ?? DEFAULT_QUAD_CHECK_OPTIONS.minInteriorAngleDeg,
    maxInteriorAngleDeg:
      options?.maxInteriorAngleDeg ?? DEFAULT_QUAD_CHECK_OPTIONS.maxInteriorAngleDeg,
    requireHomography:
      options?.requireHomography ?? DEFAULT_QUAD_CHECK_OPTIONS.requireHomography,
    requireInBounds: options?.requireInBounds ?? DEFAULT_QUAD_CHECK_OPTIONS.requireInBounds,
  };

  const rejectionReasons: string[] = [];
  const allFinite = quad.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
  if (!allFinite) {
    rejectionReasons.push('non_finite_coordinates');
    return {
      ok: false,
      rejectionReasons,
      metrics: {
        isFinite: false,
        isConvex: false,
        isClockwise: false,
        homographyValid: false,
        isWithinBounds: false,
        areaPx2: null,
        areaRatio: null,
        edgeLengthsPx: null,
        edgeLengthRatio: null,
        interiorAnglesDeg: null,
      },
    };
  }

  const signedArea = signedQuadArea(quad);
  const areaPx2 = Math.abs(signedArea);
  const imageArea = imageWidth * imageHeight;
  const areaRatio = areaPx2 / imageArea;
  const isConvex = isConvexQuad(quad);
  const isClockwise = isClockwiseQuad(quad);
  const homographyValid = isConvex && computeHomography(quad) !== null;
  const isWithinBounds = quad.every(
    (p) => p.x >= 0 && p.x <= imageWidth && p.y >= 0 && p.y <= imageHeight,
  );

  const edgeLengthsPx: [number, number, number, number] = [
    distance2D(quad[0], quad[1]),
    distance2D(quad[1], quad[2]),
    distance2D(quad[2], quad[3]),
    distance2D(quad[3], quad[0]),
  ];
  const minEdge = Math.min(...edgeLengthsPx);
  const maxEdge = Math.max(...edgeLengthsPx);
  const edgeLengthRatio = minEdge > 0 ? maxEdge / minEdge : Number.POSITIVE_INFINITY;

  const interiorAnglesDeg: [number, number, number, number] = [
    interiorAngleDeg(quad[3], quad[0], quad[1]),
    interiorAngleDeg(quad[0], quad[1], quad[2]),
    interiorAngleDeg(quad[1], quad[2], quad[3]),
    interiorAngleDeg(quad[2], quad[3], quad[0]),
  ];

  if (!isConvex) {
    rejectionReasons.push('non_convex_or_degenerate');
  }
  if (!isClockwise) {
    rejectionReasons.push('not_clockwise');
  }
  if (areaRatio < opts.minAreaRatio) {
    rejectionReasons.push('area_below_min');
  }
  if (areaRatio > opts.maxAreaRatio) {
    rejectionReasons.push('area_above_max');
  }
  if (!Number.isFinite(edgeLengthRatio) || edgeLengthRatio > opts.maxEdgeLengthRatio) {
    rejectionReasons.push('edge_length_ratio_exceeded');
  }
  if (interiorAnglesDeg.some((a) => !Number.isFinite(a) || a < opts.minInteriorAngleDeg)) {
    rejectionReasons.push('interior_angle_below_min');
  }
  if (interiorAnglesDeg.some((a) => !Number.isFinite(a) || a > opts.maxInteriorAngleDeg)) {
    rejectionReasons.push('interior_angle_above_max');
  }
  if (opts.requireHomography && !homographyValid) {
    rejectionReasons.push('invalid_homography');
  }
  if (opts.requireInBounds && !isWithinBounds) {
    rejectionReasons.push('out_of_image_bounds');
  }

  return {
    ok: rejectionReasons.length === 0,
    rejectionReasons,
    metrics: {
      isFinite: true,
      isConvex,
      isClockwise,
      homographyValid,
      isWithinBounds,
      areaPx2,
      areaRatio,
      edgeLengthsPx,
      edgeLengthRatio: Number.isFinite(edgeLengthRatio) ? edgeLengthRatio : null,
      interiorAnglesDeg,
    },
  };
}
