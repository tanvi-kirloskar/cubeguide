import type { Point2D, Quad } from '../../../src/core/types';
import type { EdgeConnectivity } from '../../../src/vision/detection';

/**
 * Experiment-only data contracts for E1.1b.3 candidate geometry experiments.
 *
 * Production boundary:
 * - Kept strictly inside `experiments/e1-detection/candidates/`.
 * - Does NOT modify `src/core/types.ts` or `DetectionResult`.
 * - Candidate-generation modules must accept ONLY `EdgeMapInput` (and config
 *   options) and must never import `annotation.ts` or `metrics.ts`.
 *
 * Coordinate-space conventions:
 * - Natural image coordinates (`natural_px`): original input `ImageFrame` space,
 *   origin (0, 0) top-left, +x right, +y down, pixel centre `(x + 0.5, y + 0.5)`.
 * - Working image coordinates (`working_px`): downsampled processing space used
 *   by the frozen edge baseline, related by:
 *     x_working = x_natural * scaleX
 *     y_working = y_natural * scaleY
 *     x_natural = x_working / scaleX
 *     y_natural = y_working / scaleY
 */

export type ProvisionalPipelineId = 'g3_sobel_nms_hyst_25_75_c8';

export type CandidateKind = 'outer_quad' | 'sticker_lattice';

/**
 * Frozen edge-map bundle passed to Candidate A and Candidate B.
 *
 * Pipeline stages of the diagnostic arrays:
 * - `edges`: **post-hysteresis** binary edge map (`0` = background, `255` = edge).
 * - `magnitude`: **post-NMS, pre-hysteresis** suppressed gradient magnitude
 *   (`Float32Array`, non-maxima zeroed, Sobel units in `[0, ~1442.50]`).
 * - `directionBins`: **post-NMS, pre-hysteresis** quantized gradient direction
 *   (`0=E-W`, `1=NW-SE`, `2=N-S`, `3=NE-SW`, `0` on borders/zero-magnitude).
 */
export interface EdgeMapInput {
  readonly pipelineId: ProvisionalPipelineId;
  /** Natural (original) input frame width, in `natural_px`. */
  readonly width: number;
  /** Natural (original) input frame height, in `natural_px`. */
  readonly height: number;
  /** Processing frame width after optional aspect-preserving downsample, in `working_px`. */
  readonly workingWidth: number;
  /** Processing frame height after optional aspect-preserving downsample, in `working_px`. */
  readonly workingHeight: number;
  /** Exact ratio: `workingWidth / width` (in `(0, 1]`, never upscaled). */
  readonly scaleX: number;
  /** Exact ratio: `workingHeight / height` (in `(0, 1]`, never upscaled). */
  readonly scaleY: number;
  /** Post-hysteresis binary edges (`0 | 255`), length `workingWidth * workingHeight`. */
  readonly edges: Uint8Array;
  /** Post-NMS, pre-hysteresis direction bins, length `workingWidth * workingHeight`. */
  readonly directionBins: Uint8Array;
  /** Post-NMS, pre-hysteresis suppressed gradient magnitudes, length `workingWidth * workingHeight`. */
  readonly magnitude: Float32Array;
  readonly lowThreshold: number;
  readonly highThreshold: number;
  readonly connectivity: EdgeConnectivity;
  readonly strongCount: number;
  readonly weakCount: number;
  readonly retainedWeakCount: number;
  readonly retainedCount: number;
  readonly frameIndex?: number;
  readonly sourceId?: string;
}

/** Deterministic heuristic candidate score (NOT a calibrated probability). */
export interface GeometryCandidateScore {
  /** Combined heuristic score in `[0, 1]` (dimensionless ratio). */
  readonly total: number;
  /** Named dimensionless component scores contributing to `total`. */
  readonly components: Readonly<Record<string, number>>;
}

/** Edge-support measurements computed in unit-face coordinates `[0, 1]^2`. */
export interface GridSupportMetrics {
  /** Fraction `[0, 1]` of sampled outer-boundary points backed by an edge. */
  readonly outerEdgeSupport: number;
  /** Fraction `[0, 1]` of sampled internal 1/3 & 2/3 grid points backed by an edge. */
  readonly internalLineSupport: number;
  /**
   * Fraction `[0, 1]` of sampled tile-interior control points backed by an edge
   * (lower is better; excludes the circular centre cap region when configured).
   */
  readonly tileInteriorSupport: number;
  /** Outer-edge support per side `[top, right, bottom, left]` in `[0, 1]`. */
  readonly perEdgeSupport: readonly [number, number, number, number];
}

export type OuterQuadSource = 'contour_quad' | 'segment_assembly';

/** Candidate A output record (outer-face quadrilateral). */
export interface OuterQuadCandidate {
  readonly kind: 'outer_quad';
  readonly id: string;
  readonly source: OuterQuadSource;
  /** Candidate corners `[TL, TR, BR, BL]` in `natural_px` (CW if valid). */
  readonly quad: Quad;
  /** Same candidate corners in `working_px`. */
  readonly workingQuad: Quad;
  readonly score: GeometryCandidateScore;
  readonly gridSupport: GridSupportMetrics;
  /** Empty iff candidate is accepted; otherwise lists deterministic rejection reasons. */
  readonly rejectionReasons: readonly string[];
}

/** Candidate B observed non-edge tile region (before 3x3 lattice assignment). */
export interface ObservedTileRegion {
  /** Stable 1-based connected-component ID in working-image space. */
  readonly regionId: number;
  /** Region centroid in `natural_px`. */
  readonly centroid: Point2D;
  /** Region centroid in `working_px`. */
  readonly workingCentroid: Point2D;
  /** Pixel area in `working_px^2`. */
  readonly areaWorkingPx2: number;
  /** Bounding-box `max(width, height) / min(width, height)` (dimensionless, `>= 1`). */
  readonly aspectRatio: number;
  /** `areaWorkingPx2 / bboxAreaWorkingPx2` (dimensionless, `(0, 1]`). */
  readonly extent: number;
  /** Optional `areaWorkingPx2 / convexHullAreaWorkingPx2` when hull is computed. */
  readonly solidity: number | null;
  /** Boundary-based compactness proxy in `[0, 1+]` (dimensionless). */
  readonly circularity: number;
  /** True when the region touches the working-image border (possible clipping/leak). */
  readonly touchesBorder: boolean;
}

/** Candidate B output record (perspective 3x3 sticker-centre lattice). */
export interface LatticeCandidate {
  readonly kind: 'sticker_lattice';
  readonly id: string;
  /** Observed tile-like regions considered in this hypothesis. */
  readonly observedRegions: readonly ObservedTileRegion[];
  /**
   * Length-9 row-major assignment (`0..8`): `regionId` for observed slots,
   * or `null` when missing/unobserved (never invent hidden centres).
   */
  readonly slotAssignments: readonly (number | null)[];
  /** Row-major indices (`0..8`) with `slotAssignments[i] === null`. */
  readonly missingSlots: readonly number[];
  /** Outer quad projected from fitted homography in `natural_px`, or `null` if invalid/underconstrained. */
  readonly inferredQuad: Quad | null;
  /** Same projected outer quad in `working_px`, or `null`. */
  readonly inferredWorkingQuad: Quad | null;
  /**
   * RMSE between matched observed centroids and projected ideal centres,
   * normalized by estimated cell width (`cell_width_ratio`, dimensionless).
   */
  readonly gridFitResidualRatio: number | null;
  /** Max centroid reprojection residual normalized by estimated cell width (`cell_width_ratio`). */
  readonly maxCenterResidualRatio: number | null;
  /** Estimated cell width in `natural_px` (null when `inferredQuad === null`). */
  readonly estimatedCellWidthNaturalPx: number | null;
  readonly score: GeometryCandidateScore;
  /** True when multiple competing assignments or merged blobs prevent unique attribution. */
  readonly isAmbiguous: boolean;
  /** Empty iff candidate is accepted; otherwise lists deterministic rejection reasons. */
  readonly rejectionReasons: readonly string[];
}

export type AnyCandidate = OuterQuadCandidate | LatticeCandidate;

export interface CandidateRunResult<TCandidate extends AnyCandidate = AnyCandidate> {
  readonly candidateType: CandidateKind;
  readonly frameId: string;
  readonly pipelineId: ProvisionalPipelineId;
  readonly naturalWidth: number;
  readonly naturalHeight: number;
  readonly workingWidth: number;
  readonly workingHeight: number;
  readonly scaleX: number;
  readonly scaleY: number;
  readonly acceptedCandidates: readonly TCandidate[];
  readonly rejectedCandidates: readonly TCandidate[];
  readonly topCandidateId: string | null;
  /** `top1.score.total - top2.score.total` among accepted candidates; `null` if `< 2`. */
  readonly ambiguityMargin: number | null;
  /** Per-stage execution timings in milliseconds (`ms`, Node/browser reference only). */
  readonly stageTimingsMs: Readonly<Record<string, number>>;
}
