import type { Point2D, Quad } from '../../../../src/core/types';
import {
  computeHomography,
  distance2D,
  estimateCellWidthFromQuad,
  normalizeCornerOrder,
  projectFacePoint,
  rotateQuadIndices,
  UNIT_STICKER_CENTERS,
} from '../../../../src/vision/geometry';
import { workingQuadToNatural } from '../edge-baseline';
import { checkCandidateQuad, type QuadCheckOptions } from '../shared/quad-checks';
import type {
  EdgeMapInput,
  GeometryCandidateScore,
  GridSupportMetrics,
  OuterQuadCandidate,
  OuterQuadSource,
} from './types-local';

/**
 * Annotation-free centre-cap-aware 3x3 grid verification & heuristic scoring
 * for Candidate A (both A1 and A2 share this exact scorer for apples-to-apples
 * comparison).
 *
 * IMPORTANT:
 * - Scores are deterministic dimensionless heuristics in [0, 1], NOT calibrated
 *   probabilities.
 * - Centre-cap sampling is configurable via `centreCapSafeRadius`. It does NOT
 *   assume the physical centre cap radius equals 1/6 (1/6 is the centre-cell
 *   half-width, not a verified physical cap measurement).
 * - Never imports `annotation.ts`, `metrics.ts`, or any ground-truth data.
 */

export interface CandidateAScoringOptions {
  /** Edge search tolerance around each projected sample point, in `working_px` (Chebyshev radius). */
  readonly edgeTolerancePx?: number;
  /** Number of samples along each outer quad side. */
  readonly outerSamplesPerSide?: number;
  /** Number of samples along each internal grid line (skipping intersection corners). */
  readonly gridLineSamples?: number;
  /** Half-width around u,v in {1/3, 2/3} intersections skipped to tolerate rounded tile corners. */
  readonly intersectionSkipHalfWidth?: number;
  /** Unit-face half-size of inset core patch sampled inside each of the 8 outer tiles (i !== 4). */
  readonly outerTileCoreRadius?: number;
  /**
   * Configurable unit-face half-size of inset core patch sampled inside centre tile S4 (0.5, 0.5).
   * Intentionally smaller than the centre-cell half-width (1/6) so circular cap boundaries are
   * not penalized as interior clutter. Set to `0` to skip centre-cap interior sampling entirely.
   */
  readonly centreCapSafeRadius?: number;
  /** Grid resolution (`k x k`) sampled inside each tile interior patch. */
  readonly patchSamplesPerAxis?: number;
  /** Minimum mean outer-edge support required for acceptance. */
  readonly minOuterEdgeSupport?: number;
  /** Minimum support on the single weakest outer edge (tolerates 1 partially occluded side). */
  readonly minSingleEdgeSupport?: number;
  /** Minimum internal 1/3–2/3 grid-line support (rejects plain rectangles like NEG-002). */
  readonly minInternalLineSupport?: number;
  /** Minimum `internalLineSupport - tileInteriorSupport` contrast (rejects dense stripes like NEG-003). */
  readonly minInteriorContrast?: number;
  /** Maximum permitted edge density inside tile-interior core patches. */
  readonly maxTileInteriorSupport?: number;
  /** Minimum combined heuristic score required for acceptance. */
  readonly minAcceptScore?: number;
  /** Mean corner distance ratio (`px / maxCellWidth`) below which two proposals are treated as duplicates. */
  readonly duplicateCornerDistRatio?: number;
  /** Optional overrides passed to `checkCandidateQuad`. */
  readonly quadChecks?: QuadCheckOptions;
}

export const DEFAULT_CANDIDATE_A_SCORING_OPTIONS: Required<
  Omit<CandidateAScoringOptions, 'quadChecks'>
> = Object.freeze({
  edgeTolerancePx: 2,
  outerSamplesPerSide: 24,
  gridLineSamples: 24,
  intersectionSkipHalfWidth: 0.07,
  outerTileCoreRadius: 0.06,
  centreCapSafeRadius: 0.04,
  patchSamplesPerAxis: 3,
  minOuterEdgeSupport: 0.45,
  minSingleEdgeSupport: 0.2,
  minInternalLineSupport: 0.3,
  minInteriorContrast: 0.15,
  maxTileInteriorSupport: 0.45,
  minAcceptScore: 0.4,
  duplicateCornerDistRatio: 0.15,
});

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return value < 0 ? 0 : value > 1 ? 1 : value;
}

function hasEdgeNear(edgeMap: EdgeMapInput, point: Point2D, tolerancePx: number): boolean {
  const { workingWidth, workingHeight, edges } = edgeMap;
  const cx = Math.floor(point.x);
  const cy = Math.floor(point.y);
  const x0 = Math.max(0, cx - tolerancePx);
  const x1 = Math.min(workingWidth - 1, cx + tolerancePx);
  const y0 = Math.max(0, cy - tolerancePx);
  const y1 = Math.min(workingHeight - 1, cy + tolerancePx);

  for (let y = y0; y <= y1; y += 1) {
    const row = y * workingWidth;
    for (let x = x0; x <= x1; x += 1) {
      if (edges[row + x]! > 0) {
        return true;
      }
    }
  }
  return false;
}

function sampleSupportFraction(
  edgeMap: EdgeMapInput,
  quad: Quad,
  pointsUV: readonly (readonly [number, number])[],
  tolerancePx: number,
): number {
  if (pointsUV.length === 0) return 0;
  let hits = 0;
  for (let i = 0; i < pointsUV.length; i += 1) {
    const [u, v] = pointsUV[i]!;
    const p = projectFacePoint(quad, u, v);
    if (hasEdgeNear(edgeMap, p, tolerancePx)) {
      hits += 1;
    }
  }
  return hits / pointsUV.length;
}

function resolveScoringOptions(
  options?: CandidateAScoringOptions,
): Required<Omit<CandidateAScoringOptions, 'quadChecks'>> {
  return {
    edgeTolerancePx: options?.edgeTolerancePx ?? DEFAULT_CANDIDATE_A_SCORING_OPTIONS.edgeTolerancePx,
    outerSamplesPerSide:
      options?.outerSamplesPerSide ?? DEFAULT_CANDIDATE_A_SCORING_OPTIONS.outerSamplesPerSide,
    gridLineSamples: options?.gridLineSamples ?? DEFAULT_CANDIDATE_A_SCORING_OPTIONS.gridLineSamples,
    intersectionSkipHalfWidth:
      options?.intersectionSkipHalfWidth ??
      DEFAULT_CANDIDATE_A_SCORING_OPTIONS.intersectionSkipHalfWidth,
    outerTileCoreRadius:
      options?.outerTileCoreRadius ?? DEFAULT_CANDIDATE_A_SCORING_OPTIONS.outerTileCoreRadius,
    centreCapSafeRadius:
      options?.centreCapSafeRadius ?? DEFAULT_CANDIDATE_A_SCORING_OPTIONS.centreCapSafeRadius,
    patchSamplesPerAxis:
      options?.patchSamplesPerAxis ?? DEFAULT_CANDIDATE_A_SCORING_OPTIONS.patchSamplesPerAxis,
    minOuterEdgeSupport:
      options?.minOuterEdgeSupport ?? DEFAULT_CANDIDATE_A_SCORING_OPTIONS.minOuterEdgeSupport,
    minSingleEdgeSupport:
      options?.minSingleEdgeSupport ?? DEFAULT_CANDIDATE_A_SCORING_OPTIONS.minSingleEdgeSupport,
    minInternalLineSupport:
      options?.minInternalLineSupport ??
      DEFAULT_CANDIDATE_A_SCORING_OPTIONS.minInternalLineSupport,
    minInteriorContrast:
      options?.minInteriorContrast ?? DEFAULT_CANDIDATE_A_SCORING_OPTIONS.minInteriorContrast,
    maxTileInteriorSupport:
      options?.maxTileInteriorSupport ??
      DEFAULT_CANDIDATE_A_SCORING_OPTIONS.maxTileInteriorSupport,
    minAcceptScore: options?.minAcceptScore ?? DEFAULT_CANDIDATE_A_SCORING_OPTIONS.minAcceptScore,
    duplicateCornerDistRatio:
      options?.duplicateCornerDistRatio ??
      DEFAULT_CANDIDATE_A_SCORING_OPTIONS.duplicateCornerDistRatio,
  };
}

/**
 * Builds unit-space sampling coordinates along internal 1/3 & 2/3 seams,
 * skipping the corner/diamond intersection zones around (1/3, 1/3), etc.
 */
function buildInternalGridSamples(
  samplesPerLine: number,
  skipHalfWidth: number,
): readonly (readonly [number, number])[] {
  const pts: (readonly [number, number])[] = [];
  const seams = [1 / 3, 2 / 3];
  const nearIntersection = (t: number): boolean =>
    Math.abs(t - 1 / 3) < skipHalfWidth || Math.abs(t - 2 / 3) < skipHalfWidth;

  for (const s of seams) {
    for (let i = 0; i < samplesPerLine; i += 1) {
      const t = (i + 0.5) / samplesPerLine;
      if (nearIntersection(t)) continue;
      pts.push([s, t]); // vertical seam u = s
      pts.push([t, s]); // horizontal seam v = s
    }
  }
  return pts;
}

/**
 * Builds centre-cap-aware tile-interior control patch samples.
 * Never samples along full u=1/2 or v=1/2 lines across cell boundaries.
 */
function buildInteriorPatchSamples(
  outerRadius: number,
  centreRadius: number,
  samplesPerAxis: number,
): readonly (readonly [number, number])[] {
  const pts: (readonly [number, number])[] = [];
  const k = Math.max(1, samplesPerAxis);

  for (let i = 0; i < UNIT_STICKER_CENTERS.length; i += 1) {
    const center = UNIT_STICKER_CENTERS[i]!;
    const r = i === 4 ? centreRadius : outerRadius;
    if (r <= 0) continue;

    for (let iy = 0; iy < k; iy += 1) {
      const dy = k === 1 ? 0 : ((iy / (k - 1)) * 2 - 1) * r;
      for (let ix = 0; ix < k; ix += 1) {
        const dx = k === 1 ? 0 : ((ix / (k - 1)) * 2 - 1) * r;
        pts.push([center.x + dx, center.y + dy]);
      }
    }
  }
  return pts;
}

/** Measures centre-cap-aware outer/grid/interior edge support on a valid working-space quad. */
export function measureQuadGridSupport(
  edgeMap: EdgeMapInput,
  workingQuad: Quad,
  options?: CandidateAScoringOptions,
): GridSupportMetrics {
  const opts = resolveScoringOptions(options);
  const tol = opts.edgeTolerancePx;
  const n = opts.outerSamplesPerSide;

  const topPts: (readonly [number, number])[] = [];
  const rightPts: (readonly [number, number])[] = [];
  const bottomPts: (readonly [number, number])[] = [];
  const leftPts: (readonly [number, number])[] = [];
  for (let i = 0; i < n; i += 1) {
    const t = (i + 0.5) / n;
    topPts.push([t, 0]);
    rightPts.push([1, t]);
    bottomPts.push([t, 1]);
    leftPts.push([0, t]);
  }

  const perEdgeSupport: [number, number, number, number] = [
    sampleSupportFraction(edgeMap, workingQuad, topPts, tol),
    sampleSupportFraction(edgeMap, workingQuad, rightPts, tol),
    sampleSupportFraction(edgeMap, workingQuad, bottomPts, tol),
    sampleSupportFraction(edgeMap, workingQuad, leftPts, tol),
  ];
  const outerEdgeSupport =
    (perEdgeSupport[0] + perEdgeSupport[1] + perEdgeSupport[2] + perEdgeSupport[3]) / 4;

  const internalPts = buildInternalGridSamples(opts.gridLineSamples, opts.intersectionSkipHalfWidth);
  const internalLineSupport = sampleSupportFraction(edgeMap, workingQuad, internalPts, tol);

  const interiorPts = buildInteriorPatchSamples(
    opts.outerTileCoreRadius,
    opts.centreCapSafeRadius,
    opts.patchSamplesPerAxis,
  );
  const tileInteriorSupport = sampleSupportFraction(edgeMap, workingQuad, interiorPts, tol);

  return {
    outerEdgeSupport,
    internalLineSupport,
    tileInteriorSupport,
    perEdgeSupport,
  };
}

/** Validates, measures, scores, and returns a normalized `OuterQuadCandidate`. */
export function evaluateOuterQuadProposal(
  id: string,
  source: OuterQuadSource,
  rawWorkingQuad: Quad,
  edgeMap: EdgeMapInput,
  options?: CandidateAScoringOptions,
): OuterQuadCandidate {
  const opts = resolveScoringOptions(options);
  const allFinite = rawWorkingQuad.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
  const workingQuad = allFinite ? normalizeCornerOrder(rawWorkingQuad) : rawWorkingQuad;
  const naturalQuad = allFinite ? workingQuadToNatural(workingQuad, edgeMap) : rawWorkingQuad;

  const quadCheck = checkCandidateQuad(
    workingQuad,
    edgeMap.workingWidth,
    edgeMap.workingHeight,
    options?.quadChecks,
  );

  if (!quadCheck.ok || computeHomography(workingQuad) === null) {
    return {
      kind: 'outer_quad',
      id,
      source,
      quad: naturalQuad,
      workingQuad,
      score: { total: 0, components: { outer: 0, internal: 0, contrast: 0, balance: 0 } },
      gridSupport: {
        outerEdgeSupport: 0,
        internalLineSupport: 0,
        tileInteriorSupport: 0,
        perEdgeSupport: [0, 0, 0, 0],
      },
      rejectionReasons: quadCheck.rejectionReasons.length > 0 ? quadCheck.rejectionReasons : ['invalid_homography'],
    };
  }

  const gridSupport = measureQuadGridSupport(edgeMap, workingQuad, options);
  const contrast = gridSupport.internalLineSupport - gridSupport.tileInteriorSupport;
  const minEdge = Math.min(...gridSupport.perEdgeSupport);
  const balance =
    gridSupport.outerEdgeSupport > 1e-6 ? clamp01(minEdge / gridSupport.outerEdgeSupport) : 0;

  const outerScore = clamp01(gridSupport.outerEdgeSupport);
  const internalScore = clamp01(gridSupport.internalLineSupport);
  const contrastScore = clamp01(contrast);
  const total = clamp01(
    0.3 * outerScore + 0.35 * internalScore + 0.25 * contrastScore + 0.1 * balance,
  );

  const score: GeometryCandidateScore = {
    total,
    components: {
      outer: outerScore,
      internal: internalScore,
      contrast: contrastScore,
      balance,
    },
  };

  const rejectionReasons: string[] = [];
  if (gridSupport.outerEdgeSupport < opts.minOuterEdgeSupport) {
    rejectionReasons.push('outer_edge_support_below_min');
  }
  if (minEdge < opts.minSingleEdgeSupport) {
    rejectionReasons.push('single_edge_support_below_min');
  }
  if (gridSupport.internalLineSupport < opts.minInternalLineSupport) {
    rejectionReasons.push('internal_line_support_below_min');
  }
  if (contrast < opts.minInteriorContrast) {
    rejectionReasons.push('interior_contrast_below_min');
  }
  if (gridSupport.tileInteriorSupport > opts.maxTileInteriorSupport) {
    rejectionReasons.push('tile_interior_support_above_max');
  }
  if (total < opts.minAcceptScore) {
    rejectionReasons.push('score_below_min');
  }

  return {
    kind: 'outer_quad',
    id,
    source,
    quad: naturalQuad,
    workingQuad,
    score,
    gridSupport,
    rejectionReasons,
  };
}

/** Minimum clockwise cyclic-shift mean corner distance between two working quads. */
export function cyclicMeanCornerDistance(a: Quad, b: Quad): number {
  let best = Number.POSITIVE_INFINITY;
  for (const shift of [0, 1, 2, 3] as const) {
    const sb = rotateQuadIndices(b, shift);
    let sum = 0;
    for (let i = 0; i < 4; i += 1) {
      sum += distance2D(a[i]!, sb[i]!);
    }
    const mean = sum / 4;
    if (mean < best) {
      best = mean;
    }
  }
  return best;
}

/**
 * Deterministically sorts and deduplicates candidate quads (keeping the highest-scoring
 * representative per geometric cluster; tie-broken by lexicographic `id`).
 */
export function deduplicateOuterQuadCandidates(
  candidates: readonly OuterQuadCandidate[],
  duplicateCornerDistRatio = DEFAULT_CANDIDATE_A_SCORING_OPTIONS.duplicateCornerDistRatio,
): readonly OuterQuadCandidate[] {
  const sorted = [...candidates].sort((a, b) => {
    if (b.score.total !== a.score.total) {
      return b.score.total - a.score.total;
    }
    return a.id.localeCompare(b.id);
  });

  const kept: OuterQuadCandidate[] = [];
  for (const cand of sorted) {
    const allFinite = cand.workingQuad.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
    if (!allFinite) {
      kept.push(cand);
      continue;
    }
    const candCell = estimateCellWidthFromQuad(cand.workingQuad);
    let isDup = false;
    for (const existing of kept) {
      const exFinite = existing.workingQuad.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
      if (!exFinite) continue;
      const scale = Math.max(candCell, estimateCellWidthFromQuad(existing.workingQuad));
      if (scale <= 0) continue;
      if (cyclicMeanCornerDistance(cand.workingQuad, existing.workingQuad) / scale <= duplicateCornerDistRatio) {
        isDup = true;
        break;
      }
    }
    if (!isDup) {
      kept.push(cand);
    }
  }
  return kept;
}
