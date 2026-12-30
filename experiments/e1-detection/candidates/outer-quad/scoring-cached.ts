import type { Point2D, Quad } from '../../../../src/core/types';
import {
  computeHomography,
  estimateCellWidthFromQuad,
  normalizeCornerOrder,
  UNIT_STICKER_CENTERS,
  type Matrix3x3,
} from '../../../../src/vision/geometry';
import { workingQuadToNatural } from '../edge-baseline';
import { checkCandidateQuad } from '../shared/quad-checks';
import {
  cyclicMeanCornerDistance,
  DEFAULT_CANDIDATE_A_SCORING_OPTIONS,
  type CandidateAScoringOptions,
} from './scoring';
import type {
  EdgeMapInput,
  GeometryCandidateScore,
  GridSupportMetrics,
  OuterQuadCandidate,
  OuterQuadSource,
} from './types-local';

/**
 * E1.1b.4 P0 — Separately named homography-cached scoring path for Candidate A.
 *
 * Preserves the original frozen `scoring.ts` completely untouched while
 * eliminating redundant per-sample `computeHomography()` solves, `.flat()`
 * finite-check allocations, and repeated constant UV array builds:
 * - Computes `computeHomography(workingQuad)` **once** per proposal.
 * - Projects all sample points using the cached 3x3 `forward` matrix with the
 *   exact same homogeneous arithmetic and `EPS = 1e-9` guard as `quad-geometry.ts`.
 * - Reuses packed `Float64Array` UV sample plans (default plan built once at
 *   module load; custom UV configs cached in a bounded `Map`).
 * - Preserves identical arithmetic operation order, thresholds, weights,
 *   rejection reason ordering, and deduplication tie-breaking.
 *
 * Does NOT replace the frozen implementation in `path-a1-contour.ts` or
 * `path-a2-segments.ts`.
 */

const EPS = 1e-9;
const MAX_CACHED_UV_PLANS = 16;

interface ResolvedScoringOptions {
  readonly edgeTolerancePx: number;
  readonly outerSamplesPerSide: number;
  readonly gridLineSamples: number;
  readonly intersectionSkipHalfWidth: number;
  readonly outerTileCoreRadius: number;
  readonly centreCapSafeRadius: number;
  readonly patchSamplesPerAxis: number;
  readonly minOuterEdgeSupport: number;
  readonly minSingleEdgeSupport: number;
  readonly minInternalLineSupport: number;
  readonly minInteriorContrast: number;
  readonly maxTileInteriorSupport: number;
  readonly minAcceptScore: number;
  readonly duplicateCornerDistRatio: number;
}

/** Packed `[u0, v0, u1, v1, ...]` sample coordinates for zero-allocation iteration. */
export interface ScoringUvPlan {
  readonly outerTop: Float64Array;
  readonly outerRight: Float64Array;
  readonly outerBottom: Float64Array;
  readonly outerLeft: Float64Array;
  readonly internal: Float64Array;
  readonly interior: Float64Array;
}

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return value < 0 ? 0 : value > 1 ? 1 : value;
}

function resolveScoringOptions(options?: CandidateAScoringOptions): ResolvedScoringOptions {
  if (options === undefined) {
    return DEFAULT_CANDIDATE_A_SCORING_OPTIONS;
  }
  return {
    edgeTolerancePx: options.edgeTolerancePx ?? DEFAULT_CANDIDATE_A_SCORING_OPTIONS.edgeTolerancePx,
    outerSamplesPerSide:
      options.outerSamplesPerSide ?? DEFAULT_CANDIDATE_A_SCORING_OPTIONS.outerSamplesPerSide,
    gridLineSamples: options.gridLineSamples ?? DEFAULT_CANDIDATE_A_SCORING_OPTIONS.gridLineSamples,
    intersectionSkipHalfWidth:
      options.intersectionSkipHalfWidth ??
      DEFAULT_CANDIDATE_A_SCORING_OPTIONS.intersectionSkipHalfWidth,
    outerTileCoreRadius:
      options.outerTileCoreRadius ?? DEFAULT_CANDIDATE_A_SCORING_OPTIONS.outerTileCoreRadius,
    centreCapSafeRadius:
      options.centreCapSafeRadius ?? DEFAULT_CANDIDATE_A_SCORING_OPTIONS.centreCapSafeRadius,
    patchSamplesPerAxis:
      options.patchSamplesPerAxis ?? DEFAULT_CANDIDATE_A_SCORING_OPTIONS.patchSamplesPerAxis,
    minOuterEdgeSupport:
      options.minOuterEdgeSupport ?? DEFAULT_CANDIDATE_A_SCORING_OPTIONS.minOuterEdgeSupport,
    minSingleEdgeSupport:
      options.minSingleEdgeSupport ?? DEFAULT_CANDIDATE_A_SCORING_OPTIONS.minSingleEdgeSupport,
    minInternalLineSupport:
      options.minInternalLineSupport ??
      DEFAULT_CANDIDATE_A_SCORING_OPTIONS.minInternalLineSupport,
    minInteriorContrast:
      options.minInteriorContrast ?? DEFAULT_CANDIDATE_A_SCORING_OPTIONS.minInteriorContrast,
    maxTileInteriorSupport:
      options.maxTileInteriorSupport ??
      DEFAULT_CANDIDATE_A_SCORING_OPTIONS.maxTileInteriorSupport,
    minAcceptScore: options.minAcceptScore ?? DEFAULT_CANDIDATE_A_SCORING_OPTIONS.minAcceptScore,
    duplicateCornerDistRatio:
      options.duplicateCornerDistRatio ??
      DEFAULT_CANDIDATE_A_SCORING_OPTIONS.duplicateCornerDistRatio,
  };
}

function packPairs(pairs: readonly number[]): Float64Array {
  return Float64Array.from(pairs);
}

/** Builds a packed immutable UV sample plan matching `scoring.ts` sample order exactly. */
export function buildScoringUvPlan(opts: {
  readonly outerSamplesPerSide: number;
  readonly gridLineSamples: number;
  readonly intersectionSkipHalfWidth: number;
  readonly outerTileCoreRadius: number;
  readonly centreCapSafeRadius: number;
  readonly patchSamplesPerAxis: number;
}): ScoringUvPlan {
  const n = opts.outerSamplesPerSide;
  const top: number[] = [];
  const right: number[] = [];
  const bottom: number[] = [];
  const left: number[] = [];
  for (let i = 0; i < n; i += 1) {
    const t = (i + 0.5) / n;
    top.push(t, 0);
    right.push(1, t);
    bottom.push(t, 1);
    left.push(0, t);
  }

  const internal: number[] = [];
  const seams = [1 / 3, 2 / 3];
  const skip = opts.intersectionSkipHalfWidth;
  for (let sIdx = 0; sIdx < seams.length; sIdx += 1) {
    const s = seams[sIdx]!;
    for (let i = 0; i < opts.gridLineSamples; i += 1) {
      const t = (i + 0.5) / opts.gridLineSamples;
      if (Math.abs(t - 1 / 3) < skip || Math.abs(t - 2 / 3) < skip) continue;
      internal.push(s, t);
      internal.push(t, s);
    }
  }

  const interior: number[] = [];
  const k = Math.max(1, opts.patchSamplesPerAxis);
  for (let i = 0; i < UNIT_STICKER_CENTERS.length; i += 1) {
    const center = UNIT_STICKER_CENTERS[i]!;
    const r = i === 4 ? opts.centreCapSafeRadius : opts.outerTileCoreRadius;
    if (r <= 0) continue;
    for (let iy = 0; iy < k; iy += 1) {
      const dy = k === 1 ? 0 : ((iy / (k - 1)) * 2 - 1) * r;
      for (let ix = 0; ix < k; ix += 1) {
        const dx = k === 1 ? 0 : ((ix / (k - 1)) * 2 - 1) * r;
        interior.push(center.x + dx, center.y + dy);
      }
    }
  }

  return {
    outerTop: packPairs(top),
    outerRight: packPairs(right),
    outerBottom: packPairs(bottom),
    outerLeft: packPairs(left),
    internal: packPairs(internal),
    interior: packPairs(interior),
  };
}

const DEFAULT_UV_PLAN: ScoringUvPlan = buildScoringUvPlan(DEFAULT_CANDIDATE_A_SCORING_OPTIONS);
const uvPlanCache = new Map<string, ScoringUvPlan>();

function getUvPlan(opts: ResolvedScoringOptions): ScoringUvPlan {
  if (
    opts.outerSamplesPerSide === DEFAULT_CANDIDATE_A_SCORING_OPTIONS.outerSamplesPerSide &&
    opts.gridLineSamples === DEFAULT_CANDIDATE_A_SCORING_OPTIONS.gridLineSamples &&
    opts.intersectionSkipHalfWidth ===
      DEFAULT_CANDIDATE_A_SCORING_OPTIONS.intersectionSkipHalfWidth &&
    opts.outerTileCoreRadius === DEFAULT_CANDIDATE_A_SCORING_OPTIONS.outerTileCoreRadius &&
    opts.centreCapSafeRadius === DEFAULT_CANDIDATE_A_SCORING_OPTIONS.centreCapSafeRadius &&
    opts.patchSamplesPerAxis === DEFAULT_CANDIDATE_A_SCORING_OPTIONS.patchSamplesPerAxis
  ) {
    return DEFAULT_UV_PLAN;
  }

  const key = `${opts.outerSamplesPerSide}|${opts.gridLineSamples}|${opts.intersectionSkipHalfWidth}|${opts.outerTileCoreRadius}|${opts.centreCapSafeRadius}|${opts.patchSamplesPerAxis}`;
  const cached = uvPlanCache.get(key);
  if (cached !== undefined) {
    return cached;
  }
  const plan = buildScoringUvPlan(opts);
  if (uvPlanCache.size >= MAX_CACHED_UV_PLANS) {
    const oldestKey = uvPlanCache.keys().next().value;
    if (oldestKey !== undefined) {
      uvPlanCache.delete(oldestKey);
    }
  }
  uvPlanCache.set(key, plan);
  return plan;
}

/** Projects a single `(u, v)` coordinate using a precomputed forward homography matrix. */
export function projectFacePointWithMatrix(
  forward: Matrix3x3,
  u: number,
  v: number,
): Point2D {
  if (!Number.isFinite(u) || !Number.isFinite(v)) {
    throw new Error('Cannot project face point: homogeneous divisor is zero.');
  }
  const w = forward[2][0] * u + forward[2][1] * v + forward[2][2];
  if (!Number.isFinite(w) || Math.abs(w) <= EPS) {
    throw new Error('Cannot project face point: homogeneous divisor is zero.');
  }
  const x = (forward[0][0] * u + forward[0][1] * v + forward[0][2]) / w;
  const y = (forward[1][0] * u + forward[1][1] * v + forward[1][2]) / w;
  if (!Number.isFinite(x) || !Number.isFinite(y)) {
    throw new Error('Cannot project face point: homogeneous divisor is zero.');
  }
  return { x, y };
}

function sampleSupportFractionCached(
  edgeMap: EdgeMapInput,
  forward: Matrix3x3,
  uvs: Float64Array,
  tolerancePx: number,
): number {
  const count = uvs.length >> 1;
  if (count === 0) return 0;

  const { workingWidth, workingHeight, edges } = edgeMap;
  const maxX = workingWidth - 1;
  const maxY = workingHeight - 1;

  const m00 = forward[0][0];
  const m01 = forward[0][1];
  const m02 = forward[0][2];
  const m10 = forward[1][0];
  const m11 = forward[1][1];
  const m12 = forward[1][2];
  const m20 = forward[2][0];
  const m21 = forward[2][1];
  const m22 = forward[2][2];

  let hits = 0;
  for (let i = 0; i < uvs.length; i += 2) {
    const u = uvs[i]!;
    const v = uvs[i + 1]!;
    const w = m20 * u + m21 * v + m22;
    if (!Number.isFinite(w) || Math.abs(w) <= EPS) {
      throw new Error('Cannot project face point: homogeneous divisor is zero.');
    }
    const px = (m00 * u + m01 * v + m02) / w;
    const py = (m10 * u + m11 * v + m12) / w;
    if (!Number.isFinite(px) || !Number.isFinite(py)) {
      throw new Error('Cannot project face point: homogeneous divisor is zero.');
    }

    const cx = Math.floor(px);
    const cy = Math.floor(py);
    const x0 = cx - tolerancePx < 0 ? 0 : cx - tolerancePx;
    const x1 = cx + tolerancePx > maxX ? maxX : cx + tolerancePx;
    const y0 = cy - tolerancePx < 0 ? 0 : cy - tolerancePx;
    const y1 = cy + tolerancePx > maxY ? maxY : cy + tolerancePx;

    let found = false;
    for (let y = y0; y <= y1 && !found; y += 1) {
      const row = y * workingWidth;
      for (let x = x0; x <= x1; x += 1) {
        if (edges[row + x]! > 0) {
          found = true;
          break;
        }
      }
    }
    if (found) {
      hits += 1;
    }
  }
  return hits / count;
}

function measureWithForwardMatrix(
  edgeMap: EdgeMapInput,
  forward: Matrix3x3,
  plan: ScoringUvPlan,
  tolerancePx: number,
): GridSupportMetrics {
  const perEdgeSupport: [number, number, number, number] = [
    sampleSupportFractionCached(edgeMap, forward, plan.outerTop, tolerancePx),
    sampleSupportFractionCached(edgeMap, forward, plan.outerRight, tolerancePx),
    sampleSupportFractionCached(edgeMap, forward, plan.outerBottom, tolerancePx),
    sampleSupportFractionCached(edgeMap, forward, plan.outerLeft, tolerancePx),
  ];
  const outerEdgeSupport =
    (perEdgeSupport[0] + perEdgeSupport[1] + perEdgeSupport[2] + perEdgeSupport[3]) / 4;
  const internalLineSupport = sampleSupportFractionCached(
    edgeMap,
    forward,
    plan.internal,
    tolerancePx,
  );
  const tileInteriorSupport = sampleSupportFractionCached(
    edgeMap,
    forward,
    plan.interior,
    tolerancePx,
  );

  return {
    outerEdgeSupport,
    internalLineSupport,
    tileInteriorSupport,
    perEdgeSupport,
  };
}

/** Homography-cached equivalent of `measureQuadGridSupport`. */
export function measureQuadGridSupportCached(
  edgeMap: EdgeMapInput,
  workingQuad: Quad,
  options?: CandidateAScoringOptions,
  uvPlan?: ScoringUvPlan,
): GridSupportMetrics {
  const homography = computeHomography(workingQuad);
  if (homography === null) {
    throw new Error('Cannot project face point: quad is degenerate or non-convex.');
  }
  const opts = resolveScoringOptions(options);
  const plan = uvPlan ?? getUvPlan(opts);
  return measureWithForwardMatrix(edgeMap, homography.forward, plan, opts.edgeTolerancePx);
}

/**
 * Homography-cached equivalent of `evaluateOuterQuadProposal`.
 * Computes `computeHomography(workingQuad)` at most once per proposal and
 * preserves exact rejection reasons, ordering, and scores.
 */
export function evaluateOuterQuadProposalCached(
  id: string,
  source: OuterQuadSource,
  rawWorkingQuad: Quad,
  edgeMap: EdgeMapInput,
  options?: CandidateAScoringOptions,
  uvPlan?: ScoringUvPlan,
): OuterQuadCandidate {
  const opts = resolveScoringOptions(options);
  const allFinite =
    Number.isFinite(rawWorkingQuad[0].x) &&
    Number.isFinite(rawWorkingQuad[0].y) &&
    Number.isFinite(rawWorkingQuad[1].x) &&
    Number.isFinite(rawWorkingQuad[1].y) &&
    Number.isFinite(rawWorkingQuad[2].x) &&
    Number.isFinite(rawWorkingQuad[2].y) &&
    Number.isFinite(rawWorkingQuad[3].x) &&
    Number.isFinite(rawWorkingQuad[3].y);

  const workingQuad = allFinite ? normalizeCornerOrder(rawWorkingQuad) : rawWorkingQuad;
  const naturalQuad = allFinite ? workingQuadToNatural(workingQuad, edgeMap) : rawWorkingQuad;

  const requireHomography = options?.quadChecks?.requireHomography ?? true;
  const homography = allFinite ? computeHomography(workingQuad) : null;

  const quadCheck = checkCandidateQuad(workingQuad, edgeMap.workingWidth, edgeMap.workingHeight, {
    ...options?.quadChecks,
    requireHomography: false,
  });

  const checkReasons =
    requireHomography && homography === null && allFinite
      ? (() => {
          const out = [...quadCheck.rejectionReasons];
          const boundsIdx = out.indexOf('out_of_image_bounds');
          if (boundsIdx === -1) {
            out.push('invalid_homography');
          } else {
            out.splice(boundsIdx, 0, 'invalid_homography');
          }
          return out;
        })()
      : quadCheck.rejectionReasons;

  if (checkReasons.length > 0 || homography === null) {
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
      rejectionReasons: checkReasons.length > 0 ? checkReasons : ['invalid_homography'],
    };
  }

  const plan = uvPlan ?? getUvPlan(opts);
  const gridSupport = measureWithForwardMatrix(
    edgeMap,
    homography.forward,
    plan,
    opts.edgeTolerancePx,
  );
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

/**
 * Equivalent of `deduplicateOuterQuadCandidates` that caches finiteness and
 * `estimateCellWidthFromQuad()` once per candidate before the cluster loop.
 */
export function deduplicateOuterQuadCandidatesCached(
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
  const keptMeta: { readonly isFinite: boolean; readonly cellWidth: number }[] = [];

  for (let i = 0; i < sorted.length; i += 1) {
    const cand = sorted[i]!;
    const q = cand.workingQuad;
    const candFinite =
      Number.isFinite(q[0].x) &&
      Number.isFinite(q[0].y) &&
      Number.isFinite(q[1].x) &&
      Number.isFinite(q[1].y) &&
      Number.isFinite(q[2].x) &&
      Number.isFinite(q[2].y) &&
      Number.isFinite(q[3].x) &&
      Number.isFinite(q[3].y);

    if (!candFinite) {
      kept.push(cand);
      keptMeta.push({ isFinite: false, cellWidth: 0 });
      continue;
    }

    const candCell = estimateCellWidthFromQuad(q);
    let isDup = false;
    for (let j = 0; j < kept.length; j += 1) {
      const meta = keptMeta[j]!;
      if (!meta.isFinite) continue;
      const scale = candCell >= meta.cellWidth ? candCell : meta.cellWidth;
      if (scale <= 0) continue;
      if (
        cyclicMeanCornerDistance(q, kept[j]!.workingQuad) / scale <=
        duplicateCornerDistRatio
      ) {
        isDup = true;
        break;
      }
    }
    if (!isDup) {
      kept.push(cand);
      keptMeta.push({ isFinite: true, cellWidth: candCell });
    }
  }
  return kept;
}
