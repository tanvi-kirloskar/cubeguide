import type { Point2D, Quad } from '../../../../src/core/types';
import { distance2D } from '../../../../src/vision/geometry';
import { labelConnectedComponents } from '../shared/connected-components';
import type { CandidateRunResult, EdgeMapInput, OuterQuadCandidate } from '../types';
import {
  DEFAULT_CANDIDATE_A_SCORING_OPTIONS,
  deduplicateOuterQuadCandidates,
  evaluateOuterQuadProposal,
  type CandidateAScoringOptions,
} from './scoring';

/**
 * Candidate A1 — Contour / Connected-Component Outer-Face Quad Proposals.
 *
 * Independent of A2 (zero shared proposal code). Consumes only `EdgeMapInput`:
 * 1. Labels 8-connected edge components (`edges > 0`) via Stage 1's shared helper.
 * 2. Keeps components above a minimum pixel count & bounding-box size.
 * 3. Computes each component's deterministic convex hull (Andrew's monotone chain)
 *    using pixel centres `(x + 0.5, y + 0.5)`.
 * 4. Extracts 4-vertex quad proposals from:
 *    - Closed-polygon Douglas-Peucker simplifications at fixed perimeter fractions
 *      `[0.02, 0.04, 0.06, 0.08]`.
 *    - For 5..12-vertex simplified hulls (common with rounded corners or a finger
 *      attached to one edge), intersects the 4 longest hull edges in cyclic order.
 * 5. Validates, deduplicates, and scores every proposal using the shared
 *    annotation-free `scoring.ts` module.
 */

export interface CandidateA1Options {
  /** Minimum edge pixels in a component to consider (default `40` working px). */
  readonly minComponentPixels?: number;
  /** Minimum bounding-box width & height (default `24` working px). */
  readonly minBboxSidePx?: number;
  /** Relative Douglas-Peucker epsilon fractions of hull perimeter. */
  readonly simplifyEpsilonRatios?: readonly number[];
  /** Maximum number of largest components examined (bounds worst-case runtime). */
  readonly maxComponents?: number;
  readonly scoring?: CandidateAScoringOptions;
}

export const DEFAULT_CANDIDATE_A1_OPTIONS: Required<Omit<CandidateA1Options, 'scoring'>> =
  Object.freeze({
    minComponentPixels: 40,
    minBboxSidePx: 24,
    simplifyEpsilonRatios: Object.freeze([0.02, 0.04, 0.06, 0.08]),
    maxComponents: 24,
  });

function cross(o: Point2D, a: Point2D, b: Point2D): number {
  return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

/** Deterministic Andrew's monotone chain convex hull (returns vertices without closing repeat). */
export function computeConvexHull(points: readonly Point2D[]): readonly Point2D[] {
  if (points.length <= 2) return [...points];
  const sorted = [...points].sort((a, b) => (a.x !== b.x ? a.x - b.x : a.y - b.y));
  const lower: Point2D[] = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2]!, lower[lower.length - 1]!, p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper: Point2D[] = [];
  for (let i = sorted.length - 1; i >= 0; i -= 1) {
    const p = sorted[i]!;
    while (upper.length >= 2 && cross(upper[upper.length - 2]!, upper[upper.length - 1]!, p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return [...lower, ...upper];
}

function pointToSegmentDistance(p: Point2D, a: Point2D, b: Point2D): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const lenSq = dx * dx + dy * dy;
  if (lenSq <= 1e-12) return distance2D(p, a);
  const t = Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / lenSq));
  return Math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

function dpOpen(points: readonly Point2D[], epsilon: number): Point2D[] {
  if (points.length <= 2) return [...points];
  const first = points[0]!;
  const last = points[points.length - 1]!;
  let maxDist = -1;
  let splitIdx = 0;
  for (let i = 1; i < points.length - 1; i += 1) {
    const d = pointToSegmentDistance(points[i]!, first, last);
    if (d > maxDist) {
      maxDist = d;
      splitIdx = i;
    }
  }
  if (maxDist > epsilon) {
    const left = dpOpen(points.slice(0, splitIdx + 1), epsilon);
    const right = dpOpen(points.slice(splitIdx), epsilon);
    return [...left.slice(0, -1), ...right];
  }
  return [first, last];
}

/** Deterministic closed-polygon Douglas-Peucker simplification starting at the farthest vertex pair. */
function simplifyClosedPolygon(hull: readonly Point2D[], epsilon: number): readonly Point2D[] {
  if (hull.length <= 4) return [...hull];
  let idxA = 0;
  let maxDist = -1;
  for (let i = 1; i < hull.length; i += 1) {
    const d = distance2D(hull[0]!, hull[i]!);
    if (d > maxDist) {
      maxDist = d;
      idxA = i;
    }
  }
  let idxB = (idxA + 1) % hull.length;
  maxDist = -1;
  for (let i = 0; i < hull.length; i += 1) {
    const d = distance2D(hull[idxA]!, hull[i]!);
    if (d > maxDist) {
      maxDist = d;
      idxB = i;
    }
  }

  const rotated: Point2D[] = [];
  for (let i = 0; i < hull.length; i += 1) {
    rotated.push(hull[(idxA + i) % hull.length]!);
  }
  const bRel = (idxB - idxA + hull.length) % hull.length;
  const arc1 = dpOpen(rotated.slice(0, bRel + 1), epsilon);
  const arc2 = dpOpen([...rotated.slice(bRel), rotated[0]!], epsilon);
  return [...arc1.slice(0, -1), ...arc2.slice(0, -1)];
}

function intersectInfiniteLines(
  a1: Point2D,
  a2: Point2D,
  b1: Point2D,
  b2: Point2D,
): Point2D | null {
  const d1x = a2.x - a1.x;
  const d1y = a2.y - a1.y;
  const d2x = b2.x - b1.x;
  const d2y = b2.y - b1.y;
  const denom = d1x * d2y - d1y * d2x;
  if (!Number.isFinite(denom) || Math.abs(denom) <= 1e-6) return null;
  const t = ((b1.x - a1.x) * d2y - (b1.y - a1.y) * d2x) / denom;
  const x = a1.x + t * d1x;
  const y = a1.y + t * d1y;
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
  return { x, y };
}

/** Intersects the 4 longest edges of a 5..12-vertex hull in cyclic order to recover a quad. */
function quadFromFourLongestHullEdges(poly: readonly Point2D[]): Quad | null {
  if (poly.length < 5 || poly.length > 12) return null;
  const edges = poly.map((p, i) => {
    const next = poly[(i + 1) % poly.length]!;
    return { index: i, a: p, b: next, len: distance2D(p, next) };
  });
  const top4 = [...edges]
    .sort((u, v) => v.len - u.len)
    .slice(0, 4)
    .sort((u, v) => u.index - v.index);

  const corners: Point2D[] = [];
  for (let i = 0; i < 4; i += 1) {
    const e1 = top4[i]!;
    const e2 = top4[(i + 1) % 4]!;
    const p = intersectInfiniteLines(e1.a, e1.b, e2.a, e2.b);
    if (p === null) return null;
    corners.push(p);
  }
  return [corners[0]!, corners[1]!, corners[2]!, corners[3]!];
}

function polygonPerimeter(poly: readonly Point2D[]): number {
  let sum = 0;
  for (let i = 0; i < poly.length; i += 1) {
    sum += distance2D(poly[i]!, poly[(i + 1) % poly.length]!);
  }
  return sum;
}

/** Runs Candidate A1 (contour/component-based outer-quad proposals) on a frozen `EdgeMapInput`. */
export function runCandidateA1(
  edgeMap: EdgeMapInput,
  options?: CandidateA1Options,
): CandidateRunResult<OuterQuadCandidate> {
  const minComponentPixels =
    options?.minComponentPixels ?? DEFAULT_CANDIDATE_A1_OPTIONS.minComponentPixels;
  const minBboxSidePx = options?.minBboxSidePx ?? DEFAULT_CANDIDATE_A1_OPTIONS.minBboxSidePx;
  const simplifyEpsilons =
    options?.simplifyEpsilonRatios ?? DEFAULT_CANDIDATE_A1_OPTIONS.simplifyEpsilonRatios;
  const maxComponents = options?.maxComponents ?? DEFAULT_CANDIDATE_A1_OPTIONS.maxComponents;
  const dupRatio =
    options?.scoring?.duplicateCornerDistRatio ??
    DEFAULT_CANDIDATE_A_SCORING_OPTIONS.duplicateCornerDistRatio;

  const t0 = performance.now();
  const ccl = labelConnectedComponents(edgeMap.edges, edgeMap.workingWidth, edgeMap.workingHeight, {
    connectivity: 8,
    foregroundMode: 'nonzero',
  });
  const cclMs = performance.now() - t0;

  const tProp0 = performance.now();
  const eligibleComponents = ccl.components
    .filter(
      (c) =>
        c.areaPx >= minComponentPixels &&
        c.bbox.width >= minBboxSidePx &&
        c.bbox.height >= minBboxSidePx,
    )
    .sort((a, b) => (b.areaPx !== a.areaPx ? b.areaPx - a.areaPx : a.id - b.id))
    .slice(0, maxComponents);

  const selectedIds = new Set(eligibleComponents.map((c) => c.id));
  const pointsById = new Map<number, Point2D[]>();
  for (const id of selectedIds) {
    pointsById.set(id, []);
  }
  const { workingWidth, workingHeight } = edgeMap;
  for (let y = 0; y < workingHeight; y += 1) {
    const row = y * workingWidth;
    for (let x = 0; x < workingWidth; x += 1) {
      const label = ccl.labels[row + x]!;
      if (selectedIds.has(label)) {
        pointsById.get(label)!.push({ x: x + 0.5, y: y + 0.5 });
      }
    }
  }

  const rawProposals: { id: string; quad: Quad }[] = [];
  for (const comp of eligibleComponents) {
    const pts = pointsById.get(comp.id)!;
    const hull = computeConvexHull(pts);
    if (hull.length < 4) continue;
    const perim = polygonPerimeter(hull);
    if (perim <= 0) continue;

    for (let eIdx = 0; eIdx < simplifyEpsilons.length; eIdx += 1) {
      const eps = simplifyEpsilons[eIdx]! * perim;
      const simplified = simplifyClosedPolygon(hull, eps);
      if (simplified.length === 4) {
        rawProposals.push({
          id: `a1_c${comp.id}_e${eIdx}`,
          quad: [simplified[0]!, simplified[1]!, simplified[2]!, simplified[3]!],
        });
      } else if (simplified.length >= 5 && simplified.length <= 12) {
        const fitted = quadFromFourLongestHullEdges(simplified);
        if (fitted !== null) {
          rawProposals.push({
            id: `a1_c${comp.id}_e${eIdx}_fit`,
            quad: fitted,
          });
        }
      }
    }
  }
  const proposalMs = performance.now() - tProp0;

  const tScore0 = performance.now();
  const evaluated = rawProposals.map((p) =>
    evaluateOuterQuadProposal(p.id, 'contour_quad', p.quad, edgeMap, options?.scoring),
  );
  const dedupedAccepted = deduplicateOuterQuadCandidates(
    evaluated.filter((c) => c.rejectionReasons.length === 0),
    dupRatio,
  );
  const dedupedRejected = deduplicateOuterQuadCandidates(
    evaluated.filter((c) => c.rejectionReasons.length > 0),
    dupRatio,
  );
  const scoringMs = performance.now() - tScore0;

  const topCandidateId = dedupedAccepted[0]?.id ?? null;
  const ambiguityMargin =
    dedupedAccepted.length >= 2
      ? dedupedAccepted[0]!.score.total - dedupedAccepted[1]!.score.total
      : null;

  return {
    candidateType: 'outer_quad',
    frameId: edgeMap.sourceId ?? 'unknown',
    pipelineId: edgeMap.pipelineId,
    naturalWidth: edgeMap.width,
    naturalHeight: edgeMap.height,
    workingWidth: edgeMap.workingWidth,
    workingHeight: edgeMap.workingHeight,
    scaleX: edgeMap.scaleX,
    scaleY: edgeMap.scaleY,
    acceptedCandidates: dedupedAccepted,
    rejectedCandidates: dedupedRejected,
    topCandidateId,
    ambiguityMargin,
    stageTimingsMs: {
      connectedComponentsMs: cclMs,
      proposalMs,
      scoringMs,
      totalMs: cclMs + proposalMs + scoringMs,
    },
  };
}
