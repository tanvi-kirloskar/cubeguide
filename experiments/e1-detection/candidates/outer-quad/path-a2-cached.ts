import type { DetectionResult, Point2D, Quad } from '../../../../src/core/types';
import type { FaceDetector, ImageFrame } from '../../../../src/vision/detection';
import { runProvisionalEdgeBaseline } from '../edge-baseline';
import type { CandidateRunResult, EdgeMapInput, OuterQuadCandidate } from '../types';
import {
  DEFAULT_CANDIDATE_A2_OPTIONS,
  detectStraightLines,
  type CandidateA2Options,
  type HoughLinePeak,
} from './path-a2-segments';
import { DEFAULT_CANDIDATE_A_SCORING_OPTIONS } from './scoring';
import {
  deduplicateOuterQuadCandidatesCached,
  evaluateOuterQuadProposalCached,
} from './scoring-cached';

/**
 * E1.1b.4 P0 — Experimental Candidate A2-Cached.
 *
 * Separately identifiable experimental wrapper that pairs the exact same
 * frozen A2 Hough line detection and straight-line quad assembly from
 * `path-a2-segments.ts` with the bit-exact homography-cached scorer in
 * `scoring-cached.ts`.
 *
 * Preserves frozen `path-a2-segments.ts`, `scoring.ts`, and `candidate-a.ts`
 * completely untouched.
 *
 * Production boundary: lives strictly under `experiments/e1-detection/`.
 */

export const CANDIDATE_A2_CACHED_ID = 'candidate-a2-cached-segments' as const;

function angleDiffDeg180(a: number, b: number): number {
  const diff = Math.abs(a - b) % 180;
  return diff > 90 ? 180 - diff : diff;
}

function intersectNormalLines(l1: HoughLinePeak, l2: HoughLinePeak): Point2D | null {
  const det = l1.cosT * l2.sinT - l2.cosT * l1.sinT;
  if (!Number.isFinite(det) || Math.abs(det) <= 1e-4) return null;
  const x = (l1.rho * l2.sinT - l2.rho * l1.sinT) / det;
  const y = (l1.cosT * l2.rho - l2.cosT * l1.rho) / det;
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
  return { x, y };
}

/**
 * Runs experimental Candidate A2-Cached (frozen A2 Hough + assembly paired with
 * `evaluateOuterQuadProposalCached` and `deduplicateOuterQuadCandidatesCached`).
 */
export function runCandidateA2Cached(
  edgeMap: EdgeMapInput,
  options?: CandidateA2Options,
): CandidateRunResult<OuterQuadCandidate> {
  const maxParallelDiffDeg =
    options?.maxParallelDiffDeg ?? DEFAULT_CANDIDATE_A2_OPTIONS.maxParallelDiffDeg;
  const minPairAngleDeg = options?.minPairAngleDeg ?? DEFAULT_CANDIDATE_A2_OPTIONS.minPairAngleDeg;
  const maxPairAngleDeg = options?.maxPairAngleDeg ?? DEFAULT_CANDIDATE_A2_OPTIONS.maxPairAngleDeg;
  const maxProposals = options?.maxProposals ?? DEFAULT_CANDIDATE_A2_OPTIONS.maxProposals;
  const dupRatio =
    options?.scoring?.duplicateCornerDistRatio ??
    DEFAULT_CANDIDATE_A_SCORING_OPTIONS.duplicateCornerDistRatio;

  const tHough0 = performance.now();
  const lines = detectStraightLines(edgeMap, options);
  const houghMs = performance.now() - tHough0;

  const tAsm0 = performance.now();
  const minSidePx = Math.max(16, Math.min(edgeMap.workingWidth, edgeMap.workingHeight) * 0.08);
  const marginX = edgeMap.workingWidth * 0.25;
  const marginY = edgeMap.workingHeight * 0.25;

  const parallelPairs: { i: number; j: number; meanTheta: number; voteSum: number }[] = [];
  for (let i = 0; i < lines.length; i += 1) {
    for (let j = i + 1; j < lines.length; j += 1) {
      const l1 = lines[i]!;
      const l2 = lines[j]!;
      const diff = angleDiffDeg180(l1.thetaDeg, l2.thetaDeg);
      if (diff > maxParallelDiffDeg) continue;

      const samePolarity = Math.abs(l1.thetaDeg - l2.thetaDeg) <= 90;
      const rhoGap = samePolarity ? Math.abs(l1.rho - l2.rho) : Math.abs(l1.rho + l2.rho);
      if (rhoGap < minSidePx) continue;

      const dRad1 = (l1.thetaDeg * 2 * Math.PI) / 180;
      const dRad2 = (l2.thetaDeg * 2 * Math.PI) / 180;
      let meanTheta =
        (Math.atan2(Math.sin(dRad1) + Math.sin(dRad2), Math.cos(dRad1) + Math.cos(dRad2)) * 90) /
        Math.PI;
      if (meanTheta < 0) meanTheta += 180;

      parallelPairs.push({ i, j, meanTheta, voteSum: l1.votes + l2.votes });
    }
  }

  interface RawQuadProposal {
    readonly id: string;
    readonly quad: Quad;
    readonly voteProduct: number;
  }
  const assembled: RawQuadProposal[] = [];

  for (let aIdx = 0; aIdx < parallelPairs.length; aIdx += 1) {
    const pA = parallelPairs[aIdx]!;
    for (let bIdx = aIdx + 1; bIdx < parallelPairs.length; bIdx += 1) {
      const pB = parallelPairs[bIdx]!;
      if (pA.i === pB.i || pA.i === pB.j || pA.j === pB.i || pA.j === pB.j) continue;
      const pairAngle = angleDiffDeg180(pA.meanTheta, pB.meanTheta);
      if (pairAngle < minPairAngleDeg || pairAngle > maxPairAngleDeg) continue;

      const a1 = lines[pA.i]!;
      const a2 = lines[pA.j]!;
      const b1 = lines[pB.i]!;
      const b2 = lines[pB.j]!;

      const c0 = intersectNormalLines(a1, b1);
      const c1 = intersectNormalLines(a1, b2);
      const c2 = intersectNormalLines(a2, b2);
      const c3 = intersectNormalLines(a2, b1);
      if (c0 === null || c1 === null || c2 === null || c3 === null) continue;

      const corners = [c0, c1, c2, c3];
      if (
        corners.some(
          (p) =>
            p.x < -marginX ||
            p.x > edgeMap.workingWidth + marginX ||
            p.y < -marginY ||
            p.y > edgeMap.workingHeight + marginY,
        )
      ) {
        continue;
      }

      assembled.push({
        id: `a2_l${pA.i}_${pA.j}_l${pB.i}_${pB.j}`,
        quad: [c0, c1, c2, c3],
        voteProduct: pA.voteSum * pB.voteSum,
      });
    }
  }

  assembled.sort((u, v) =>
    v.voteProduct !== u.voteProduct ? v.voteProduct - u.voteProduct : u.id.localeCompare(v.id),
  );
  const topProposals = assembled.slice(0, maxProposals);
  const assemblyMs = performance.now() - tAsm0;

  const tScore0 = performance.now();
  const evaluated = topProposals.map((p) =>
    evaluateOuterQuadProposalCached(p.id, 'segment_assembly', p.quad, edgeMap, options?.scoring),
  );
  const dedupedAccepted = deduplicateOuterQuadCandidatesCached(
    evaluated.filter((c) => c.rejectionReasons.length === 0),
    dupRatio,
  );
  const dedupedRejected = deduplicateOuterQuadCandidatesCached(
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
      houghLinesMs: houghMs,
      assemblyMs,
      scoringMs,
      totalMs: houghMs + assemblyMs + scoringMs,
    },
  };
}

export interface CandidateA2CachedAdapterOptions {
  readonly a2?: CandidateA2Options;
  /** Minimum margin between top-1 and top-2 accepted candidates to avoid `'low_confidence'`. */
  readonly ambiguityMarginThreshold?: number;
}

/**
 * Experiment-only `FaceDetector` adapter for Candidate A2-Cached.
 * Mirrors `createCandidateABenchmarkAdapter({ variant: 'A2' })` semantics exactly.
 */
export function createCandidateA2CachedBenchmarkAdapter(
  options?: CandidateA2CachedAdapterOptions,
): FaceDetector {
  const ambiguityThreshold = options?.ambiguityMarginThreshold ?? 0.1;
  return {
    name: `${CANDIDATE_A2_CACHED_ID} (experiment-only)`,
    version: '0.1.0-exp',
    detect(frame: ImageFrame): DetectionResult {
      const t0 = performance.now();
      const baseline = runProvisionalEdgeBaseline(frame);
      const run = runCandidateA2Cached(baseline.edgeMap, options?.a2);
      const latencyMs = performance.now() - t0;

      const top =
        run.topCandidateId !== null
          ? run.acceptedCandidates.find((c) => c.id === run.topCandidateId) ?? null
          : null;

      if (top === null) {
        return {
          status: 'not_detected',
          timestampMs: frame.timestampMs,
          quad: null,
          confidence: 0,
          latencyMs,
          ...(frame.frameIndex !== undefined ? { frameIndex: frame.frameIndex } : {}),
          ...(frame.sourceId !== undefined ? { sourceId: frame.sourceId } : {}),
          message: 'No accepted A2-Cached outer-quad candidate.',
        };
      }

      const isAmbiguous =
        run.acceptedCandidates.length >= 2 &&
        run.ambiguityMargin !== null &&
        run.ambiguityMargin < ambiguityThreshold;

      return {
        status: isAmbiguous ? 'low_confidence' : 'detected',
        timestampMs: frame.timestampMs,
        quad: top.quad,
        confidence: top.score.total,
        latencyMs,
        ...(frame.frameIndex !== undefined ? { frameIndex: frame.frameIndex } : {}),
        ...(frame.sourceId !== undefined ? { sourceId: frame.sourceId } : {}),
        message: isAmbiguous
          ? `Ambiguous A2-Cached candidates (margin ${run.ambiguityMargin?.toFixed(3)}).`
          : `Heuristic A2-Cached score ${top.score.total.toFixed(3)} (not calibrated probability).`,
      };
    },
  };
}
