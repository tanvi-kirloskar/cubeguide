import type { Point2D, Quad } from '../../../../src/core/types';
import type { CandidateRunResult, EdgeMapInput, OuterQuadCandidate } from '../types';
import {
  DEFAULT_CANDIDATE_A_SCORING_OPTIONS,
  deduplicateOuterQuadCandidates,
  evaluateOuterQuadProposal,
  type CandidateAScoringOptions,
} from './scoring';

/**
 * Candidate A2 — Straight-Line Segment Assembly Outer-Face Quad Proposals.
 *
 * Independent of A1 (zero connected-component or contour-hull reuse).
 * Consumes only `EdgeMapInput` (`edges`, `directionBins`):
 * 1. Runs a gradient-guided Hough transform over thin 1-px NMS edge pixels:
 *    - `theta` in `[0°, 180°)` with `2°` bins (`90` angles), `rho` in `1 px` bins.
 *    - Each edge pixel votes only within `±28°` of its quantized NMS normal
 *      direction (`directionBins`: 0->0°, 1->45°, 2->90°, 3->135°).
 * 2. Applies local `(rho, theta)` NMS to suppress duplicate parallel responses
 *    (including stickerless double bevels) and selects up to `maxLines` peaks.
 * 3. Forms candidate quads by intersecting compatible near-parallel pairs
 *    `(a1, a2)` with near-perpendicular pairs `(b1, b2)` (`angleDiff <= 25°`
 *    within each pair for perspective convergence, `55°..125°` between pairs).
 * 4. Caps scored proposals deterministically by combined line-vote support,
 *    then validates, deduplicates, and scores via the exact same `scoring.ts`
 *    used by A1.
 */

export interface CandidateA2Options {
  /** Angular resolution in degrees (default `2°`, 90 bins across `[0°, 180°)`). */
  readonly thetaStepDeg?: number;
  /** Minimum accumulator votes for a line peak (default auto-scaled from `minDim * 0.08`, min `18`). */
  readonly minLineVotes?: number;
  /** Suppression radius in `rho` (working px) during Hough peak NMS (default `6`). */
  readonly peakNmsRhoPx?: number;
  /** Suppression radius in `theta` bins during Hough peak NMS (default `4` bins = `8°`). */
  readonly peakNmsThetaBins?: number;
  /** Maximum top line peaks kept for quad assembly (default `18`). */
  readonly maxLines?: number;
  /** Maximum angle difference within an opposite-edge pair (allows perspective, default `25°`). */
  readonly maxParallelDiffDeg?: number;
  /** Allowed angle range between the two opposite-edge families (default `[55°, 125°]`). */
  readonly minPairAngleDeg?: number;
  readonly maxPairAngleDeg?: number;
  /** Maximum candidate quads passed to grid scoring (default `80`). */
  readonly maxProposals?: number;
  readonly scoring?: CandidateAScoringOptions;
}

export const DEFAULT_CANDIDATE_A2_OPTIONS: Required<
  Omit<CandidateA2Options, 'minLineVotes' | 'scoring'>
> = Object.freeze({
  thetaStepDeg: 2,
  peakNmsRhoPx: 6,
  peakNmsThetaBins: 4,
  maxLines: 18,
  maxParallelDiffDeg: 25,
  minPairAngleDeg: 55,
  maxPairAngleDeg: 125,
  maxProposals: 80,
});

export interface HoughLinePeak {
  readonly rho: number;
  readonly thetaDeg: number;
  readonly cosT: number;
  readonly sinT: number;
  readonly votes: number;
}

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

/** Detects top straight line peaks from thin NMS edges using direction-guided Hough voting. */
export function detectStraightLines(
  edgeMap: EdgeMapInput,
  options?: CandidateA2Options,
): readonly HoughLinePeak[] {
  const thetaStepDeg = options?.thetaStepDeg ?? DEFAULT_CANDIDATE_A2_OPTIONS.thetaStepDeg;
  const peakNmsRhoPx = options?.peakNmsRhoPx ?? DEFAULT_CANDIDATE_A2_OPTIONS.peakNmsRhoPx;
  const peakNmsThetaBins =
    options?.peakNmsThetaBins ?? DEFAULT_CANDIDATE_A2_OPTIONS.peakNmsThetaBins;
  const maxLines = options?.maxLines ?? DEFAULT_CANDIDATE_A2_OPTIONS.maxLines;

  const { workingWidth, workingHeight, edges, directionBins } = edgeMap;
  const minLineVotes =
    options?.minLineVotes ?? Math.max(18, Math.round(Math.min(workingWidth, workingHeight) * 0.08));

  const thetaCount = Math.max(1, Math.round(180 / thetaStepDeg));
  const cosTable = new Float32Array(thetaCount);
  const sinTable = new Float32Array(thetaCount);
  const thetaBinsByDir: number[][] = [[], [], [], []];
  const centerAngles = [0, 45, 90, 135];
  const voteHalfWindowDeg = 28; // ±22.5° quantization bin + 5.5° boundary margin

  for (let t = 0; t < thetaCount; t += 1) {
    const deg = t * thetaStepDeg;
    const rad = (deg * Math.PI) / 180;
    cosTable[t] = Math.cos(rad);
    sinTable[t] = Math.sin(rad);
    for (let dir = 0; dir < 4; dir += 1) {
      if (angleDiffDeg180(deg, centerAngles[dir]!) <= voteHalfWindowDeg) {
        thetaBinsByDir[dir]!.push(t);
      }
    }
  }

  const maxRho = Math.ceil(Math.hypot(workingWidth, workingHeight));
  const rhoCount = maxRho * 2 + 1;
  const accum = new Uint32Array(thetaCount * rhoCount);

  for (let y = 0; y < workingHeight; y += 1) {
    const row = y * workingWidth;
    const py = y + 0.5;
    for (let x = 0; x < workingWidth; x += 1) {
      const idx = row + x;
      if (edges[idx]! === 0) continue;
      const px = x + 0.5;
      const dir = directionBins[idx]! & 3;
      const bins = thetaBinsByDir[dir]!;
      for (let b = 0; b < bins.length; b += 1) {
        const t = bins[b]!;
        const rhoIdx = Math.round(px * cosTable[t]! + py * sinTable[t]!) + maxRho;
        if (rhoIdx >= 0 && rhoIdx < rhoCount) {
          accum[t * rhoCount + rhoIdx] = accum[t * rhoCount + rhoIdx]! + 1;
        }
      }
    }
  }

  // Extract raw local maxima above threshold (toroidal wrap on theta around 0°/180°).
  const rawPeaks: HoughLinePeak[] = [];
  for (let t = 0; t < thetaCount; t += 1) {
    const rowOffset = t * rhoCount;
    for (let r = 0; r < rhoCount; r += 1) {
      const votes = accum[rowOffset + r]!;
      if (votes < minLineVotes) continue;
      rawPeaks.push({
        rho: r - maxRho,
        thetaDeg: t * thetaStepDeg,
        cosT: cosTable[t]!,
        sinT: sinTable[t]!,
        votes,
      });
    }
  }

  rawPeaks.sort((a, b) => {
    if (b.votes !== a.votes) return b.votes - a.votes;
    if (a.thetaDeg !== b.thetaDeg) return a.thetaDeg - b.thetaDeg;
    return a.rho - b.rho;
  });

  // Greedy peak suppression respecting 180° polarity flip: (rho, theta) == (-rho, theta+180°).
  const peaks: HoughLinePeak[] = [];
  const thetaSuppressionDeg = peakNmsThetaBins * thetaStepDeg;
  for (const cand of rawPeaks) {
    let suppressed = false;
    for (const existing of peaks) {
      const rawDiff = Math.abs(cand.thetaDeg - existing.thetaDeg);
      const wrapDiff = Math.min(rawDiff, 180 - rawDiff);
      if (wrapDiff > thetaSuppressionDeg) continue;
      const rhoDist =
        rawDiff <= 90
          ? Math.abs(cand.rho - existing.rho)
          : Math.abs(cand.rho + existing.rho);
      if (rhoDist <= peakNmsRhoPx) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      peaks.push(cand);
      if (peaks.length >= maxLines) break;
    }
  }

  return peaks;
}

/** Runs Candidate A2 (straight-line segment assembly) on a frozen `EdgeMapInput`. */
export function runCandidateA2(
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

      // Reject nearly identical parallel lines using rho separation.
      const samePolarity = Math.abs(l1.thetaDeg - l2.thetaDeg) <= 90;
      const rhoGap = samePolarity ? Math.abs(l1.rho - l2.rho) : Math.abs(l1.rho + l2.rho);
      if (rhoGap < minSidePx) continue;

      // Circular mean on [0, 180).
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

      // Reject intersections far outside the frame before calling full checks/scoring.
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
    evaluateOuterQuadProposal(p.id, 'segment_assembly', p.quad, edgeMap, options?.scoring),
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
      houghLinesMs: houghMs,
      assemblyMs,
      scoringMs,
      totalMs: houghMs + assemblyMs + scoringMs,
    },
  };
}
