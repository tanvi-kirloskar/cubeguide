import type { Point2D, Quad } from '../../../../src/core/types';
import {
  computeHomography,
  isClockwiseQuad,
  isConvexQuad,
  signedQuadArea,
} from '../../../../src/vision/geometry';
import { validateAnnotatedPoint, type AnnotationRecord, type EvaluationTrack } from '../../annotation';
import {
  computeCornerError,
  DEFAULT_LOCALIZATION_SUCCESS_THRESHOLD_RATIO,
  type SummaryStats,
} from '../../metrics';
import type { AnyCandidate, CandidateKind, CandidateRunResult, LatticeCandidate } from '../types';

/**
 * Audited evaluation specification for head-to-head A2-vs-B comparison.
 *
 * Lives strictly under `sticker-lattice/` so Stage 1's `candidate-metrics.ts`
 * and Stage 2's raw Candidate A outputs remain completely preserved.
 *
 * Key guarantees from the Stage 2 evaluation audit:
 * 1. Mutually exclusive positive outcomes:
 *      correctTop1 + incorrectTop1 + missedTop1 === positiveEligibleFrames
 * 2. Corner localisation error is reported **strictly conditioned on
 *    `correctTop1`** (incorrect accepted detections reported separately!).
 * 3. Reports BOTH overall `multiCandidateFrequency` (`multi / totalFrames`)
 *    AND conditional `ambiguityRate` (`ambiguous / multi`).
 * 4. Separates `sameCubeOverlappingCount` (`IoU >= 0.30` with GT, `maxErr > 0.25`)
 *    from `backgroundFalseCandidateCount` (`IoU < 0.30`).
 * 5. Keeps `negativeFrameFPR` and `acceptedCandidatesPerNegativeImage` separate.
 * 6. Reports Candidate B's lattice-specific metrics (`observedSlots / 9`,
 *    `fullNineSlotFrameCount`, `totalMissingSlots`, `gridFitResidualRatio`,
 *    `ambiguousAssignmentFrameCount`).
 */

export const SAME_CUBE_OVERLAP_IOU_THRESHOLD = 0.3;
export const DEFAULT_AUDITED_AMBIGUITY_MARGIN = 0.1;

export type AuditedPositiveOutcome =
  | 'correct_top1'
  | 'incorrect_top1'
  | 'missed_top1'
  | 'unscorable_occluded'
  | 'unscorable_invalid_gt'
  | 'negative';

export interface AuditedFrameEvaluation {
  readonly frameId: string;
  readonly track: EvaluationTrack;
  readonly candidateType: CandidateKind;
  readonly outcome: AuditedPositiveOutcome;
  readonly acceptedCount: number;
  readonly matchedGtCount: number;
  readonly sameCubeOverlappingCount: number;
  readonly backgroundFalseCandidateCount: number;
  readonly acceptedOnNegative: number;
  readonly validAcceptedQuadCount: number;
  readonly invalidAcceptedQuadCount: number;
  readonly isMultiCandidate: boolean;
  readonly isAmbiguous: boolean;
  readonly ambiguityMargin: number | null;
  readonly top1MeanErrRatio: number | null;
  readonly top1MaxErrRatio: number | null;
  readonly top1IouWithGt: number | null;
  // Candidate B lattice-specific fields (null for Candidate A or when no top-1).
  readonly top1ObservedSlots: number | null;
  readonly top1MissingSlots: number | null;
  readonly top1GridFitResidualRatio: number | null;
  readonly top1MaxCenterResidualRatio: number | null;
  readonly top1LatticeAmbiguous: boolean | null;
  readonly stageTimingsMs: Readonly<Record<string, number>>;
}

export interface AuditedTrackSummary {
  readonly track: EvaluationTrack;
  readonly candidateType: CandidateKind;
  readonly totalFrames: number;
  readonly positiveFrames: number;
  readonly positiveEligibleFrames: number;
  readonly unscorableOccludedCount: number;
  readonly unscorableInvalidGtCount: number;
  readonly negativeFrames: number;
  // Mutually exclusive primary outcomes (sum === positiveEligibleFrames).
  readonly correctTop1Count: number;
  readonly incorrectTop1Count: number;
  readonly missedTop1Count: number;
  readonly correctTop1Rate: number | null;
  readonly incorrectTop1Rate: number | null;
  readonly missedTop1Rate: number | null;
  readonly correctUnderTenPctCount: number;
  readonly anyCandidateRecalledCount: number;
  readonly anyCandidateRecallRate: number | null;
  // Conditional localization errors (NEVER blended!).
  readonly correctCornerMeanErrStats: SummaryStats;
  readonly correctCornerMaxErrStats: SummaryStats;
  readonly incorrectCornerMeanErrStats: SummaryStats;
  readonly incorrectCornerMaxErrStats: SummaryStats;
  // Separate false proposal categories on eligible positive frames.
  readonly totalAcceptedOnPositives: number;
  readonly sameCubeOverlappingTotal: number;
  readonly backgroundFalseCandidateTotal: number;
  // Independent negative-frame metrics.
  readonly negativeFramesWithFpCount: number;
  readonly negativeFrameFPR: number | null;
  readonly acceptedCandidatesNegativeTotal: number;
  readonly acceptedCandidatesPerNegativeImage: number | null;
  // Quad validity & ambiguity.
  readonly acceptedQuadTotal: number;
  readonly validAcceptedQuadTotal: number;
  readonly quadValidityRate: number | null;
  readonly multiCandidateFrameCount: number;
  readonly multiCandidateFrequency: number | null;
  readonly ambiguousFrameCount: number;
  readonly conditionalAmbiguityRate: number | null;
  // Candidate B lattice-specific stats.
  readonly observedSlotsStats: SummaryStats;
  readonly fullNineSlotFrameCount: number;
  readonly totalMissingSlots: number;
  readonly gridFitResidualStats: SummaryStats;
  readonly ambiguousAssignmentFrameCount: number;
  readonly stageLatencyStats: Readonly<Record<string, SummaryStats>>;
}

function getCandidateQuad(cand: AnyCandidate): Quad | null {
  return cand.kind === 'outer_quad' ? cand.quad : cand.inferredQuad;
}

function isValidEvalQuad(quad: Quad | null): quad is Quad {
  return quad !== null && isConvexQuad(quad) && isClockwiseQuad(quad) && computeHomography(quad) !== null;
}

function isLattice(cand: AnyCandidate): cand is LatticeCandidate {
  return cand.kind === 'sticker_lattice';
}

function polygonAreaUnsigned(poly: readonly Point2D[]): number {
  if (poly.length < 3) return 0;
  let sum = 0;
  for (let i = 0; i < poly.length; i += 1) {
    const a = poly[i]!;
    const b = poly[(i + 1) % poly.length]!;
    sum += a.x * b.y - b.x * a.y;
  }
  return Math.abs(sum) * 0.5;
}

/** Sutherland-Hodgman clipping for two strictly convex clockwise polygons in +y-down space. */
export function computeConvexQuadIoU(a: Quad, b: Quad): number {
  if (!isConvexQuad(a) || !isConvexQuad(b)) return 0;
  const clipA: Quad = isClockwiseQuad(a) ? a : [a[0], a[3], a[2], a[1]];
  const clipB: Quad = isClockwiseQuad(b) ? b : [b[0], b[3], b[2], b[1]];

  let output: Point2D[] = [...clipA];
  for (let i = 0; i < clipB.length; i += 1) {
    const p1 = clipB[i]!;
    const p2 = clipB[(i + 1) % clipB.length]!;
    const input = output;
    output = [];
    if (input.length === 0) break;

    // For CW polygon in +y-down space, inside is cross(p1->p2, p1->pt) >= 0.
    const isInside = (pt: Point2D): boolean =>
      (p2.x - p1.x) * (pt.y - p1.y) - (p2.y - p1.y) * (pt.x - p1.x) >= 0;

    const intersect = (s: Point2D, e: Point2D): Point2D => {
      const dx1 = e.x - s.x;
      const dy1 = e.y - s.y;
      const dx2 = p2.x - p1.x;
      const dy2 = p2.y - p1.y;
      const denom = dx1 * dy2 - dy1 * dx2;
      if (Math.abs(denom) <= 1e-12) return s;
      const t = ((p1.x - s.x) * dy2 - (p1.y - s.y) * dx2) / denom;
      return { x: s.x + t * dx1, y: s.y + t * dy1 };
    };

    let s = input[input.length - 1]!;
    for (const e of input) {
      if (isInside(e)) {
        if (!isInside(s)) output.push(intersect(s, e));
        output.push(e);
      } else if (isInside(s)) {
        output.push(intersect(s, e));
      }
      s = e;
    }
  }

  const interArea = polygonAreaUnsigned(output);
  const areaA = Math.abs(signedQuadArea(clipA));
  const areaB = Math.abs(signedQuadArea(clipB));
  const unionArea = areaA + areaB - interArea;
  return unionArea > 1e-9 ? interArea / unionArea : 0;
}

function summarize(values: readonly number[]): SummaryStats {
  if (values.length === 0) {
    return { count: 0, mean: null, median: null, p90: null, p95: null, max: null };
  }
  const sorted = [...values].sort((a, b) => a - b);
  const mean = sorted.reduce((acc, v) => acc + v, 0) / sorted.length;
  const pct = (p: number): number =>
    sorted[Math.min(sorted.length - 1, Math.max(0, Math.ceil(p * sorted.length) - 1))]!;
  const mid = Math.floor(sorted.length / 2);
  const median = sorted.length % 2 === 1 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) * 0.5;
  return { count: sorted.length, mean, median, p90: pct(0.9), p95: pct(0.95), max: sorted[sorted.length - 1]! };
}

/** Evaluates one frame under the audited A2-vs-B metric specification. */
export function evaluateFrameAudited(
  annotation: AnnotationRecord,
  runResult: CandidateRunResult,
  options?: {
    readonly localizationThresholdRatio?: number;
    readonly sameCubeIouThreshold?: number;
    readonly ambiguityMarginThreshold?: number;
  },
): AuditedFrameEvaluation {
  const locThreshold = options?.localizationThresholdRatio ?? DEFAULT_LOCALIZATION_SUCCESS_THRESHOLD_RATIO;
  const overlapThreshold = options?.sameCubeIouThreshold ?? SAME_CUBE_OVERLAP_IOU_THRESHOLD;
  const ambThreshold = options?.ambiguityMarginThreshold ?? DEFAULT_AUDITED_AMBIGUITY_MARGIN;

  const accepted = runResult.acceptedCandidates;
  const top1 =
    runResult.topCandidateId !== null
      ? accepted.find((c) => c.id === runResult.topCandidateId) ?? null
      : accepted[0] ?? null;

  let validAcceptedQuadCount = 0;
  let invalidAcceptedQuadCount = 0;
  for (const cand of accepted) {
    if (isValidEvalQuad(getCandidateQuad(cand))) validAcceptedQuadCount += 1;
    else invalidAcceptedQuadCount += 1;
  }

  const isMultiCandidate = accepted.length >= 2;
  const isAmbiguous =
    isMultiCandidate &&
    runResult.ambiguityMargin !== null &&
    runResult.ambiguityMargin < ambThreshold;

  const top1Lat = top1 !== null && isLattice(top1) ? top1 : null;
  const base = {
    frameId: annotation.id,
    track: annotation.track,
    candidateType: runResult.candidateType,
    acceptedCount: accepted.length,
    validAcceptedQuadCount,
    invalidAcceptedQuadCount,
    isMultiCandidate,
    isAmbiguous,
    ambiguityMargin: runResult.ambiguityMargin,
    top1ObservedSlots: top1Lat ? top1Lat.slotAssignments.filter((s) => s !== null).length : null,
    top1MissingSlots: top1Lat ? top1Lat.missingSlots.length : null,
    top1GridFitResidualRatio: top1Lat?.gridFitResidualRatio ?? null,
    top1MaxCenterResidualRatio: top1Lat?.maxCenterResidualRatio ?? null,
    top1LatticeAmbiguous: top1Lat?.isAmbiguous ?? null,
    stageTimingsMs: runResult.stageTimingsMs,
  };

  if (!annotation.isCubePresent) {
    return {
      ...base,
      outcome: 'negative',
      matchedGtCount: 0,
      sameCubeOverlappingCount: 0,
      backgroundFalseCandidateCount: 0,
      acceptedOnNegative: accepted.length,
      top1MeanErrRatio: null,
      top1MaxErrRatio: null,
      top1IouWithGt: null,
    };
  }

  if (annotation.corners === null || annotation.corners.length !== 4) {
    return {
      ...base,
      outcome: 'unscorable_invalid_gt',
      matchedGtCount: 0,
      sameCubeOverlappingCount: 0,
      backgroundFalseCandidateCount: 0,
      acceptedOnNegative: 0,
      top1MeanErrRatio: null,
      top1MaxErrRatio: null,
      top1IouWithGt: null,
    };
  }

  let observable = 0;
  for (let i = 0; i < 4; i += 1) {
    const chk = validateAnnotatedPoint(annotation.corners[i], i, 'corners');
    if (!chk.ok) {
      return {
        ...base,
        outcome: 'unscorable_invalid_gt',
        matchedGtCount: 0,
        sameCubeOverlappingCount: 0,
        backgroundFalseCandidateCount: 0,
        acceptedOnNegative: 0,
        top1MeanErrRatio: null,
        top1MaxErrRatio: null,
        top1IouWithGt: null,
      };
    }
    if (chk.value.point !== null) observable += 1;
  }
  if (observable === 0) {
    return {
      ...base,
      outcome: 'unscorable_occluded',
      matchedGtCount: 0,
      sameCubeOverlappingCount: 0,
      backgroundFalseCandidateCount: 0,
      acceptedOnNegative: 0,
      top1MeanErrRatio: null,
      top1MaxErrRatio: null,
      top1IouWithGt: null,
    };
  }

  const gtQuad: Quad | null =
    annotation.corners.every((c) => c.point !== null)
      ? [
          annotation.corners[0].point!,
          annotation.corners[1].point!,
          annotation.corners[2].point!,
          annotation.corners[3].point!,
        ]
      : null;

  let matchedGtCount = 0;
  let sameCubeOverlappingCount = 0;
  let backgroundFalseCandidateCount = 0;
  let top1Match = false;
  let top1MeanErrRatio: number | null = null;
  let top1MaxErrRatio: number | null = null;
  let top1IouWithGt: number | null = null;

  for (const cand of accepted) {
    const quad = getCandidateQuad(cand);
    const valid = isValidEvalQuad(quad);
    const iou = valid && gtQuad !== null ? computeConvexQuadIoU(quad, gtQuad) : 0;
    let isMatch = false;
    if (valid) {
      const err = computeCornerError(annotation.corners, quad);
      isMatch = err.maxErrorRatio !== null && err.maxErrorRatio <= locThreshold;
      if (top1 !== null && cand.id === top1.id) {
        top1Match = isMatch;
        top1MeanErrRatio = err.meanErrorRatio;
        top1MaxErrRatio = err.maxErrorRatio;
        top1IouWithGt = gtQuad !== null ? iou : null;
      }
    }
    if (isMatch) {
      matchedGtCount += 1;
    } else if (iou >= overlapThreshold) {
      sameCubeOverlappingCount += 1;
    } else {
      backgroundFalseCandidateCount += 1;
    }
  }

  const outcome: AuditedPositiveOutcome =
    top1 === null ? 'missed_top1' : top1Match ? 'correct_top1' : 'incorrect_top1';

  return {
    ...base,
    outcome,
    matchedGtCount,
    sameCubeOverlappingCount,
    backgroundFalseCandidateCount,
    acceptedOnNegative: 0,
    top1MeanErrRatio,
    top1MaxErrRatio,
    top1IouWithGt,
  };
}

/** Aggregates audited evaluations strictly within a single track and candidate type. */
export function summarizeAuditedTrack(
  track: EvaluationTrack,
  candidateType: CandidateKind,
  evaluations: readonly AuditedFrameEvaluation[],
): AuditedTrackSummary {
  for (const ev of evaluations) {
    if (ev.track !== track) {
      throw new Error(`Mixed tracks in summarizeAuditedTrack: expected ${track}, got ${ev.track}.`);
    }
    if (ev.candidateType !== candidateType) {
      throw new Error(
        `Mixed candidate types in summarizeAuditedTrack: expected ${candidateType}, got ${ev.candidateType}.`,
      );
    }
  }

  let positiveFrames = 0;
  let positiveEligibleFrames = 0;
  let unscorableOccludedCount = 0;
  let unscorableInvalidGtCount = 0;
  let negativeFrames = 0;

  let correctTop1Count = 0;
  let incorrectTop1Count = 0;
  let missedTop1Count = 0;
  let correctUnderTenPctCount = 0;
  let anyCandidateRecalledCount = 0;

  let totalAcceptedOnPositives = 0;
  let sameCubeOverlappingTotal = 0;
  let backgroundFalseCandidateTotal = 0;

  let negativeFramesWithFpCount = 0;
  let acceptedCandidatesNegativeTotal = 0;
  let acceptedQuadTotal = 0;
  let validAcceptedQuadTotal = 0;
  let multiCandidateFrameCount = 0;
  let ambiguousFrameCount = 0;

  let fullNineSlotFrameCount = 0;
  let totalMissingSlots = 0;
  let ambiguousAssignmentFrameCount = 0;

  const correctMeans: number[] = [];
  const correctMaxes: number[] = [];
  const incorrectMeans: number[] = [];
  const incorrectMaxes: number[] = [];
  const observedSlots: number[] = [];
  const gridResiduals: number[] = [];
  const stageBuckets = new Map<string, number[]>();

  for (const ev of evaluations) {
    acceptedQuadTotal += ev.validAcceptedQuadCount + ev.invalidAcceptedQuadCount;
    validAcceptedQuadTotal += ev.validAcceptedQuadCount;
    if (ev.isMultiCandidate) {
      multiCandidateFrameCount += 1;
      if (ev.isAmbiguous) ambiguousFrameCount += 1;
    }
    if (ev.top1ObservedSlots !== null) {
      observedSlots.push(ev.top1ObservedSlots);
      if (ev.top1ObservedSlots === 9) fullNineSlotFrameCount += 1;
    }
    if (ev.top1MissingSlots !== null) totalMissingSlots += ev.top1MissingSlots;
    if (ev.top1GridFitResidualRatio !== null) gridResiduals.push(ev.top1GridFitResidualRatio);
    if (ev.top1LatticeAmbiguous === true) ambiguousAssignmentFrameCount += 1;

    for (const [k, v] of Object.entries(ev.stageTimingsMs)) {
      if (Number.isFinite(v)) {
        const list = stageBuckets.get(k) ?? [];
        list.push(v);
        stageBuckets.set(k, list);
      }
    }

    switch (ev.outcome) {
      case 'negative':
        negativeFrames += 1;
        acceptedCandidatesNegativeTotal += ev.acceptedOnNegative;
        if (ev.acceptedOnNegative > 0) negativeFramesWithFpCount += 1;
        break;
      case 'unscorable_occluded':
        positiveFrames += 1;
        unscorableOccludedCount += 1;
        break;
      case 'unscorable_invalid_gt':
        positiveFrames += 1;
        unscorableInvalidGtCount += 1;
        break;
      case 'correct_top1':
        positiveFrames += 1;
        positiveEligibleFrames += 1;
        correctTop1Count += 1;
        anyCandidateRecalledCount += 1;
        totalAcceptedOnPositives += ev.acceptedCount;
        sameCubeOverlappingTotal += ev.sameCubeOverlappingCount;
        backgroundFalseCandidateTotal += ev.backgroundFalseCandidateCount;
        if (ev.top1MeanErrRatio !== null) correctMeans.push(ev.top1MeanErrRatio);
        if (ev.top1MaxErrRatio !== null) {
          correctMaxes.push(ev.top1MaxErrRatio);
          if (ev.top1MaxErrRatio < 0.1) correctUnderTenPctCount += 1;
        }
        break;
      case 'incorrect_top1':
        positiveFrames += 1;
        positiveEligibleFrames += 1;
        incorrectTop1Count += 1;
        if (ev.matchedGtCount > 0) anyCandidateRecalledCount += 1;
        totalAcceptedOnPositives += ev.acceptedCount;
        sameCubeOverlappingTotal += ev.sameCubeOverlappingCount;
        backgroundFalseCandidateTotal += ev.backgroundFalseCandidateCount;
        if (ev.top1MeanErrRatio !== null) incorrectMeans.push(ev.top1MeanErrRatio);
        if (ev.top1MaxErrRatio !== null) incorrectMaxes.push(ev.top1MaxErrRatio);
        break;
      case 'missed_top1':
        positiveFrames += 1;
        positiveEligibleFrames += 1;
        missedTop1Count += 1;
        break;
    }
  }

  const stageLatencyStats: Record<string, SummaryStats> = {};
  for (const [k, list] of stageBuckets.entries()) {
    stageLatencyStats[k] = summarize(list);
  }

  return {
    track,
    candidateType,
    totalFrames: evaluations.length,
    positiveFrames,
    positiveEligibleFrames,
    unscorableOccludedCount,
    unscorableInvalidGtCount,
    negativeFrames,
    correctTop1Count,
    incorrectTop1Count,
    missedTop1Count,
    correctTop1Rate: positiveEligibleFrames > 0 ? correctTop1Count / positiveEligibleFrames : null,
    incorrectTop1Rate:
      positiveEligibleFrames > 0 ? incorrectTop1Count / positiveEligibleFrames : null,
    missedTop1Rate: positiveEligibleFrames > 0 ? missedTop1Count / positiveEligibleFrames : null,
    correctUnderTenPctCount,
    anyCandidateRecalledCount,
    anyCandidateRecallRate:
      positiveEligibleFrames > 0 ? anyCandidateRecalledCount / positiveEligibleFrames : null,
    correctCornerMeanErrStats: summarize(correctMeans),
    correctCornerMaxErrStats: summarize(correctMaxes),
    incorrectCornerMeanErrStats: summarize(incorrectMeans),
    incorrectCornerMaxErrStats: summarize(incorrectMaxes),
    totalAcceptedOnPositives,
    sameCubeOverlappingTotal,
    backgroundFalseCandidateTotal,
    negativeFramesWithFpCount,
    negativeFrameFPR: negativeFrames > 0 ? negativeFramesWithFpCount / negativeFrames : null,
    acceptedCandidatesNegativeTotal,
    acceptedCandidatesPerNegativeImage:
      negativeFrames > 0 ? acceptedCandidatesNegativeTotal / negativeFrames : null,
    acceptedQuadTotal,
    validAcceptedQuadTotal,
    quadValidityRate: acceptedQuadTotal > 0 ? validAcceptedQuadTotal / acceptedQuadTotal : null,
    multiCandidateFrameCount,
    multiCandidateFrequency:
      evaluations.length > 0 ? multiCandidateFrameCount / evaluations.length : null,
    ambiguousFrameCount,
    conditionalAmbiguityRate:
      multiCandidateFrameCount > 0 ? ambiguousFrameCount / multiCandidateFrameCount : null,
    observedSlotsStats: summarize(observedSlots),
    fullNineSlotFrameCount,
    totalMissingSlots,
    gridFitResidualStats: summarize(gridResiduals),
    ambiguousAssignmentFrameCount,
    stageLatencyStats,
  };
}
