import type { Quad } from '../../../src/core/types';
import { computeHomography, isClockwiseQuad, isConvexQuad } from '../../../src/vision/geometry';
import {
  validateAnnotatedPoint,
  type AnnotationRecord,
  type EvaluationTrack,
} from '../annotation';
import {
  computeCornerError,
  computeStickerCenterError,
  DEFAULT_LOCALIZATION_SUCCESS_THRESHOLD_RATIO,
  type CornerErrorResult,
  type StickerCenterErrorResult,
  type SummaryStats,
} from '../metrics';
import type { AnyCandidate, CandidateKind, CandidateRunResult, LatticeCandidate } from './types';

/**
 * Evaluation-only candidate-level metrics for E1.1b.3.
 *
 * Isolation invariant:
 * - This module reads `AnnotationRecord`s strictly AFTER candidate generation.
 * - Candidate-generation modules (`outer-quad/`, `sticker-lattice/`) must NEVER
 *   import this module, `annotation.ts`, or `metrics.ts`.
 * - Track S, Track P, and Track R summaries are strictly separated.
 */

export const DEFAULT_AMBIGUITY_MARGIN_THRESHOLD = 0.1;

export type CandidateFrameCategory =
  | 'positive_eligible'
  | 'positive_unscorable_occluded'
  | 'positive_unscorable_invalid_gt'
  | 'negative';

export interface CandidateFrameEvaluation {
  readonly frameId: string;
  readonly track: EvaluationTrack;
  readonly conditionGroup: string;
  readonly candidateType: CandidateKind;
  readonly category: CandidateFrameCategory;
  readonly acceptedCount: number;
  readonly rejectedCount: number;
  readonly validAcceptedQuadCount: number;
  readonly invalidAcceptedQuadCount: number;
  /** True iff eligible positive frame has a valid top-1 candidate within `localizationThresholdRatio`. */
  readonly top1Recalled: boolean;
  /** True iff eligible positive frame has ANY valid accepted candidate within `localizationThresholdRatio`. */
  readonly anyCandidateRecalled: boolean;
  /** Accepted candidates on eligible positive frames that do NOT localize the GT quad. */
  readonly falseCandidatesOnPositive: number;
  /** Accepted candidates on negative (no-cube) frames. */
  readonly acceptedCandidatesOnNegative: number;
  readonly top1CornerError: CornerErrorResult | null;
  readonly top1StickerCenterError: StickerCenterErrorResult | null;
  readonly ambiguityMargin: number | null;
  readonly isAmbiguous: boolean;
  /** Candidate B diagnostics for top-1 lattice candidate (null for Candidate A or no top-1). */
  readonly top1GridFitResidualRatio: number | null;
  readonly top1MaxCenterResidualRatio: number | null;
  readonly top1ObservedSlots: number | null;
  readonly top1MissingSlots: number | null;
  readonly stageTimingsMs: Readonly<Record<string, number>>;
}

export interface CandidateTrackSummary {
  readonly track: EvaluationTrack;
  readonly candidateType: CandidateKind;
  readonly totalFrames: number;
  readonly positiveFrames: number;
  readonly positiveEligibleFrames: number;
  readonly positiveUnscorableOccludedCount: number;
  readonly positiveUnscorableInvalidGtCount: number;
  readonly negativeFrames: number;
  readonly top1RecalledCount: number;
  readonly anyCandidateRecalledCount: number;
  readonly top1RecallRate: number | null;
  readonly anyCandidateRecallRate: number | null;
  readonly falseCandidatesPositiveTotal: number;
  readonly falseCandidatesPerPositiveImage: number | null;
  readonly acceptedCandidatesNegativeTotal: number;
  readonly acceptedCandidatesPerNegativeImage: number | null;
  readonly negativeFramesWithFalsePositiveCount: number;
  readonly negativeFrameFalsePositiveRate: number | null;
  readonly acceptedQuadTotal: number;
  readonly validAcceptedQuadTotal: number;
  readonly acceptedQuadValidityRate: number | null;
  readonly multiCandidateFrameCount: number;
  readonly ambiguousFrameCount: number;
  readonly ambiguityRate: number | null;
  readonly ambiguityMarginStats: SummaryStats;
  readonly top1CornerMeanErrorStats: SummaryStats;
  readonly top1CornerMaxErrorStats: SummaryStats;
  readonly top1StickerCenterMeanErrorStats: SummaryStats;
  readonly gridFitResidualStats: SummaryStats;
  readonly observedSlotsStats: SummaryStats;
  readonly fullNineSlotFrameCount: number;
  readonly totalMissingSlots: number;
  readonly stageLatencyStats: Readonly<Record<string, SummaryStats>>;
}

export interface EvaluateCandidateOptions {
  readonly localizationThresholdRatio?: number;
  readonly ambiguityMarginThreshold?: number;
  readonly includePartiallyOccluded?: boolean;
}

function getCandidateQuad(candidate: AnyCandidate): Quad | null {
  return candidate.kind === 'outer_quad' ? candidate.quad : candidate.inferredQuad;
}

function isValidQuadForEval(quad: Quad | null): quad is Quad {
  return quad !== null && isConvexQuad(quad) && isClockwiseQuad(quad) && computeHomography(quad) !== null;
}

function isLatticeCandidate(candidate: AnyCandidate): candidate is LatticeCandidate {
  return candidate.kind === 'sticker_lattice';
}

function summarizeNumbers(values: readonly number[]): SummaryStats {
  if (values.length === 0) {
    return { count: 0, mean: null, median: null, p90: null, p95: null, max: null };
  }
  const sorted = [...values].sort((a, b) => a - b);
  const mean = sorted.reduce((acc, v) => acc + v, 0) / sorted.length;
  const percentile = (p: number): number => {
    const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil(p * sorted.length) - 1));
    return sorted[idx]!;
  };
  const mid = Math.floor(sorted.length / 2);
  const median =
    sorted.length % 2 === 1 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) * 0.5;
  return {
    count: sorted.length,
    mean,
    median,
    p90: percentile(0.9),
    p95: percentile(0.95),
    max: sorted[sorted.length - 1]!,
  };
}

/** Evaluates one `CandidateRunResult` against its ground-truth `AnnotationRecord`. */
export function evaluateCandidateFrame(
  annotation: AnnotationRecord,
  runResult: CandidateRunResult,
  options?: EvaluateCandidateOptions,
): CandidateFrameEvaluation {
  const localizationThresholdRatio =
    options?.localizationThresholdRatio ?? DEFAULT_LOCALIZATION_SUCCESS_THRESHOLD_RATIO;
  const ambiguityMarginThreshold =
    options?.ambiguityMarginThreshold ?? DEFAULT_AMBIGUITY_MARGIN_THRESHOLD;
  const includePartiallyOccluded = options?.includePartiallyOccluded ?? true;

  const accepted = runResult.acceptedCandidates;
  const top1 =
    runResult.topCandidateId !== null
      ? accepted.find((c) => c.id === runResult.topCandidateId) ?? null
      : accepted[0] ?? null;

  let validAcceptedQuadCount = 0;
  let invalidAcceptedQuadCount = 0;
  for (const cand of accepted) {
    if (isValidQuadForEval(getCandidateQuad(cand))) {
      validAcceptedQuadCount += 1;
    } else {
      invalidAcceptedQuadCount += 1;
    }
  }

  const isAmbiguous =
    accepted.length >= 2 &&
    runResult.ambiguityMargin !== null &&
    runResult.ambiguityMargin < ambiguityMarginThreshold;

  const top1Lattice = top1 !== null && isLatticeCandidate(top1) ? top1 : null;
  const top1ObservedSlots =
    top1Lattice !== null
      ? top1Lattice.slotAssignments.filter((slot) => slot !== null).length
      : null;
  const top1MissingSlots = top1Lattice !== null ? top1Lattice.missingSlots.length : null;

  const base = {
    frameId: annotation.id,
    track: annotation.track,
    conditionGroup: annotation.conditionGroup,
    candidateType: runResult.candidateType,
    acceptedCount: accepted.length,
    rejectedCount: runResult.rejectedCandidates.length,
    validAcceptedQuadCount,
    invalidAcceptedQuadCount,
    ambiguityMargin: runResult.ambiguityMargin,
    isAmbiguous,
    top1GridFitResidualRatio: top1Lattice?.gridFitResidualRatio ?? null,
    top1MaxCenterResidualRatio: top1Lattice?.maxCenterResidualRatio ?? null,
    top1ObservedSlots,
    top1MissingSlots,
    stageTimingsMs: runResult.stageTimingsMs,
  };

  if (!annotation.isCubePresent) {
    return {
      ...base,
      category: 'negative',
      top1Recalled: false,
      anyCandidateRecalled: false,
      falseCandidatesOnPositive: 0,
      acceptedCandidatesOnNegative: accepted.length,
      top1CornerError: null,
      top1StickerCenterError: null,
    };
  }

  // Validate positive GT before inspecting predictions so malformed GT is never counted as a miss.
  if (
    annotation.corners === null ||
    !Array.isArray(annotation.corners) ||
    annotation.corners.length !== 4
  ) {
    return {
      ...base,
      category: 'positive_unscorable_invalid_gt',
      top1Recalled: false,
      anyCandidateRecalled: false,
      falseCandidatesOnPositive: 0,
      acceptedCandidatesOnNegative: 0,
      top1CornerError: null,
      top1StickerCenterError: null,
    };
  }

  let observableCornerCount = 0;
  for (let i = 0; i < 4; i += 1) {
    const cornerCheck = validateAnnotatedPoint(annotation.corners[i], i, 'corners');
    if (!cornerCheck.ok) {
      return {
        ...base,
        category: 'positive_unscorable_invalid_gt',
        top1Recalled: false,
        anyCandidateRecalled: false,
        falseCandidatesOnPositive: 0,
        acceptedCandidatesOnNegative: 0,
        top1CornerError: null,
        top1StickerCenterError: null,
      };
    }
    const pt = cornerCheck.value;
    if (
      pt.point !== null &&
      (pt.visibility === 'visible' ||
        (pt.visibility === 'partially_occluded' && includePartiallyOccluded))
    ) {
      observableCornerCount += 1;
    }
  }

  if (observableCornerCount === 0) {
    return {
      ...base,
      category: 'positive_unscorable_occluded',
      top1Recalled: false,
      anyCandidateRecalled: false,
      falseCandidatesOnPositive: 0,
      acceptedCandidatesOnNegative: 0,
      top1CornerError: null,
      top1StickerCenterError: null,
    };
  }

  let matchedCount = 0;
  let top1Recalled = false;
  let top1CornerError: CornerErrorResult | null = null;
  let top1StickerCenterError: StickerCenterErrorResult | null = null;

  for (const cand of accepted) {
    const quad = getCandidateQuad(cand);
    if (!isValidQuadForEval(quad)) {
      continue;
    }
    const cornerError = computeCornerError(annotation.corners, quad, {
      includePartiallyOccluded,
    });
    const isMatch =
      cornerError.maxErrorRatio !== null &&
      cornerError.maxErrorRatio <= localizationThresholdRatio;
    if (isMatch) {
      matchedCount += 1;
    }
    if (top1 !== null && cand.id === top1.id) {
      top1Recalled = isMatch;
      top1CornerError = cornerError;
      top1StickerCenterError =
        annotation.stickerCenters !== null
          ? computeStickerCenterError(
              annotation.stickerCenters,
              cornerError.alignedPredictedQuad,
              cornerError.matchedCyclicShift,
              cornerError.cellWidthPx,
              { includePartiallyOccluded },
            )
          : null;
    }
  }

  return {
    ...base,
    category: 'positive_eligible',
    top1Recalled,
    anyCandidateRecalled: matchedCount > 0,
    falseCandidatesOnPositive: Math.max(0, accepted.length - matchedCount),
    acceptedCandidatesOnNegative: 0,
    top1CornerError,
    top1StickerCenterError,
  };
}

/** Aggregates candidate evaluations for ONE single track (`S`, `P`, or `R`). */
export function summarizeCandidateTrack(
  track: EvaluationTrack,
  candidateType: CandidateKind,
  evaluations: readonly CandidateFrameEvaluation[],
): CandidateTrackSummary {
  for (const ev of evaluations) {
    if (ev.track !== track) {
      throw new Error(
        `Cannot mix tracks in summarizeCandidateTrack: expected "${track}", received "${ev.track}" for ${ev.frameId}.`,
      );
    }
    if (ev.candidateType !== candidateType) {
      throw new Error(
        `Cannot mix candidate types in summarizeCandidateTrack: expected "${candidateType}", received "${ev.candidateType}" for ${ev.frameId}.`,
      );
    }
  }

  let positiveFrames = 0;
  let positiveEligibleFrames = 0;
  let positiveUnscorableOccludedCount = 0;
  let positiveUnscorableInvalidGtCount = 0;
  let negativeFrames = 0;

  let top1RecalledCount = 0;
  let anyCandidateRecalledCount = 0;
  let falseCandidatesPositiveTotal = 0;
  let acceptedCandidatesNegativeTotal = 0;
  let negativeFramesWithFalsePositiveCount = 0;

  let acceptedQuadTotal = 0;
  let validAcceptedQuadTotal = 0;
  let multiCandidateFrameCount = 0;
  let ambiguousFrameCount = 0;
  let fullNineSlotFrameCount = 0;
  let totalMissingSlots = 0;

  const ambiguityMargins: number[] = [];
  const cornerMeans: number[] = [];
  const cornerMaxes: number[] = [];
  const centerMeans: number[] = [];
  const gridResiduals: number[] = [];
  const observedSlots: number[] = [];
  const stageBuckets = new Map<string, number[]>();

  for (const ev of evaluations) {
    acceptedQuadTotal += ev.validAcceptedQuadCount + ev.invalidAcceptedQuadCount;
    validAcceptedQuadTotal += ev.validAcceptedQuadCount;

    if (ev.acceptedCount >= 2) {
      multiCandidateFrameCount += 1;
      if (ev.ambiguityMargin !== null) {
        ambiguityMargins.push(ev.ambiguityMargin);
      }
      if (ev.isAmbiguous) {
        ambiguousFrameCount += 1;
      }
    }

    if (ev.top1GridFitResidualRatio !== null) {
      gridResiduals.push(ev.top1GridFitResidualRatio);
    }
    if (ev.top1ObservedSlots !== null) {
      observedSlots.push(ev.top1ObservedSlots);
      if (ev.top1ObservedSlots === 9) {
        fullNineSlotFrameCount += 1;
      }
    }
    if (ev.top1MissingSlots !== null) {
      totalMissingSlots += ev.top1MissingSlots;
    }

    for (const [stage, ms] of Object.entries(ev.stageTimingsMs)) {
      if (Number.isFinite(ms)) {
        const list = stageBuckets.get(stage) ?? [];
        list.push(ms);
        stageBuckets.set(stage, list);
      }
    }

    switch (ev.category) {
      case 'negative':
        negativeFrames += 1;
        acceptedCandidatesNegativeTotal += ev.acceptedCandidatesOnNegative;
        if (ev.acceptedCandidatesOnNegative > 0) {
          negativeFramesWithFalsePositiveCount += 1;
        }
        break;
      case 'positive_unscorable_occluded':
        positiveFrames += 1;
        positiveUnscorableOccludedCount += 1;
        break;
      case 'positive_unscorable_invalid_gt':
        positiveFrames += 1;
        positiveUnscorableInvalidGtCount += 1;
        break;
      case 'positive_eligible':
        positiveFrames += 1;
        positiveEligibleFrames += 1;
        if (ev.top1Recalled) top1RecalledCount += 1;
        if (ev.anyCandidateRecalled) anyCandidateRecalledCount += 1;
        falseCandidatesPositiveTotal += ev.falseCandidatesOnPositive;
        if (ev.top1CornerError?.meanErrorRatio !== null && ev.top1CornerError?.meanErrorRatio !== undefined) {
          cornerMeans.push(ev.top1CornerError.meanErrorRatio);
        }
        if (ev.top1CornerError?.maxErrorRatio !== null && ev.top1CornerError?.maxErrorRatio !== undefined) {
          cornerMaxes.push(ev.top1CornerError.maxErrorRatio);
        }
        if (ev.top1StickerCenterError?.meanErrorRatio !== null && ev.top1StickerCenterError?.meanErrorRatio !== undefined) {
          centerMeans.push(ev.top1StickerCenterError.meanErrorRatio);
        }
        break;
    }
  }

  const stageLatencyStats: Record<string, SummaryStats> = {};
  for (const [stage, list] of stageBuckets.entries()) {
    stageLatencyStats[stage] = summarizeNumbers(list);
  }

  return {
    track,
    candidateType,
    totalFrames: evaluations.length,
    positiveFrames,
    positiveEligibleFrames,
    positiveUnscorableOccludedCount,
    positiveUnscorableInvalidGtCount,
    negativeFrames,
    top1RecalledCount,
    anyCandidateRecalledCount,
    top1RecallRate:
      positiveEligibleFrames > 0 ? top1RecalledCount / positiveEligibleFrames : null,
    anyCandidateRecallRate:
      positiveEligibleFrames > 0 ? anyCandidateRecalledCount / positiveEligibleFrames : null,
    falseCandidatesPositiveTotal,
    falseCandidatesPerPositiveImage:
      positiveEligibleFrames > 0 ? falseCandidatesPositiveTotal / positiveEligibleFrames : null,
    acceptedCandidatesNegativeTotal,
    acceptedCandidatesPerNegativeImage:
      negativeFrames > 0 ? acceptedCandidatesNegativeTotal / negativeFrames : null,
    negativeFramesWithFalsePositiveCount,
    negativeFrameFalsePositiveRate:
      negativeFrames > 0 ? negativeFramesWithFalsePositiveCount / negativeFrames : null,
    acceptedQuadTotal,
    validAcceptedQuadTotal,
    acceptedQuadValidityRate:
      acceptedQuadTotal > 0 ? validAcceptedQuadTotal / acceptedQuadTotal : null,
    multiCandidateFrameCount,
    ambiguousFrameCount,
    ambiguityRate:
      multiCandidateFrameCount > 0 ? ambiguousFrameCount / multiCandidateFrameCount : null,
    ambiguityMarginStats: summarizeNumbers(ambiguityMargins),
    top1CornerMeanErrorStats: summarizeNumbers(cornerMeans),
    top1CornerMaxErrorStats: summarizeNumbers(cornerMaxes),
    top1StickerCenterMeanErrorStats: summarizeNumbers(centerMeans),
    gridFitResidualStats: summarizeNumbers(gridResiduals),
    observedSlotsStats: summarizeNumbers(observedSlots),
    fullNineSlotFrameCount,
    totalMissingSlots,
    stageLatencyStats,
  };
}

/** Groups candidate evaluations strictly into separate Track S, P, and R summaries. */
export function summarizeCandidatesByTrack(
  candidateType: CandidateKind,
  evaluations: readonly CandidateFrameEvaluation[],
): Readonly<Record<EvaluationTrack, CandidateTrackSummary>> {
  return {
    S: summarizeCandidateTrack(
      'S',
      candidateType,
      evaluations.filter((e) => e.track === 'S'),
    ),
    P: summarizeCandidateTrack(
      'P',
      candidateType,
      evaluations.filter((e) => e.track === 'P'),
    ),
    R: summarizeCandidateTrack(
      'R',
      candidateType,
      evaluations.filter((e) => e.track === 'R'),
    ),
  };
}
