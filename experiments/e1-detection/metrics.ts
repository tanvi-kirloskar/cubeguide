import type { DetectionResult, Quad } from '../../src/core/types';
import {
  distance2D,
  isClockwiseQuad,
  isConvexQuad,
  projectStickerCenters,
  rotateQuadIndices,
} from '../../src/vision/geometry';
import {
  validateAnnotatedPoint,
  type AnnotatedPoint,
  type AnnotationRecord,
  type EvaluationTrack,
} from './annotation';

/** Threshold for counting a positive detection as localized (25% of cell width). */
export const DEFAULT_LOCALIZATION_SUCCESS_THRESHOLD_RATIO = 0.25;

/** Provisional E1 corner error target reference (10% of cell width). */
export const PROVISIONAL_CORNER_ERROR_TARGET_RATIO = 0.1;

/** Mapping from a rotated 3x3 index `r` (after cyclic shift k) back to original index. */
const CYCLIC_STICKER_PERMUTATIONS: readonly (readonly number[])[] = [
  [0, 1, 2, 3, 4, 5, 6, 7, 8], // k = 0 (0 deg)
  [6, 3, 0, 7, 4, 1, 8, 5, 2], // k = 1 (90 deg CW)
  [8, 7, 6, 5, 4, 3, 2, 1, 0], // k = 2 (180 deg)
  [2, 5, 8, 1, 4, 7, 0, 3, 6], // k = 3 (270 deg CW)
];

export type FrameOutcome =
  | 'positive_recalled'
  | 'positive_mislocalized'
  | 'positive_missed_or_failed'
  | 'positive_unscorable_occluded'
  | 'positive_unscorable_invalid_gt'
  | 'negative_true_negative'
  | 'negative_false_positive';

export interface CornerErrorResult {
  readonly matchedCyclicShift: 0 | 1 | 2 | 3;
  readonly alignedPredictedQuad: Quad;
  readonly meanErrorRatio: number | null;
  readonly maxErrorRatio: number | null;
  readonly perCornerErrorRatio: readonly (number | null)[];
  readonly observedCount: number;
  readonly excludedOccludedCount: number;
  readonly cellWidthPx: number;
  readonly scaleSource: 'four_edges' | 'visible_edges' | 'predicted_fallback';
}

export interface StickerCenterErrorResult {
  readonly matchedCyclicShift: 0 | 1 | 2 | 3;
  readonly meanErrorRatio: number | null;
  readonly maxErrorRatio: number | null;
  readonly perCenterErrorRatio: readonly (number | null)[];
  readonly observedCount: number;
  readonly excludedOccludedCount: number;
}

export interface FrameEvaluation {
  readonly id: string;
  readonly track: EvaluationTrack;
  readonly conditionGroup: string;
  readonly isCubePresent: boolean;
  readonly outcome: FrameOutcome;
  readonly status: DetectionResult['status'];
  readonly latencyMs: number | null;
  readonly cornerError: CornerErrorResult | null;
  readonly stickerCenterError: StickerCenterErrorResult | null;
  readonly invalidWindingOrNonConvex: boolean;
  /** Human-readable explanation when outcome is unscorable. */
  readonly unscorableReason?: string;
}

export interface SummaryStats {
  readonly count: number;
  readonly mean: number | null;
  readonly median: number | null;
  readonly p90: number | null;
  readonly p95: number | null;
  readonly max: number | null;
}

/**
 * Aggregated metrics for ONE evaluation track (`S`, `P`, or `R`).
 *
 * Unscorable positive frames (`positive_unscorable_occluded` and
 * `positive_unscorable_invalid_gt`) are kept visible in counts and **excluded**
 * from eligible positive-frame rate denominators.
 *
 * Exact rate definitions (all return `null` when their denominator is 0):
 * - **Positive-image recall:**
 *   `positiveRecalledCount / positiveEligibleFrames`
 *   Numerator: eligible positive frames with `status === 'detected'`, non-null
 *   strictly convex clockwise `quad`, and `maxCornerErrorRatio <= localizationThresholdRatio`.
 * - **Positive-image mislocalisation rate:**
 *   `positiveMislocalizedCount / positiveEligibleFrames`
 *   Numerator: eligible positive frames with `status === 'detected'` and non-null
 *   `quad` that either have invalid winding/convexity OR `maxCornerErrorRatio > localizationThresholdRatio`.
 * - **Positive-image missed/failed rate:**
 *   `positiveMissedOrFailedCount / positiveEligibleFrames`
 *   Numerator: eligible positive frames with `status !== 'detected'` OR `quad === null`.
 * - **Negative-image false-positive rate (FPR):**
 *   `negativeFalsePositiveCount / negativeFrames`
 *   Numerator: negative (no-cube) frames returning confident `status === 'detected'`.
 *
 * Mutual exclusivity invariants:
 * - `positiveRecalledCount + positiveMislocalizedCount + positiveMissedOrFailedCount === positiveEligibleFrames`
 * - `positiveEligibleFrames + positiveUnscorableOccludedCount + positiveUnscorableInvalidGtCount === positiveFrames`
 * - `negativeFalsePositiveCount + negativeTrueNegativeCount === negativeFrames`
 *
 * Mislocalised positive frames and unscorable positive frames are strictly
 * excluded from negative-image FPR.
 */
export interface TrackSummary {
  readonly track: EvaluationTrack;
  readonly totalFrames: number;
  readonly positiveFrames: number;
  /** Positive frames eligible for localization scoring (excludes occluded & invalid GT). */
  readonly positiveEligibleFrames: number;
  /** Positive frames excluded because zero ground-truth corners were observable. */
  readonly positiveUnscorableOccludedCount: number;
  /** Positive frames excluded because ground-truth corner annotation was missing or malformed. */
  readonly positiveUnscorableInvalidGtCount: number;
  readonly negativeFrames: number;
  readonly positiveRecalledCount: number;
  readonly positiveMislocalizedCount: number;
  readonly positiveMissedOrFailedCount: number;
  readonly negativeFalsePositiveCount: number;
  readonly negativeTrueNegativeCount: number;
  /** positiveRecalledCount / positiveEligibleFrames (null when eligible === 0). */
  readonly positiveRecallRate: number | null;
  /** positiveMislocalizedCount / positiveEligibleFrames (null when eligible === 0). */
  readonly positiveMislocalizationRate: number | null;
  /** positiveMissedOrFailedCount / positiveEligibleFrames (null when eligible === 0). */
  readonly positiveMissedOrFailedRate: number | null;
  /** negativeFalsePositiveCount / negativeFrames (null when negativeFrames === 0). */
  readonly negativeFalsePositiveRate: number | null;
  readonly cornersExcludedOccludedTotal: number;
  readonly centersExcludedOccludedTotal: number;
  readonly cornerMeanErrorStats: SummaryStats;
  readonly cornerMaxErrorStats: SummaryStats;
  readonly framesUnderTenPctCornerError: number;
  readonly stickerCenterMeanErrorStats: SummaryStats;
  /** Latency is a measurement reference (e.g., 16–33 ms), NOT a pass/fail gate. */
  readonly latencyMsStats: SummaryStats;
}

function estimateScale(
  corners: readonly [
    AnnotatedPoint,
    AnnotatedPoint,
    AnnotatedPoint,
    AnnotatedPoint,
  ],
  predictedQuad: Quad,
): { cellWidthPx: number; scaleSource: CornerErrorResult['scaleSource'] } {
  const edgeLengths: number[] = [];
  for (let i = 0; i < 4; i += 1) {
    const a = corners[i]!.point;
    const b = corners[(i + 1) % 4]!.point;
    if (a !== null && b !== null) {
      edgeLengths.push(distance2D(a, b));
    }
  }
  if (edgeLengths.length === 4) {
    return {
      cellWidthPx: edgeLengths.reduce((sum, l) => sum + l, 0) / 12,
      scaleSource: 'four_edges',
    };
  }
  if (edgeLengths.length > 0) {
    return {
      cellWidthPx: edgeLengths.reduce((sum, l) => sum + l, 0) / (3 * edgeLengths.length),
      scaleSource: 'visible_edges',
    };
  }
  const predPerimeter =
    distance2D(predictedQuad[0], predictedQuad[1]) +
    distance2D(predictedQuad[1], predictedQuad[2]) +
    distance2D(predictedQuad[2], predictedQuad[3]) +
    distance2D(predictedQuad[3], predictedQuad[0]);
  return {
    cellWidthPx: predPerimeter / 12,
    scaleSource: 'predicted_fallback',
  };
}

function shouldIncludePoint(
  pt: AnnotatedPoint,
  includePartiallyOccluded: boolean,
): boolean {
  if (pt.point === null || pt.visibility === 'occluded') {
    return false;
  }
  if (pt.visibility === 'partially_occluded') {
    return includePartiallyOccluded;
  }
  return true;
}

/**
 * Evaluates normalized corner localization error across all 4 clockwise cyclic
 * shifts (never reflections/counter-clockwise reversals).
 * Occluded (`null`) corners are strictly excluded and counted.
 */
export function computeCornerError(
  groundTruthCorners: readonly [
    AnnotatedPoint,
    AnnotatedPoint,
    AnnotatedPoint,
    AnnotatedPoint,
  ],
  predictedQuad: Quad,
  options?: { readonly includePartiallyOccluded?: boolean },
): CornerErrorResult {
  const includePartiallyOccluded = options?.includePartiallyOccluded ?? true;
  if (!isConvexQuad(predictedQuad) || !isClockwiseQuad(predictedQuad)) {
    throw new Error(
      'computeCornerError requires a strictly convex, clockwise-ordered predicted quad (reflections/CCW reversals are not permitted).',
    );
  }
  const cwPredicted = predictedQuad;

  const { cellWidthPx, scaleSource } = estimateScale(groundTruthCorners, cwPredicted);

  let excludedOccludedCount = 0;
  for (let i = 0; i < 4; i += 1) {
    if (!shouldIncludePoint(groundTruthCorners[i]!, includePartiallyOccluded)) {
      excludedOccludedCount += 1;
    }
  }

  let bestShift: 0 | 1 | 2 | 3 = 0;
  let bestMean = Number.POSITIVE_INFINITY;
  let bestPerCorner: (number | null)[] = [null, null, null, null];
  let bestMax: number | null = null;
  let bestAligned: Quad = cwPredicted;
  let observedCount = 0;

  for (const shift of [0, 1, 2, 3] as const) {
    const shifted = rotateQuadIndices(cwPredicted, shift);
    const errors: number[] = [];
    const perCorner: (number | null)[] = [];

    for (let i = 0; i < 4; i += 1) {
      const gt = groundTruthCorners[i]!;
      if (!shouldIncludePoint(gt, includePartiallyOccluded) || gt.point === null) {
        perCorner.push(null);
        continue;
      }
      const errRatio = distance2D(shifted[i]!, gt.point) / cellWidthPx;
      perCorner.push(errRatio);
      errors.push(errRatio);
    }

    observedCount = errors.length;
    if (errors.length === 0) {
      return {
        matchedCyclicShift: 0,
        alignedPredictedQuad: cwPredicted,
        meanErrorRatio: null,
        maxErrorRatio: null,
        perCornerErrorRatio: perCorner,
        observedCount: 0,
        excludedOccludedCount,
        cellWidthPx,
        scaleSource,
      };
    }

    const mean = errors.reduce((acc, v) => acc + v, 0) / errors.length;
    if (mean < bestMean) {
      bestMean = mean;
      bestShift = shift;
      bestPerCorner = perCorner;
      bestMax = Math.max(...errors);
      bestAligned = shifted;
    }
  }

  return {
    matchedCyclicShift: bestShift,
    alignedPredictedQuad: bestAligned,
    meanErrorRatio: bestMean,
    maxErrorRatio: bestMax,
    perCornerErrorRatio: bestPerCorner,
    observedCount,
    excludedOccludedCount,
    cellWidthPx,
    scaleSource,
  };
}

/**
 * Evaluates projected 3x3 sticker-centre error using the same clockwise cyclic
 * shift matched by `computeCornerError`.
 */
export function computeStickerCenterError(
  groundTruthCenters: readonly AnnotatedPoint[],
  alignedPredictedQuad: Quad,
  matchedCyclicShift: 0 | 1 | 2 | 3,
  cellWidthPx: number,
  options?: { readonly includePartiallyOccluded?: boolean },
): StickerCenterErrorResult {
  const includePartiallyOccluded = options?.includePartiallyOccluded ?? true;
  const projected = projectStickerCenters(alignedPredictedQuad);
  const perCenterErrorRatio: (number | null)[] = [];
  const errors: number[] = [];
  let excludedOccludedCount = 0;

  for (let i = 0; i < 9; i += 1) {
    const gt = groundTruthCenters[i];
    if (
      gt === undefined ||
      !shouldIncludePoint(gt, includePartiallyOccluded) ||
      gt.point === null
    ) {
      excludedOccludedCount += 1;
      perCenterErrorRatio.push(null);
      continue;
    }
    const errRatio = distance2D(projected[i]!, gt.point) / cellWidthPx;
    perCenterErrorRatio.push(errRatio);
    errors.push(errRatio);
  }

  return {
    matchedCyclicShift,
    meanErrorRatio:
      errors.length > 0 ? errors.reduce((acc, v) => acc + v, 0) / errors.length : null,
    maxErrorRatio: errors.length > 0 ? Math.max(...errors) : null,
    perCenterErrorRatio,
    observedCount: errors.length,
    excludedOccludedCount,
  };
}

/** Exposed helper returning the row-major tile permutation for a clockwise cyclic shift. */
export function getStickerPermutationForShift(
  shift: 0 | 1 | 2 | 3,
): readonly number[] {
  return CYCLIC_STICKER_PERMUTATIONS[shift]!;
}

/** Evaluates a single `DetectionResult` against an `AnnotationRecord`. */
export function evaluateFrame(
  annotation: AnnotationRecord,
  detection: DetectionResult,
  options?: {
    readonly localizationThresholdRatio?: number;
    readonly includePartiallyOccluded?: boolean;
  },
): FrameEvaluation {
  const localizationThresholdRatio =
    options?.localizationThresholdRatio ??
    DEFAULT_LOCALIZATION_SUCCESS_THRESHOLD_RATIO;
  const includePartiallyOccluded = options?.includePartiallyOccluded ?? true;
  const latencyMs = detection.latencyMs ?? null;

  if (!annotation.isCubePresent) {
    return {
      id: annotation.id,
      track: annotation.track,
      conditionGroup: annotation.conditionGroup,
      isCubePresent: false,
      outcome:
        detection.status === 'detected'
          ? 'negative_false_positive'
          : 'negative_true_negative',
      status: detection.status,
      latencyMs,
      cornerError: null,
      stickerCenterError: null,
      invalidWindingOrNonConvex: false,
    };
  }

  // Validate positive ground truth BEFORE inspecting detector output so
  // malformed or missing annotations are never counted as detector misses.
  if (annotation.corners === null || !Array.isArray(annotation.corners) || annotation.corners.length !== 4) {
    return {
      id: annotation.id,
      track: annotation.track,
      conditionGroup: annotation.conditionGroup,
      isCubePresent: true,
      outcome: 'positive_unscorable_invalid_gt',
      status: detection.status,
      latencyMs,
      cornerError: null,
      stickerCenterError: null,
      invalidWindingOrNonConvex: false,
      unscorableReason: 'Positive frame is missing a 4-corner ground-truth annotation.',
    };
  }

  for (let i = 0; i < 4; i += 1) {
    const cornerCheck = validateAnnotatedPoint(annotation.corners[i], i, 'corners');
    if (!cornerCheck.ok) {
      return {
        id: annotation.id,
        track: annotation.track,
        conditionGroup: annotation.conditionGroup,
        isCubePresent: true,
        outcome: 'positive_unscorable_invalid_gt',
        status: detection.status,
        latencyMs,
        cornerError: null,
        stickerCenterError: null,
        invalidWindingOrNonConvex: false,
        unscorableReason: `Malformed corner ground truth: ${cornerCheck.errors.join(' ')}`,
      };
    }
  }

  // Check corner observability BEFORE inspecting detector output: zero
  // observable corners means there is no localization ground truth to score against.
  let observableCornerCount = 0;
  for (let i = 0; i < 4; i += 1) {
    if (shouldIncludePoint(annotation.corners[i]!, includePartiallyOccluded)) {
      observableCornerCount += 1;
    }
  }
  if (observableCornerCount === 0) {
    return {
      id: annotation.id,
      track: annotation.track,
      conditionGroup: annotation.conditionGroup,
      isCubePresent: true,
      outcome: 'positive_unscorable_occluded',
      status: detection.status,
      latencyMs,
      cornerError: null,
      stickerCenterError: null,
      invalidWindingOrNonConvex: false,
      unscorableReason:
        'All four ground-truth corners are occluded (or excluded by visibility policy); frame is unscorable.',
    };
  }

  if (detection.status !== 'detected' || detection.quad === null) {
    return {
      id: annotation.id,
      track: annotation.track,
      conditionGroup: annotation.conditionGroup,
      isCubePresent: true,
      outcome: 'positive_missed_or_failed',
      status: detection.status,
      latencyMs,
      cornerError: null,
      stickerCenterError: null,
      invalidWindingOrNonConvex: false,
    };
  }

  const convex = isConvexQuad(detection.quad);
  const clockwise = isClockwiseQuad(detection.quad);
  if (!convex || !clockwise) {
    return {
      id: annotation.id,
      track: annotation.track,
      conditionGroup: annotation.conditionGroup,
      isCubePresent: true,
      outcome: 'positive_mislocalized',
      status: detection.status,
      latencyMs,
      cornerError: null,
      stickerCenterError: null,
      invalidWindingOrNonConvex: true,
    };
  }

  const cornerError = computeCornerError(annotation.corners, detection.quad, {
    includePartiallyOccluded,
  });

  const stickerCenterError =
    annotation.stickerCenters !== null
      ? computeStickerCenterError(
          annotation.stickerCenters,
          cornerError.alignedPredictedQuad,
          cornerError.matchedCyclicShift,
          cornerError.cellWidthPx,
          { includePartiallyOccluded },
        )
      : null;

  const isLocalized =
    cornerError.maxErrorRatio !== null &&
    cornerError.maxErrorRatio <= localizationThresholdRatio;

  return {
    id: annotation.id,
    track: annotation.track,
    conditionGroup: annotation.conditionGroup,
    isCubePresent: true,
    outcome: isLocalized ? 'positive_recalled' : 'positive_mislocalized',
    status: detection.status,
    latencyMs,
    cornerError,
    stickerCenterError,
    invalidWindingOrNonConvex: false,
  };
}

function summarizeNumbers(values: readonly number[]): SummaryStats {
  if (values.length === 0) {
    return { count: 0, mean: null, median: null, p90: null, p95: null, max: null };
  }
  const sorted = [...values].sort((a, b) => a - b);
  const mean = sorted.reduce((acc, v) => acc + v, 0) / sorted.length;
  const percentile = (p: number): number => {
    const idx = Math.min(
      sorted.length - 1,
      Math.max(0, Math.ceil(p * sorted.length) - 1),
    );
    return sorted[idx]!;
  };
  const mid = Math.floor(sorted.length / 2);
  const median =
    sorted.length % 2 === 1
      ? sorted[mid]!
      : (sorted[mid - 1]! + sorted[mid]!) * 0.5;

  return {
    count: sorted.length,
    mean,
    median,
    p90: percentile(0.9),
    p95: percentile(0.95),
    max: sorted[sorted.length - 1]!,
  };
}

/**
 * Aggregates evaluations for ONE single track (`S`, `P`, or `R`).
 * Throws if mixed tracks are passed so Track S, P, and R are never blended.
 */
export function summarizeTrack(
  track: EvaluationTrack,
  evaluations: readonly FrameEvaluation[],
): TrackSummary {
  for (const evaluation of evaluations) {
    if (evaluation.track !== track) {
      throw new Error(
        `Cannot mix tracks in summarizeTrack: expected "${track}", received "${evaluation.track}" for ${evaluation.id}.`,
      );
    }
  }

  let positiveFrames = 0;
  let positiveUnscorableOccludedCount = 0;
  let positiveUnscorableInvalidGtCount = 0;
  let negativeFrames = 0;
  let positiveRecalledCount = 0;
  let positiveMislocalizedCount = 0;
  let positiveMissedOrFailedCount = 0;
  let negativeFalsePositiveCount = 0;
  let negativeTrueNegativeCount = 0;
  let cornersExcludedOccludedTotal = 0;
  let centersExcludedOccludedTotal = 0;
  let framesUnderTenPctCornerError = 0;

  const cornerMeans: number[] = [];
  const cornerMaxes: number[] = [];
  const centerMeans: number[] = [];
  const latencies: number[] = [];

  for (const ev of evaluations) {
    if (ev.latencyMs !== null) {
      latencies.push(ev.latencyMs);
    }
    if (ev.isCubePresent) {
      positiveFrames += 1;
    } else {
      negativeFrames += 1;
    }

    switch (ev.outcome) {
      case 'positive_recalled':
        positiveRecalledCount += 1;
        break;
      case 'positive_mislocalized':
        positiveMislocalizedCount += 1;
        break;
      case 'positive_missed_or_failed':
        positiveMissedOrFailedCount += 1;
        break;
      case 'positive_unscorable_occluded':
        positiveUnscorableOccludedCount += 1;
        break;
      case 'positive_unscorable_invalid_gt':
        positiveUnscorableInvalidGtCount += 1;
        break;
      case 'negative_false_positive':
        negativeFalsePositiveCount += 1;
        break;
      case 'negative_true_negative':
        negativeTrueNegativeCount += 1;
        break;
    }

    if (ev.cornerError !== null) {
      cornersExcludedOccludedTotal += ev.cornerError.excludedOccludedCount;
      if (ev.cornerError.meanErrorRatio !== null) {
        cornerMeans.push(ev.cornerError.meanErrorRatio);
      }
      if (ev.cornerError.maxErrorRatio !== null) {
        cornerMaxes.push(ev.cornerError.maxErrorRatio);
        if (ev.cornerError.maxErrorRatio < PROVISIONAL_CORNER_ERROR_TARGET_RATIO) {
          framesUnderTenPctCornerError += 1;
        }
      }
    }

    if (ev.stickerCenterError !== null) {
      centersExcludedOccludedTotal += ev.stickerCenterError.excludedOccludedCount;
      if (ev.stickerCenterError.meanErrorRatio !== null) {
        centerMeans.push(ev.stickerCenterError.meanErrorRatio);
      }
    }
  }

  const positiveEligibleFrames =
    positiveFrames - positiveUnscorableOccludedCount - positiveUnscorableInvalidGtCount;

  return {
    track,
    totalFrames: evaluations.length,
    positiveFrames,
    positiveEligibleFrames,
    positiveUnscorableOccludedCount,
    positiveUnscorableInvalidGtCount,
    negativeFrames,
    positiveRecalledCount,
    positiveMislocalizedCount,
    positiveMissedOrFailedCount,
    negativeFalsePositiveCount,
    negativeTrueNegativeCount,
    positiveRecallRate:
      positiveEligibleFrames > 0 ? positiveRecalledCount / positiveEligibleFrames : null,
    positiveMislocalizationRate:
      positiveEligibleFrames > 0
        ? positiveMislocalizedCount / positiveEligibleFrames
        : null,
    positiveMissedOrFailedRate:
      positiveEligibleFrames > 0
        ? positiveMissedOrFailedCount / positiveEligibleFrames
        : null,
    negativeFalsePositiveRate:
      negativeFrames > 0 ? negativeFalsePositiveCount / negativeFrames : null,
    cornersExcludedOccludedTotal,
    centersExcludedOccludedTotal,
    cornerMeanErrorStats: summarizeNumbers(cornerMeans),
    cornerMaxErrorStats: summarizeNumbers(cornerMaxes),
    framesUnderTenPctCornerError,
    stickerCenterMeanErrorStats: summarizeNumbers(centerMeans),
    latencyMsStats: summarizeNumbers(latencies),
  };
}

/** Groups evaluations strictly into separate Track S, Track P, and Track R summaries. */
export function summarizeByTrack(
  evaluations: readonly FrameEvaluation[],
): Readonly<Record<EvaluationTrack, TrackSummary>> {
  return {
    S: summarizeTrack(
      'S',
      evaluations.filter((e) => e.track === 'S'),
    ),
    P: summarizeTrack(
      'P',
      evaluations.filter((e) => e.track === 'P'),
    ),
    R: summarizeTrack(
      'R',
      evaluations.filter((e) => e.track === 'R'),
    ),
  };
}
