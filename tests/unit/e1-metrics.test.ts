import { describe, expect, it } from 'vitest';
import type { DetectionResult, Point2D, Quad } from '../../src/core/types';
import {
  DEFAULT_HOMOGRAPHY_QA_THRESHOLD_RATIO,
  extractCompleteQuad,
  runHomographyQA,
  validateAnnotationRecord,
  type AnnotatedPoint,
  type AnnotationRecord,
  type EvaluationTrack,
} from '../../experiments/e1-detection/annotation';
import {
  computeCornerError,
  evaluateFrame,
  getStickerPermutationForShift,
  summarizeByTrack,
  summarizeTrack,
} from '../../experiments/e1-detection/metrics';
import { rotateQuadIndices } from '../../src/vision/geometry';
import { E1_FIXTURE_SPECS, generateE1Fixture } from '../fixtures/synthetic/generator';

function toAnnotatedCorners(
  quad: Quad,
): readonly [AnnotatedPoint, AnnotatedPoint, AnnotatedPoint, AnnotatedPoint] {
  return [
    { index: 0, visibility: 'visible', point: quad[0] },
    { index: 1, visibility: 'visible', point: quad[1] },
    { index: 2, visibility: 'visible', point: quad[2] },
    { index: 3, visibility: 'visible', point: quad[3] },
  ];
}

function toAnnotatedCenters(
  centers: readonly Point2D[],
): readonly [
  AnnotatedPoint,
  AnnotatedPoint,
  AnnotatedPoint,
  AnnotatedPoint,
  AnnotatedPoint,
  AnnotatedPoint,
  AnnotatedPoint,
  AnnotatedPoint,
  AnnotatedPoint,
] {
  return [
    { index: 0, visibility: 'visible', point: centers[0]! },
    { index: 1, visibility: 'visible', point: centers[1]! },
    { index: 2, visibility: 'visible', point: centers[2]! },
    { index: 3, visibility: 'visible', point: centers[3]! },
    { index: 4, visibility: 'visible', point: centers[4]! },
    { index: 5, visibility: 'visible', point: centers[5]! },
    { index: 6, visibility: 'visible', point: centers[6]! },
    { index: 7, visibility: 'visible', point: centers[7]! },
    { index: 8, visibility: 'visible', point: centers[8]! },
  ];
}

function makeSyntheticRecord(index: number, track: EvaluationTrack = 'S'): AnnotationRecord {
  const spec = E1_FIXTURE_SPECS[index]!;
  const fx = generateE1Fixture(spec);
  return {
    id: spec.id,
    track,
    conditionGroup: spec.category,
    imageWidth: spec.width,
    imageHeight: spec.height,
    isCubePresent: true,
    corners: toAnnotatedCorners(spec.quad),
    stickerCenters: toAnnotatedCenters(fx.stickerCentersPx),
  };
}

function makeNegativeRecord(id: string, track: EvaluationTrack): AnnotationRecord {
  return {
    id,
    track,
    conditionGroup: 'negative',
    imageWidth: 320,
    imageHeight: 240,
    isCubePresent: false,
    corners: null,
    stickerCenters: null,
  };
}

describe('annotation validation and visibility rules', () => {
  it('accepts valid positive records and negative records', () => {
    const pos = makeSyntheticRecord(0, 'S');
    expect(validateAnnotationRecord(pos).ok).toBe(true);
    expect(extractCompleteQuad(pos)).toEqual(E1_FIXTURE_SPECS[0]!.quad);

    const neg = makeNegativeRecord('NEG-001', 'R');
    expect(validateAnnotationRecord(neg).ok).toBe(true);
    expect(extractCompleteQuad(neg)).toBeNull();
  });

  it('forbids invented coordinates on occluded points and requires non-null otherwise', () => {
    const base = makeSyntheticRecord(0, 'R');
    const badOccluded = {
      ...base,
      corners: [
        base.corners![0],
        base.corners![1],
        { index: 2, visibility: 'occluded', point: { x: 230, y: 190 } },
        base.corners![3],
      ],
    };
    const badResult = validateAnnotationRecord(badOccluded);
    expect(badResult.ok).toBe(false);

    const validOccluded = {
      ...base,
      corners: [
        base.corners![0],
        base.corners![1],
        { index: 2, visibility: 'occluded' as const, point: null },
        base.corners![3],
      ] as const,
    };
    expect(validateAnnotationRecord(validOccluded).ok).toBe(true);
    expect(extractCompleteQuad(validOccluded)).toBeNull();

    const missingVisible = {
      ...base,
      corners: [
        { index: 0, visibility: 'visible', point: null },
        base.corners![1],
        base.corners![2],
        base.corners![3],
      ],
    };
    expect(validateAnnotationRecord(missingVisible).ok).toBe(false);
  });

  it('rejects negative frames carrying non-null corners or invalid tracks', () => {
    const pos = makeSyntheticRecord(0, 'R');
    expect(
      validateAnnotationRecord({
        ...pos,
        isCubePresent: false,
      }).ok,
    ).toBe(false);
    expect(
      validateAnnotationRecord({
        ...pos,
        track: 'X',
      }).ok,
    ).toBe(false);
  });
});

describe('homography QA diagnostic (configurable, non-definitive)', () => {
  it('passes clean synthetic annotations and flags perturbed centres using configurable threshold', () => {
    const clean = makeSyntheticRecord(2, 'S'); // skewed perspective quad
    const cleanQA = runHomographyQA(clean);
    expect(cleanQA.status).toBe('ok');
    expect(cleanQA.needsReview).toBe(false);
    expect(cleanQA.reviewThresholdRatio).toBe(DEFAULT_HOMOGRAPHY_QA_THRESHOLD_RATIO);
    expect(cleanQA.maxResidualRatio!).toBeLessThan(0.001);

    // Perturb sticker centre 4 by +5 px (~10% of cell width).
    const perturbedCenters = clean.stickerCenters!.map((c, idx) =>
      idx === 4 && c.point !== null
        ? { ...c, point: { x: c.point.x + 5, y: c.point.y } }
        : c,
    ) as unknown as AnnotationRecord['stickerCenters'];
    const perturbed: AnnotationRecord = { ...clean, stickerCenters: perturbedCenters };

    const defaultFlag = runHomographyQA(perturbed, { reviewThresholdRatio: 0.06 });
    expect(defaultFlag.status).toBe('needs_review');
    expect(defaultFlag.needsReview).toBe(true);

    // Higher configured threshold treats the exact same record as ok (diagnostic, not auto-reject).
    const relaxedFlag = runHomographyQA(perturbed, { reviewThresholdRatio: 0.2 });
    expect(relaxedFlag.status).toBe('ok');
    expect(relaxedFlag.needsReview).toBe(false);
  });

  it('returns not_applicable_occluded_corner when any corner is occluded', () => {
    const base = makeSyntheticRecord(7, 'R');
    const occluded: AnnotationRecord = {
      ...base,
      corners: [
        base.corners![0],
        base.corners![1],
        { index: 2, visibility: 'occluded', point: null },
        base.corners![3],
      ],
    };
    const qa = runHomographyQA(occluded);
    expect(qa.status).toBe('not_applicable_occluded_corner');
    expect(qa.needsReview).toBe(false);
  });
});

describe('cyclic-shift invariance and occlusion exclusion', () => {
  it('matches all 4 clockwise cyclic shifts with zero corner and centre error', () => {
    const record = makeSyntheticRecord(4, 'S'); // +42 deg rotated cube face
    const gtQuad = extractCompleteQuad(record)!;

    for (const shift of [0, 1, 2, 3] as const) {
      const shiftedPred = rotateQuadIndices(gtQuad, shift);
      const detection: DetectionResult = {
        status: 'detected',
        timestampMs: 10,
        quad: shiftedPred,
        confidence: 0.99,
        latencyMs: 4.2,
      };
      const ev = evaluateFrame(record, detection);
      expect(ev.outcome).toBe('positive_recalled');
      expect(ev.cornerError!.matchedCyclicShift).toBe((4 - shift) % 4);
      expect(ev.cornerError!.meanErrorRatio!).toBeLessThan(1e-6);
      expect(ev.stickerCenterError!.meanErrorRatio!).toBeLessThan(0.001);
      expect(getStickerPermutationForShift(shift)).toHaveLength(9);
    }
  });

  it('rejects counter-clockwise/reflected quads instead of silently reflecting them', () => {
    const record = makeSyntheticRecord(0, 'S');
    const gtQuad = extractCompleteQuad(record)!;
    const reflected: Quad = [gtQuad[0], gtQuad[3], gtQuad[2], gtQuad[1]];

    expect(() => computeCornerError(record.corners!, reflected)).toThrow();

    const ev = evaluateFrame(record, {
      status: 'detected',
      timestampMs: 0,
      quad: reflected,
      confidence: 0.9,
    });
    expect(ev.outcome).toBe('positive_mislocalized');
    expect(ev.invalidWindingOrNonConvex).toBe(true);
  });

  it('strictly excludes occluded corners and centres and reports excluded counts', () => {
    const base = makeSyntheticRecord(7, 'R');
    const occludedRecord: AnnotationRecord = {
      ...base,
      corners: [
        base.corners![0],
        base.corners![1],
        { index: 2, visibility: 'occluded', point: null },
        base.corners![3],
      ],
      stickerCenters: [
        base.stickerCenters![0],
        base.stickerCenters![1],
        base.stickerCenters![2],
        base.stickerCenters![3],
        base.stickerCenters![4],
        { index: 5, visibility: 'partially_occluded', point: base.stickerCenters![5].point },
        base.stickerCenters![6],
        base.stickerCenters![7],
        { index: 8, visibility: 'occluded', point: null },
      ],
    };

    const gtQuad = extractCompleteQuad(base)!;
    const ev = evaluateFrame(
      occludedRecord,
      { status: 'detected', timestampMs: 1, quad: gtQuad, confidence: 0.95 },
      { includePartiallyOccluded: false },
    );

    expect(ev.cornerError!.observedCount).toBe(3);
    expect(ev.cornerError!.excludedOccludedCount).toBe(1);
    expect(ev.cornerError!.scaleSource).toBe('visible_edges');
    expect(ev.stickerCenterError!.observedCount).toBe(7);
    expect(ev.stickerCenterError!.excludedOccludedCount).toBe(2);
  });
});

describe('metric and track separation (Track S / P / R)', () => {
  it('separates negative-image FPR from positive mislocalisation, missed/failed, and recall', () => {
    const posRecalled = makeSyntheticRecord(0, 'R');
    const posMislocalized = makeSyntheticRecord(1, 'R');
    const posMissed = makeSyntheticRecord(2, 'R');
    const negFP = makeNegativeRecord('NEG-FP', 'R');
    const negTN = makeNegativeRecord('NEG-TN', 'R');

    const gt0 = extractCompleteQuad(posRecalled)!;
    const farShiftedQuad: Quad = [
      { x: 0, y: 0 },
      { x: 50, y: 0 },
      { x: 50, y: 50 },
      { x: 0, y: 50 },
    ];

    const evals = [
      evaluateFrame(posRecalled, {
        status: 'detected',
        timestampMs: 1,
        quad: gt0,
        confidence: 0.95,
        latencyMs: 12,
      }),
      evaluateFrame(posMislocalized, {
        status: 'detected',
        timestampMs: 2,
        quad: farShiftedQuad,
        confidence: 0.9,
        latencyMs: 15,
      }),
      evaluateFrame(posMissed, {
        status: 'not_detected',
        timestampMs: 3,
        quad: null,
        confidence: 0,
        latencyMs: 9,
      }),
      evaluateFrame(negFP, {
        status: 'detected',
        timestampMs: 4,
        quad: farShiftedQuad,
        confidence: 0.8,
        latencyMs: 10,
      }),
      evaluateFrame(negTN, {
        status: 'not_detected',
        timestampMs: 5,
        quad: null,
        confidence: 0,
        latencyMs: 8,
      }),
    ];

    const summary = summarizeTrack('R', evals);
    expect(summary.positiveFrames).toBe(3);
    expect(summary.negativeFrames).toBe(2);
    expect(summary.positiveRecallRate).toBeCloseTo(1 / 3, 6);
    expect(summary.positiveMislocalizationRate).toBeCloseTo(1 / 3, 6);
    expect(summary.positiveMissedOrFailedRate).toBeCloseTo(1 / 3, 6);
    // Only negative frames feed negative-image FPR (1 out of 2, NOT 2 out of 5).
    expect(summary.negativeFalsePositiveRate).toBeCloseTo(0.5, 6);
    expect(summary.framesUnderTenPctCornerError).toBe(1);
    expect(summary.latencyMsStats.median).toBe(10);
  });

  it('keeps Track S, Track P, and Track R summaries strictly separate and forbids mixing', () => {
    const sRecord = makeSyntheticRecord(0, 'S');
    const pRecord = makeSyntheticRecord(1, 'P');
    const rRecord = makeSyntheticRecord(2, 'R');

    const evals = [
      evaluateFrame(sRecord, {
        status: 'detected',
        timestampMs: 1,
        quad: extractCompleteQuad(sRecord)!,
        confidence: 1,
      }),
      evaluateFrame(pRecord, {
        status: 'not_detected',
        timestampMs: 2,
        quad: null,
        confidence: 0,
      }),
      evaluateFrame(rRecord, {
        status: 'detected',
        timestampMs: 3,
        quad: extractCompleteQuad(rRecord)!,
        confidence: 0.9,
      }),
    ];

    const byTrack = summarizeByTrack(evals);
    expect(byTrack.S.totalFrames).toBe(1);
    expect(byTrack.S.positiveRecallRate).toBe(1);
    expect(byTrack.P.totalFrames).toBe(1);
    expect(byTrack.P.positiveRecallRate).toBe(0);
    expect(byTrack.P.positiveMissedOrFailedRate).toBe(1);
    expect(byTrack.R.totalFrames).toBe(1);
    expect(byTrack.R.positiveRecallRate).toBe(1);

    expect(() => summarizeTrack('S', evals)).toThrow();
  });

  it('handles empty denominators, invalid present detections, and enforces mutual exclusivity', () => {
    // Empty track: all rates and stats are null, counts are 0.
    const empty = summarizeTrack('S', []);
    expect(empty.totalFrames).toBe(0);
    expect(empty.positiveRecallRate).toBeNull();
    expect(empty.positiveMislocalizationRate).toBeNull();
    expect(empty.positiveMissedOrFailedRate).toBeNull();
    expect(empty.negativeFalsePositiveRate).toBeNull();
    expect(empty.cornerMeanErrorStats).toEqual({
      count: 0,
      mean: null,
      median: null,
      p90: null,
      p95: null,
      max: null,
    });

    // Negative-only track: positive rates remain null.
    const negOnly = summarizeTrack('R', [
      evaluateFrame(makeNegativeRecord('N1', 'R'), {
        status: 'not_detected',
        timestampMs: 1,
        quad: null,
        confidence: 0,
      }),
    ]);
    expect(negOnly.positiveRecallRate).toBeNull();
    expect(negOnly.positiveMislocalizationRate).toBeNull();
    expect(negOnly.positiveMissedOrFailedRate).toBeNull();
    expect(negOnly.negativeFalsePositiveRate).toBe(0);

    // Positive-only track including invalid present detections:
    // (a) status='detected' with quad=null -> positive_missed_or_failed
    // (b) status='detected' with NaN quad -> positive_mislocalized (invalidWindingOrNonConvex=true)
    const p1 = makeSyntheticRecord(0, 'P');
    const p2 = makeSyntheticRecord(1, 'P');
    const p3 = makeSyntheticRecord(2, 'P');
    const nanQuad: Quad = [
      { x: Number.NaN, y: 0 },
      { x: 10, y: 0 },
      { x: 10, y: 10 },
      { x: 0, y: 10 },
    ];
    const evals = [
      evaluateFrame(p1, {
        status: 'detected',
        timestampMs: 1,
        quad: extractCompleteQuad(p1)!,
        confidence: 0.9,
      }),
      evaluateFrame(p2, {
        status: 'detected',
        timestampMs: 2,
        quad: null,
        confidence: 0.8,
      }),
      evaluateFrame(p3, {
        status: 'detected',
        timestampMs: 3,
        quad: nanQuad,
        confidence: 0.7,
      }),
    ];
    expect(evals[1]!.outcome).toBe('positive_missed_or_failed');
    expect(evals[2]!.outcome).toBe('positive_mislocalized');
    expect(evals[2]!.invalidWindingOrNonConvex).toBe(true);

    const posOnly = summarizeTrack('P', evals);
    expect(posOnly.negativeFalsePositiveRate).toBeNull();
    expect(
      posOnly.positiveRecalledCount +
        posOnly.positiveMislocalizedCount +
        posOnly.positiveMissedOrFailedCount,
    ).toBe(posOnly.positiveEligibleFrames);
    expect(
      posOnly.positiveEligibleFrames +
        posOnly.positiveUnscorableOccludedCount +
        posOnly.positiveUnscorableInvalidGtCount,
    ).toBe(posOnly.positiveFrames);
    expect(
      posOnly.negativeFalsePositiveCount + posOnly.negativeTrueNegativeCount,
    ).toBe(posOnly.negativeFrames);
  });

  it('classifies all-4-corners-occluded positive frames as unscorable and excludes them from eligible denominators', () => {
    const base = makeSyntheticRecord(0, 'R');
    const gtQuad = extractCompleteQuad(base)!;
    const allOccluded: AnnotationRecord = {
      ...base,
      corners: [
        { index: 0, visibility: 'occluded', point: null },
        { index: 1, visibility: 'occluded', point: null },
        { index: 2, visibility: 'occluded', point: null },
        { index: 3, visibility: 'occluded', point: null },
      ],
    };

    const evDetected = evaluateFrame(allOccluded, {
      status: 'detected',
      timestampMs: 1,
      quad: gtQuad,
      confidence: 0.9,
    });
    const evMissed = evaluateFrame(allOccluded, {
      status: 'not_detected',
      timestampMs: 2,
      quad: null,
      confidence: 0,
    });

    expect(evDetected.outcome).toBe('positive_unscorable_occluded');
    expect(evDetected.unscorableReason).toBeDefined();
    expect(evMissed.outcome).toBe('positive_unscorable_occluded');

    // Track with only unscorable occluded frames -> eligible denominator is 0, rates are null.
    const summaryOnlyUnscorable = summarizeTrack('R', [evDetected, evMissed]);
    expect(summaryOnlyUnscorable.positiveFrames).toBe(2);
    expect(summaryOnlyUnscorable.positiveEligibleFrames).toBe(0);
    expect(summaryOnlyUnscorable.positiveUnscorableOccludedCount).toBe(2);
    expect(summaryOnlyUnscorable.positiveMislocalizedCount).toBe(0);
    expect(summaryOnlyUnscorable.positiveMissedOrFailedCount).toBe(0);
    expect(summaryOnlyUnscorable.positiveRecallRate).toBeNull();
    expect(summaryOnlyUnscorable.positiveMislocalizationRate).toBeNull();
    expect(summaryOnlyUnscorable.positiveMissedOrFailedRate).toBeNull();
  });

  it('scores partial visibility with 1, 2, and 3 observable corners accurately', () => {
    const base = makeSyntheticRecord(0, 'R');
    const gtQuad = extractCompleteQuad(base)!;

    for (const observableCount of [1, 2, 3] as const) {
      const corners = [0, 1, 2, 3].map((i) =>
        i < observableCount
          ? { index: i, visibility: 'visible' as const, point: gtQuad[i]! }
          : { index: i, visibility: 'occluded' as const, point: null },
      ) as unknown as AnnotationRecord['corners'];

      const record: AnnotationRecord = { ...base, corners };
      const ev = evaluateFrame(record, {
        status: 'detected',
        timestampMs: 1,
        quad: gtQuad,
        confidence: 0.95,
      });

      expect(ev.outcome).toBe('positive_recalled');
      expect(ev.cornerError!.observedCount).toBe(observableCount);
      expect(ev.cornerError!.excludedOccludedCount).toBe(4 - observableCount);
      expect(ev.cornerError!.meanErrorRatio!).toBeLessThan(1e-6);
      expect(ev.cornerError!.scaleSource).toBe(
        observableCount === 1 ? 'predicted_fallback' : 'visible_edges',
      );
    }
  });

  it('separates malformed/missing GT from ordinary misses and preserves eligible denominators', () => {
    const validPos = makeSyntheticRecord(0, 'R');
    const gtQuad = extractCompleteQuad(validPos)!;

    const missingCorners: AnnotationRecord = {
      ...validPos,
      id: 'BAD-MISSING',
      corners: null,
    };
    const visibleWithNull: AnnotationRecord = {
      ...validPos,
      id: 'BAD-VISIBLE-NULL',
      corners: [
        { index: 0, visibility: 'visible', point: null },
        validPos.corners![1],
        validPos.corners![2],
        validPos.corners![3],
      ],
    };
    const occludedWithInventedPoint: AnnotationRecord = {
      ...validPos,
      id: 'BAD-OCCLUDED-POINT',
      corners: [
        validPos.corners![0],
        validPos.corners![1],
        { index: 2, visibility: 'occluded', point: gtQuad[2] },
        validPos.corners![3],
      ],
    };
    const allOccluded: AnnotationRecord = {
      ...validPos,
      id: 'OCC-ALL-4',
      corners: [
        { index: 0, visibility: 'occluded', point: null },
        { index: 1, visibility: 'occluded', point: null },
        { index: 2, visibility: 'occluded', point: null },
        { index: 3, visibility: 'occluded', point: null },
      ],
    };

    const farQuad: Quad = [
      { x: 0, y: 0 },
      { x: 40, y: 0 },
      { x: 40, y: 40 },
      { x: 0, y: 40 },
    ];

    const evals = [
      evaluateFrame(validPos, {
        status: 'detected',
        timestampMs: 1,
        quad: gtQuad,
        confidence: 0.99,
      }),
      evaluateFrame(
        { ...validPos, id: 'POS-MISLOC' },
        { status: 'detected', timestampMs: 2, quad: farQuad, confidence: 0.8 },
      ),
      evaluateFrame(
        { ...validPos, id: 'POS-NULL-QUAD' },
        { status: 'detected', timestampMs: 3, quad: null, confidence: 0.7 },
      ),
      evaluateFrame(allOccluded, {
        status: 'detected',
        timestampMs: 4,
        quad: gtQuad,
        confidence: 0.9,
      }),
      evaluateFrame(missingCorners, {
        status: 'not_detected',
        timestampMs: 5,
        quad: null,
        confidence: 0,
      }),
      evaluateFrame(visibleWithNull, {
        status: 'not_detected',
        timestampMs: 6,
        quad: null,
        confidence: 0,
      }),
      evaluateFrame(occludedWithInventedPoint, {
        status: 'detected',
        timestampMs: 7,
        quad: gtQuad,
        confidence: 0.9,
      }),
    ];

    expect(evals[0]!.outcome).toBe('positive_recalled');
    expect(evals[1]!.outcome).toBe('positive_mislocalized');
    expect(evals[2]!.outcome).toBe('positive_missed_or_failed');
    expect(evals[3]!.outcome).toBe('positive_unscorable_occluded');
    expect(evals[4]!.outcome).toBe('positive_unscorable_invalid_gt');
    expect(evals[5]!.outcome).toBe('positive_unscorable_invalid_gt');
    expect(evals[6]!.outcome).toBe('positive_unscorable_invalid_gt');

    const summary = summarizeTrack('R', evals);
    expect(summary.positiveFrames).toBe(7);
    expect(summary.positiveUnscorableOccludedCount).toBe(1);
    expect(summary.positiveUnscorableInvalidGtCount).toBe(3);
    expect(summary.positiveEligibleFrames).toBe(3);
    expect(summary.positiveRecallRate).toBeCloseTo(1 / 3, 6);
    expect(summary.positiveMislocalizationRate).toBeCloseTo(1 / 3, 6);
    expect(summary.positiveMissedOrFailedRate).toBeCloseTo(1 / 3, 6);
    expect(summary.negativeFalsePositiveRate).toBeNull();
    expect(
      summary.positiveRecalledCount +
        summary.positiveMislocalizedCount +
        summary.positiveMissedOrFailedCount,
    ).toBe(summary.positiveEligibleFrames);
    expect(
      summary.positiveEligibleFrames +
        summary.positiveUnscorableOccludedCount +
        summary.positiveUnscorableInvalidGtCount,
    ).toBe(summary.positiveFrames);
  });
});
