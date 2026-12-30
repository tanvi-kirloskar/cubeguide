import { describe, expect, it } from 'vitest';
import type { Quad } from '../../src/core/types';
import type { AnnotationRecord } from '../../experiments/e1-detection/annotation';
import {
  evaluateCandidateFrame,
  summarizeCandidatesByTrack,
  summarizeCandidateTrack,
} from '../../experiments/e1-detection/candidates/candidate-metrics';
import type {
  CandidateRunResult,
  LatticeCandidate,
  OuterQuadCandidate,
} from '../../experiments/e1-detection/candidates/types';

const GT_QUAD: Quad = [
  { x: 100, y: 60 },
  { x: 220, y: 60 },
  { x: 220, y: 180 },
  { x: 100, y: 180 },
];

const DECOY_QUAD: Quad = [
  { x: 10, y: 10 },
  { x: 80, y: 10 },
  { x: 80, y: 80 },
  { x: 10, y: 80 },
];

function makePositiveAnnotation(id: string, track: 'S' | 'P' | 'R' = 'S'): AnnotationRecord {
  return {
    id,
    track,
    conditionGroup: 'test',
    imageWidth: 320,
    imageHeight: 240,
    isCubePresent: true,
    corners: [
      { index: 0, visibility: 'visible', point: GT_QUAD[0] },
      { index: 1, visibility: 'visible', point: GT_QUAD[1] },
      { index: 2, visibility: 'visible', point: GT_QUAD[2] },
      { index: 3, visibility: 'visible', point: GT_QUAD[3] },
    ],
    stickerCenters: null,
  };
}

function makeNegativeAnnotation(id: string, track: 'S' | 'P' | 'R' = 'S'): AnnotationRecord {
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

function makeOuterCandidate(id: string, quad: Quad, score: number): OuterQuadCandidate {
  return {
    kind: 'outer_quad',
    id,
    source: 'contour_quad',
    quad,
    workingQuad: quad,
    score: { total: score, components: { outer: score } },
    gridSupport: {
      outerEdgeSupport: score,
      internalLineSupport: score,
      tileInteriorSupport: 0.05,
      perEdgeSupport: [score, score, score, score],
    },
    rejectionReasons: [],
  };
}

function makeRunResult<T extends OuterQuadCandidate | LatticeCandidate>(
  frameId: string,
  candidateType: 'outer_quad' | 'sticker_lattice',
  accepted: readonly T[],
  ambiguityMargin: number | null,
  stageTimingsMs: Record<string, number> = { edge: 2.0, candidate: 1.0 },
): CandidateRunResult<T> {
  return {
    candidateType,
    frameId,
    pipelineId: 'g3_sobel_nms_hyst_25_75_c8',
    naturalWidth: 320,
    naturalHeight: 240,
    workingWidth: 320,
    workingHeight: 240,
    scaleX: 1,
    scaleY: 1,
    acceptedCandidates: accepted,
    rejectedCandidates: [],
    topCandidateId: accepted[0]?.id ?? null,
    ambiguityMargin,
    stageTimingsMs,
  };
}

describe('Candidate-level evaluation metrics', () => {
  it('separates top-1 recall, any-candidate recall, false candidates on positives, and negative accepted candidates', () => {
    // Frame 1: decoy ranked #1, true cube ranked #2 (ambiguous margin 0.05 < 0.10).
    const ev1 = evaluateCandidateFrame(
      makePositiveAnnotation('pos-1'),
      makeRunResult('pos-1', 'outer_quad', [makeOuterCandidate('c1', DECOY_QUAD, 0.8), makeOuterCandidate('c2', GT_QUAD, 0.75)], 0.05),
    );
    expect(ev1.top1Recalled).toBe(false);
    expect(ev1.anyCandidateRecalled).toBe(true);
    expect(ev1.falseCandidatesOnPositive).toBe(1);
    expect(ev1.isAmbiguous).toBe(true);

    // Frame 2: true cube ranked #1 (clean, unambiguous).
    const ev2 = evaluateCandidateFrame(
      makePositiveAnnotation('pos-2'),
      makeRunResult('pos-2', 'outer_quad', [makeOuterCandidate('c1', GT_QUAD, 0.9)], null),
    );
    expect(ev2.top1Recalled).toBe(true);
    expect(ev2.anyCandidateRecalled).toBe(true);
    expect(ev2.falseCandidatesOnPositive).toBe(0);

    // Frame 3: negative frame with 2 false accepted candidates.
    const ev3 = evaluateCandidateFrame(
      makeNegativeAnnotation('neg-1'),
      makeRunResult('neg-1', 'outer_quad', [makeOuterCandidate('n1', DECOY_QUAD, 0.6), makeOuterCandidate('n2', GT_QUAD, 0.4)], 0.2),
    );
    expect(ev3.category).toBe('negative');
    expect(ev3.acceptedCandidatesOnNegative).toBe(2);
    expect(ev3.falseCandidatesOnPositive).toBe(0);

    // Frame 4: negative frame cleanly rejected.
    const ev4 = evaluateCandidateFrame(
      makeNegativeAnnotation('neg-2'),
      makeRunResult('neg-2', 'outer_quad', [], null),
    );
    expect(ev4.acceptedCandidatesOnNegative).toBe(0);

    const summary = summarizeCandidateTrack('S', 'outer_quad', [ev1, ev2, ev3, ev4]);
    expect(summary.positiveEligibleFrames).toBe(2);
    expect(summary.top1RecallRate).toBeCloseTo(0.5, 6);
    expect(summary.anyCandidateRecallRate).toBeCloseTo(1.0, 6);
    expect(summary.falseCandidatesPerPositiveImage).toBeCloseTo(0.5, 6);
    expect(summary.acceptedCandidatesPerNegativeImage).toBeCloseTo(1.0, 6);
    expect(summary.negativeFrameFalsePositiveRate).toBeCloseTo(0.5, 6);
    expect(summary.multiCandidateFrameCount).toBe(2);
    expect(summary.ambiguousFrameCount).toBe(1);
    expect(summary.ambiguityRate).toBeCloseTo(0.5, 6);
    expect(summary.acceptedQuadValidityRate).toBeCloseTo(1.0, 6);
    expect(summary.stageLatencyStats.edge?.mean).toBeCloseTo(2.0, 6);
  });

  it('excludes fully occluded positive frames from denominators and counts invalid accepted quads', () => {
    const occluded: AnnotationRecord = {
      ...makePositiveAnnotation('occ-1'),
      corners: [
        { index: 0, visibility: 'occluded', point: null },
        { index: 1, visibility: 'occluded', point: null },
        { index: 2, visibility: 'occluded', point: null },
        { index: 3, visibility: 'occluded', point: null },
      ],
    };
    const invalidQuad: Quad = [
      { x: 100, y: 60 },
      { x: 100, y: 180 },
      { x: 220, y: 180 },
      { x: 220, y: 60 },
    ]; // CCW -> invalid
    const ev = evaluateCandidateFrame(
      occluded,
      makeRunResult('occ-1', 'outer_quad', [makeOuterCandidate('bad', invalidQuad, 0.5)], null),
    );
    expect(ev.category).toBe('positive_unscorable_occluded');
    expect(ev.validAcceptedQuadCount).toBe(0);
    expect(ev.invalidAcceptedQuadCount).toBe(1);

    const summary = summarizeCandidateTrack('S', 'outer_quad', [ev]);
    expect(summary.positiveEligibleFrames).toBe(0);
    expect(summary.positiveUnscorableOccludedCount).toBe(1);
    expect(summary.top1RecallRate).toBeNull();
    expect(summary.anyCandidateRecallRate).toBeNull();
    expect(summary.acceptedQuadValidityRate).toBe(0);
  });

  it('tracks Candidate B grid-fit residual and missing slots and refuses to mix tracks or candidate types', () => {
    const lattice: LatticeCandidate = {
      kind: 'sticker_lattice',
      id: 'lat-1',
      observedRegions: [],
      slotAssignments: [1, 2, 3, 4, 5, 6, 7, null, 9],
      missingSlots: [7],
      inferredQuad: GT_QUAD,
      inferredWorkingQuad: GT_QUAD,
      gridFitResidualRatio: 0.04,
      maxCenterResidualRatio: 0.07,
      estimatedCellWidthNaturalPx: 40,
      score: { total: 0.85, components: { residual: 0.9 } },
      isAmbiguous: false,
      rejectionReasons: [],
    };
    const evR = evaluateCandidateFrame(
      makePositiveAnnotation('r-1', 'R'),
      makeRunResult('r-1', 'sticker_lattice', [lattice], null),
    );
    const byTrack = summarizeCandidatesByTrack('sticker_lattice', [evR]);
    expect(byTrack.R.top1RecalledCount).toBe(1);
    expect(byTrack.R.observedSlotsStats.mean).toBe(8);
    expect(byTrack.R.fullNineSlotFrameCount).toBe(0);
    expect(byTrack.R.totalMissingSlots).toBe(1);
    expect(byTrack.R.gridFitResidualStats.mean).toBeCloseTo(0.04, 6);
    expect(byTrack.S.totalFrames).toBe(0);

    expect(() => summarizeCandidateTrack('S', 'sticker_lattice', [evR])).toThrow();
    expect(() => summarizeCandidateTrack('R', 'outer_quad', [evR])).toThrow();
  });
});
