import { describe, expect, it } from 'vitest';
import type { Quad } from '../../src/core/types';
import {
  applyHomography,
  computeHomography,
  distance2D,
  UNIT_STICKER_CENTERS,
} from '../../src/vision/geometry';
import type { AnnotationRecord } from '../../experiments/e1-detection/annotation';
import { runProvisionalEdgeBaseline } from '../../experiments/e1-detection/candidates/edge-baseline';
import {
  computeConvexQuadIoU,
  computeFitResiduals,
  evaluateFrameAudited,
  extractTileRegions,
  fitHomographyDLT,
  projectUnitQuadFromHomography,
  runCandidateB,
  summarizeAuditedTrack,
} from '../../experiments/e1-detection/candidates/sticker-lattice/candidate-b-exports';
import { E1_FIXTURE_SPECS, generateE1Fixture } from '../fixtures/synthetic/generator';
import { E1_NEGATIVE_FIXTURE_SPECS, generateE1NegativeFixture } from '../fixtures/synthetic/negatives';

describe('Normalized DLT homography fitter', () => {
  it('recovers an exact perspective homography and outer corners from 9 or 6 sticker centres', () => {
    const gtQuad: Quad = [
      { x: 110, y: 50 },
      { x: 265, y: 68 },
      { x: 248, y: 215 },
      { x: 88, y: 192 },
    ];
    const gtH = computeHomography(gtQuad)!;
    const dstAll = UNIT_STICKER_CENTERS.map((p) => applyHomography(gtH.forward, p)!);

    // Exact 9-point fit.
    const fitted9 = fitHomographyDLT(UNIT_STICKER_CENTERS, dstAll);
    expect(fitted9).not.toBeNull();
    const res9 = computeFitResiduals(fitted9!, UNIT_STICKER_CENTERS, dstAll)!;
    expect(res9.rmsePx).toBeLessThan(1e-6);
    expect(res9.maxPx).toBeLessThan(1e-6);
    const proj9 = projectUnitQuadFromHomography(fitted9!)!;
    for (let i = 0; i < 4; i += 1) {
      expect(distance2D(proj9[i]!, gtQuad[i]!)).toBeLessThan(1e-5);
    }

    // Overdetermined 6-point subset (simulating 3 missing occluded tiles).
    const keep = [0, 1, 2, 3, 4, 6];
    const src6 = keep.map((i) => UNIT_STICKER_CENTERS[i]!);
    const dst6 = keep.map((i) => dstAll[i]!);
    const fitted6 = fitHomographyDLT(src6, dst6);
    expect(fitted6).not.toBeNull();
    const proj6 = projectUnitQuadFromHomography(fitted6!)!;
    for (let i = 0; i < 4; i += 1) {
      expect(distance2D(proj6[i]!, gtQuad[i]!)).toBeLessThan(1e-5);
    }
  });

  it('rejects insufficient, mismatched, collinear, and non-finite inputs', () => {
    expect(fitHomographyDLT(UNIT_STICKER_CENTERS.slice(0, 3), UNIT_STICKER_CENTERS.slice(0, 3))).toBeNull();
    expect(fitHomographyDLT(UNIT_STICKER_CENTERS.slice(0, 4), UNIT_STICKER_CENTERS.slice(0, 5))).toBeNull();

    const collinear = [
      { x: 0, y: 0 },
      { x: 1, y: 1 },
      { x: 2, y: 2 },
      { x: 3, y: 3 },
    ];
    expect(fitHomographyDLT(UNIT_STICKER_CENTERS.slice(0, 4), collinear)).toBeNull();

    const bad = [
      { x: Number.NaN, y: 0 },
      { x: 10, y: 0 },
      { x: 10, y: 10 },
      { x: 0, y: 10 },
    ];
    expect(fitHomographyDLT(UNIT_STICKER_CENTERS.slice(0, 4), bad)).toBeNull();
  });
});

describe('Candidate B (sticker-centre lattice)', () => {
  it('detects all 9 tiles on the front-facing synthetic cube and cleanly rejects all 3 synthetic negatives', () => {
    const front = generateE1Fixture(E1_FIXTURE_SPECS.find((s) => s.id === 'SYN-E1-001')!);
    const { edgeMap } = runProvisionalEdgeBaseline(front.frame);

    const extracted = extractTileRegions(edgeMap);
    expect(extracted.regions.length).toBe(9);

    const run = runCandidateB(edgeMap);
    expect(run.acceptedCandidates.length).toBeGreaterThanOrEqual(1);
    const top = run.acceptedCandidates[0]!;
    expect(top.missingSlots).toEqual([]);
    expect(top.inferredQuad).not.toBeNull();
    expect(top.gridFitResidualRatio).not.toBeNull();
    expect(top.gridFitResidualRatio!).toBeLessThan(0.05);

    // Determinism check.
    const run2 = runCandidateB(edgeMap);
    expect(run2.acceptedCandidates.map((c) => c.id)).toEqual(
      run.acceptedCandidates.map((c) => c.id),
    );

    // All 3 synthetic negative fixtures must yield zero accepted lattices.
    for (const negSpec of E1_NEGATIVE_FIXTURE_SPECS) {
      const negEdges = runProvisionalEdgeBaseline(generateE1NegativeFixture(negSpec).frame).edgeMap;
      expect(runCandidateB(negEdges).acceptedCandidates).toEqual([]);
    }
  });

  it('keeps missing slots explicit (never inventing hidden centres) on partially occluded synthetic cube', () => {
    const occ = generateE1Fixture(E1_FIXTURE_SPECS.find((s) => s.id === 'SYN-E1-008')!);
    const { edgeMap } = runProvisionalEdgeBaseline(occ.frame);
    const run = runCandidateB(edgeMap);

    // Either rejected as incomplete or accepted with explicit missingSlots > 0 (never hallucinated 9/9).
    const all = [...run.acceptedCandidates, ...run.rejectedCandidates];
    expect(all.length).toBeGreaterThanOrEqual(1);
    const best = all[0]!;
    expect(best.missingSlots.length).toBeGreaterThan(0);
    for (const slotIdx of best.missingSlots) {
      expect(best.slotAssignments[slotIdx]).toBeNull();
    }
  });

  it('computes convex quad IoU and keeps audited outcomes and conditional errors strictly separated', () => {
    const q1: Quad = [
      { x: 100, y: 100 },
      { x: 200, y: 100 },
      { x: 200, y: 200 },
      { x: 100, y: 200 },
    ];
    const qShift: Quad = [
      { x: 150, y: 100 },
      { x: 250, y: 100 },
      { x: 250, y: 200 },
      { x: 150, y: 200 },
    ];
    const qFar: Quad = [
      { x: 400, y: 400 },
      { x: 500, y: 400 },
      { x: 500, y: 500 },
      { x: 400, y: 500 },
    ];
    expect(computeConvexQuadIoU(q1, q1)).toBeCloseTo(1, 6);
    // Overlap = 50*100 = 5000, union = 10000+10000-5000 = 15000 -> IoU = 1/3.
    expect(computeConvexQuadIoU(q1, qShift)).toBeCloseTo(1 / 3, 5);
    expect(computeConvexQuadIoU(q1, qFar)).toBe(0);

    const ann: AnnotationRecord = {
      id: 'audit-pos-1',
      track: 'S',
      conditionGroup: 'test',
      imageWidth: 640,
      imageHeight: 360,
      isCubePresent: true,
      corners: [
        { index: 0, visibility: 'visible', point: q1[0] },
        { index: 1, visibility: 'visible', point: q1[1] },
        { index: 2, visibility: 'visible', point: q1[2] },
        { index: 3, visibility: 'visible', point: q1[3] },
      ],
      stickerCenters: null,
    };

    // Frame with 1 correct top-1 + 1 same-cube overlapping sub-quad + 1 far background false cand.
    const ev = evaluateFrameAudited(ann, {
      candidateType: 'outer_quad',
      frameId: 'audit-pos-1',
      pipelineId: 'g3_sobel_nms_hyst_25_75_c8',
      naturalWidth: 640,
      naturalHeight: 360,
      workingWidth: 640,
      workingHeight: 360,
      scaleX: 1,
      scaleY: 1,
      acceptedCandidates: [
        {
          kind: 'outer_quad',
          id: 'ok',
          source: 'segment_assembly',
          quad: q1,
          workingQuad: q1,
          score: { total: 0.9, components: {} },
          gridSupport: { outerEdgeSupport: 1, internalLineSupport: 1, tileInteriorSupport: 0, perEdgeSupport: [1, 1, 1, 1] },
          rejectionReasons: [],
        },
        {
          kind: 'outer_quad',
          id: 'overlap',
          source: 'segment_assembly',
          quad: qShift,
          workingQuad: qShift,
          score: { total: 0.7, components: {} },
          gridSupport: { outerEdgeSupport: 0.7, internalLineSupport: 0.7, tileInteriorSupport: 0, perEdgeSupport: [0.7, 0.7, 0.7, 0.7] },
          rejectionReasons: [],
        },
        {
          kind: 'outer_quad',
          id: 'bg',
          source: 'segment_assembly',
          quad: qFar,
          workingQuad: qFar,
          score: { total: 0.5, components: {} },
          gridSupport: { outerEdgeSupport: 0.5, internalLineSupport: 0.5, tileInteriorSupport: 0, perEdgeSupport: [0.5, 0.5, 0.5, 0.5] },
          rejectionReasons: [],
        },
      ],
      rejectedCandidates: [],
      topCandidateId: 'ok',
      ambiguityMargin: 0.2,
      stageTimingsMs: {},
    });

    expect(ev.outcome).toBe('correct_top1');
    expect(ev.matchedGtCount).toBe(1);
    expect(ev.sameCubeOverlappingCount).toBe(1);
    expect(ev.backgroundFalseCandidateCount).toBe(1);

    const summary = summarizeAuditedTrack('S', 'outer_quad', [ev]);
    expect(summary.correctTop1Count + summary.incorrectTop1Count + summary.missedTop1Count).toBe(
      summary.positiveEligibleFrames,
    );
    expect(summary.correctCornerMeanErrStats.mean).toBeCloseTo(0, 6);
    expect(summary.incorrectCornerMeanErrStats.count).toBe(0);
    expect(summary.multiCandidateFrequency).toBe(1);
    expect(summary.conditionalAmbiguityRate).toBe(0);
  });
});
