import { describe, expect, it } from 'vitest';
import type { Quad } from '../../src/core/types';
import { runProvisionalEdgeBaseline } from '../../experiments/e1-detection/candidates/edge-baseline';
import {
  computeConvexHull,
  deduplicateOuterQuadCandidates,
  evaluateOuterQuadProposal,
  measureQuadGridSupport,
  runCandidateA1,
  runCandidateA2,
} from '../../experiments/e1-detection/candidates/outer-quad/candidate-a';
import { E1_FIXTURE_SPECS, generateE1Fixture } from '../fixtures/synthetic/generator';
import { E1_NEGATIVE_FIXTURE_SPECS, generateE1NegativeFixture } from '../fixtures/synthetic/negatives';

describe('Candidate A (A1 contour & A2 straight-line assembly)', () => {
  it('detects the front-facing synthetic cube independently via both A1 and A2 and rejects plain/rect/blind negatives', () => {
    const frontSpec = E1_FIXTURE_SPECS.find((s) => s.id === 'SYN-E1-001')!;
    const front = generateE1Fixture(frontSpec);
    const { edgeMap } = runProvisionalEdgeBaseline(front.frame);

    const a1 = runCandidateA1(edgeMap);
    const a2 = runCandidateA2(edgeMap);

    expect(a1.acceptedCandidates.length).toBeGreaterThanOrEqual(1);
    expect(a1.acceptedCandidates[0]!.source).toBe('contour_quad');
    expect(a2.acceptedCandidates.length).toBeGreaterThanOrEqual(1);
    expect(a2.acceptedCandidates[0]!.source).toBe('segment_assembly');

    // Empty / plain background yields zero accepted candidates for both.
    const plain = generateE1NegativeFixture(E1_NEGATIVE_FIXTURE_SPECS[0]!);
    const plainEdges = runProvisionalEdgeBaseline(plain.frame).edgeMap;
    expect(runCandidateA1(plainEdges).acceptedCandidates).toEqual([]);
    expect(runCandidateA2(plainEdges).acceptedCandidates).toEqual([]);

    // Plain rectangle (NEG-002) must be rejected due to lack of internal 3x3 structure.
    const rect = generateE1NegativeFixture(E1_NEGATIVE_FIXTURE_SPECS[1]!);
    const rectEdges = runProvisionalEdgeBaseline(rect.frame).edgeMap;
    expect(runCandidateA1(rectEdges).acceptedCandidates).toEqual([]);
    expect(runCandidateA2(rectEdges).acceptedCandidates).toEqual([]);

    // Blind clutter (NEG-003) must be rejected due to poor interior contrast.
    const blinds = generateE1NegativeFixture(E1_NEGATIVE_FIXTURE_SPECS[2]!);
    const blindsEdges = runProvisionalEdgeBaseline(blinds.frame).edgeMap;
    expect(runCandidateA1(blindsEdges).acceptedCandidates).toEqual([]);
    expect(runCandidateA2(blindsEdges).acceptedCandidates).toEqual([]);
  });

  it('handles broken/partially occluded boundaries without crashing or producing invalid quads', () => {
    const occSpec = E1_FIXTURE_SPECS.find((s) => s.id === 'SYN-E1-008')!;
    const occ = generateE1Fixture(occSpec);
    const { edgeMap } = runProvisionalEdgeBaseline(occ.frame);

    const a1 = runCandidateA1(edgeMap);
    const a2 = runCandidateA2(edgeMap);

    for (const run of [a1, a2]) {
      expect(run.naturalWidth).toBe(occ.frame.width);
      expect(run.naturalHeight).toBe(occ.frame.height);
      for (const cand of run.acceptedCandidates) {
        expect(cand.rejectionReasons).toEqual([]);
        expect(cand.quad.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))).toBe(true);
      }
    }
  });

  it('rejects degenerate, self-intersecting, and implausible quadrilaterals in scoring', () => {
    const front = generateE1Fixture(E1_FIXTURE_SPECS[0]!);
    const { edgeMap } = runProvisionalEdgeBaseline(front.frame);

    const bowtie: Quad = [
      { x: 100, y: 60 },
      { x: 220, y: 180 },
      { x: 220, y: 60 },
      { x: 100, y: 180 },
    ];
    const rBowtie = evaluateOuterQuadProposal('bad-bowtie', 'contour_quad', bowtie, edgeMap);
    expect(rBowtie.rejectionReasons.length).toBeGreaterThan(0);
    expect(rBowtie.score.total).toBe(0);

    const collapsed: Quad = [
      { x: 100, y: 100 },
      { x: 150, y: 100 },
      { x: 200, y: 100 },
      { x: 250, y: 100 },
    ];
    const rCollapsed = evaluateOuterQuadProposal('bad-line', 'segment_assembly', collapsed, edgeMap);
    expect(rCollapsed.rejectionReasons.length).toBeGreaterThan(0);

    const nonFinite: Quad = [
      { x: Number.NaN, y: 0 },
      { x: 100, y: 0 },
      { x: 100, y: 100 },
      { x: 0, y: 100 },
    ];
    expect(
      evaluateOuterQuadProposal('bad-nan', 'contour_quad', nonFinite, edgeMap).rejectionReasons,
    ).toContain('non_finite_coordinates');
  });

  it('preserves coordinate conversion consistency between workingQuad and natural quad', () => {
    const front = generateE1Fixture(E1_FIXTURE_SPECS[0]!);
    const base = runProvisionalEdgeBaseline(front.frame).edgeMap;
    // Construct a synthetic 2x natural-dimension metadata envelope to verify exact scaling.
    const scaledEdgeMap = {
      ...base,
      width: base.workingWidth * 2,
      height: base.workingHeight * 2,
      scaleX: 0.5,
      scaleY: 0.5,
    };

    const run = runCandidateA1(scaledEdgeMap);
    expect(run.acceptedCandidates.length).toBeGreaterThanOrEqual(1);
    const top = run.acceptedCandidates[0]!;
    for (let i = 0; i < 4; i += 1) {
      expect(top.quad[i]!.x).toBeCloseTo(top.workingQuad[i]!.x * 2, 8);
      expect(top.quad[i]!.y).toBeCloseTo(top.workingQuad[i]!.y * 2, 8);
    }
  });

  it('produces deterministic ordering, deduplicates near-identical proposals, and supports configurable centre-cap radius', () => {
    const front = generateE1Fixture(E1_FIXTURE_SPECS[0]!);
    const { edgeMap } = runProvisionalEdgeBaseline(front.frame);

    const run1 = runCandidateA1(edgeMap);
    const run2 = runCandidateA1(edgeMap);
    expect(run1.acceptedCandidates.map((c) => c.id)).toEqual(
      run2.acceptedCandidates.map((c) => c.id),
    );
    expect(run1.acceptedCandidates.map((c) => c.score.total)).toEqual(
      run2.acceptedCandidates.map((c) => c.score.total),
    );

    const a2Run1 = runCandidateA2(edgeMap);
    const a2Run2 = runCandidateA2(edgeMap);
    expect(a2Run1.acceptedCandidates.map((c) => c.id)).toEqual(
      a2Run2.acceptedCandidates.map((c) => c.id),
    );

    // Duplicate proposals within 15% cell width collapse to the higher-scoring one.
    const q1: Quad = [
      { x: 100, y: 60 },
      { x: 220, y: 60 },
      { x: 220, y: 180 },
      { x: 100, y: 180 },
    ];
    const q2: Quad = [
      { x: 101, y: 61 },
      { x: 221, y: 59 },
      { x: 219, y: 181 },
      { x: 99, y: 179 },
    ];
    const cLow = evaluateOuterQuadProposal('dup-low', 'contour_quad', q2, edgeMap);
    const cHigh = evaluateOuterQuadProposal('dup-high', 'contour_quad', q1, edgeMap);
    const deduped = deduplicateOuterQuadCandidates([
      { ...cLow, score: { total: 0.7, components: cLow.score.components } },
      { ...cHigh, score: { total: 0.8, components: cHigh.score.components } },
    ]);
    expect(deduped.length).toBe(1);
    expect(deduped[0]!.id).toBe('dup-high');

    // Verify configurable centreCapSafeRadius executes cleanly with radius 0 (skip centre patch) and positive value.
    const gtQuad = front.spec.quad;
    const supSkip = measureQuadGridSupport(edgeMap, gtQuad, { centreCapSafeRadius: 0 });
    const supInner = measureQuadGridSupport(edgeMap, gtQuad, { centreCapSafeRadius: 0.04 });
    expect(supSkip.tileInteriorSupport).toBeGreaterThanOrEqual(0);
    expect(supInner.tileInteriorSupport).toBeGreaterThanOrEqual(0);

    // Convex hull returns deterministic CCW/CW outer vertices.
    const hull = computeConvexHull([
      { x: 0, y: 0 },
      { x: 10, y: 0 },
      { x: 5, y: 5 },
      { x: 10, y: 10 },
      { x: 0, y: 10 },
    ]);
    expect(hull.length).toBe(4);
  });
});
