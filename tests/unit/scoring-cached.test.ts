import { describe, expect, it } from 'vitest';
import type { Quad } from '../../src/core/types';
import { computeHomography, projectFacePoint } from '../../src/vision/geometry';
import { runProvisionalEdgeBaseline } from '../../experiments/e1-detection/candidates/edge-baseline';
import {
  deduplicateOuterQuadCandidates,
  evaluateOuterQuadProposal,
  measureQuadGridSupport,
  runCandidateA2,
} from '../../experiments/e1-detection/candidates/outer-quad/candidate-a';
import {
  buildScoringUvPlan,
  deduplicateOuterQuadCandidatesCached,
  evaluateOuterQuadProposalCached,
  measureQuadGridSupportCached,
  projectFacePointWithMatrix,
} from '../../experiments/e1-detection/candidates/outer-quad/scoring-cached';
import { E1_FIXTURE_SPECS, generateE1Fixture } from '../fixtures/synthetic/generator';
import {
  E1_NEGATIVE_FIXTURE_SPECS,
  generateE1NegativeFixture,
} from '../fixtures/synthetic/negatives';

describe('Candidate A homography-cached scoring parity (E1.1b.4 P0)', () => {
  it('projects unit-face coordinates identically to projectFacePoint', () => {
    const quads: readonly Quad[] = [
      [
        { x: 100, y: 60 },
        { x: 220, y: 65 },
        { x: 215, y: 185 },
        { x: 96, y: 180 },
      ],
      [
        { x: 160, y: 40 },
        { x: 260, y: 120 },
        { x: 155, y: 210 },
        { x: 60, y: 125 },
      ],
      [
        { x: 42.25, y: 18.75 },
        { x: 298.5, y: 45.125 },
        { x: 271.3, y: 220.4 },
        { x: 58.9, y: 205.6 },
      ],
    ];
    const uvs = [
      [0, 0],
      [1, 0],
      [1, 1],
      [0, 1],
      [1 / 3, 1 / 6],
      [2 / 3, 5 / 6],
      [0.5, 0.5],
      [0.123456, 0.876544],
    ] as const;

    for (const quad of quads) {
      const hom = computeHomography(quad)!;
      for (const [u, v] of uvs) {
        const ref = projectFacePoint(quad, u, v);
        const fast = projectFacePointWithMatrix(hom.forward, u, v);
        expect(fast.x).toBe(ref.x);
        expect(fast.y).toBe(ref.y);
      }
    }
  });

  it('matches frozen evaluateOuterQuadProposal, ordering, and deduplication identically across all 14 Track S fixtures and 3 negatives', () => {
    const allFrames = [
      ...E1_FIXTURE_SPECS.map((s) => generateE1Fixture(s)),
      ...E1_NEGATIVE_FIXTURE_SPECS.map((s) => generateE1NegativeFixture(s)),
    ];

    for (const fx of allFrames) {
      const { edgeMap } = runProvisionalEdgeBaseline(fx.frame);
      const a2 = runCandidateA2(edgeMap);
      const allProposals = [...a2.acceptedCandidates, ...a2.rejectedCandidates];

      // Also include GT quad for positive fixtures to verify exact parity on ground-truth shapes.
      const extraQuads: { id: string; source: 'contour_quad' | 'segment_assembly'; quad: Quad }[] =
        allProposals.map((p) => ({ id: p.id, source: p.source, quad: p.workingQuad }));
      if ('quad' in fx.spec) {
        extraQuads.push({ id: `gt_${fx.spec.id}`, source: 'segment_assembly', quad: fx.spec.quad });
      }

      const frozenResults = extraQuads.map((p) =>
        evaluateOuterQuadProposal(p.id, p.source, p.quad, edgeMap),
      );
      const cachedResults = extraQuads.map((p) =>
        evaluateOuterQuadProposalCached(p.id, p.source, p.quad, edgeMap),
      );

      expect(cachedResults).toEqual(frozenResults);

      const frozenAcc = deduplicateOuterQuadCandidates(
        frozenResults.filter((c) => c.rejectionReasons.length === 0),
      );
      const cachedAcc = deduplicateOuterQuadCandidatesCached(
        cachedResults.filter((c) => c.rejectionReasons.length === 0),
      );
      const frozenRej = deduplicateOuterQuadCandidates(
        frozenResults.filter((c) => c.rejectionReasons.length > 0),
      );
      const cachedRej = deduplicateOuterQuadCandidatesCached(
        cachedResults.filter((c) => c.rejectionReasons.length > 0),
      );

      expect(cachedAcc.map((c) => c.id)).toEqual(frozenAcc.map((c) => c.id));
      expect(cachedAcc.map((c) => c.score.total)).toEqual(frozenAcc.map((c) => c.score.total));
      expect(cachedRej.map((c) => c.id)).toEqual(frozenRej.map((c) => c.id));
      expect(cachedRej.map((c) => c.score.total)).toEqual(frozenRej.map((c) => c.score.total));
    }
  });

  it('matches frozen behaviour on custom scoring options including centreCapSafeRadius = 0 and non-default sampling densities', () => {
    const front = generateE1Fixture(E1_FIXTURE_SPECS[0]!);
    const { edgeMap } = runProvisionalEdgeBaseline(front.frame);
    const gt = front.spec.quad;

    const optionSets = [
      { edgeTolerancePx: 1, centreCapSafeRadius: 0 },
      { edgeTolerancePx: 3, outerSamplesPerSide: 16, gridLineSamples: 18, patchSamplesPerAxis: 2 },
      {
        outerSamplesPerSide: 32,
        gridLineSamples: 30,
        intersectionSkipHalfWidth: 0.05,
        outerTileCoreRadius: 0.08,
        centreCapSafeRadius: 0.03,
        patchSamplesPerAxis: 4,
      },
      { patchSamplesPerAxis: 1, centreCapSafeRadius: 0.05 },
    ] as const;

    for (const opts of optionSets) {
      const refSupport = measureQuadGridSupport(edgeMap, gt, opts);
      const cachedSupport = measureQuadGridSupportCached(edgeMap, gt, opts);
      expect(cachedSupport).toEqual(refSupport);

      const refEval = evaluateOuterQuadProposal('opt', 'segment_assembly', gt, edgeMap, opts);
      const cachedEval = evaluateOuterQuadProposalCached(
        'opt',
        'segment_assembly',
        gt,
        edgeMap,
        opts,
      );
      expect(cachedEval).toEqual(refEval);
    }

    // Explicit prebuilt UV plan produces identical result.
    const plan = buildScoringUvPlan({
      outerSamplesPerSide: 16,
      gridLineSamples: 18,
      intersectionSkipHalfWidth: 0.07,
      outerTileCoreRadius: 0.06,
      centreCapSafeRadius: 0.04,
      patchSamplesPerAxis: 3,
    });
    const opts = { outerSamplesPerSide: 16, gridLineSamples: 18 };
    expect(measureQuadGridSupportCached(edgeMap, gt, opts, plan)).toEqual(
      measureQuadGridSupport(edgeMap, gt, opts),
    );
  });

  it('matches frozen rejection reasons and error handling on invalid, degenerate, out-of-bounds, and non-finite quads', () => {
    const front = generateE1Fixture(E1_FIXTURE_SPECS[0]!);
    const { edgeMap } = runProvisionalEdgeBaseline(front.frame);

    const invalidQuads: { id: string; quad: Quad; requireInBounds?: boolean; requireHomography?: boolean }[] = [
      {
        id: 'bowtie',
        quad: [
          { x: 100, y: 60 },
          { x: 220, y: 180 },
          { x: 220, y: 60 },
          { x: 100, y: 180 },
        ],
      },
      {
        id: 'collinear',
        quad: [
          { x: 100, y: 100 },
          { x: 150, y: 100 },
          { x: 200, y: 100 },
          { x: 250, y: 100 },
        ],
      },
      {
        id: 'nan',
        quad: [
          { x: Number.NaN, y: 0 },
          { x: 100, y: 0 },
          { x: 100, y: 100 },
          { x: 0, y: 100 },
        ],
      },
      {
        id: 'infinity',
        quad: [
          { x: Number.POSITIVE_INFINITY, y: 0 },
          { x: 100, y: 0 },
          { x: 100, y: 100 },
          { x: 0, y: 100 },
        ],
      },
      {
        id: 'out_of_bounds_bowtie',
        quad: [
          { x: -10, y: 60 },
          { x: 220, y: 180 },
          { x: 220, y: 60 },
          { x: 100, y: 180 },
        ],
        requireInBounds: true,
      },
      {
        id: 'out_of_bounds_no_homography_req',
        quad: [
          { x: -10, y: 60 },
          { x: 220, y: 180 },
          { x: 220, y: 60 },
          { x: 100, y: 180 },
        ],
        requireInBounds: true,
        requireHomography: false,
      },
      {
        id: 'tiny_area',
        quad: [
          { x: 50, y: 50 },
          { x: 54, y: 50 },
          { x: 54, y: 54 },
          { x: 50, y: 54 },
        ],
      },
    ];

    for (const tc of invalidQuads) {
      const opts =
        tc.requireInBounds !== undefined || tc.requireHomography !== undefined
          ? {
              quadChecks: {
                ...(tc.requireInBounds !== undefined
                  ? { requireInBounds: tc.requireInBounds }
                  : {}),
                ...(tc.requireHomography !== undefined
                  ? { requireHomography: tc.requireHomography }
                  : {}),
              },
            }
          : undefined;
      expect(evaluateOuterQuadProposalCached(tc.id, 'segment_assembly', tc.quad, edgeMap, opts)).toEqual(
        evaluateOuterQuadProposal(tc.id, 'segment_assembly', tc.quad, edgeMap, opts),
      );
    }

    // Direct measure call throws identically on degenerate quad.
    const collapsed: Quad = [
      { x: 10, y: 10 },
      { x: 20, y: 10 },
      { x: 30, y: 10 },
      { x: 40, y: 10 },
    ];
    expect(() => measureQuadGridSupportCached(edgeMap, collapsed)).toThrow(
      'Cannot project face point: quad is degenerate or non-convex.',
    );

    // Vanishing homogeneous divisor throws identically.
    const unitMat = [
      [1, 0, 0],
      [0, 1, 0],
      [1, 0, -1],
    ] as const;
    expect(() => projectFacePointWithMatrix(unitMat, 1, 0)).toThrow(
      'Cannot project face point: homogeneous divisor is zero.',
    );

    // Non-finite candidates survive deduplication identically to frozen implementation.
    const nanCand = evaluateOuterQuadProposalCached('bad-nan', 'contour_quad', invalidQuads[2]!.quad, edgeMap);
    const nanRef = evaluateOuterQuadProposal('bad-nan', 'contour_quad', invalidQuads[2]!.quad, edgeMap);
    expect(deduplicateOuterQuadCandidatesCached([nanCand])).toEqual(
      deduplicateOuterQuadCandidates([nanRef]),
    );
  });
});
