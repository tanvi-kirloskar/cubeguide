import { describe, expect, it } from 'vitest';
import { runProvisionalEdgeBaseline } from '../../experiments/e1-detection/candidates/edge-baseline';
import {
  createCandidateABenchmarkAdapter,
  runCandidateA2,
} from '../../experiments/e1-detection/candidates/outer-quad/candidate-a';
import {
  CANDIDATE_A2_CACHED_ID,
  createCandidateA2CachedBenchmarkAdapter,
  runCandidateA2Cached,
} from '../../experiments/e1-detection/candidates/outer-quad/path-a2-cached';
import { E1_FIXTURE_SPECS, generateE1Fixture } from '../fixtures/synthetic/generator';
import {
  E1_NEGATIVE_FIXTURE_SPECS,
  generateE1NegativeFixture,
} from '../fixtures/synthetic/negatives';

describe('Experimental Candidate A2-Cached parity (E1.1b.4 P0)', () => {
  it('returns bit-identical candidate results to frozen A2 across all 14 Track S fixtures and 3 negatives', () => {
    const frames = [
      ...E1_FIXTURE_SPECS.map((s) => generateE1Fixture(s)),
      ...E1_NEGATIVE_FIXTURE_SPECS.map((s) => generateE1NegativeFixture(s)),
    ];

    for (const fx of frames) {
      const { edgeMap } = runProvisionalEdgeBaseline(fx.frame);
      const frozen = runCandidateA2(edgeMap);
      const cached = runCandidateA2Cached(edgeMap);

      expect(cached.candidateType).toBe(frozen.candidateType);
      expect(cached.frameId).toBe(frozen.frameId);
      expect(cached.pipelineId).toBe(frozen.pipelineId);
      expect(cached.naturalWidth).toBe(frozen.naturalWidth);
      expect(cached.naturalHeight).toBe(frozen.naturalHeight);
      expect(cached.workingWidth).toBe(frozen.workingWidth);
      expect(cached.workingHeight).toBe(frozen.workingHeight);
      expect(cached.scaleX).toBe(frozen.scaleX);
      expect(cached.scaleY).toBe(frozen.scaleY);
      expect(cached.topCandidateId).toBe(frozen.topCandidateId);
      expect(cached.ambiguityMargin).toBe(frozen.ambiguityMargin);
      expect(cached.acceptedCandidates).toEqual(frozen.acceptedCandidates);
      expect(cached.rejectedCandidates).toEqual(frozen.rejectedCandidates);
    }
  });

  it('preserves identical candidate results under custom options including centreCapSafeRadius and maxProposals', () => {
    const spec = E1_FIXTURE_SPECS.find((s) => s.id === 'SYN-E1-004') ?? E1_FIXTURE_SPECS[0]!;
    const { edgeMap } = runProvisionalEdgeBaseline(generateE1Fixture(spec).frame);
    const opts = {
      maxLines: 14,
      maxProposals: 40,
      scoring: {
        edgeTolerancePx: 3,
        centreCapSafeRadius: 0,
        outerSamplesPerSide: 16,
      },
    };

    const frozen = runCandidateA2(edgeMap, opts);
    const cached = runCandidateA2Cached(edgeMap, opts);

    expect(cached.topCandidateId).toBe(frozen.topCandidateId);
    expect(cached.ambiguityMargin).toBe(frozen.ambiguityMargin);
    expect(cached.acceptedCandidates).toEqual(frozen.acceptedCandidates);
    expect(cached.rejectedCandidates).toEqual(frozen.rejectedCandidates);
  });

  it('exposes a separately named FaceDetector adapter with identical detection status, quad, and confidence', () => {
    const frozenAdapter = createCandidateABenchmarkAdapter({ variant: 'A2' });
    const cachedAdapter = createCandidateA2CachedBenchmarkAdapter();

    expect(cachedAdapter.name).toContain(CANDIDATE_A2_CACHED_ID);
    expect(cachedAdapter.name).not.toBe(frozenAdapter.name);

    const testIds = ['SYN-E1-001', 'SYN-E1-008'] as const;
    for (const id of testIds) {
      const fx = generateE1Fixture(E1_FIXTURE_SPECS.find((s) => s.id === id)!);
      const rFrozen = frozenAdapter.detect(fx.frame);
      const rCached = cachedAdapter.detect(fx.frame);

      expect(rCached.status).toBe(rFrozen.status);
      expect(rCached.quad).toEqual(rFrozen.quad);
      expect(rCached.confidence).toBe(rFrozen.confidence);
      expect(rCached.sourceId).toBe(rFrozen.sourceId);
      expect(rCached.latencyMs).toBeGreaterThanOrEqual(0);
    }

    for (const negSpec of E1_NEGATIVE_FIXTURE_SPECS) {
      const fx = generateE1NegativeFixture(negSpec);
      const rFrozen = frozenAdapter.detect(fx.frame);
      const rCached = cachedAdapter.detect(fx.frame);
      expect(rCached.status).toBe('not_detected');
      expect(rCached.status).toBe(rFrozen.status);
      expect(rCached.quad).toBeNull();
    }
  });
});
