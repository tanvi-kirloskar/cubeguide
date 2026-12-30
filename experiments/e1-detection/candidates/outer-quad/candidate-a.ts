import type { DetectionResult } from '../../../../src/core/types';
import type { FaceDetector, ImageFrame } from '../../../../src/vision/detection';
import { runProvisionalEdgeBaseline } from '../edge-baseline';
import type { CandidateRunResult, OuterQuadCandidate } from '../types';
import { runCandidateA1, type CandidateA1Options } from './path-a1-contour';
import { runCandidateA2, type CandidateA2Options } from './path-a2-segments';

/**
 * Independent public entry points for Candidate A (A1 and A2).
 *
 * Production boundary: lives strictly under `experiments/e1-detection/`.
 * Does not modify `src/core/types.ts` or production `DetectionResult` semantics.
 */

export * from './scoring';
export * from './path-a1-contour';
export * from './path-a2-segments';

export interface CandidateARunnerOptions {
  readonly variant: 'A1' | 'A2';
  readonly a1?: CandidateA1Options;
  readonly a2?: CandidateA2Options;
  /** Minimum margin between top-1 and top-2 accepted candidates to avoid `'low_confidence'`. */
  readonly ambiguityMarginThreshold?: number;
}

/**
 * Experiment-only `FaceDetector` adapter translating Candidate A1 or A2's
 * top accepted quad into a `DetectionResult` for use with `runDetectorBenchmark`.
 */
export function createCandidateABenchmarkAdapter(options: CandidateARunnerOptions): FaceDetector {
  const ambiguityThreshold = options.ambiguityMarginThreshold ?? 0.1;
  return {
    name:
      options.variant === 'A1'
        ? 'candidate-a1-contour (experiment-only)'
        : 'candidate-a2-segments (experiment-only)',
    version: '0.1.0-exp',
    detect(frame: ImageFrame): DetectionResult {
      const t0 = performance.now();
      const baseline = runProvisionalEdgeBaseline(frame);
      const run: CandidateRunResult<OuterQuadCandidate> =
        options.variant === 'A1'
          ? runCandidateA1(baseline.edgeMap, options.a1)
          : runCandidateA2(baseline.edgeMap, options.a2);
      const latencyMs = performance.now() - t0;

      const top =
        run.topCandidateId !== null
          ? run.acceptedCandidates.find((c) => c.id === run.topCandidateId) ?? null
          : null;

      if (top === null) {
        return {
          status: 'not_detected',
          timestampMs: frame.timestampMs,
          quad: null,
          confidence: 0,
          latencyMs,
          ...(frame.frameIndex !== undefined ? { frameIndex: frame.frameIndex } : {}),
          ...(frame.sourceId !== undefined ? { sourceId: frame.sourceId } : {}),
          message: `No accepted ${options.variant} outer-quad candidate.`,
        };
      }

      const isAmbiguous =
        run.acceptedCandidates.length >= 2 &&
        run.ambiguityMargin !== null &&
        run.ambiguityMargin < ambiguityThreshold;

      return {
        status: isAmbiguous ? 'low_confidence' : 'detected',
        timestampMs: frame.timestampMs,
        quad: top.quad,
        confidence: top.score.total,
        latencyMs,
        ...(frame.frameIndex !== undefined ? { frameIndex: frame.frameIndex } : {}),
        ...(frame.sourceId !== undefined ? { sourceId: frame.sourceId } : {}),
        message: isAmbiguous
          ? `Ambiguous ${options.variant} candidates (margin ${run.ambiguityMargin?.toFixed(3)}).`
          : `Heuristic ${options.variant} score ${top.score.total.toFixed(3)} (not calibrated probability).`,
      };
    },
  };
}
