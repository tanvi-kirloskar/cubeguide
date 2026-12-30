import type { DetectionResult } from '../../../../src/core/types';
import type { FaceDetector, ImageFrame } from '../../../../src/vision/detection';
import { runProvisionalEdgeBaseline } from '../edge-baseline';
import type { CandidateRunResult, EdgeMapInput, LatticeCandidate } from '../types';
import { fitStickerLattices, type LatticeFitOptions } from './lattice-fit';
import { extractTileRegions, type TileRegionOptions } from './tile-regions';

/**
 * Independent public entry point for Candidate B (Sticker-Centre Lattice).
 *
 * Production boundary: lives strictly inside
 * `experiments/e1-detection/candidates/sticker-lattice/`.
 * Never imports Candidate A, `annotation.ts`, or `metrics.ts`.
 */

export * from './homography-fit';
export * from './tile-regions';
export * from './lattice-fit';

export interface CandidateBOptions {
  readonly tileRegions?: TileRegionOptions;
  readonly latticeFit?: LatticeFitOptions;
}

export interface CandidateBRunExtras {
  readonly extractedTileCount: number;
  readonly totalZeroComponents: number;
  readonly borderRejectedCount: number;
  readonly shapeRejectedCount: number;
  readonly rawHypothesisCount: number;
}

export interface CandidateBRunOutput {
  readonly result: CandidateRunResult<LatticeCandidate>;
  readonly extras: CandidateBRunExtras;
}

/** Runs Candidate B (tile-region extraction + perspective 3x3 lattice fitting). */
export function runCandidateBWithExtras(
  edgeMap: EdgeMapInput,
  options?: CandidateBOptions,
): CandidateBRunOutput {
  const tReg0 = performance.now();
  const extracted = extractTileRegions(edgeMap, options?.tileRegions);
  const regionExtractionMs = performance.now() - tReg0;

  const tFit0 = performance.now();
  const fitted = fitStickerLattices(extracted.regions, edgeMap, options?.latticeFit);
  const latticeFitMs = performance.now() - tFit0;

  const topCandidateId = fitted.accepted[0]?.id ?? null;
  const ambiguityMargin =
    fitted.accepted.length >= 2
      ? fitted.accepted[0]!.score.total - fitted.accepted[1]!.score.total
      : null;

  return {
    result: {
      candidateType: 'sticker_lattice',
      frameId: edgeMap.sourceId ?? 'unknown',
      pipelineId: edgeMap.pipelineId,
      naturalWidth: edgeMap.width,
      naturalHeight: edgeMap.height,
      workingWidth: edgeMap.workingWidth,
      workingHeight: edgeMap.workingHeight,
      scaleX: edgeMap.scaleX,
      scaleY: edgeMap.scaleY,
      acceptedCandidates: fitted.accepted,
      rejectedCandidates: fitted.rejected,
      topCandidateId,
      ambiguityMargin,
      stageTimingsMs: {
        regionExtractionMs,
        latticeFitMs,
        totalMs: regionExtractionMs + latticeFitMs,
      },
    },
    extras: {
      extractedTileCount: extracted.regions.length,
      totalZeroComponents: extracted.totalZeroComponents,
      borderRejectedCount: extracted.borderRejectedCount,
      shapeRejectedCount: extracted.shapeRejectedCount,
      rawHypothesisCount: fitted.rawHypothesisCount,
    },
  };
}

export function runCandidateB(
  edgeMap: EdgeMapInput,
  options?: CandidateBOptions,
): CandidateRunResult<LatticeCandidate> {
  return runCandidateBWithExtras(edgeMap, options).result;
}

/** Experiment-only `FaceDetector` adapter for `runDetectorBenchmark`. */
export function createCandidateBBenchmarkAdapter(
  options?: CandidateBOptions & { readonly ambiguityMarginThreshold?: number },
): FaceDetector {
  const ambiguityThreshold = options?.ambiguityMarginThreshold ?? 0.1;
  return {
    name: 'candidate-b-sticker-lattice (experiment-only)',
    version: '0.1.0-exp',
    detect(frame: ImageFrame): DetectionResult {
      const t0 = performance.now();
      const baseline = runProvisionalEdgeBaseline(frame);
      const run = runCandidateB(baseline.edgeMap, options);
      const latencyMs = performance.now() - t0;

      const top =
        run.topCandidateId !== null
          ? run.acceptedCandidates.find((c) => c.id === run.topCandidateId) ?? null
          : null;

      if (top === null || top.inferredQuad === null) {
        return {
          status: 'not_detected',
          timestampMs: frame.timestampMs,
          quad: null,
          confidence: 0,
          latencyMs,
          ...(frame.frameIndex !== undefined ? { frameIndex: frame.frameIndex } : {}),
          ...(frame.sourceId !== undefined ? { sourceId: frame.sourceId } : {}),
          message: 'No accepted Candidate B sticker-centre lattice.',
        };
      }

      const isAmbiguous =
        top.isAmbiguous ||
        (run.acceptedCandidates.length >= 2 &&
          run.ambiguityMargin !== null &&
          run.ambiguityMargin < ambiguityThreshold);

      return {
        status: isAmbiguous ? 'low_confidence' : 'detected',
        timestampMs: frame.timestampMs,
        quad: top.inferredQuad,
        confidence: top.score.total,
        latencyMs,
        ...(frame.frameIndex !== undefined ? { frameIndex: frame.frameIndex } : {}),
        ...(frame.sourceId !== undefined ? { sourceId: frame.sourceId } : {}),
        message: isAmbiguous
          ? `Ambiguous Candidate B lattice (missing slots: ${top.missingSlots.length}).`
          : `Heuristic Candidate B score ${top.score.total.toFixed(3)} (${9 - top.missingSlots.length}/9 tiles observed).`,
      };
    },
  };
}
