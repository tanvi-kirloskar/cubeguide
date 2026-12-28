import type { DetectionResult, Point2D, Quad } from '../../src/core/types';
import {
  FixedRoiBaseline,
  type FaceDetector,
  type FixedRoiBaselineOptions,
  type ImageFrame,
} from '../../src/vision/detection';
import { E1_FIXTURE_SPECS, generateE1Fixture } from '../../tests/fixtures/synthetic/generator';
import { generateAllE1NegativeFixtures } from '../../tests/fixtures/synthetic/negatives';
import type { AnnotatedPoint, AnnotationRecord, EvaluationTrack } from './annotation';
import {
  DEFAULT_LOCALIZATION_SUCCESS_THRESHOLD_RATIO,
  evaluateFrame,
  summarizeByTrack,
  type FrameEvaluation,
  type TrackSummary,
} from './metrics';

/**
 * Minimal deterministic E1 evaluation harness (E1.1b.1).
 *
 * Keeps experiment diagnostics strictly separate from production `DetectionResult`
 * and enforces strict Track S / P / R separation via `summarizeByTrack()`.
 */

/** Experiment-only diagnostics kept outside the production `DetectionResult` contract. */
export interface ExperimentDiagnostics {
  readonly stageTimingsMs?: Readonly<Record<string, number>>;
  readonly candidateCount?: number;
  readonly workingScale?: { readonly scaleX: number; readonly scaleY: number };
  readonly rejectionReasons?: readonly string[];
  readonly detectedCenters?: readonly Point2D[];
  readonly debugQuadCandidates?: readonly Quad[];
}

export interface BenchmarkFrameInput {
  readonly annotation: AnnotationRecord;
  readonly frame: ImageFrame;
}

export interface BenchmarkFrameResult {
  readonly evaluation: FrameEvaluation;
  readonly detection: DetectionResult;
  readonly diagnostics: ExperimentDiagnostics | null;
}

export interface BenchmarkReport {
  readonly detectorName: string;
  readonly detectorVersion: string;
  readonly localizationThresholdRatio: number;
  readonly isGuidedReferenceBaseline: boolean;
  readonly frames: readonly BenchmarkFrameResult[];
  readonly byTrack: Readonly<Record<EvaluationTrack, TrackSummary>>;
}

export interface RunBenchmarkOptions {
  readonly localizationThresholdRatio?: number;
  readonly includePartiallyOccluded?: boolean;
  readonly isGuidedReferenceBaseline?: boolean;
  /** Optional experiment-only diagnostics collector (never mutates `DetectionResult`). */
  readonly getDiagnostics?: (
    input: BenchmarkFrameInput,
    detection: DetectionResult,
  ) => ExperimentDiagnostics | null;
}

function toVisibleAnnotatedPoint(point: Point2D, index: number): AnnotatedPoint {
  return { index, visibility: 'visible', point: { x: point.x, y: point.y } };
}

/**
 * Builds the canonical Track S synthetic E1 benchmark set:
 * - All 14 existing positive fixtures (`SYN-E1-001`..`SYN-E1-014`) unmodified.
 * - 3 minimal synthetic negative fixtures (`SYN-E1-NEG-001`..`SYN-E1-NEG-003`).
 */
export function buildSyntheticE1BenchmarkSet(): readonly BenchmarkFrameInput[] {
  const inputs: BenchmarkFrameInput[] = [];

  for (let i = 0; i < E1_FIXTURE_SPECS.length; i += 1) {
    const spec = E1_FIXTURE_SPECS[i]!;
    const generated = generateE1Fixture(spec);
    const c = generated.spec.quad;
    const s = generated.stickerCentersPx;
    const annotation: AnnotationRecord = {
      id: spec.id,
      track: 'S',
      conditionGroup: spec.category,
      imageWidth: spec.width,
      imageHeight: spec.height,
      isCubePresent: true,
      corners: [
        toVisibleAnnotatedPoint(c[0], 0),
        toVisibleAnnotatedPoint(c[1], 1),
        toVisibleAnnotatedPoint(c[2], 2),
        toVisibleAnnotatedPoint(c[3], 3),
      ],
      stickerCenters: [
        toVisibleAnnotatedPoint(s[0], 0),
        toVisibleAnnotatedPoint(s[1], 1),
        toVisibleAnnotatedPoint(s[2], 2),
        toVisibleAnnotatedPoint(s[3], 3),
        toVisibleAnnotatedPoint(s[4], 4),
        toVisibleAnnotatedPoint(s[5], 5),
        toVisibleAnnotatedPoint(s[6], 6),
        toVisibleAnnotatedPoint(s[7], 7),
        toVisibleAnnotatedPoint(s[8], 8),
      ],
      notes: 'Synthetic positive fixture (generated unmodified).',
    };
    inputs.push({ annotation, frame: generated.frame });
  }

  for (const neg of generateAllE1NegativeFixtures()) {
    const annotation: AnnotationRecord = {
      id: neg.spec.id,
      track: 'S',
      conditionGroup: `negative_${neg.spec.kind}`,
      imageWidth: neg.spec.width,
      imageHeight: neg.spec.height,
      isCubePresent: false,
      corners: null,
      stickerCenters: null,
      notes: `Synthetic negative fixture: ${neg.spec.purpose}`,
    };
    inputs.push({ annotation, frame: neg.frame });
  }

  return inputs;
}

/**
 * Experiment-only adapter wrapping the production non-claiming `FixedRoiBaseline`.
 *
 * Intentionally lives inside `experiments/e1-detection/` (NEVER exported from
 * `src/vision/detection/index.ts`) so production callers can never accidentally
 * treat a predetermined ROI as a confirmed cube detection.
 *
 * Promotes valid `'low_confidence'` guide boxes to `status: 'detected'` with
 * `confidence: 0` solely so `evaluateFrame()` can measure geometric alignment
 * error on positive fixtures and expose 100% false positives on negative frames.
 */
export function createAssumedRoiBenchmarkAdapter(
  options?: FixedRoiBaselineOptions,
): FaceDetector {
  const base = new FixedRoiBaseline(options);
  return {
    name: 'fixed-roi-baseline (experiment-only assumed-roi adapter)',
    version: base.version,
    detect(frame: ImageFrame): DetectionResult {
      const res = base.detect(frame);
      if (res.status === 'low_confidence' && res.quad !== null) {
        return {
          ...res,
          status: 'detected',
          confidence: 0,
          message:
            'Experiment-only assumed aligned ROI for geometric benchmark — zero cube-presence detection performed.',
        };
      }
      return res;
    },
  };
}

/** Runs a `FaceDetector` deterministically across `inputs` and summarizes per track. */
export function runDetectorBenchmark(
  inputs: readonly BenchmarkFrameInput[],
  detector: FaceDetector,
  options?: RunBenchmarkOptions,
): BenchmarkReport {
  const localizationThresholdRatio =
    options?.localizationThresholdRatio ?? DEFAULT_LOCALIZATION_SUCCESS_THRESHOLD_RATIO;
  const includePartiallyOccluded = options?.includePartiallyOccluded ?? true;
  const isGuidedReferenceBaseline = options?.isGuidedReferenceBaseline ?? false;

  const frames: BenchmarkFrameResult[] = [];
  const evaluations: FrameEvaluation[] = [];

  for (const input of inputs) {
    // Always record consistent harness-measured wall-clock latency across detectors.
    const startMs = performance.now();
    const rawDetection = detector.detect(input.frame);
    const measuredLatencyMs = performance.now() - startMs;
    const detection: DetectionResult = {
      ...rawDetection,
      latencyMs: measuredLatencyMs,
    };

    const evaluation = evaluateFrame(input.annotation, detection, {
      localizationThresholdRatio,
      includePartiallyOccluded,
    });
    const baseDiagnostics = options?.getDiagnostics
      ? options.getDiagnostics(input, detection)
      : null;
    const diagnostics: ExperimentDiagnostics | null =
      rawDetection.latencyMs !== undefined
        ? {
            ...(baseDiagnostics ?? {}),
            stageTimingsMs: {
              ...(baseDiagnostics?.stageTimingsMs ?? {}),
              detectorInternalMs: rawDetection.latencyMs,
            },
          }
        : baseDiagnostics;

    evaluations.push(evaluation);
    frames.push({ evaluation, detection, diagnostics });
  }

  return {
    detectorName: detector.name,
    detectorVersion: detector.version,
    localizationThresholdRatio,
    isGuidedReferenceBaseline,
    frames,
    byTrack: summarizeByTrack(evaluations),
  };
}

function fmtRate(rate: number | null): string {
  return rate === null ? 'n/a (0 eligible)' : `${(rate * 100).toFixed(1)}%`;
}

function fmtPct(ratio: number | null): string {
  return ratio === null ? 'n/a' : `${(ratio * 100).toFixed(2)}%`;
}

function fmtMs(ms: number | null): string {
  return ms === null ? 'n/a' : `${ms.toFixed(3)} ms`;
}

/** Formats a single track's summary cleanly with explicit baseline disclaimers. */
export function formatTrackSummary(
  summary: TrackSummary,
  label: string,
  options?: { readonly isGuidedReferenceBaseline?: boolean },
): string {
  const lines: string[] = [
    `[${label}] Track ${summary.track} — ${summary.totalFrames} total frames (${summary.positiveFrames} positive, ${summary.negativeFrames} negative)`,
    `  Positive eligible: ${summary.positiveEligibleFrames} (unscorable occluded: ${summary.positiveUnscorableOccludedCount}, invalid GT: ${summary.positiveUnscorableInvalidGtCount})`,
    `  Positive recall:          ${summary.positiveRecalledCount}/${summary.positiveEligibleFrames} (${fmtRate(summary.positiveRecallRate)})`,
    `  Positive mislocalised:    ${summary.positiveMislocalizedCount}/${summary.positiveEligibleFrames} (${fmtRate(summary.positiveMislocalizationRate)})`,
    `  Positive missed/failed:   ${summary.positiveMissedOrFailedCount}/${summary.positiveEligibleFrames} (${fmtRate(summary.positiveMissedOrFailedRate)})`,
    `  Negative false positives: ${summary.negativeFalsePositiveCount}/${summary.negativeFrames} (${fmtRate(summary.negativeFalsePositiveRate)})`,
    `  Corner mean error:        mean=${fmtPct(summary.cornerMeanErrorStats.mean)}, median=${fmtPct(summary.cornerMeanErrorStats.median)}, p95=${fmtPct(summary.cornerMeanErrorStats.p95)}, max=${fmtPct(summary.cornerMeanErrorStats.max)}`,
    `  Corner max error < 10%:   ${summary.framesUnderTenPctCornerError}/${summary.cornerMaxErrorStats.count}`,
    `  Centre mean error:        mean=${fmtPct(summary.stickerCenterMeanErrorStats.mean)}, median=${fmtPct(summary.stickerCenterMeanErrorStats.median)}, max=${fmtPct(summary.stickerCenterMeanErrorStats.max)}`,
    `  Latency (ref 16-33 ms):   median=${fmtMs(summary.latencyMsStats.median)}, p95=${fmtMs(summary.latencyMsStats.p95)}, max=${fmtMs(summary.latencyMsStats.max)}`,
  ];

  if (options?.isGuidedReferenceBaseline) {
    lines.push(
      '  NOTE: Guided Fixed-ROI is a geometric reference baseline ONLY — it performs zero cube-presence detection and provides NO negative-image rejection.',
    );
  }
  return lines.join('\n');
}
