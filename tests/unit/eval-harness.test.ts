import { describe, expect, it } from 'vitest';
import {
  buildSyntheticE1BenchmarkSet,
  createAssumedRoiBenchmarkAdapter,
  formatTrackSummary,
  runDetectorBenchmark,
  type BenchmarkFrameInput,
} from '../../experiments/e1-detection/eval-harness';
import * as detectionBarrel from '../../src/vision/detection';
import { FixedRoiBaseline, type FaceDetector } from '../../src/vision/detection';
import {
  E1_NEGATIVE_FIXTURE_SPECS,
  generateAllE1NegativeFixtures,
  generateE1NegativeFixture,
} from '../fixtures/synthetic/negatives';

describe('synthetic negative E1 fixtures', () => {
  it('generates three deterministic, distinct, valid RGBA no-cube frames', () => {
    const first = generateAllE1NegativeFixtures();
    const second = generateAllE1NegativeFixtures();
    expect(first).toHaveLength(3);
    expect(first.map((f) => f.spec.id)).toEqual([
      'SYN-E1-NEG-001',
      'SYN-E1-NEG-002',
      'SYN-E1-NEG-003',
    ]);
    for (let i = 0; i < first.length; i += 1) {
      expect(first[i]!.spec.synthetic).toBe(true);
      expect(first[i]!.spec.isCubePresent).toBe(false);
      expect(first[i]!.frame.data.length).toBe(320 * 240 * 4);
      expect(Array.from(first[i]!.frame.data)).toEqual(
        Array.from(second[i]!.frame.data),
      );
    }
    // Verify blind_clutter is actually non-uniform and differs from plain_background.
    const plain = generateE1NegativeFixture(E1_NEGATIVE_FIXTURE_SPECS[0]!);
    const clutter = generateE1NegativeFixture(E1_NEGATIVE_FIXTURE_SPECS[2]!);
    expect(clutter.frame.data[0]).not.toBe(plain.frame.data[0]);
  });
});

describe('E1 evaluation harness and baseline exposure', () => {
  it('preserves all 14 positive fixtures plus 3 negative fixtures on Track S', () => {
    const set = buildSyntheticE1BenchmarkSet();
    expect(set).toHaveLength(17);
    expect(set.filter((x) => x.annotation.isCubePresent)).toHaveLength(14);
    expect(set.filter((x) => !x.annotation.isCubePresent)).toHaveLength(3);
    expect(set.every((x) => x.annotation.track === 'S')).toBe(true);
    expect(set[0]!.annotation.id).toBe('SYN-E1-001');
    expect(set[13]!.annotation.id).toBe('SYN-E1-014');
  });

  it('never claims detection from production FixedRoiBaseline and excludes adapter from barrel', () => {
    expect('createAssumedRoiBenchmarkAdapter' in detectionBarrel).toBe(false);
    expect('FixedRoiBaselineMode' in detectionBarrel).toBe(false);

    const set = buildSyntheticE1BenchmarkSet();
    const report = runDetectorBenchmark(set, new FixedRoiBaseline(), {
      isGuidedReferenceBaseline: true,
    });
    const s = report.byTrack.S;
    expect(s.positiveRecalledCount).toBe(0);
    expect(s.positiveMissedOrFailedCount).toBe(14);
    expect(s.negativeFalsePositiveCount).toBe(0);
    expect(s.negativeTrueNegativeCount).toBe(3);
    expect(report.byTrack.R.totalFrames).toBe(0);
  });

  it('exposes misaligned positive limitations and 100% negative FPR via experiment-only adapter', () => {
    const set = buildSyntheticE1BenchmarkSet();
    const report = runDetectorBenchmark(set, createAssumedRoiBenchmarkAdapter(), {
      isGuidedReferenceBaseline: true,
      getDiagnostics: () => ({ candidateCount: 1, rejectionReasons: [] }),
    });
    const s = report.byTrack.S;
    // Aligned frontal fixture SYN-E1-001 should localize accurately.
    const frontal = report.frames.find((f) => f.evaluation.id === 'SYN-E1-001')!;
    expect(frontal.evaluation.outcome).toBe('positive_recalled');
    // Shifted small fixture SYN-E1-011 and +42 deg rotation SYN-E1-005 must expose baseline failure!
    const shifted = report.frames.find((f) => f.evaluation.id === 'SYN-E1-011')!;
    const rotated = report.frames.find((f) => f.evaluation.id === 'SYN-E1-005')!;
    expect(shifted.evaluation.outcome).toBe('positive_mislocalized');
    expect(rotated.evaluation.outcome).toBe('positive_mislocalized');
    // Blind fixed ROI must trigger false positives on ALL 3 negative frames.
    expect(s.negativeFalsePositiveCount).toBe(3);
    expect(s.negativeFalsePositiveRate).toBe(1);
    // Mutual exclusivity invariants hold strictly.
    expect(
      s.positiveRecalledCount + s.positiveMislocalizedCount + s.positiveMissedOrFailedCount,
    ).toBe(s.positiveEligibleFrames);
    // Diagnostics stay separate from DetectionResult and preserve internal detector latency.
    expect(frontal.diagnostics?.candidateCount).toBe(1);
    expect(frontal.diagnostics?.rejectionReasons).toEqual([]);
    expect(typeof frontal.diagnostics?.stageTimingsMs?.detectorInternalMs).toBe('number');
    expect('diagnostics' in frontal.detection).toBe(false);

    const formatted = formatTrackSummary(s, 'Fixed-ROI', {
      isGuidedReferenceBaseline: true,
    });
    expect(formatted).toMatch(/NO negative-image rejection/i);
  });

  it('uses consistent harness-measured wall-clock latency regardless of detector self-reported latencyMs', () => {
    const set = buildSyntheticE1BenchmarkSet();
    const fakeDetector: FaceDetector = {
      name: 'fake-reported-latency',
      version: '0.0.1',
      detect: () => ({
        status: 'not_detected',
        timestampMs: 0,
        quad: null,
        confidence: 0,
        latencyMs: 999,
      }),
    };
    const report = runDetectorBenchmark([set[0]!], fakeDetector);
    expect(report.frames[0]!.detection.latencyMs).toBeLessThan(100);
    expect(report.frames[0]!.evaluation.latencyMs).toBe(report.frames[0]!.detection.latencyMs);
    expect(report.frames[0]!.diagnostics?.stageTimingsMs?.detectorInternalMs).toBe(999);
  });

  it('keeps Track S and Track R summaries strictly separated', () => {
    const set = buildSyntheticE1BenchmarkSet();
    const negS = set[14]!;
    const fakeR: BenchmarkFrameInput = {
      annotation: { ...negS.annotation, id: 'R-FAKE-NEG', track: 'R' },
      frame: negS.frame,
    };
    const report = runDetectorBenchmark([set[0]!, fakeR], createAssumedRoiBenchmarkAdapter());
    expect(report.byTrack.S.totalFrames).toBe(1);
    expect(report.byTrack.S.positiveFrames).toBe(1);
    expect(report.byTrack.R.totalFrames).toBe(1);
    expect(report.byTrack.R.negativeFrames).toBe(1);
    expect(report.byTrack.P.totalFrames).toBe(0);
  });
});
