import type { DetectionResult, Quad } from '../../core/types';
import { isFiniteNumber } from '../../core/validation';
import type { FaceDetector, ImageFrame } from './index';
import { validateImageFrame } from './image-ops';

/**
 * Guided Fixed-ROI Geometric Reference Baseline (E1.1b.1).
 *
 * IMPORTANT — NOT AN AUTOMATIC CUBE DETECTOR:
 * - This module performs ZERO image-content analysis and ZERO cube-presence
 *   classification. It always computes the same centred square `Quad` purely
 *   from frame dimensions.
 * - Always returns `status: 'low_confidence'` with `confidence: 0` on valid frames
 *   (or `status: 'error'` on invalid input). It can **never** return
 *   `status: 'detected'`, ensuring callers can never mistake the guide box for
 *   a confirmed cube detection.
 * - Benchmark-only geometry probing (treating the guide box as an assumed aligned
 *   face) lives strictly in `experiments/e1-detection/eval-harness.ts` via
 *   `createAssumedRoiBenchmarkAdapter()`.
 *
 * Known limitations:
 * - Fails on translated, scaled, rotated, tilted, or perspective-skewed faces.
 * - Cannot reject empty frames, hands, walls, or rectangular distractors.
 */

export interface FixedRoiBaselineOptions {
  /** Side length as a fraction of `min(frame.width, frame.height)` in (0, 1). Default: 0.58. */
  readonly roiFraction?: number;
}

export const DEFAULT_FIXED_ROI_FRACTION = 0.58;

/** Computes a strictly clockwise centred square ROI quad [TL, TR, BR, BL]. */
export function computeCenteredRoiQuad(
  width: number,
  height: number,
  roiFraction = DEFAULT_FIXED_ROI_FRACTION,
): Quad {
  if (!Number.isInteger(width) || width <= 0 || !Number.isInteger(height) || height <= 0) {
    throw new Error(`Invalid frame dimensions for ROI: ${width}x${height}.`);
  }
  if (!isFiniteNumber(roiFraction) || roiFraction <= 0 || roiFraction >= 1) {
    throw new Error(
      `roiFraction must be a finite number strictly inside (0, 1), received ${String(roiFraction)}.`,
    );
  }
  const side = Math.min(width, height) * roiFraction;
  const half = side * 0.5;
  const cx = width * 0.5;
  const cy = height * 0.5;
  return [
    { x: cx - half, y: cy - half },
    { x: cx + half, y: cy - half },
    { x: cx + half, y: cy + half },
    { x: cx - half, y: cy + half },
  ];
}

export class FixedRoiBaseline implements FaceDetector {
  readonly name = 'fixed-roi-baseline (non-claiming guide)';
  readonly version = '0.1.0';
  readonly roiFraction: number;

  constructor(options?: FixedRoiBaselineOptions) {
    const roiFraction = options?.roiFraction ?? DEFAULT_FIXED_ROI_FRACTION;
    if (!isFiniteNumber(roiFraction) || roiFraction <= 0 || roiFraction >= 1) {
      throw new Error(
        `roiFraction must be a finite number strictly inside (0, 1), received ${String(roiFraction)}.`,
      );
    }
    this.roiFraction = roiFraction;
  }

  detect(frame: ImageFrame): DetectionResult {
    const startMs = performance.now();
    const validation = validateImageFrame(frame);
    if (!validation.ok) {
      const hasSafeMeta = typeof frame === 'object' && frame !== null;
      const ts =
        hasSafeMeta && Number.isFinite(frame.timestampMs) && frame.timestampMs >= 0
          ? frame.timestampMs
          : 0;
      return {
        status: 'error',
        timestampMs: ts,
        quad: null,
        confidence: 0,
        ...(hasSafeMeta && frame.frameIndex !== undefined ? { frameIndex: frame.frameIndex } : {}),
        ...(hasSafeMeta && frame.sourceId !== undefined ? { sourceId: frame.sourceId } : {}),
        latencyMs: performance.now() - startMs,
        message: `Invalid ImageFrame: ${validation.errors.join(' ')}`,
      };
    }

    const quad = computeCenteredRoiQuad(frame.width, frame.height, this.roiFraction);
    const latencyMs = performance.now() - startMs;

    return {
      status: 'low_confidence',
      timestampMs: frame.timestampMs,
      quad,
      confidence: 0,
      ...(frame.frameIndex !== undefined ? { frameIndex: frame.frameIndex } : {}),
      ...(frame.sourceId !== undefined ? { sourceId: frame.sourceId } : {}),
      latencyMs,
      message:
        'Guided fixed-ROI reference only — performs no cube-presence detection.',
    };
  }
}
