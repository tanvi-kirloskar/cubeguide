/**
 * Core Phase 0 data contracts for CubeGuide.
 *
 * These types define the shared boundary between future vision modules
 * (detection, geometry, colour, tracking) and the experiment harness.
 * They intentionally contain no detection or classification logic.
 */

/** Normalized confidence score constrained to the inclusive range [0, 1]. */
export type NormalizedConfidence = number;

/** Non-negative finite timestamp in milliseconds (e.g., performance.now() or epoch ms). */
export type TimestampMs = number;

/** A 2D coordinate in image pixel space (or normalized space when explicitly noted). */
export interface Point2D {
  readonly x: number;
  readonly y: number;
}

/**
 * Four corner points representing a detected or tracked cube face polygon.
 * Corner ordering convention: [topLeft, topRight, bottomRight, bottomLeft].
 */
export type Quad = readonly [Point2D, Point2D, Point2D, Point2D];

/** Outcome status for a single-frame cube-face detection attempt (E1). */
export type DetectionStatus =
  | 'detected'
  | 'not_detected'
  | 'low_confidence'
  | 'error';

/** Output contract for a single-frame face detector. */
export interface DetectionResult {
  readonly status: DetectionStatus;
  readonly timestampMs: TimestampMs;
  readonly quad: Quad | null;
  readonly confidence: NormalizedConfidence;
  readonly frameIndex?: number;
  readonly latencyMs?: number;
  readonly sourceId?: string;
  readonly message?: string;
}

/** Temporal tracking state across consecutive frames (E1). */
export type TrackingStatus =
  | 'idle'
  | 'tracking'
  | 'reacquiring'
  | 'lost'
  | 'error';

/** Output contract for a multi-frame cube-face tracker. */
export interface TrackingResult {
  readonly status: TrackingStatus;
  readonly timestampMs: TimestampMs;
  readonly quad: Quad | null;
  readonly confidence: NormalizedConfidence;
  readonly trackId?: string;
  readonly consecutiveTrackedFrames?: number;
  readonly consecutiveLostFrames?: number;
  readonly latencyMs?: number;
  readonly message?: string;
}

/**
 * RGB colour sample with each channel in the inclusive range [0, 255].
 * Finite fractional values are permitted because robust statistics such as
 * the median over an even number of pixels may produce .5 values.
 */
export interface RGBColor {
  readonly r: number;
  readonly g: number;
  readonly b: number;
}

/** CIELAB perceptual colour representation used for E2 colour-distance evaluation. */
export interface CIELabColor {
  readonly l: number;
  readonly a: number;
  readonly b: number;
}

/** Canonical sticker colour labels for a standard 3x3 Rubik's Cube. */
export type CubeColorLabel =
  | 'white'
  | 'yellow'
  | 'red'
  | 'orange'
  | 'green'
  | 'blue'
  | 'unknown';

/** Raw colour measurement sampled from a single sticker region (E2). */
export interface ColorSample {
  readonly timestampMs: TimestampMs;
  /** Row-major sticker position on a 3x3 face (0 = top-left, 4 = centre, 8 = bottom-right). */
  readonly stickerIndex: number;
  readonly rgb: RGBColor;
  readonly lab?: CIELabColor;
  readonly sampleAreaPx?: number;
  readonly confidence: NormalizedConfidence;
  readonly sourceRegion?: Quad;
}

/** Outcome status for classifying a single sampled sticker colour (E2). */
export type ClassificationStatus =
  | 'classified'
  | 'low_confidence'
  | 'ambiguous'
  | 'uncalibrated'
  | 'error';

/** Output contract for classifying one sticker colour sample. */
export interface ColorClassificationResult {
  readonly status: ClassificationStatus;
  readonly timestampMs: TimestampMs;
  readonly stickerIndex: number;
  readonly label: CubeColorLabel;
  readonly confidence: NormalizedConfidence;
  readonly calibrated: boolean;
  /** Perceptual distance in CIELAB space (Delta E) to the selected reference, if computed. */
  readonly deltaE?: number;
  readonly sample?: ColorSample;
  readonly message?: string;
}

/** Lifecycle state shown on the Phase 0 experiment dashboard. */
export type ExperimentStatus = 'not_started' | 'in_progress' | 'complete' | 'blocked';

/** Metadata for a Phase 0 feasibility experiment card. */
export interface ExperimentSummary {
  readonly id: 'E1' | 'E2';
  readonly title: string;
  readonly status: ExperimentStatus;
  readonly statusLabel: string;
  readonly summary: string;
  readonly provisionalGate: string;
  readonly plannedInputs: string;
}
