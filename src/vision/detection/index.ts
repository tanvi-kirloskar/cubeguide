import type { DetectionResult, TimestampMs } from '../../core/types';

/**
 * Frame container passed into classical detection algorithms (E1).
 * Compatible with browser Canvas `ImageData` without coupling core types to DOM globals.
 */
export interface ImageFrame {
  readonly width: number;
  readonly height: number;
  /** RGBA byte buffer of length width * height * 4. */
  readonly data: Uint8ClampedArray;
  readonly timestampMs: TimestampMs;
  readonly frameIndex?: number;
  readonly sourceId?: string;
}

/**
 * Interface contract for single-frame cube-face detectors (E1).
 * Implementation is deferred to subsequent Phase 0 experiment tasks.
 */
export interface FaceDetector {
  readonly name: string;
  readonly version: string;
  detect(frame: ImageFrame): DetectionResult;
}

export * from './image-ops';
export * from './gaussian-blur';
export * from './sobel';
export * from './nms';
export * from './hysteresis';
export * from './fixed-roi-detector';
export * from './cube-face-detector';
