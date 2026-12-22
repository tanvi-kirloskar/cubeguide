import type { DetectionResult, TrackingResult } from '../../core/types';

/**
 * Interface contract for temporal tracking of a cube-face quad across frames (E1).
 *
 * Planned responsibilities:
 * - Temporal smoothing and outlier rejection across consecutive detections
 * - Explicit tracking-loss and reacquisition state transitions
 * - Continuity metrics under brief hand occlusion or motion blur
 *
 * Implementation is deferred to Phase 0 experiment tasks.
 */
export interface FaceTracker {
  readonly name: string;
  readonly version: string;
  update(detection: DetectionResult): TrackingResult;
  reset(): void;
}
