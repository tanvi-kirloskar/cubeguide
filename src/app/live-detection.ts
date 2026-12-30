import type { DetectionResult, Point2D, Quad } from '../core/types';
import type { ImageFrame } from '../vision/detection';
import { computeContainedRect, type ImageSize, type Rect } from './annotation-state';

/**
 * Computes the rendered content rectangle of an `object-fit: contain` `<video>`
 * inside its viewport bounds.
 */
export function computeVideoDisplayRect(
  viewportSize: ImageSize,
  videoSize: ImageSize,
): Rect | null {
  return computeContainedRect(
    viewportSize.width,
    viewportSize.height,
    videoSize.width,
    videoSize.height,
  );
}

/**
 * Maps a detected `Quad` from source-frame pixel coordinates into displayed
 * overlay coordinates (CSS pixels matching the `<video>` viewport).
 */
export function mapFrameQuadToOverlayQuad(
  quad: Quad,
  frameSize: ImageSize,
  videoDisplayRect: Rect,
): Quad | null {
  if (
    frameSize.width <= 0 ||
    frameSize.height <= 0 ||
    videoDisplayRect.width <= 0 ||
    videoDisplayRect.height <= 0
  ) {
    return null;
  }

  const mapPoint = (point: Point2D): Point2D => ({
    x: videoDisplayRect.x + (point.x / frameSize.width) * videoDisplayRect.width,
    y: videoDisplayRect.y + (point.y / frameSize.height) * videoDisplayRect.height,
  });

  return [mapPoint(quad[0]), mapPoint(quad[1]), mapPoint(quad[2]), mapPoint(quad[3])];
}

export interface LiveDetectionControllerOptions {
  /** Minimum elapsed ms between frame dispatches (default: 150ms). */
  readonly minIntervalMs?: number;
  /** Reads the latest camera frame (return `null` if video isn't ready). */
  readonly readFrame: (timestampMs: number) => ImageFrame | null;
  /** Executes detection for one frame (may be sync or async). */
  readonly detect: (frame: ImageFrame) => DetectionResult | Promise<DetectionResult>;
  /** Receives each non-stale detection result paired with its source frame size. */
  readonly onResult: (result: DetectionResult, frameSize: ImageSize | null) => void;
  readonly now?: () => number;
  readonly requestFrame?: (callback: (timestampMs: number) => void) => number;
  readonly cancelFrame?: (handle: number) => void;
}

/**
 * Controlled-rate live camera frame processing loop.
 * - Allows at most one frame in flight at any time (never queues backlogged frames).
 * - Throttles processing to `minIntervalMs`.
 * - Cancels scheduled animation callbacks and discards stale async results on `stop()`.
 * - Reports read/detect failures as `'error'` results instead of unhandled rejections.
 */
export class LiveDetectionController {
  private readonly minIntervalMs: number;
  private readonly readFrame: (timestampMs: number) => ImageFrame | null;
  private readonly detect: (frame: ImageFrame) => DetectionResult | Promise<DetectionResult>;
  private readonly onResult: (result: DetectionResult, frameSize: ImageSize | null) => void;
  private readonly now: () => number;
  private readonly requestFrame: (callback: (timestampMs: number) => void) => number;
  private readonly cancelFrame: (handle: number) => void;

  private running = false;
  private inFlight = false;
  private runId = 0;
  private rafHandle: number | null = null;
  private lastDispatchMs = -Infinity;

  constructor(options: LiveDetectionControllerOptions) {
    this.minIntervalMs = options.minIntervalMs ?? 150;
    this.readFrame = options.readFrame;
    this.detect = options.detect;
    this.onResult = options.onResult;
    this.now = options.now ?? (() => performance.now());
    this.requestFrame = options.requestFrame ?? ((cb) => window.requestAnimationFrame(cb));
    this.cancelFrame = options.cancelFrame ?? ((handle) => window.cancelAnimationFrame(handle));
  }

  get isRunning(): boolean {
    return this.running;
  }

  get isProcessing(): boolean {
    return this.inFlight;
  }

  start(): void {
    if (this.running) return;
    this.running = true;
    this.inFlight = false;
    this.runId += 1;
    this.lastDispatchMs = -Infinity;
    this.scheduleNext(this.runId);
  }

  stop(): void {
    if (!this.running && this.rafHandle === null) return;
    this.running = false;
    this.runId += 1;
    this.inFlight = false;
    if (this.rafHandle !== null) {
      const handle = this.rafHandle;
      this.rafHandle = null;
      this.cancelFrame(handle);
    }
  }

  private scheduleNext(activeRunId: number): void {
    if (!this.running || this.runId !== activeRunId) return;
    this.rafHandle = this.requestFrame((frameTimeMs) => {
      this.rafHandle = null;
      this.tick(activeRunId, frameTimeMs);
    });
  }

  private tick(activeRunId: number, frameTimeMs: number): void {
    if (!this.running || this.runId !== activeRunId) return;

    const currentTime = Number.isFinite(frameTimeMs) && frameTimeMs >= 0 ? frameTimeMs : this.now();
    if (!this.inFlight && currentTime - this.lastDispatchMs >= this.minIntervalMs) {
      this.dispatchFrame(activeRunId, currentTime);
    }

    this.scheduleNext(activeRunId);
  }

  private dispatchFrame(activeRunId: number, timestampMs: number): void {
    this.lastDispatchMs = timestampMs;
    let frame: ImageFrame | null;
    try {
      frame = this.readFrame(timestampMs);
    } catch (error) {
      if (!this.running || this.runId !== activeRunId) return;
      this.onResult(
        {
          status: 'error',
          timestampMs,
          quad: null,
          confidence: 0,
          message: error instanceof Error ? error.message : 'Could not read camera frame.',
        },
        null,
      );
      return;
    }

    if (!frame) return;
    const frameSize: ImageSize = { width: frame.width, height: frame.height };
    this.inFlight = true;

    let outcome: DetectionResult | Promise<DetectionResult>;
    try {
      outcome = this.detect(frame);
    } catch (error) {
      this.inFlight = false;
      if (!this.running || this.runId !== activeRunId) return;
      this.onResult(
        {
          status: 'error',
          timestampMs,
          quad: null,
          confidence: 0,
          message: error instanceof Error ? error.message : 'Live detection failed.',
        },
        null,
      );
      return;
    }

    if (outcome instanceof Promise) {
      void outcome.then(
        (result) => {
          if (this.runId !== activeRunId || !this.running) return;
          this.inFlight = false;
          this.onResult(result, frameSize);
        },
        (error: unknown) => {
          if (this.runId !== activeRunId || !this.running) return;
          this.inFlight = false;
          this.onResult(
            {
              status: 'error',
              timestampMs,
              quad: null,
              confidence: 0,
              message: error instanceof Error ? error.message : 'Live detection failed.',
            },
            null,
          );
        },
      );
      return;
    }

    this.inFlight = false;
    if (!this.running || this.runId !== activeRunId) return;
    this.onResult(outcome, frameSize);
  }
}
