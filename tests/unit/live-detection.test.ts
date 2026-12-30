import { describe, expect, it, vi } from 'vitest';
import type { DetectionResult, Quad } from '../../src/core/types';
import type { ImageFrame } from '../../src/vision/detection';
import {
  LiveDetectionController,
  computeVideoDisplayRect,
  mapFrameQuadToOverlayQuad,
} from '../../src/app/live-detection';

function makeFrame(timestampMs: number): ImageFrame {
  return {
    width: 160,
    height: 120,
    data: new Uint8ClampedArray(160 * 120 * 4),
    timestampMs,
  };
}

function makeResult(timestampMs: number, status: DetectionResult['status'] = 'not_detected'): DetectionResult {
  return { status, timestampMs, quad: null, confidence: status === 'detected' ? 0.8 : 0 };
}

describe('live detection overlay coordinate mapping', () => {
  it('maps frame quads accurately across letterboxed landscape desktop viewports', () => {
    // 1280x720 video inside a 900x360 viewport -> contained width = 640, height = 360, x offset = 130.
    const displayRect = computeVideoDisplayRect(
      { width: 900, height: 360 },
      { width: 1280, height: 720 },
    )!;
    expect(displayRect.width).toBeCloseTo(640, 5);
    expect(displayRect.height).toBeCloseTo(360, 5);
    expect(displayRect.x).toBeCloseTo(130, 5);
    expect(displayRect.y).toBeCloseTo(0, 5);

    const frameQuad: Quad = [
      { x: 120, y: 67.5 },
      { x: 360, y: 67.5 },
      { x: 360, y: 202.5 },
      { x: 120, y: 202.5 },
    ];
    const overlay = mapFrameQuadToOverlayQuad(frameQuad, { width: 480, height: 270 }, displayRect)!;
    expect(overlay[0].x).toBeCloseTo(130 + 640 * 0.25, 4);
    expect(overlay[0].y).toBeCloseTo(360 * 0.25, 4);
    expect(overlay[2].x).toBeCloseTo(130 + 640 * 0.75, 4);
    expect(overlay[2].y).toBeCloseTo(360 * 0.75, 4);
  });

  it('maps frame quads accurately for vertically letterboxed mobile viewports', () => {
    // 1280x720 video inside a 320x300 viewport -> contained width = 320, height = 180, y offset = 60.
    const displayRect = computeVideoDisplayRect(
      { width: 320, height: 300 },
      { width: 1280, height: 720 },
    )!;
    expect(displayRect.width).toBeCloseTo(320, 5);
    expect(displayRect.height).toBeCloseTo(180, 5);
    expect(displayRect.x).toBeCloseTo(0, 5);
    expect(displayRect.y).toBeCloseTo(60, 5);

    const quad: Quad = [
      { x: 0, y: 0 },
      { x: 480, y: 0 },
      { x: 480, y: 270 },
      { x: 0, y: 270 },
    ];
    const overlay = mapFrameQuadToOverlayQuad(quad, { width: 480, height: 270 }, displayRect)!;
    expect(overlay[0]).toEqual({ x: 0, y: 60 });
    expect(overlay[2]).toEqual({ x: 320, y: 240 });
  });
});

describe('LiveDetectionController', () => {
  it('throttles frame dispatch, prevents overlapping processing, and cleans up on stop()', async () => {
    const callbacks = new Map<number, (ts: number) => void>();
    let nextId = 1;
    const cancelFrame = vi.fn((handle: number) => {
      callbacks.delete(handle);
    });
    const requestFrame = vi.fn((cb: (ts: number) => void) => {
      const id = nextId++;
      callbacks.set(id, cb);
      return id;
    });

    const flush = (ts: number): void => {
      const pending = [...callbacks.entries()];
      callbacks.clear();
      for (const [, cb] of pending) cb(ts);
    };

    let resolvePending!: (result: DetectionResult) => void;
    const readFrame = vi.fn((ts: number) => makeFrame(ts));
    const detect = vi.fn(
      () =>
        new Promise<DetectionResult>((resolve) => {
          resolvePending = resolve;
        }),
    );
    const onResult = vi.fn();

    const controller = new LiveDetectionController({
      minIntervalMs: 150,
      readFrame,
      detect,
      onResult,
      requestFrame,
      cancelFrame,
    });

    controller.start();
    expect(controller.isRunning).toBe(true);

    // First tick dispatches frame #1.
    flush(100);
    expect(readFrame).toHaveBeenCalledTimes(1);
    expect(detect).toHaveBeenCalledTimes(1);
    expect(controller.isProcessing).toBe(true);

    // Subsequent ticks while frame #1 is still in flight do NOT read or queue another frame.
    flush(300);
    flush(600);
    expect(readFrame).toHaveBeenCalledTimes(1);
    expect(detect).toHaveBeenCalledTimes(1);

    // Resolving frame #1 delivers result and clears in-flight state.
    resolvePending(makeResult(100, 'detected'));
    await Promise.resolve();
    expect(controller.isProcessing).toBe(false);
    expect(onResult).toHaveBeenCalledTimes(1);

    // Tick within minIntervalMs of last dispatch (600 + 50 < 100 + 150? No, 600 >= 250 -> dispatches).
    flush(650);
    expect(readFrame).toHaveBeenCalledTimes(2);
    expect(detect).toHaveBeenCalledTimes(2);

    // Stop cancels pending animation frame and ignores late async completion.
    const lateResolve = resolvePending;
    controller.stop();
    expect(controller.isRunning).toBe(false);
    expect(cancelFrame).toHaveBeenCalledTimes(1);
    expect(callbacks.size).toBe(0);

    lateResolve(makeResult(650, 'detected'));
    await Promise.resolve();
    expect(onResult).toHaveBeenCalledTimes(1);
  });

  it('converts synchronous and asynchronous errors into error DetectionResults', async () => {
    let pendingCb: ((ts: number) => void) | null = null;
    const onResult = vi.fn();
    let call = 0;

    const controller = new LiveDetectionController({
      minIntervalMs: 100,
      readFrame: (ts) => makeFrame(ts),
      detect: () => {
        call += 1;
        if (call === 1) throw new Error('sync boom');
        return Promise.reject(new Error('async boom'));
      },
      onResult,
      requestFrame: (cb) => {
        pendingCb = cb;
        return call + 1;
      },
      cancelFrame: () => {
        pendingCb = null;
      },
    });

    controller.start();
    pendingCb!(100);
    expect(onResult).toHaveBeenCalledTimes(1);
    expect(onResult.mock.calls[0]![0].status).toBe('error');
    expect(onResult.mock.calls[0]![0].message).toBe('sync boom');

    pendingCb!(250);
    await Promise.resolve();
    await Promise.resolve();
    expect(onResult).toHaveBeenCalledTimes(2);
    expect(onResult.mock.calls[1]![0].status).toBe('error');
    expect(onResult.mock.calls[1]![0].message).toBe('async boom');

    controller.stop();
  });
});
