import { describe, expect, it } from 'vitest';
import type { Quad } from '../../src/core/types';
import {
  downsampleRgba,
  mapPointFromOriginal,
  mapPointToOriginal,
  mapQuadToOriginal,
  toGrayscale,
  validateImageFrame,
  type ImageFrame,
} from '../../src/vision/detection';

function makeSolidFrame(
  width: number,
  height: number,
  rgba: readonly [number, number, number, number],
  timestampMs = 0,
): ImageFrame {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i += 1) {
    const o = i * 4;
    data[o] = rgba[0];
    data[o + 1] = rgba[1];
    data[o + 2] = rgba[2];
    data[o + 3] = rgba[3];
  }
  return { width, height, data, timestampMs };
}

describe('image-ops minimal primitives', () => {
  it('validates ImageFrame dimensions, timestamp, and RGBA buffer length', () => {
    const valid = makeSolidFrame(4, 3, [10, 20, 30, 255], 12.5);
    expect(validateImageFrame(valid).ok).toBe(true);

    expect(validateImageFrame({ ...valid, width: 0 }).ok).toBe(false);
    expect(validateImageFrame({ ...valid, height: 2.5 }).ok).toBe(false);
    expect(validateImageFrame({ ...valid, timestampMs: -1 }).ok).toBe(false);
    expect(validateImageFrame({ ...valid, data: new Uint8ClampedArray(10) }).ok).toBe(false);
    expect(validateImageFrame(null as unknown as ImageFrame).ok).toBe(false);
    expect(validateImageFrame(undefined as unknown as ImageFrame).ok).toBe(false);
  });

  it('converts RGBA to ITU-R BT.601 grayscale accurately', () => {
    const frame: ImageFrame = {
      width: 2,
      height: 1,
      data: new Uint8ClampedArray([
        255, 0, 0, 255, // pure red -> 76
        0, 255, 0, 255, // pure green -> 150
      ]),
      timestampMs: 0,
    };
    const gray = toGrayscale(frame);
    expect(gray.width).toBe(2);
    expect(gray.height).toBe(1);
    expect(Array.from(gray.data)).toEqual([76, 150]);
  });

  it('downsamples RGBA by area averaging, preserves aspect ratio, and never upsamples', () => {
    // 4x2 frame with distinct left/right 2x2 blocks.
    const data = new Uint8ClampedArray(4 * 2 * 4);
    for (let y = 0; y < 2; y += 1) {
      for (let x = 0; x < 4; x += 1) {
        const o = (y * 4 + x) * 4;
        const val = x < 2 ? 0 : 200;
        data[o] = val;
        data[o + 1] = val;
        data[o + 2] = val;
        data[o + 3] = 255;
      }
    }
    const frame: ImageFrame = { width: 4, height: 2, data, timestampMs: 5, sourceId: 'test' };
    const down = downsampleRgba(frame, 2);
    expect(down.frame.width).toBe(2);
    expect(down.frame.height).toBe(1);
    expect(down.scaleX).toBe(0.5);
    expect(down.scaleY).toBe(0.5);
    expect(down.frame.sourceId).toBe('test');
    expect(down.frame.data[0]).toBe(0);
    expect(down.frame.data[4]).toBe(200);

    // Requesting larger target returns the original frame unchanged (no upsampling).
    const same = downsampleRgba(frame, 100, 100);
    expect(same.frame).toBe(frame);
    expect(same.scaleX).toBe(1);
    expect(same.scaleY).toBe(1);
  });

  it('round-trips point and quad coordinate scaling accurately and rejects invalid inputs', () => {
    const scaleX = 640 / 1280;
    const scaleY = 360 / 720;
    const originalQuad: Quad = [
      { x: 480.25, y: 174.5 },
      { x: 858.75, y: 186 },
      { x: 837.5, y: 565.25 },
      { x: 470, y: 542.75 },
    ];
    const workingQuad: Quad = [
      mapPointFromOriginal(originalQuad[0], scaleX, scaleY),
      mapPointFromOriginal(originalQuad[1], scaleX, scaleY),
      mapPointFromOriginal(originalQuad[2], scaleX, scaleY),
      mapPointFromOriginal(originalQuad[3], scaleX, scaleY),
    ];
    const restored = mapQuadToOriginal(workingQuad, scaleX, scaleY);
    for (let i = 0; i < 4; i += 1) {
      expect(restored[i]!.x).toBeCloseTo(originalQuad[i]!.x, 10);
      expect(restored[i]!.y).toBeCloseTo(originalQuad[i]!.y, 10);
    }

    // Non-uniform scaling round-trip including origin.
    const origin = mapPointToOriginal(mapPointFromOriginal({ x: 0, y: 0 }, 0.3, 0.7), 0.3, 0.7);
    expect(origin).toEqual({ x: 0, y: 0 });
    expect(mapPointToOriginal(mapPointFromOriginal({ x: 1279, y: 719 }, 0.37, 0.61), 0.37, 0.61).x).toBeCloseTo(1279, 8);
    expect(mapPointToOriginal(mapPointFromOriginal({ x: 1279, y: 719 }, 0.37, 0.61), 0.37, 0.61).y).toBeCloseTo(719, 8);

    expect(() => mapPointToOriginal({ x: 10, y: 10 }, 0, 1)).toThrow();
    expect(() => mapPointFromOriginal({ x: Number.NaN, y: 10 }, 0.5, 0.5)).toThrow();
  });
});
