import { describe, expect, it } from 'vitest';
import {
  computeCenteredRoiQuad,
  FixedRoiBaseline,
  type ImageFrame,
} from '../../src/vision/detection';
import { isClockwiseQuad, isConvexQuad } from '../../src/vision/geometry';

function makeFrame(width: number, height: number): ImageFrame {
  return {
    width,
    height,
    data: new Uint8ClampedArray(width * height * 4),
    timestampMs: 100,
    sourceId: 'test',
  };
}

describe('FixedRoiBaseline guided reference (production boundary)', () => {
  it('never returns status="detected" across blank, textured, or arbitrary valid frames', () => {
    const detector = new FixedRoiBaseline({ roiFraction: 0.5 });
    const blank = makeFrame(1280, 720);
    const textured = makeFrame(320, 240);
    textured.data.fill(255);

    for (const frame of [blank, textured, makeFrame(640, 480)]) {
      const res = detector.detect(frame);
      expect(res.status).toBe('low_confidence');
      expect(res.status).not.toBe('detected');
      expect(res.confidence).toBe(0);
      expect(res.quad).not.toBeNull();
      expect(isConvexQuad(res.quad!)).toBe(true);
      expect(isClockwiseQuad(res.quad!)).toBe(true);
      expect(res.message).toMatch(/no cube-presence detection/i);
    }

    const res1280 = detector.detect(blank);
    expect(res1280.quad).toEqual([
      { x: 460, y: 180 },
      { x: 820, y: 180 },
      { x: 820, y: 540 },
      { x: 460, y: 540 },
    ]);
    expect(typeof res1280.latencyMs).toBe('number');
  });

  it('returns error status on invalid or null frames and throws on invalid roiFraction', () => {
    const detector = new FixedRoiBaseline();
    const badFrame: ImageFrame = {
      width: 10,
      height: 10,
      data: new Uint8ClampedArray(4),
      timestampMs: 0,
    };
    const res = detector.detect(badFrame);
    expect(res.status).toBe('error');
    expect(res.quad).toBeNull();

    const nullRes = detector.detect(null as unknown as ImageFrame);
    expect(nullRes.status).toBe('error');
    expect(nullRes.quad).toBeNull();

    expect(() => new FixedRoiBaseline({ roiFraction: 0 })).toThrow();
    expect(() => new FixedRoiBaseline({ roiFraction: 1 })).toThrow();
    expect(() => computeCenteredRoiQuad(0, 100, 0.5)).toThrow();
  });
});
