import { describe, expect, it } from 'vitest';
import type { Quad } from '../../src/core/types';
import {
  applyGaussianBlur,
  applyHysteresisThreshold,
  applyNonMaximumSuppression,
  computeSobelGradients,
  downsampleRgba,
  toGrayscale,
  type ImageFrame,
} from '../../src/vision/detection';
import {
  computeWorkingDimensions,
  naturalPointToWorking,
  naturalQuadToWorking,
  PROVISIONAL_EDGE_CONFIG,
  runProvisionalEdgeBaseline,
  workingPointToNatural,
  workingQuadToNatural,
} from '../../experiments/e1-detection/candidates/edge-baseline';
import { E1_FIXTURE_SPECS, generateE1Fixture } from '../fixtures/synthetic/generator';

function makePatternFrame(width: number, height: number): ImageFrame {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const o = (y * width + x) * 4;
      const checker = ((Math.floor(x / 40) + Math.floor(y / 40)) % 2) * 180;
      data[o] = checker;
      data[o + 1] = (checker + 40) % 256;
      data[o + 2] = (checker + 80) % 256;
      data[o + 3] = 255;
    }
  }
  return { width, height, data, timestampMs: 0, sourceId: `pattern-${width}x${height}` };
}

function typedArraysEqual(
  a: ArrayBufferView,
  b: ArrayBufferView,
): boolean {
  if (a.byteLength !== b.byteLength) return false;
  const ba = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  const bb = new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
  for (let i = 0; i < ba.length; i += 1) {
    if (ba[i] !== bb[i]) return false;
  }
  return true;
}

describe('Frozen provisional edge baseline', () => {
  it('locks the Day 3 provisional configuration as immutable', () => {
    expect(Object.isFrozen(PROVISIONAL_EDGE_CONFIG)).toBe(true);
    expect(PROVISIONAL_EDGE_CONFIG.pipelineId).toBe('g3_sobel_nms_hyst_25_75_c8');
    expect(PROVISIONAL_EDGE_CONFIG.maxWorkingWidth).toBe(640);
    expect(PROVISIONAL_EDGE_CONFIG.maxWorkingHeight).toBe(360);
    expect(PROVISIONAL_EDGE_CONFIG.gaussianKernelSize).toBe(3);
    expect(PROVISIONAL_EDGE_CONFIG.lowThreshold).toBe(25);
    expect(PROVISIONAL_EDGE_CONFIG.highThreshold).toBe(75);
    expect(PROVISIONAL_EDGE_CONFIG.connectivity).toBe(8);
  });

  it('never upscales smaller images and preserves aspect ratio when downsampling', () => {
    expect(computeWorkingDimensions(320, 240)).toEqual({ workingWidth: 320, workingHeight: 240 });
    expect(computeWorkingDimensions(640, 360)).toEqual({ workingWidth: 640, workingHeight: 360 });
    expect(computeWorkingDimensions(1280, 720)).toEqual({ workingWidth: 640, workingHeight: 360 });
    // Non-16:9 square image scales uniformly by 360/1000 = 0.36.
    expect(computeWorkingDimensions(1000, 1000)).toEqual({ workingWidth: 360, workingHeight: 360 });
    // Wide image limited by width (640/1920 = 1/3).
    expect(computeWorkingDimensions(1920, 800)).toEqual({ workingWidth: 640, workingHeight: 267 });
    // Invalid dimensions throw.
    expect(() => computeWorkingDimensions(0, 100)).toThrow();
    expect(() => computeWorkingDimensions(100, -5)).toThrow();
  });

  it('reproduces the direct Day 3 primitive pipeline byte-for-byte on synthetic and 1280x720 inputs', () => {
    const syn = generateE1Fixture(E1_FIXTURE_SPECS[0]!).frame;
    const large = makePatternFrame(1280, 720);

    for (const frame of [syn, large]) {
      const { workingWidth, workingHeight } = computeWorkingDimensions(frame.width, frame.height);
      const down = downsampleRgba(frame, workingWidth, workingHeight);
      const gray = toGrayscale(down.frame);
      const blurred = applyGaussianBlur(gray, 3);
      const sobel = computeSobelGradients(blurred);
      const nms = applyNonMaximumSuppression(sobel);
      const hyst = applyHysteresisThreshold(nms, {
        lowThreshold: 25,
        highThreshold: 75,
        connectivity: 8,
      });

      const out = runProvisionalEdgeBaseline(frame);
      const e = out.edgeMap;

      expect(e.width).toBe(frame.width);
      expect(e.height).toBe(frame.height);
      expect(e.workingWidth).toBe(down.frame.width);
      expect(e.workingHeight).toBe(down.frame.height);
      expect(e.scaleX).toBe(down.scaleX);
      expect(e.scaleY).toBe(down.scaleY);
      expect(e.strongCount).toBe(hyst.strongCount);
      expect(e.weakCount).toBe(hyst.weakCount);
      expect(e.retainedWeakCount).toBe(hyst.retainedWeakCount);
      expect(e.retainedCount).toBe(hyst.retainedCount);
      expect(typedArraysEqual(e.edges, hyst.edges)).toBe(true);
      expect(typedArraysEqual(e.directionBins, nms.directionBins)).toBe(true);
      expect(typedArraysEqual(e.magnitude, nms.magnitude)).toBe(true);
      expect(out.stageTimingsMs.totalMs).toBeGreaterThanOrEqual(0);
    }
  });

  it('round-trips working and natural coordinates accurately for uniform and non-uniform scales', () => {
    const out1280 = runProvisionalEdgeBaseline(makePatternFrame(1280, 720));
    const quad: Quad = [
      { x: 480.25, y: 174.5 },
      { x: 858.75, y: 186 },
      { x: 837.5, y: 565.25 },
      { x: 470, y: 542.75 },
    ];
    const workingQuad = naturalQuadToWorking(quad, out1280.edgeMap);
    expect(workingQuad[0].x).toBeCloseTo(240.125, 10);
    expect(workingQuad[0].y).toBeCloseTo(87.25, 10);
    const restoredQuad = workingQuadToNatural(workingQuad, out1280.edgeMap);
    for (let i = 0; i < 4; i += 1) {
      expect(restoredQuad[i]!.x).toBeCloseTo(quad[i]!.x, 10);
      expect(restoredQuad[i]!.y).toBeCloseTo(quad[i]!.y, 10);
    }

    const pt = { x: 100.5, y: 200.25 };
    const nonUniform = runProvisionalEdgeBaseline(makePatternFrame(1920, 800));
    const restoredPt = workingPointToNatural(
      naturalPointToWorking(pt, nonUniform.edgeMap),
      nonUniform.edgeMap,
    );
    expect(restoredPt.x).toBeCloseTo(pt.x, 8);
    expect(restoredPt.y).toBeCloseTo(pt.y, 8);
  });

  it('rejects invalid ImageFrames cleanly', () => {
    expect(() => runProvisionalEdgeBaseline(null as unknown as ImageFrame)).toThrow();
    expect(() =>
      runProvisionalEdgeBaseline({
        width: 0,
        height: 10,
        data: new Uint8ClampedArray(0),
        timestampMs: 0,
      }),
    ).toThrow();
  });
});
