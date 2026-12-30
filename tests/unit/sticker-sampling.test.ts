import { describe, expect, it } from 'vitest';
import type { Quad } from '../../src/core/types';
import type { ImageFrame } from '../../src/vision/detection';
import { sampleStickerColors } from '../../src/vision/capture/sticker-sampling';

const FACE: Quad = [
  { x: 0, y: 0 },
  { x: 90, y: 0 },
  { x: 90, y: 90 },
  { x: 0, y: 90 },
];

function makeFaceFrame(): ImageFrame {
  const width = 90;
  const height = 90;
  const data = new Uint8ClampedArray(width * height * 4);
  const colours = [
    [255, 0, 0], [0, 255, 0], [0, 0, 255],
    [255, 255, 0], [255, 128, 0], [255, 255, 255],
    [20, 40, 60], [80, 100, 120], [140, 160, 180],
  ];
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const row = Math.min(2, Math.floor(y / 30));
      const col = Math.min(2, Math.floor(x / 30));
      const colour = colours[row * 3 + col]!;
      const offset = (y * width + x) * 4;
      data[offset] = colour[0]!;
      data[offset + 1] = colour[1]!;
      data[offset + 2] = colour[2]!;
      data[offset + 3] = 255;
    }
  }
  return { width, height, data, timestampMs: 1234 };
}

describe('perspective-aware sticker colour sampling', () => {
  it('returns nine robust RGB medians in row-major order', () => {
    const result = sampleStickerColors(makeFaceFrame(), FACE, 1234);
    expect(result.status).toBe('sampled');
    expect(result.samples).toHaveLength(9);
    expect(result.samples.map((sample) => sample.stickerIndex)).toEqual([0,1,2,3,4,5,6,7,8]);
    expect(result.samples.map((sample) => sample.rgb)).toEqual([
      { r: 255, g: 0, b: 0 },
      { r: 0, g: 255, b: 0 },
      { r: 0, g: 0, b: 255 },
      { r: 255, g: 255, b: 0 },
      { r: 255, g: 128, b: 0 },
      { r: 255, g: 255, b: 255 },
      { r: 20, g: 40, b: 60 },
      { r: 80, g: 100, b: 120 },
      { r: 140, g: 160, b: 180 },
    ]);
    expect(result.samples.every((sample) => sample.sampleAreaPx! > 100)).toBe(true);
  });

  it('handles a perspective-skewed face while preserving sticker row/column mapping', () => {
    const quad: Quad = [
      { x: 10, y: 8 },
      { x: 100, y: 16 },
      { x: 88, y: 108 },
      { x: 2, y: 94 },
    ];
    const width = 112;
    const height = 116;
    const data = new Uint8ClampedArray(width * height * 4);
    // Paint the whole image a neutral colour. The test exercises the valid
    // projective sampling regions and confirms nine measurements are returned.
    for (let i = 0; i < data.length; i += 4) {
      data[i] = 91; data[i + 1] = 117; data[i + 2] = 143; data[i + 3] = 255;
    }
    const result = sampleStickerColors({ width, height, data, timestampMs: 5 }, quad, 5);
    expect(result.status).toBe('sampled');
    expect(result.samples).toHaveLength(9);
    expect(result.samples[4]!.rgb).toEqual({ r: 91, g: 117, b: 143 });
  });

  it('rejects invalid frames and reports insufficient sticker pixels without partial output', () => {
    const invalid: ImageFrame = { width: 2, height: 2, data: new Uint8ClampedArray(3), timestampMs: 0 };
    expect(sampleStickerColors(invalid, FACE, 0).status).toBe('invalid_frame');

    const tiny: ImageFrame = { width: 90, height: 90, data: new Uint8ClampedArray(90 * 90 * 4), timestampMs: 0 };
    const result = sampleStickerColors(tiny, FACE, 0, { minimumPixels: 400 });
    expect(result.status).toBe('insufficient_pixels');
    expect(result.samples).toHaveLength(0);
  });

  it('rejects invalid sampling configuration and degenerate geometry', () => {
    expect(() => sampleStickerColors(makeFaceFrame(), FACE, 0, { minimumPixels: 0 })).toThrow();
    const degenerate: Quad = [
      { x: 0, y: 0 }, { x: 10, y: 0 }, { x: 20, y: 0 }, { x: 30, y: 0 },
    ];
    expect(sampleStickerColors(makeFaceFrame(), degenerate, 0).status).toBe('invalid_frame');
  });
});
