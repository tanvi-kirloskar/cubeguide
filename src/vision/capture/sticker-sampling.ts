import type { ColorSample, Quad, RGBColor } from '../../core/types';
import { deriveStickerRegions } from '../geometry';
import type { ImageFrame } from '../detection';

/** Options for robust per-sticker sampling from an explicitly supplied face quadrilateral. */
export interface StickerSamplingOptions {
  /** Fraction of each ideal 1/3 cell removed from every edge. Default: 0.22. */
  readonly insetRatio?: number;
  /** Minimum number of opaque pixels required for a usable sample. Default: 16. */
  readonly minimumPixels?: number;
}

export interface StickerSamplingResult {
  readonly status: 'sampled' | 'insufficient_pixels' | 'invalid_frame';
  readonly samples: readonly ColorSample[];
  readonly message?: string;
}

function median(values: number[]): number {
  values.sort((a, b) => a - b);
  const middle = Math.floor(values.length / 2);
  const upper = values[middle]!;
  const lower = values[Math.max(0, middle - 1)]!;
  return values.length % 2 === 0 ? (lower + upper) / 2 : upper;
}

function pointInConvexQuad(x: number, y: number, quad: Quad): boolean {
  let positive = false;
  let negative = false;
  for (let i = 0; i < 4; i += 1) {
    const a = quad[i]!;
    const b = quad[(i + 1) % 4]!;
    const cross = (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
    if (cross > 1e-7) positive = true;
    if (cross < -1e-7) negative = true;
    if (positive && negative) return false;
  }
  return true;
}

function sampleRegion(
  frame: ImageFrame,
  region: Quad,
  minimumPixels: number,
): { rgb: RGBColor; count: number } | null {
  const minX = Math.max(0, Math.floor(Math.min(...region.map((p) => p.x))));
  const maxX = Math.min(frame.width - 1, Math.ceil(Math.max(...region.map((p) => p.x))));
  const minY = Math.max(0, Math.floor(Math.min(...region.map((p) => p.y))));
  const maxY = Math.min(frame.height - 1, Math.ceil(Math.max(...region.map((p) => p.y))));
  const red: number[] = [];
  const green: number[] = [];
  const blue: number[] = [];

  for (let y = minY; y <= maxY; y += 1) {
    for (let x = minX; x <= maxX; x += 1) {
      if (!pointInConvexQuad(x + 0.5, y + 0.5, region)) continue;
      const offset = (y * frame.width + x) * 4;
      const alpha = frame.data[offset + 3]!;
      if (alpha < 128) continue;
      red.push(frame.data[offset]!);
      green.push(frame.data[offset + 1]!);
      blue.push(frame.data[offset + 2]!);
    }
  }
  if (red.length < minimumPixels) return null;
  return {
    rgb: { r: median(red), g: median(green), b: median(blue) },
    count: red.length,
  };
}

/**
 * Samples nine sticker interiors in row-major order from a face whose four
 * corners have already been supplied in TL,TR,BR,BL order. This is a geometry
 * and measurement primitive, not an automatic face detector or colour classifier.
 */
export function sampleStickerColors(
  frame: ImageFrame,
  faceQuad: Quad,
  timestampMs: number,
  options: StickerSamplingOptions = {},
): StickerSamplingResult {
  const insetRatio = options.insetRatio ?? 0.22;
  const minimumPixels = options.minimumPixels ?? 16;
  if (
    !Number.isInteger(frame.width) || frame.width <= 0 ||
    !Number.isInteger(frame.height) || frame.height <= 0 ||
    frame.data.length !== frame.width * frame.height * 4 ||
    !Number.isFinite(timestampMs) || timestampMs < 0
  ) {
    return { status: 'invalid_frame', samples: [], message: 'Frame dimensions, RGBA buffer, or timestamp are invalid.' };
  }
  if (!Number.isInteger(minimumPixels) || minimumPixels < 1) {
    throw new Error('minimumPixels must be a positive integer.');
  }

  let regions: readonly Quad[];
  try {
    regions = deriveStickerRegions(faceQuad, insetRatio);
  } catch (error) {
    return {
      status: 'invalid_frame',
      samples: [],
      message: error instanceof Error ? error.message : 'Face geometry is invalid.',
    };
  }

  const samples: ColorSample[] = [];
  for (let stickerIndex = 0; stickerIndex < regions.length; stickerIndex += 1) {
    const region = regions[stickerIndex]!;
    const measured = sampleRegion(frame, region, minimumPixels);
    if (measured === null) {
      return {
        status: 'insufficient_pixels',
        samples: [],
        message: `Sticker ${stickerIndex} has fewer than ${minimumPixels} usable pixels.`,
      };
    }
    samples.push({
      timestampMs,
      stickerIndex,
      rgb: measured.rgb,
      sampleAreaPx: measured.count,
      confidence: 1,
      sourceRegion: region,
    });
  }
  return { status: 'sampled', samples };
}
