import type { Point2D, Quad } from '../../core/types';
import { isFiniteNumber, isValidTimestampMs, type ValidationResult } from '../../core/validation';
import type { ImageFrame } from './index';

/**
 * Minimal pure-TypeScript image-processing and coordinate-scaling primitives
 * required by the E1.1b.1 benchmark foundation.
 *
 * Coordinate convention: continuous image space with origin (0, 0) at the
 * top-left frame corner, +x right, +y down (matching `coord-transform.ts` and
 * HTML5 Canvas `drawImage`). Scaling satisfies:
 *   x_working = x_original * scaleX
 *   x_original = x_working / scaleX
 *
 * Pixel-centre & downsampling note:
 * - Detectors emitting integer pixel index `(i, j)` representing a pixel centre
 *   should add `0.5` before calling `mapPointToOriginal` to avoid a systematic
 *   `(1 / scale - 1) * 0.5` px shift.
 * - Prefer exact integer-ratio downsampling (e.g., `1280x720 -> 640x360`,
 *   `scale = 0.5`) so box-averaged footprints stay strictly disjoint and evenly
 *   weighted. Non-integer ratios still round-trip algebraically, though boundary
 *   source pixels receive equal weight inside adjacent integer boxes.
 *
 * Speculative edge, contour, and blob utilities are intentionally deferred
 * until E1.1b.2 / E1.1b.3 implement detectors that consume them.
 */

export interface GrayscaleImage {
  readonly width: number;
  readonly height: number;
  /** Single-channel luma bytes [0..255] of length width * height. */
  readonly data: Uint8Array;
}

export interface DownsampledFrame {
  readonly frame: ImageFrame;
  /** Exact ratio: frame.width / originalWidth (in (0, 1]). */
  readonly scaleX: number;
  /** Exact ratio: frame.height / originalHeight (in (0, 1]). */
  readonly scaleY: number;
  readonly originalWidth: number;
  readonly originalHeight: number;
}

function isPositiveInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value > 0;
}

/** Validates an `ImageFrame`'s dimensions, timestamp, and RGBA buffer length. */
export function validateImageFrame(frame: ImageFrame): ValidationResult<ImageFrame> {
  if (typeof frame !== 'object' || frame === null) {
    return { ok: false, errors: ['ImageFrame must be a non-null object.'] };
  }
  const errors: string[] = [];
  if (!isPositiveInteger(frame.width)) {
    errors.push(`ImageFrame.width must be a positive integer, received ${String(frame.width)}.`);
  }
  if (!isPositiveInteger(frame.height)) {
    errors.push(`ImageFrame.height must be a positive integer, received ${String(frame.height)}.`);
  }
  if (!isValidTimestampMs(frame.timestampMs)) {
    errors.push(
      `ImageFrame.timestampMs must be a non-negative finite number, received ${String(frame.timestampMs)}.`,
    );
  }
  if (!(frame.data instanceof Uint8ClampedArray)) {
    errors.push('ImageFrame.data must be a Uint8ClampedArray.');
  } else if (isPositiveInteger(frame.width) && isPositiveInteger(frame.height)) {
    const expectedLength = frame.width * frame.height * 4;
    if (frame.data.length !== expectedLength) {
      errors.push(
        `ImageFrame.data length (${frame.data.length}) does not match width * height * 4 (${expectedLength}).`,
      );
    }
  }
  if (errors.length > 0) {
    return { ok: false, errors };
  }
  return { ok: true, value: frame };
}

/** Converts an RGBA `ImageFrame` into ITU-R BT.601 grayscale luma bytes. */
export function toGrayscale(frame: ImageFrame): GrayscaleImage {
  const validation = validateImageFrame(frame);
  if (!validation.ok) {
    throw new Error(`Invalid ImageFrame: ${validation.errors.join(' ')}`);
  }
  const pixelCount = frame.width * frame.height;
  const out = new Uint8Array(pixelCount);
  const src = frame.data;
  for (let i = 0; i < pixelCount; i += 1) {
    const offset = i * 4;
    const r = src[offset]!;
    const g = src[offset + 1]!;
    const b = src[offset + 2]!;
    out[i] = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
  }
  return { width: frame.width, height: frame.height, data: out };
}

/**
 * Area-averaged RGBA downsampler that never upsamples beyond the source size.
 * Preserves aspect ratio when `targetHeight` is omitted.
 */
export function downsampleRgba(
  frame: ImageFrame,
  targetWidth: number,
  targetHeight?: number,
): DownsampledFrame {
  const validation = validateImageFrame(frame);
  if (!validation.ok) {
    throw new Error(`Invalid ImageFrame: ${validation.errors.join(' ')}`);
  }
  if (!isPositiveInteger(targetWidth)) {
    throw new Error(`targetWidth must be a positive integer, received ${String(targetWidth)}.`);
  }
  if (targetHeight !== undefined && !isPositiveInteger(targetHeight)) {
    throw new Error(
      `targetHeight must be a positive integer, received ${String(targetHeight)}.`,
    );
  }

  const outW = Math.min(frame.width, targetWidth);
  const computedH =
    targetHeight !== undefined
      ? targetHeight
      : Math.max(1, Math.round((frame.height * outW) / frame.width));
  const outH = Math.min(frame.height, computedH);

  if (outW === frame.width && outH === frame.height) {
    return {
      frame,
      scaleX: 1,
      scaleY: 1,
      originalWidth: frame.width,
      originalHeight: frame.height,
    };
  }

  const scaleX = outW / frame.width;
  const scaleY = outH / frame.height;
  const out = new Uint8ClampedArray(outW * outH * 4);
  const src = frame.data;

  for (let dy = 0; dy < outH; dy += 1) {
    const sy0 = Math.floor(dy / scaleY);
    const sy1 = Math.min(frame.height, Math.max(sy0 + 1, Math.ceil((dy + 1) / scaleY)));
    for (let dx = 0; dx < outW; dx += 1) {
      const sx0 = Math.floor(dx / scaleX);
      const sx1 = Math.min(frame.width, Math.max(sx0 + 1, Math.ceil((dx + 1) / scaleX)));

      let sumR = 0;
      let sumG = 0;
      let sumB = 0;
      let sumA = 0;
      let count = 0;

      for (let sy = sy0; sy < sy1; sy += 1) {
        const rowOffset = sy * frame.width * 4;
        for (let sx = sx0; sx < sx1; sx += 1) {
          const idx = rowOffset + sx * 4;
          sumR += src[idx]!;
          sumG += src[idx + 1]!;
          sumB += src[idx + 2]!;
          sumA += src[idx + 3]!;
          count += 1;
        }
      }

      const dstIdx = (dy * outW + dx) * 4;
      out[dstIdx] = Math.round(sumR / count);
      out[dstIdx + 1] = Math.round(sumG / count);
      out[dstIdx + 2] = Math.round(sumB / count);
      out[dstIdx + 3] = Math.round(sumA / count);
    }
  }

  return {
    frame: {
      width: outW,
      height: outH,
      data: out,
      timestampMs: frame.timestampMs,
      ...(frame.frameIndex !== undefined ? { frameIndex: frame.frameIndex } : {}),
      ...(frame.sourceId !== undefined ? { sourceId: frame.sourceId } : {}),
    },
    scaleX,
    scaleY,
    originalWidth: frame.width,
    originalHeight: frame.height,
  };
}

function assertPositiveScale(scaleX: number, scaleY: number): void {
  if (!isFiniteNumber(scaleX) || scaleX <= 0 || !isFiniteNumber(scaleY) || scaleY <= 0) {
    throw new Error(`Scale factors must be finite and positive, received (${scaleX}, ${scaleY}).`);
  }
}

/** Maps a coordinate from working (downsampled) image space back to natural pixels. */
export function mapPointToOriginal(
  point: Point2D,
  scaleX: number,
  scaleY: number,
): Point2D {
  assertPositiveScale(scaleX, scaleY);
  if (!isFiniteNumber(point.x) || !isFiniteNumber(point.y)) {
    throw new Error(`Point coordinates must be finite, received (${point.x}, ${point.y}).`);
  }
  return { x: point.x / scaleX, y: point.y / scaleY };
}

/** Maps a coordinate from natural image pixels into working (downsampled) image space. */
export function mapPointFromOriginal(
  point: Point2D,
  scaleX: number,
  scaleY: number,
): Point2D {
  assertPositiveScale(scaleX, scaleY);
  if (!isFiniteNumber(point.x) || !isFiniteNumber(point.y)) {
    throw new Error(`Point coordinates must be finite, received (${point.x}, ${point.y}).`);
  }
  return { x: point.x * scaleX, y: point.y * scaleY };
}

/** Maps all four corners of a working-space `Quad` back into natural image pixels. */
export function mapQuadToOriginal(
  quad: Quad,
  scaleX: number,
  scaleY: number,
): Quad {
  return [
    mapPointToOriginal(quad[0], scaleX, scaleY),
    mapPointToOriginal(quad[1], scaleX, scaleY),
    mapPointToOriginal(quad[2], scaleX, scaleY),
    mapPointToOriginal(quad[3], scaleX, scaleY),
  ];
}
