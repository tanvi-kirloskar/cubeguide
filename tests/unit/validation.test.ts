import { describe, expect, it } from 'vitest';
import {
  isFiniteNumber,
  isValidConfidence,
  isValidRGBChannel,
  isValidStickerIndex,
  isValidTimestampMs,
  validateCIELabColor,
  validateColorClassificationResult,
  validateColorSample,
  validateDetectionResult,
  validatePoint2D,
  validateQuad,
  validateRGBColor,
  validateTrackingResult,
} from '../../src/core';

const VALID_QUAD = [
  { x: 10, y: 20 },
  { x: 110, y: 25 },
  { x: 105, y: 125 },
  { x: 12, y: 120 },
] as const;

describe('primitive validators', () => {
  it('accepts finite numbers and rejects non-finite or non-numeric values', () => {
    expect(isFiniteNumber(0)).toBe(true);
    expect(isFiniteNumber(-42.5)).toBe(true);
    expect(isFiniteNumber(Number.NaN)).toBe(false);
    expect(isFiniteNumber(Number.POSITIVE_INFINITY)).toBe(false);
    expect(isFiniteNumber(Number.NEGATIVE_INFINITY)).toBe(false);
    expect(isFiniteNumber('10')).toBe(false);
    expect(isFiniteNumber(null)).toBe(false);
  });

  it('constrains confidence strictly to [0, 1]', () => {
    expect(isValidConfidence(0)).toBe(true);
    expect(isValidConfidence(0.5)).toBe(true);
    expect(isValidConfidence(1)).toBe(true);
    expect(isValidConfidence(-0.001)).toBe(false);
    expect(isValidConfidence(1.001)).toBe(false);
    expect(isValidConfidence(Number.NaN)).toBe(false);
    expect(isValidConfidence(Number.POSITIVE_INFINITY)).toBe(false);
    expect(isValidConfidence('0.8')).toBe(false);
  });

  it('constrains RGB channels to finite values in [0, 255]', () => {
    expect(isValidRGBChannel(0)).toBe(true);
    expect(isValidRGBChannel(127.5)).toBe(true);
    expect(isValidRGBChannel(255)).toBe(true);
    expect(isValidRGBChannel(-1)).toBe(false);
    expect(isValidRGBChannel(255.1)).toBe(false);
    expect(isValidRGBChannel(Number.NaN)).toBe(false);
    expect(isValidRGBChannel(Number.POSITIVE_INFINITY)).toBe(false);
    expect(isValidRGBChannel('255')).toBe(false);
  });

  it('constrains timestamps to finite non-negative numbers', () => {
    expect(isValidTimestampMs(0)).toBe(true);
    expect(isValidTimestampMs(1234.56)).toBe(true);
    expect(isValidTimestampMs(-1)).toBe(false);
    expect(isValidTimestampMs(Number.NaN)).toBe(false);
  });

  it('constrains sticker indices to integers in [0, 8]', () => {
    expect(isValidStickerIndex(0)).toBe(true);
    expect(isValidStickerIndex(4)).toBe(true);
    expect(isValidStickerIndex(8)).toBe(true);
    expect(isValidStickerIndex(-1)).toBe(false);
    expect(isValidStickerIndex(9)).toBe(false);
    expect(isValidStickerIndex(1.5)).toBe(false);
  });
});

describe('validatePoint2D', () => {
  it('accepts finite numeric x and y coordinates', () => {
    const result = validatePoint2D({ x: 12.5, y: -3 });
    expect(result).toEqual({ ok: true, value: { x: 12.5, y: -3 } });
  });

  it('rejects non-finite, missing, or non-object inputs safely', () => {
    expect(validatePoint2D(null).ok).toBe(false);
    expect(validatePoint2D([1, 2]).ok).toBe(false);
    expect(validatePoint2D({ x: Number.NaN, y: 1 }).ok).toBe(false);
    expect(validatePoint2D({ x: 1, y: Number.POSITIVE_INFINITY }).ok).toBe(false);
    expect(validatePoint2D({ x: '1', y: 2 }).ok).toBe(false);
    expect(validatePoint2D({ x: 1 }).ok).toBe(false);
  });
});

describe('validateQuad', () => {
  it('accepts exactly four finite 2D corners', () => {
    const result = validateQuad(VALID_QUAD);
    expect(result.ok).toBe(true);
    if (result.ok) {
      expect(result.value).toHaveLength(4);
      expect(result.value).toEqual(VALID_QUAD);
    }
  });

  it('rejects fewer or more than four corners', () => {
    expect(validateQuad([]).ok).toBe(false);
    expect(validateQuad(VALID_QUAD.slice(0, 3)).ok).toBe(false);
    expect(validateQuad([...VALID_QUAD, { x: 0, y: 0 }]).ok).toBe(false);
  });

  it('rejects non-array input and non-finite corner coordinates', () => {
    expect(validateQuad({ length: 4 }).ok).toBe(false);
    const badQuad = [
      { x: 0, y: 0 },
      { x: Number.POSITIVE_INFINITY, y: 0 },
      { x: 10, y: 10 },
      { x: 0, y: Number.NaN },
    ];
    const result = validateQuad(badQuad);
    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.errors.some((e) => e.includes('corner[1]'))).toBe(true);
      expect(result.errors.some((e) => e.includes('corner[3]'))).toBe(true);
    }
  });
});

describe('validateRGBColor and validateCIELabColor', () => {
  it('accepts valid RGB channels including fractional median values', () => {
    const result = validateRGBColor({ r: 220, g: 127.5, b: 0 });
    expect(result).toEqual({ ok: true, value: { r: 220, g: 127.5, b: 0 } });
  });

  it('rejects out-of-range or invalid RGB inputs', () => {
    expect(validateRGBColor(undefined).ok).toBe(false);
    expect(validateRGBColor({ r: -1, g: 0, b: 0 }).ok).toBe(false);
    expect(validateRGBColor({ r: 0, g: 256, b: 0 }).ok).toBe(false);
    expect(validateRGBColor({ r: 0, g: 0, b: Number.NaN }).ok).toBe(false);
  });

  it('validates CIELAB lightness bounds and finite a/b axes', () => {
    expect(validateCIELabColor({ l: 55.2, a: 28.4, b: -41.1 }).ok).toBe(true);
    expect(validateCIELabColor({ l: -0.1, a: 0, b: 0 }).ok).toBe(false);
    expect(validateCIELabColor({ l: 100.1, a: 0, b: 0 }).ok).toBe(false);
    expect(validateCIELabColor({ l: 50, a: Number.NaN, b: 0 }).ok).toBe(false);
  });
});

describe('composite contract validators', () => {
  it('validates a well-formed DetectionResult and rejects null quad when detected', () => {
    const valid = validateDetectionResult({
      status: 'detected',
      timestampMs: 120,
      quad: VALID_QUAD,
      confidence: 0.92,
      frameIndex: 3,
      latencyMs: 6.4,
      sourceId: 'synthetic-frame-003',
    });
    expect(valid.ok).toBe(true);

    const invalidDetected = validateDetectionResult({
      status: 'detected',
      timestampMs: 120,
      quad: null,
      confidence: 0.92,
    });
    expect(invalidDetected.ok).toBe(false);

    const validNotDetected = validateDetectionResult({
      status: 'not_detected',
      timestampMs: 120,
      quad: null,
      confidence: 0,
    });
    expect(validNotDetected.ok).toBe(true);
  });

  it('rejects DetectionResult with out-of-range confidence or negative latency', () => {
    const result = validateDetectionResult({
      status: 'low_confidence',
      timestampMs: -5,
      quad: null,
      confidence: 1.5,
      latencyMs: -1,
    });
    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.errors.length).toBeGreaterThanOrEqual(3);
    }
  });

  it('validates TrackingResult and rejects null quad when actively tracking', () => {
    expect(
      validateTrackingResult({
        status: 'tracking',
        timestampMs: 250,
        quad: VALID_QUAD,
        confidence: 0.85,
        trackId: 'track-1',
        consecutiveTrackedFrames: 12,
        consecutiveLostFrames: 0,
      }).ok,
    ).toBe(true);

    expect(
      validateTrackingResult({
        status: 'tracking',
        timestampMs: 250,
        quad: null,
        confidence: 0.85,
      }).ok,
    ).toBe(false);

    expect(
      validateTrackingResult({
        status: 'lost',
        timestampMs: 280,
        quad: null,
        confidence: 0,
        consecutiveLostFrames: 1,
      }).ok,
    ).toBe(true);
  });

  it('validates ColorSample and ColorClassificationResult', () => {
    const sample = {
      timestampMs: 500,
      stickerIndex: 4,
      rgb: { r: 245, g: 245, b: 240 },
      lab: { l: 96.4, a: -0.5, b: 2.1 },
      sampleAreaPx: 144,
      confidence: 0.98,
      sourceRegion: VALID_QUAD,
    };

    expect(validateColorSample(sample).ok).toBe(true);
    expect(
      validateColorSample({
        ...sample,
        stickerIndex: 9,
        rgb: { r: 300, g: 0, b: 0 },
      }).ok,
    ).toBe(false);

    expect(
      validateColorClassificationResult({
        status: 'classified',
        timestampMs: 505,
        stickerIndex: 4,
        label: 'white',
        confidence: 0.95,
        calibrated: true,
        deltaE: 2.4,
        sample,
      }).ok,
    ).toBe(true);

    expect(
      validateColorClassificationResult({
        status: 'invalid_status',
        timestampMs: 505,
        stickerIndex: 4,
        label: 'purple',
        confidence: 2,
        calibrated: 'yes',
      }).ok,
    ).toBe(false);
  });
});
