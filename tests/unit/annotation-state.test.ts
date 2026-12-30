import { describe, expect, it } from 'vitest';
import type { Point2D, Quad } from '../../src/core/types';
import type { StickerSamplingResult } from '../../src/vision/capture';
import {
  FaceAnnotationStore,
  INITIAL_ANNOTATION_STATUS,
  READY_TO_SAMPLE_STATUS,
  SAMPLED_STATUS,
  computeContainedRect,
  mapClientPointToImagePoint,
  validateFaceQuad,
} from '../../src/app/annotation-state';

function makeSampleResult(baseR: number, timestampMs = 100): StickerSamplingResult {
  const samples = Array.from({ length: 9 }, (_, stickerIndex) => ({
    timestampMs,
    stickerIndex,
    rgb: { r: baseR + stickerIndex, g: 100, b: 150 },
    sampleAreaPx: 200,
    confidence: 1,
    sourceRegion: [
      { x: 0, y: 0 },
      { x: 10, y: 0 },
      { x: 10, y: 10 },
      { x: 0, y: 10 },
    ] as Quad,
  }));
  return { status: 'sampled', samples };
}

const VALID_QUAD: Quad = [
  { x: 100, y: 80 },
  { x: 400, y: 90 },
  { x: 390, y: 380 },
  { x: 90, y: 370 },
];

describe('annotation coordinate mapping', () => {
  it('computes contained rect for both wide letterboxing and exact fit', () => {
    const wide = computeContainedRect(1064, 520, 900, 600);
    expect(wide).not.toBeNull();
    expect(wide!.width).toBeCloseTo(780, 5);
    expect(wide!.height).toBeCloseTo(520, 5);
    expect(wide!.x).toBeCloseTo(142, 5);
    expect(wide!.y).toBeCloseTo(0, 5);

    const exact = computeContainedRect(780, 520, 900, 600);
    expect(exact).toEqual({ x: 0, y: 0, width: 780, height: 520 });

    expect(computeContainedRect(0, 520, 900, 600)).toBeNull();
  });

  it('maps wide desktop canvas clicks accurately despite object-fit letterboxing', () => {
    // 1064x520 CSS canvas displaying a 900x600 bitmap (780x520 centered at x=142).
    // Source image is 1280x720 (16:9), so inside 900x600 it sits at (0, 46.875, 900, 506.25).
    const imageRect = computeContainedRect(900, 600, 1280, 720)!;
    const canvasBounds = { left: 100, top: 50, width: 1064, height: 520 };

    // Clicking inside the left letterbox bar returns null.
    const inLeftBar = mapClientPointToImagePoint({
      clientX: 100 + 50,
      clientY: 50 + 260,
      canvasBounds,
      canvasBitmapSize: { width: 900, height: 600 },
      imageRect,
      imageSize: { width: 1280, height: 720 },
    });
    expect(inLeftBar).toBeNull();

    // Clicking at 25% of the contained 780px bitmap width (not 25% of 1064px)
    // maps to 25% of 1280px = 320px.
    const mapped = mapClientPointToImagePoint({
      clientX: 100 + 142 + 780 * 0.25,
      clientY: 50 + 520 * 0.5,
      canvasBounds,
      canvasBitmapSize: { width: 900, height: 600 },
      imageRect,
      imageSize: { width: 1280, height: 720 },
    });
    expect(mapped).not.toBeNull();
    expect(mapped!.x).toBeCloseTo(320, 3);
    expect(mapped!.y).toBeCloseTo(360, 3);
  });

  it('maps mobile canvas clicks accurately for exact 3:2 canvas fit and portrait images', () => {
    const imageRect = computeContainedRect(900, 600, 720, 1280)!;
    const canvasBounds = { left: 20, top: 100, width: 315, height: 210 };

    // Center of mobile canvas maps to center of portrait source image.
    const center = mapClientPointToImagePoint({
      clientX: 20 + 315 / 2,
      clientY: 100 + 210 / 2,
      canvasBounds,
      canvasBitmapSize: { width: 900, height: 600 },
      imageRect,
      imageSize: { width: 720, height: 1280 },
    });
    expect(center).not.toBeNull();
    expect(center!.x).toBeCloseTo(360, 3);
    expect(center!.y).toBeCloseTo(640, 3);

    // Click in the horizontal dark margin inside the canvas bitmap returns null.
    const margin = mapClientPointToImagePoint({
      clientX: 20 + 10,
      clientY: 100 + 105,
      canvasBounds,
      canvasBitmapSize: { width: 900, height: 600 },
      imageRect,
      imageSize: { width: 720, height: 1280 },
    });
    expect(margin).toBeNull();
  });
});

describe('corner ordering and convexity validation', () => {
  it('accepts valid clockwise TL->TR->BR->BL quads including modest tilt', () => {
    expect(validateFaceQuad(VALID_QUAD)).toEqual({ valid: true, quad: VALID_QUAD });

    // Tilted ~25° clockwise.
    const tilted: readonly Point2D[] = [
      { x: 180, y: 100 },
      { x: 360, y: 180 },
      { x: 280, y: 360 },
      { x: 100, y: 280 },
    ];
    expect(validateFaceQuad(tilted).valid).toBe(true);
  });

  it('rejects counter-clockwise winding', () => {
    const ccw: readonly Point2D[] = [
      { x: 100, y: 100 },
      { x: 100, y: 300 },
      { x: 300, y: 300 },
      { x: 300, y: 100 },
    ];
    const result = validateFaceQuad(ccw);
    expect(result.valid).toBe(false);
    if (!result.valid) {
      expect(result.reason).toBe('wrong_winding');
      expect(result.message).toMatch(/counter-clockwise/i);
    }
  });

  it('rejects self-intersecting bow-tie and degenerate quads', () => {
    const bowtie: readonly Point2D[] = [
      { x: 100, y: 100 },
      { x: 300, y: 300 },
      { x: 300, y: 100 },
      { x: 100, y: 300 },
    ];
    const bowtieResult = validateFaceQuad(bowtie);
    expect(bowtieResult.valid).toBe(false);
    if (!bowtieResult.valid) {
      expect(bowtieResult.reason).toBe('non_convex');
    }

    const collinear: readonly Point2D[] = [
      { x: 0, y: 0 },
      { x: 10, y: 0 },
      { x: 20, y: 0 },
      { x: 30, y: 0 },
    ];
    const collinearResult = validateFaceQuad(collinear);
    expect(collinearResult.valid).toBe(false);
    if (!collinearResult.valid) {
      expect(collinearResult.reason).toBe('non_convex');
    }
  });

  it('rejects clockwise selections that do not start at top-left', () => {
    const startAtTopRight: readonly Point2D[] = [
      { x: 300, y: 100 },
      { x: 300, y: 300 },
      { x: 100, y: 300 },
      { x: 100, y: 100 },
    ];
    const startAtBottomRight: readonly Point2D[] = [
      { x: 300, y: 300 },
      { x: 100, y: 300 },
      { x: 100, y: 100 },
      { x: 300, y: 100 },
    ];
    for (const rotated of [startAtTopRight, startAtBottomRight]) {
      const result = validateFaceQuad(rotated);
      expect(result.valid).toBe(false);
      if (!result.valid) {
        expect(result.reason).toBe('wrong_start_corner');
        expect(result.message).toMatch(/top-left/i);
      }
    }
  });
});

describe('FaceAnnotationStore isolation and async race protection', () => {
  function markQuad(store: FaceAnnotationStore, face: 'front' | 'right', source: string): void {
    for (const point of VALID_QUAD) {
      store.addPoint(face, source, point);
    }
  }

  it('keeps measurements and statuses strictly isolated per face', () => {
    const store = new FaceAnnotationStore();
    store.setCapture('front', 'data:image/jpeg;base64,front1');
    store.setCapture('right', 'data:image/jpeg;base64,right1');

    markQuad(store, 'front', 'data:image/jpeg;base64,front1');
    const ticket = store.beginSampling('front', VALID_QUAD)!;
    expect(store.commitSamplingResult(ticket, makeSampleResult(10))).toBe(true);

    expect(store.get('front')?.statusMessage).toBe(SAMPLED_STATUS);
    expect(store.get('front')?.samplingResult?.samples[0]?.rgb.r).toBe(10);

    // Switching to Right must show only Right's own empty state.
    expect(store.get('right')?.points).toHaveLength(0);
    expect(store.get('right')?.samplingResult).toBeNull();
    expect(store.get('right')?.statusMessage).toBe(INITIAL_ANNOTATION_STATUS);
  });

  it('invalidates saved quad and samples on Undo and Clear without resurrecting them', () => {
    const store = new FaceAnnotationStore();
    const src = 'data:image/jpeg;base64,front1';
    store.setCapture('front', src);
    markQuad(store, 'front', src);
    const ticket = store.beginSampling('front', VALID_QUAD)!;
    store.commitSamplingResult(ticket, makeSampleResult(20));

    // Undo after sampling removes the 4th corner and clears samplingResult.
    const afterUndo = store.undoPoint('front')!;
    expect(afterUndo.points).toHaveLength(3);
    expect(afterUndo.samplingResult).toBeNull();
    expect(store.get('front')?.points).toHaveLength(3);
    expect(store.get('front')?.samplingResult).toBeNull();

    // Clear removes remaining corners and clears samplingResult.
    const afterClear = store.clearPoints('front')!;
    expect(afterClear.points).toHaveLength(0);
    expect(afterClear.samplingResult).toBeNull();
    expect(afterClear.statusMessage).toBe(INITIAL_ANNOTATION_STATUS);
  });

  it('clears corners, measurements, and in-flight tickets on retake', () => {
    const store = new FaceAnnotationStore();
    const src1 = 'data:image/jpeg;base64,front1';
    const src2 = 'data:image/jpeg;base64,front2';
    store.setCapture('front', src1);
    markQuad(store, 'front', src1);
    const staleTicket = store.beginSampling('front', VALID_QUAD)!;

    // Retake replaces the source image and resets annotation state.
    store.setCapture('front', src2);
    expect(store.get('front')?.points).toHaveLength(0);
    expect(store.get('front')?.samplingResult).toBeNull();
    expect(store.get('front')?.statusMessage).toBe(INITIAL_ANNOTATION_STATUS);

    // Late click tied to old image source is ignored.
    expect(store.addPoint('front', src1, { x: 10, y: 10 })).toBeNull();

    // Late sampling result tied to old capture is discarded.
    expect(store.commitSamplingResult(staleTicket, makeSampleResult(50))).toBe(false);
    expect(store.get('front')?.samplingResult).toBeNull();
  });

  it('discards stale async sampling results after undo, clear, or failure while keeping valid cross-face commits isolated', () => {
    const store = new FaceAnnotationStore();
    const frontSrc = 'data:image/jpeg;base64,front';
    const rightSrc = 'data:image/jpeg;base64,right';
    store.setCapture('front', frontSrc);
    store.setCapture('right', rightSrc);

    markQuad(store, 'front', frontSrc);
    expect(store.get('front')?.statusMessage).toBe(READY_TO_SAMPLE_STATUS);
    const frontTicket = store.beginSampling('front', VALID_QUAD)!;

    // Meanwhile, annotate and sample Right.
    markQuad(store, 'right', rightSrc);
    const rightTicket = store.beginSampling('right', VALID_QUAD)!;
    expect(store.commitSamplingResult(rightTicket, makeSampleResult(80))).toBe(true);

    // Front's delayed result commits only to Front without touching Right.
    expect(store.commitSamplingResult(frontTicket, makeSampleResult(30))).toBe(true);
    expect(store.get('front')?.samplingResult?.samples[0]?.rgb.r).toBe(30);
    expect(store.get('right')?.samplingResult?.samples[0]?.rgb.r).toBe(80);

    // Start another sampling pass on Front, then undo before it resolves.
    const invalidatedTicket = store.beginSampling('front', VALID_QUAD)!;
    store.undoPoint('front');
    expect(store.commitSamplingResult(invalidatedTicket, makeSampleResult(99))).toBe(false);
    expect(store.get('front')?.samplingResult).toBeNull();
    expect(store.get('right')?.samplingResult?.samples[0]?.rgb.r).toBe(80);

    // Failed validation clears previous measurement on that face.
    store.setValidationFailure('right', 'Invalid corners.');
    expect(store.get('right')?.samplingResult).toBeNull();
    expect(store.get('right')?.statusMessage).toBe('Invalid corners.');

    // Reset clears everything.
    store.resetAll();
    expect(store.size).toBe(0);
    expect(store.get('front')).toBeNull();
    expect(store.get('right')).toBeNull();
  });
});
