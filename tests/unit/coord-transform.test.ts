import { describe, expect, it } from 'vitest';
import {
  bufferToCss,
  computeCanvasBufferSize,
  computeImageViewport,
  computeMagnifierSourceRect,
  cssToBuffer,
  cssToImage,
  imageToCss,
  isInsideImageBounds,
} from '../../experiments/e1-detection/capture-lab/coord-transform';

describe('computeImageViewport and letterboxing', () => {
  it('letterboxes wide images inside tall canvases and tall images inside wide canvases', () => {
    // 16:9 image (1280x720) in square CSS box (640x640) -> horizontal fill, vertical letterbox.
    const wide = computeImageViewport({
      imageWidth: 1280,
      imageHeight: 720,
      canvasCssWidth: 640,
      canvasCssHeight: 640,
    })!;
    expect(wide.fitScale).toBeCloseTo(0.5, 8);
    expect(wide.scale).toBeCloseTo(0.5, 8);
    expect(wide.offsetX).toBeCloseTo(0, 8);
    expect(wide.offsetY).toBeCloseTo(140, 8); // (640 - 360) / 2

    // Letterbox top/bottom clicks return null (not mapped onto image pixels).
    expect(cssToImage(wide, { x: 320, y: 100 })).toBeNull();
    expect(cssToImage(wide, { x: 320, y: 550 })).toBeNull();
    // Exact top-left image corner maps to (0, 0).
    expect(cssToImage(wide, { x: 0, y: 140 })).toEqual({ x: 0, y: 0 });

    // Tall portrait image (600x1000) in wide CSS box (800x500) -> vertical fill, horizontal letterbox.
    const tall = computeImageViewport({
      imageWidth: 600,
      imageHeight: 1000,
      canvasCssWidth: 800,
      canvasCssHeight: 500,
    })!;
    expect(tall.fitScale).toBeCloseTo(0.5, 8);
    expect(tall.offsetX).toBeCloseTo(250, 8); // (800 - 300) / 2
    expect(tall.offsetY).toBeCloseTo(0, 8);
    expect(cssToImage(tall, { x: 100, y: 250 })).toBeNull();
    expect(cssToImage(tall, { x: 250, y: 0 })).toEqual({ x: 0, y: 0 });
  });

  it('round-trips accurately under zoom, pan, and canvas resizing', () => {
    const imgPt = { x: 432.25, y: 518.75 };

    const v1 = computeImageViewport({
      imageWidth: 1280,
      imageHeight: 720,
      canvasCssWidth: 640,
      canvasCssHeight: 480,
      zoom: 2.5,
      panX: -48,
      panY: 32,
    })!;
    const css1 = imageToCss(v1, imgPt)!;
    expect(css1.space).toBe('css');
    const back1 = cssToImage(v1, css1)!;
    expect(back1.x).toBeCloseTo(imgPt.x, 8);
    expect(back1.y).toBeCloseTo(imgPt.y, 8);

    // Resizing canvas changes CSS position while preserving the natural image point.
    const vResized = computeImageViewport({
      imageWidth: 1280,
      imageHeight: 720,
      canvasCssWidth: 960,
      canvasCssHeight: 540,
      zoom: 1,
      panX: 0,
      panY: 0,
    })!;
    const cssResized = imageToCss(vResized, imgPt)!;
    const backResized = cssToImage(vResized, cssResized)!;
    expect(backResized.x).toBeCloseTo(imgPt.x, 8);
    expect(backResized.y).toBeCloseTo(imgPt.y, 8);
  });

  it('enforces strict natural image bounds [0, W) x [0, H) and rejects invalid/non-finite inputs', () => {
    expect(isInsideImageBounds({ x: 0, y: 0 }, 320, 240)).toBe(true);
    expect(isInsideImageBounds({ x: 319.99, y: 239.99 }, 320, 240)).toBe(true);
    expect(isInsideImageBounds({ x: 320, y: 10 }, 320, 240)).toBe(false);
    expect(isInsideImageBounds({ x: -0.01, y: 10 }, 320, 240)).toBe(false);
    expect(isInsideImageBounds({ x: Number.NaN, y: 10 }, 320, 240)).toBe(false);

    expect(
      computeImageViewport({
        imageWidth: 0,
        imageHeight: 240,
        canvasCssWidth: 320,
        canvasCssHeight: 240,
      }),
    ).toBeNull();
    expect(
      computeImageViewport({
        imageWidth: 320,
        imageHeight: 240,
        canvasCssWidth: 320,
        canvasCssHeight: 240,
        zoom: 0.5,
      }),
    ).toBeNull();
    expect(
      computeImageViewport({
        imageWidth: 320,
        imageHeight: 240,
        canvasCssWidth: 320,
        canvasCssHeight: 240,
        panX: Number.POSITIVE_INFINITY,
      }),
    ).toBeNull();

    const valid = computeImageViewport({
      imageWidth: 320,
      imageHeight: 240,
      canvasCssWidth: 640,
      canvasCssHeight: 480,
    })!;
    expect(imageToCss(valid, { x: Number.NaN, y: 10 })).toBeNull();
    expect(cssToImage(valid, { x: 10, y: Number.NEGATIVE_INFINITY })).toBeNull();
  });
});

describe('HiDPI drawing-buffer space separation and magnifier source clamping', () => {
  it('converts cleanly between CSS display space and HiDPI buffer space', () => {
    const bufSize = computeCanvasBufferSize(760, 427.5, 2)!;
    expect(bufSize).toEqual({ width: 1520, height: 855, devicePixelRatio: 2 });
    expect(computeCanvasBufferSize(760, 427.5, 0)).toBeNull();
    expect(computeCanvasBufferSize(-10, 400, 1)).toBeNull();

    const css = { space: 'css' as const, x: 120.5, y: 80.25 };
    const buf = cssToBuffer(css, 2)!;
    expect(buf).toEqual({ space: 'buffer', x: 241, y: 160.5 });
    expect(bufferToCss(buf, 2)).toEqual(css);
    expect(cssToBuffer(css, Number.NaN)).toBeNull();
    expect(bufferToCss(buf, -1)).toBeNull();
  });

  it('clamps magnifier loupe crop cleanly at image edges and corners', () => {
    const topLeft = computeMagnifierSourceRect({ x: 2, y: 3 }, 30, 320, 240)!;
    expect(topLeft).toEqual({ x: 0, y: 0, width: 30, height: 30 });

    const bottomRight = computeMagnifierSourceRect({ x: 318, y: 238 }, 30, 320, 240)!;
    expect(bottomRight).toEqual({ x: 290, y: 210, width: 30, height: 30 });

    expect(computeMagnifierSourceRect({ x: -1, y: 10 }, 30, 320, 240)).toBeNull();
    expect(computeMagnifierSourceRect({ x: 10, y: 10 }, 0, 320, 240)).toBeNull();
  });
});
