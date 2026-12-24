import type { Point2D } from '../../../src/core/types';

/**
 * Pure coordinate-transform helpers for CubeGuide Capture Lab.
 *
 * Keeps three coordinate spaces explicitly distinct:
 * 1. Natural image pixels: (x_img, y_img) in [0, imageWidth) x [0, imageHeight).
 *    ALL saved annotation coordinates live strictly in this space.
 * 2. CSS display pixels: (x_css, y_css) inside the canvas bounding box.
 * 3. HiDPI drawing-buffer pixels: (x_buf, y_buf) = (x_css * dpr, y_css * dpr),
 *    used strictly to size `canvas.width` / `canvas.height` sharply.
 */

export interface ImageViewportParams {
  readonly imageWidth: number;
  readonly imageHeight: number;
  readonly canvasCssWidth: number;
  readonly canvasCssHeight: number;
  /** User zoom multiplier applied on top of fit-to-box scale (>= 1). */
  readonly zoom?: number;
  /** User pan offset in CSS pixels applied after centering. */
  readonly panX?: number;
  readonly panY?: number;
}

export interface ImageViewport {
  readonly imageWidth: number;
  readonly imageHeight: number;
  readonly canvasCssWidth: number;
  readonly canvasCssHeight: number;
  /** Aspect-preserving scale that fits the full image inside the CSS box. */
  readonly fitScale: number;
  /** User zoom multiplier (>= 1). */
  readonly zoom: number;
  /** Effective scale: fitScale * zoom. */
  readonly scale: number;
  /** Pan offset in CSS pixels. */
  readonly panX: number;
  readonly panY: number;
  /** Top-left corner of the rendered image inside the CSS canvas box. */
  readonly offsetX: number;
  readonly offsetY: number;
}

export interface CanvasBufferSize {
  readonly width: number;
  readonly height: number;
  readonly devicePixelRatio: number;
}

/** Explicit wrapper for a point in CSS display pixels (distinct from image pixels). */
export interface CssPoint {
  readonly space: 'css';
  readonly x: number;
  readonly y: number;
}

/** Explicit wrapper for a point in HiDPI canvas drawing-buffer pixels. */
export interface BufferPoint {
  readonly space: 'buffer';
  readonly x: number;
  readonly y: number;
}

/** Bounds check for natural image pixel coordinates [0, width) x [0, height). */
export function isInsideImageBounds(
  point: Point2D,
  imageWidth: number,
  imageHeight: number,
): boolean {
  if (
    !Number.isFinite(point.x) ||
    !Number.isFinite(point.y) ||
    !Number.isFinite(imageWidth) ||
    !Number.isFinite(imageHeight) ||
    imageWidth <= 0 ||
    imageHeight <= 0
  ) {
    return false;
  }
  return (
    point.x >= 0 &&
    point.x < imageWidth &&
    point.y >= 0 &&
    point.y < imageHeight
  );
}

/**
 * Computes the aspect-preserving fit-to-box + zoom + pan viewport transform.
 * Returns `null` for non-positive or non-finite dimensions, zoom < 1, or non-finite pan.
 */
export function computeImageViewport(
  params: ImageViewportParams,
): ImageViewport | null {
  const {
    imageWidth,
    imageHeight,
    canvasCssWidth,
    canvasCssHeight,
    zoom = 1,
    panX = 0,
    panY = 0,
  } = params;

  if (
    !Number.isFinite(imageWidth) ||
    !Number.isFinite(imageHeight) ||
    !Number.isFinite(canvasCssWidth) ||
    !Number.isFinite(canvasCssHeight) ||
    !Number.isFinite(zoom) ||
    !Number.isFinite(panX) ||
    !Number.isFinite(panY) ||
    imageWidth <= 0 ||
    imageHeight <= 0 ||
    canvasCssWidth <= 0 ||
    canvasCssHeight <= 0 ||
    zoom < 1
  ) {
    return null;
  }

  const fitScale = Math.min(
    canvasCssWidth / imageWidth,
    canvasCssHeight / imageHeight,
  );
  const scale = fitScale * zoom;
  if (!Number.isFinite(scale) || scale <= 0) {
    return null;
  }

  const renderedWidth = imageWidth * scale;
  const renderedHeight = imageHeight * scale;
  const offsetX = (canvasCssWidth - renderedWidth) * 0.5 + panX;
  const offsetY = (canvasCssHeight - renderedHeight) * 0.5 + panY;

  if (!Number.isFinite(offsetX) || !Number.isFinite(offsetY)) {
    return null;
  }

  return {
    imageWidth,
    imageHeight,
    canvasCssWidth,
    canvasCssHeight,
    fitScale,
    zoom,
    scale,
    panX,
    panY,
    offsetX,
    offsetY,
  };
}

/** Computes integer HiDPI canvas backing-buffer dimensions from CSS size and DPR. */
export function computeCanvasBufferSize(
  canvasCssWidth: number,
  canvasCssHeight: number,
  devicePixelRatio: number,
): CanvasBufferSize | null {
  if (
    !Number.isFinite(canvasCssWidth) ||
    !Number.isFinite(canvasCssHeight) ||
    !Number.isFinite(devicePixelRatio) ||
    canvasCssWidth <= 0 ||
    canvasCssHeight <= 0 ||
    devicePixelRatio <= 0
  ) {
    return null;
  }
  return {
    width: Math.max(1, Math.round(canvasCssWidth * devicePixelRatio)),
    height: Math.max(1, Math.round(canvasCssHeight * devicePixelRatio)),
    devicePixelRatio,
  };
}

/** Converts a natural image pixel coordinate into CSS display coordinates. */
export function imageToCss(
  viewport: ImageViewport,
  imagePoint: Point2D,
): CssPoint | null {
  if (!Number.isFinite(imagePoint.x) || !Number.isFinite(imagePoint.y)) {
    return null;
  }
  const x = imagePoint.x * viewport.scale + viewport.offsetX;
  const y = imagePoint.y * viewport.scale + viewport.offsetY;
  if (!Number.isFinite(x) || !Number.isFinite(y)) {
    return null;
  }
  return { space: 'css', x, y };
}

/**
 * Converts a CSS display coordinate (relative to canvas top-left) into natural
 * image pixel coordinates. Returns `null` for non-finite inputs or points
 * falling outside the rendered image bounds (e.g. letterbox padding).
 */
export function cssToImage(
  viewport: ImageViewport,
  cssPoint: Point2D,
): Point2D | null {
  if (!Number.isFinite(cssPoint.x) || !Number.isFinite(cssPoint.y)) {
    return null;
  }
  if (!Number.isFinite(viewport.scale) || viewport.scale <= 0) {
    return null;
  }
  const x = (cssPoint.x - viewport.offsetX) / viewport.scale;
  const y = (cssPoint.y - viewport.offsetY) / viewport.scale;
  const imagePoint: Point2D = { x, y };
  if (!isInsideImageBounds(imagePoint, viewport.imageWidth, viewport.imageHeight)) {
    return null;
  }
  return imagePoint;
}

/** Converts a CSS display coordinate into HiDPI drawing-buffer pixels. */
export function cssToBuffer(
  cssPoint: CssPoint,
  devicePixelRatio: number,
): BufferPoint | null {
  if (
    !Number.isFinite(cssPoint.x) ||
    !Number.isFinite(cssPoint.y) ||
    !Number.isFinite(devicePixelRatio) ||
    devicePixelRatio <= 0
  ) {
    return null;
  }
  return {
    space: 'buffer',
    x: cssPoint.x * devicePixelRatio,
    y: cssPoint.y * devicePixelRatio,
  };
}

/** Converts a HiDPI drawing-buffer coordinate back into CSS display pixels. */
export function bufferToCss(
  bufferPoint: BufferPoint,
  devicePixelRatio: number,
): CssPoint | null {
  if (
    !Number.isFinite(bufferPoint.x) ||
    !Number.isFinite(bufferPoint.y) ||
    !Number.isFinite(devicePixelRatio) ||
    devicePixelRatio <= 0
  ) {
    return null;
  }
  return {
    space: 'css',
    x: bufferPoint.x / devicePixelRatio,
    y: bufferPoint.y / devicePixelRatio,
  };
}

/**
 * Computes a clamped pixel source rectangle around `center` for the magnifier
 * loupe, guaranteeing the crop stays inside [0, imageWidth] x [0, imageHeight].
 */
export function computeMagnifierSourceRect(
  center: Point2D,
  sampleSizePx: number,
  imageWidth: number,
  imageHeight: number,
): { readonly x: number; readonly y: number; readonly width: number; readonly height: number } | null {
  if (
    !isInsideImageBounds(center, imageWidth, imageHeight) ||
    !Number.isFinite(sampleSizePx) ||
    sampleSizePx <= 0
  ) {
    return null;
  }
  const size = Math.min(sampleSizePx, imageWidth, imageHeight);
  const half = size * 0.5;
  const x = Math.max(0, Math.min(imageWidth - size, center.x - half));
  const y = Math.max(0, Math.min(imageHeight - size, center.y - half));
  return { x, y, width: size, height: size };
}
