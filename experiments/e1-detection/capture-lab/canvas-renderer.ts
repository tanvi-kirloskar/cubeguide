import type { Point2D } from '../../../src/core/types';
import {
  isClockwiseQuad,
  isConvexQuad,
  projectStickerCenters,
} from '../../../src/vision/geometry';
import { extractCompleteQuad, type AnnotationRecord } from '../annotation';
import {
  computeCanvasBufferSize,
  computeMagnifierSourceRect,
  imageToCss,
  type ImageViewport,
} from './coord-transform';
import type { AnnotationSlot } from './state';

/**
 * Non-destructive HiDPI Canvas renderer and 6x pixel-crisp magnifier loupe.
 * Draws overlays on top of the untouched source image using Checkpoint A's
 * `coord-transform.ts` exclusively.
 */

export interface RenderAnnotationOptions {
  readonly viewport: ImageViewport;
  readonly drawable: ImageBitmap | HTMLImageElement;
  readonly record: AnnotationRecord;
  readonly activeSlot: AnnotationSlot;
  readonly hoverImagePoint: Point2D | null;
  readonly showHomographyPreview: boolean;
  readonly devicePixelRatio: number;
}

const CORNER_COLOR = '#e11d74';
const CENTER_COLOR = '#06b6d4';
const DIAGNOSTIC_COLOR = '#22c55e';
const ACTIVE_RING_COLOR = '#facc15';

function syncCanvasHiDpi(
  canvas: HTMLCanvasElement,
  cssWidth: number,
  cssHeight: number,
  dpr: number,
): CanvasRenderingContext2D | null {
  const buf = computeCanvasBufferSize(cssWidth, cssHeight, dpr);
  if (buf === null) {
    return null;
  }
  if (canvas.width !== buf.width || canvas.height !== buf.height) {
    canvas.width = buf.width;
    canvas.height = buf.height;
  }
  const ctx = canvas.getContext('2d');
  if (ctx === null) {
    return null;
  }
  ctx.setTransform(buf.devicePixelRatio, 0, 0, buf.devicePixelRatio, 0, 0);
  return ctx;
}

function drawMarker(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  label: string,
  color: string,
  isActive: boolean,
  isPartial: boolean,
): void {
  ctx.save();
  ctx.beginPath();
  ctx.arc(x, y, isActive ? 7 : 5, 0, Math.PI * 2);
  ctx.lineWidth = isActive ? 2.5 : 2;
  ctx.strokeStyle = isActive ? ACTIVE_RING_COLOR : color;
  if (isPartial) {
    ctx.setLineDash([3, 2]);
  }
  ctx.stroke();

  ctx.setLineDash([]);
  ctx.beginPath();
  ctx.arc(x, y, 1.8, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();

  ctx.font = '600 11px ui-monospace, Consolas, monospace';
  ctx.lineWidth = 3;
  ctx.strokeStyle = 'rgba(15, 23, 42, 0.85)';
  ctx.strokeText(label, x + 9, y - 6);
  ctx.fillStyle = '#ffffff';
  ctx.fillText(label, x + 9, y - 6);
  ctx.restore();
}

export function renderAnnotationCanvas(
  canvas: HTMLCanvasElement,
  options: RenderAnnotationOptions,
): void {
  const {
    viewport,
    drawable,
    record,
    activeSlot,
    hoverImagePoint,
    showHomographyPreview,
    devicePixelRatio,
  } = options;

  const ctx = syncCanvasHiDpi(
    canvas,
    viewport.canvasCssWidth,
    viewport.canvasCssHeight,
    devicePixelRatio,
  );
  if (ctx === null) {
    return;
  }

  // Letterbox background.
  ctx.fillStyle = '#182028';
  ctx.fillRect(0, 0, viewport.canvasCssWidth, viewport.canvasCssHeight);

  // Draw untouched source image using exact viewport transform.
  ctx.imageSmoothingEnabled = viewport.zoom < 3;
  ctx.drawImage(
    drawable,
    viewport.offsetX,
    viewport.offsetY,
    viewport.imageWidth * viewport.scale,
    viewport.imageHeight * viewport.scale,
  );

  // Draw thin frame outline so image bounds remain crisp on dark images.
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.25)';
  ctx.lineWidth = 1;
  ctx.strokeRect(
    viewport.offsetX,
    viewport.offsetY,
    viewport.imageWidth * viewport.scale,
    viewport.imageHeight * viewport.scale,
  );

  if (!record.isCubePresent) {
    return;
  }

  // Draw face quadrilateral edges between non-null corners.
  if (record.corners !== null) {
    const completeQuad = extractCompleteQuad(record);
    if (completeQuad !== null) {
      const cssCorners = completeQuad.map((p) => imageToCss(viewport, p));
      if (cssCorners.every((p) => p !== null)) {
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(cssCorners[0]!.x, cssCorners[0]!.y);
        for (let i = 1; i < 4; i += 1) {
          ctx.lineTo(cssCorners[i]!.x, cssCorners[i]!.y);
        }
        ctx.closePath();
        ctx.fillStyle = 'rgba(225, 29, 116, 0.08)';
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = CORNER_COLOR;
        ctx.stroke();
        ctx.restore();
      }

      // Optional diagnostic homography-projected centres (never alters manual clicks).
      if (
        showHomographyPreview &&
        isConvexQuad(completeQuad) &&
        isClockwiseQuad(completeQuad)
      ) {
        const projected = projectStickerCenters(completeQuad);
        ctx.save();
        ctx.strokeStyle = DIAGNOSTIC_COLOR;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        for (let i = 0; i < projected.length; i += 1) {
          const css = imageToCss(viewport, projected[i]!);
          if (css === null) {
            continue;
          }
          ctx.beginPath();
          ctx.arc(css.x, css.y, 8, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.restore();
      }
    } else {
      // Partial quad segments for visible corners when 1+ corners are occluded.
      ctx.save();
      ctx.strokeStyle = CORNER_COLOR;
      ctx.lineWidth = 1.75;
      ctx.setLineDash([5, 4]);
      for (let i = 0; i < 4; i += 1) {
        const a = record.corners[i]!.point;
        const b = record.corners[(i + 1) % 4]!.point;
        if (a === null || b === null) {
          continue;
        }
        const ca = imageToCss(viewport, a);
        const cb = imageToCss(viewport, b);
        if (ca !== null && cb !== null) {
          ctx.beginPath();
          ctx.moveTo(ca.x, ca.y);
          ctx.lineTo(cb.x, cb.y);
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    // Draw corner markers (0..3).
    const cornerLabels = ['C0', 'C1', 'C2', 'C3'] as const;
    for (let i = 0; i < 4; i += 1) {
      const c = record.corners[i]!;
      if (c.point === null) {
        continue;
      }
      const css = imageToCss(viewport, c.point);
      if (css === null) {
        continue;
      }
      drawMarker(
        ctx,
        css.x,
        css.y,
        cornerLabels[i]!,
        CORNER_COLOR,
        activeSlot.kind === 'corner' && activeSlot.index === i,
        c.visibility === 'partially_occluded',
      );
    }
  }

  // Draw manual sticker-centre markers (0..8).
  if (record.stickerCenters !== null) {
    for (let i = 0; i < 9; i += 1) {
      const s = record.stickerCenters[i]!;
      if (s.point === null) {
        continue;
      }
      const css = imageToCss(viewport, s.point);
      if (css === null) {
        continue;
      }
      drawMarker(
        ctx,
        css.x,
        css.y,
        `S${i}`,
        CENTER_COLOR,
        activeSlot.kind === 'center' && activeSlot.index === i,
        s.visibility === 'partially_occluded',
      );
    }
  }

  // Subtle hover crosshair in display space.
  if (hoverImagePoint !== null) {
    const hoverCss = imageToCss(viewport, hoverImagePoint);
    if (hoverCss !== null) {
      ctx.save();
      ctx.strokeStyle = 'rgba(250, 204, 21, 0.75)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hoverCss.x - 10, hoverCss.y);
      ctx.lineTo(hoverCss.x + 10, hoverCss.y);
      ctx.moveTo(hoverCss.x, hoverCss.y - 10);
      ctx.lineTo(hoverCss.x, hoverCss.y + 10);
      ctx.stroke();
      ctx.restore();
    }
  }
}

/**
 * Renders a pixel-crisp 6x magnifier loupe from the untouched source image
 * without altering image pixels.
 */
export function renderMagnifierLoupe(
  canvas: HTMLCanvasElement,
  cssSize: number,
  source: {
    readonly drawable: ImageBitmap | HTMLImageElement;
    readonly width: number;
    readonly height: number;
  } | null,
  imagePoint: Point2D | null,
  devicePixelRatio: number,
  magnification = 6,
): void {
  const ctx = syncCanvasHiDpi(canvas, cssSize, cssSize, devicePixelRatio);
  if (ctx === null) {
    return;
  }

  ctx.fillStyle = '#182028';
  ctx.fillRect(0, 0, cssSize, cssSize);

  if (source === null || imagePoint === null) {
    ctx.fillStyle = '#94a3b8';
    ctx.font = '12px ui-monospace, Consolas, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('Hover image', cssSize * 0.5, cssSize * 0.5);
    return;
  }

  const sampleSize = Math.max(9, Math.round(cssSize / magnification));
  const rect = computeMagnifierSourceRect(
    imagePoint,
    sampleSize,
    source.width,
    source.height,
  );
  if (rect === null) {
    return;
  }

  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(
    source.drawable,
    rect.x,
    rect.y,
    rect.width,
    rect.height,
    0,
    0,
    cssSize,
    cssSize,
  );

  // Position crosshair exactly at `imagePoint` within the clamped crop rectangle.
  const cx = ((imagePoint.x - rect.x) / rect.width) * cssSize;
  const cy = ((imagePoint.y - rect.y) / rect.height) * cssSize;

  ctx.save();
  ctx.strokeStyle = 'rgba(15, 23, 42, 0.8)';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(cx, 0);
  ctx.lineTo(cx, cssSize);
  ctx.moveTo(0, cy);
  ctx.lineTo(cssSize, cy);
  ctx.stroke();

  ctx.strokeStyle = '#facc15';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(cx, 0);
  ctx.lineTo(cx, cssSize);
  ctx.moveTo(0, cy);
  ctx.lineTo(cssSize, cy);
  ctx.stroke();
  ctx.restore();
}
