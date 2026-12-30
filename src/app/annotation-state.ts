import type { Point2D, Quad } from '../core/types';
import type { StickerSamplingResult } from '../vision/capture';
import { isClockwiseQuad, isConvexQuad } from '../vision/geometry';

export type CubeFaceId = 'front' | 'right' | 'back' | 'left' | 'up' | 'down';

export interface Rect {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

export interface CanvasBounds {
  readonly left: number;
  readonly top: number;
  readonly width: number;
  readonly height: number;
}

export interface ImageSize {
  readonly width: number;
  readonly height: number;
}

export interface FaceQuadValidationSuccess {
  readonly valid: true;
  readonly quad: Quad;
}

export interface FaceQuadValidationFailure {
  readonly valid: false;
  readonly reason: 'incomplete' | 'non_convex' | 'wrong_winding' | 'wrong_start_corner';
  readonly message: string;
}

export type FaceQuadValidationResult =
  | FaceQuadValidationSuccess
  | FaceQuadValidationFailure;

export interface FaceAnnotationRecord {
  readonly source: string;
  readonly points: readonly Point2D[];
  readonly samplingResult: StickerSamplingResult | null;
  readonly statusMessage: string;
  readonly sampleToken: number;
}

export interface SamplingTicket {
  readonly face: CubeFaceId;
  readonly source: string;
  readonly quad: Quad;
  readonly token: number;
}

export const INITIAL_ANNOTATION_STATUS =
  'Mark the four corners in order: top-left, top-right, bottom-right, bottom-left.';

export const READY_TO_SAMPLE_STATUS =
  'Four corners marked. Click "Sample 9 stickers" to measure.';

export const SAMPLED_STATUS =
  'Measured 9 sticker regions. These are raw RGB measurements, not colour classifications.';

/**
 * Computes the rendered rectangle for `content` scaled with `object-fit: contain`
 * inside `container`. Returns `null` for non-positive or non-finite dimensions.
 */
export function computeContainedRect(
  containerWidth: number,
  containerHeight: number,
  contentWidth: number,
  contentHeight: number,
): Rect | null {
  if (
    !Number.isFinite(containerWidth) || containerWidth <= 0 ||
    !Number.isFinite(containerHeight) || containerHeight <= 0 ||
    !Number.isFinite(contentWidth) || contentWidth <= 0 ||
    !Number.isFinite(contentHeight) || contentHeight <= 0
  ) {
    return null;
  }

  const scale = Math.min(containerWidth / contentWidth, containerHeight / contentHeight);
  const width = contentWidth * scale;
  const height = contentHeight * scale;
  const x = (containerWidth - width) / 2;
  const y = (containerHeight - height) / 2;
  return { x, y, width, height };
}

/**
 * Maps a pointer client coordinate inside a `<canvas>` element into source-image
 * pixel coordinates, accounting for both:
 * 1. Any `object-fit: contain` letterboxing of the canvas bitmap within its CSS box.
 * 2. Any letterboxing of the source image inside the canvas bitmap (`imageRect`).
 *
 * Returns `null` when the click falls outside the displayed source image.
 */
export function mapClientPointToImagePoint(params: {
  readonly clientX: number;
  readonly clientY: number;
  readonly canvasBounds: CanvasBounds;
  readonly canvasBitmapSize: ImageSize;
  readonly imageRect: Rect;
  readonly imageSize: ImageSize;
}): Point2D | null {
  const {
    clientX,
    clientY,
    canvasBounds,
    canvasBitmapSize,
    imageRect,
    imageSize,
  } = params;

  const bitmapRect = computeContainedRect(
    canvasBounds.width,
    canvasBounds.height,
    canvasBitmapSize.width,
    canvasBitmapSize.height,
  );
  if (!bitmapRect) return null;

  const localX = clientX - canvasBounds.left;
  const localY = clientY - canvasBounds.top;
  if (
    localX < bitmapRect.x ||
    localX > bitmapRect.x + bitmapRect.width ||
    localY < bitmapRect.y ||
    localY > bitmapRect.y + bitmapRect.height
  ) {
    return null;
  }

  const canvasX = (localX - bitmapRect.x) * (canvasBitmapSize.width / bitmapRect.width);
  const canvasY = (localY - bitmapRect.y) * (canvasBitmapSize.height / bitmapRect.height);

  if (
    imageRect.width <= 0 ||
    imageRect.height <= 0 ||
    imageSize.width <= 0 ||
    imageSize.height <= 0 ||
    canvasX < imageRect.x ||
    canvasX > imageRect.x + imageRect.width ||
    canvasY < imageRect.y ||
    canvasY > imageRect.y + imageRect.height
  ) {
    return null;
  }

  return {
    x: ((canvasX - imageRect.x) / imageRect.width) * imageSize.width,
    y: ((canvasY - imageRect.y) / imageRect.height) * imageSize.height,
  };
}

/**
 * Validates that four manually clicked corners are convex, non-self-intersecting,
 * wound clockwise in image coordinates (+y down), and oriented as TL, TR, BR, BL
 * (without silently reordering points).
 */
export function validateFaceQuad(points: readonly Point2D[]): FaceQuadValidationResult {
  if (points.length !== 4) {
    return {
      valid: false,
      reason: 'incomplete',
      message: 'Mark all four corners in order: top-left, top-right, bottom-right, bottom-left.',
    };
  }

  const quad: Quad = [points[0]!, points[1]!, points[2]!, points[3]!];
  if (!isConvexQuad(quad)) {
    return {
      valid: false,
      reason: 'non_convex',
      message:
        'Corners must form a convex, non-self-intersecting quadrilateral. Clear or undo points and try again.',
    };
  }

  if (!isClockwiseQuad(quad)) {
    return {
      valid: false,
      reason: 'wrong_winding',
      message:
        'Corners appear to be marked counter-clockwise. Clear points and mark them clockwise: top-left, top-right, bottom-right, bottom-left.',
    };
  }

  const [tl, tr, br, bl] = quad;
  const topMidY = (tl.y + tr.y) / 2;
  const bottomMidY = (bl.y + br.y) / 2;
  const leftMidX = (tl.x + bl.x) / 2;
  const rightMidX = (tr.x + br.x) / 2;
  if (!(topMidY < bottomMidY && leftMidX < rightMidX)) {
    return {
      valid: false,
      reason: 'wrong_start_corner',
      message:
        'Start at the top-left corner and continue clockwise: top-left, top-right, bottom-right, bottom-left.',
    };
  }

  return { valid: true, quad };
}

/**
 * Isolated per-face annotation state store. Ensures switching, retaking, undoing,
 * clearing, and stale async completions cannot leak points, measurements, or statuses
 * across faces.
 */
export class FaceAnnotationStore {
  private readonly records = new Map<CubeFaceId, FaceAnnotationRecord>();
  private nextSampleToken = 1;

  get size(): number {
    return this.records.size;
  }

  has(face: CubeFaceId): boolean {
    return this.records.has(face);
  }

  get(face: CubeFaceId): FaceAnnotationRecord | null {
    return this.records.get(face) ?? null;
  }

  getFirstUncaptured(order: readonly CubeFaceId[]): CubeFaceId | null {
    return order.find((face) => !this.records.has(face)) ?? null;
  }

  setCapture(face: CubeFaceId, source: string): FaceAnnotationRecord {
    const record: FaceAnnotationRecord = {
      source,
      points: [],
      samplingResult: null,
      statusMessage: INITIAL_ANNOTATION_STATUS,
      sampleToken: this.allocateToken(),
    };
    this.records.set(face, record);
    return record;
  }

  addPoint(face: CubeFaceId, expectedSource: string, point: Point2D): FaceAnnotationRecord | null {
    const record = this.records.get(face);
    if (!record || record.source !== expectedSource || record.points.length >= 4) {
      return null;
    }

    const points = [...record.points, { x: point.x, y: point.y }];
    const updated: FaceAnnotationRecord = {
      source: record.source,
      points,
      samplingResult: null,
      statusMessage:
        points.length === 4
          ? READY_TO_SAMPLE_STATUS
          : `Corner ${points.length} recorded. Continue clockwise: top-left, top-right, bottom-right, bottom-left.`,
      sampleToken: this.allocateToken(),
    };
    this.records.set(face, updated);
    return updated;
  }

  undoPoint(face: CubeFaceId): FaceAnnotationRecord | null {
    const record = this.records.get(face);
    if (!record || record.points.length === 0) {
      return null;
    }

    const points = record.points.slice(0, -1);
    const updated: FaceAnnotationRecord = {
      source: record.source,
      points,
      samplingResult: null,
      statusMessage:
        points.length === 0
          ? INITIAL_ANNOTATION_STATUS
          : `Removed last corner. ${points.length} of 4 corners marked.`,
      sampleToken: this.allocateToken(),
    };
    this.records.set(face, updated);
    return updated;
  }

  clearPoints(face: CubeFaceId): FaceAnnotationRecord | null {
    const record = this.records.get(face);
    if (!record) {
      return null;
    }

    const updated: FaceAnnotationRecord = {
      source: record.source,
      points: [],
      samplingResult: null,
      statusMessage: INITIAL_ANNOTATION_STATUS,
      sampleToken: this.allocateToken(),
    };
    this.records.set(face, updated);
    return updated;
  }

  setValidationFailure(face: CubeFaceId, message: string): FaceAnnotationRecord | null {
    const record = this.records.get(face);
    if (!record) {
      return null;
    }

    const updated: FaceAnnotationRecord = {
      source: record.source,
      points: record.points,
      samplingResult: null,
      statusMessage: message,
      sampleToken: this.allocateToken(),
    };
    this.records.set(face, updated);
    return updated;
  }

  beginSampling(face: CubeFaceId, quad: Quad): SamplingTicket | null {
    const record = this.records.get(face);
    if (!record || record.points.length !== 4) {
      return null;
    }

    const token = this.allocateToken();
    this.records.set(face, {
      source: record.source,
      points: record.points,
      samplingResult: null,
      statusMessage: 'Sampling nine sticker regions…',
      sampleToken: token,
    });
    return {
      face,
      source: record.source,
      quad: [quad[0], quad[1], quad[2], quad[3]],
      token,
    };
  }

  commitSamplingResult(ticket: SamplingTicket, result: StickerSamplingResult): boolean {
    const record = this.records.get(ticket.face);
    if (!record || record.source !== ticket.source || record.sampleToken !== ticket.token) {
      return false;
    }

    if (result.status !== 'sampled') {
      this.records.set(ticket.face, {
        source: record.source,
        points: record.points,
        samplingResult: null,
        statusMessage:
          result.message ?? 'Could not sample all nine stickers. Adjust the corners and try again.',
        sampleToken: record.sampleToken,
      });
      return true;
    }

    this.records.set(ticket.face, {
      source: record.source,
      points: record.points,
      samplingResult: result,
      statusMessage: SAMPLED_STATUS,
      sampleToken: record.sampleToken,
    });
    return true;
  }

  commitSamplingError(ticket: SamplingTicket, message: string): boolean {
    const record = this.records.get(ticket.face);
    if (!record || record.source !== ticket.source || record.sampleToken !== ticket.token) {
      return false;
    }

    this.records.set(ticket.face, {
      source: record.source,
      points: record.points,
      samplingResult: null,
      statusMessage: message,
      sampleToken: record.sampleToken,
    });
    return true;
  }

  resetAll(): void {
    this.records.clear();
    this.nextSampleToken += 1;
  }

  private allocateToken(): number {
    const token = this.nextSampleToken;
    this.nextSampleToken += 1;
    return token;
  }
}
