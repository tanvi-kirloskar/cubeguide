import type { ColorSample, Point2D, Quad, TimestampMs } from '../core/types';
import type { StickerSamplingResult } from '../vision/capture';
import { isClockwiseQuad, isConvexQuad } from '../vision/geometry';

export type CubeFaceId = 'front' | 'right' | 'back' | 'left' | 'up' | 'down';

export type FaceReadiness = 'empty' | 'captured' | 'sampled';

/** Canonical Singmaster face order for snapshot export and downstream reconstruction. */
export const CANONICAL_FACE_ORDER: readonly CubeFaceId[] = [
  'up',
  'right',
  'front',
  'down',
  'left',
  'back',
];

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
  readonly fromSuggestion: boolean;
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

export interface SampledFaceSnapshot {
  readonly face: CubeFaceId;
  readonly timestampMs: TimestampMs;
  readonly quad: Quad;
  readonly samples: readonly ColorSample[];
}

export type SixFaceScanSnapshot =
  | {
      readonly complete: false;
      readonly capturedCount: number;
      readonly sampledCount: number;
      readonly missingFaces: readonly CubeFaceId[];
      readonly faces: null;
    }
  | {
      readonly complete: true;
      readonly capturedCount: 6;
      readonly sampledCount: 6;
      readonly missingFaces: readonly [];
      readonly faces: readonly SampledFaceSnapshot[];
    };

export const INITIAL_ANNOTATION_STATUS =
  'Mark the four corners in order: top-left, top-right, bottom-right, bottom-left.';

export const SUGGESTED_CORNERS_STATUS =
  'Suggested corners from live detection — verify and adjust before sampling.';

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
 * Scores how closely a clockwise quad `[p0, p1, p2, p3]` aligns with an upright
 * `[TL, TR, BR, BL]` orientation by projecting corners onto `[(-1,-1), (1,-1), (1,1), (-1,1)]`.
 */
function uprightOrientationScore(quad: Quad): number {
  const [p0, p1, p2, p3] = quad;
  return (
    (-p0.x - p0.y) +
    (p1.x - p1.y) +
    (p2.x + p2.y) +
    (-p3.x + p3.y)
  );
}

/**
 * Cyclically rotates a clockwise detector-suggested quad so the corner closest to
 * upright top-left becomes index 0 (`1: TL -> 2: TR -> 3: BR -> 4: BL`), without
 * reversing winding order. Returns `null` if the quad is not convex and clockwise.
 */
export function alignSuggestedQuadTopLeft(quad: Quad): Quad | null {
  if (!isConvexQuad(quad) || !isClockwiseQuad(quad)) {
    return null;
  }

  let bestQuad: Quad = quad;
  let bestScore = uprightOrientationScore(quad);
  for (let shift = 1; shift < 4; shift += 1) {
    const candidate: Quad = [
      quad[shift]!,
      quad[(shift + 1) % 4]!,
      quad[(shift + 2) % 4]!,
      quad[(shift + 3) % 4]!,
    ];
    const score = uprightOrientationScore(candidate);
    if (score > bestScore) {
      bestScore = score;
      bestQuad = candidate;
    }
  }
  return bestQuad;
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

  // Require the supplied order [p0, p1, p2, p3] to strictly beat all rotated starts
  // (catches even slight 2° CCW-tilted [TR, BR, BL, TL] quads).
  const currentScore = uprightOrientationScore(quad);
  for (let shift = 1; shift < 4; shift += 1) {
    const rotated: Quad = [
      quad[shift]!,
      quad[(shift + 1) % 4]!,
      quad[(shift + 2) % 4]!,
      quad[(shift + 3) % 4]!,
    ];
    if (uprightOrientationScore(rotated) >= currentScore) {
      return {
        valid: false,
        reason: 'wrong_start_corner',
        message:
          'Start at the top-left corner and continue clockwise: top-left, top-right, bottom-right, bottom-left.',
      };
    }
  }

  return { valid: true, quad };
}

/**
 * Scales a `Quad` from one pixel coordinate space to another.
 * Returns `null` when dimensions are non-positive or non-finite.
 */
export function scaleQuad(
  quad: Quad,
  fromSize: ImageSize,
  toSize: ImageSize,
): Quad | null {
  if (
    !Number.isFinite(fromSize.width) || fromSize.width <= 0 ||
    !Number.isFinite(fromSize.height) || fromSize.height <= 0 ||
    !Number.isFinite(toSize.width) || toSize.width <= 0 ||
    !Number.isFinite(toSize.height) || toSize.height <= 0
  ) {
    return null;
  }

  const sx = toSize.width / fromSize.width;
  const sy = toSize.height / fromSize.height;
  return [
    { x: quad[0].x * sx, y: quad[0].y * sy },
    { x: quad[1].x * sx, y: quad[1].y * sy },
    { x: quad[2].x * sx, y: quad[2].y * sy },
    { x: quad[3].x * sx, y: quad[3].y * sy },
  ];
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

  get capturedCount(): number {
    return this.records.size;
  }

  get sampledCount(): number {
    let count = 0;
    for (const record of this.records.values()) {
      if (record.samplingResult?.status === 'sampled' && record.samplingResult.samples.length === 9) {
        count += 1;
      }
    }
    return count;
  }

  has(face: CubeFaceId): boolean {
    return this.records.has(face);
  }

  get(face: CubeFaceId): FaceAnnotationRecord | null {
    return this.records.get(face) ?? null;
  }

  getReadiness(face: CubeFaceId): FaceReadiness {
    const record = this.records.get(face);
    if (!record) return 'empty';
    if (record.samplingResult?.status === 'sampled' && record.samplingResult.samples.length === 9) {
      return 'sampled';
    }
    return 'captured';
  }

  getFirstUncaptured(order: readonly CubeFaceId[]): CubeFaceId | null {
    return order.find((face) => !this.records.has(face)) ?? null;
  }

  setCapture(
    face: CubeFaceId,
    source: string,
    suggestedQuad?: Quad | null,
    imageBounds?: ImageSize,
  ): FaceAnnotationRecord {
    const alignedSuggestion =
      suggestedQuad !== undefined && suggestedQuad !== null
        ? alignSuggestedQuadTopLeft(suggestedQuad)
        : null;
    const suggestionValidation =
      alignedSuggestion !== null ? validateFaceQuad(alignedSuggestion) : null;
    const withinBounds =
      suggestionValidation !== null &&
      suggestionValidation.valid &&
      (imageBounds === undefined ||
        suggestionValidation.quad.every(
          (p) =>
            p.x >= 0 &&
            p.x <= imageBounds.width &&
            p.y >= 0 &&
            p.y <= imageBounds.height,
        ));
    const useSuggestion = suggestionValidation !== null && suggestionValidation.valid && withinBounds;

    const record: FaceAnnotationRecord = {
      source,
      points: useSuggestion ? suggestionValidation.quad.map((p) => ({ x: p.x, y: p.y })) : [],
      fromSuggestion: useSuggestion,
      samplingResult: null,
      statusMessage: useSuggestion ? SUGGESTED_CORNERS_STATUS : INITIAL_ANNOTATION_STATUS,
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
      fromSuggestion: false,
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
      fromSuggestion: false,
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
      fromSuggestion: false,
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
      fromSuggestion: false,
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
      fromSuggestion: record.fromSuggestion,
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
        fromSuggestion: record.fromSuggestion,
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
      fromSuggestion: record.fromSuggestion,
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
      fromSuggestion: record.fromSuggestion,
      samplingResult: null,
      statusMessage: message,
      sampleToken: record.sampleToken,
    });
    return true;
  }

  /**
   * Builds an immutable in-memory six-face raw RGB scan snapshot in canonical
   * Singmaster order (`U, R, F, D, L, B`). Refuses incomplete scans cleanly.
   */
  buildSixFaceScanSnapshot(): SixFaceScanSnapshot {
    const missingFaces: CubeFaceId[] = [];
    for (const face of CANONICAL_FACE_ORDER) {
      if (this.getReadiness(face) !== 'sampled') {
        missingFaces.push(face);
      }
    }

    if (missingFaces.length > 0) {
      return Object.freeze({
        complete: false as const,
        capturedCount: this.capturedCount,
        sampledCount: this.sampledCount,
        missingFaces: Object.freeze([...missingFaces]),
        faces: null,
      });
    }

    const faces: SampledFaceSnapshot[] = CANONICAL_FACE_ORDER.map((face) => {
      const record = this.records.get(face)!;
      const result = record.samplingResult!;
      const p = record.points;
      const quad: Quad = Object.freeze([
        Object.freeze({ x: p[0]!.x, y: p[0]!.y }),
        Object.freeze({ x: p[1]!.x, y: p[1]!.y }),
        Object.freeze({ x: p[2]!.x, y: p[2]!.y }),
        Object.freeze({ x: p[3]!.x, y: p[3]!.y }),
      ] as const);
      const samples: readonly ColorSample[] = Object.freeze(
        result.samples.map((s) => {
          const clonedRegion: Quad | undefined = s.sourceRegion
            ? (Object.freeze([
                Object.freeze({ x: s.sourceRegion[0].x, y: s.sourceRegion[0].y }),
                Object.freeze({ x: s.sourceRegion[1].x, y: s.sourceRegion[1].y }),
                Object.freeze({ x: s.sourceRegion[2].x, y: s.sourceRegion[2].y }),
                Object.freeze({ x: s.sourceRegion[3].x, y: s.sourceRegion[3].y }),
              ] as const) as Quad)
            : undefined;
          return Object.freeze({
            ...s,
            rgb: Object.freeze({ r: s.rgb.r, g: s.rgb.g, b: s.rgb.b }),
            ...(s.lab !== undefined ? { lab: Object.freeze({ l: s.lab.l, a: s.lab.a, b: s.lab.b }) } : {}),
            ...(clonedRegion !== undefined ? { sourceRegion: clonedRegion } : {}),
          });
        }),
      );
      return Object.freeze({
        face,
        timestampMs: result.samples[0]!.timestampMs,
        quad,
        samples,
      });
    });

    return Object.freeze({
      complete: true as const,
      capturedCount: 6 as const,
      sampledCount: 6 as const,
      missingFaces: Object.freeze([] as const),
      faces: Object.freeze(faces),
    });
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
