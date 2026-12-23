import type { Point2D, Quad } from '../../src/core/types';
import {
  isFiniteNumber,
  validatePoint2D,
  type ValidationResult,
} from '../../src/core/validation';
import {
  distance2D,
  estimateCellWidthFromQuad,
  isClockwiseQuad,
  isConvexQuad,
  projectStickerCenters,
} from '../../src/vision/geometry';

/** Evaluation track identifier — kept strictly separated in all reports. */
export type EvaluationTrack = 'S' | 'P' | 'R';

/**
 * Explicit visibility state for every annotated corner (0..3) and tile centre (0..8).
 * Never invent coordinates for fully occluded points — store `point: null`.
 */
export type PointVisibility = 'visible' | 'partially_occluded' | 'occluded';

/** Single annotated corner or sticker centre with explicit visibility state. */
export interface AnnotatedPoint {
  readonly index: number;
  readonly visibility: PointVisibility;
  /** Must be null when visibility === 'occluded'; must be a valid Point2D otherwise. */
  readonly point: Point2D | null;
}

/** Complete E1 annotation record for one image or frame. */
export interface AnnotationRecord {
  readonly id: string;
  readonly track: EvaluationTrack;
  readonly conditionGroup: string;
  readonly imageWidth: number;
  readonly imageHeight: number;
  readonly isCubePresent: boolean;
  /** Null when isCubePresent === false; otherwise exactly 4 corners (0..3). */
  readonly corners: readonly [
    AnnotatedPoint,
    AnnotatedPoint,
    AnnotatedPoint,
    AnnotatedPoint,
  ] | null;
  /** Null when isCubePresent === false or centres are unannotated; otherwise 9 centres (0..8). */
  readonly stickerCenters: readonly [
    AnnotatedPoint,
    AnnotatedPoint,
    AnnotatedPoint,
    AnnotatedPoint,
    AnnotatedPoint,
    AnnotatedPoint,
    AnnotatedPoint,
    AnnotatedPoint,
    AnnotatedPoint,
  ] | null;
  readonly notes?: string;
}

/** Result of the non-definitive homography reprojection QA diagnostic. */
export type HomographyQAStatus =
  | 'ok'
  | 'needs_review'
  | 'not_applicable_negative'
  | 'not_applicable_occluded_corner'
  | 'not_applicable_insufficient_centers'
  | 'invalid_quad_geometry';

export interface HomographyQAResult {
  readonly status: HomographyQAStatus;
  /** True only when residual exceeds the caller's configurable review threshold. */
  readonly needsReview: boolean;
  readonly reviewThresholdRatio: number;
  readonly visibleCentersChecked: number;
  readonly meanResidualRatio: number | null;
  readonly maxResidualRatio: number | null;
  readonly perCenterResidualRatio: readonly (number | null)[];
  readonly message: string;
}

const VALID_TRACKS: ReadonlySet<EvaluationTrack> = new Set(['S', 'P', 'R']);
const VALID_VISIBILITIES: ReadonlySet<PointVisibility> = new Set([
  'visible',
  'partially_occluded',
  'occluded',
]);

/** Default configurable QA review threshold (6% of cell width — within the 5%–8% guideline). */
export const DEFAULT_HOMOGRAPHY_QA_THRESHOLD_RATIO = 0.06;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

export function validateAnnotatedPoint(
  input: unknown,
  expectedIndex: number,
  label: string,
): ValidationResult<AnnotatedPoint> {
  if (!isRecord(input)) {
    return { ok: false, errors: [`${label}[${expectedIndex}] must be an object.`] };
  }

  const errors: string[] = [];
  if (input.index !== expectedIndex) {
    errors.push(`${label}[${expectedIndex}].index must be ${expectedIndex}.`);
  }

  const visibility = input.visibility;
  if (
    typeof visibility !== 'string' ||
    !VALID_VISIBILITIES.has(visibility as PointVisibility)
  ) {
    errors.push(`${label}[${expectedIndex}].visibility is invalid.`);
  }

  let point: Point2D | null = null;
  if (visibility === 'occluded') {
    if (input.point !== null) {
      errors.push(
        `${label}[${expectedIndex}].point must be null when visibility is "occluded" (do not invent hidden coordinates).`,
      );
    }
  } else if (
    visibility === 'visible' ||
    visibility === 'partially_occluded'
  ) {
    const pointResult = validatePoint2D(input.point);
    if (!pointResult.ok) {
      for (const message of pointResult.errors) {
        errors.push(`${label}[${expectedIndex}].point: ${message}`);
      }
    } else {
      point = pointResult.value;
    }
  }

  if (errors.length > 0) {
    return { ok: false, errors };
  }

  return {
    ok: true,
    value: {
      index: expectedIndex,
      visibility: visibility as PointVisibility,
      point,
    },
  };
}

export function validateAnnotationRecord(
  input: unknown,
): ValidationResult<AnnotationRecord> {
  if (!isRecord(input)) {
    return { ok: false, errors: ['AnnotationRecord must be an object.'] };
  }

  const errors: string[] = [];
  if (typeof input.id !== 'string' || input.id.trim().length === 0) {
    errors.push('AnnotationRecord.id must be a non-empty string.');
  }
  if (typeof input.track !== 'string' || !VALID_TRACKS.has(input.track as EvaluationTrack)) {
    errors.push('AnnotationRecord.track must be "S", "P", or "R".');
  }
  if (typeof input.conditionGroup !== 'string' || input.conditionGroup.trim().length === 0) {
    errors.push('AnnotationRecord.conditionGroup must be a non-empty string.');
  }
  if (!isFiniteNumber(input.imageWidth) || input.imageWidth <= 0) {
    errors.push('AnnotationRecord.imageWidth must be a positive finite number.');
  }
  if (!isFiniteNumber(input.imageHeight) || input.imageHeight <= 0) {
    errors.push('AnnotationRecord.imageHeight must be a positive finite number.');
  }
  if (typeof input.isCubePresent !== 'boolean') {
    errors.push('AnnotationRecord.isCubePresent must be a boolean.');
  }

  let corners: AnnotationRecord['corners'] = null;
  if (input.corners === null) {
    if (input.isCubePresent === true) {
      errors.push('AnnotationRecord.corners cannot be null when isCubePresent is true.');
    }
  } else if (!Array.isArray(input.corners) || input.corners.length !== 4) {
    errors.push('AnnotationRecord.corners must be null or an array of exactly 4 AnnotatedPoints.');
  } else {
    const validated: AnnotatedPoint[] = [];
    for (let i = 0; i < 4; i += 1) {
      const res = validateAnnotatedPoint(input.corners[i], i, 'corners');
      if (!res.ok) {
        errors.push(...res.errors);
      } else {
        validated.push(res.value);
      }
    }
    if (validated.length === 4) {
      corners = [validated[0]!, validated[1]!, validated[2]!, validated[3]!];
    }
  }

  let stickerCenters: AnnotationRecord['stickerCenters'] = null;
  if (input.stickerCenters !== null && input.stickerCenters !== undefined) {
    if (!Array.isArray(input.stickerCenters) || input.stickerCenters.length !== 9) {
      errors.push(
        'AnnotationRecord.stickerCenters must be null or an array of exactly 9 AnnotatedPoints.',
      );
    } else {
      const validated: AnnotatedPoint[] = [];
      for (let i = 0; i < 9; i += 1) {
        const res = validateAnnotatedPoint(
          input.stickerCenters[i],
          i,
          'stickerCenters',
        );
        if (!res.ok) {
          errors.push(...res.errors);
        } else {
          validated.push(res.value);
        }
      }
      if (validated.length === 9) {
        stickerCenters = [
          validated[0]!,
          validated[1]!,
          validated[2]!,
          validated[3]!,
          validated[4]!,
          validated[5]!,
          validated[6]!,
          validated[7]!,
          validated[8]!,
        ];
      }
    }
  }

  if (input.isCubePresent === false && (corners !== null || stickerCenters !== null)) {
    errors.push('Negative frames (isCubePresent === false) must have null corners and stickerCenters.');
  }

  if (input.notes !== undefined && typeof input.notes !== 'string') {
    errors.push('AnnotationRecord.notes must be a string when provided.');
  }

  if (errors.length > 0) {
    return { ok: false, errors };
  }

  return {
    ok: true,
    value: {
      id: input.id as string,
      track: input.track as EvaluationTrack,
      conditionGroup: input.conditionGroup as string,
      imageWidth: input.imageWidth as number,
      imageHeight: input.imageHeight as number,
      isCubePresent: input.isCubePresent as boolean,
      corners,
      stickerCenters,
      ...(input.notes !== undefined ? { notes: input.notes as string } : {}),
    },
  };
}

/** Extracts a full 4-corner `Quad` only when all 4 corners are non-null (not occluded). */
export function extractCompleteQuad(record: AnnotationRecord): Quad | null {
  if (record.corners === null) {
    return null;
  }
  const [c0, c1, c2, c3] = record.corners;
  if (
    c0.point === null ||
    c1.point === null ||
    c2.point === null ||
    c3.point === null
  ) {
    return null;
  }
  return [c0.point, c1.point, c2.point, c3.point];
}

/**
 * Runs the homography reprojection QA diagnostic on an annotation record.
 *
 * IMPORTANT: This is an internal consistency diagnostic only — NOT definitive
 * proof that an annotation is correct. Exceeding `reviewThresholdRatio` sets
 * `needsReview: true` for human inspection; it never auto-rejects data.
 */
export function runHomographyQA(
  record: AnnotationRecord,
  options?: { readonly reviewThresholdRatio?: number; readonly minVisibleCenters?: number },
): HomographyQAResult {
  const reviewThresholdRatio =
    options?.reviewThresholdRatio ?? DEFAULT_HOMOGRAPHY_QA_THRESHOLD_RATIO;
  const minVisibleCenters = options?.minVisibleCenters ?? 5;

  if (!record.isCubePresent || record.corners === null) {
    return {
      status: 'not_applicable_negative',
      needsReview: false,
      reviewThresholdRatio,
      visibleCentersChecked: 0,
      meanResidualRatio: null,
      maxResidualRatio: null,
      perCenterResidualRatio: [],
      message: 'Negative frame (no cube present).',
    };
  }

  const quad = extractCompleteQuad(record);
  if (quad === null) {
    return {
      status: 'not_applicable_occluded_corner',
      needsReview: false,
      reviewThresholdRatio,
      visibleCentersChecked: 0,
      meanResidualRatio: null,
      maxResidualRatio: null,
      perCenterResidualRatio: [],
      message: 'Skipped: one or more corners are occluded (null).',
    };
  }

  if (!isConvexQuad(quad) || !isClockwiseQuad(quad)) {
    return {
      status: 'invalid_quad_geometry',
      needsReview: true,
      reviewThresholdRatio,
      visibleCentersChecked: 0,
      meanResidualRatio: null,
      maxResidualRatio: null,
      perCenterResidualRatio: [],
      message: 'Annotated corners are not strictly convex clockwise.',
    };
  }

  if (record.stickerCenters === null) {
    return {
      status: 'not_applicable_insufficient_centers',
      needsReview: false,
      reviewThresholdRatio,
      visibleCentersChecked: 0,
      meanResidualRatio: null,
      maxResidualRatio: null,
      perCenterResidualRatio: [],
      message: 'No sticker centres annotated.',
    };
  }

  const cellWidth = estimateCellWidthFromQuad(quad);
  const projected = projectStickerCenters(quad);
  const perCenterResidualRatio: (number | null)[] = [];
  const residuals: number[] = [];

  for (let i = 0; i < 9; i += 1) {
    const annotated = record.stickerCenters[i]!;
    if (annotated.visibility !== 'visible' || annotated.point === null) {
      perCenterResidualRatio.push(null);
      continue;
    }
    const residualRatio = distance2D(projected[i]!, annotated.point) / cellWidth;
    perCenterResidualRatio.push(residualRatio);
    residuals.push(residualRatio);
  }

  if (residuals.length < minVisibleCenters) {
    return {
      status: 'not_applicable_insufficient_centers',
      needsReview: false,
      reviewThresholdRatio,
      visibleCentersChecked: residuals.length,
      meanResidualRatio: null,
      maxResidualRatio: null,
      perCenterResidualRatio,
      message: `Only ${residuals.length} visible sticker centres (minimum ${minVisibleCenters} required for QA check).`,
    };
  }

  const meanResidualRatio =
    residuals.reduce((acc, v) => acc + v, 0) / residuals.length;
  const maxResidualRatio = Math.max(...residuals);
  const needsReview = maxResidualRatio > reviewThresholdRatio;

  return {
    status: needsReview ? 'needs_review' : 'ok',
    needsReview,
    reviewThresholdRatio,
    visibleCentersChecked: residuals.length,
    meanResidualRatio,
    maxResidualRatio,
    perCenterResidualRatio,
    message: needsReview
      ? `Max reprojection residual (${(maxResidualRatio * 100).toFixed(2)}%) exceeds review threshold (${(reviewThresholdRatio * 100).toFixed(2)}%).`
      : `Internal consistency within review threshold (${(maxResidualRatio * 100).toFixed(2)}% <= ${(reviewThresholdRatio * 100).toFixed(2)}%). Diagnostic only.`,
  };
}
