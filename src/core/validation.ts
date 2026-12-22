import type {
  CIELabColor,
  ClassificationStatus,
  ColorClassificationResult,
  ColorSample,
  CubeColorLabel,
  DetectionResult,
  DetectionStatus,
  NormalizedConfidence,
  Point2D,
  Quad,
  RGBColor,
  TimestampMs,
  TrackingResult,
  TrackingStatus,
} from './types';

/**
 * Discriminated result returned by all runtime contract validators.
 * TypeScript types are erased at runtime, so boundaries ingesting fixtures,
 * JSON annotations, or live camera outputs should validate explicitly.
 */
export type ValidationResult<T> =
  | { readonly ok: true; readonly value: T }
  | { readonly ok: false; readonly errors: readonly string[] };

const DETECTION_STATUSES: ReadonlySet<DetectionStatus> = new Set([
  'detected',
  'not_detected',
  'low_confidence',
  'error',
]);

const TRACKING_STATUSES: ReadonlySet<TrackingStatus> = new Set([
  'idle',
  'tracking',
  'reacquiring',
  'lost',
  'error',
]);

const CLASSIFICATION_STATUSES: ReadonlySet<ClassificationStatus> = new Set([
  'classified',
  'low_confidence',
  'ambiguous',
  'uncalibrated',
  'error',
]);

const CUBE_COLOR_LABELS: ReadonlySet<CubeColorLabel> = new Set([
  'white',
  'yellow',
  'red',
  'orange',
  'green',
  'blue',
  'unknown',
]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function fail<T>(errors: readonly string[]): ValidationResult<T> {
  return { ok: false, errors };
}

function succeed<T>(value: T): ValidationResult<T> {
  return { ok: true, value };
}

export function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

export function isValidTimestampMs(value: unknown): value is TimestampMs {
  return isFiniteNumber(value) && value >= 0;
}

export function isValidConfidence(value: unknown): value is NormalizedConfidence {
  return isFiniteNumber(value) && value >= 0 && value <= 1;
}

export function isValidRGBChannel(value: unknown): value is number {
  return isFiniteNumber(value) && value >= 0 && value <= 255;
}

export function isValidStickerIndex(value: unknown): value is number {
  return (
    typeof value === 'number' &&
    Number.isInteger(value) &&
    value >= 0 &&
    value <= 8
  );
}

function isNonNegativeInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0;
}

function validateOptionalNonNegativeNumber(
  record: Record<string, unknown>,
  key: string,
  errors: string[],
): void {
  if (key in record && record[key] !== undefined) {
    if (!isFiniteNumber(record[key]) || record[key] < 0) {
      errors.push(`${key} must be a finite non-negative number.`);
    }
  }
}

function validateOptionalNonNegativeInteger(
  record: Record<string, unknown>,
  key: string,
  errors: string[],
): void {
  if (key in record && record[key] !== undefined) {
    if (!isNonNegativeInteger(record[key])) {
      errors.push(`${key} must be a non-negative integer.`);
    }
  }
}

function validateOptionalString(
  record: Record<string, unknown>,
  key: string,
  errors: string[],
): void {
  if (key in record && record[key] !== undefined && typeof record[key] !== 'string') {
    errors.push(`${key} must be a string.`);
  }
}

export function validatePoint2D(input: unknown): ValidationResult<Point2D> {
  if (!isRecord(input)) {
    return fail(['Point2D must be an object with numeric x and y fields.']);
  }

  const errors: string[] = [];
  if (!isFiniteNumber(input.x)) {
    errors.push('Point2D.x must be a finite number.');
  }
  if (!isFiniteNumber(input.y)) {
    errors.push('Point2D.y must be a finite number.');
  }

  if (errors.length > 0) {
    return fail(errors);
  }

  return succeed({ x: input.x as number, y: input.y as number });
}

export function validateQuad(input: unknown): ValidationResult<Quad> {
  if (!Array.isArray(input)) {
    return fail(['Quad must be an array of exactly four Point2D corners.']);
  }

  if (input.length !== 4) {
    return fail([`Quad must contain exactly 4 corners, received ${input.length}.`]);
  }

  const errors: string[] = [];
  const corners: Point2D[] = [];

  for (let i = 0; i < input.length; i += 1) {
    const result = validatePoint2D(input[i]);
    if (!result.ok) {
      for (const message of result.errors) {
        errors.push(`corner[${i}]: ${message}`);
      }
    } else {
      corners.push(result.value);
    }
  }

  if (errors.length > 0) {
    return fail(errors);
  }

  return succeed([corners[0]!, corners[1]!, corners[2]!, corners[3]!]);
}

export function validateRGBColor(input: unknown): ValidationResult<RGBColor> {
  if (!isRecord(input)) {
    return fail(['RGBColor must be an object with numeric r, g, and b fields.']);
  }

  const errors: string[] = [];
  if (!isValidRGBChannel(input.r)) {
    errors.push('RGBColor.r must be a finite number in [0, 255].');
  }
  if (!isValidRGBChannel(input.g)) {
    errors.push('RGBColor.g must be a finite number in [0, 255].');
  }
  if (!isValidRGBChannel(input.b)) {
    errors.push('RGBColor.b must be a finite number in [0, 255].');
  }

  if (errors.length > 0) {
    return fail(errors);
  }

  return succeed({
    r: input.r as number,
    g: input.g as number,
    b: input.b as number,
  });
}

export function validateCIELabColor(input: unknown): ValidationResult<CIELabColor> {
  if (!isRecord(input)) {
    return fail(['CIELabColor must be an object with numeric l, a, and b fields.']);
  }

  const errors: string[] = [];
  if (!isFiniteNumber(input.l) || input.l < 0 || input.l > 100) {
    errors.push('CIELabColor.l must be a finite number in [0, 100].');
  }
  if (!isFiniteNumber(input.a)) {
    errors.push('CIELabColor.a must be a finite number.');
  }
  if (!isFiniteNumber(input.b)) {
    errors.push('CIELabColor.b must be a finite number.');
  }

  if (errors.length > 0) {
    return fail(errors);
  }

  return succeed({
    l: input.l as number,
    a: input.a as number,
    b: input.b as number,
  });
}

export function validateDetectionResult(
  input: unknown,
): ValidationResult<DetectionResult> {
  if (!isRecord(input)) {
    return fail(['DetectionResult must be an object.']);
  }

  const errors: string[] = [];

  if (
    typeof input.status !== 'string' ||
    !DETECTION_STATUSES.has(input.status as DetectionStatus)
  ) {
    errors.push('DetectionResult.status is not a valid DetectionStatus.');
  }

  if (!isValidTimestampMs(input.timestampMs)) {
    errors.push('DetectionResult.timestampMs must be a finite non-negative number.');
  }

  if (!isValidConfidence(input.confidence)) {
    errors.push('DetectionResult.confidence must be a finite number in [0, 1].');
  }

  let validatedQuad: Quad | null = null;
  if (input.quad === null) {
    if (input.status === 'detected') {
      errors.push('DetectionResult.quad cannot be null when status is "detected".');
    }
  } else {
    const quadResult = validateQuad(input.quad);
    if (!quadResult.ok) {
      for (const message of quadResult.errors) {
        errors.push(`DetectionResult.quad: ${message}`);
      }
    } else {
      validatedQuad = quadResult.value;
    }
  }

  validateOptionalNonNegativeInteger(input, 'frameIndex', errors);
  validateOptionalNonNegativeNumber(input, 'latencyMs', errors);
  validateOptionalString(input, 'sourceId', errors);
  validateOptionalString(input, 'message', errors);

  if (errors.length > 0) {
    return fail(errors);
  }

  return succeed({
    status: input.status as DetectionStatus,
    timestampMs: input.timestampMs as TimestampMs,
    quad: validatedQuad,
    confidence: input.confidence as NormalizedConfidence,
    ...(input.frameIndex !== undefined ? { frameIndex: input.frameIndex as number } : {}),
    ...(input.latencyMs !== undefined ? { latencyMs: input.latencyMs as number } : {}),
    ...(input.sourceId !== undefined ? { sourceId: input.sourceId as string } : {}),
    ...(input.message !== undefined ? { message: input.message as string } : {}),
  });
}

export function validateTrackingResult(
  input: unknown,
): ValidationResult<TrackingResult> {
  if (!isRecord(input)) {
    return fail(['TrackingResult must be an object.']);
  }

  const errors: string[] = [];

  if (
    typeof input.status !== 'string' ||
    !TRACKING_STATUSES.has(input.status as TrackingStatus)
  ) {
    errors.push('TrackingResult.status is not a valid TrackingStatus.');
  }

  if (!isValidTimestampMs(input.timestampMs)) {
    errors.push('TrackingResult.timestampMs must be a finite non-negative number.');
  }

  if (!isValidConfidence(input.confidence)) {
    errors.push('TrackingResult.confidence must be a finite number in [0, 1].');
  }

  let validatedQuad: Quad | null = null;
  if (input.quad === null) {
    if (input.status === 'tracking') {
      errors.push('TrackingResult.quad cannot be null when status is "tracking".');
    }
  } else {
    const quadResult = validateQuad(input.quad);
    if (!quadResult.ok) {
      for (const message of quadResult.errors) {
        errors.push(`TrackingResult.quad: ${message}`);
      }
    } else {
      validatedQuad = quadResult.value;
    }
  }

  validateOptionalString(input, 'trackId', errors);
  validateOptionalNonNegativeInteger(input, 'consecutiveTrackedFrames', errors);
  validateOptionalNonNegativeInteger(input, 'consecutiveLostFrames', errors);
  validateOptionalNonNegativeNumber(input, 'latencyMs', errors);
  validateOptionalString(input, 'message', errors);

  if (errors.length > 0) {
    return fail(errors);
  }

  return succeed({
    status: input.status as TrackingStatus,
    timestampMs: input.timestampMs as TimestampMs,
    quad: validatedQuad,
    confidence: input.confidence as NormalizedConfidence,
    ...(input.trackId !== undefined ? { trackId: input.trackId as string } : {}),
    ...(input.consecutiveTrackedFrames !== undefined
      ? { consecutiveTrackedFrames: input.consecutiveTrackedFrames as number }
      : {}),
    ...(input.consecutiveLostFrames !== undefined
      ? { consecutiveLostFrames: input.consecutiveLostFrames as number }
      : {}),
    ...(input.latencyMs !== undefined ? { latencyMs: input.latencyMs as number } : {}),
    ...(input.message !== undefined ? { message: input.message as string } : {}),
  });
}

export function validateColorSample(input: unknown): ValidationResult<ColorSample> {
  if (!isRecord(input)) {
    return fail(['ColorSample must be an object.']);
  }

  const errors: string[] = [];

  if (!isValidTimestampMs(input.timestampMs)) {
    errors.push('ColorSample.timestampMs must be a finite non-negative number.');
  }

  if (!isValidStickerIndex(input.stickerIndex)) {
    errors.push('ColorSample.stickerIndex must be an integer in [0, 8].');
  }

  if (!isValidConfidence(input.confidence)) {
    errors.push('ColorSample.confidence must be a finite number in [0, 1].');
  }

  const rgbResult = validateRGBColor(input.rgb);
  if (!rgbResult.ok) {
    for (const message of rgbResult.errors) {
      errors.push(`ColorSample.rgb: ${message}`);
    }
  }

  let validatedLab: CIELabColor | undefined;
  if ('lab' in input && input.lab !== undefined) {
    const labResult = validateCIELabColor(input.lab);
    if (!labResult.ok) {
      for (const message of labResult.errors) {
        errors.push(`ColorSample.lab: ${message}`);
      }
    } else {
      validatedLab = labResult.value;
    }
  }

  let validatedRegion: Quad | undefined;
  if ('sourceRegion' in input && input.sourceRegion !== undefined) {
    const regionResult = validateQuad(input.sourceRegion);
    if (!regionResult.ok) {
      for (const message of regionResult.errors) {
        errors.push(`ColorSample.sourceRegion: ${message}`);
      }
    } else {
      validatedRegion = regionResult.value;
    }
  }

  validateOptionalNonNegativeNumber(input, 'sampleAreaPx', errors);

  if (errors.length > 0 || !rgbResult.ok) {
    return fail(errors);
  }

  return succeed({
    timestampMs: input.timestampMs as TimestampMs,
    stickerIndex: input.stickerIndex as number,
    rgb: rgbResult.value,
    confidence: input.confidence as NormalizedConfidence,
    ...(validatedLab !== undefined ? { lab: validatedLab } : {}),
    ...(input.sampleAreaPx !== undefined
      ? { sampleAreaPx: input.sampleAreaPx as number }
      : {}),
    ...(validatedRegion !== undefined ? { sourceRegion: validatedRegion } : {}),
  });
}

export function validateColorClassificationResult(
  input: unknown,
): ValidationResult<ColorClassificationResult> {
  if (!isRecord(input)) {
    return fail(['ColorClassificationResult must be an object.']);
  }

  const errors: string[] = [];

  if (
    typeof input.status !== 'string' ||
    !CLASSIFICATION_STATUSES.has(input.status as ClassificationStatus)
  ) {
    errors.push(
      'ColorClassificationResult.status is not a valid ClassificationStatus.',
    );
  }

  if (!isValidTimestampMs(input.timestampMs)) {
    errors.push(
      'ColorClassificationResult.timestampMs must be a finite non-negative number.',
    );
  }

  if (!isValidStickerIndex(input.stickerIndex)) {
    errors.push('ColorClassificationResult.stickerIndex must be an integer in [0, 8].');
  }

  if (
    typeof input.label !== 'string' ||
    !CUBE_COLOR_LABELS.has(input.label as CubeColorLabel)
  ) {
    errors.push('ColorClassificationResult.label is not a valid CubeColorLabel.');
  }

  if (!isValidConfidence(input.confidence)) {
    errors.push(
      'ColorClassificationResult.confidence must be a finite number in [0, 1].',
    );
  }

  if (typeof input.calibrated !== 'boolean') {
    errors.push('ColorClassificationResult.calibrated must be a boolean.');
  }

  validateOptionalNonNegativeNumber(input, 'deltaE', errors);

  let validatedSample: ColorSample | undefined;
  if ('sample' in input && input.sample !== undefined) {
    const sampleResult = validateColorSample(input.sample);
    if (!sampleResult.ok) {
      for (const message of sampleResult.errors) {
        errors.push(`ColorClassificationResult.sample: ${message}`);
      }
    } else {
      validatedSample = sampleResult.value;
    }
  }

  validateOptionalString(input, 'message', errors);

  if (errors.length > 0) {
    return fail(errors);
  }

  return succeed({
    status: input.status as ClassificationStatus,
    timestampMs: input.timestampMs as TimestampMs,
    stickerIndex: input.stickerIndex as number,
    label: input.label as CubeColorLabel,
    confidence: input.confidence as NormalizedConfidence,
    calibrated: input.calibrated as boolean,
    ...(input.deltaE !== undefined ? { deltaE: input.deltaE as number } : {}),
    ...(validatedSample !== undefined ? { sample: validatedSample } : {}),
    ...(input.message !== undefined ? { message: input.message as string } : {}),
  });
}
