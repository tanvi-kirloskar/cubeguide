import type { ValidationResult } from '../../../src/core/validation';
import {
  validateAnnotationRecord,
  type AnnotationRecord,
  type EvaluationTrack,
} from '../annotation';

/**
 * Versioned JSON envelope for Capture Lab annotation exports/imports.
 * Wraps Stage 1's exact `AnnotationRecord` verbatim alongside provenance and
 * capture metadata kept strictly separate from image pixels.
 */

export const CAPTURE_SCHEMA_VERSION = 1 as const;

export type CaptureSource =
  | 'camera_capture'
  | 'local_upload'
  | 'synthetic_fixture';

export type CubeSurfaceFinish = 'matte' | 'glossy' | 'frosted' | 'unknown';

export interface CubeProfileMetadata {
  readonly type: 'stickerless_3x3';
  readonly gapsVisible: boolean;
  readonly roundedEdges: boolean;
  readonly finish: CubeSurfaceFinish;
  readonly hasCenterLogo: boolean | 'unknown';
}

/** Default physical cube profile reflecting confirmed facts and open unknowns. */
export const DEFAULT_CUBE_PROFILE: CubeProfileMetadata = {
  type: 'stickerless_3x3',
  gapsVisible: true,
  roundedEdges: true,
  finish: 'unknown',
  hasCenterLogo: 'unknown',
};

/** JSON-safe primitive/container value check used for optional capability snapshots. */
export type JsonValue =
  | string
  | number
  | boolean
  | null
  | readonly JsonValue[]
  | { readonly [key: string]: JsonValue };

export interface CaptureMetadata {
  /** Base filename only — never store full local filesystem paths. */
  readonly imageFilename: string;
  /** Optional lowercase 64-character hex SHA-256 checksum of raw image bytes. */
  readonly imageSha256?: string;
  readonly capturedAtIso?: string;
  readonly source: CaptureSource;
  readonly deviceLabel?: string;
  readonly browserUserAgent?: string;
  /** Optional read-only snapshot from `MediaStreamTrack.getCapabilities()`. */
  readonly trackCapabilities?: Readonly<Record<string, JsonValue>>;
  readonly cubeProfile?: CubeProfileMetadata;
  readonly lightingNote?: string;
  /** 1 = initial annotation pass, 2+ = blind self-consistency re-annotation pass. */
  readonly annotationPass?: number;
  readonly updatedAtIso: string;
}

export interface CaptureAnnotationEntry {
  /** Exact Stage 1 contract — validated directly with `validateAnnotationRecord`. */
  readonly record: AnnotationRecord;
  readonly metadata: CaptureMetadata;
}

export interface CaptureAnnotationDocument {
  readonly schemaVersion: typeof CAPTURE_SCHEMA_VERSION;
  readonly datasetId: string;
  /** Every entry inside one document must match this single track ('S', 'P', or 'R'). */
  readonly track: EvaluationTrack;
  readonly exportedAtIso: string;
  readonly entries: readonly CaptureAnnotationEntry[];
}

const VALID_TRACKS: ReadonlySet<EvaluationTrack> = new Set(['S', 'P', 'R']);
const VALID_SOURCES: ReadonlySet<CaptureSource> = new Set([
  'camera_capture',
  'local_upload',
  'synthetic_fixture',
]);
const VALID_FINISHES: ReadonlySet<CubeSurfaceFinish> = new Set([
  'matte',
  'glossy',
  'frosted',
  'unknown',
]);

const SHA256_HEX_RE = /^[0-9a-f]{64}$/;
const ISO_TIMESTAMP_RE =
  /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?(?:Z|[+-]\d{2}:\d{2})$/;
const DATASET_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/**
 * Ensures `value` contains only strictly JSON-safe data (no functions,
 * symbols, undefineds, BigInts, NaN, Infinity, or non-plain objects).
 */
export function isJsonSafeValue(value: unknown, depth = 0): value is JsonValue {
  if (depth > 16) {
    return false;
  }
  if (value === null || typeof value === 'string' || typeof value === 'boolean') {
    return true;
  }
  if (typeof value === 'number') {
    return Number.isFinite(value);
  }
  if (Array.isArray(value)) {
    return value.every((item) => isJsonSafeValue(item, depth + 1));
  }
  if (isRecord(value)) {
    const proto = Object.getPrototypeOf(value);
    if (proto !== Object.prototype && proto !== null) {
      return false;
    }
    return Object.values(value).every((v) => isJsonSafeValue(v, depth + 1));
  }
  return false;
}

/** Validates base filenames only — rejects paths, drive letters, traversal, and control chars. */
export function isSafeImageFilename(value: unknown): value is string {
  if (typeof value !== 'string' || value.length === 0 || value.length > 180) {
    return false;
  }
  if (value === '.' || value === '..' || value.includes('..')) {
    return false;
  }
  if (value.includes('/') || value.includes('\\') || value.includes(':')) {
    return false;
  }
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code <= 0x1f || code === 0x7f) {
      return false;
    }
  }
  return /\.[A-Za-z0-9]{2,5}$/.test(value);
}

export function isValidSha256Hex(value: unknown): value is string {
  return typeof value === 'string' && SHA256_HEX_RE.test(value);
}

export function isValidIsoTimestamp(value: unknown): value is string {
  if (typeof value !== 'string' || !ISO_TIMESTAMP_RE.test(value)) {
    return false;
  }
  return Number.isFinite(Date.parse(value));
}

export function validateCubeProfile(
  input: unknown,
): ValidationResult<CubeProfileMetadata> {
  if (!isRecord(input)) {
    return { ok: false, errors: ['cubeProfile must be an object.'] };
  }
  const errors: string[] = [];
  if (input.type !== 'stickerless_3x3') {
    errors.push('cubeProfile.type must be "stickerless_3x3".');
  }
  if (typeof input.gapsVisible !== 'boolean') {
    errors.push('cubeProfile.gapsVisible must be a boolean.');
  }
  if (typeof input.roundedEdges !== 'boolean') {
    errors.push('cubeProfile.roundedEdges must be a boolean.');
  }
  if (
    typeof input.finish !== 'string' ||
    !VALID_FINISHES.has(input.finish as CubeSurfaceFinish)
  ) {
    errors.push('cubeProfile.finish must be "matte", "glossy", "frosted", or "unknown".');
  }
  if (typeof input.hasCenterLogo !== 'boolean' && input.hasCenterLogo !== 'unknown') {
    errors.push('cubeProfile.hasCenterLogo must be a boolean or "unknown".');
  }
  if (errors.length > 0) {
    return { ok: false, errors };
  }
  return {
    ok: true,
    value: {
      type: 'stickerless_3x3',
      gapsVisible: input.gapsVisible as boolean,
      roundedEdges: input.roundedEdges as boolean,
      finish: input.finish as CubeSurfaceFinish,
      hasCenterLogo: input.hasCenterLogo as boolean | 'unknown',
    },
  };
}

export function validateCaptureMetadata(
  input: unknown,
): ValidationResult<CaptureMetadata> {
  if (!isRecord(input)) {
    return { ok: false, errors: ['metadata must be an object.'] };
  }

  const errors: string[] = [];
  if (!isSafeImageFilename(input.imageFilename)) {
    errors.push(
      'metadata.imageFilename must be a safe base filename with extension (no directory paths or traversal).',
    );
  }
  if (input.imageSha256 !== undefined && !isValidSha256Hex(input.imageSha256)) {
    errors.push('metadata.imageSha256 must be a lowercase 64-character hex string.');
  }
  if (input.capturedAtIso !== undefined && !isValidIsoTimestamp(input.capturedAtIso)) {
    errors.push('metadata.capturedAtIso must be a valid ISO-8601 timestamp.');
  }
  if (
    typeof input.source !== 'string' ||
    !VALID_SOURCES.has(input.source as CaptureSource)
  ) {
    errors.push(
      'metadata.source must be "camera_capture", "local_upload", or "synthetic_fixture".',
    );
  }
  if (input.deviceLabel !== undefined && typeof input.deviceLabel !== 'string') {
    errors.push('metadata.deviceLabel must be a string.');
  }
  if (input.browserUserAgent !== undefined && typeof input.browserUserAgent !== 'string') {
    errors.push('metadata.browserUserAgent must be a string.');
  }
  if (input.trackCapabilities !== undefined) {
    if (!isRecord(input.trackCapabilities) || !isJsonSafeValue(input.trackCapabilities)) {
      errors.push('metadata.trackCapabilities must be a JSON-safe plain object.');
    }
  }
  let cubeProfile: CubeProfileMetadata | undefined;
  if (input.cubeProfile !== undefined) {
    const profileRes = validateCubeProfile(input.cubeProfile);
    if (!profileRes.ok) {
      errors.push(...profileRes.errors);
    } else {
      cubeProfile = profileRes.value;
    }
  }
  if (input.lightingNote !== undefined && typeof input.lightingNote !== 'string') {
    errors.push('metadata.lightingNote must be a string.');
  }
  if (input.annotationPass !== undefined) {
    if (
      typeof input.annotationPass !== 'number' ||
      !Number.isInteger(input.annotationPass) ||
      input.annotationPass < 1
    ) {
      errors.push('metadata.annotationPass must be a positive integer.');
    }
  }
  if (!isValidIsoTimestamp(input.updatedAtIso)) {
    errors.push('metadata.updatedAtIso must be a valid ISO-8601 timestamp.');
  }

  if (errors.length > 0) {
    return { ok: false, errors };
  }

  return {
    ok: true,
    value: {
      imageFilename: input.imageFilename as string,
      source: input.source as CaptureSource,
      updatedAtIso: input.updatedAtIso as string,
      ...(input.imageSha256 !== undefined ? { imageSha256: input.imageSha256 as string } : {}),
      ...(input.capturedAtIso !== undefined
        ? { capturedAtIso: input.capturedAtIso as string }
        : {}),
      ...(input.deviceLabel !== undefined ? { deviceLabel: input.deviceLabel as string } : {}),
      ...(input.browserUserAgent !== undefined
        ? { browserUserAgent: input.browserUserAgent as string }
        : {}),
      ...(input.trackCapabilities !== undefined
        ? {
            trackCapabilities: input.trackCapabilities as Readonly<
              Record<string, JsonValue>
            >,
          }
        : {}),
      ...(cubeProfile !== undefined ? { cubeProfile } : {}),
      ...(input.lightingNote !== undefined
        ? { lightingNote: input.lightingNote as string }
        : {}),
      ...(input.annotationPass !== undefined
        ? { annotationPass: input.annotationPass as number }
        : {}),
    },
  };
}

export function validateCaptureAnnotationDocument(
  input: unknown,
): ValidationResult<CaptureAnnotationDocument> {
  if (!isRecord(input)) {
    return { ok: false, errors: ['CaptureAnnotationDocument must be an object.'] };
  }

  const errors: string[] = [];
  if (input.schemaVersion !== CAPTURE_SCHEMA_VERSION) {
    errors.push(
      `schemaVersion must be ${CAPTURE_SCHEMA_VERSION}, received ${String(input.schemaVersion)}.`,
    );
  }
  if (typeof input.datasetId !== 'string' || !DATASET_ID_RE.test(input.datasetId)) {
    errors.push(
      'datasetId must match /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/.',
    );
  }
  if (typeof input.track !== 'string' || !VALID_TRACKS.has(input.track as EvaluationTrack)) {
    errors.push('track must be "S", "P", or "R".');
  }
  if (!isValidIsoTimestamp(input.exportedAtIso)) {
    errors.push('exportedAtIso must be a valid ISO-8601 timestamp.');
  }

  const entries: CaptureAnnotationEntry[] = [];
  if (!Array.isArray(input.entries)) {
    errors.push('entries must be an array.');
  } else {
    const seenIds = new Set<string>();
    for (let i = 0; i < input.entries.length; i += 1) {
      const rawEntry = input.entries[i];
      if (!isRecord(rawEntry)) {
        errors.push(`entries[${i}] must be an object.`);
        continue;
      }
      const recordRes = validateAnnotationRecord(rawEntry.record);
      if (!recordRes.ok) {
        for (const msg of recordRes.errors) {
          errors.push(`entries[${i}].record: ${msg}`);
        }
      }
      const metaRes = validateCaptureMetadata(rawEntry.metadata);
      if (!metaRes.ok) {
        for (const msg of metaRes.errors) {
          errors.push(`entries[${i}].metadata: ${msg}`);
        }
      }
      if (recordRes.ok && metaRes.ok) {
        if (recordRes.value.track !== input.track) {
          errors.push(
            `entries[${i}].record.track ("${recordRes.value.track}") does not match document track ("${String(input.track)}").`,
          );
        }
        if (seenIds.has(recordRes.value.id)) {
          errors.push(`entries[${i}].record.id "${recordRes.value.id}" is duplicated.`);
        }
        seenIds.add(recordRes.value.id);
        entries.push({ record: recordRes.value, metadata: metaRes.value });
      }
    }
  }

  if (errors.length > 0) {
    return { ok: false, errors };
  }

  return {
    ok: true,
    value: {
      schemaVersion: CAPTURE_SCHEMA_VERSION,
      datasetId: input.datasetId as string,
      track: input.track as EvaluationTrack,
      exportedAtIso: input.exportedAtIso as string,
      entries,
    },
  };
}

/** Parses and validates raw JSON text without throwing on malformed input. */
export function parseCaptureDocumentJson(
  jsonText: string,
): ValidationResult<CaptureAnnotationDocument> {
  if (typeof jsonText !== 'string' || jsonText.trim().length === 0) {
    return { ok: false, errors: ['JSON input is empty.'] };
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(jsonText);
  } catch (err) {
    return {
      ok: false,
      errors: [
        `Invalid JSON syntax: ${err instanceof Error ? err.message : String(err)}`,
      ],
    };
  }
  return validateCaptureAnnotationDocument(parsed);
}
