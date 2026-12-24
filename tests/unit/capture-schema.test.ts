import { describe, expect, it } from 'vitest';
import {
  CAPTURE_SCHEMA_VERSION,
  DEFAULT_CUBE_PROFILE,
  isJsonSafeValue,
  isSafeImageFilename,
  isValidIsoTimestamp,
  isValidSha256Hex,
  parseCaptureDocumentJson,
  validateCaptureAnnotationDocument,
  type CaptureAnnotationDocument,
} from '../../experiments/e1-detection/capture-lab/schema';

const VALID_SHA = 'a'.repeat(64);

function makeValidDoc(): CaptureAnnotationDocument {
  return {
    schemaVersion: CAPTURE_SCHEMA_VERSION,
    datasetId: 'REC-E1-001-pilot',
    track: 'R',
    exportedAtIso: '2026-12-23T06:00:00.000Z',
    entries: [
      {
        record: {
          id: 'REC-E1-001_R1_01',
          track: 'R',
          conditionGroup: 'R1',
          imageWidth: 1280,
          imageHeight: 720,
          isCubePresent: true,
          corners: [
            { index: 0, visibility: 'visible', point: { x: 400, y: 150 } },
            { index: 1, visibility: 'visible', point: { x: 800, y: 150 } },
            { index: 2, visibility: 'occluded', point: null },
            { index: 3, visibility: 'visible', point: { x: 400, y: 550 } },
          ],
          stickerCenters: null,
        },
        metadata: {
          imageFilename: 'REC-E1-001_R1_01.png',
          imageSha256: VALID_SHA,
          capturedAtIso: '2026-12-23T05:55:00Z',
          source: 'camera_capture',
          deviceLabel: 'Integrated Webcam',
          trackCapabilities: { width: { min: 320, max: 1920 } },
          cubeProfile: DEFAULT_CUBE_PROFILE,
          lightingNote: 'neutral desk daylight',
          annotationPass: 1,
          updatedAtIso: '2026-12-23T05:59:00Z',
        },
      },
    ],
  };
}

describe('schema primitive validators', () => {
  it('accepts safe base filenames and rejects paths, traversal, and control chars', () => {
    expect(isSafeImageFilename('REC-E1-001_R1_01.png')).toBe(true);
    expect(isSafeImageFilename('frame.jpeg')).toBe(true);
    expect(isSafeImageFilename('../secret.png')).toBe(false);
    expect(isSafeImageFilename('C:\\Users\\test\\img.png')).toBe(false);
    expect(isSafeImageFilename('local-data/img.png')).toBe(false);
    expect(isSafeImageFilename('no-extension')).toBe(false);
    expect(isSafeImageFilename('bad\x00name.png')).toBe(false);
  });

  it('validates lowercase 64-hex SHA-256 checksums and ISO timestamps', () => {
    expect(isValidSha256Hex(VALID_SHA)).toBe(true);
    expect(isValidSha256Hex('A'.repeat(64))).toBe(false);
    expect(isValidSha256Hex('abc123')).toBe(false);

    expect(isValidIsoTimestamp('2026-12-23T06:00:00Z')).toBe(true);
    expect(isValidIsoTimestamp('2026-12-23T11:30:00.123+05:30')).toBe(true);
    expect(isValidIsoTimestamp('2026-12-23')).toBe(false);
    expect(isValidIsoTimestamp('not-a-date')).toBe(false);
    expect(isValidIsoTimestamp('2026-99-99T00:00:00Z')).toBe(false);
  });

  it('checks JSON-safe metadata values strictly', () => {
    expect(isJsonSafeValue({ a: 1, b: [true, null, 'ok'] })).toBe(true);
    expect(isJsonSafeValue({ bad: Number.NaN })).toBe(false);
    expect(isJsonSafeValue({ bad: undefined })).toBe(false);
    expect(isJsonSafeValue({ bad: () => 1 })).toBe(false);
    expect(isJsonSafeValue({ bad: new Date() })).toBe(false);
  });
});

describe('CaptureAnnotationDocument validation & JSON parsing', () => {
  it('round-trips a valid document and defaults cube finish/logo to unknown', () => {
    const doc = makeValidDoc();
    expect(doc.entries[0]!.metadata.cubeProfile?.finish).toBe('unknown');
    expect(doc.entries[0]!.metadata.cubeProfile?.hasCenterLogo).toBe('unknown');

    const json = JSON.stringify(doc);
    const parsed = parseCaptureDocumentJson(json);
    expect(parsed.ok).toBe(true);
    if (parsed.ok) {
      expect(parsed.value).toEqual(doc);
    }
  });

  it('rejects malformed envelope fields, mixed tracks, duplicates, and invented occluded points', () => {
    const base = makeValidDoc();

    // Wrong schema version
    expect(validateCaptureAnnotationDocument({ ...base, schemaVersion: 2 }).ok).toBe(false);
    // Invalid dataset ID
    expect(validateCaptureAnnotationDocument({ ...base, datasetId: '../bad' }).ok).toBe(false);
    // Mixed track inside document
    const mixedTrack = {
      ...base,
      entries: [
        {
          ...base.entries[0]!,
          record: { ...base.entries[0]!.record, track: 'S' },
        },
      ],
    };
    expect(validateCaptureAnnotationDocument(mixedTrack).ok).toBe(false);

    // Duplicate record IDs
    const dupIds = {
      ...base,
      entries: [base.entries[0]!, base.entries[0]!],
    };
    expect(validateCaptureAnnotationDocument(dupIds).ok).toBe(false);

    // Path inside imageFilename
    const badFile = {
      ...base,
      entries: [
        {
          ...base.entries[0]!,
          metadata: {
            ...base.entries[0]!.metadata,
            imageFilename: 'C:/Users/private/photo.png',
          },
        },
      ],
    };
    expect(validateCaptureAnnotationDocument(badFile).ok).toBe(false);

    // Non-JSON-safe trackCapabilities
    const badCap = {
      ...base,
      entries: [
        {
          ...base.entries[0]!,
          metadata: {
            ...base.entries[0]!.metadata,
            trackCapabilities: { bad: Number.POSITIVE_INFINITY },
          },
        },
      ],
    };
    expect(validateCaptureAnnotationDocument(badCap).ok).toBe(false);

    // Invalid JSON text
    expect(parseCaptureDocumentJson('{not valid json').ok).toBe(false);
    expect(parseCaptureDocumentJson('   ').ok).toBe(false);

    // Invented occluded coordinate inside embedded Stage 1 AnnotationRecord
    const badOccluded = {
      ...base,
      entries: [
        {
          ...base.entries[0]!,
          record: {
            ...base.entries[0]!.record,
            corners: [
              base.entries[0]!.record.corners![0],
              base.entries[0]!.record.corners![1],
              { index: 2, visibility: 'occluded', point: { x: 800, y: 550 } },
              base.entries[0]!.record.corners![3],
            ],
          },
        },
      ],
    };
    expect(validateCaptureAnnotationDocument(badOccluded).ok).toBe(false);
  });
});
