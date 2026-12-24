import { describe, expect, it } from 'vitest';
import {
  classifyCameraError,
  formatSnapshotFilename,
  sanitizeJsonCapabilities,
} from '../../experiments/e1-detection/capture-lab/camera-service';
import {
  ImageAssetRegistry,
  MAX_IMAGE_FILE_BYTES,
  MAX_UPLOAD_BATCH_COUNT,
  validateImageFileMeta,
  validateUploadBatchCount,
  type LoadedImageAsset,
} from '../../experiments/e1-detection/capture-lab/image-loader';

function makeFakeAsset(filename: string, tag: string): LoadedImageAsset {
  return {
    filename,
    width: 320,
    height: 240,
    byteSize: 1024,
    mimeType: 'image/png',
    sha256: null,
    objectUrl: `blob:fake-${tag}`,
    drawable: {} as ImageBitmap,
    source: 'local_upload',
  };
}

describe('camera-service pure helpers', () => {
  it('classifies common DOM/WebRTC camera errors with actionable guidance', () => {
    expect(classifyCameraError({ name: 'NotAllowedError' }).kind).toBe('permission_denied');
    expect(classifyCameraError({ name: 'PermissionDeniedError' }).kind).toBe('permission_denied');
    expect(classifyCameraError({ name: 'NotFoundError' }).kind).toBe('not_found');
    expect(classifyCameraError({ name: 'NotReadableError' }).kind).toBe('busy');
    expect(classifyCameraError({ name: 'OverconstrainedError' }).kind).toBe('overconstrained');
    expect(classifyCameraError(new Error('Boom')).kind).toBe('unknown');
  });

  it('sanitizes camera capability objects to JSON-safe entries only', () => {
    const clean = sanitizeJsonCapabilities({
      width: { min: 320, max: 1920 },
      exposureMode: ['continuous', 'manual'],
      badFn: () => 1,
      badNaN: Number.NaN,
      badUndef: undefined,
    });
    expect(clean).toEqual({
      width: { min: 320, max: 1920 },
      exposureMode: ['continuous', 'manual'],
    });
    expect(sanitizeJsonCapabilities(null)).toBeNull();
    expect(sanitizeJsonCapabilities({ bad: Number.POSITIVE_INFINITY })).toBeNull();
  });

  it('formats safe deterministic snapshot filenames', () => {
    expect(formatSnapshotFilename('REC-E1-001', 'R1', 1)).toBe('REC-E1-001_R1_01.png');
    expect(formatSnapshotFilename('REC/bad', 'R5', 12)).toBe('REC_bad_R5_12.png');
  });
});

describe('image-loader pure validation helpers', () => {
  it('enforces MIME types, non-empty size, file-size cap, and batch cap', () => {
    expect(
      validateImageFileMeta({ name: 'ok.png', type: 'image/png', size: 1024 }),
    ).toBeNull();
    expect(
      validateImageFileMeta({ name: 'empty.png', type: 'image/png', size: 0 }),
    ).toMatch(/empty/i);
    expect(
      validateImageFileMeta({
        name: 'huge.png',
        type: 'image/png',
        size: MAX_IMAGE_FILE_BYTES + 1,
      }),
    ).toMatch(/15 MB/);
    expect(
      validateImageFileMeta({ name: 'doc.pdf', type: 'application/pdf', size: 500 }),
    ).toMatch(/unsupported/i);

    expect(validateUploadBatchCount(0)).toMatch(/No image/i);
    expect(validateUploadBatchCount(12)).toBeNull();
    expect(validateUploadBatchCount(MAX_UPLOAD_BATCH_COUNT + 1)).toMatch(/at most/i);
  });
});

describe('ImageAssetRegistry single-owner lifecycle and import reconciliation', () => {
  it('transfers ownership without aliasing, prunes unmatched assets once, and protects live assets', () => {
    const released: string[] = [];
    const registry = new ImageAssetRegistry((asset) => {
      released.push(asset.objectUrl);
    });

    const a1 = makeFakeAsset('keep-same-id.png', 'a1');
    const a2 = makeFakeAsset('renamed-id.png', 'a2');
    const a3 = makeFakeAsset('stale-unmatched.png', 'a3');
    registry.set('old-keep', a1);
    registry.set('old-renamed', a2);
    registry.set('old-stale', a3);

    // Import keeps old-keep, moves renamed-id.png under new-id, drops stale-unmatched.png,
    // and introduces a second entry with the same filename (must NOT alias a2).
    const pruned = registry.reconcileForEntries([
      { id: 'old-keep', imageFilename: 'keep-same-id.png' },
      { id: 'new-id', imageFilename: 'renamed-id.png' },
      { id: 'dup-id', imageFilename: 'renamed-id.png' },
      { id: 'missing-img', imageFilename: 'not-loaded.png' },
    ]);

    expect(pruned).toBe(1);
    expect(released).toEqual(['blob:fake-a3']);
    expect(registry.size).toBe(2);
    expect(registry.get('old-keep')).toBe(a1);
    expect(registry.get('new-id')).toBe(a2);
    expect(registry.get('old-renamed')).toBeUndefined();
    expect(registry.get('dup-id')).toBeUndefined();
    expect(registry.get('missing-img')).toBeUndefined();

    // Deleting the old key must be a no-op and must NOT release transferred asset a2.
    registry.delete('old-renamed');
    expect(released).toEqual(['blob:fake-a3']);
    expect(registry.get('new-id')).toBe(a2);

    // Deleting new-id releases a2 exactly once; old-keep stays alive.
    registry.delete('new-id');
    expect(released).toEqual(['blob:fake-a3', 'blob:fake-a2']);
    expect(registry.get('old-keep')).toBe(a1);

    // clear() releases remaining unique assets exactly once.
    registry.clear();
    expect(released).toEqual(['blob:fake-a3', 'blob:fake-a2', 'blob:fake-a1']);
    expect(registry.size).toBe(0);
  });

  it('guards against premature release if the same asset reference is manually shared', () => {
    const released: string[] = [];
    const registry = new ImageAssetRegistry((asset) => {
      released.push(asset.objectUrl);
    });
    const shared = makeFakeAsset('shared.png', 'shared');
    registry.set('id-1', shared);
    registry.set('id-2', shared);

    registry.delete('id-1');
    expect(released).toEqual([]);
    registry.delete('id-2');
    expect(released).toEqual(['blob:fake-shared']);
  });
});
