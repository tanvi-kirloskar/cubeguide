import { computeSha256Hex } from './checksum';
import type { CaptureSource } from './schema';

/**
 * Local image decoding, validation, SHA-256 hashing, and ObjectURL lifecycle
 * management for CubeGuide Capture Lab.
 */

export const MAX_IMAGE_FILE_BYTES = 15 * 1024 * 1024; // 15 MB per image
export const MAX_UPLOAD_BATCH_COUNT = 50;
export const MAX_IMAGE_DIMENSION_PX = 8192;

export const ALLOWED_IMAGE_MIME_TYPES: ReadonlySet<string> = new Set([
  'image/png',
  'image/jpeg',
  'image/webp',
]);

export interface LoadedImageAsset {
  readonly filename: string;
  readonly mimeType: string;
  readonly byteSize: number;
  readonly width: number;
  readonly height: number;
  readonly sha256: string | null;
  readonly objectUrl: string;
  readonly drawable: ImageBitmap | HTMLImageElement;
  readonly source: CaptureSource;
  readonly capturedAtIso?: string;
}

export interface ImageValidationError {
  readonly filename: string;
  readonly message: string;
}

/** Pure check for file MIME type and size limits (testable in Node without DOM). */
export function validateImageFileMeta(meta: {
  readonly name: string;
  readonly type: string;
  readonly size: number;
}): string | null {
  if (meta.size <= 0) {
    return `"${meta.name}" is empty (0 bytes).`;
  }
  if (meta.size > MAX_IMAGE_FILE_BYTES) {
    const mb = (meta.size / (1024 * 1024)).toFixed(1);
    return `"${meta.name}" is ${mb} MB, exceeding the 15 MB limit.`;
  }
  if (meta.type.length > 0 && !ALLOWED_IMAGE_MIME_TYPES.has(meta.type)) {
    return `"${meta.name}" has unsupported type "${meta.type}". Use PNG, JPEG, or WebP.`;
  }
  return null;
}

/** Validates multi-upload batch count before decoding begins. */
export function validateUploadBatchCount(count: number): string | null {
  if (count <= 0) {
    return 'No image files selected.';
  }
  if (count > MAX_UPLOAD_BATCH_COUNT) {
    return `Selected ${count} files; please upload at most ${MAX_UPLOAD_BATCH_COUNT} images at a time.`;
  }
  return null;
}

function stripToBaseFilename(rawName: string): string {
  const parts = rawName.split(/[/\\]/);
  const base = parts[parts.length - 1] ?? rawName;
  const cleaned = base.replace(/\.\./g, '_').replace(/:/g, '_').trim();
  if (cleaned.length === 0) {
    return 'image.png';
  }
  return /\.[A-Za-z0-9]{2,5}$/.test(cleaned) ? cleaned : `${cleaned}.png`;
}

async function decodeDrawable(
  blob: Blob,
  objectUrl: string,
): Promise<{ drawable: ImageBitmap | HTMLImageElement; width: number; height: number }> {
  if (typeof createImageBitmap === 'function') {
    const bitmap = await createImageBitmap(blob);
    return { drawable: bitmap, width: bitmap.width, height: bitmap.height };
  }
  const img = new Image();
  await new Promise<void>((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error('Browser could not decode image.'));
    img.src = objectUrl;
  });
  return { drawable: img, width: img.naturalWidth, height: img.naturalHeight };
}

function closeDrawable(drawable: ImageBitmap | HTMLImageElement): void {
  if (typeof ImageBitmap !== 'undefined' && drawable instanceof ImageBitmap) {
    drawable.close();
  }
}

/**
 * Decodes a local `Blob`/`File`, validates pixel dimensions, computes SHA-256,
 * and revokes the allocated ObjectURL cleanly if any step fails.
 */
export async function loadImageAsset(
  blob: Blob,
  options: {
    readonly filename: string;
    readonly source: CaptureSource;
    readonly capturedAtIso?: string;
  },
): Promise<
  | { readonly ok: true; readonly asset: LoadedImageAsset }
  | { readonly ok: false; readonly error: ImageValidationError }
> {
  const safeName = stripToBaseFilename(options.filename);
  const metaErr = validateImageFileMeta({
    name: safeName,
    type: blob.type,
    size: blob.size,
  });
  if (metaErr !== null) {
    return { ok: false, error: { filename: safeName, message: metaErr } };
  }

  const objectUrl = URL.createObjectURL(blob);
  try {
    const { drawable, width, height } = await decodeDrawable(blob, objectUrl);
    if (
      width <= 0 ||
      height <= 0 ||
      width > MAX_IMAGE_DIMENSION_PX ||
      height > MAX_IMAGE_DIMENSION_PX
    ) {
      closeDrawable(drawable);
      URL.revokeObjectURL(objectUrl);
      return {
        ok: false,
        error: {
          filename: safeName,
          message: `"${safeName}" dimensions (${width}×${height}) exceed the ${MAX_IMAGE_DIMENSION_PX}px limit.`,
        },
      };
    }

    const bytes = await blob.arrayBuffer();
    const sha256 = await computeSha256Hex(bytes);

    return {
      ok: true,
      asset: {
        filename: safeName,
        mimeType: blob.type || 'image/png',
        byteSize: blob.size,
        width,
        height,
        sha256,
        objectUrl,
        drawable,
        source: options.source,
        ...(options.capturedAtIso !== undefined
          ? { capturedAtIso: options.capturedAtIso }
          : {}),
      },
    };
  } catch (err) {
    URL.revokeObjectURL(objectUrl);
    return {
      ok: false,
      error: {
        filename: safeName,
        message:
          err instanceof Error
            ? `Failed to decode "${safeName}": ${err.message}`
            : `Failed to decode "${safeName}".`,
      },
    };
  }
}

/**
 * Tracks loaded browser image assets with strict single-owner semantics and
 * ensures ObjectURLs/bitmaps are released exactly once when no longer referenced.
 */
export class ImageAssetRegistry {
  private readonly assets = new Map<string, LoadedImageAsset>();
  private readonly releaseFn: (asset: LoadedImageAsset) => void;

  constructor(releaseFn?: (asset: LoadedImageAsset) => void) {
    this.releaseFn =
      releaseFn ??
      ((asset: LoadedImageAsset): void => {
        closeDrawable(asset.drawable);
        URL.revokeObjectURL(asset.objectUrl);
      });
  }

  get size(): number {
    return this.assets.size;
  }

  set(entryId: string, asset: LoadedImageAsset): void {
    const existing = this.assets.get(entryId);
    this.assets.set(entryId, asset);
    if (existing !== undefined && existing !== asset) {
      this.releaseIfUnreferenced(existing);
    }
  }

  get(entryId: string): LoadedImageAsset | undefined {
    return this.assets.get(entryId);
  }

  findByFilename(filename: string): { entryId: string; asset: LoadedImageAsset } | undefined {
    for (const [entryId, asset] of this.assets.entries()) {
      if (asset.filename === filename) {
        return { entryId, asset };
      }
    }
    return undefined;
  }

  /**
   * Reconciles live assets against a newly imported entry list using strict
   * single-owner (non-aliasing) assignment:
   * 1. Exact `(entryId, filename)` matches keep their asset first.
   * 2. Remaining entries claim the first unclaimed asset matching `filename`.
   * 3. Any asset no longer owned by any imported entry is released exactly once.
   *
   * Returns the number of unique stale assets released.
   */
  reconcileForEntries(
    entries: readonly { readonly id: string; readonly imageFilename: string }[],
  ): number {
    const nextAssets = new Map<string, LoadedImageAsset>();
    const claimed = new Set<LoadedImageAsset>();
    const unmatchedEntries: { readonly id: string; readonly imageFilename: string }[] = [];

    // Pass 1: preserve exact entryId + filename ownership.
    for (const entry of entries) {
      const exact = this.assets.get(entry.id);
      if (
        exact !== undefined &&
        exact.filename === entry.imageFilename &&
        !claimed.has(exact)
      ) {
        nextAssets.set(entry.id, exact);
        claimed.add(exact);
      } else {
        unmatchedEntries.push(entry);
      }
    }

    // Pass 2: transfer unclaimed assets by matching filename (strict 1-to-1, no aliasing).
    for (const entry of unmatchedEntries) {
      let matched: LoadedImageAsset | undefined;
      for (const candidate of this.assets.values()) {
        if (!claimed.has(candidate) && candidate.filename === entry.imageFilename) {
          matched = candidate;
          break;
        }
      }
      if (matched !== undefined) {
        nextAssets.set(entry.id, matched);
        claimed.add(matched);
      }
    }

    // Collect every unique old asset not retained by the imported document.
    const toRelease = new Set<LoadedImageAsset>();
    for (const oldAsset of this.assets.values()) {
      if (!claimed.has(oldAsset)) {
        toRelease.add(oldAsset);
      }
    }

    // Swap live ownership map before releasing stale resources.
    this.assets.clear();
    for (const [id, asset] of nextAssets.entries()) {
      this.assets.set(id, asset);
    }

    for (const stale of toRelease) {
      this.releaseFn(stale);
    }
    return toRelease.size;
  }

  delete(entryId: string): void {
    const existing = this.assets.get(entryId);
    if (existing !== undefined) {
      this.assets.delete(entryId);
      this.releaseIfUnreferenced(existing);
    }
  }

  clear(): void {
    const unique = new Set<LoadedImageAsset>(this.assets.values());
    this.assets.clear();
    for (const asset of unique) {
      this.releaseFn(asset);
    }
  }

  private releaseIfUnreferenced(asset: LoadedImageAsset): void {
    for (const live of this.assets.values()) {
      if (live === asset) {
        return;
      }
    }
    this.releaseFn(asset);
  }
}
