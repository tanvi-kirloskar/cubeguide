import { isValidSha256Hex } from './schema';

/**
 * Asynchronous image-checksum utilities kept separate from pure structural
 * schema validation in `schema.ts`.
 */

export type ChecksumStatus = 'match' | 'mismatch' | 'unavailable';

/**
 * Compares a loaded file's lowercase 64-hex SHA-256 digest against the digest
 * stored in annotation metadata. Returns `'unavailable'` if either digest is absent
 * or malformed.
 */
export function verifyImageChecksum(
  expectedSha256: string | undefined,
  actualSha256: string | undefined,
): ChecksumStatus {
  if (expectedSha256 === undefined || actualSha256 === undefined) {
    return 'unavailable';
  }
  if (!isValidSha256Hex(expectedSha256) || !isValidSha256Hex(actualSha256)) {
    return 'unavailable';
  }
  return expectedSha256 === actualSha256 ? 'match' : 'mismatch';
}

/**
 * Computes a lowercase 64-character hex SHA-256 digest using Web Crypto.
 * Returns `null` when `globalThis.crypto.subtle` is unavailable (e.g., insecure context).
 */
export async function computeSha256Hex(
  data: ArrayBuffer | Uint8Array,
): Promise<string | null> {
  const subtle = globalThis.crypto?.subtle;
  if (subtle === undefined) {
    return null;
  }
  const source =
    data instanceof Uint8Array
      ? data
      : new Uint8Array(data);
  const copy = new Uint8Array(source.byteLength);
  copy.set(source);

  const digestBuffer = await subtle.digest('SHA-256', copy.buffer);
  const bytes = new Uint8Array(digestBuffer);
  let hex = '';
  for (let i = 0; i < bytes.length; i += 1) {
    hex += bytes[i]!.toString(16).padStart(2, '0');
  }
  return hex;
}
