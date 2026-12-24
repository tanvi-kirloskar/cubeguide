import { describe, expect, it } from 'vitest';
import {
  computeSha256Hex,
  verifyImageChecksum,
} from '../../experiments/e1-detection/capture-lab/checksum';

const EMPTY_SHA256 =
  'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855';
const HELLO_SHA256 =
  '2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824';

describe('capture-lab checksum utilities', () => {
  it('computes known SHA-256 digests asynchronously using Web Crypto', async () => {
    const emptyDigest = await computeSha256Hex(new Uint8Array(0));
    expect(emptyDigest).toBe(EMPTY_SHA256);

    const helloBytes = new TextEncoder().encode('hello');
    const helloDigest = await computeSha256Hex(helloBytes);
    expect(helloDigest).toBe(HELLO_SHA256);

    // ArrayBuffer overload matches Uint8Array overload.
    const fromBuffer = await computeSha256Hex(helloBytes.buffer);
    expect(fromBuffer).toBe(HELLO_SHA256);
  });

  it('compares checksums strictly and returns unavailable for missing or malformed hashes', () => {
    expect(verifyImageChecksum(HELLO_SHA256, HELLO_SHA256)).toBe('match');
    expect(verifyImageChecksum(HELLO_SHA256, EMPTY_SHA256)).toBe('mismatch');
    expect(verifyImageChecksum(undefined, HELLO_SHA256)).toBe('unavailable');
    expect(verifyImageChecksum(HELLO_SHA256, undefined)).toBe('unavailable');
    expect(verifyImageChecksum('not-a-sha', HELLO_SHA256)).toBe('unavailable');
    expect(verifyImageChecksum(HELLO_SHA256, HELLO_SHA256.toUpperCase())).toBe(
      'unavailable',
    );
  });
});
