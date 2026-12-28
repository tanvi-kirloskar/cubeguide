import type { RGBColor } from '../../../src/core/types';
import type { ImageFrame } from '../../../src/vision/detection';

/**
 * Minimal deterministic synthetic NEGATIVE (no-cube) E1 fixtures (E1.1b.1).
 *
 * Kept strictly separate from `generator.ts` so SYN-E1-001..SYN-E1-014 and
 * `catalog.json` remain completely untouched. These synthetic frames are for
 * verifying false-positive accounting — they do NOT prove real-world
 * negative rejection.
 */

export type NegativeFixtureKind = 'plain_background' | 'plain_rectangle' | 'blind_clutter';

export interface E1NegativeFixtureSpec {
  readonly id: string;
  readonly synthetic: true;
  readonly isCubePresent: false;
  readonly kind: NegativeFixtureKind;
  readonly purpose: string;
  readonly width: number;
  readonly height: number;
  readonly background: RGBColor;
  readonly seed?: number;
}

export interface GeneratedE1NegativeFixture {
  readonly spec: E1NegativeFixtureSpec;
  readonly frame: ImageFrame;
}

export const E1_NEGATIVE_FIXTURE_SPECS: readonly E1NegativeFixtureSpec[] = [
  {
    id: 'SYN-E1-NEG-001',
    synthetic: true,
    isCubePresent: false,
    kind: 'plain_background',
    purpose: 'Empty uniform wall/background with zero edges or cube structure.',
    width: 320,
    height: 240,
    background: { r: 168, g: 170, b: 166 },
  },
  {
    id: 'SYN-E1-NEG-002',
    synthetic: true,
    isCubePresent: false,
    kind: 'plain_rectangle',
    purpose: 'Single bright non-cube rectangle (e.g. paper/book/phone) testing 3x3 rejection.',
    width: 320,
    height: 240,
    background: { r: 42, g: 48, b: 56 },
  },
  {
    id: 'SYN-E1-NEG-003',
    synthetic: true,
    isCubePresent: false,
    kind: 'blind_clutter',
    purpose: 'High-contrast horizontal blind-like stripes with seeded noise (no cube).',
    width: 320,
    height: 240,
    background: { r: 64, g: 68, b: 72 },
    seed: 20261228,
  },
];

function createLcg(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0xffffffff;
  };
}

function clampByte(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
}

/** Deterministically generates an RGBA negative (no-cube) fixture frame. */
export function generateE1NegativeFixture(
  spec: E1NegativeFixtureSpec,
): GeneratedE1NegativeFixture {
  const data = new Uint8ClampedArray(spec.width * spec.height * 4);
  const { background } = spec;

  for (let i = 0; i < spec.width * spec.height; i += 1) {
    const o = i * 4;
    data[o] = background.r;
    data[o + 1] = background.g;
    data[o + 2] = background.b;
    data[o + 3] = 255;
  }

  if (spec.kind === 'plain_rectangle') {
    const x0 = 96;
    const y0 = 56;
    const x1 = 224;
    const y1 = 184;
    for (let y = y0; y < y1; y += 1) {
      for (let x = x0; x < x1; x += 1) {
        const o = (y * spec.width + x) * 4;
        data[o] = 228;
        data[o + 1] = 224;
        data[o + 2] = 212;
        data[o + 3] = 255;
      }
    }
  } else if (spec.kind === 'blind_clutter') {
    const rand = createLcg(spec.seed ?? 20261228);
    for (let y = 0; y < spec.height; y += 1) {
      const stripe = Math.floor(y / 14) % 2 === 0;
      const baseR = stripe ? 208 : 52;
      const baseG = stripe ? 212 : 56;
      const baseB = stripe ? 216 : 62;
      for (let x = 0; x < spec.width; x += 1) {
        // Vertical mullion bar resembling a window frame behind the cube.
        const isMullion = x >= 154 && x < 166;
        const delta = Math.round((rand() - 0.5) * 24);
        const o = (y * spec.width + x) * 4;
        data[o] = clampByte((isMullion ? 28 : baseR) + delta);
        data[o + 1] = clampByte((isMullion ? 30 : baseG) + delta);
        data[o + 2] = clampByte((isMullion ? 34 : baseB) + delta);
        data[o + 3] = 255;
      }
    }
  }

  return {
    spec,
    frame: {
      width: spec.width,
      height: spec.height,
      data,
      timestampMs: 0,
      sourceId: spec.id,
    },
  };
}

export function generateAllE1NegativeFixtures(): readonly GeneratedE1NegativeFixture[] {
  return E1_NEGATIVE_FIXTURE_SPECS.map(generateE1NegativeFixture);
}
