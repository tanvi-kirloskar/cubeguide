import type { Point2D, Quad } from '../../core/types';

/**
 * Contract for geometric operations on detected cube-face quads (E1 / E2 boundary).
 *
 * Planned responsibilities:
 * - Corner ordering and convexity checks
 * - Homography / perspective projection between unit face space [0, 1]^2 and image space
 * - 3x3 sticker cell region derivation for safe colour sampling
 * - Normalized corner localization error against ground-truth quads
 *
 * Implementation is deferred to Phase 0 experiment tasks.
 */
export interface QuadGeometry {
  normalizeCornerOrder(quad: Quad): Quad;
  isConvexQuad(quad: Quad): boolean;
  /** Projects a unit-square point (u, v) in [0, 1]^2 into image coordinates. */
  projectFacePoint(quad: Quad, u: number, v: number): Point2D;
  /** Returns sampling regions for the 9 stickers in row-major order (0..8). */
  deriveStickerRegions(quad: Quad, insetRatio: number): readonly Quad[];
}

export * from './quad-geometry';
