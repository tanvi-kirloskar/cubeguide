import type { CubeColorLabel, Point2D, Quad, RGBColor } from '../../../src/core/types';
import type { ImageFrame } from '../../../src/vision/detection';

/** Fixed non-unknown sticker colours available on a standard 3x3 cube. */
export type StickerLabel = Exclude<CubeColorLabel, 'unknown'>;

/** Exactly 9 sticker labels in row-major order (0 = top-left, 4 = centre, 8 = bottom-right). */
export type FaceStickerLabels = readonly [
  StickerLabel,
  StickerLabel,
  StickerLabel,
  StickerLabel,
  StickerLabel,
  StickerLabel,
  StickerLabel,
  StickerLabel,
  StickerLabel,
];

/** Exact RGB triples corresponding to the 9 stickers of a face. */
export type FaceStickerRGBs = readonly [
  RGBColor,
  RGBColor,
  RGBColor,
  RGBColor,
  RGBColor,
  RGBColor,
  RGBColor,
  RGBColor,
  RGBColor,
];

/** Axis-aligned rectangle used for synthetic occlusion or distractor specs. */
export interface RectRegion {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

/** Circular specular glare specification. */
export interface GlareSpot {
  readonly center: Point2D;
  readonly radius: number;
  /** Peak additive blend strength in [0, 1]. */
  readonly intensity: number;
}

/** Linear per-channel illumination multiplier (e.g., warm tungsten vs cool daylight). */
export interface IlluminationGain {
  readonly r: number;
  readonly g: number;
  readonly b: number;
}

export interface E1FixtureSpec {
  readonly id: string;
  readonly synthetic: true;
  readonly category:
    | 'front-facing'
    | 'perspective'
    | 'rotation'
    | 'lighting'
    | 'occlusion'
    | 'noise'
    | 'ambiguous-boundary'
    | 'scale-translation'
    | 'blur'
    | 'outliers'
    | 'stickerless';
  readonly purpose: string;
  readonly width: number;
  readonly height: number;
  /** Ground-truth outer face quad in [topLeft, topRight, bottomRight, bottomLeft] order. */
  readonly quad: Quad;
  readonly stickers: FaceStickerLabels;
  readonly background: RGBColor;
  readonly borderColor: RGBColor;
  /** Fraction of each 1/3 cell reserved for the dark inter-sticker gap. */
  readonly borderGapRatio: number;
  readonly brightness?: number;
  readonly contrast?: number;
  readonly gain?: IlluminationGain;
  readonly glare?: GlareSpot;
  readonly occluder?: { readonly rect: RectRegion; readonly color: RGBColor };
  readonly distractor?: { readonly rect: RectRegion; readonly color: RGBColor };
  readonly outlierSquares?: readonly {
    readonly rect: RectRegion;
    readonly color: RGBColor;
  }[];
  readonly noise?: { readonly seed: number; readonly amplitude: number };
  readonly blurRadius?: number;
}

export interface E2FixtureSpec {
  readonly id: string;
  readonly synthetic: true;
  readonly category: 'layout' | 'illumination-shift';
  readonly purpose: string;
  readonly width: number;
  readonly height: number;
  readonly stickers: FaceStickerLabels;
  /** Nominal base RGBs before illumination shift (differs for hard-pair tests). */
  readonly basePalette?: Readonly<Record<StickerLabel, RGBColor>>;
  readonly gain?: IlluminationGain;
  /** Optional left-to-right brightness multiplier endpoints. */
  readonly horizontalGradient?: { readonly left: number; readonly right: number };
  readonly glare?: GlareSpot;
}

/** Exact 9 projected sticker centre points in row-major order (0..8). */
export type FaceStickerCenters = readonly [
  Point2D,
  Point2D,
  Point2D,
  Point2D,
  Point2D,
  Point2D,
  Point2D,
  Point2D,
  Point2D,
];

export interface GeneratedE1Fixture {
  readonly spec: E1FixtureSpec;
  readonly frame: ImageFrame;
  /** Forward-projected ground-truth sticker centres matching `spec.quad`. */
  readonly stickerCentersPx: FaceStickerCenters;
}

export interface GeneratedE2Fixture {
  readonly spec: E2FixtureSpec;
  readonly frame: ImageFrame;
  /** Expected nominal RGB values sampled at each sticker centre (after gain, before glare). */
  readonly expectedStickerRGBs: FaceStickerRGBs;
  /** Unit-square centre points matching the rendered 3x3 face image. */
  readonly stickerCentersPx: FaceStickerCenters;
}
