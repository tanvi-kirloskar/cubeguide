import type {
  ColorClassificationResult,
  ColorSample,
  CubeColorLabel,
  RGBColor,
} from '../../core/types';

/**
 * Reference colour profile calibrated from the six visible centre stickers (E2).
 */
export type ColourCalibrationProfile = Readonly<Record<Exclude<CubeColorLabel, 'unknown'>, RGBColor>>;

/**
 * Interface contract for sticker colour classification (E2).
 *
 * Planned responsibilities:
 * - Central region robust sampling (e.g., median RGB to resist glare/borders)
 * - sRGB to CIELAB conversion
 * - Per-sticker classification with explicit confidence and ambiguity reporting
 * - Optional global 8-per-colour constraint solver after all 6 faces are scanned
 *
 * Implementation is deferred to Phase 0 experiment tasks.
 */
export interface StickerColorClassifier {
  readonly name: string;
  readonly version: string;
  classify(
    sample: ColorSample,
    calibration: ColourCalibrationProfile | null,
  ): ColorClassificationResult;
}
