import type { Point2D, Quad } from '../../../src/core/types';
import {
  applyGaussianBlur,
  applyHysteresisThreshold,
  applyNonMaximumSuppression,
  computeSobelGradients,
  downsampleRgba,
  mapPointFromOriginal,
  mapPointToOriginal,
  mapQuadToOriginal,
  toGrayscale,
  validateImageFrame,
  type EdgeConnectivity,
  type GaussianKernelSize,
  type ImageFrame,
} from '../../../src/vision/detection';
import type { EdgeMapInput, ProvisionalPipelineId } from './types';

/**
 * Frozen provisional edge-map baseline for E1.1b.3 candidate geometry experiments.
 *
 * Configuration is locked to the Day 3 review decision:
 *   downsample (only if larger than 640x360, aspect-preserving, never upscaled)
 *   -> BT.601 grayscale
 *   -> separable Gaussian 3x3 (replicate border)
 *   -> 3x3 Sobel (zero border)
 *   -> 4-bin quantized NMS (zero border)
 *   -> dual-threshold hysteresis (low=25, high=75, 8-connectivity)
 *
 * This is an experimental baseline, NOT a production configuration or detector.
 * Do not tune these parameters during E1.1b.3 candidate comparisons.
 */

export interface ProvisionalEdgeConfig {
  readonly pipelineId: ProvisionalPipelineId;
  readonly maxWorkingWidth: number;
  readonly maxWorkingHeight: number;
  readonly gaussianKernelSize: GaussianKernelSize;
  readonly lowThreshold: number;
  readonly highThreshold: number;
  readonly connectivity: EdgeConnectivity;
}

export const PROVISIONAL_EDGE_CONFIG: ProvisionalEdgeConfig = Object.freeze({
  pipelineId: 'g3_sobel_nms_hyst_25_75_c8',
  maxWorkingWidth: 640,
  maxWorkingHeight: 360,
  gaussianKernelSize: 3,
  lowThreshold: 25,
  highThreshold: 75,
  connectivity: 8,
});

export interface EdgeBaselineTimings {
  readonly downsampleMs: number;
  readonly grayscaleMs: number;
  readonly gaussianBlurMs: number;
  readonly sobelMs: number;
  readonly nmsMs: number;
  readonly hysteresisMs: number;
  readonly totalMs: number;
}

export interface EdgeBaselineOutput {
  readonly edgeMap: EdgeMapInput;
  readonly stageTimingsMs: EdgeBaselineTimings;
}

/**
 * Computes aspect-preserving working dimensions capped at `maxWorkingWidth x maxWorkingHeight`.
 * Never upscales images that already fit inside the bounding box.
 */
export function computeWorkingDimensions(
  naturalWidth: number,
  naturalHeight: number,
  maxWorkingWidth = PROVISIONAL_EDGE_CONFIG.maxWorkingWidth,
  maxWorkingHeight = PROVISIONAL_EDGE_CONFIG.maxWorkingHeight,
): { readonly workingWidth: number; readonly workingHeight: number } {
  if (!Number.isInteger(naturalWidth) || naturalWidth <= 0) {
    throw new Error(`naturalWidth must be a positive integer, received ${naturalWidth}.`);
  }
  if (!Number.isInteger(naturalHeight) || naturalHeight <= 0) {
    throw new Error(`naturalHeight must be a positive integer, received ${naturalHeight}.`);
  }
  const scale = Math.min(1, maxWorkingWidth / naturalWidth, maxWorkingHeight / naturalHeight);
  if (scale >= 1) {
    return { workingWidth: naturalWidth, workingHeight: naturalHeight };
  }
  return {
    workingWidth: Math.max(1, Math.round(naturalWidth * scale)),
    workingHeight: Math.max(1, Math.round(naturalHeight * scale)),
  };
}

/**
 * Runs the frozen Day 3 edge-map baseline on an `ImageFrame` and returns
 * explicit scale metadata plus per-stage timings.
 *
 * Diagnostic arrays inside `EdgeMapInput`:
 * - `edges`: post-hysteresis binary map (`0 | 255`).
 * - `magnitude`: post-NMS, pre-hysteresis suppressed gradient magnitude.
 * - `directionBins`: post-NMS, pre-hysteresis quantized direction bins.
 */
export function runProvisionalEdgeBaseline(frame: ImageFrame): EdgeBaselineOutput {
  const validation = validateImageFrame(frame);
  if (!validation.ok) {
    throw new Error(`Invalid ImageFrame: ${validation.errors.join(' ')}`);
  }

  const tStart = performance.now();
  const { workingWidth, workingHeight } = computeWorkingDimensions(frame.width, frame.height);

  const tDown0 = performance.now();
  const down = downsampleRgba(frame, workingWidth, workingHeight);
  const downsampleMs = performance.now() - tDown0;

  const tGray0 = performance.now();
  const gray = toGrayscale(down.frame);
  const grayscaleMs = performance.now() - tGray0;

  const tBlur0 = performance.now();
  const blurred = applyGaussianBlur(gray, PROVISIONAL_EDGE_CONFIG.gaussianKernelSize);
  const gaussianBlurMs = performance.now() - tBlur0;

  const tSobel0 = performance.now();
  const sobel = computeSobelGradients(blurred);
  const sobelMs = performance.now() - tSobel0;

  const tNms0 = performance.now();
  const nms = applyNonMaximumSuppression(sobel);
  const nmsMs = performance.now() - tNms0;

  const tHyst0 = performance.now();
  const hyst = applyHysteresisThreshold(nms, {
    lowThreshold: PROVISIONAL_EDGE_CONFIG.lowThreshold,
    highThreshold: PROVISIONAL_EDGE_CONFIG.highThreshold,
    connectivity: PROVISIONAL_EDGE_CONFIG.connectivity,
  });
  const hysteresisMs = performance.now() - tHyst0;
  const totalMs = performance.now() - tStart;

  const edgeMap: EdgeMapInput = {
    pipelineId: PROVISIONAL_EDGE_CONFIG.pipelineId,
    width: frame.width,
    height: frame.height,
    workingWidth: down.frame.width,
    workingHeight: down.frame.height,
    scaleX: down.scaleX,
    scaleY: down.scaleY,
    edges: hyst.edges,
    directionBins: nms.directionBins,
    magnitude: nms.magnitude,
    lowThreshold: PROVISIONAL_EDGE_CONFIG.lowThreshold,
    highThreshold: PROVISIONAL_EDGE_CONFIG.highThreshold,
    connectivity: PROVISIONAL_EDGE_CONFIG.connectivity,
    strongCount: hyst.strongCount,
    weakCount: hyst.weakCount,
    retainedWeakCount: hyst.retainedWeakCount,
    retainedCount: hyst.retainedCount,
    ...(frame.frameIndex !== undefined ? { frameIndex: frame.frameIndex } : {}),
    ...(frame.sourceId !== undefined ? { sourceId: frame.sourceId } : {}),
  };

  return {
    edgeMap,
    stageTimingsMs: {
      downsampleMs,
      grayscaleMs,
      gaussianBlurMs,
      sobelMs,
      nmsMs,
      hysteresisMs,
      totalMs,
    },
  };
}

/** Converts a point from `working_px` to `natural_px` using the edge map's exact scales. */
export function workingPointToNatural(point: Point2D, edgeMap: EdgeMapInput): Point2D {
  return mapPointToOriginal(point, edgeMap.scaleX, edgeMap.scaleY);
}

/** Converts a point from `natural_px` to `working_px` using the edge map's exact scales. */
export function naturalPointToWorking(point: Point2D, edgeMap: EdgeMapInput): Point2D {
  return mapPointFromOriginal(point, edgeMap.scaleX, edgeMap.scaleY);
}

/** Converts a quad from `working_px` to `natural_px` using the edge map's exact scales. */
export function workingQuadToNatural(quad: Quad, edgeMap: EdgeMapInput): Quad {
  return mapQuadToOriginal(quad, edgeMap.scaleX, edgeMap.scaleY);
}

/** Converts a quad from `natural_px` to `working_px` using the edge map's exact scales. */
export function naturalQuadToWorking(quad: Quad, edgeMap: EdgeMapInput): Quad {
  return [
    naturalPointToWorking(quad[0], edgeMap),
    naturalPointToWorking(quad[1], edgeMap),
    naturalPointToWorking(quad[2], edgeMap),
    naturalPointToWorking(quad[3], edgeMap),
  ];
}
