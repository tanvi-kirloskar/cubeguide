import { workingPointToNatural } from '../edge-baseline';
import { labelConnectedComponents } from '../shared/connected-components';
import type { EdgeMapInput, ObservedTileRegion } from '../types';

/**
 * Enclosed non-edge tile-region extractor for Candidate B (sticker-centre lattice).
 *
 * Uses Stage 1's shared `labelConnectedComponents` with:
 * - `foregroundMode: 'zero'` (regions enclosed by edges, NOT the edges themselves)
 * - **`connectivity: 4`** (critical topology invariant: 8-connected NMS edges are
 *   watertight against 4-connected interior flood fill, preventing leakage through
 *   diagonal rounded-tile corner pixels!)
 *
 * Physical-cube considerations:
 * - Accepts BOTH rounded-square outer tiles AND the circular centre cap (`S4`).
 * - Excludes border-touching regions (background leaks or frame-clipped blobs).
 * - Uses zero colour assumptions and zero Candidate A code.
 */

export interface TileRegionOptions {
  /** Minimum region area fraction of working image area (default `0.0005` ≈ 115 px at 640x360). */
  readonly minAreaRatio?: number;
  /** Maximum region area fraction of working image area (default `0.12` ≈ slightly above 1/9). */
  readonly maxAreaRatio?: number;
  /** Maximum bounding-box `max(w, h) / min(w, h)` (permits perspective tilt while rejecting strips). */
  readonly maxAspectRatio?: number;
  /** Minimum `area / bboxArea` (circle ≈ 0.785, rounded square ≈ 0.85–0.92). */
  readonly minExtent?: number;
  /** Minimum boundary-proxy circularity `4π*area / boundaryCount²` (generous for pixel staircases). */
  readonly minCircularity?: number;
  /** Minimum bounding-box side in `working_px` (default `10`). */
  readonly minBboxSidePx?: number;
}

export const DEFAULT_TILE_REGION_OPTIONS: Required<TileRegionOptions> = Object.freeze({
  minAreaRatio: 0.0005,
  maxAreaRatio: 0.12,
  maxAspectRatio: 2.5,
  minExtent: 0.45,
  minCircularity: 0.25,
  minBboxSidePx: 10,
});

export interface TileExtractionResult {
  readonly regions: readonly ObservedTileRegion[];
  readonly totalZeroComponents: number;
  readonly borderRejectedCount: number;
  readonly shapeRejectedCount: number;
}

/** Extracts plausible tile-like enclosed non-edge regions from a frozen `EdgeMapInput`. */
export function extractTileRegions(
  edgeMap: EdgeMapInput,
  options?: TileRegionOptions,
): TileExtractionResult {
  const minAreaRatio = options?.minAreaRatio ?? DEFAULT_TILE_REGION_OPTIONS.minAreaRatio;
  const maxAreaRatio = options?.maxAreaRatio ?? DEFAULT_TILE_REGION_OPTIONS.maxAreaRatio;
  const maxAspectRatio = options?.maxAspectRatio ?? DEFAULT_TILE_REGION_OPTIONS.maxAspectRatio;
  const minExtent = options?.minExtent ?? DEFAULT_TILE_REGION_OPTIONS.minExtent;
  const minCircularity = options?.minCircularity ?? DEFAULT_TILE_REGION_OPTIONS.minCircularity;
  const minBboxSidePx = options?.minBboxSidePx ?? DEFAULT_TILE_REGION_OPTIONS.minBboxSidePx;

  const workingArea = edgeMap.workingWidth * edgeMap.workingHeight;
  const minAreaPx = Math.max(25, Math.round(workingArea * minAreaRatio));
  const maxAreaPx = Math.max(minAreaPx, Math.round(workingArea * maxAreaRatio));

  // 4-connectivity on zero pixels ensures 8-connected NMS rounded-tile edges are watertight.
  const ccl = labelConnectedComponents(edgeMap.edges, edgeMap.workingWidth, edgeMap.workingHeight, {
    connectivity: 4,
    foregroundMode: 'zero',
  });

  const regions: ObservedTileRegion[] = [];
  let borderRejectedCount = 0;
  let shapeRejectedCount = 0;

  for (const comp of ccl.components) {
    if (comp.touchesBorder) {
      borderRejectedCount += 1;
      continue;
    }
    if (comp.areaPx < minAreaPx || comp.areaPx > maxAreaPx) {
      shapeRejectedCount += 1;
      continue;
    }
    if (comp.bbox.width < minBboxSidePx || comp.bbox.height < minBboxSidePx) {
      shapeRejectedCount += 1;
      continue;
    }

    const longSide = Math.max(comp.bbox.width, comp.bbox.height);
    const shortSide = Math.min(comp.bbox.width, comp.bbox.height);
    const aspectRatio = shortSide > 0 ? longSide / shortSide : Number.POSITIVE_INFINITY;
    const bboxArea = comp.bbox.width * comp.bbox.height;
    const extent = bboxArea > 0 ? comp.areaPx / bboxArea : 0;
    const perim = comp.boundaryPixelCount;
    const circularity = perim > 0 ? (4 * Math.PI * comp.areaPx) / (perim * perim) : 0;

    if (
      aspectRatio > maxAspectRatio ||
      extent < minExtent ||
      circularity < minCircularity
    ) {
      shapeRejectedCount += 1;
      continue;
    }

    regions.push({
      regionId: comp.id,
      centroid: workingPointToNatural(comp.centroid, edgeMap),
      workingCentroid: comp.centroid,
      areaWorkingPx2: comp.areaPx,
      aspectRatio,
      extent,
      solidity: null,
      circularity,
      touchesBorder: comp.touchesBorder,
    });
  }

  return {
    regions,
    totalZeroComponents: ccl.components.length,
    borderRejectedCount,
    shapeRejectedCount,
  };
}
