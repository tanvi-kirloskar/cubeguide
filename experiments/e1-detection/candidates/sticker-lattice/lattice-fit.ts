import type { Point2D, Quad } from '../../../../src/core/types';
import {
  applyHomography,
  estimateCellWidthFromQuad,
  normalizeCornerOrder,
  rotateQuadIndices,
  UNIT_STICKER_CENTERS,
  distance2D,
} from '../../../../src/vision/geometry';
import { workingQuadToNatural } from '../edge-baseline';
import { checkCandidateQuad, type QuadCheckOptions } from '../shared/quad-checks';
import type { EdgeMapInput, LatticeCandidate, ObservedTileRegion } from '../types';
import {
  computeFitResiduals,
  fitHomographyDLT,
  projectUnitQuadFromHomography,
} from './homography-fit';

/**
 * Spatial 3x3 perspective lattice grouping & fitting for Candidate B.
 *
 * Principles:
 * - Never invents missing sticker centres: unobserved slots stay `null` in
 *   `slotAssignments` and are recorded in `missingSlots`.
 * - Never forces an incomplete lattice into an accepted cube face: acceptance
 *   requires `>= minAcceptObservedSlots` (default `6` of 9) spanning at least
 *   2 rows and 2 columns, low reprojection residual, and a valid convex CW
 *   projected quad.
 * - Flags `isAmbiguous: true` when multiple competing regions fall inside a
 *   slot's snap radius.
 * - Strictly independent of Candidate A's proposal generation and scoring.
 */

export interface LatticeFitOptions {
  /** Minimum observed tiles required to accept a lattice as a cube-face candidate (default `6`). */
  readonly minAcceptObservedSlots?: number;
  /** Minimum observed tiles required to attempt a projective DLT fit (default `4`). */
  readonly minFitObservedSlots?: number;
  /** Allowed area ratio range `[1/r, r]` for perspective-compatible neighbour tiles (default `4.0`). */
  readonly maxNeighborAreaRatio?: number;
  /** Maximum neighbour centre distance as a multiple of `sqrt(meanArea)` (default `2.6`). */
  readonly maxNeighborDistFactor?: number;
  /** Allowed angle range between the two initial basis vectors in degrees (default `[35°, 145°]`). */
  readonly minBasisAngleDeg?: number;
  readonly maxBasisAngleDeg?: number;
  /** Maximum length ratio between the two initial basis vectors (default `2.5`). */
  readonly maxBasisLengthRatio?: number;
  /** Snap tolerance around each predicted tile centre, in cell-width units (default `0.38`). */
  readonly snapRadiusCellRatio?: number;
  /** Maximum RMSE residual normalized by cell width (default `0.12`). */
  readonly maxRmseResidualRatio?: number;
  /** Maximum single-tile residual normalized by cell width (default `0.22`). */
  readonly maxSingleResidualRatio?: number;
  /** Maximum number of seed regions tried (bounds worst-case runtime, default `32`). */
  readonly maxSeeds?: number;
  /** Mean corner distance ratio below which two lattice quads are deduplicated (default `0.15`). */
  readonly duplicateCornerDistRatio?: number;
  readonly quadChecks?: QuadCheckOptions;
}

export const DEFAULT_LATTICE_FIT_OPTIONS: Required<Omit<LatticeFitOptions, 'quadChecks'>> =
  Object.freeze({
    minAcceptObservedSlots: 6,
    minFitObservedSlots: 4,
    maxNeighborAreaRatio: 4.0,
    maxNeighborDistFactor: 2.6,
    minBasisAngleDeg: 35,
    maxBasisAngleDeg: 145,
    maxBasisLengthRatio: 2.5,
    snapRadiusCellRatio: 0.38,
    maxRmseResidualRatio: 0.12,
    maxSingleResidualRatio: 0.22,
    maxSeeds: 32,
    duplicateCornerDistRatio: 0.15,
  });

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function vectorAngleDeg(ax: number, ay: number, bx: number, by: number): number {
  const la = Math.hypot(ax, ay);
  const lb = Math.hypot(bx, by);
  if (la <= 1e-6 || lb <= 1e-6) return 0;
  const cos = Math.min(1, Math.max(-1, (ax * bx + ay * by) / (la * lb)));
  return (Math.acos(cos) * 180) / Math.PI;
}

function cyclicMeanCornerDistance(a: Quad, b: Quad): number {
  let best = Number.POSITIVE_INFINITY;
  for (const shift of [0, 1, 2, 3] as const) {
    const sb = rotateQuadIndices(b, shift);
    let sum = 0;
    for (let i = 0; i < 4; i += 1) {
      sum += distance2D(a[i]!, sb[i]!);
    }
    const mean = sum / 4;
    if (mean < best) best = mean;
  }
  return best;
}

interface SnapResult {
  readonly assignments: (ObservedTileRegion | null)[];
  readonly ambiguousSlotCount: number;
}

function snapRegionsToPredictions(
  regions: readonly ObservedTileRegion[],
  predictions: readonly Point2D[],
  snapRadiusPx: number,
  seedArea: number,
  maxAreaRatio: number,
): SnapResult {
  const candidates: { slot: number; region: ObservedTileRegion; dist: number }[] = [];
  let ambiguousSlotCount = 0;

  for (let slot = 0; slot < 9; slot += 1) {
    const pred = predictions[slot]!;
    const hits: { region: ObservedTileRegion; dist: number }[] = [];
    for (const region of regions) {
      const ratio =
        region.areaWorkingPx2 >= seedArea
          ? region.areaWorkingPx2 / seedArea
          : seedArea / region.areaWorkingPx2;
      if (ratio > maxAreaRatio) continue;
      const dist = distance2D(region.workingCentroid, pred);
      if (dist <= snapRadiusPx) {
        hits.push({ region, dist });
        candidates.push({ slot, region, dist });
      }
    }
    if (hits.length >= 2) {
      ambiguousSlotCount += 1;
    }
  }

  // Deterministic greedy 1-to-1 matching by smallest distance.
  candidates.sort((a, b) =>
    a.dist !== b.dist
      ? a.dist - b.dist
      : a.slot !== b.slot
        ? a.slot - b.slot
        : a.region.regionId - b.region.regionId,
  );
  const assignments: (ObservedTileRegion | null)[] = new Array<ObservedTileRegion | null>(9).fill(null);
  const usedRegions = new Set<number>();

  for (const c of candidates) {
    if (assignments[c.slot] !== null || usedRegions.has(c.region.regionId)) continue;
    assignments[c.slot] = c.region;
    usedRegions.add(c.region.regionId);
  }

  return { assignments, ambiguousSlotCount };
}

function countRowColSpan(assignments: readonly (ObservedTileRegion | null)[]): {
  readonly rows: number;
  readonly cols: number;
  readonly count: number;
} {
  const rowSet = new Set<number>();
  const colSet = new Set<number>();
  let count = 0;
  for (let i = 0; i < 9; i += 1) {
    if (assignments[i] !== null) {
      rowSet.add(Math.floor(i / 3));
      colSet.add(i % 3);
      count += 1;
    }
  }
  return { rows: rowSet.size, cols: colSet.size, count };
}

function computeScaleUniformity(assignments: readonly (ObservedTileRegion | null)[]): number {
  const sizes: number[] = [];
  for (const r of assignments) {
    if (r !== null) sizes.push(Math.sqrt(r.areaWorkingPx2));
  }
  if (sizes.length < 2) return 0;
  const mean = sizes.reduce((a, b) => a + b, 0) / sizes.length;
  if (mean <= 1e-6) return 0;
  const variance = sizes.reduce((acc, v) => acc + (v - mean) * (v - mean), 0) / sizes.length;
  const cv = Math.sqrt(variance) / mean;
  return clamp01(1 - cv);
}

/** Deduplicates lattice hypotheses with identical slot sets or near-identical projected quads. */
export function deduplicateLatticeCandidates(
  candidates: readonly LatticeCandidate[],
  duplicateCornerDistRatio = DEFAULT_LATTICE_FIT_OPTIONS.duplicateCornerDistRatio,
): readonly LatticeCandidate[] {
  const sorted = [...candidates].sort((a, b) => {
    if (b.score.total !== a.score.total) return b.score.total - a.score.total;
    return a.id.localeCompare(b.id);
  });

  const kept: LatticeCandidate[] = [];
  const keptRegionSets: string[] = [];

  for (const cand of sorted) {
    const regionKey = cand.slotAssignments
      .filter((r): r is number => r !== null)
      .sort((a, b) => a - b)
      .join(',');

    let isDup = false;
    for (let i = 0; i < kept.length; i += 1) {
      if (regionKey.length > 0 && regionKey === keptRegionSets[i]) {
        isDup = true;
        break;
      }
      const existing = kept[i]!;
      if (cand.inferredWorkingQuad !== null && existing.inferredWorkingQuad !== null) {
        const scale = Math.max(
          estimateCellWidthFromQuad(cand.inferredWorkingQuad),
          estimateCellWidthFromQuad(existing.inferredWorkingQuad),
        );
        if (
          scale > 0 &&
          cyclicMeanCornerDistance(cand.inferredWorkingQuad, existing.inferredWorkingQuad) / scale <=
            duplicateCornerDistRatio
        ) {
          isDup = true;
          break;
        }
      }
    }
    if (!isDup) {
      kept.push(cand);
      keptRegionSets.push(regionKey);
    }
  }
  return kept;
}

/** Fits 3x3 perspective lattice hypotheses from extracted tile regions (zero GT usage). */
export function fitStickerLattices(
  regions: readonly ObservedTileRegion[],
  edgeMap: EdgeMapInput,
  options?: LatticeFitOptions,
): {
  readonly accepted: readonly LatticeCandidate[];
  readonly rejected: readonly LatticeCandidate[];
  readonly rawHypothesisCount: number;
} {
  const opts: Required<Omit<LatticeFitOptions, 'quadChecks'>> = {
    minAcceptObservedSlots:
      options?.minAcceptObservedSlots ?? DEFAULT_LATTICE_FIT_OPTIONS.minAcceptObservedSlots,
    minFitObservedSlots:
      options?.minFitObservedSlots ?? DEFAULT_LATTICE_FIT_OPTIONS.minFitObservedSlots,
    maxNeighborAreaRatio:
      options?.maxNeighborAreaRatio ?? DEFAULT_LATTICE_FIT_OPTIONS.maxNeighborAreaRatio,
    maxNeighborDistFactor:
      options?.maxNeighborDistFactor ?? DEFAULT_LATTICE_FIT_OPTIONS.maxNeighborDistFactor,
    minBasisAngleDeg: options?.minBasisAngleDeg ?? DEFAULT_LATTICE_FIT_OPTIONS.minBasisAngleDeg,
    maxBasisAngleDeg: options?.maxBasisAngleDeg ?? DEFAULT_LATTICE_FIT_OPTIONS.maxBasisAngleDeg,
    maxBasisLengthRatio:
      options?.maxBasisLengthRatio ?? DEFAULT_LATTICE_FIT_OPTIONS.maxBasisLengthRatio,
    snapRadiusCellRatio:
      options?.snapRadiusCellRatio ?? DEFAULT_LATTICE_FIT_OPTIONS.snapRadiusCellRatio,
    maxRmseResidualRatio:
      options?.maxRmseResidualRatio ?? DEFAULT_LATTICE_FIT_OPTIONS.maxRmseResidualRatio,
    maxSingleResidualRatio:
      options?.maxSingleResidualRatio ?? DEFAULT_LATTICE_FIT_OPTIONS.maxSingleResidualRatio,
    maxSeeds: options?.maxSeeds ?? DEFAULT_LATTICE_FIT_OPTIONS.maxSeeds,
    duplicateCornerDistRatio:
      options?.duplicateCornerDistRatio ?? DEFAULT_LATTICE_FIT_OPTIONS.duplicateCornerDistRatio,
  };

  if (regions.length < opts.minFitObservedSlots) {
    return { accepted: [], rejected: [], rawHypothesisCount: 0 };
  }

  // Deterministic seed order: largest area first, then stable regionId.
  const orderedSeeds = [...regions]
    .sort((a, b) =>
      b.areaWorkingPx2 !== a.areaWorkingPx2
        ? b.areaWorkingPx2 - a.areaWorkingPx2
        : a.regionId - b.regionId,
    )
    .slice(0, opts.maxSeeds);

  const rawCandidates: LatticeCandidate[] = [];
  const seenInitialKeys = new Set<string>();

  for (const seed of orderedSeeds) {
    // Collect perspective-compatible local neighbours.
    const neighbors = regions
      .filter((r) => {
        if (r.regionId === seed.regionId) return false;
        const areaRatio =
          r.areaWorkingPx2 >= seed.areaWorkingPx2
            ? r.areaWorkingPx2 / seed.areaWorkingPx2
            : seed.areaWorkingPx2 / r.areaWorkingPx2;
        if (areaRatio > opts.maxNeighborAreaRatio) return false;
        const avgScale = Math.sqrt((r.areaWorkingPx2 + seed.areaWorkingPx2) * 0.5);
        return distance2D(r.workingCentroid, seed.workingCentroid) <= opts.maxNeighborDistFactor * avgScale;
      })
      .sort(
        (a, b) =>
          distance2D(a.workingCentroid, seed.workingCentroid) -
          distance2D(b.workingCentroid, seed.workingCentroid),
      )
      .slice(0, 6);

    for (let i = 0; i < neighbors.length; i += 1) {
      for (let j = i + 1; j < neighbors.length; j += 1) {
        const u = neighbors[i]!;
        const v = neighbors[j]!;
        const ux = u.workingCentroid.x - seed.workingCentroid.x;
        const uy = u.workingCentroid.y - seed.workingCentroid.y;
        const vx = v.workingCentroid.x - seed.workingCentroid.x;
        const vy = v.workingCentroid.y - seed.workingCentroid.y;
        const lu = Math.hypot(ux, uy);
        const lv = Math.hypot(vx, vy);
        if (lu < 6 || lv < 6) continue;
        const lenRatio = Math.max(lu, lv) / Math.min(lu, lv);
        if (lenRatio > opts.maxBasisLengthRatio) continue;
        const ang = vectorAngleDeg(ux, uy, vx, vy);
        if (ang < opts.minBasisAngleDeg || ang > opts.maxBasisAngleDeg) continue;

        const stepEst = (lu + lv) * 0.5;
        const snapRadiusPx = stepEst * opts.snapRadiusCellRatio;

        // Try two complementary seed anchors: (0,0) corner AND (1,1) centre tile.
        const anchors: readonly { name: string; r0: number; c0: number }[] = [
          { name: 'corner', r0: 0, c0: 0 },
          { name: 'center', r0: 1, c0: 1 },
        ];

        for (const anchor of anchors) {
          const initialPreds: Point2D[] = [];
          for (let row = 0; row < 3; row += 1) {
            for (let col = 0; col < 3; col += 1) {
              const dc = col - anchor.c0;
              const dr = row - anchor.r0;
              initialPreds.push({
                x: seed.workingCentroid.x + dc * ux + dr * vx,
                y: seed.workingCentroid.y + dc * uy + dr * vy,
              });
            }
          }

          const initSnap = snapRegionsToPredictions(
            regions,
            initialPreds,
            snapRadiusPx,
            seed.areaWorkingPx2,
            opts.maxNeighborAreaRatio,
          );
          const initSpan = countRowColSpan(initSnap.assignments);
          if (initSpan.count < opts.minFitObservedSlots || initSpan.rows < 2 || initSpan.cols < 2) {
            continue;
          }

          const initKey = initSnap.assignments
            .map((r) => (r ? r.regionId : -1))
            .join(':');
          if (seenInitialKeys.has(initKey)) continue;
          seenInitialKeys.add(initKey);

          // Fit initial projective homography from matched centres -> UNIT_STICKER_CENTERS.
          const fitPairs = (assign: readonly (ObservedTileRegion | null)[]) => {
            const src: Point2D[] = [];
            const dst: Point2D[] = [];
            for (let s = 0; s < 9; s += 1) {
              if (assign[s] !== null) {
                src.push(UNIT_STICKER_CENTERS[s]!);
                dst.push(assign[s]!.workingCentroid);
              }
            }
            return { src, dst };
          };

          const initPairs = fitPairs(initSnap.assignments);
          const h1 = fitHomographyDLT(initPairs.src, initPairs.dst);
          if (h1 === null) continue;

          // Single refinement pass using projective predictions from h1.
          const projPreds: Point2D[] = [];
          let projValid = true;
          for (let s = 0; s < 9; s += 1) {
            const p = applyHomography(h1.forward, UNIT_STICKER_CENTERS[s]!);
            if (p === null) {
              projValid = false;
              break;
            }
            projPreds.push(p);
          }
          if (!projValid) continue;

          const refinedSnap = snapRegionsToPredictions(
            regions,
            projPreds,
            snapRadiusPx,
            seed.areaWorkingPx2,
            opts.maxNeighborAreaRatio,
          );
          const finalSpan = countRowColSpan(refinedSnap.assignments);
          if (finalSpan.count < opts.minFitObservedSlots) continue;

          const finalPairs = fitPairs(refinedSnap.assignments);
          const hFinal = fitHomographyDLT(finalPairs.src, finalPairs.dst);
          if (hFinal === null) continue;

          const rawWorkingQuad = projectUnitQuadFromHomography(hFinal);
          const workingQuad =
            rawWorkingQuad !== null &&
            rawWorkingQuad.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))
              ? normalizeCornerOrder(rawWorkingQuad)
              : null;
          const naturalQuad =
            workingQuad !== null ? workingQuadToNatural(workingQuad, edgeMap) : null;

          const workingCellWidth =
            workingQuad !== null ? estimateCellWidthFromQuad(workingQuad) : stepEst;
          const residuals = computeFitResiduals(hFinal, finalPairs.src, finalPairs.dst);
          const rmseRatio =
            residuals !== null && workingCellWidth > 1e-6
              ? residuals.rmsePx / workingCellWidth
              : null;
          const maxRatio =
            residuals !== null && workingCellWidth > 1e-6
              ? residuals.maxPx / workingCellWidth
              : null;

          const quadCheck =
            workingQuad !== null
              ? checkCandidateQuad(
                  workingQuad,
                  edgeMap.workingWidth,
                  edgeMap.workingHeight,
                  options?.quadChecks,
                )
              : null;

          const rejectionReasons: string[] = [];
          if (finalSpan.count < opts.minAcceptObservedSlots) {
            rejectionReasons.push('insufficient_observed_slots');
          }
          if (finalSpan.rows < 2 || finalSpan.cols < 2) {
            rejectionReasons.push('degenerate_grid_span');
          }
          if (workingQuad === null || quadCheck === null || !quadCheck.ok) {
            rejectionReasons.push(
              ...(quadCheck && quadCheck.rejectionReasons.length > 0
                ? quadCheck.rejectionReasons
                : ['invalid_projected_quad']),
            );
          }
          if (rmseRatio === null || rmseRatio > opts.maxRmseResidualRatio) {
            rejectionReasons.push('grid_fit_residual_exceeded');
          }
          if (maxRatio === null || maxRatio > opts.maxSingleResidualRatio) {
            rejectionReasons.push('max_center_residual_exceeded');
          }

          const slotAssignments = refinedSnap.assignments.map((r) => (r ? r.regionId : null));
          const missingSlots: number[] = [];
          for (let s = 0; s < 9; s += 1) {
            if (slotAssignments[s] === null) missingSlots.push(s);
          }

          const completeness = finalSpan.count / 9;
          const fitScore =
            rmseRatio !== null ? clamp01(1 - rmseRatio / 0.15) : 0;
          const uniformity = computeScaleUniformity(refinedSnap.assignments);
          const spread = (finalSpan.rows + finalSpan.cols) / 6;
          const total = clamp01(0.4 * completeness + 0.35 * fitScore + 0.15 * uniformity + 0.1 * spread);

          rawCandidates.push({
            kind: 'sticker_lattice',
            id: `b_s${seed.regionId}_${anchor.name}_${u.regionId}_${v.regionId}`,
            observedRegions: refinedSnap.assignments.filter(
              (r): r is ObservedTileRegion => r !== null,
            ),
            slotAssignments,
            missingSlots,
            inferredQuad: rejectionReasons.includes('invalid_projected_quad') ? null : naturalQuad,
            inferredWorkingQuad: rejectionReasons.includes('invalid_projected_quad')
              ? null
              : workingQuad,
            gridFitResidualRatio: rmseRatio,
            maxCenterResidualRatio: maxRatio,
            estimatedCellWidthNaturalPx:
              naturalQuad !== null ? estimateCellWidthFromQuad(naturalQuad) : null,
            score: {
              total,
              components: {
                completeness,
                fit: fitScore,
                uniformity,
                spread,
              },
            },
            isAmbiguous: initSnap.ambiguousSlotCount > 0 || refinedSnap.ambiguousSlotCount > 0,
            rejectionReasons,
          });
        }
      }
    }
  }

  return {
    accepted: deduplicateLatticeCandidates(
      rawCandidates.filter((c) => c.rejectionReasons.length === 0),
      opts.duplicateCornerDistRatio,
    ),
    rejected: deduplicateLatticeCandidates(
      rawCandidates.filter((c) => c.rejectionReasons.length > 0),
      opts.duplicateCornerDistRatio,
    ),
    rawHypothesisCount: rawCandidates.length,
  };
}
