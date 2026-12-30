import type { DetectionResult, Point2D, Quad } from '../../core/types';
import {
  computeHomography,
  distance2D,
  isClockwiseQuad,
  isConvexQuad,
  normalizeCornerOrder,
  signedQuadArea,
  UNIT_STICKER_CENTERS,
  type Matrix3x3,
} from '../geometry';
import { applyGaussianBlur } from './gaussian-blur';
import { applyHysteresisThreshold } from './hysteresis';
import {
  downsampleRgba,
  mapQuadToOriginal,
  toGrayscale,
  validateImageFrame,
} from './image-ops';
import type { FaceDetector, ImageFrame } from './index';
import { applyNonMaximumSuppression } from './nms';
import { computeSobelGradients } from './sobel';

/**
 * Production classical-CV cube-face detector.
 *
 * Pipeline (reuses `src/vision/detection` and `src/vision/geometry` primitives):
 *   aspect-preserving downsample -> BT.601 grayscale -> Gaussian 3x3 -> Sobel
 *   -> quantized 4-bin NMS -> dual-threshold hysteresis -> direction-guided
 *   Hough line extraction -> straight-line quad assembly -> strict geometry,
 *   winding & bounds validation -> homography-cached grid & per-seam scoring
 *   -> IoU + corner-distance NMS deduplication -> conservative status gating.
 *
 * Limitations:
 * - Heuristic classical CV score, NOT a calibrated probability.
 * - Synthetic test performance does NOT establish real-world accuracy.
 * - Ambiguous or marginal candidates return `'low_confidence'`, never `'detected'`.
 */

export const CUBE_FACE_DETECTOR_NAME = 'cubeguide-classical-face-detector' as const;
export const CUBE_FACE_DETECTOR_VERSION = '0.1.0' as const;

export interface QuadValidationOptions {
  readonly minAreaRatio?: number;
  readonly maxAreaRatio?: number;
  readonly maxEdgeLengthRatio?: number;
  readonly minInteriorAngleDeg?: number;
  readonly maxInteriorAngleDeg?: number;
  readonly boundsMarginPx?: number;
}

export interface QuadValidationOutcome {
  readonly valid: boolean;
  readonly reasons: readonly string[];
  readonly areaRatio: number;
  readonly edgeLengthRatio: number;
}

export interface CubeFaceDetectorOptions {
  readonly maxWorkingWidth?: number;
  readonly maxWorkingHeight?: number;
  readonly lowThreshold?: number;
  readonly highThreshold?: number;
  readonly maxLines?: number;
  readonly maxProposals?: number;
  readonly edgeTolerancePx?: number;
  readonly minOuterEdgeSupport?: number;
  readonly minSingleEdgeSupport?: number;
  readonly minInternalLineSupport?: number;
  readonly minStrongInternalSeams?: number;
  readonly minSeamSupport?: number;
  readonly minInteriorContrast?: number;
  readonly maxTileInteriorSupport?: number;
  readonly minAcceptScore?: number;
  readonly minDetectedConfidence?: number;
  readonly ambiguityMarginThreshold?: number;
  readonly nmsIoUThreshold?: number;
  readonly duplicateCornerDistRatio?: number;
  readonly quadValidation?: QuadValidationOptions;
}

const DEFAULT_DETECTOR_OPTIONS = Object.freeze({
  maxWorkingWidth: 480,
  maxWorkingHeight: 270,
  lowThreshold: 25,
  highThreshold: 75,
  maxLines: 18,
  maxProposals: 72,
  edgeTolerancePx: 2,
  minOuterEdgeSupport: 0.55,
  minSingleEdgeSupport: 0.35,
  minInternalLineSupport: 0.28,
  minStrongInternalSeams: 3,
  minSeamSupport: 0.2,
  minInteriorContrast: 0.15,
  maxTileInteriorSupport: 0.35,
  minAcceptScore: 0.42,
  minDetectedConfidence: 0.62,
  ambiguityMarginThreshold: 0.12,
  nmsIoUThreshold: 0.3,
  duplicateCornerDistRatio: 0.15,
});

const DEFAULT_QUAD_VALIDATION: Required<QuadValidationOptions> = Object.freeze({
  minAreaRatio: 0.03,
  maxAreaRatio: 0.85,
  maxEdgeLengthRatio: 3.5,
  minInteriorAngleDeg: 30,
  maxInteriorAngleDeg: 150,
  boundsMarginPx: 2,
});

const EPS = 1e-9;

interface HoughPeak {
  readonly rho: number;
  readonly thetaDeg: number;
  readonly cosT: number;
  readonly sinT: number;
  readonly votes: number;
}

interface SeamSupport {
  readonly outerPerEdge: readonly [number, number, number, number];
  readonly outerMean: number;
  readonly internalPerSeam: readonly [number, number, number, number];
  readonly internalMean: number;
  readonly strongSeamCount: number;
  readonly interiorSupport: number;
  readonly contrast: number;
}

interface ScoredCandidate {
  readonly id: string;
  readonly workingQuad: Quad;
  readonly naturalQuad: Quad;
  readonly score: number;
  readonly support: SeamSupport;
  readonly cellWidth: number;
  readonly balancedSeams: boolean;
}

interface UvPlan {
  readonly outerEdges: readonly [Float64Array, Float64Array, Float64Array, Float64Array];
  readonly internalSeams: readonly [Float64Array, Float64Array, Float64Array, Float64Array];
  readonly interior: Float64Array;
}

const DEFAULT_UV_PLAN: UvPlan = buildUvPlan();

function buildUvPlan(): UvPlan {
  const outerCount = 24;
  const top: number[] = [];
  const right: number[] = [];
  const bottom: number[] = [];
  const left: number[] = [];
  for (let i = 0; i < outerCount; i += 1) {
    const t = (i + 0.5) / outerCount;
    top.push(t, 0);
    right.push(1, t);
    bottom.push(t, 1);
    left.push(0, t);
  }

  const lineSamples = 20;
  const skip = 0.06;
  const v1: number[] = [];
  const v2: number[] = [];
  const h1: number[] = [];
  const h2: number[] = [];
  for (let i = 0; i < lineSamples; i += 1) {
    const t = (i + 0.5) / lineSamples;
    if (Math.abs(t - 1 / 3) < skip || Math.abs(t - 2 / 3) < skip) continue;
    v1.push(1 / 3, t);
    v2.push(2 / 3, t);
    h1.push(t, 1 / 3);
    h2.push(t, 2 / 3);
  }

  const interior: number[] = [];
  const patchPerAxis = 3;
  for (let i = 0; i < UNIT_STICKER_CENTERS.length; i += 1) {
    const center = UNIT_STICKER_CENTERS[i]!;
    const r = i === 4 ? 0.04 : 0.06;
    for (let iy = 0; iy < patchPerAxis; iy += 1) {
      const dy = ((iy / (patchPerAxis - 1)) * 2 - 1) * r;
      for (let ix = 0; ix < patchPerAxis; ix += 1) {
        const dx = ((ix / (patchPerAxis - 1)) * 2 - 1) * r;
        interior.push(center.x + dx, center.y + dy);
      }
    }
  }

  return {
    outerEdges: [
      Float64Array.from(top),
      Float64Array.from(right),
      Float64Array.from(bottom),
      Float64Array.from(left),
    ],
    internalSeams: [
      Float64Array.from(v1),
      Float64Array.from(v2),
      Float64Array.from(h1),
      Float64Array.from(h2),
    ],
    interior: Float64Array.from(interior),
  };
}

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return value < 0 ? 0 : value > 1 ? 1 : value;
}

function angleDiffDeg180(a: number, b: number): number {
  const diff = Math.abs(a - b) % 180;
  return diff > 90 ? 180 - diff : diff;
}

function interiorAngleDeg(prev: Point2D, curr: Point2D, next: Point2D): number {
  const v1x = prev.x - curr.x;
  const v1y = prev.y - curr.y;
  const v2x = next.x - curr.x;
  const v2y = next.y - curr.y;
  const len1 = Math.hypot(v1x, v1y);
  const len2 = Math.hypot(v2x, v2y);
  if (len1 === 0 || len2 === 0) return Number.NaN;
  const cosTheta = Math.min(1, Math.max(-1, (v1x * v2x + v1y * v2y) / (len1 * len2)));
  return (Math.acos(cosTheta) * 180) / Math.PI;
}

/** Validates quadrilateral geometry, clockwise winding, dimensions, homography, and bounds. */
export function validateDetectedQuad(
  quad: Quad,
  imageWidth: number,
  imageHeight: number,
  options?: QuadValidationOptions,
): QuadValidationOutcome {
  if (!Number.isFinite(imageWidth) || imageWidth <= 0 || !Number.isFinite(imageHeight) || imageHeight <= 0) {
    return { valid: false, reasons: ['invalid_image_dimensions'], areaRatio: 0, edgeLengthRatio: 0 };
  }

  const opts: Required<QuadValidationOptions> = {
    minAreaRatio: options?.minAreaRatio ?? DEFAULT_QUAD_VALIDATION.minAreaRatio,
    maxAreaRatio: options?.maxAreaRatio ?? DEFAULT_QUAD_VALIDATION.maxAreaRatio,
    maxEdgeLengthRatio: options?.maxEdgeLengthRatio ?? DEFAULT_QUAD_VALIDATION.maxEdgeLengthRatio,
    minInteriorAngleDeg: options?.minInteriorAngleDeg ?? DEFAULT_QUAD_VALIDATION.minInteriorAngleDeg,
    maxInteriorAngleDeg: options?.maxInteriorAngleDeg ?? DEFAULT_QUAD_VALIDATION.maxInteriorAngleDeg,
    boundsMarginPx: options?.boundsMarginPx ?? DEFAULT_QUAD_VALIDATION.boundsMarginPx,
  };

  const reasons: string[] = [];
  if (!quad.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))) {
    return { valid: false, reasons: ['non_finite_coordinates'], areaRatio: 0, edgeLengthRatio: 0 };
  }

  const convex = isConvexQuad(quad);
  const clockwise = isClockwiseQuad(quad);
  const homographyValid = convex && computeHomography(quad) !== null;
  const area = Math.abs(signedQuadArea(quad));
  const areaRatio = area / (imageWidth * imageHeight);

  const edges = [
    distance2D(quad[0], quad[1]),
    distance2D(quad[1], quad[2]),
    distance2D(quad[2], quad[3]),
    distance2D(quad[3], quad[0]),
  ];
  const minEdge = Math.min(...edges);
  const maxEdge = Math.max(...edges);
  const edgeLengthRatio = minEdge > EPS ? maxEdge / minEdge : Number.POSITIVE_INFINITY;

  const angles = [
    interiorAngleDeg(quad[3], quad[0], quad[1]),
    interiorAngleDeg(quad[0], quad[1], quad[2]),
    interiorAngleDeg(quad[1], quad[2], quad[3]),
    interiorAngleDeg(quad[2], quad[3], quad[0]),
  ];

  const margin = opts.boundsMarginPx;
  const inBounds = quad.every(
    (p) =>
      p.x >= -margin &&
      p.x <= imageWidth + margin &&
      p.y >= -margin &&
      p.y <= imageHeight + margin,
  );

  if (!convex) reasons.push('non_convex_or_degenerate');
  if (!clockwise) reasons.push('not_clockwise');
  if (!homographyValid) reasons.push('invalid_homography');
  if (!inBounds) reasons.push('out_of_image_bounds');
  if (areaRatio < opts.minAreaRatio) reasons.push('area_below_min');
  if (areaRatio > opts.maxAreaRatio) reasons.push('area_above_max');
  if (!Number.isFinite(edgeLengthRatio) || edgeLengthRatio > opts.maxEdgeLengthRatio) {
    reasons.push('edge_length_ratio_exceeded');
  }
  if (angles.some((a) => !Number.isFinite(a) || a < opts.minInteriorAngleDeg)) {
    reasons.push('interior_angle_below_min');
  }
  if (angles.some((a) => !Number.isFinite(a) || a > opts.maxInteriorAngleDeg)) {
    reasons.push('interior_angle_above_max');
  }

  return {
    valid: reasons.length === 0,
    reasons,
    areaRatio,
    edgeLengthRatio: Number.isFinite(edgeLengthRatio) ? edgeLengthRatio : 0,
  };
}

function polygonArea(poly: readonly Point2D[]): number {
  if (poly.length < 3) return 0;
  let sum = 0;
  for (let i = 0; i < poly.length; i += 1) {
    const a = poly[i]!;
    const b = poly[(i + 1) % poly.length]!;
    sum += a.x * b.y - b.x * a.y;
  }
  return Math.abs(sum) * 0.5;
}

function ensureClockwisePoints(poly: readonly Point2D[]): readonly Point2D[] {
  let sum = 0;
  for (let i = 0; i < poly.length; i += 1) {
    const a = poly[i]!;
    const b = poly[(i + 1) % poly.length]!;
    sum += a.x * b.y - b.x * a.y;
  }
  return sum >= 0 ? poly : [...poly].reverse();
}

function clipPolygonByEdge(
  subject: readonly Point2D[],
  edgeStart: Point2D,
  edgeEnd: Point2D,
): Point2D[] {
  if (subject.length === 0) return [];
  const ex = edgeEnd.x - edgeStart.x;
  const ey = edgeEnd.y - edgeStart.y;
  const inside = (p: Point2D): boolean => ex * (p.y - edgeStart.y) - ey * (p.x - edgeStart.x) >= -EPS;
  const intersect = (a: Point2D, b: Point2D): Point2D => {
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const denom = ex * dy - ey * dx;
    if (Math.abs(denom) <= EPS) return a;
    const t = (ex * (edgeStart.y - a.y) - ey * (edgeStart.x - a.x)) / denom;
    return { x: a.x + t * dx, y: a.y + t * dy };
  };

  const out: Point2D[] = [];
  let prev = subject[subject.length - 1]!;
  let prevInside = inside(prev);
  for (let i = 0; i < subject.length; i += 1) {
    const curr = subject[i]!;
    const currInside = inside(curr);
    if (currInside) {
      if (!prevInside) out.push(intersect(prev, curr));
      out.push(curr);
    } else if (prevInside) {
      out.push(intersect(prev, curr));
    }
    prev = curr;
    prevInside = currInside;
  }
  return out;
}

/** Computes intersection-over-union (IoU) of two convex quadrilaterals. */
export function polygonIoU(quadA: Quad, quadB: Quad): number {
  if (!isConvexQuad(quadA) || !isConvexQuad(quadB)) return 0;
  const areaA = Math.abs(signedQuadArea(quadA));
  const areaB = Math.abs(signedQuadArea(quadB));
  if (areaA <= EPS || areaB <= EPS) return 0;

  let clipped: readonly Point2D[] = ensureClockwisePoints(quadA);
  const clipper = ensureClockwisePoints(quadB);
  for (let i = 0; i < clipper.length; i += 1) {
    clipped = clipPolygonByEdge(clipped, clipper[i]!, clipper[(i + 1) % clipper.length]!);
    if (clipped.length < 3) return 0;
  }

  const inter = polygonArea(clipped);
  const union = areaA + areaB - inter;
  return union > EPS ? clamp01(inter / union) : 0;
}

function estimateCellWidth(quad: Quad): number {
  return (
    (distance2D(quad[0], quad[1]) +
      distance2D(quad[1], quad[2]) +
      distance2D(quad[2], quad[3]) +
      distance2D(quad[3], quad[0])) /
    12
  );
}

function cyclicMeanCornerDistance(a: Quad, b: Quad): number {
  let best = Number.POSITIVE_INFINITY;
  for (let shift = 0; shift < 4; shift += 1) {
    let sum = 0;
    for (let i = 0; i < 4; i += 1) {
      sum += distance2D(a[i]!, b[(i + shift) % 4]!);
    }
    const mean = sum / 4;
    if (mean < best) best = mean;
  }
  return best;
}

function detectHoughPeaks(
  width: number,
  height: number,
  edges: Uint8Array,
  directionBins: Uint8Array,
  maxLines: number,
): readonly HoughPeak[] {
  const thetaStepDeg = 2;
  const peakNmsRhoPx = 6;
  const peakNmsThetaBins = 4;
  const minLineVotes = Math.max(16, Math.round(Math.min(width, height) * 0.08));
  const thetaCount = 90;
  const cosTable = new Float32Array(thetaCount);
  const sinTable = new Float32Array(thetaCount);
  const thetaBinsByDir: number[][] = [[], [], [], []];
  const centerAngles = [0, 45, 90, 135];

  for (let t = 0; t < thetaCount; t += 1) {
    const deg = t * thetaStepDeg;
    const rad = (deg * Math.PI) / 180;
    cosTable[t] = Math.cos(rad);
    sinTable[t] = Math.sin(rad);
    for (let dir = 0; dir < 4; dir += 1) {
      if (angleDiffDeg180(deg, centerAngles[dir]!) <= 28) {
        thetaBinsByDir[dir]!.push(t);
      }
    }
  }

  const maxRho = Math.ceil(Math.hypot(width, height));
  const rhoCount = maxRho * 2 + 1;
  const accum = new Uint32Array(thetaCount * rhoCount);

  for (let y = 0; y < height; y += 1) {
    const row = y * width;
    const py = y + 0.5;
    for (let x = 0; x < width; x += 1) {
      const idx = row + x;
      if (edges[idx]! === 0) continue;
      const px = x + 0.5;
      const bins = thetaBinsByDir[directionBins[idx]! & 3]!;
      for (let b = 0; b < bins.length; b += 1) {
        const t = bins[b]!;
        const rhoIdx = Math.round(px * cosTable[t]! + py * sinTable[t]!) + maxRho;
        if (rhoIdx >= 0 && rhoIdx < rhoCount) {
          accum[t * rhoCount + rhoIdx] = accum[t * rhoCount + rhoIdx]! + 1;
        }
      }
    }
  }

  const raw: HoughPeak[] = [];
  for (let t = 0; t < thetaCount; t += 1) {
    const rowOffset = t * rhoCount;
    for (let r = 0; r < rhoCount; r += 1) {
      const votes = accum[rowOffset + r]!;
      if (votes < minLineVotes) continue;
      raw.push({
        rho: r - maxRho,
        thetaDeg: t * thetaStepDeg,
        cosT: cosTable[t]!,
        sinT: sinTable[t]!,
        votes,
      });
    }
  }

  raw.sort((a, b) => {
    if (b.votes !== a.votes) return b.votes - a.votes;
    if (a.thetaDeg !== b.thetaDeg) return a.thetaDeg - b.thetaDeg;
    return a.rho - b.rho;
  });

  const peaks: HoughPeak[] = [];
  const thetaSupDeg = peakNmsThetaBins * thetaStepDeg;
  for (const cand of raw) {
    let suppressed = false;
    for (const existing of peaks) {
      const rawDiff = Math.abs(cand.thetaDeg - existing.thetaDeg);
      const wrapDiff = Math.min(rawDiff, 180 - rawDiff);
      if (wrapDiff > thetaSupDeg) continue;
      const rhoDist = rawDiff <= 90 ? Math.abs(cand.rho - existing.rho) : Math.abs(cand.rho + existing.rho);
      if (rhoDist <= peakNmsRhoPx) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      peaks.push(cand);
      if (peaks.length >= maxLines) break;
    }
  }

  return peaks;
}

function intersectNormalLines(l1: HoughPeak, l2: HoughPeak): Point2D | null {
  const det = l1.cosT * l2.sinT - l2.cosT * l1.sinT;
  if (!Number.isFinite(det) || Math.abs(det) <= 1e-4) return null;
  const x = (l1.rho * l2.sinT - l2.rho * l1.sinT) / det;
  const y = (l1.cosT * l2.rho - l2.cosT * l1.rho) / det;
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
  return { x, y };
}

function sampleBinarySupport(
  edges: Uint8Array,
  width: number,
  height: number,
  forward: Matrix3x3,
  uvs: Float64Array,
  tolerancePx: number,
): number {
  const count = uvs.length >> 1;
  if (count === 0) return 0;
  const maxX = width - 1;
  const maxY = height - 1;
  let hits = 0;

  for (let i = 0; i < uvs.length; i += 2) {
    const u = uvs[i]!;
    const v = uvs[i + 1]!;
    const w = forward[2][0] * u + forward[2][1] * v + forward[2][2];
    if (!Number.isFinite(w) || Math.abs(w) <= EPS) return 0;
    const px = (forward[0][0] * u + forward[0][1] * v + forward[0][2]) / w;
    const py = (forward[1][0] * u + forward[1][1] * v + forward[1][2]) / w;
    if (!Number.isFinite(px) || !Number.isFinite(py)) return 0;

    const cx = Math.floor(px);
    const cy = Math.floor(py);
    const x0 = cx - tolerancePx < 0 ? 0 : cx - tolerancePx;
    const x1 = cx + tolerancePx > maxX ? maxX : cx + tolerancePx;
    const y0 = cy - tolerancePx < 0 ? 0 : cy - tolerancePx;
    const y1 = cy + tolerancePx > maxY ? maxY : cy + tolerancePx;

    let found = false;
    for (let y = y0; y <= y1 && !found; y += 1) {
      const row = y * width;
      for (let x = x0; x <= x1; x += 1) {
        if (edges[row + x]! > 0) {
          found = true;
          break;
        }
      }
    }
    if (found) hits += 1;
  }

  return hits / count;
}

function scoreSupport(
  edges: Uint8Array,
  width: number,
  height: number,
  forward: Matrix3x3,
  tolerancePx: number,
  minSeamSupport: number,
): SeamSupport {
  const outerPerEdge: [number, number, number, number] = [
    sampleBinarySupport(edges, width, height, forward, DEFAULT_UV_PLAN.outerEdges[0], tolerancePx),
    sampleBinarySupport(edges, width, height, forward, DEFAULT_UV_PLAN.outerEdges[1], tolerancePx),
    sampleBinarySupport(edges, width, height, forward, DEFAULT_UV_PLAN.outerEdges[2], tolerancePx),
    sampleBinarySupport(edges, width, height, forward, DEFAULT_UV_PLAN.outerEdges[3], tolerancePx),
  ];
  const outerMean = (outerPerEdge[0] + outerPerEdge[1] + outerPerEdge[2] + outerPerEdge[3]) / 4;

  const internalPerSeam: [number, number, number, number] = [
    sampleBinarySupport(edges, width, height, forward, DEFAULT_UV_PLAN.internalSeams[0], tolerancePx),
    sampleBinarySupport(edges, width, height, forward, DEFAULT_UV_PLAN.internalSeams[1], tolerancePx),
    sampleBinarySupport(edges, width, height, forward, DEFAULT_UV_PLAN.internalSeams[2], tolerancePx),
    sampleBinarySupport(edges, width, height, forward, DEFAULT_UV_PLAN.internalSeams[3], tolerancePx),
  ];
  const internalMean =
    (internalPerSeam[0] + internalPerSeam[1] + internalPerSeam[2] + internalPerSeam[3]) / 4;
  const strongSeamCount = internalPerSeam.filter((v) => v >= minSeamSupport).length;
  const interiorSupport = sampleBinarySupport(
    edges,
    width,
    height,
    forward,
    DEFAULT_UV_PLAN.interior,
    tolerancePx,
  );
  return {
    outerPerEdge,
    outerMean,
    internalPerSeam,
    internalMean,
    strongSeamCount,
    interiorSupport,
    contrast: internalMean - interiorSupport,
  };
}

function deduplicateCandidates(
  candidates: readonly ScoredCandidate[],
  iouThreshold: number,
  cornerDistRatio: number,
): readonly ScoredCandidate[] {
  const sorted = [...candidates].sort((a, b) =>
    b.score !== a.score ? b.score - a.score : a.id.localeCompare(b.id),
  );
  const kept: ScoredCandidate[] = [];
  for (const cand of sorted) {
    let suppressed = false;
    for (const existing of kept) {
      if (polygonIoU(cand.workingQuad, existing.workingQuad) >= iouThreshold) {
        suppressed = true;
        break;
      }
      const scale = Math.max(cand.cellWidth, existing.cellWidth);
      if (scale > 0 && cyclicMeanCornerDistance(cand.workingQuad, existing.workingQuad) / scale <= cornerDistRatio) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) kept.push(cand);
  }
  return kept;
}

/** Creates a conservative production classical-CV `FaceDetector` for live frames. */
export function createCubeFaceDetector(options?: CubeFaceDetectorOptions): FaceDetector {
  const cfg = {
    maxWorkingWidth: options?.maxWorkingWidth ?? DEFAULT_DETECTOR_OPTIONS.maxWorkingWidth,
    maxWorkingHeight: options?.maxWorkingHeight ?? DEFAULT_DETECTOR_OPTIONS.maxWorkingHeight,
    lowThreshold: options?.lowThreshold ?? DEFAULT_DETECTOR_OPTIONS.lowThreshold,
    highThreshold: options?.highThreshold ?? DEFAULT_DETECTOR_OPTIONS.highThreshold,
    maxLines: options?.maxLines ?? DEFAULT_DETECTOR_OPTIONS.maxLines,
    maxProposals: options?.maxProposals ?? DEFAULT_DETECTOR_OPTIONS.maxProposals,
    edgeTolerancePx: options?.edgeTolerancePx ?? DEFAULT_DETECTOR_OPTIONS.edgeTolerancePx,
    minOuterEdgeSupport: options?.minOuterEdgeSupport ?? DEFAULT_DETECTOR_OPTIONS.minOuterEdgeSupport,
    minSingleEdgeSupport: options?.minSingleEdgeSupport ?? DEFAULT_DETECTOR_OPTIONS.minSingleEdgeSupport,
    minInternalLineSupport: options?.minInternalLineSupport ?? DEFAULT_DETECTOR_OPTIONS.minInternalLineSupport,
    minStrongInternalSeams: options?.minStrongInternalSeams ?? DEFAULT_DETECTOR_OPTIONS.minStrongInternalSeams,
    minSeamSupport: options?.minSeamSupport ?? DEFAULT_DETECTOR_OPTIONS.minSeamSupport,
    minInteriorContrast: options?.minInteriorContrast ?? DEFAULT_DETECTOR_OPTIONS.minInteriorContrast,
    maxTileInteriorSupport: options?.maxTileInteriorSupport ?? DEFAULT_DETECTOR_OPTIONS.maxTileInteriorSupport,
    minAcceptScore: options?.minAcceptScore ?? DEFAULT_DETECTOR_OPTIONS.minAcceptScore,
    minDetectedConfidence: options?.minDetectedConfidence ?? DEFAULT_DETECTOR_OPTIONS.minDetectedConfidence,
    ambiguityMarginThreshold: options?.ambiguityMarginThreshold ?? DEFAULT_DETECTOR_OPTIONS.ambiguityMarginThreshold,
    nmsIoUThreshold: options?.nmsIoUThreshold ?? DEFAULT_DETECTOR_OPTIONS.nmsIoUThreshold,
    duplicateCornerDistRatio: options?.duplicateCornerDistRatio ?? DEFAULT_DETECTOR_OPTIONS.duplicateCornerDistRatio,
    quadValidation: options?.quadValidation,
  };

  return {
    name: CUBE_FACE_DETECTOR_NAME,
    version: CUBE_FACE_DETECTOR_VERSION,
    detect(frame: ImageFrame): DetectionResult {
      const t0 = performance.now();
      const validation = validateImageFrame(frame);
      if (!validation.ok) {
        return {
          status: 'error',
          timestampMs: Number.isFinite(frame?.timestampMs) && frame.timestampMs >= 0 ? frame.timestampMs : 0,
          quad: null,
          confidence: 0,
          latencyMs: performance.now() - t0,
          message: `Invalid image frame: ${validation.errors.join(' ')}`,
        };
      }

      const meta = {
        ...(frame.frameIndex !== undefined ? { frameIndex: frame.frameIndex } : {}),
        ...(frame.sourceId !== undefined ? { sourceId: frame.sourceId } : {}),
      };

      try {
        const scale = Math.min(
          1,
          cfg.maxWorkingWidth / frame.width,
          cfg.maxWorkingHeight / frame.height,
        );
        const workingWidth = scale >= 1 ? frame.width : Math.max(1, Math.round(frame.width * scale));
        const workingHeight = scale >= 1 ? frame.height : Math.max(1, Math.round(frame.height * scale));
        const down = downsampleRgba(frame, workingWidth, workingHeight);
        const gray = toGrayscale(down.frame);
        const blurred = applyGaussianBlur(gray, 3);
        const sobel = computeSobelGradients(blurred);
        const nms = applyNonMaximumSuppression(sobel);
        const hyst = applyHysteresisThreshold(nms, {
          lowThreshold: cfg.lowThreshold,
          highThreshold: cfg.highThreshold,
          connectivity: 8,
        });

        const w = down.frame.width;
        const h = down.frame.height;
        const lines = detectHoughPeaks(w, h, hyst.edges, nms.directionBins, cfg.maxLines);
        if (lines.length < 4) {
          return {
            status: 'not_detected',
            timestampMs: frame.timestampMs,
            quad: null,
            confidence: 0,
            latencyMs: performance.now() - t0,
            ...meta,
            message: 'Insufficient straight edges to form a cube face.',
          };
        }

        const minSidePx = Math.max(16, Math.min(w, h) * 0.08);
        const parallelPairs: { i: number; j: number; meanTheta: number; voteSum: number }[] = [];
        for (let i = 0; i < lines.length; i += 1) {
          for (let j = i + 1; j < lines.length; j += 1) {
            const l1 = lines[i]!;
            const l2 = lines[j]!;
            if (angleDiffDeg180(l1.thetaDeg, l2.thetaDeg) > 25) continue;
            const samePolarity = Math.abs(l1.thetaDeg - l2.thetaDeg) <= 90;
            const rhoGap = samePolarity ? Math.abs(l1.rho - l2.rho) : Math.abs(l1.rho + l2.rho);
            if (rhoGap < minSidePx) continue;
            const dRad1 = (l1.thetaDeg * 2 * Math.PI) / 180;
            const dRad2 = (l2.thetaDeg * 2 * Math.PI) / 180;
            let meanTheta =
              (Math.atan2(Math.sin(dRad1) + Math.sin(dRad2), Math.cos(dRad1) + Math.cos(dRad2)) * 90) /
              Math.PI;
            if (meanTheta < 0) meanTheta += 180;
            parallelPairs.push({ i, j, meanTheta, voteSum: l1.votes + l2.votes });
          }
        }

        const proposals: { id: string; quad: Quad; voteProduct: number }[] = [];
        const boundsMargin = cfg.quadValidation?.boundsMarginPx ?? DEFAULT_QUAD_VALIDATION.boundsMarginPx;
        for (let aIdx = 0; aIdx < parallelPairs.length; aIdx += 1) {
          const pA = parallelPairs[aIdx]!;
          for (let bIdx = aIdx + 1; bIdx < parallelPairs.length; bIdx += 1) {
            const pB = parallelPairs[bIdx]!;
            if (pA.i === pB.i || pA.i === pB.j || pA.j === pB.i || pA.j === pB.j) continue;
            const pairAngle = angleDiffDeg180(pA.meanTheta, pB.meanTheta);
            if (pairAngle < 55 || pairAngle > 125) continue;
            const c0 = intersectNormalLines(lines[pA.i]!, lines[pB.i]!);
            const c1 = intersectNormalLines(lines[pA.i]!, lines[pB.j]!);
            const c2 = intersectNormalLines(lines[pA.j]!, lines[pB.j]!);
            const c3 = intersectNormalLines(lines[pA.j]!, lines[pB.i]!);
            if (!c0 || !c1 || !c2 || !c3) continue;
            if (
              [c0, c1, c2, c3].some(
                (p) => p.x < -boundsMargin || p.x > w + boundsMargin || p.y < -boundsMargin || p.y > h + boundsMargin,
              )
            ) {
              continue;
            }
            proposals.push({
              id: `l${pA.i}_${pA.j}_l${pB.i}_${pB.j}`,
              quad: [c0, c1, c2, c3],
              voteProduct: pA.voteSum * pB.voteSum,
            });
          }
        }

        proposals.sort((a, b) => (b.voteProduct !== a.voteProduct ? b.voteProduct - a.voteProduct : a.id.localeCompare(b.id)));
        const scored: ScoredCandidate[] = [];

        for (const prop of proposals.slice(0, cfg.maxProposals)) {
          const normalized = normalizeCornerOrder(prop.quad);
          const geo = validateDetectedQuad(normalized, w, h, cfg.quadValidation);
          if (!geo.valid) continue;

          const homography = computeHomography(normalized);
          if (!homography) continue;

          const support = scoreSupport(
            hyst.edges,
            w,
            h,
            homography.forward,
            cfg.edgeTolerancePx,
            cfg.minSeamSupport,
          );
          const minOuter = Math.min(...support.outerPerEdge);
          if (support.outerMean < cfg.minOuterEdgeSupport) continue;
          if (minOuter < cfg.minSingleEdgeSupport) continue;
          if (support.internalMean < cfg.minInternalLineSupport) continue;
          if (support.contrast < cfg.minInteriorContrast) continue;
          if (support.interiorSupport > cfg.maxTileInteriorSupport) continue;
          // Reject 1x3 / 3x1 strip sub-quads where fewer than 2 seams show any support.
          if (support.strongSeamCount < 2) continue;

          const edgeBalance = support.outerMean > 1e-6 ? clamp01(minOuter / support.outerMean) : 0;
          const seamBalance = clamp01(support.strongSeamCount / 4);
          const rawScore = clamp01(
            0.25 * clamp01(support.outerMean) +
              0.3 * clamp01(support.internalMean) +
              0.25 * clamp01(support.contrast) +
              0.1 * edgeBalance +
              0.1 * seamBalance,
          );
          if (rawScore < cfg.minAcceptScore) continue;

          const naturalQuad = mapQuadToOriginal(normalized, down.scaleX, down.scaleY);
          const finalGeo = validateDetectedQuad(naturalQuad, frame.width, frame.height, {
            ...cfg.quadValidation,
            boundsMarginPx: Math.max(2, (cfg.quadValidation?.boundsMarginPx ?? 2) / Math.min(down.scaleX, down.scaleY)),
          });
          if (!finalGeo.valid) continue;

          scored.push({
            id: prop.id,
            workingQuad: normalized,
            naturalQuad,
            score: rawScore,
            support,
            cellWidth: estimateCellWidth(normalized),
            balancedSeams: support.strongSeamCount >= cfg.minStrongInternalSeams,
          });
        }

        const deduped = deduplicateCandidates(
          scored,
          cfg.nmsIoUThreshold,
          cfg.duplicateCornerDistRatio,
        );
        const top = deduped[0] ?? null;
        const latencyMs = performance.now() - t0;

        if (!top) {
          return {
            status: 'not_detected',
            timestampMs: frame.timestampMs,
            quad: null,
            confidence: 0,
            latencyMs,
            ...meta,
            message: 'No valid 3×3 cube face candidate found.',
          };
        }

        const runnerUp = deduped[1] ?? null;
        const margin = runnerUp ? top.score - runnerUp.score : null;
        const ambiguous = margin !== null && margin < cfg.ambiguityMarginThreshold;
        const lowConfidence =
          ambiguous || !top.balancedSeams || top.score < cfg.minDetectedConfidence;

        // Keep reported confidence conservative on ambiguous/imbalanced detections.
        const reportedConfidence = lowConfidence ? Math.min(top.score, 0.59) : top.score;
        let message = 'Cube face candidate detected (heuristic score; capture manually).';
        if (ambiguous) {
          message = `Ambiguous face candidates (margin ${margin!.toFixed(2)}). Hold steady or capture manually.`;
        } else if (!top.balancedSeams) {
          message = 'Incomplete internal 3×3 grid detected. Align the full face or capture manually.';
        } else if (top.score < cfg.minDetectedConfidence) {
          message = 'Low-confidence cube face candidate. Improve lighting or capture manually.';
        }

        return {
          status: lowConfidence ? 'low_confidence' : 'detected',
          timestampMs: frame.timestampMs,
          quad: top.naturalQuad,
          confidence: reportedConfidence,
          latencyMs,
          ...meta,
          message,
        };
      } catch (error) {
        return {
          status: 'error',
          timestampMs: frame.timestampMs,
          quad: null,
          confidence: 0,
          latencyMs: performance.now() - t0,
          ...meta,
          message: error instanceof Error ? error.message : 'Unexpected detection error.',
        };
      }
    },
  };
}
