import type { Point2D, Quad } from '../../../../src/core/types';
import { applyHomography, type Matrix3x3, type QuadHomography } from '../../../../src/vision/geometry';

/**
 * Pure TypeScript normalized Direct Linear Transform (DLT) homography fitter.
 *
 * Solves `dst_i ~ H * src_i` for `n >= 4` arbitrary 2D point correspondences
 * using:
 * 1. Hartley isotropic normalization on both source and destination sets
 *    (zero-mean centroid, mean Euclidean radius = sqrt(2)).
 * 2. Symmetric 9x9 normal matrix `M = A^T A` with Jacobi eigendecomposition
 *    to extract the smallest-eigenvalue unit eigenvector `h` (avoids the
 *    `h_33 = 1` singularity when the destination origin lies near infinity).
 * 3. Denormalization `H = T_dst^-1 * H_norm * T_src` and exact 3x3 adjugate inverse.
 *
 * Returns `null` for insufficient points, collinear/degenerate configurations, or
 * non-finite / near-singular matrices. Zero external dependencies.
 */

const EPS = 1e-12;

function normalizePoints(points: readonly Point2D[]): {
  readonly normalized: readonly Point2D[];
  readonly transform: Matrix3x3;
  readonly inverse: Matrix3x3;
} | null {
  const n = points.length;
  if (n < 4) return null;

  let meanX = 0;
  let meanY = 0;
  for (let i = 0; i < n; i += 1) {
    const p = points[i]!;
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) return null;
    meanX += p.x;
    meanY += p.y;
  }
  meanX /= n;
  meanY /= n;

  let meanDist = 0;
  for (let i = 0; i < n; i += 1) {
    const p = points[i]!;
    meanDist += Math.hypot(p.x - meanX, p.y - meanY);
  }
  meanDist /= n;
  if (!Number.isFinite(meanDist) || meanDist <= 1e-9) return null;

  const s = Math.SQRT2 / meanDist;
  const invS = 1 / s;

  const normalized = points.map((p) => ({
    x: (p.x - meanX) * s,
    y: (p.y - meanY) * s,
  }));

  const transform: Matrix3x3 = [
    [s, 0, -s * meanX],
    [0, s, -s * meanY],
    [0, 0, 1],
  ];
  const inverse: Matrix3x3 = [
    [invS, 0, meanX],
    [0, invS, meanY],
    [0, 0, 1],
  ];
  return { normalized, transform, inverse };
}

function matMul3x3(a: Matrix3x3, b: Matrix3x3): Matrix3x3 {
  const out: [number, number, number][] = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (let r = 0; r < 3; r += 1) {
    for (let c = 0; c < 3; c += 1) {
      out[r]![c] =
        a[r]![0]! * b[0][c]! +
        a[r]![1]! * b[1][c]! +
        a[r]![2]! * b[2][c]!;
    }
  }
  return [
    [out[0]![0], out[0]![1], out[0]![2]],
    [out[1]![0], out[1]![1], out[1]![2]],
    [out[2]![0], out[2]![1], out[2]![2]],
  ];
}

function invert3x3Adjugate(m: Matrix3x3): Matrix3x3 | null {
  const a = m[0][0], b = m[0][1], c = m[0][2];
  const d = m[1][0], e = m[1][1], f = m[1][2];
  const g = m[2][0], h = m[2][1], i = m[2][2];

  const c00 = e * i - f * h;
  const c01 = c * h - b * i;
  const c02 = b * f - c * e;
  const c10 = f * g - d * i;
  const c11 = a * i - c * g;
  const c12 = c * d - a * f;
  const c20 = d * h - e * g;
  const c21 = b * g - a * h;
  const c22 = a * e - b * d;

  const det = a * c00 + b * c10 + c * c20;
  if (!Number.isFinite(det) || Math.abs(det) <= EPS) return null;

  return [
    [c00, c01, c02],
    [c10, c11, c12],
    [c20, c21, c22],
  ];
}

/**
 * Computes the unit eigenvector corresponding to the smallest eigenvalue of a
 * symmetric 9x9 matrix using deterministic cyclic Jacobi rotations.
 */
function smallestEigenvector9x9(matrix: Float64Array): Float64Array {
  const n = 9;
  const a = new Float64Array(matrix);
  const v = new Float64Array(n * n);
  for (let i = 0; i < n; i += 1) {
    v[i * n + i] = 1;
  }

  const maxSweeps = 60;
  for (let sweep = 0; sweep < maxSweeps; sweep += 1) {
    let maxOff = 0;
    for (let p = 0; p < n - 1; p += 1) {
      for (let q = p + 1; q < n; q += 1) {
        const apq = a[p * n + q]!;
        if (Math.abs(apq) > maxOff) maxOff = Math.abs(apq);
        if (Math.abs(apq) <= 1e-14) continue;

        const app = a[p * n + p]!;
        const aqq = a[q * n + q]!;
        const tau = (aqq - app) / (2 * apq);
        const t =
          tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        a[p * n + p] = app - t * apq;
        a[q * n + q] = aqq + t * apq;
        a[p * n + q] = 0;
        a[q * n + p] = 0;

        for (let k = 0; k < n; k += 1) {
          if (k === p || k === q) continue;
          const akp = a[k * n + p]!;
          const akq = a[k * n + q]!;
          a[k * n + p] = c * akp - s * akq;
          a[p * n + k] = a[k * n + p]!;
          a[k * n + q] = s * akp + c * akq;
          a[q * n + k] = a[k * n + q]!;
        }

        for (let k = 0; k < n; k += 1) {
          const vkp = v[k * n + p]!;
          const vkq = v[k * n + q]!;
          v[k * n + p] = c * vkp - s * vkq;
          v[k * n + q] = s * vkp + c * vkq;
        }
      }
    }
    if (maxOff <= 1e-13) break;
  }

  let minIdx = 0;
  let minVal = a[0]!;
  for (let i = 1; i < n; i += 1) {
    const d = a[i * n + i]!;
    if (d < minVal) {
      minVal = d;
      minIdx = i;
    }
  }

  const vec = new Float64Array(n);
  for (let k = 0; k < n; k += 1) {
    vec[k] = v[k * n + minIdx]!;
  }
  return vec;
}

/**
 * Fits a planar homography mapping `src[i] -> dst[i]` for `n >= 4` correspondences.
 * Returns `null` for degenerate, collinear, or numerically unsafe point sets.
 */
export function fitHomographyDLT(
  src: readonly Point2D[],
  dst: readonly Point2D[],
): QuadHomography | null {
  if (src.length !== dst.length || src.length < 4) return null;

  const srcNorm = normalizePoints(src);
  const dstNorm = normalizePoints(dst);
  if (srcNorm === null || dstNorm === null) return null;

  // Build symmetric 9x9 normal matrix M = A^T A.
  const ata = new Float64Array(81);
  const row1 = new Float64Array(9);
  const row2 = new Float64Array(9);

  for (let i = 0; i < src.length; i += 1) {
    const u = srcNorm.normalized[i]!.x;
    const v = srcNorm.normalized[i]!.y;
    const x = dstNorm.normalized[i]!.x;
    const y = dstNorm.normalized[i]!.y;

    row1[0] = -u; row1[1] = -v; row1[2] = -1;
    row1[3] = 0;  row1[4] = 0;  row1[5] = 0;
    row1[6] = x * u; row1[7] = x * v; row1[8] = x;

    row2[0] = 0;  row2[1] = 0;  row2[2] = 0;
    row2[3] = -u; row2[4] = -v; row2[5] = -1;
    row2[6] = y * u; row2[7] = y * v; row2[8] = y;

    for (let r = 0; r < 9; r += 1) {
      const r1 = row1[r]!;
      const r2 = row2[r]!;
      for (let c = r; c < 9; c += 1) {
        const val = r1 * row1[c]! + r2 * row2[c]!;
        ata[r * 9 + c] = ata[r * 9 + c]! + val;
      }
    }
  }
  for (let r = 0; r < 9; r += 1) {
    for (let c = 0; c < r; c += 1) {
      ata[r * 9 + c] = ata[c * 9 + r]!;
    }
  }

  const h = smallestEigenvector9x9(ata);
  const hNorm: Matrix3x3 = [
    [h[0]!, h[1]!, h[2]!],
    [h[3]!, h[4]!, h[5]!],
    [h[6]!, h[7]!, h[8]!],
  ];

  const rawForward = matMul3x3(dstNorm.inverse, matMul3x3(hNorm, srcNorm.transform));
  const scale = rawForward[2][2];
  const forward: Matrix3x3 =
    Number.isFinite(scale) && Math.abs(scale) > 1e-9
      ? [
          [rawForward[0][0] / scale, rawForward[0][1] / scale, rawForward[0][2] / scale],
          [rawForward[1][0] / scale, rawForward[1][1] / scale, rawForward[1][2] / scale],
          [rawForward[2][0] / scale, rawForward[2][1] / scale, 1],
        ]
      : rawForward;

  if (!forward.flat().every(Number.isFinite)) return null;
  const inverse = invert3x3Adjugate(forward);
  if (inverse === null || !inverse.flat().every(Number.isFinite)) return null;

  return { forward, inverse };
}

/** Projects the unit face corners `[TL, TR, BR, BL]` through a fitted homography. */
export function projectUnitQuadFromHomography(homography: QuadHomography): Quad | null {
  const tl = applyHomography(homography.forward, { x: 0, y: 0 });
  const tr = applyHomography(homography.forward, { x: 1, y: 0 });
  const br = applyHomography(homography.forward, { x: 1, y: 1 });
  const bl = applyHomography(homography.forward, { x: 0, y: 1 });
  if (tl === null || tr === null || br === null || bl === null) return null;
  return [tl, tr, br, bl];
}

/** Computes RMSE and max reprojection distance (in destination pixel units) for fitted `H`. */
export function computeFitResiduals(
  homography: QuadHomography,
  src: readonly Point2D[],
  dst: readonly Point2D[],
): { readonly rmsePx: number; readonly maxPx: number } | null {
  if (src.length !== dst.length || src.length === 0) return null;
  let sumSq = 0;
  let maxPx = 0;
  for (let i = 0; i < src.length; i += 1) {
    const pred = applyHomography(homography.forward, src[i]!);
    if (pred === null) return null;
    const d = Math.hypot(pred.x - dst[i]!.x, pred.y - dst[i]!.y);
    sumSq += d * d;
    if (d > maxPx) maxPx = d;
  }
  return { rmsePx: Math.sqrt(sumSq / src.length), maxPx };
}
