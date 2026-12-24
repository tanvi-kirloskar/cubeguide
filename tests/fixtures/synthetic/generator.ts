import type { Point2D, Quad, RGBColor } from '../../../src/core/types';
import type { ImageFrame } from '../../../src/vision/detection';
import type {
  E1FixtureSpec,
  E2FixtureSpec,
  FaceStickerCenters,
  FaceStickerRGBs,
  GeneratedE1Fixture,
  GeneratedE2Fixture,
  IlluminationGain,
  StickerLabel,
} from './types';

/**
 * Deterministic synthetic fixture generator for CubeGuide Phase 0 (pre-E1).
 *
 * IMPORTANT: These fixtures are strictly synthetic engineering test inputs
 * with zero external dependencies. They do NOT prove real-world camera
 * detection or colour recognition accuracy.
 */

/** Idealized synthetic sRGB sticker palette (not measured from a physical cube). */
export const DEFAULT_SYNTHETIC_PALETTE: Readonly<Record<StickerLabel, RGBColor>> = {
  white: { r: 242, g: 242, b: 238 },
  yellow: { r: 245, g: 214, b: 36 },
  red: { r: 196, g: 34, b: 38 },
  orange: { r: 240, g: 112, b: 24 },
  green: { r: 28, g: 158, b: 74 },
  blue: { r: 24, g: 82, b: 198 },
};

/** Slightly tighter red/orange and white/yellow palette for E2 stress tests. */
const HARD_SEPARATION_PALETTE: Readonly<Record<StickerLabel, RGBColor>> = {
  white: { r: 242, g: 238, b: 205 },
  yellow: { r: 244, g: 224, b: 120 },
  red: { r: 212, g: 58, b: 34 },
  orange: { r: 230, g: 92, b: 30 },
  green: { r: 34, g: 152, b: 78 },
  blue: { r: 28, g: 88, b: 186 },
};

const NEUTRAL_BG: RGBColor = { r: 42, g: 48, b: 56 };
const PLASTIC_BLACK: RGBColor = { r: 20, g: 22, b: 26 };

const MIXED_FACE_STICKERS = [
  'white',
  'red',
  'blue',
  'orange',
  'green',
  'yellow',
  'blue',
  'white',
  'red',
] as const;

const WHITE_YELLOW_STRESS_STICKERS = [
  'white',
  'yellow',
  'white',
  'yellow',
  'white',
  'yellow',
  'white',
  'yellow',
  'white',
] as const;

const RED_ORANGE_STRESS_STICKERS = [
  'red',
  'orange',
  'red',
  'orange',
  'red',
  'orange',
  'orange',
  'red',
  'orange',
] as const;

function rotateQuad(
  center: Point2D,
  halfSize: number,
  angleDeg: number,
): Quad {
  const rad = (angleDeg * Math.PI) / 180;
  const cos = Math.cos(rad);
  const sin = Math.sin(rad);
  const offsets: readonly [Point2D, Point2D, Point2D, Point2D] = [
    { x: -halfSize, y: -halfSize },
    { x: halfSize, y: -halfSize },
    { x: halfSize, y: halfSize },
    { x: -halfSize, y: halfSize },
  ];
  const rotated = offsets.map((p) => ({
    x: Number((center.x + p.x * cos - p.y * sin).toFixed(2)),
    y: Number((center.y + p.x * sin + p.y * cos).toFixed(2)),
  }));
  return [rotated[0]!, rotated[1]!, rotated[2]!, rotated[3]!];
}

/** Canonical pre-E1 fixture specifications (E1: detection/geometry). */
export const E1_FIXTURE_SPECS: readonly E1FixtureSpec[] = [
  {
    id: 'SYN-E1-001',
    synthetic: true,
    category: 'front-facing',
    purpose: 'Baseline front-facing square face for detection and corner accuracy.',
    width: 320,
    height: 240,
    quad: [
      { x: 90, y: 50 },
      { x: 230, y: 50 },
      { x: 230, y: 190 },
      { x: 90, y: 190 },
    ],
    stickers: MIXED_FACE_STICKERS,
    background: NEUTRAL_BG,
    borderColor: PLASTIC_BLACK,
    borderGapRatio: 0.08,
  },
  {
    id: 'SYN-E1-002',
    synthetic: true,
    category: 'perspective',
    purpose: 'Horizontally foreshortened trapezoid testing perspective quad detection.',
    width: 320,
    height: 240,
    quad: [
      { x: 85, y: 42 },
      { x: 222, y: 66 },
      { x: 222, y: 174 },
      { x: 85, y: 198 },
    ],
    stickers: MIXED_FACE_STICKERS,
    background: NEUTRAL_BG,
    borderColor: PLASTIC_BLACK,
    borderGapRatio: 0.08,
  },
  {
    id: 'SYN-E1-003',
    synthetic: true,
    category: 'perspective',
    purpose: 'Vertically tilted and skewed quad testing non-square homography fit.',
    width: 320,
    height: 240,
    quad: [
      { x: 108, y: 48 },
      { x: 226, y: 62 },
      { x: 246, y: 194 },
      { x: 74, y: 180 },
    ],
    stickers: MIXED_FACE_STICKERS,
    background: NEUTRAL_BG,
    borderColor: PLASTIC_BLACK,
    borderGapRatio: 0.08,
  },
  {
    id: 'SYN-E1-004',
    synthetic: true,
    category: 'rotation',
    purpose: 'In-plane rotated cube face (+18 degrees).',
    width: 320,
    height: 240,
    quad: rotateQuad({ x: 160, y: 120 }, 66, 18),
    stickers: MIXED_FACE_STICKERS,
    background: NEUTRAL_BG,
    borderColor: PLASTIC_BLACK,
    borderGapRatio: 0.08,
  },
  {
    id: 'SYN-E1-005',
    synthetic: true,
    category: 'rotation',
    purpose: 'Diamond-oriented face (+42 degrees) breaking axis-aligned box assumptions.',
    width: 320,
    height: 240,
    quad: rotateQuad({ x: 160, y: 120 }, 64, 42),
    stickers: MIXED_FACE_STICKERS,
    background: NEUTRAL_BG,
    borderColor: PLASTIC_BLACK,
    borderGapRatio: 0.08,
  },
  {
    id: 'SYN-E1-006',
    synthetic: true,
    category: 'lighting',
    purpose: 'Low-light and compressed-contrast scene testing threshold stability.',
    width: 320,
    height: 240,
    quad: [
      { x: 90, y: 50 },
      { x: 230, y: 50 },
      { x: 230, y: 190 },
      { x: 90, y: 190 },
    ],
    stickers: MIXED_FACE_STICKERS,
    background: NEUTRAL_BG,
    borderColor: PLASTIC_BLACK,
    borderGapRatio: 0.08,
    brightness: -64,
    contrast: 0.45,
  },
  {
    id: 'SYN-E1-007',
    synthetic: true,
    category: 'lighting',
    purpose: 'High-contrast scene with specular glare spot across upper-right stickers.',
    width: 320,
    height: 240,
    quad: [
      { x: 90, y: 50 },
      { x: 230, y: 50 },
      { x: 230, y: 190 },
      { x: 90, y: 190 },
    ],
    stickers: MIXED_FACE_STICKERS,
    background: { r: 22, g: 24, b: 28 },
    borderColor: { r: 10, g: 12, b: 14 },
    borderGapRatio: 0.08,
    contrast: 1.25,
    glare: {
      center: { x: 198, y: 82 },
      radius: 42,
      intensity: 0.85,
    },
  },
  {
    id: 'SYN-E1-008',
    synthetic: true,
    category: 'occlusion',
    purpose: 'Partial occlusion covering the bottom-right corner and neighbouring stickers.',
    width: 320,
    height: 240,
    quad: [
      { x: 90, y: 50 },
      { x: 230, y: 50 },
      { x: 230, y: 190 },
      { x: 90, y: 190 },
    ],
    stickers: MIXED_FACE_STICKERS,
    background: NEUTRAL_BG,
    borderColor: PLASTIC_BLACK,
    borderGapRatio: 0.08,
    occluder: {
      rect: { x: 176, y: 138, width: 88, height: 74 },
      color: { r: 176, g: 138, b: 112 },
    },
  },
  {
    id: 'SYN-E1-009',
    synthetic: true,
    category: 'noise',
    purpose: 'Seeded pixel noise degrading sticker and outer-face boundaries.',
    width: 320,
    height: 240,
    quad: [
      { x: 92, y: 52 },
      { x: 228, y: 56 },
      { x: 224, y: 188 },
      { x: 88, y: 184 },
    ],
    stickers: MIXED_FACE_STICKERS,
    background: NEUTRAL_BG,
    borderColor: PLASTIC_BLACK,
    borderGapRatio: 0.08,
    noise: { seed: 20261222, amplitude: 28 },
  },
  {
    id: 'SYN-E1-010',
    synthetic: true,
    category: 'ambiguous-boundary',
    purpose: 'Low-contrast outer edge beside a bright plain distractor rectangle.',
    width: 320,
    height: 240,
    quad: [
      { x: 42, y: 56 },
      { x: 172, y: 56 },
      { x: 172, y: 186 },
      { x: 42, y: 186 },
    ],
    stickers: MIXED_FACE_STICKERS,
    background: { r: 184, g: 188, b: 192 },
    borderColor: { r: 146, g: 150, b: 154 },
    borderGapRatio: 0.08,
    distractor: {
      rect: { x: 208, y: 58, width: 84, height: 120 },
      color: { r: 235, g: 235, b: 235 },
    },
  },
  {
    id: 'SYN-E1-011',
    synthetic: true,
    category: 'scale-translation',
    purpose: 'Smaller (68x68 px) off-centre translated cube face in upper-left quadrant.',
    width: 320,
    height: 240,
    quad: [
      { x: 26, y: 22 },
      { x: 94, y: 22 },
      { x: 94, y: 90 },
      { x: 26, y: 90 },
    ],
    stickers: MIXED_FACE_STICKERS,
    background: NEUTRAL_BG,
    borderColor: PLASTIC_BLACK,
    borderGapRatio: 0.08,
  },
  {
    id: 'SYN-E1-012',
    synthetic: true,
    category: 'blur',
    purpose: 'Soft-focus / mild blur degradation (deterministic box blur radius=2).',
    width: 320,
    height: 240,
    quad: rotateQuad({ x: 160, y: 120 }, 66, 8),
    stickers: MIXED_FACE_STICKERS,
    background: NEUTRAL_BG,
    borderColor: PLASTIC_BLACK,
    borderGapRatio: 0.08,
    blurRadius: 2,
  },
  {
    id: 'SYN-E1-013',
    synthetic: true,
    category: 'outliers',
    purpose: 'Three sticker-sized coloured outlier squares placed near a valid face.',
    width: 320,
    height: 240,
    quad: [
      { x: 90, y: 50 },
      { x: 230, y: 50 },
      { x: 230, y: 190 },
      { x: 90, y: 190 },
    ],
    stickers: MIXED_FACE_STICKERS,
    background: NEUTRAL_BG,
    borderColor: PLASTIC_BLACK,
    borderGapRatio: 0.08,
    outlierSquares: [
      { rect: { x: 22, y: 40, width: 34, height: 34 }, color: DEFAULT_SYNTHETIC_PALETTE.red },
      { rect: { x: 258, y: 78, width: 32, height: 32 }, color: DEFAULT_SYNTHETIC_PALETTE.blue },
      { rect: { x: 254, y: 160, width: 30, height: 30 }, color: DEFAULT_SYNTHETIC_PALETTE.yellow },
    ],
  },
  {
    id: 'SYN-E1-014',
    synthetic: true,
    category: 'stickerless',
    purpose: 'Stickerless / weak-boundary face with zero dark inter-sticker gaps.',
    width: 320,
    height: 240,
    quad: [
      { x: 90, y: 50 },
      { x: 230, y: 50 },
      { x: 230, y: 190 },
      { x: 90, y: 190 },
    ],
    stickers: MIXED_FACE_STICKERS,
    background: { r: 210, g: 212, b: 208 },
    borderColor: { r: 210, g: 212, b: 208 },
    borderGapRatio: 0,
  },
];

/** Canonical pre-E2 fixture specifications (E2: sticker colour & illumination). */
export const E2_FIXTURE_SPECS: readonly E2FixtureSpec[] = [
  {
    id: 'SYN-E2-001',
    synthetic: true,
    category: 'layout',
    purpose: 'Standard 9-sticker mixed layout with ideal sRGB primaries.',
    width: 180,
    height: 180,
    stickers: MIXED_FACE_STICKERS,
  },
  {
    id: 'SYN-E2-002',
    synthetic: true,
    category: 'layout',
    purpose: 'Tight white/yellow separation layout testing common confusion pair.',
    width: 180,
    height: 180,
    stickers: WHITE_YELLOW_STRESS_STICKERS,
    basePalette: HARD_SEPARATION_PALETTE,
  },
  {
    id: 'SYN-E2-003',
    synthetic: true,
    category: 'layout',
    purpose: 'Tight red/orange separation layout testing common confusion pair.',
    width: 180,
    height: 180,
    stickers: RED_ORANGE_STRESS_STICKERS,
    basePalette: HARD_SEPARATION_PALETTE,
  },
  {
    id: 'SYN-E2-004',
    synthetic: true,
    category: 'illumination-shift',
    purpose: 'Warm tungsten white-balance cast (red boosted, blue attenuated).',
    width: 180,
    height: 180,
    stickers: MIXED_FACE_STICKERS,
    gain: { r: 1.16, g: 1.0, b: 0.72 },
  },
  {
    id: 'SYN-E2-005',
    synthetic: true,
    category: 'illumination-shift',
    purpose: 'Cool daylight/fluorescent cast (blue boosted, red attenuated).',
    width: 180,
    height: 180,
    stickers: MIXED_FACE_STICKERS,
    gain: { r: 0.78, g: 0.98, b: 1.2 },
  },
  {
    id: 'SYN-E2-006',
    synthetic: true,
    category: 'illumination-shift',
    purpose: 'Horizontal illumination gradient plus glare spot testing median vs mean.',
    width: 180,
    height: 180,
    stickers: MIXED_FACE_STICKERS,
    horizontalGradient: { left: 0.62, right: 1.18 },
    glare: {
      center: { x: 96, y: 84 },
      radius: 26,
      intensity: 0.78,
    },
  },
];

type Matrix3x3 = readonly [
  readonly [number, number, number],
  readonly [number, number, number],
  readonly [number, number, number],
];

/**
 * Computes the projective homography mapping unit square [0, 1]^2 -> quad
 * corners [topLeft, topRight, bottomRight, bottomLeft], then returns its inverse.
 */
function computeHomographies(quad: Quad): {
  forward: Matrix3x3;
  inverse: Matrix3x3;
} {
  const [p0, p1, p2, p3] = quad;
  const dx1 = p1.x - p2.x;
  const dy1 = p1.y - p2.y;
  const dx2 = p3.x - p2.x;
  const dy2 = p3.y - p2.y;
  const sx = p0.x - p1.x + p2.x - p3.x;
  const sy = p0.y - p1.y + p2.y - p3.y;

  let g = 0;
  let h = 0;
  const denom = dx1 * dy2 - dx2 * dy1;
  if (Math.abs(denom) > 1e-9 && (Math.abs(sx) > 1e-9 || Math.abs(sy) > 1e-9)) {
    g = (sx * dy2 - sy * dx2) / denom;
    h = (dx1 * sy - dy1 * sx) / denom;
  }

  const a = p1.x - p0.x + g * p1.x;
  const b = p3.x - p0.x + h * p3.x;
  const c = p0.x;
  const d = p1.y - p0.y + g * p1.y;
  const e = p3.y - p0.y + h * p3.y;
  const f = p0.y;

  const forward: Matrix3x3 = [
    [a, b, c],
    [d, e, f],
    [g, h, 1],
  ];

  // Adjugate of forward homography — scale-invariant for homogeneous coords.
  const inverse: Matrix3x3 = [
    [e - f * h, c * h - b, b * f - c * e],
    [f * g - d, a - c * g, c * d - a * f],
    [d * h - e * g, b * g - a * h, a * e - b * d],
  ];

  return { forward, inverse };
}

function projectPoint(matrix: Matrix3x3, x: number, y: number): Point2D | null {
  const w = matrix[2][0] * x + matrix[2][1] * y + matrix[2][2];
  if (Math.abs(w) < 1e-9) {
    return null;
  }
  return {
    x: (matrix[0][0] * x + matrix[0][1] * y + matrix[0][2]) / w,
    y: (matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]) / w,
  };
}

function applyBoxBlur(
  data: Uint8ClampedArray<ArrayBuffer>,
  width: number,
  height: number,
  radius: number,
): Uint8ClampedArray<ArrayBuffer> {
  const temp = new Uint8ClampedArray(data.length);
  const out = new Uint8ClampedArray(data.length);

  // Horizontal pass
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let r = 0;
      let g = 0;
      let b = 0;
      let count = 0;
      const xStart = Math.max(0, x - radius);
      const xEnd = Math.min(width - 1, x + radius);
      for (let kx = xStart; kx <= xEnd; kx += 1) {
        const idx = (y * width + kx) * 4;
        r += data[idx]!;
        g += data[idx + 1]!;
        b += data[idx + 2]!;
        count += 1;
      }
      const outIdx = (y * width + x) * 4;
      temp[outIdx] = Math.round(r / count);
      temp[outIdx + 1] = Math.round(g / count);
      temp[outIdx + 2] = Math.round(b / count);
      temp[outIdx + 3] = 255;
    }
  }

  // Vertical pass
  for (let y = 0; y < height; y += 1) {
    const yStart = Math.max(0, y - radius);
    const yEnd = Math.min(height - 1, y + radius);
    for (let x = 0; x < width; x += 1) {
      let r = 0;
      let g = 0;
      let b = 0;
      let count = 0;
      for (let ky = yStart; ky <= yEnd; ky += 1) {
        const idx = (ky * width + x) * 4;
        r += temp[idx]!;
        g += temp[idx + 1]!;
        b += temp[idx + 2]!;
        count += 1;
      }
      const outIdx = (y * width + x) * 4;
      out[outIdx] = Math.round(r / count);
      out[outIdx + 1] = Math.round(g / count);
      out[outIdx + 2] = Math.round(b / count);
      out[outIdx + 3] = 255;
    }
  }

  return out;
}

function clampByte(value: number): number {
  return Math.max(0, Math.min(255, Math.round(value)));
}

function createMulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function applyGain(color: RGBColor, gain?: IlluminationGain): RGBColor {
  if (gain === undefined) {
    return color;
  }
  return {
    r: clampByte(color.r * gain.r),
    g: clampByte(color.g * gain.g),
    b: clampByte(color.b * gain.b),
  };
}

function applyContrastBrightness(
  color: RGBColor,
  contrast: number,
  brightness: number,
): RGBColor {
  return {
    r: clampByte((color.r - 128) * contrast + 128 + brightness),
    g: clampByte((color.g - 128) * contrast + 128 + brightness),
    b: clampByte((color.b - 128) * contrast + 128 + brightness),
  };
}

function blendGlare(color: RGBColor, glareAmount: number): RGBColor {
  if (glareAmount <= 0) {
    return color;
  }
  return {
    r: clampByte(color.r + (255 - color.r) * glareAmount),
    g: clampByte(color.g + (255 - color.g) * glareAmount),
    b: clampByte(color.b + (255 - color.b) * glareAmount),
  };
}

function insideRect(
  x: number,
  y: number,
  rect: { readonly x: number; readonly y: number; readonly width: number; readonly height: number },
): boolean {
  return (
    x >= rect.x &&
    x < rect.x + rect.width &&
    y >= rect.y &&
    y < rect.y + rect.height
  );
}

/** Samples the 3x3 face texture at unit coordinates (u, v) in [0, 1]^2. */
function sampleCubeFaceColor(
  u: number,
  v: number,
  stickers: E1FixtureSpec['stickers'],
  palette: Readonly<Record<StickerLabel, RGBColor>>,
  borderColor: RGBColor,
  borderGapRatio: number,
): RGBColor {
  const cellU = u * 3;
  const cellV = v * 3;
  const col = Math.min(2, Math.max(0, Math.floor(cellU)));
  const row = Math.min(2, Math.max(0, Math.floor(cellV)));
  const localU = cellU - col;
  const localV = cellV - row;
  const halfGap = borderGapRatio * 0.5;

  // Outer plastic margin + inter-sticker gaps.
  if (
    u < halfGap ||
    u > 1 - halfGap ||
    v < halfGap ||
    v > 1 - halfGap ||
    localU < halfGap ||
    localU > 1 - halfGap ||
    localV < halfGap ||
    localV > 1 - halfGap
  ) {
    return borderColor;
  }

  const index = row * 3 + col;
  const label = stickers[index];
  if (label === undefined) {
    return borderColor;
  }
  return palette[label];
}

export function generateE1Fixture(spec: E1FixtureSpec): GeneratedE1Fixture {
  const { width, height } = spec;
  let data: Uint8ClampedArray<ArrayBuffer> = new Uint8ClampedArray(width * height * 4);
  const { forward, inverse } = computeHomographies(spec.quad);
  const contrast = spec.contrast ?? 1;
  const brightness = spec.brightness ?? 0;
  const nextRand =
    spec.noise !== undefined ? createMulberry32(spec.noise.seed) : null;
  const noiseAmp = spec.noise?.amplitude ?? 0;

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let color: RGBColor = spec.background;

      if (spec.distractor !== undefined && insideRect(x, y, spec.distractor.rect)) {
        color = spec.distractor.color;
      }

      if (spec.outlierSquares !== undefined) {
        for (const outlier of spec.outlierSquares) {
          if (insideRect(x, y, outlier.rect)) {
            color = outlier.color;
          }
        }
      }

      const unit = projectPoint(inverse, x + 0.5, y + 0.5);
      if (
        unit !== null &&
        unit.x >= 0 &&
        unit.x <= 1 &&
        unit.y >= 0 &&
        unit.y <= 1
      ) {
        color = sampleCubeFaceColor(
          unit.x,
          unit.y,
          spec.stickers,
          DEFAULT_SYNTHETIC_PALETTE,
          spec.borderColor,
          spec.borderGapRatio,
        );
      }

      if (spec.occluder !== undefined && insideRect(x, y, spec.occluder.rect)) {
        color = spec.occluder.color;
      }

      color = applyGain(color, spec.gain);
      color = applyContrastBrightness(color, contrast, brightness);

      if (spec.glare !== undefined) {
        const dx = x - spec.glare.center.x;
        const dy = y - spec.glare.center.y;
        const dist = Math.hypot(dx, dy);
        if (dist < spec.glare.radius) {
          const falloff = 1 - dist / spec.glare.radius;
          color = blendGlare(color, spec.glare.intensity * falloff * falloff);
        }
      }

      if (nextRand !== null && noiseAmp > 0) {
        const delta = (nextRand() * 2 - 1) * noiseAmp;
        color = {
          r: clampByte(color.r + delta),
          g: clampByte(color.g + delta),
          b: clampByte(color.b + delta),
        };
      }

      const offset = (y * width + x) * 4;
      data[offset] = color.r;
      data[offset + 1] = color.g;
      data[offset + 2] = color.b;
      data[offset + 3] = 255;
    }
  }

  if (spec.blurRadius !== undefined && spec.blurRadius > 0) {
    data = applyBoxBlur(data, width, height, spec.blurRadius);
  }

  const projectedCenters: Point2D[] = [];
  for (let row = 0; row < 3; row += 1) {
    for (let col = 0; col < 3; col += 1) {
      const pt = projectPoint(forward, (col + 0.5) / 3, (row + 0.5) / 3);
      if (pt === null) {
        throw new Error(`Degenerate homography while projecting centre for ${spec.id}.`);
      }
      projectedCenters.push({
        x: Number(pt.x.toFixed(2)),
        y: Number(pt.y.toFixed(2)),
      });
    }
  }

  const stickerCentersPx: FaceStickerCenters = [
    projectedCenters[0]!,
    projectedCenters[1]!,
    projectedCenters[2]!,
    projectedCenters[3]!,
    projectedCenters[4]!,
    projectedCenters[5]!,
    projectedCenters[6]!,
    projectedCenters[7]!,
    projectedCenters[8]!,
  ];

  const frame: ImageFrame = {
    width,
    height,
    data,
    timestampMs: 0,
    frameIndex: 0,
    sourceId: spec.id,
  };

  return { spec, frame, stickerCentersPx };
}

export function generateE2Fixture(spec: E2FixtureSpec): GeneratedE2Fixture {
  const { width, height } = spec;
  const palette = spec.basePalette ?? DEFAULT_SYNTHETIC_PALETTE;
  const data = new Uint8ClampedArray(width * height * 4);

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const u = (x + 0.5) / width;
      const v = (y + 0.5) / height;
      let color = sampleCubeFaceColor(
        u,
        v,
        spec.stickers,
        palette,
        PLASTIC_BLACK,
        0.1,
      );
      color = applyGain(color, spec.gain);

      if (spec.horizontalGradient !== undefined) {
        const scale =
          spec.horizontalGradient.left +
          (spec.horizontalGradient.right - spec.horizontalGradient.left) * u;
        color = {
          r: clampByte(color.r * scale),
          g: clampByte(color.g * scale),
          b: clampByte(color.b * scale),
        };
      }

      if (spec.glare !== undefined) {
        const dx = x - spec.glare.center.x;
        const dy = y - spec.glare.center.y;
        const dist = Math.hypot(dx, dy);
        if (dist < spec.glare.radius) {
          const falloff = 1 - dist / spec.glare.radius;
          color = blendGlare(color, spec.glare.intensity * falloff * falloff);
        }
      }

      const offset = (y * width + x) * 4;
      data[offset] = color.r;
      data[offset + 1] = color.g;
      data[offset + 2] = color.b;
      data[offset + 3] = 255;
    }
  }

  const rgbs = spec.stickers.map((label) =>
    applyGain(palette[label], spec.gain),
  );
  const expectedStickerRGBs: FaceStickerRGBs = [
    rgbs[0]!,
    rgbs[1]!,
    rgbs[2]!,
    rgbs[3]!,
    rgbs[4]!,
    rgbs[5]!,
    rgbs[6]!,
    rgbs[7]!,
    rgbs[8]!,
  ];

  const centers: Point2D[] = [];
  for (let row = 0; row < 3; row += 1) {
    for (let col = 0; col < 3; col += 1) {
      centers.push({
        x: ((col + 0.5) / 3) * width,
        y: ((row + 0.5) / 3) * height,
      });
    }
  }

  return {
    spec,
    frame: {
      width,
      height,
      data,
      timestampMs: 0,
      frameIndex: 0,
      sourceId: spec.id,
    },
    expectedStickerRGBs,
    stickerCentersPx: [
      centers[0]!,
      centers[1]!,
      centers[2]!,
      centers[3]!,
      centers[4]!,
      centers[5]!,
      centers[6]!,
      centers[7]!,
      centers[8]!,
    ],
  };
}

export function generateAllE1Fixtures(): readonly GeneratedE1Fixture[] {
  return E1_FIXTURE_SPECS.map(generateE1Fixture);
}

export function generateAllE2Fixtures(): readonly GeneratedE2Fixture[] {
  return E2_FIXTURE_SPECS.map(generateE2Fixture);
}
