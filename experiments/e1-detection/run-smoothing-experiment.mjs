/* global Buffer, console, performance, process */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { createServer } from 'vite';

/**
 * Read-only Gaussian smoothing & fixed-threshold experiment runner (E1.1b.2 Day 2).
 *
 * - Compares `raw` (grayscale + Sobel), `g3` (Gaussian 3x3 + Sobel), and
 *   `g5` (Gaussian 5x5 + Sobel) using the SAME fixed magnitude scale (mag / 4).
 * - Never auto-normalizes individual images.
 * - Keeps Track S (synthetic) and Track R (real pilot, read-only) separate.
 * - Evaluates fixed magnitude thresholds [25, 50, 75, 100, 150, 200] with
 *   separate inside-face and outside-face edge density statistics.
 * - Does NOT implement contours, polygon approximation, candidate scoring,
 *   automatic threshold tuning, or cube detection.
 */

const PILOT_DIR = path.resolve('local-data/e1-real/REC-E1-001-pilot');
const PILOT_JSON_NAME = 'REC-E1-001-pilot_pass3_annotations.json';
const FIXED_THRESHOLDS = [25, 50, 75, 100, 150, 200];
const MAG_SCALE_DIVISOR = 4; // 1020 -> 255 (fixed across all images & pipelines)

const CRC_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i += 1) {
  let c = i;
  for (let k = 0; k < 8; k += 1) {
    c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  }
  CRC_TABLE[i] = c >>> 0;
}

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i += 1) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function makePngChunk(type, data) {
  const typeBuf = Buffer.from(type, 'ascii');
  const lenBuf = Buffer.alloc(4);
  lenBuf.writeUInt32BE(data.length, 0);
  const crcBuf = Buffer.alloc(4);
  const combined = Buffer.concat([typeBuf, data]);
  crcBuf.writeUInt32BE(crc32(combined), 0);
  return Buffer.concat([lenBuf, combined, crcBuf]);
}

function encodeRgbaPng(width, height, rgba) {
  const stride = width * 4;
  const raw = Buffer.alloc(height * (stride + 1));
  for (let y = 0; y < height; y += 1) {
    raw[y * (stride + 1)] = 0;
    Buffer.from(rgba.buffer, rgba.byteOffset + y * stride, stride).copy(
      raw,
      y * (stride + 1) + 1,
    );
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;
  ihdr[9] = 6;
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const signature = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const idat = zlib.deflateSync(raw, { level: 6 });
  return Buffer.concat([
    signature,
    makePngChunk('IHDR', ihdr),
    makePngChunk('IDAT', idat),
    makePngChunk('IEND', Buffer.alloc(0)),
  ]);
}

function paethPredictor(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

function decodeRgbaPng(buffer, sourceId) {
  const sig = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  if (buffer.length < 33 || !buffer.subarray(0, 8).equals(sig)) {
    throw new Error(`Invalid PNG signature for ${sourceId}.`);
  }

  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  let interlace = 0;
  const idatChunks = [];

  let offset = 8;
  while (offset + 12 <= buffer.length) {
    const length = buffer.readUInt32BE(offset);
    const type = buffer.subarray(offset + 4, offset + 8).toString('ascii');
    const dataStart = offset + 8;
    const dataEnd = dataStart + length;
    if (dataEnd + 4 > buffer.length) {
      throw new Error(`Truncated PNG chunk "${type}" in ${sourceId}.`);
    }
    const chunk = buffer.subarray(dataStart, dataEnd);
    if (type === 'IHDR') {
      width = chunk.readUInt32BE(0);
      height = chunk.readUInt32BE(4);
      bitDepth = chunk[8];
      colorType = chunk[9];
      interlace = chunk[12];
    } else if (type === 'IDAT') {
      idatChunks.push(chunk);
    } else if (type === 'IEND') {
      break;
    }
    offset = dataEnd + 4;
  }

  if (bitDepth !== 8 || colorType !== 6 || interlace !== 0) {
    throw new Error(
      `Unsupported PNG format in ${sourceId} (bitDepth=${bitDepth}, colorType=${colorType}, interlace=${interlace}).`,
    );
  }

  const bpp = 4;
  const stride = width * bpp;
  const raw = zlib.inflateSync(Buffer.concat(idatChunks));
  const expectedRawLength = height * (stride + 1);
  if (raw.length < expectedRawLength) {
    throw new Error(
      `Truncated inflated PNG data in ${sourceId} (${raw.length} < ${expectedRawLength} bytes).`,
    );
  }
  const rgba = new Uint8ClampedArray(width * height * bpp);

  for (let y = 0; y < height; y += 1) {
    const filter = raw[y * (stride + 1)];
    const srcRow = y * (stride + 1) + 1;
    const dstRow = y * stride;
    for (let x = 0; x < stride; x += 1) {
      const val = raw[srcRow + x];
      const left = x >= bpp ? rgba[dstRow + x - bpp] : 0;
      const up = y > 0 ? rgba[dstRow - stride + x] : 0;
      const upLeft = y > 0 && x >= bpp ? rgba[dstRow - stride + x - bpp] : 0;
      let recon;
      switch (filter) {
        case 0:
          recon = val;
          break;
        case 1:
          recon = (val + left) & 0xff;
          break;
        case 2:
          recon = (val + up) & 0xff;
          break;
        case 3:
          recon = (val + Math.floor((left + up) / 2)) & 0xff;
          break;
        case 4:
          recon = (val + paethPredictor(left, up, upLeft)) & 0xff;
          break;
        default:
          throw new Error(`Unsupported PNG scanline filter ${filter} in ${sourceId}.`);
      }
      rgba[dstRow + x] = recon;
    }
  }

  return { width, height, data: rgba, timestampMs: 0, sourceId };
}

function loadTrackRPilotReadOnly(parseCaptureDocumentJson) {
  const jsonPath = path.join(PILOT_DIR, PILOT_JSON_NAME);
  if (!fs.existsSync(jsonPath)) {
    return null;
  }
  const parsed = parseCaptureDocumentJson(fs.readFileSync(jsonPath, 'utf8'));
  if (!parsed.ok) {
    throw new Error(`Invalid pilot JSON (${PILOT_JSON_NAME}): ${parsed.errors.join(' ')}`);
  }
  const inputs = [];
  for (const entry of parsed.value.entries) {
    const imgPath = path.join(PILOT_DIR, entry.metadata.imageFilename);
    const bytes = fs.readFileSync(imgPath);
    const sha = crypto.createHash('sha256').update(bytes).digest('hex');
    if (entry.metadata.imageSha256 !== undefined && sha !== entry.metadata.imageSha256) {
      throw new Error(`SHA-256 mismatch for ${entry.metadata.imageFilename}.`);
    }
    inputs.push({ annotation: entry.record, frame: decodeRgbaPng(bytes, entry.record.id) });
  }
  return inputs;
}

function pointInPolygon(x, y, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i, i += 1) {
    const xi = poly[i].x;
    const yi = poly[i].y;
    const xj = poly[j].x;
    const yj = poly[j].y;
    const intersect = yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function extractGroundTruthQuad(annotation) {
  if (!annotation.corners || annotation.corners.length !== 4) return null;
  const pts = [];
  for (const c of annotation.corners) {
    if (!c.point) return null;
    pts.push(c.point);
  }
  return pts;
}

function buildMask(width, height, quad) {
  if (quad === null) return null;
  const mask = new Uint8Array(width * height);
  for (let y = 0; y < height; y += 1) {
    const row = y * width;
    for (let x = 0; x < width; x += 1) {
      if (pointInPolygon(x + 0.5, y + 0.5, quad)) {
        mask[row + x] = 1;
      }
    }
  }
  return mask;
}

function percentileFromHist(hist, total, q) {
  if (total === 0) return null;
  const target = Math.floor(total * q);
  let cum = 0;
  for (let b = 0; b < hist.length; b += 1) {
    cum += hist[b];
    if (cum >= target) return b;
  }
  return hist.length - 1;
}

function computeSobelMetrics(sobel, mask) {
  const { magnitude } = sobel;
  const n = magnitude.length;
  let allSum = 0;
  let max = 0;
  let inSum = 0;
  let inCount = 0;
  let outSum = 0;
  let outCount = 0;

  const allHist = new Uint32Array(1445);
  const inHist = new Uint32Array(1445);
  const outHist = new Uint32Array(1445);

  const allAbove = new Uint32Array(FIXED_THRESHOLDS.length);
  const inAbove = new Uint32Array(FIXED_THRESHOLDS.length);
  const outAbove = new Uint32Array(FIXED_THRESHOLDS.length);

  for (let i = 0; i < n; i += 1) {
    const m = magnitude[i];
    allSum += m;
    if (m > max) max = m;
    const bin = Math.min(1444, Math.floor(m));
    allHist[bin] += 1;

    const isIn = mask !== null && mask[i] === 1;
    if (mask !== null) {
      if (isIn) {
        inSum += m;
        inCount += 1;
        inHist[bin] += 1;
      } else {
        outSum += m;
        outCount += 1;
        outHist[bin] += 1;
      }
    }

    for (let t = 0; t < FIXED_THRESHOLDS.length; t += 1) {
      if (m >= FIXED_THRESHOLDS[t]) {
        allAbove[t] += 1;
        if (mask !== null) {
          if (isIn) inAbove[t] += 1;
          else outAbove[t] += 1;
        }
      }
    }
  }

  const thresholds = {};
  for (let t = 0; t < FIXED_THRESHOLDS.length; t += 1) {
    const thr = FIXED_THRESHOLDS[t];
    thresholds[thr] = {
      allPct: (allAbove[t] / n) * 100,
      inPct: inCount > 0 ? (inAbove[t] / inCount) * 100 : null,
      outPct: outCount > 0 ? (outAbove[t] / outCount) * 100 : null,
    };
  }

  return {
    mean: allSum / n,
    p95: percentileFromHist(allHist, n, 0.95),
    max,
    inMean: inCount > 0 ? inSum / inCount : null,
    outMean: outCount > 0 ? outSum / outCount : null,
    inP95: inCount > 0 ? percentileFromHist(inHist, inCount, 0.95) : null,
    outP95: outCount > 0 ? percentileFromHist(outHist, outCount, 0.95) : null,
    thresholds,
  };
}

function fmt(n, digits = 1) {
  return n === null || n === undefined ? '-' : Number(n.toFixed(digits));
}

function fmtRatio(a, b) {
  if (a === null || b === null || b === 0) return '-';
  return Number((a / b).toFixed(2));
}

function quantile(sorted, q) {
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

function benchmarkFn(fn, warmup = 10, runs = 50) {
  for (let i = 0; i < warmup; i += 1) fn();
  const times = [];
  for (let i = 0; i < runs; i += 1) {
    const t0 = performance.now();
    fn();
    times.push(performance.now() - t0);
  }
  times.sort((a, b) => a - b);
  return {
    medianMs: Number(quantile(times, 0.5).toFixed(3)),
    p95Ms: Number(quantile(times, 0.95).toFixed(3)),
    maxMs: Number(times[times.length - 1].toFixed(3)),
  };
}

function writeMagGridSheet(rows, outPath, crop = null) {
  // Each row: [raw, g3, g5] Sobel magnitudes rendered with fixed scale mag/4.
  if (rows.length === 0) return;
  const srcW = rows[0].raw.width;
  const srcH = rows[0].raw.height;
  const x0 = crop ? crop.x : 0;
  const y0 = crop ? crop.y : 0;
  const tileW = crop ? crop.w : srcW;
  const tileH = crop ? crop.h : srcH;
  const gap = 4;
  const sheetW = tileW * 3 + gap * 2;
  const sheetH = rows.length * tileH + Math.max(0, rows.length - 1) * gap;
  const sheet = new Uint8ClampedArray(sheetW * sheetH * 4);
  // Subtle mid-gray divider border so adjacent black frames stay visually bounded.
  for (let i = 0; i < sheet.length; i += 4) {
    sheet[i] = 48;
    sheet[i + 1] = 48;
    sheet[i + 2] = 48;
    sheet[i + 3] = 255;
  }

  rows.forEach((row, rIdx) => {
    const oy = rIdx * (tileH + gap);
    const panels = [row.raw, row.g3, row.g5];
    panels.forEach((sobel, cIdx) => {
      const ox = cIdx * (tileW + gap);
      for (let y = 0; y < tileH; y += 1) {
        for (let x = 0; x < tileW; x += 1) {
          const m = sobel.magnitude[(y0 + y) * sobel.width + (x0 + x)];
          const v = Math.min(255, Math.round(m / MAG_SCALE_DIVISOR));
          const o = ((oy + y) * sheetW + (ox + x)) * 4;
          sheet[o] = v;
          sheet[o + 1] = v;
          sheet[o + 2] = v;
          sheet[o + 3] = 255;
        }
      }
    });
  });

  fs.writeFileSync(outPath, encodeRgbaPng(sheetW, sheetH, sheet));
}

function writeThresholdGridSheet(entry, thresholds, outPath) {
  // Rows = thresholds, Cols = [raw, g3, g5]. White = mag >= threshold.
  const tileW = entry.raw.width;
  const tileH = entry.raw.height;
  const gap = 4;
  const sheetW = tileW * 3 + gap * 2;
  const sheetH = thresholds.length * tileH + Math.max(0, thresholds.length - 1) * gap;
  const sheet = new Uint8ClampedArray(sheetW * sheetH * 4);
  for (let i = 0; i < sheet.length; i += 4) {
    sheet[i] = 48;
    sheet[i + 1] = 96;
    sheet[i + 2] = 144;
    sheet[i + 3] = 255;
  }

  const panels = [entry.raw, entry.g3, entry.g5];
  thresholds.forEach((thr, rIdx) => {
    const oy = rIdx * (tileH + gap);
    panels.forEach((sobel, cIdx) => {
      const ox = cIdx * (tileW + gap);
      for (let y = 0; y < tileH; y += 1) {
        for (let x = 0; x < tileW; x += 1) {
          const v = sobel.magnitude[y * tileW + x] >= thr ? 255 : 0;
          const o = ((oy + y) * sheetW + (ox + x)) * 4;
          sheet[o] = v;
          sheet[o + 1] = v;
          sheet[o + 2] = v;
          sheet[o + 3] = 255;
        }
      }
    });
  });

  fs.writeFileSync(outPath, encodeRgbaPng(sheetW, sheetH, sheet));
}

function evaluateSet(items, applyGaussianBlur, computeSobelGradients, toGrayscale, downsample) {
  const results = [];
  for (const item of items) {
    const working = downsample ? downsample(item.frame) : { frame: item.frame, scaleX: 1, scaleY: 1 };
    const gray = toGrayscale(working.frame);
    const g3Img = applyGaussianBlur(gray, 3);
    const g5Img = applyGaussianBlur(gray, 5);

    const raw = computeSobelGradients(gray);
    const g3 = computeSobelGradients(g3Img);
    const g5 = computeSobelGradients(g5Img);

    const origQuad = extractGroundTruthQuad(item.annotation);
    const scaledQuad = origQuad
      ? origQuad.map((p) => ({ x: p.x * working.scaleX, y: p.y * working.scaleY }))
      : null;
    const mask = buildMask(gray.width, gray.height, scaledQuad);

    results.push({
      id: item.annotation.id,
      group: item.annotation.conditionGroup,
      size: `${gray.width}x${gray.height}`,
      raw,
      g3,
      g5,
      metrics: {
        raw: computeSobelMetrics(raw, mask),
        g3: computeSobelMetrics(g3, mask),
        g5: computeSobelMetrics(g5, mask),
      },
    });
  }
  return results;
}

function printComparisonTable(results, title) {
  console.log(`\n=== ${title} ===`);
  const rows = [];
  for (const r of results) {
    for (const pipe of ['raw', 'g3', 'g5']) {
      const m = r.metrics[pipe];
      rows.push({
        id: r.id,
        group: r.group,
        pipe,
        mean: fmt(m.mean),
        p95: fmt(m.p95, 0),
        max: fmt(m.max, 0),
        inMean: fmt(m.inMean),
        outMean: fmt(m.outMean),
        'in/out': fmtRatio(m.inMean, m.outMean),
        inP95: fmt(m.inP95, 0),
        outP95: fmt(m.outP95, 0),
      });
    }
  }
  console.table(rows);
}

function printThresholdTable(results, title, subsetThresholds = FIXED_THRESHOLDS) {
  console.log(`\n=== ${title} ===`);
  const rows = [];
  for (const r of results) {
    for (const thr of subsetThresholds) {
      const rawT = r.metrics.raw.thresholds[thr];
      const g3T = r.metrics.g3.thresholds[thr];
      const g5T = r.metrics.g5.thresholds[thr];
      rows.push({
        id: r.id,
        thr,
        'raw_all%': fmt(rawT.allPct, 2),
        'raw_in%': fmt(rawT.inPct, 2),
        'raw_out%': fmt(rawT.outPct, 2),
        'raw_i/o': fmtRatio(rawT.inPct, rawT.outPct),
        'g3_all%': fmt(g3T.allPct, 2),
        'g3_in%': fmt(g3T.inPct, 2),
        'g3_out%': fmt(g3T.outPct, 2),
        'g3_i/o': fmtRatio(g3T.inPct, g3T.outPct),
        'g5_all%': fmt(g5T.allPct, 2),
        'g5_in%': fmt(g5T.inPct, 2),
        'g5_out%': fmt(g5T.outPct, 2),
        'g5_i/o': fmtRatio(g5T.inPct, g5T.outPct),
      });
    }
  }
  console.table(rows);
}

function printAggregateTrackRThresholds(results, title) {
  console.log(`\n=== ${title} (mean across n=${results.length} real images) ===`);
  const rows = [];
  for (const pipe of ['raw', 'g3', 'g5']) {
    for (const thr of FIXED_THRESHOLDS) {
      let allSum = 0;
      let inSum = 0;
      let outSum = 0;
      for (const r of results) {
        const t = r.metrics[pipe].thresholds[thr];
        allSum += t.allPct;
        inSum += t.inPct ?? 0;
        outSum += t.outPct ?? 0;
      }
      const n = results.length;
      const inAvg = inSum / n;
      const outAvg = outSum / n;
      rows.push({
        pipe,
        thr,
        'mean_all%': fmt(allSum / n, 2),
        'mean_in%': fmt(inAvg, 2),
        'mean_out%': fmt(outAvg, 2),
        'in/out_ratio': fmtRatio(inAvg, outAvg),
      });
    }
  }
  console.table(rows);
}

const outDirArgIdx = process.argv.indexOf('--out-dir');
const outDir =
  outDirArgIdx >= 0 && process.argv[outDirArgIdx + 1]
    ? path.resolve(process.argv[outDirArgIdx + 1])
    : null;
if (outDir !== null) {
  fs.mkdirSync(outDir, { recursive: true });
}

const server = await createServer({
  server: { middlewareMode: true },
  appType: 'custom',
  logLevel: 'silent',
});

try {
  const detectionMod = await server.ssrLoadModule('/src/vision/detection/index.ts');
  const harnessMod = await server.ssrLoadModule('/experiments/e1-detection/eval-harness.ts');
  const schemaMod = await server.ssrLoadModule('/experiments/e1-detection/capture-lab/schema.ts');

  const { applyGaussianBlur, computeSobelGradients, downsampleRgba, toGrayscale } = detectionMod;
  const { buildSyntheticE1BenchmarkSet } = harnessMod;
  const { parseCaptureDocumentJson } = schemaMod;

  // --- TRACK S ---
  const trackSItems = buildSyntheticE1BenchmarkSet();
  const trackSResults = evaluateSet(
    trackSItems,
    applyGaussianBlur,
    computeSobelGradients,
    toGrayscale,
    null,
  );

  const keySynIds = [
    'SYN-E1-001',
    'SYN-E1-006',
    'SYN-E1-009',
    'SYN-E1-010',
    'SYN-E1-012',
    'SYN-E1-014',
    'SYN-E1-NEG-001',
    'SYN-E1-NEG-002',
    'SYN-E1-NEG-003',
  ];
  const keySynResults = keySynIds
    .map((id) => trackSResults.find((r) => r.id === id))
    .filter(Boolean);

  printComparisonTable(
    keySynResults,
    'TRACK S — SMOOTHING COMPARISON (key synthetic fixtures, 320x240)',
  );
  printThresholdTable(
    keySynResults.filter((r) => r.id !== 'SYN-E1-NEG-001'),
    'TRACK S — FIXED THRESHOLD EDGE DENSITY (320x240)',
    [25, 50, 75, 100, 150, 200],
  );

  if (outDir !== null) {
    const synSheetItems = keySynResults.filter((r) => r.id !== 'SYN-E1-NEG-001');
    writeMagGridSheet(synSheetItems, path.join(outDir, 'track-s-raw-g3-g5.png'));
    const noiseEntry = trackSResults.find((r) => r.id === 'SYN-E1-009');
    if (noiseEntry) {
      writeThresholdGridSheet(
        noiseEntry,
        [50, 100, 150],
        path.join(outDir, 'track-s-noise-thresholds.png'),
      );
    }
    const blindEntry = trackSResults.find((r) => r.id === 'SYN-E1-NEG-003');
    if (blindEntry) {
      writeThresholdGridSheet(
        blindEntry,
        [50, 100, 150],
        path.join(outDir, 'track-s-blinds-thresholds.png'),
      );
    }
  }

  // --- TRACK R ---
  const trackRItems = loadTrackRPilotReadOnly(parseCaptureDocumentJson);
  if (trackRItems === null) {
    console.log('\n=== TRACK R — SKIPPED (local-data pilot not found) ===');
  } else {
    const trackR1280 = evaluateSet(
      trackRItems,
      applyGaussianBlur,
      computeSobelGradients,
      toGrayscale,
      null,
    );
    const trackR640 = evaluateSet(
      trackRItems,
      applyGaussianBlur,
      computeSobelGradients,
      toGrayscale,
      (frame) => downsampleRgba(frame, 640, 360),
    );

    printComparisonTable(
      trackR1280,
      'TRACK R — SMOOTHING COMPARISON (all 6 real pilot images, native 1280x720)',
    );
    printComparisonTable(
      trackR640,
      'TRACK R — SMOOTHING COMPARISON (all 6 real pilot images, 640x360 @ 0.5x)',
    );

    printAggregateTrackRThresholds(
      trackR1280,
      'TRACK R (1280x720) — AGGREGATE THRESHOLD EDGE DENSITY',
    );
    printAggregateTrackRThresholds(
      trackR640,
      'TRACK R (640x360 @ 0.5x) — AGGREGATE THRESHOLD EDGE DENSITY',
    );

    printThresholdTable(
      trackR640.filter((r) => r.id.endsWith('R1_02') || r.id.endsWith('R1_04') || r.id.endsWith('R1_05')),
      'TRACK R (640x360) — PER-IMAGE THRESHOLD DETAIL (R1_02, R1_04, R1_05)',
      [25, 50, 75, 100, 150],
    );

    if (outDir !== null) {
      writeMagGridSheet(trackR640.slice(0, 3), path.join(outDir, 'track-r-640-R1_01_03-raw-g3-g5.png'));
      writeMagGridSheet(trackR640.slice(3, 6), path.join(outDir, 'track-r-640-R1_04_06-raw-g3-g5.png'));

      const r04Native = trackR1280.find((r) => r.id.endsWith('R1_04'));
      if (r04Native) {
        // Focused crop around the cube face + hand/top sliver + left hair + right blind bar.
        writeMagGridSheet([r04Native], path.join(outDir, 'track-r-1280-R1_04-crop-raw-g3-g5.png'), {
          x: 380,
          y: 110,
          w: 580,
          h: 500,
        });
      }
      const r05Native = trackR1280.find((r) => r.id.endsWith('R1_05'));
      if (r05Native) {
        writeMagGridSheet([r05Native], path.join(outDir, 'track-r-1280-R1_05-crop-raw-g3-g5.png'), {
          x: 450,
          y: 70,
          w: 620,
          h: 560,
        });
      }

      const r04Down = trackR640.find((r) => r.id.endsWith('R1_04'));
      if (r04Down) {
        writeThresholdGridSheet(
          r04Down,
          [25, 50, 75, 100],
          path.join(outDir, 'track-r-640-R1_04-thresholds.png'),
        );
      }
      const r05Down = trackR640.find((r) => r.id.endsWith('R1_05'));
      if (r05Down) {
        writeThresholdGridSheet(
          r05Down,
          [25, 50, 75, 100],
          path.join(outDir, 'track-r-640-R1_05-thresholds.png'),
        );
      }
    }

    // --- PERFORMANCE BENCHMARKS ---
    const synGray320 = toGrayscale(trackSItems[0].frame);
    const r04Frame = trackRItems.find((i) => i.annotation.id.endsWith('R1_04')).frame;
    const r04Gray1280 = toGrayscale(r04Frame);
    const r04Gray640 = toGrayscale(downsampleRgba(r04Frame, 640, 360).frame);

    console.log('\n=== WARMED-UP LATENCY BENCHMARKS (warmup=10, runs=50, Node.js V8) ===');
    console.table([
      { stage: 'blur 3x3', res: '320x240', ...benchmarkFn(() => applyGaussianBlur(synGray320, 3)) },
      { stage: 'blur 5x5', res: '320x240', ...benchmarkFn(() => applyGaussianBlur(synGray320, 5)) },
      { stage: 'Sobel (raw)', res: '320x240', ...benchmarkFn(() => computeSobelGradients(synGray320)) },
      { stage: 'blur 3x3 + Sobel', res: '320x240', ...benchmarkFn(() => computeSobelGradients(applyGaussianBlur(synGray320, 3))) },
      { stage: 'blur 5x5 + Sobel', res: '320x240', ...benchmarkFn(() => computeSobelGradients(applyGaussianBlur(synGray320, 5))) },
      { stage: 'blur 3x3', res: '640x360', ...benchmarkFn(() => applyGaussianBlur(r04Gray640, 3)) },
      { stage: 'blur 5x5', res: '640x360', ...benchmarkFn(() => applyGaussianBlur(r04Gray640, 5)) },
      { stage: 'Sobel (raw)', res: '640x360', ...benchmarkFn(() => computeSobelGradients(r04Gray640)) },
      { stage: 'blur 3x3 + Sobel', res: '640x360', ...benchmarkFn(() => computeSobelGradients(applyGaussianBlur(r04Gray640, 3))) },
      { stage: 'blur 5x5 + Sobel', res: '640x360', ...benchmarkFn(() => computeSobelGradients(applyGaussianBlur(r04Gray640, 5))) },
      { stage: 'blur 3x3', res: '1280x720', ...benchmarkFn(() => applyGaussianBlur(r04Gray1280, 3)) },
      { stage: 'blur 5x5', res: '1280x720', ...benchmarkFn(() => applyGaussianBlur(r04Gray1280, 5)) },
      { stage: 'Sobel (raw)', res: '1280x720', ...benchmarkFn(() => computeSobelGradients(r04Gray1280)) },
      { stage: 'blur 3x3 + Sobel', res: '1280x720', ...benchmarkFn(() => computeSobelGradients(applyGaussianBlur(r04Gray1280, 3))) },
      { stage: 'blur 5x5 + Sobel', res: '1280x720', ...benchmarkFn(() => computeSobelGradients(applyGaussianBlur(r04Gray1280, 5))) },
    ]);
  }
} finally {
  await server.close();
}
