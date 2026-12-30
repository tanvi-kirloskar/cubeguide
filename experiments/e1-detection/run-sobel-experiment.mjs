/* global Buffer, console, performance, process */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { createServer } from 'vite';

/**
 * Read-only Sobel edge-map experiment runner for E1.1b.2 Day 1.
 *
 * - Runs Track S (14 positive + 3 negative synthetic fixtures, 320x240) and
 *   Track R (`local-data/e1-real/REC-E1-001-pilot/`, 6 real 1280x720 PNGs,
 *   Pass 3 annotations, strictly READ-ONLY) separately.
 * - Measures warmed-up latency at 320x240, 640x360, and 1280x720.
 * - Writes preview PNGs outside the repo into the supplied `--out-dir`
 *   (optional) so no temporary images enter the Git working tree.
 * - Sobel measures local intensity changes only; this script does NOT perform
 *   cube detection, contour extraction, or candidate scoring.
 */

const PILOT_DIR = path.resolve('local-data/e1-real/REC-E1-001-pilot');
const PILOT_JSON_NAME = 'REC-E1-001-pilot_pass3_annotations.json';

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
    raw[y * (stride + 1)] = 0; // filter None
    Buffer.from(rgba.buffer, rgba.byteOffset + y * stride, stride).copy(
      raw,
      y * (stride + 1) + 1,
    );
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0; // compression
  ihdr[11] = 0; // filter
  ihdr[12] = 0; // interlace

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

function computeStats(id, group, sobel, gtQuad) {
  const { width, height, magnitude } = sobel;
  const n = magnitude.length;
  let sum = 0;
  let max = 0;
  let gt50 = 0;
  let gt100 = 0;
  let gt200 = 0;
  let gt400 = 0;
  let inSum = 0;
  let inCount = 0;
  let inGt100 = 0;
  let outSum = 0;
  let outCount = 0;
  let outGt100 = 0;

  // Integer histogram (1-unit bins, clamped at 1443) for exact O(N) p95.
  const hist = new Uint32Array(1445);

  for (let y = 0; y < height; y += 1) {
    const rowOffset = y * width;
    for (let x = 0; x < width; x += 1) {
      const m = magnitude[rowOffset + x];
      sum += m;
      if (m > max) max = m;
      if (m > 50) gt50 += 1;
      if (m > 100) gt100 += 1;
      if (m > 200) gt200 += 1;
      if (m > 400) gt400 += 1;
      const bin = Math.min(1444, Math.floor(m));
      hist[bin] += 1;

      if (gtQuad !== null) {
        if (pointInPolygon(x + 0.5, y + 0.5, gtQuad)) {
          inSum += m;
          inCount += 1;
          if (m > 100) inGt100 += 1;
        } else {
          outSum += m;
          outCount += 1;
          if (m > 100) outGt100 += 1;
        }
      }
    }
  }

  const p95Target = Math.floor(n * 0.95);
  let cumulative = 0;
  let p95 = 0;
  for (let b = 0; b < hist.length; b += 1) {
    cumulative += hist[b];
    if (cumulative >= p95Target) {
      p95 = b;
      break;
    }
  }

  return {
    id,
    group,
    size: `${width}x${height}`,
    mean: Number((sum / n).toFixed(1)),
    p95,
    max: Number(max.toFixed(0)),
    '>50%': Number(((gt50 / n) * 100).toFixed(1)),
    '>100%': Number(((gt100 / n) * 100).toFixed(1)),
    '>200%': Number(((gt200 / n) * 100).toFixed(1)),
    '>400%': Number(((gt400 / n) * 100).toFixed(1)),
    inMean: inCount > 0 ? Number((inSum / inCount).toFixed(1)) : '-',
    outMean: outCount > 0 ? Number((outSum / outCount).toFixed(1)) : '-',
    'in>100%': inCount > 0 ? Number(((inGt100 / inCount) * 100).toFixed(1)) : '-',
    'out>100%': outCount > 0 ? Number(((outGt100 / outCount) * 100).toFixed(1)) : '-',
  };
}

function quantile(sorted, q) {
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

function benchmarkFn(fn, warmup = 10, runs = 50) {
  for (let i = 0; i < warmup; i += 1) {
    fn();
  }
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

/** Fixed-scale magnitude grayscale (mag / 4, where 1020 maps to 255). */
function magnitudeToRgba(sobel, divisor = 4) {
  const { width, height, magnitude } = sobel;
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < magnitude.length; i += 1) {
    const v = Math.min(255, Math.round(magnitude[i] / divisor));
    const o = i * 4;
    rgba[o] = v;
    rgba[o + 1] = v;
    rgba[o + 2] = v;
    rgba[o + 3] = 255;
  }
  return rgba;
}

/** Orientation-coded magnitude: R = |Gx|/4 (vertical edges), G = |Gy|/4 (horizontal edges). */
function gxGyToRgba(sobel, divisor = 4) {
  const { width, height, gx, gy } = sobel;
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < gx.length; i += 1) {
    const o = i * 4;
    rgba[o] = Math.min(255, Math.round(Math.abs(gx[i]) / divisor));
    rgba[o + 1] = Math.min(255, Math.round(Math.abs(gy[i]) / divisor));
    rgba[o + 2] = 0;
    rgba[o + 3] = 255;
  }
  return rgba;
}

function writeContactSheet(items, outPath, cols = 3) {
  if (items.length === 0) return;
  const tileW = items[0].gray.width;
  const tileH = items[0].gray.height;
  const pairW = tileW * 2;
  const rows = Math.ceil(items.length / cols);
  const sheetW = cols * pairW;
  const sheetH = rows * tileH;
  const sheet = new Uint8ClampedArray(sheetW * sheetH * 4);

  items.forEach((item, idx) => {
    const col = idx % cols;
    const row = Math.floor(idx / cols);
    const ox = col * pairW;
    const oy = row * tileH;
    const magRgba = magnitudeToRgba(item.sobel, 4);

    for (let y = 0; y < tileH; y += 1) {
      for (let x = 0; x < tileW; x += 1) {
        const g = item.gray.data[y * tileW + x];
        const leftIdx = ((oy + y) * sheetW + (ox + x)) * 4;
        sheet[leftIdx] = g;
        sheet[leftIdx + 1] = g;
        sheet[leftIdx + 2] = g;
        sheet[leftIdx + 3] = 255;

        const rightIdx = ((oy + y) * sheetW + (ox + tileW + x)) * 4;
        const mIdx = (y * tileW + x) * 4;
        sheet[rightIdx] = magRgba[mIdx];
        sheet[rightIdx + 1] = magRgba[mIdx + 1];
        sheet[rightIdx + 2] = magRgba[mIdx + 2];
        sheet[rightIdx + 3] = 255;
      }
    }
  });

  fs.writeFileSync(outPath, encodeRgbaPng(sheetW, sheetH, sheet));
}

const outDirArgIdx = process.argv.indexOf('--out-dir');
const outDir = outDirArgIdx >= 0 && process.argv[outDirArgIdx + 1] ? path.resolve(process.argv[outDirArgIdx + 1]) : null;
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

  const { computeSobelGradients, downsampleRgba, toGrayscale } = detectionMod;
  const { buildSyntheticE1BenchmarkSet } = harnessMod;
  const { parseCaptureDocumentJson } = schemaMod;

  const trackS = buildSyntheticE1BenchmarkSet();
  const trackSStats = [];
  const selectedSynIds = new Set([
    'SYN-E1-001',
    'SYN-E1-005',
    'SYN-E1-006',
    'SYN-E1-007',
    'SYN-E1-008',
    'SYN-E1-012',
    'SYN-E1-014',
    'SYN-E1-NEG-002',
    'SYN-E1-NEG-003',
  ]);
  const synSheetItems = [];

  for (const item of trackS) {
    const gray = toGrayscale(item.frame);
    const sobel = computeSobelGradients(gray);
    const gtQuad = extractGroundTruthQuad(item.annotation);
    trackSStats.push(computeStats(item.annotation.id, item.annotation.conditionGroup, sobel, gtQuad));
    if (outDir !== null && selectedSynIds.has(item.annotation.id)) {
      synSheetItems.push({ id: item.annotation.id, gray, sobel });
    }
  }

  console.log('=== TRACK S — SYNTHETIC SOBEL EDGE STATISTICS (14 positive + 3 negative, 320x240) ===');
  console.table(trackSStats);

  if (outDir !== null && synSheetItems.length > 0) {
    const sheetPath = path.join(outDir, 'track-s-contact-sheet.png');
    writeContactSheet(synSheetItems, sheetPath, 3);
    console.log(
      `Saved Track S contact sheet (${synSheetItems.map((i) => i.id).join(', ')}) -> ${sheetPath}`,
    );
  }

  const trackR = loadTrackRPilotReadOnly(parseCaptureDocumentJson);
  if (trackR === null) {
    console.log('\n=== TRACK R — SKIPPED (local-data pilot not found) ===');
  } else {
    const trackRStats = [];
    const trackRDownStats = [];
    for (const item of trackR) {
      const gray = toGrayscale(item.frame);
      const sobel = computeSobelGradients(gray);
      const gtQuad = extractGroundTruthQuad(item.annotation);
      trackRStats.push(computeStats(item.annotation.id, item.annotation.conditionGroup, sobel, gtQuad));

      const down = downsampleRgba(item.frame, 640, 360);
      const downGray = toGrayscale(down.frame);
      const downSobel = computeSobelGradients(downGray);
      const downQuad = gtQuad
        ? gtQuad.map((p) => ({ x: p.x * down.scaleX, y: p.y * down.scaleY }))
        : null;
      trackRDownStats.push(
        computeStats(item.annotation.id, `${item.annotation.conditionGroup}@0.5x`, downSobel, downQuad),
      );

      if (outDir !== null) {
        const magPath = path.join(outDir, `${item.annotation.id}_sobel_1280x720.png`);
        fs.writeFileSync(magPath, encodeRgbaPng(sobel.width, sobel.height, magnitudeToRgba(sobel, 4)));

        if (item.annotation.id.endsWith('R1_04')) {
          const gxgyPath = path.join(outDir, 'R1_04_gxgy_1280x720.png');
          fs.writeFileSync(gxgyPath, encodeRgbaPng(sobel.width, sobel.height, gxGyToRgba(sobel, 4)));
          const downPath = path.join(outDir, 'R1_04_sobel_640x360.png');
          fs.writeFileSync(
            downPath,
            encodeRgbaPng(downSobel.width, downSobel.height, magnitudeToRgba(downSobel, 4)),
          );
          const pairPath = path.join(outDir, 'R1_04_gray_vs_sobel_640x360.png');
          writeContactSheet([{ id: 'R1_04', gray: downGray, sobel: downSobel }], pairPath, 1);
        }
      }
    }

    console.log('\n=== TRACK R — REAL PILOT SOBEL EDGE STATISTICS (1280x720, read-only) ===');
    console.table(trackRStats);
    console.log('\n=== TRACK R — REAL PILOT SOBEL EDGE STATISTICS (640x360, 2x downsampled) ===');
    console.table(trackRDownStats);

    // Performance benchmarks (warm-up 10, runs 50).
    const synFrame320 = trackS[0].frame;
    const synGray320 = toGrayscale(synFrame320);

    const realRef = trackR.find((r) => r.annotation.id === 'R1_04') ?? trackR[0];
    const realFrame1280 = realRef.frame;
    const realGray1280 = toGrayscale(realFrame1280);
    const realDown640 = downsampleRgba(realFrame1280, 640, 360).frame;
    const realGray640 = toGrayscale(realDown640);

    console.log('\n=== WARMED-UP LATENCY BENCHMARKS (warmup=10, runs=50, Node.js V8) ===');
    console.table([
      {
        stage: 'toGrayscale',
        resolution: '320x240 (SYN-E1-001)',
        ...benchmarkFn(() => toGrayscale(synFrame320)),
      },
      {
        stage: 'computeSobelGradients',
        resolution: '320x240 (SYN-E1-001)',
        ...benchmarkFn(() => computeSobelGradients(synGray320)),
      },
      {
        stage: 'downsampleRgba (2x)',
        resolution: '1280x720 -> 640x360 (R1_04)',
        ...benchmarkFn(() => downsampleRgba(realFrame1280, 640, 360)),
      },
      {
        stage: 'toGrayscale',
        resolution: '640x360 (R1_04 @ 0.5x)',
        ...benchmarkFn(() => toGrayscale(realDown640)),
      },
      {
        stage: 'computeSobelGradients',
        resolution: '640x360 (R1_04 @ 0.5x)',
        ...benchmarkFn(() => computeSobelGradients(realGray640)),
      },
      {
        stage: 'toGrayscale',
        resolution: '1280x720 (R1_04 native)',
        ...benchmarkFn(() => toGrayscale(realFrame1280)),
      },
      {
        stage: 'computeSobelGradients',
        resolution: '1280x720 (R1_04 native)',
        ...benchmarkFn(() => computeSobelGradients(realGray1280)),
      },
    ]);
  }
} finally {
  await server.close();
}
