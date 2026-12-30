/* global Buffer, console, performance, process */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { createServer } from 'vite';

/**
 * Read-only NMS + Hysteresis experiment runner for E1.1b.2 Day 3.
 *
 * Compares:
 *   1. raw: grayscale -> Sobel -> NMS -> hysteresis
 *   2. g3 : grayscale -> Gaussian 3x3 -> Sobel -> NMS -> hysteresis
 *   3. g5 : grayscale -> Gaussian 5x5 -> Sobel -> NMS -> hysteresis
 *
 * Predeclared low/high threshold pairs (8-connectivity standard Canny):
 *   (25, 50), (25, 75), (40, 80), (50, 100), (50, 150)
 * Fixed magnitude visualization scale across ALL images & pipelines: mag / 4.
 * Annotations are used strictly for diagnostic inside/outside-face evaluation.
 */

const PILOT_DIR = path.resolve('local-data/e1-real/REC-E1-001-pilot');
const PILOT_JSON_NAME = 'REC-E1-001-pilot_pass3_annotations.json';
const MAG_SCALE_DIVISOR = 4; // 1020 -> 255 fixed across all panels
const THRESHOLD_PAIRS = [
  [25, 50],
  [25, 75],
  [40, 80],
  [50, 100],
  [50, 150],
];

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
    throw new Error(`Unsupported PNG format in ${sourceId}.`);
  }
  const bpp = 4;
  const stride = width * bpp;
  const raw = zlib.inflateSync(Buffer.concat(idatChunks));
  if (raw.length < height * (stride + 1)) {
    throw new Error(`Truncated inflated PNG data in ${sourceId}.`);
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
  if (!fs.existsSync(jsonPath)) return null;
  const parsed = parseCaptureDocumentJson(fs.readFileSync(jsonPath, 'utf8'));
  if (!parsed.ok) {
    throw new Error(`Invalid pilot JSON: ${parsed.errors.join(' ')}`);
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

function buildMask(width, height, annotation, scaleX, scaleY) {
  if (!annotation.corners || annotation.corners.length !== 4) return null;
  const poly = [];
  for (const c of annotation.corners) {
    if (!c.point) return null;
    poly.push({ x: c.point.x * scaleX, y: c.point.y * scaleY });
  }
  const mask = new Uint8Array(width * height);
  let inCount = 0;
  for (let y = 0; y < height; y += 1) {
    const row = y * width;
    for (let x = 0; x < width; x += 1) {
      if (pointInPolygon(x + 0.5, y + 0.5, poly)) {
        mask[row + x] = 1;
        inCount += 1;
      }
    }
  }
  return { mask, inCount, outCount: width * height - inCount };
}

function measureBinaryDensity(edges, maskInfo) {
  const n = edges.length;
  let all = 0;
  let inHits = 0;
  let outHits = 0;
  for (let i = 0; i < n; i += 1) {
    if (edges[i] > 0) {
      all += 1;
      if (maskInfo !== null) {
        if (maskInfo.mask[i] === 1) inHits += 1;
        else outHits += 1;
      }
    }
  }
  return {
    allPct: (all / n) * 100,
    inPct: maskInfo !== null && maskInfo.inCount > 0 ? (inHits / maskInfo.inCount) * 100 : null,
    outPct: maskInfo !== null && maskInfo.outCount > 0 ? (outHits / maskInfo.outCount) * 100 : null,
  };
}

function measureThinning(preMag, postMag) {
  const n = preMag.length;
  let pre = 0;
  let post = 0;
  for (let i = 0; i < n; i += 1) {
    if (preMag[i] >= 25) pre += 1;
    if (postMag[i] >= 25) post += 1;
  }
  return {
    prePct25: Number(((pre / n) * 100).toFixed(2)),
    postPct25: Number(((post / n) * 100).toFixed(2)),
    retainedPct: pre > 0 ? Number(((post / pre) * 100).toFixed(1)) : 0,
  };
}

function fmt(n, digits = 2) {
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

function fillSheetBg(sheet, r, g, b) {
  for (let i = 0; i < sheet.length; i += 4) {
    sheet[i] = r;
    sheet[i + 1] = g;
    sheet[i + 2] = b;
    sheet[i + 3] = 255;
  }
}

function writeNmsMagSheet(entries, outPath) {
  // Rows = entries, Cols = [raw, g3, g5] NMS magnitude scaled by mag / 4.
  const tileW = entries[0].pipes.raw.nms.width;
  const tileH = entries[0].pipes.raw.nms.height;
  const gap = 4;
  const sheetW = tileW * 3 + gap * 2;
  const sheetH = entries.length * tileH + Math.max(0, entries.length - 1) * gap;
  const sheet = new Uint8ClampedArray(sheetW * sheetH * 4);
  fillSheetBg(sheet, 48, 48, 48);

  entries.forEach((entry, rIdx) => {
    const oy = rIdx * (tileH + gap);
    ['raw', 'g3', 'g5'].forEach((pipe, cIdx) => {
      const nms = entry.pipes[pipe].nms;
      const ox = cIdx * (tileW + gap);
      for (let y = 0; y < tileH; y += 1) {
        for (let x = 0; x < tileW; x += 1) {
          const v = Math.min(255, Math.round(nms.magnitude[y * tileW + x] / MAG_SCALE_DIVISOR));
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

function writeHysteresisSheet(entry, pairs, outPath) {
  // Rows = threshold pairs, Cols = [raw, g3, g5] binary edge maps.
  const tileW = entry.pipes.raw.nms.width;
  const tileH = entry.pipes.raw.nms.height;
  const gap = 4;
  const sheetW = tileW * 3 + gap * 2;
  const sheetH = pairs.length * tileH + Math.max(0, pairs.length - 1) * gap;
  const sheet = new Uint8ClampedArray(sheetW * sheetH * 4);
  fillSheetBg(sheet, 48, 96, 144);

  pairs.forEach(([lo, hi], rIdx) => {
    const key = `${lo}/${hi}`;
    const oy = rIdx * (tileH + gap);
    ['raw', 'g3', 'g5'].forEach((pipe, cIdx) => {
      const edges = entry.pipes[pipe].hyst[key].edges;
      const ox = cIdx * (tileW + gap);
      for (let y = 0; y < tileH; y += 1) {
        for (let x = 0; x < tileW; x += 1) {
          const v = edges[y * tileW + x];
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

function writeDiagnosticSheet(entry, pipe, pairs, outPath) {
  // Stacked rows for each threshold pair:
  //   White = strong (>= hi)
  //   Green = weak retained by hysteresis
  //   Red   = weak discarded (isolated / disconnected)
  const tileW = entry.pipes[pipe].nms.width;
  const tileH = entry.pipes[pipe].nms.height;
  const gap = 4;
  const sheetW = tileW;
  const sheetH = pairs.length * tileH + Math.max(0, pairs.length - 1) * gap;
  const sheet = new Uint8ClampedArray(sheetW * sheetH * 4);
  fillSheetBg(sheet, 48, 96, 144);

  pairs.forEach(([lo, hi], rIdx) => {
    const h = entry.pipes[pipe].hyst[`${lo}/${hi}`];
    const oy = rIdx * (tileH + gap);
    for (let y = 0; y < tileH; y += 1) {
      for (let x = 0; x < tileW; x += 1) {
        const idx = y * tileW + x;
        const cls = h.classification[idx];
        const kept = h.edges[idx] > 0;
        const o = ((oy + y) * sheetW + x) * 4;
        if (cls === 2) {
          sheet[o] = 255;
          sheet[o + 1] = 255;
          sheet[o + 2] = 255;
        } else if (cls === 1 && kept) {
          sheet[o] = 0;
          sheet[o + 1] = 255;
          sheet[o + 2] = 96;
        } else if (cls === 1 && !kept) {
          sheet[o] = 255;
          sheet[o + 1] = 64;
          sheet[o + 2] = 64;
        } else {
          sheet[o] = 0;
          sheet[o + 1] = 0;
          sheet[o + 2] = 0;
        }
        sheet[o + 3] = 255;
      }
    }
  });

  fs.writeFileSync(outPath, encodeRgbaPng(sheetW, sheetH, sheet));
}

function runPipelines(items, mods, downsample) {
  const { applyGaussianBlur, computeSobelGradients, applyNonMaximumSuppression, applyHysteresisThreshold, toGrayscale } = mods;
  const entries = [];
  for (const item of items) {
    const working = downsample ? downsample(item.frame) : { frame: item.frame, scaleX: 1, scaleY: 1 };
    const gray = toGrayscale(working.frame);
    const maskInfo = buildMask(gray.width, gray.height, item.annotation, working.scaleX, working.scaleY);

    const grays = {
      raw: gray,
      g3: applyGaussianBlur(gray, 3),
      g5: applyGaussianBlur(gray, 5),
    };

    const pipes = {};
    for (const pipe of ['raw', 'g3', 'g5']) {
      const sobel = computeSobelGradients(grays[pipe]);
      const nms = applyNonMaximumSuppression(sobel);
      const thinning = measureThinning(sobel.magnitude, nms.magnitude);
      const hyst = {};
      const stats = {};
      for (const [lo, hi] of THRESHOLD_PAIRS) {
        const key = `${lo}/${hi}`;
        const h = applyHysteresisThreshold(nms, {
          lowThreshold: lo,
          highThreshold: hi,
          connectivity: 8,
        });
        hyst[key] = h;
        stats[key] = {
          ...measureBinaryDensity(h.edges, maskInfo),
          strongCount: h.strongCount,
          weakCount: h.weakCount,
          retainedWeakCount: h.retainedWeakCount,
          retainedCount: h.retainedCount,
        };
      }
      pipes[pipe] = { sobel, nms, thinning, hyst, stats };
    }

    entries.push({
      id: item.annotation.id,
      group: item.annotation.conditionGroup,
      size: `${gray.width}x${gray.height}`,
      maskInfo,
      pipes,
    });
  }
  return entries;
}

function printThinningSummary(entries, title) {
  console.log(`\n=== ${title} ===`);
  const rows = [];
  for (const e of entries) {
    rows.push({
      id: e.id,
      size: e.size,
      'raw_pre%': e.pipes.raw.thinning.prePct25,
      'raw_nms%': e.pipes.raw.thinning.postPct25,
      'raw_kept%': e.pipes.raw.thinning.retainedPct,
      'g3_pre%': e.pipes.g3.thinning.prePct25,
      'g3_nms%': e.pipes.g3.thinning.postPct25,
      'g3_kept%': e.pipes.g3.thinning.retainedPct,
      'g5_pre%': e.pipes.g5.thinning.prePct25,
      'g5_nms%': e.pipes.g5.thinning.postPct25,
      'g5_kept%': e.pipes.g5.thinning.retainedPct,
    });
  }
  console.table(rows);
}

function printHysteresisTable(entries, title, pairs = THRESHOLD_PAIRS) {
  console.log(`\n=== ${title} ===`);
  const rows = [];
  for (const e of entries) {
    for (const [lo, hi] of pairs) {
      const key = `${lo}/${hi}`;
      const r = e.pipes.raw.stats[key];
      const g3 = e.pipes.g3.stats[key];
      const g5 = e.pipes.g5.stats[key];
      rows.push({
        id: e.id,
        'lo/hi': key,
        'raw_in%': fmt(r.inPct),
        'raw_out%': fmt(r.outPct),
        'raw_i/o': fmtRatio(r.inPct, r.outPct),
        'raw_all%': fmt(r.allPct),
        'g3_in%': fmt(g3.inPct),
        'g3_out%': fmt(g3.outPct),
        'g3_i/o': fmtRatio(g3.inPct, g3.outPct),
        'g3_all%': fmt(g3.allPct),
        'g5_in%': fmt(g5.inPct),
        'g5_out%': fmt(g5.outPct),
        'g5_i/o': fmtRatio(g5.inPct, g5.outPct),
        'g5_all%': fmt(g5.allPct),
      });
    }
  }
  console.table(rows);
}

function printTrackRAggregate(entries, title) {
  console.log(`\n=== ${title} (mean across n=${entries.length}) ===`);
  const rows = [];
  for (const pipe of ['raw', 'g3', 'g5']) {
    for (const [lo, hi] of THRESHOLD_PAIRS) {
      const key = `${lo}/${hi}`;
      let all = 0;
      let inP = 0;
      let outP = 0;
      let weakTotal = 0;
      let weakKept = 0;
      for (const e of entries) {
        const s = e.pipes[pipe].stats[key];
        all += s.allPct;
        inP += s.inPct ?? 0;
        outP += s.outPct ?? 0;
        weakTotal += s.weakCount;
        weakKept += s.retainedWeakCount;
      }
      const n = entries.length;
      rows.push({
        pipe,
        'lo/hi': key,
        'mean_all%': fmt(all / n),
        'mean_in%': fmt(inP / n),
        'mean_out%': fmt(outP / n),
        'in/out': fmtRatio(inP / n, outP / n),
        'weak_rescued%': weakTotal > 0 ? fmt((weakKept / weakTotal) * 100, 1) : '-',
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
  const mods = await server.ssrLoadModule('/src/vision/detection/index.ts');
  const harnessMod = await server.ssrLoadModule('/experiments/e1-detection/eval-harness.ts');
  const schemaMod = await server.ssrLoadModule('/experiments/e1-detection/capture-lab/schema.ts');
  const { downsampleRgba, toGrayscale, applyGaussianBlur, computeSobelGradients, applyNonMaximumSuppression, applyHysteresisThreshold } = mods;
  const { buildSyntheticE1BenchmarkSet } = harnessMod;
  const { parseCaptureDocumentJson } = schemaMod;

  // --- TRACK S ---
  const trackSItems = buildSyntheticE1BenchmarkSet();
  const trackSEntries = runPipelines(trackSItems, mods, null);
  const keySynIds = [
    'SYN-E1-001',
    'SYN-E1-006',
    'SYN-E1-009',
    'SYN-E1-010',
    'SYN-E1-012',
    'SYN-E1-014',
    'SYN-E1-NEG-002',
    'SYN-E1-NEG-003',
  ];
  const keySyn = keySynIds.map((id) => trackSEntries.find((e) => e.id === id)).filter(Boolean);

  printThinningSummary(keySyn, 'TRACK S — NMS THINNING AT MAG>=25 (320x240)');
  printHysteresisTable(keySyn, 'TRACK S — NMS + HYSTERESIS EDGE DENSITY (8-conn, 320x240)');

  if (outDir !== null) {
    writeNmsMagSheet(keySyn, path.join(outDir, 'track-s-nms-raw-g3-g5.png'));
    const noise = trackSEntries.find((e) => e.id === 'SYN-E1-009');
    if (noise) writeHysteresisSheet(noise, THRESHOLD_PAIRS, path.join(outDir, 'track-s-noise-hyst.png'));
    const blinds = trackSEntries.find((e) => e.id === 'SYN-E1-NEG-003');
    if (blinds) writeHysteresisSheet(blinds, THRESHOLD_PAIRS.slice(1), path.join(outDir, 'track-s-blinds-hyst.png'));
  }

  // --- TRACK R ---
  const trackRItems = loadTrackRPilotReadOnly(parseCaptureDocumentJson);
  if (trackRItems === null) {
    console.log('\n=== TRACK R — SKIPPED ===');
  } else {
    const trackR640 = runPipelines(trackRItems, mods, (frame) => downsampleRgba(frame, 640, 360));
    const trackR1280 = runPipelines(trackRItems, mods, null);

    printThinningSummary(trackR640, 'TRACK R (640x360) — NMS THINNING AT MAG>=25');
    printTrackRAggregate(trackR640, 'TRACK R (640x360) — AGGREGATE NMS + HYSTERESIS (8-conn)');
    printTrackRAggregate(trackR1280, 'TRACK R (1280x720) — AGGREGATE NMS + HYSTERESIS (8-conn)');

    printHysteresisTable(
      trackR640.filter((e) => e.id.endsWith('R1_02') || e.id.endsWith('R1_04') || e.id.endsWith('R1_05')),
      'TRACK R (640x360) — PER-IMAGE DETAIL (R1_02, R1_04, R1_05)',
      [[25, 50], [25, 75], [40, 80], [50, 100]],
    );

    // 4-connectivity vs 8-connectivity diagnostic on g3 @ (25, 75).
    console.log('\n=== TRACK R (640x360) — 4-CONN VS 8-CONN DIAGNOSTIC (g3, 25/75) ===');
    console.table(
      trackR640.map((e) => {
        const h4 = applyHysteresisThreshold(e.pipes.g3.nms, { lowThreshold: 25, highThreshold: 75, connectivity: 4 });
        const h8 = e.pipes.g3.hyst['25/75'];
        return {
          id: e.id,
          strong: h8.strongCount,
          weak: h8.weakCount,
          'rescued_4conn': h4.retainedWeakCount,
          'rescued_8conn': h8.retainedWeakCount,
          'diff_pixels': h8.retainedWeakCount - h4.retainedWeakCount,
        };
      }),
    );

    if (outDir !== null) {
      writeNmsMagSheet(trackR640.slice(0, 3), path.join(outDir, 'track-r-640-nms-R1_01_03.png'));
      writeNmsMagSheet(trackR640.slice(3, 6), path.join(outDir, 'track-r-640-nms-R1_04_06.png'));

      const r04 = trackR640.find((e) => e.id.endsWith('R1_04'));
      const r05 = trackR640.find((e) => e.id.endsWith('R1_05'));
      if (r04) {
        writeHysteresisSheet(r04, THRESHOLD_PAIRS, path.join(outDir, 'track-r-640-R1_04-hyst.png'));
        writeDiagnosticSheet(
          r04,
          'g3',
          [[25, 75], [50, 100]],
          path.join(outDir, 'track-r-640-R1_04-g3-diagnostic.png'),
        );
      }
      if (r05) {
        writeHysteresisSheet(r05, THRESHOLD_PAIRS, path.join(outDir, 'track-r-640-R1_05-hyst.png'));
        writeDiagnosticSheet(
          r05,
          'g3',
          [[25, 75], [50, 100]],
          path.join(outDir, 'track-r-640-R1_05-g3-diagnostic.png'),
        );
      }
    }

    // --- PERFORMANCE BENCHMARKS ---
    const synGray320 = toGrayscale(trackSItems[0].frame);
    const r04Frame = trackRItems.find((i) => i.annotation.id.endsWith('R1_04')).frame;
    const r04Gray1280 = toGrayscale(r04Frame);
    const r04Gray640 = toGrayscale(downsampleRgba(r04Frame, 640, 360).frame);

    const benchRes = (label, gray) => {
      const sobel = computeSobelGradients(applyGaussianBlur(gray, 3));
      const nms = applyNonMaximumSuppression(sobel);
      const opts = { lowThreshold: 25, highThreshold: 75, connectivity: 8 };
      return [
        { stage: 'NMS only', res: label, ...benchmarkFn(() => applyNonMaximumSuppression(sobel)) },
        { stage: 'Hysteresis (25/75) only', res: label, ...benchmarkFn(() => applyHysteresisThreshold(nms, opts)) },
        {
          stage: 'raw + Sobel + NMS + Hyst',
          res: label,
          ...benchmarkFn(() => applyHysteresisThreshold(applyNonMaximumSuppression(computeSobelGradients(gray)), opts)),
        },
        {
          stage: 'g3 + Sobel + NMS + Hyst',
          res: label,
          ...benchmarkFn(() =>
            applyHysteresisThreshold(applyNonMaximumSuppression(computeSobelGradients(applyGaussianBlur(gray, 3))), opts),
          ),
        },
        {
          stage: 'g5 + Sobel + NMS + Hyst',
          res: label,
          ...benchmarkFn(() =>
            applyHysteresisThreshold(applyNonMaximumSuppression(computeSobelGradients(applyGaussianBlur(gray, 5))), opts),
          ),
        },
      ];
    };

    console.log('\n=== WARMED-UP LATENCY BENCHMARKS (warmup=10, runs=50, Node.js V8, reference only) ===');
    console.table([
      ...benchRes('320x240', synGray320),
      ...benchRes('640x360', r04Gray640),
      ...benchRes('1280x720', r04Gray1280),
    ]);
  }
} finally {
  await server.close();
}
