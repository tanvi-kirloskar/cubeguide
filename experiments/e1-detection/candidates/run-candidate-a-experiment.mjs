/* global Buffer, console, performance, process */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { createServer } from 'vite';

/**
 * Read-only evaluation runner for Candidate A1 (contour) and A2 (straight-line assembly).
 *
 * - Runs A1 and A2 independently across:
 *   - Track S: all 14 positive + 3 negative synthetic fixtures (320x240)
 *   - Track R1: all 6 real pilot images (1280x720 -> 640x360, read-only, SHA-256 verified)
 * - Uses the frozen Day 3 edge baseline unchanged (no tuning).
 * - Saves optional visual overlay previews strictly outside the repo.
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
    const chunk = buffer.subarray(offset + 8, offset + 8 + length);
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
    offset += 12 + length;
  }
  if (bitDepth !== 8 || colorType !== 6 || interlace !== 0) {
    throw new Error(`Unsupported PNG format in ${sourceId}.`);
  }
  const stride = width * 4;
  const raw = zlib.inflateSync(Buffer.concat(idatChunks));
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    const filter = raw[y * (stride + 1)];
    const srcRow = y * (stride + 1) + 1;
    const dstRow = y * stride;
    for (let x = 0; x < stride; x += 1) {
      const val = raw[srcRow + x];
      const left = x >= 4 ? rgba[dstRow + x - 4] : 0;
      const up = y > 0 ? rgba[dstRow - stride + x] : 0;
      const upLeft = y > 0 && x >= 4 ? rgba[dstRow - stride + x - 4] : 0;
      let recon = val;
      if (filter === 1) recon = (val + left) & 0xff;
      else if (filter === 2) recon = (val + up) & 0xff;
      else if (filter === 3) recon = (val + Math.floor((left + up) / 2)) & 0xff;
      else if (filter === 4) recon = (val + paethPredictor(left, up, upLeft)) & 0xff;
      rgba[dstRow + x] = recon;
    }
  }
  return { width, height, data: rgba, timestampMs: 0, sourceId };
}

function drawLine(rgba, w, h, x0, y0, x1, y1, color, thickness = 1) {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const steps = Math.max(1, Math.ceil(Math.hypot(dx, dy)));
  for (let i = 0; i <= steps; i += 1) {
    const px = Math.round(x0 + (dx * i) / steps);
    const py = Math.round(y0 + (dy * i) / steps);
    for (let oy = -thickness; oy <= thickness; oy += 1) {
      for (let ox = -thickness; ox <= thickness; ox += 1) {
        const tx = px + ox;
        const ty = py + oy;
        if (tx < 0 || tx >= w || ty < 0 || ty >= h) continue;
        const o = (ty * w + tx) * 4;
        rgba[o] = color[0];
        rgba[o + 1] = color[1];
        rgba[o + 2] = color[2];
        rgba[o + 3] = 255;
      }
    }
  }
}

function drawQuad(rgba, w, h, quad, color, thickness = 1) {
  for (let i = 0; i < 4; i += 1) {
    const a = quad[i];
    const b = quad[(i + 1) % 4];
    drawLine(rgba, w, h, a.x, a.y, b.x, b.y, color, thickness);
  }
}

function renderOverlay(edgeMap, gtCornersWorking, a1Run, a2Run) {
  // Grayscale base = faint dim edges, Cyan = GT quad, Green = A1 top-1, Yellow = A2 top-1.
  const w = edgeMap.workingWidth;
  const h = edgeMap.workingHeight;
  const rgba = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i += 1) {
    const v = edgeMap.edges[i] > 0 ? 185 : 16;
    const o = i * 4;
    rgba[o] = v;
    rgba[o + 1] = v;
    rgba[o + 2] = v;
    rgba[o + 3] = 255;
  }
  if (gtCornersWorking) {
    drawQuad(rgba, w, h, gtCornersWorking, [0, 220, 255], 0);
  }
  // Draw best rejected candidate in dim red if no accepted candidate.
  if (a1Run.acceptedCandidates.length > 0) {
    drawQuad(rgba, w, h, a1Run.acceptedCandidates[0].workingQuad, [0, 255, 100], 1);
  } else if (a1Run.rejectedCandidates.length > 0) {
    const rq = a1Run.rejectedCandidates[0].workingQuad;
    if (rq.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))) {
      drawQuad(rgba, w, h, rq, [200, 50, 50], 0);
    }
  }
  if (a2Run.acceptedCandidates.length > 0) {
    drawQuad(rgba, w, h, a2Run.acceptedCandidates[0].workingQuad, [255, 220, 0], 1);
  } else if (a2Run.rejectedCandidates.length > 0) {
    const rq = a2Run.rejectedCandidates[0].workingQuad;
    if (rq.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y))) {
      drawQuad(rgba, w, h, rq, [255, 90, 200], 0);
    }
  }
  return rgba;
}

function writeGridSheet(panels, cols, outPath) {
  if (panels.length === 0) return;
  const tileW = panels[0].w;
  const tileH = panels[0].h;
  const rows = Math.ceil(panels.length / cols);
  const gap = 4;
  const sheetW = cols * tileW + (cols - 1) * gap;
  const sheetH = rows * tileH + (rows - 1) * gap;
  const sheet = new Uint8ClampedArray(sheetW * sheetH * 4);
  for (let i = 0; i < sheet.length; i += 4) {
    sheet[i] = 48;
    sheet[i + 1] = 48;
    sheet[i + 2] = 48;
    sheet[i + 3] = 255;
  }
  panels.forEach((p, idx) => {
    const col = idx % cols;
    const row = Math.floor(idx / cols);
    const ox = col * (tileW + gap);
    const oy = row * (tileH + gap);
    for (let y = 0; y < tileH; y += 1) {
      for (let x = 0; x < tileW; x += 1) {
        const s = (y * tileW + x) * 4;
        const d = ((oy + y) * sheetW + (ox + x)) * 4;
        sheet[d] = p.rgba[s];
        sheet[d + 1] = p.rgba[s + 1];
        sheet[d + 2] = p.rgba[s + 2];
        sheet[d + 3] = 255;
      }
    }
  });
  fs.writeFileSync(outPath, encodeRgbaPng(sheetW, sheetH, sheet));
}

function fmtPct(v) {
  return v === null || v === undefined ? 'n/a' : `${(v * 100).toFixed(1)}%`;
}
function fmtNum(v, d = 2) {
  return v === null || v === undefined ? 'n/a' : v.toFixed(d);
}
function fmtMs(v) {
  return v === null || v === undefined ? 'n/a' : `${v.toFixed(3)} ms`;
}

function printSummary(label, summary) {
  console.log(`\n[${label}] Track ${summary.track} (${summary.totalFrames} frames: ${summary.positiveFrames} pos, ${summary.negativeFrames} neg)`);
  console.log(`  Top-1 recall:               ${summary.top1RecalledCount}/${summary.positiveEligibleFrames} (${fmtPct(summary.top1RecallRate)})`);
  console.log(`  Any-candidate recall:       ${summary.anyCandidateRecalledCount}/${summary.positiveEligibleFrames} (${fmtPct(summary.anyCandidateRecallRate)})`);
  console.log(`  False cands / positive img: ${summary.falseCandidatesPositiveTotal}/${summary.positiveEligibleFrames} (${fmtNum(summary.falseCandidatesPerPositiveImage)})`);
  console.log(`  Accepted cands / neg img:   ${summary.acceptedCandidatesNegativeTotal}/${summary.negativeFrames} (${fmtNum(summary.acceptedCandidatesPerNegativeImage)})`);
  console.log(`  Negative-frame FPR:         ${summary.negativeFramesWithFalsePositiveCount}/${summary.negativeFrames} (${fmtPct(summary.negativeFrameFalsePositiveRate)})`);
  console.log(`  Accepted quad validity:     ${summary.validAcceptedQuadTotal}/${summary.acceptedQuadTotal} (${fmtPct(summary.acceptedQuadValidityRate)})`);
  console.log(`  Ambiguity rate (margin<0.1):${summary.ambiguousFrameCount}/${summary.multiCandidateFrameCount} (${fmtPct(summary.ambiguityRate)})`);
  console.log(`  Top-1 corner mean err:      mean=${fmtPct(summary.top1CornerMeanErrorStats.mean)}, median=${fmtPct(summary.top1CornerMeanErrorStats.median)}, p95=${fmtPct(summary.top1CornerMeanErrorStats.p95)}, max=${fmtPct(summary.top1CornerMeanErrorStats.max)}`);
  console.log(`  Top-1 corner max err:       mean=${fmtPct(summary.top1CornerMaxErrorStats.mean)}, median=${fmtPct(summary.top1CornerMaxErrorStats.median)}, max=${fmtPct(summary.top1CornerMaxErrorStats.max)}`);
  console.log(`  Stage latency (median/p95):`);
  for (const [stage, stats] of Object.entries(summary.stageLatencyStats)) {
    console.log(`    - ${stage.padEnd(22)} median=${fmtMs(stats.median)}, p95=${fmtMs(stats.p95)}, max=${fmtMs(stats.max)}`);
  }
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
  const baseline = await server.ssrLoadModule('/experiments/e1-detection/candidates/edge-baseline.ts');
  const candA = await server.ssrLoadModule('/experiments/e1-detection/candidates/outer-quad/candidate-a.ts');
  const cMetrics = await server.ssrLoadModule('/experiments/e1-detection/candidates/candidate-metrics.ts');
  const harness = await server.ssrLoadModule('/experiments/e1-detection/eval-harness.ts');
  const schema = await server.ssrLoadModule('/experiments/e1-detection/capture-lab/schema.ts');

  const evaluateDataset = (dataset, title, previewPrefix) => {
    const a1Evals = [];
    const a2Evals = [];
    const perFrame = [];
    const panels = [];

    for (const item of dataset) {
      const tEdge0 = performance.now();
      const base = baseline.runProvisionalEdgeBaseline(item.frame);
      const edgeMs = performance.now() - tEdge0;

      const a1RunRaw = candA.runCandidateA1(base.edgeMap);
      const a1Run = { ...a1RunRaw, stageTimingsMs: { edgeBaselineMs: edgeMs, ...a1RunRaw.stageTimingsMs } };
      const a2RunRaw = candA.runCandidateA2(base.edgeMap);
      const a2Run = { ...a2RunRaw, stageTimingsMs: { edgeBaselineMs: edgeMs, ...a2RunRaw.stageTimingsMs } };

      const e1 = cMetrics.evaluateCandidateFrame(item.annotation, a1Run);
      const e2 = cMetrics.evaluateCandidateFrame(item.annotation, a2Run);
      a1Evals.push(e1);
      a2Evals.push(e2);

      const a1Top = a1Run.acceptedCandidates[0] ?? null;
      const a2Top = a2Run.acceptedCandidates[0] ?? null;
      perFrame.push({
        id: item.annotation.id,
        group: item.annotation.conditionGroup,
        'A1_acc/rej': `${a1Run.acceptedCandidates.length}/${a1Run.rejectedCandidates.length}`,
        A1_top1: e1.category === 'negative' ? (a1Top ? 'FP' : 'TN') : e1.top1Recalled ? 'OK' : e1.anyCandidateRecalled ? 'ANY' : 'MISS',
        A1_errMax: fmtPct(e1.top1CornerError?.maxErrorRatio ?? null),
        A1_score: a1Top ? a1Top.score.total.toFixed(2) : '-',
        'A2_acc/rej': `${a2Run.acceptedCandidates.length}/${a2Run.rejectedCandidates.length}`,
        A2_top1: e2.category === 'negative' ? (a2Top ? 'FP' : 'TN') : e2.top1Recalled ? 'OK' : e2.anyCandidateRecalled ? 'ANY' : 'MISS',
        A2_errMax: fmtPct(e2.top1CornerError?.maxErrorRatio ?? null),
        A2_score: a2Top ? a2Top.score.total.toFixed(2) : '-',
      });

      if (outDir !== null) {
        const gtWork = item.annotation.corners
          ? item.annotation.corners.map((c) => baseline.naturalPointToWorking(c.point, base.edgeMap))
          : null;
        panels.push({
          id: item.annotation.id,
          w: base.edgeMap.workingWidth,
          h: base.edgeMap.workingHeight,
          rgba: renderOverlay(base.edgeMap, gtWork, a1Run, a2Run),
        });
      }
    }

    const track = dataset[0].annotation.track;
    console.log(`\n==================== ${title} ====================`);
    printSummary('A1 — contour/component', cMetrics.summarizeCandidateTrack(track, 'outer_quad', a1Evals));
    printSummary('A2 — straight-line assembly', cMetrics.summarizeCandidateTrack(track, 'outer_quad', a2Evals));
    console.log('\nPer-frame breakdown:');
    console.table(perFrame);

    if (outDir !== null && panels.length > 0) {
      if (previewPrefix === 'track-s') {
        writeGridSheet(panels.slice(0, 9), 3, path.join(outDir, 'track-s-overlays-1.png'));
        writeGridSheet(panels.slice(9), 3, path.join(outDir, 'track-s-overlays-2.png'));
      } else {
        writeGridSheet(panels, 3, path.join(outDir, `${previewPrefix}-overlays.png`));
      }
    }
  };

  // Track S
  const trackS = harness.buildSyntheticE1BenchmarkSet();
  evaluateDataset(trackS, 'TRACK S — SYNTHETIC (14 pos + 3 neg)', 'track-s');

  // Track R1 (read-only)
  const jsonPath = path.join(PILOT_DIR, PILOT_JSON_NAME);
  if (fs.existsSync(jsonPath)) {
    const parsed = schema.parseCaptureDocumentJson(fs.readFileSync(jsonPath, 'utf8'));
    const trackR1 = parsed.value.entries.map((entry) => {
      const bytes = fs.readFileSync(path.join(PILOT_DIR, entry.metadata.imageFilename));
      const sha = crypto.createHash('sha256').update(bytes).digest('hex');
      if (sha !== entry.metadata.imageSha256) {
        throw new Error(`SHA-256 mismatch on ${entry.metadata.imageFilename}`);
      }
      return { annotation: entry.record, frame: decodeRgbaPng(bytes, entry.record.id) };
    });
    evaluateDataset(trackR1, 'TRACK R1 — REAL BACKLIT PILOT (n=6, read-only)', 'track-r1');
  }
} finally {
  await server.close();
}
