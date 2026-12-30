/* global Buffer, console, performance, process */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { createServer } from 'vite';

/**
 * Read-only head-to-head evaluation runner: Candidate B vs unchanged Candidate A2
 * using the AUDITED metric specification (`audited-comparison.ts`).
 *
 * - Keeps Track S (14 pos + 3 neg) and Track R1 (6 real backlit images) separate.
 * - Never modifies Candidate A, the frozen edge baseline, or `local-data/`.
 * - Saves optional overlay preview PNGs strictly outside the repository.
 */

const PILOT_DIR = path.resolve('local-data/e1-real/REC-E1-001-pilot');
const PILOT_JSON_NAME = 'REC-E1-001-pilot_pass3_annotations.json';

const CRC_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i += 1) {
  let c = i;
  for (let k = 0; k < 8; k += 1) c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  CRC_TABLE[i] = c >>> 0;
}

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i += 1) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function makeChunk(type, data) {
  const t = Buffer.from(type, 'ascii');
  const l = Buffer.alloc(4);
  l.writeUInt32BE(data.length, 0);
  const body = Buffer.concat([t, data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body), 0);
  return Buffer.concat([l, body, crc]);
}

function encodeRgbaPng(width, height, rgba) {
  const stride = width * 4;
  const raw = Buffer.alloc(height * (stride + 1));
  for (let y = 0; y < height; y += 1) {
    raw[y * (stride + 1)] = 0;
    Buffer.from(rgba.buffer, rgba.byteOffset + y * stride, stride).copy(raw, y * (stride + 1) + 1);
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; ihdr[9] = 6; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    makeChunk('IHDR', ihdr),
    makeChunk('IDAT', zlib.deflateSync(raw, { level: 6 })),
    makeChunk('IEND', Buffer.alloc(0)),
  ]);
}

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

function decodeRgbaPng(buffer, sourceId) {
  let width = 0, height = 0, bitDepth = 0, colorType = 0, interlace = 0, offset = 8;
  const chunks = [];
  while (offset + 12 <= buffer.length) {
    const len = buffer.readUInt32BE(offset);
    const type = buffer.subarray(offset + 4, offset + 8).toString('ascii');
    const c = buffer.subarray(offset + 8, offset + 8 + len);
    if (type === 'IHDR') {
      width = c.readUInt32BE(0); height = c.readUInt32BE(4);
      bitDepth = c[8]; colorType = c[9]; interlace = c[12];
    } else if (type === 'IDAT') chunks.push(c);
    else if (type === 'IEND') break;
    offset += 12 + len;
  }
  if (bitDepth !== 8 || colorType !== 6 || interlace !== 0) {
    throw new Error(`Unsupported PNG format in ${sourceId}.`);
  }
  const stride = width * 4;
  const raw = zlib.inflateSync(Buffer.concat(chunks));
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    const f = raw[y * (stride + 1)];
    const sr = y * (stride + 1) + 1;
    const dr = y * stride;
    for (let x = 0; x < stride; x += 1) {
      const v = raw[sr + x];
      const l = x >= 4 ? rgba[dr + x - 4] : 0;
      const u = y > 0 ? rgba[dr - stride + x] : 0;
      const ul = y > 0 && x >= 4 ? rgba[dr - stride + x - 4] : 0;
      rgba[dr + x] = f === 0 ? v : f === 1 ? (v + l) & 255 : f === 2 ? (v + u) & 255 : f === 3 ? (v + ((l + u) >> 1)) & 255 : (v + paeth(l, u, ul)) & 255;
    }
  }
  return { width, height, data: rgba, timestampMs: 0, sourceId };
}

function drawLine(rgba, w, h, x0, y0, x1, y1, color, r = 0) {
  const dx = x1 - x0, dy = y1 - y0;
  const steps = Math.max(1, Math.ceil(Math.hypot(dx, dy)));
  for (let i = 0; i <= steps; i += 1) {
    const px = Math.round(x0 + (dx * i) / steps);
    const py = Math.round(y0 + (dy * i) / steps);
    for (let oy = -r; oy <= r; oy += 1) {
      for (let ox = -r; ox <= r; ox += 1) {
        const tx = px + ox, ty = py + oy;
        if (tx < 0 || tx >= w || ty < 0 || ty >= h) continue;
        const o = (ty * w + tx) * 4;
        rgba[o] = color[0]; rgba[o + 1] = color[1]; rgba[o + 2] = color[2]; rgba[o + 3] = 255;
      }
    }
  }
}

function drawQuad(rgba, w, h, quad, color, r = 1) {
  for (let i = 0; i < 4; i += 1) {
    drawLine(rgba, w, h, quad[i].x, quad[i].y, quad[(i + 1) % 4].x, quad[(i + 1) % 4].y, color, r);
  }
}

function drawCross(rgba, w, h, pt, color, rad = 4) {
  drawLine(rgba, w, h, pt.x - rad, pt.y, pt.x + rad, pt.y, color, 0);
  drawLine(rgba, w, h, pt.x, pt.y - rad, pt.x, pt.y + rad, color, 0);
}

function renderOverlayB(edgeMap, gtCornersWork, bRun, extractedRegions, a2Run) {
  // Dim edge background | Cyan = GT quad | Blue dots = extracted tile regions
  // Yellow = A2 top-1 | Green = B top-1 accepted quad + green crosses at matched centres
  // Magenta = B best rejected incomplete quad (when 0 accepted)
  const w = edgeMap.workingWidth, h = edgeMap.workingHeight;
  const rgba = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i += 1) {
    const v = edgeMap.edges[i] > 0 ? 175 : 14;
    const o = i * 4;
    rgba[o] = v; rgba[o + 1] = v; rgba[o + 2] = v; rgba[o + 3] = 255;
  }
  for (const reg of extractedRegions) {
    drawCross(rgba, w, h, reg.workingCentroid, [70, 140, 255], 3);
  }
  if (gtCornersWork) drawQuad(rgba, w, h, gtCornersWork, [0, 220, 255], 0);
  if (a2Run.acceptedCandidates.length > 0) {
    drawQuad(rgba, w, h, a2Run.acceptedCandidates[0].workingQuad, [255, 220, 0], 0);
  }
  if (bRun.acceptedCandidates.length > 0) {
    const top = bRun.acceptedCandidates[0];
    if (top.inferredWorkingQuad) drawQuad(rgba, w, h, top.inferredWorkingQuad, [0, 255, 100], 1);
    for (const r of top.observedRegions) {
      drawCross(rgba, w, h, r.workingCentroid, [0, 255, 100], 5);
    }
  } else if (bRun.rejectedCandidates.length > 0) {
    const bestRej = bRun.rejectedCandidates[0];
    if (bestRej.inferredWorkingQuad) drawQuad(rgba, w, h, bestRej.inferredWorkingQuad, [255, 80, 200], 0);
    for (const r of bestRej.observedRegions) {
      drawCross(rgba, w, h, r.workingCentroid, [255, 80, 200], 4);
    }
  }
  return rgba;
}

function writeSheet(panels, cols, outPath) {
  if (panels.length === 0) return;
  const tw = panels[0].w, th = panels[0].h, gap = 4;
  const rows = Math.ceil(panels.length / cols);
  const sw = cols * tw + (cols - 1) * gap;
  const sh = rows * th + (rows - 1) * gap;
  const sheet = new Uint8ClampedArray(sw * sh * 4);
  for (let i = 0; i < sheet.length; i += 4) {
    sheet[i] = 48; sheet[i + 1] = 48; sheet[i + 2] = 48; sheet[i + 3] = 255;
  }
  panels.forEach((p, idx) => {
    const ox = (idx % cols) * (tw + gap);
    const oy = Math.floor(idx / cols) * (th + gap);
    for (let y = 0; y < th; y += 1) {
      for (let x = 0; x < tw; x += 1) {
        const s = (y * tw + x) * 4;
        const d = ((oy + y) * sw + (ox + x)) * 4;
        sheet[d] = p.rgba[s]; sheet[d + 1] = p.rgba[s + 1]; sheet[d + 2] = p.rgba[s + 2]; sheet[d + 3] = 255;
      }
    }
  });
  fs.writeFileSync(outPath, encodeRgbaPng(sw, sh, sheet));
}

function pct(v) { return v === null || v === undefined ? 'n/a' : `${(v * 100).toFixed(1)}%`; }
function ms(v) { return v === null || v === undefined ? 'n/a' : `${v.toFixed(3)} ms`; }

function printAudited(label, s) {
  console.log(`\n[${label}] Track ${s.track} (${s.totalFrames} frames: ${s.positiveFrames} pos, ${s.negativeFrames} neg)`);
  console.log(`  Correct top-1 (<=25%):      ${s.correctTop1Count}/${s.positiveEligibleFrames} (${pct(s.correctTop1Rate)}) [<=10%: ${s.correctUnderTenPctCount}/${s.positiveEligibleFrames}]`);
  console.log(`  Incorrect accepted top-1:   ${s.incorrectTop1Count}/${s.positiveEligibleFrames} (${pct(s.incorrectTop1Rate)})`);
  console.log(`  Missed (0 accepted):        ${s.missedTop1Count}/${s.positiveEligibleFrames} (${pct(s.missedTop1Rate)})`);
  console.log(`  Any-candidate recall:       ${s.anyCandidateRecalledCount}/${s.positiveEligibleFrames} (${pct(s.anyCandidateRecallRate)})`);
  console.log(`  Correct corner mean err:    mean=${pct(s.correctCornerMeanErrStats.mean)}, med=${pct(s.correctCornerMeanErrStats.median)}, p95=${pct(s.correctCornerMeanErrStats.p95)}, max=${pct(s.correctCornerMeanErrStats.max)}`);
  console.log(`  Correct corner max err:     mean=${pct(s.correctCornerMaxErrStats.mean)}, med=${pct(s.correctCornerMaxErrStats.median)}, max=${pct(s.correctCornerMaxErrStats.max)}`);
  console.log(`  Incorrect corner mean err:  count=${s.incorrectCornerMeanErrStats.count}, mean=${pct(s.incorrectCornerMeanErrStats.mean)}, max=${pct(s.incorrectCornerMeanErrStats.max)}`);
  console.log(`  Pos false proposals:        same-cube overlap=${s.sameCubeOverlappingTotal}, background=${s.backgroundFalseCandidateTotal}, totalAccepted=${s.totalAcceptedOnPositives}`);
  console.log(`  Neg FPR / accepted per neg: ${s.negativeFramesWithFpCount}/${s.negativeFrames} (${pct(s.negativeFrameFPR)}) | ${s.acceptedCandidatesNegativeTotal}/${s.negativeFrames} (${s.acceptedCandidatesPerNegativeImage !== null ? s.acceptedCandidatesPerNegativeImage.toFixed(2) : 'n/a'})`);
  console.log(`  Accepted quad validity:     ${s.validAcceptedQuadTotal}/${s.acceptedQuadTotal} (${pct(s.quadValidityRate)})`);
  console.log(`  Multi-cand freq (all):      ${s.multiCandidateFrameCount}/${s.totalFrames} (${pct(s.multiCandidateFrequency)})`);
  console.log(`  Cond. ambiguity (<0.1):     ${s.ambiguousFrameCount}/${s.multiCandidateFrameCount} (${pct(s.conditionalAmbiguityRate)})`);
  if (s.candidateType === 'sticker_lattice') {
    console.log(`  Observed slots (/9):        mean=${s.observedSlotsStats.mean !== null ? s.observedSlotsStats.mean.toFixed(2) : 'n/a'}, min/max=${s.observedSlotsStats.count > 0 ? `${s.observedSlotsStats.count} scored` : '0'}, full9=${s.fullNineSlotFrameCount}, missingTotal=${s.totalMissingSlots}`);
    console.log(`  Grid-fit RMSE residual:     mean=${pct(s.gridFitResidualStats.mean)}, med=${pct(s.gridFitResidualStats.median)}, max=${pct(s.gridFitResidualStats.max)}`);
    console.log(`  Ambiguous slot assignments: ${s.ambiguousAssignmentFrameCount} top-1 frames`);
  }
  console.log(`  Stage latency (median/p95):`);
  for (const [k, st] of Object.entries(s.stageLatencyStats)) {
    console.log(`    - ${k.padEnd(20)} median=${ms(st.median)}, p95=${ms(st.p95)}, max=${ms(st.max)}`);
  }
}

const outDirIdx = process.argv.indexOf('--out-dir');
const outDir = outDirIdx >= 0 && process.argv[outDirIdx + 1] ? path.resolve(process.argv[outDirIdx + 1]) : null;
if (outDir) fs.mkdirSync(outDir, { recursive: true });

const server = await createServer({ server: { middlewareMode: true }, appType: 'custom', logLevel: 'silent' });

try {
  const baseline = await server.ssrLoadModule('/experiments/e1-detection/candidates/edge-baseline.ts');
  const candA = await server.ssrLoadModule('/experiments/e1-detection/candidates/outer-quad/candidate-a.ts');
  const candB = await server.ssrLoadModule('/experiments/e1-detection/candidates/sticker-lattice/candidate-b.ts');
  const audited = await server.ssrLoadModule('/experiments/e1-detection/candidates/sticker-lattice/audited-comparison.ts');
  const harness = await server.ssrLoadModule('/experiments/e1-detection/eval-harness.ts');
  const schema = await server.ssrLoadModule('/experiments/e1-detection/capture-lab/schema.ts');

  const evaluate = (dataset, title, prefix) => {
    const a2Evals = [], bEvals = [], rows = [], panels = [];
    for (const item of dataset) {
      const tE0 = performance.now();
      const base = baseline.runProvisionalEdgeBaseline(item.frame);
      const edgeMs = performance.now() - tE0;

      const a2Raw = candA.runCandidateA2(base.edgeMap);
      const a2Run = { ...a2Raw, stageTimingsMs: { edgeBaselineMs: edgeMs, ...a2Raw.stageTimingsMs } };

      const extracted = candB.extractTileRegions(base.edgeMap);
      const bOut = candB.runCandidateBWithExtras(base.edgeMap);
      const bRun = { ...bOut.result, stageTimingsMs: { edgeBaselineMs: edgeMs, ...bOut.result.stageTimingsMs } };

      const evA2 = audited.evaluateFrameAudited(item.annotation, a2Run);
      const evB = audited.evaluateFrameAudited(item.annotation, bRun);
      a2Evals.push(evA2);
      bEvals.push(evB);

      const bTop = bRun.acceptedCandidates[0] ?? null;
      rows.push({
        id: item.annotation.id,
        tiles: bOut.extras.extractedTileCount,
        'B_acc/rej': `${bRun.acceptedCandidates.length}/${bRun.rejectedCandidates.length}`,
        B_out: evB.outcome,
        B_slots: bTop ? `${9 - bTop.missingSlots.length}/9` : '-',
        B_fit: bTop?.gridFitResidualRatio !== null && bTop?.gridFitResidualRatio !== undefined ? pct(bTop.gridFitResidualRatio) : '-',
        B_errMax: pct(evB.top1MaxErrRatio),
        B_amb: bTop?.isAmbiguous ? 'YES' : bTop ? 'no' : '-',
        A2_out: evA2.outcome,
        A2_errMax: pct(evA2.top1MaxErrRatio),
      });

      if (outDir) {
        const gtWork = item.annotation.corners
          ? item.annotation.corners.map((c) => baseline.naturalPointToWorking(c.point, base.edgeMap))
          : null;
        panels.push({
          w: base.edgeMap.workingWidth,
          h: base.edgeMap.workingHeight,
          rgba: renderOverlayB(base.edgeMap, gtWork, bRun, extracted.regions, a2Run),
        });
      }
    }

    const track = dataset[0].annotation.track;
    console.log(`\n==================== ${title} ====================`);
    printAudited('A2 — straight-line (unchanged, audited metrics)', audited.summarizeAuditedTrack(track, 'outer_quad', a2Evals));
    printAudited('B — sticker-centre lattice (audited metrics)', audited.summarizeAuditedTrack(track, 'sticker_lattice', bEvals));
    console.log('\nPer-frame breakdown:');
    console.table(rows);

    if (outDir && panels.length > 0) {
      if (prefix === 'track-s') {
        writeSheet(panels.slice(0, 9), 3, path.join(outDir, 'track-s-a2-vs-b-1.png'));
        writeSheet(panels.slice(9), 3, path.join(outDir, 'track-s-a2-vs-b-2.png'));
      } else {
        writeSheet(panels, 3, path.join(outDir, `${prefix}-a2-vs-b.png`));
      }
    }
  };

  evaluate(harness.buildSyntheticE1BenchmarkSet(), 'TRACK S — SYNTHETIC (14 pos + 3 neg)', 'track-s');

  const jsonPath = path.join(PILOT_DIR, PILOT_JSON_NAME);
  if (fs.existsSync(jsonPath)) {
    const parsed = schema.parseCaptureDocumentJson(fs.readFileSync(jsonPath, 'utf8'));
    const trackR1 = parsed.value.entries.map((entry) => {
      const bytes = fs.readFileSync(path.join(PILOT_DIR, entry.metadata.imageFilename));
      const sha = crypto.createHash('sha256').update(bytes).digest('hex');
      if (sha !== entry.metadata.imageSha256) throw new Error(`SHA-256 mismatch on ${entry.metadata.imageFilename}`);
      return { annotation: entry.record, frame: decodeRgbaPng(bytes, entry.record.id) };
    });
    evaluate(trackR1, 'TRACK R1 — REAL BACKLIT PILOT (n=6, read-only)', 'track-r1');
  }
} finally {
  await server.close();
}
