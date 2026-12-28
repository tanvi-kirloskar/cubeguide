/* global Buffer, console */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { createServer } from 'vite';

/**
 * Read-only CLI benchmark runner for E1.1b.1.
 *
 * - Runs Track S (14 positive + 3 negative synthetic fixtures) always.
 * - Reads Track R pilot (`local-data/e1-real/REC-E1-001-pilot/`) strictly
 *   READ-ONLY if present locally, using Pass 3 annotations explicitly.
 * - Reports Track S and Track R completely separately.
 * - Zero external dependencies (uses Vite's built-in SSR module loader and
 *   Node's built-in `zlib` to decode 8-bit non-interlaced RGBA PNGs).
 */

const PILOT_DIR = path.resolve('local-data/e1-real/REC-E1-001-pilot');
const PILOT_JSON_NAME = 'REC-E1-001-pilot_pass3_annotations.json';

function paethPredictor(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

/** Minimal pure-Node decoder for standard 8-bit non-interlaced RGBA PNGs. */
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
      `Unsupported PNG format in ${sourceId} (bitDepth=${bitDepth}, colorType=${colorType}, interlace=${interlace}). Expected 8-bit non-interlaced RGBA.`,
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
      throw new Error(
        `SHA-256 mismatch reading ${entry.metadata.imageFilename} (expected ${entry.metadata.imageSha256}, got ${sha}).`,
      );
    }
    const frame = decodeRgbaPng(bytes, entry.record.id);
    inputs.push({ annotation: entry.record, frame });
  }
  return inputs;
}

function printPerFrameTable(report, track) {
  const rows = report.frames
    .filter((f) => f.evaluation.track === track)
    .map((f) => ({
      id: f.evaluation.id,
      group: f.evaluation.conditionGroup,
      outcome: f.evaluation.outcome,
      status: f.evaluation.status,
      cornerMaxPct:
        f.evaluation.cornerError?.maxErrorRatio !== null &&
        f.evaluation.cornerError?.maxErrorRatio !== undefined
          ? `${(f.evaluation.cornerError.maxErrorRatio * 100).toFixed(1)}%`
          : '-',
      centerMeanPct:
        f.evaluation.stickerCenterError?.meanErrorRatio !== null &&
        f.evaluation.stickerCenterError?.meanErrorRatio !== undefined
          ? `${(f.evaluation.stickerCenterError.meanErrorRatio * 100).toFixed(1)}%`
          : '-',
      ms: f.evaluation.latencyMs !== null ? f.evaluation.latencyMs.toFixed(3) : '-',
    }));
  console.table(rows);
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

  const { FixedRoiBaseline } = detectionMod;
  const {
    buildSyntheticE1BenchmarkSet,
    createAssumedRoiBenchmarkAdapter,
    formatTrackSummary,
    runDetectorBenchmark,
  } = harnessMod;
  const { parseCaptureDocumentJson } = schemaMod;

  const trackS = buildSyntheticE1BenchmarkSet();
  const guideDetector = new FixedRoiBaseline();
  const assumedRoiDetector = createAssumedRoiBenchmarkAdapter();

  // Warm-up call to reduce JIT cold-start skew in harness latency stats.
  if (trackS.length > 0) {
    guideDetector.detect(trackS[0].frame);
    assumedRoiDetector.detect(trackS[0].frame);
  }

  console.log('=== TRACK S — SYNTHETIC BENCHMARK (14 positive + 3 negative) ===');
  const guideS = runDetectorBenchmark(trackS, guideDetector, {
    isGuidedReferenceBaseline: true,
  });
  console.log(
    formatTrackSummary(guideS.byTrack.S, 'Fixed-ROI (production non-claiming guide)', {
      isGuidedReferenceBaseline: true,
    }),
  );
  console.log('');
  const assumedS = runDetectorBenchmark(trackS, assumedRoiDetector, {
    isGuidedReferenceBaseline: true,
  });
  console.log(
    formatTrackSummary(assumedS.byTrack.S, 'Fixed-ROI (experiment-only assumed-roi adapter)', {
      isGuidedReferenceBaseline: true,
    }),
  );
  printPerFrameTable(assumedS, 'S');

  const trackR = loadTrackRPilotReadOnly(parseCaptureDocumentJson);
  if (trackR === null) {
    console.log('\n=== TRACK R — SKIPPED (local-data pilot not found) ===');
  } else {
    console.log(
      `\n=== TRACK R — REAL PILOT SMOKE ONLY (${PILOT_JSON_NAME}, read-only, n=${trackR.length}, 0 negatives) ===`,
    );
    console.log(
      'Note: Blind Pass 3 intra-annotator repeatability floor on R1_04/R1_06 is median 3.32%, p95 5.30%, max 5.35%.',
    );
    const guideR = runDetectorBenchmark(trackR, guideDetector, {
      isGuidedReferenceBaseline: true,
    });
    console.log(
      formatTrackSummary(guideR.byTrack.R, 'Fixed-ROI (production non-claiming guide)', {
        isGuidedReferenceBaseline: true,
      }),
    );
    console.log('');
    const assumedR = runDetectorBenchmark(trackR, assumedRoiDetector, {
      isGuidedReferenceBaseline: true,
    });
    console.log(
      formatTrackSummary(assumedR.byTrack.R, 'Fixed-ROI (experiment-only assumed-roi adapter)', {
        isGuidedReferenceBaseline: true,
      }),
    );
    printPerFrameTable(assumedR, 'R');
  }
} finally {
  await server.close();
}
