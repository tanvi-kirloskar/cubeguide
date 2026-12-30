/* global Buffer, console, performance, process */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { createServer } from 'vite';

/**
 * Read-only Track R2 integrity validator & frozen evaluation runner (E1.1b.4).
 *
 * - Strictly READ-ONLY on `local-data/`.
 * - Does NOT assume R2 exists yet: exits cleanly (0) with capture instructions
 *   if `local-data/e1-real/REC-E1-002-r2-frontlit/` is missing.
 * - Verifies JSON schema, per-image SHA-256 checksums, Homography QA residuals,
 *   and zero SHA-256 overlap with Track R1 (`REC-E1-001-pilot`).
 * - Evaluates unchanged A1, A2, and B on the frozen Day 3 edge baseline using
 *   the audited metric specification, kept strictly separate from R1 and Track S.
 */

const R1_DIR = path.resolve('local-data/e1-real/REC-E1-001-pilot');
const R1_JSON = 'REC-E1-001-pilot_pass3_annotations.json';

const R2_DATASET_ID = 'REC-E1-002-r2-frontlit';
const DEFAULT_R2_DIR = path.resolve(`local-data/e1-real/${R2_DATASET_ID}`);
const DEFAULT_R2_JSON = `${R2_DATASET_ID}_annotations.json`;

function parseCliArgs(argv) {
  let explicitJsonPath = null;
  let includeA2Cached = false;
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--json') {
      const next = argv[i + 1];
      if (next === undefined || next.trim().length === 0 || next.startsWith('--')) {
        throw new Error('Missing value for --json <path>.');
      }
      explicitJsonPath = next;
      i += 1;
    } else if (arg.startsWith('--json=')) {
      const value = arg.slice('--json='.length);
      if (value.trim().length === 0) {
        throw new Error('Missing value for --json=<path>.');
      }
      explicitJsonPath = value;
    } else if (arg === '--include-a2-cached') {
      includeA2Cached = true;
    } else {
      throw new Error(
        `Unsupported argument: "${arg}". Supported flags: --json <path>, --include-a2-cached.`,
      );
    }
  }
  return { explicitJsonPath, includeA2Cached };
}

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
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
  let offset = 8;
  const chunks = [];
  while (offset + 12 <= buffer.length) {
    const len = buffer.readUInt32BE(offset);
    const type = buffer.subarray(offset + 4, offset + 8).toString('ascii');
    const c = buffer.subarray(offset + 8, offset + 8 + len);
    if (type === 'IHDR') {
      width = c.readUInt32BE(0);
      height = c.readUInt32BE(4);
      bitDepth = c[8];
      colorType = c[9];
      interlace = c[12];
    } else if (type === 'IDAT') {
      chunks.push(c);
    } else if (type === 'IEND') {
      break;
    }
    offset += 12 + len;
  }
  if (bitDepth !== 8 || colorType !== 6 || interlace !== 0) {
    throw new Error(
      `Unsupported PNG format in ${sourceId} (bitDepth=${bitDepth}, colorType=${colorType}, interlace=${interlace}). Expected 8-bit non-interlaced RGBA.`,
    );
  }
  const stride = width * 4;
  const raw = zlib.inflateSync(Buffer.concat(chunks));
  if (raw.length < height * (stride + 1)) {
    throw new Error(`Truncated inflated PNG data in ${sourceId}.`);
  }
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
      rgba[dr + x] =
        f === 0
          ? v
          : f === 1
            ? (v + l) & 255
            : f === 2
              ? (v + u) & 255
              : f === 3
                ? (v + ((l + u) >> 1)) & 255
                : (v + paeth(l, u, ul)) & 255;
    }
  }
  return { width, height, data: rgba, timestampMs: 0, sourceId };
}

function sha256Hex(bytes) {
  return crypto.createHash('sha256').update(bytes).digest('hex');
}

function loadR1Hashes() {
  const hashes = new Set();
  const jsonPath = path.join(R1_DIR, R1_JSON);
  if (!fs.existsSync(jsonPath)) return hashes;
  const doc = JSON.parse(fs.readFileSync(jsonPath, 'utf8'));
  for (const entry of doc.entries ?? []) {
    const imgPath = path.join(R1_DIR, entry.metadata.imageFilename);
    if (fs.existsSync(imgPath)) {
      hashes.add(sha256Hex(fs.readFileSync(imgPath)));
    }
  }
  return hashes;
}

function pct(v) {
  return v === null || v === undefined ? 'n/a' : `${(v * 100).toFixed(1)}%`;
}

function fmtMs(v) {
  return v === null || v === undefined ? 'n/a' : `${v.toFixed(2)} ms`;
}

function detectRecoveredProvenance(jsonPath, doc) {
  const filenameFlag = /\.recovered\.json$/i.test(path.basename(jsonPath));
  const noteMatches = doc.entries.filter(
    (e) =>
      typeof e.record.notes === 'string' &&
      /RECOVERED RECONSTRUCTION/i.test(e.record.notes),
  ).length;
  const isRecovered = filenameFlag || noteMatches > 0;
  return {
    isRecovered,
    inputFilenameFlaggedRecovered: filenameFlag,
    entriesWithRecoveredNote: noteMatches,
    coordinatePrecision: isRecovered
      ? 'integer-rounded backup (see record.notes); not exact original floating-point export'
      : 'as stored in annotation JSON',
  };
}

function printAudited(label, s) {
  console.log(
    `\n[${label}] Track ${s.track} (${s.totalFrames} frames: ${s.positiveFrames} pos [${s.positiveEligibleFrames} eligible, ${s.unscorableOccludedCount} occ], ${s.negativeFrames} neg)`,
  );
  console.log(
    `  Correct top-1 (<=25%):      ${s.correctTop1Count}/${s.positiveEligibleFrames} (${pct(s.correctTop1Rate)}) [<=10%: ${s.correctUnderTenPctCount}/${s.positiveEligibleFrames}]`,
  );
  console.log(
    `  Incorrect accepted top-1:   ${s.incorrectTop1Count}/${s.positiveEligibleFrames} (${pct(s.incorrectTop1Rate)})`,
  );
  console.log(
    `  Missed (0 accepted):        ${s.missedTop1Count}/${s.positiveEligibleFrames} (${pct(s.missedTop1Rate)})`,
  );
  console.log(
    `  Correct corner mean err:    mean=${pct(s.correctCornerMeanErrStats.mean)}, med=${pct(s.correctCornerMeanErrStats.median)}, max=${pct(s.correctCornerMeanErrStats.max)}`,
  );
  console.log(
    `  Correct corner max err:     mean=${pct(s.correctCornerMaxErrStats.mean)}, med=${pct(s.correctCornerMaxErrStats.median)}, max=${pct(s.correctCornerMaxErrStats.max)}`,
  );
  console.log(
    `  Incorrect corner mean err:  count=${s.incorrectCornerMeanErrStats.count}, mean=${pct(s.incorrectCornerMeanErrStats.mean)}`,
  );
  console.log(
    `  Pos false proposals:        same-cube overlap=${s.sameCubeOverlappingTotal}, background=${s.backgroundFalseCandidateTotal}`,
  );
  console.log(
    `  Neg FPR / accepted per neg: ${s.negativeFramesWithFpCount}/${s.negativeFrames} (${pct(s.negativeFrameFPR)}) | ${s.acceptedCandidatesNegativeTotal}/${s.negativeFrames} (${s.acceptedCandidatesPerNegativeImage !== null ? s.acceptedCandidatesPerNegativeImage.toFixed(2) : 'n/a'})`,
  );
  console.log(
    `  Multi-cand freq / ambig:    ${s.multiCandidateFrameCount}/${s.totalFrames} (${pct(s.multiCandidateFrequency)}) | ${s.ambiguousFrameCount}/${s.multiCandidateFrameCount} (${pct(s.conditionalAmbiguityRate)})`,
  );
  if (s.candidateType === 'sticker_lattice') {
    console.log(
      `  Observed slots (/9):        mean=${s.observedSlotsStats.mean !== null ? s.observedSlotsStats.mean.toFixed(2) : 'n/a'}, full9=${s.fullNineSlotFrameCount}, missingTotal=${s.totalMissingSlots}`,
    );
    console.log(
      `  Grid-fit RMSE residual:     mean=${pct(s.gridFitResidualStats.mean)}, max=${pct(s.gridFitResidualStats.max)}`,
    );
  }
  const latencyEntries = Object.entries(s.stageLatencyStats ?? {});
  if (latencyEntries.length > 0) {
    console.log('  Stage latency (ms):');
    for (const [stage, stats] of latencyEntries) {
      console.log(
        `    ${stage.padEnd(24)} mean=${fmtMs(stats.mean)}, med=${fmtMs(stats.median)}, max=${fmtMs(stats.max)} (n=${stats.count})`,
      );
    }
  }
}

let cli;
try {
  cli = parseCliArgs(process.argv.slice(2));
} catch (err) {
  console.error(`ERROR: ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
}

const isExplicitJson = cli.explicitJsonPath !== null;
const r2JsonPath = isExplicitJson
  ? path.resolve(cli.explicitJsonPath)
  : path.join(DEFAULT_R2_DIR, DEFAULT_R2_JSON);
const r2Dir = isExplicitJson ? path.dirname(r2JsonPath) : DEFAULT_R2_DIR;
const r1Hashes = loadR1Hashes();

if (isExplicitJson) {
  let stat = null;
  try {
    stat = fs.statSync(r2JsonPath);
  } catch {
    console.error(`ERROR: Explicit --json file not found or unreadable: ${r2JsonPath}`);
    process.exit(1);
  }
  if (!stat.isFile()) {
    console.error(`ERROR: Explicit --json path is not a regular file: ${r2JsonPath}`);
    process.exit(1);
  }
} else if (!fs.existsSync(r2JsonPath)) {
  console.log('=== TRACK R2 — NOT CAPTURED YET (DRY RUN OK) ===');
  console.log(`Expected folder: ${r2Dir}`);
  console.log(`Expected JSON:   ${r2JsonPath}`);
  console.log(`Track R1 hashes loaded for duplicate check: ${r1Hashes.size} (untouched)`);
  console.log('Follow experiments/e1-detection/track-r2/TRACK-R2-PROTOCOL.md to capture R2.');
  process.exit(0);
}

const server = await createServer({
  server: { middlewareMode: true },
  appType: 'custom',
  logLevel: 'silent',
});

try {
  const schema = await server.ssrLoadModule('/experiments/e1-detection/capture-lab/schema.ts');
  const annotationMod = await server.ssrLoadModule('/experiments/e1-detection/annotation.ts');
  const baseline = await server.ssrLoadModule('/experiments/e1-detection/candidates/edge-baseline.ts');
  const candA = await server.ssrLoadModule('/experiments/e1-detection/candidates/outer-quad/candidate-a.ts');
  const candA2Cached = cli.includeA2Cached
    ? await server.ssrLoadModule('/experiments/e1-detection/candidates/outer-quad/path-a2-cached.ts')
    : null;
  const candB = await server.ssrLoadModule('/experiments/e1-detection/candidates/sticker-lattice/candidate-b.ts');
  const audited = await server.ssrLoadModule('/experiments/e1-detection/candidates/sticker-lattice/audited-comparison.ts');

  const parsed = schema.parseCaptureDocumentJson(fs.readFileSync(r2JsonPath, 'utf8'));
  if (!parsed.ok) {
    throw new Error(`Invalid Track R2 JSON: ${parsed.errors.join(' ')}`);
  }
  const doc = parsed.value;
  if (doc.track !== 'R') {
    throw new Error(`Expected Track "R" in R2 JSON, received "${doc.track}".`);
  }
  if (doc.datasetId !== R2_DATASET_ID) {
    console.warn(
      `WARNING: datasetId is "${doc.datasetId}" (expected "${R2_DATASET_ID}").`,
    );
  }

  const seenR2Hashes = new Set();
  const dataset = [];
  const qaRows = [];
  const provenance = detectRecoveredProvenance(r2JsonPath, doc);

  for (const entry of doc.entries) {
    const imgPath = path.join(r2Dir, entry.metadata.imageFilename);
    if (!fs.existsSync(imgPath)) {
      throw new Error(`Missing image file referenced by JSON: ${entry.metadata.imageFilename}`);
    }
    const bytes = fs.readFileSync(imgPath);
    const sha = sha256Hex(bytes);
    if (entry.metadata.imageSha256 !== undefined && sha !== entry.metadata.imageSha256) {
      throw new Error(`SHA-256 mismatch for ${entry.metadata.imageFilename}.`);
    }
    if (r1Hashes.has(sha)) {
      throw new Error(
        `Duplicate frame detected: ${entry.metadata.imageFilename} matches a Track R1 image SHA-256.`,
      );
    }
    if (seenR2Hashes.has(sha)) {
      console.warn(`WARNING: duplicate SHA-256 inside R2 for ${entry.metadata.imageFilename}.`);
    }
    seenR2Hashes.add(sha);

    const frame = decodeRgbaPng(bytes, entry.record.id);
    if (frame.width !== entry.record.imageWidth || frame.height !== entry.record.imageHeight) {
      throw new Error(
        `Dimension mismatch on ${entry.record.id}: PNG ${frame.width}x${frame.height} vs JSON ${entry.record.imageWidth}x${entry.record.imageHeight}.`,
      );
    }
    const qa = annotationMod.runHomographyQA(entry.record);
    qaRows.push({
      id: entry.record.id,
      cubePresent: entry.record.isCubePresent,
      size: `${frame.width}x${frame.height}`,
      qaStatus: qa.status,
      meanRes: pct(qa.meanResidualRatio),
      maxRes: pct(qa.maxResidualRatio),
      lighting: entry.metadata.lightingNote ?? '-',
    });
    dataset.push({ annotation: entry.record, frame });
  }

  console.log(`=== TRACK R2 INTEGRITY & HOMOGRAPHY QA (${doc.datasetId}, n=${dataset.length}) ===`);
  console.log(`Input JSON: ${r2JsonPath}`);
  console.log(`Image dir:  ${r2Dir}`);
  console.log(`Mode:       ${isExplicitJson ? 'explicit --json' : 'default'}`);
  if (provenance.isRecovered) {
    console.log(
      `PROVENANCE: RECOVERED RECONSTRUCTION (filenameFlag=${provenance.inputFilenameFlaggedRecovered}, notesFlagged=${provenance.entriesWithRecoveredNote}/${doc.entries.length}) — ${provenance.coordinatePrecision}`,
    );
  } else {
    console.log(`PROVENANCE: ${provenance.coordinatePrecision}`);
  }
  console.log('Verified: SHA-256 checksums match, zero overlap with Track R1.');
  console.table(qaRows);

  const a1Evals = [];
  const a2Evals = [];
  const a2CachedEvals = [];
  const bEvals = [];
  const perFrame = [];

  for (const item of dataset) {
    const tE0 = performance.now();
    const base = baseline.runProvisionalEdgeBaseline(item.frame);
    const edgeMs = performance.now() - tE0;

    const a1Run = candA.runCandidateA1(base.edgeMap);
    const a2Run = candA.runCandidateA2(base.edgeMap);
    const a2CachedRun = candA2Cached ? candA2Cached.runCandidateA2Cached(base.edgeMap) : null;
    const bOut = candB.runCandidateBWithExtras(base.edgeMap);

    const evA1 = audited.evaluateFrameAudited(item.annotation, {
      ...a1Run,
      stageTimingsMs: { edgeBaselineMs: edgeMs, ...a1Run.stageTimingsMs },
    });
    const evA2 = audited.evaluateFrameAudited(item.annotation, {
      ...a2Run,
      stageTimingsMs: { edgeBaselineMs: edgeMs, ...a2Run.stageTimingsMs },
    });
    const evA2Cached = a2CachedRun
      ? audited.evaluateFrameAudited(item.annotation, {
          ...a2CachedRun,
          stageTimingsMs: { edgeBaselineMs: edgeMs, ...a2CachedRun.stageTimingsMs },
        })
      : null;
    const evB = audited.evaluateFrameAudited(item.annotation, {
      ...bOut.result,
      stageTimingsMs: { edgeBaselineMs: edgeMs, ...bOut.result.stageTimingsMs },
    });

    a1Evals.push(evA1);
    a2Evals.push(evA2);
    if (evA2Cached !== null) a2CachedEvals.push(evA2Cached);
    bEvals.push(evB);

    const bTop = bOut.result.acceptedCandidates[0] ?? null;
    perFrame.push({
      id: item.annotation.id,
      edge_ms: Number(edgeMs.toFixed(2)),
      A1: evA1.outcome,
      A1_errMax: pct(evA1.top1MaxErrRatio),
      A1_ms: Number((a1Run.stageTimingsMs.totalMs ?? 0).toFixed(2)),
      A2: evA2.outcome,
      A2_errMax: pct(evA2.top1MaxErrRatio),
      A2_ms: Number((a2Run.stageTimingsMs.totalMs ?? 0).toFixed(2)),
      ...(a2CachedRun !== null && evA2Cached !== null
        ? {
            A2C: evA2Cached.outcome,
            A2C_errMax: pct(evA2Cached.top1MaxErrRatio),
            A2C_ms: Number((a2CachedRun.stageTimingsMs.totalMs ?? 0).toFixed(2)),
          }
        : {}),
      B_tiles: bOut.extras.extractedTileCount,
      B: evB.outcome,
      B_slots: bTop ? `${9 - bTop.missingSlots.length}/9` : '-',
      B_errMax: pct(evB.top1MaxErrRatio),
      B_ms: Number((bOut.result.stageTimingsMs.totalMs ?? 0).toFixed(2)),
    });
  }

  const summaryA1 = audited.summarizeAuditedTrack('R', 'outer_quad', a1Evals);
  const summaryA2 = audited.summarizeAuditedTrack('R', 'outer_quad', a2Evals);
  const summaryA2Cached =
    a2CachedEvals.length > 0
      ? audited.summarizeAuditedTrack('R', 'outer_quad', a2CachedEvals)
      : null;
  const summaryB = audited.summarizeAuditedTrack('R', 'sticker_lattice', bEvals);

  console.log('\n=== TRACK R2 FROZEN EVALUATION (untuned, separate from R1 & Track S) ===');
  printAudited('A1 — contour (frozen)', summaryA1);
  printAudited('A2 — straight-line (frozen)', summaryA2);
  if (summaryA2Cached !== null) {
    printAudited('A2-Cached — straight-line (experimental cached scorer)', summaryA2Cached);
  }
  printAudited('B — sticker-centre lattice (frozen)', summaryB);
  console.log('\nPer-frame breakdown:');
  console.table(perFrame);

  const outputDir = path.join(r2Dir, 'benchmark-outputs');
  fs.mkdirSync(outputDir, { recursive: true });
  const slug = new Date().toISOString().replace(/[:.]/g, '-');
  const tag = provenance.isRecovered ? 'recovered-' : '';
  const cachedTag = cli.includeA2Cached ? 'with-a2-cached-' : '';
  const outputPath = path.join(
    outputDir,
    `${doc.datasetId}-frozen-${cachedTag}${tag}${slug}.json`,
  );
  const artifact = {
    generatedAtIso: new Date().toISOString(),
    datasetId: doc.datasetId,
    track: doc.track,
    inputJsonPath: r2JsonPath,
    imageDir: r2Dir,
    inputMode: isExplicitJson ? 'explicit_cli_json' : 'default',
    includeA2Cached: cli.includeA2Cached,
    provenance,
    qaRows,
    summaries: {
      A1: summaryA1,
      A2: summaryA2,
      ...(summaryA2Cached !== null ? { A2_cached: summaryA2Cached } : {}),
      B: summaryB,
    },
    perFrame,
    frameEvaluations: {
      A1: a1Evals,
      A2: a2Evals,
      ...(a2CachedEvals.length > 0 ? { A2_cached: a2CachedEvals } : {}),
      B: bEvals,
    },
  };
  fs.writeFileSync(outputPath, `${JSON.stringify(artifact, null, 2)}\n`, {
    encoding: 'utf8',
    flag: 'wx',
  });
  console.log(`\nSaved benchmark artifact: ${outputPath}`);
} finally {
  await server.close();
}
