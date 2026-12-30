/* global Buffer, console */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { createServer } from 'vite';

/**
 * Read-only reproducibility check verifying `runProvisionalEdgeBaseline()`
 * matches the direct Day 3 primitive pipeline byte-for-byte on representative
 * Track S fixtures and all 6 Track R pilot images, and checks coordinate
 * conversion round-trips on the real annotated quads.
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

function bufEqual(a, b) {
  return Buffer.from(a.buffer, a.byteOffset, a.byteLength).equals(
    Buffer.from(b.buffer, b.byteOffset, b.byteLength),
  );
}

const server = await createServer({
  server: { middlewareMode: true },
  appType: 'custom',
  logLevel: 'silent',
});

try {
  const det = await server.ssrLoadModule('/src/vision/detection/index.ts');
  const baseline = await server.ssrLoadModule('/experiments/e1-detection/candidates/edge-baseline.ts');
  const harness = await server.ssrLoadModule('/experiments/e1-detection/eval-harness.ts');
  const schema = await server.ssrLoadModule('/experiments/e1-detection/capture-lab/schema.ts');

  const checkFrame = (id, frame, corners) => {
    const out = baseline.runProvisionalEdgeBaseline(frame);
    const e = out.edgeMap;

    const { workingWidth, workingHeight } = baseline.computeWorkingDimensions(frame.width, frame.height);
    const down = det.downsampleRgba(frame, workingWidth, workingHeight);
    const gray = det.toGrayscale(down.frame);
    const blurred = det.applyGaussianBlur(gray, 3);
    const sobel = det.computeSobelGradients(blurred);
    const nms = det.applyNonMaximumSuppression(sobel);
    const hyst = det.applyHysteresisThreshold(nms, {
      lowThreshold: 25,
      highThreshold: 75,
      connectivity: 8,
    });

    const edgesMatch = bufEqual(e.edges, hyst.edges);
    const magMatch = bufEqual(e.magnitude, nms.magnitude);
    const binsMatch = bufEqual(e.directionBins, nms.directionBins);
    const countsMatch =
      e.strongCount === hyst.strongCount &&
      e.weakCount === hyst.weakCount &&
      e.retainedWeakCount === hyst.retainedWeakCount &&
      e.retainedCount === hyst.retainedCount;

    let maxRoundTripErr = 0;
    if (corners) {
      const workQ = baseline.naturalQuadToWorking(corners, e);
      const natQ = baseline.workingQuadToNatural(workQ, e);
      for (let i = 0; i < 4; i += 1) {
        const dx = Math.abs(natQ[i].x - corners[i].x);
        const dy = Math.abs(natQ[i].y - corners[i].y);
        maxRoundTripErr = Math.max(maxRoundTripErr, dx, dy);
      }
    }

    return {
      id,
      natural: `${e.width}x${e.height}`,
      working: `${e.workingWidth}x${e.workingHeight}`,
      scale: `${e.scaleX}x${e.scaleY}`,
      edgesMatch,
      magMatch,
      binsMatch,
      countsMatch,
      strong: e.strongCount,
      rescued: e.retainedWeakCount,
      maxRoundTripPx: Number(maxRoundTripErr.toExponential(2)),
    };
  };

  const trackS = harness.buildSyntheticE1BenchmarkSet();
  const synIds = ['SYN-E1-001', 'SYN-E1-006', 'SYN-E1-009', 'SYN-E1-014', 'SYN-E1-NEG-003'];
  const synRows = synIds.map((id) => {
    const item = trackS.find((x) => x.annotation.id === id);
    const corners = item.annotation.corners ? item.annotation.corners.map((c) => c.point) : null;
    return checkFrame(id, item.frame, corners);
  });
  console.log('=== TRACK S — BASELINE REPRODUCIBILITY ===');
  console.table(synRows);

  const jsonPath = path.join(PILOT_DIR, PILOT_JSON_NAME);
  if (fs.existsSync(jsonPath)) {
    const parsed = schema.parseCaptureDocumentJson(fs.readFileSync(jsonPath, 'utf8'));
    const realRows = parsed.value.entries.map((entry) => {
      const bytes = fs.readFileSync(path.join(PILOT_DIR, entry.metadata.imageFilename));
      const sha = crypto.createHash('sha256').update(bytes).digest('hex');
      if (sha !== entry.metadata.imageSha256) {
        throw new Error(`SHA-256 mismatch on ${entry.metadata.imageFilename}`);
      }
      const frame = decodeRgbaPng(bytes, entry.record.id);
      const corners = entry.record.corners.map((c) => c.point);
      return checkFrame(entry.record.id, frame, corners);
    });
    console.log('=== TRACK R — BASELINE REPRODUCIBILITY (read-only, SHA-256 verified) ===');
    console.table(realRows);
  }
} finally {
  await server.close();
}
