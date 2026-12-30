import './styles.css';
import {
  FaceAnnotationStore,
  computeContainedRect,
  mapClientPointToImagePoint,
  scaleQuad,
  validateFaceQuad,
  type CubeFaceId,
  type ImageSize,
  type Rect,
} from './app/annotation-state';
import { startCameraSession, describeCameraError, type CameraSession } from './app/camera-session';
import {
  LiveDetectionController,
  computeVideoDisplayRect,
  mapFrameQuadToOverlayQuad,
} from './app/live-detection';
import type { DetectionResult } from './core/types';
import { decodeCapturedImage, sampleStickerColors, type StickerSamplingResult } from './vision/capture';
import { createCubeFaceDetector, type ImageFrame } from './vision/detection';

type Face = CubeFaceId;
const faces: ReadonlyArray<{ id: Face; label: string; short: string; hint: string }> = [
  { id: 'front', label: 'Front', short: 'F', hint: 'Hold the Front face straight toward the camera with its top edge up.' },
  { id: 'right', label: 'Right', short: 'R', hint: 'From Front, rotate the cube 90° left to show Right (keep top edge up).' },
  { id: 'back', label: 'Back', short: 'B', hint: 'From Front, rotate the cube 180° left/right to show Back (keep top edge up).' },
  { id: 'left', label: 'Left', short: 'L', hint: 'From Front, rotate the cube 90° right to show Left (keep top edge up).' },
  { id: 'up', label: 'Up', short: 'U', hint: 'From Front, tilt the cube forward 90° so Up faces you (Back edge at top).' },
  { id: 'down', label: 'Down', short: 'D', hint: 'From Front, tilt the cube backward 90° so Down faces you (Front edge at top).' },
];
const faceOrder: readonly Face[] = faces.map((face) => face.id);

const rootElement = document.querySelector<HTMLElement>('#app');
if (!rootElement) throw new Error('Could not find #app mount element.');
const root: HTMLElement = rootElement;
const MAX_SUGGESTION_AGE_MS = 1000;
let camera: CameraSession | null = null;
let latestLiveDetection: {
  result: DetectionResult;
  frameSize: ImageSize;
  videoSize: ImageSize;
  receivedAtMs: number;
} | null = null;
const faceDetector = createCubeFaceDetector();
const captureBufferCanvas = document.createElement('canvas');
const captureBufferContext = captureBufferCanvas.getContext('2d', { willReadFrequently: true });
const annotationStore = new FaceAnnotationStore();
let activeFace: Face = 'front';
let annotationRenderVersion = 0;
let activeAnnotationImage: { face: Face; source: string; image: HTMLImageElement; rect: Rect } | null = null;

root.innerHTML = `
<div class="product-shell">
  <header class="product-header">
    <a class="product-brand" href="#"><span class="brand-symbol">C</span> CubeGuide</a>
    <div class="header-right"><span class="header-pulse"></span> 3×3 CUBE TUTOR <span class="early-tag">PREVIEW</span></div>
  </header>
  <main class="product-main">
    <section class="welcome-row">
      <div><p class="product-eyebrow">YOUR CUBE. YOUR CAMERA. YOUR GUIDE.</p><h1>Let’s get your cube<br><em>into focus.</em></h1><p class="welcome-copy">Capture all six sides of your cube. CubeGuide will use those views as the starting point for your guided solve.</p></div>
      <div class="progress-panel"><div class="progress-heading"><span>SCAN PROGRESS</span><strong id="progress-count">0 / 6</strong></div><div class="progress-rail"><div id="progress-fill"></div></div><p id="progress-caption">Six faces to go</p><p id="sampled-caption" class="progress-sub">Sampled: 0 / 6</p></div>
    </section>
    <section class="scan-layout">
      <div class="camera-panel">
        <div class="panel-heading"><div><span class="step-index">01</span><h2>Camera view</h2></div><span id="camera-status" class="camera-state">CAMERA OFF</span></div>
        <div class="camera-viewport">
          <video id="camera-video" autoplay muted playsinline aria-label="Live camera preview"></video>
          <canvas id="detection-overlay" class="detection-overlay" aria-hidden="true"></canvas>
          <div class="camera-empty" id="camera-empty"><span class="camera-icon">◎</span><strong>Your camera view will appear here</strong><small>Place your cube on a plain, well-lit surface.</small></div>
          <div class="face-guide" aria-hidden="true"><i></i><i></i><i></i><i></i></div>
          <span class="guide-caption" id="guide-caption">FIT ONE FULL FACE INSIDE THE FRAME</span>
        </div>
        <div class="detection-bar" id="detection-bar" data-state="idle">
          <span class="detection-pill" id="detection-badge">DETECTION IDLE</span>
          <span class="detection-message" id="detection-message" aria-live="polite">Start the camera to check for a cube face. Manual capture is always available.</span>
        </div>
        <div class="camera-controls"><button id="camera-toggle" class="action-primary" type="button">Start camera</button><button id="capture-button" class="action-secondary" type="button" disabled>Capture <span id="capture-face">Front</span></button></div>
        <p class="privacy-hint">◇ Captures stay in this browser session. Nothing is uploaded.</p><p class="camera-error" id="camera-error" role="alert" hidden></p>
      </div>
      <aside class="faces-panel">
        <div class="panel-heading"><div><span class="step-index">02</span><h2>Scan each side</h2></div></div>
        <p class="faces-intro">Select the face you’re showing, then capture it. Keep all nine stickers visible and avoid glare.</p>
        <div id="face-list" class="face-list"></div>
        <div class="selected-face"><span>CURRENT FACE</span><strong id="selected-face-name">Front face</strong><p id="selected-face-hint">Keep this face toward the camera.</p></div>
        <div class="scan-tip"><span>✳</span><p><strong>Quick tip</strong><br>Use even lighting and keep the camera roughly level with the face.</p></div>
      </aside>
    </section>
    <section class="scan-footer"><div class="capture-summary"><span class="summary-symbol">▦</span><div><strong id="summary-title">No faces captured yet</strong><p id="summary-copy">Your captured sides will appear here.</p></div></div><button id="reset-button" class="reset-button" type="button" disabled>Reset scan</button></section>
    <section class="annotation-panel" id="annotation-panel" hidden>
      <div class="annotation-heading"><div><span class="step-index">03</span><h2>Mark the four corners</h2></div><span id="annotation-face-label"></span></div>
      <p class="annotation-help">Select a captured face, then click its corners in this order: top-left, top-right, bottom-right, bottom-left. Keep the points on the outer edge of the nine-sticker face.</p>
      <canvas id="annotation-canvas" width="900" height="600" aria-label="Captured cube face. Click four corners in clockwise order."></canvas>
      <div class="annotation-actions"><span id="annotation-progress">0 of 4 corners marked</span><button id="undo-corner" class="reset-button" type="button" disabled>Undo point</button><button id="clear-corners" class="reset-button" type="button" disabled>Clear points</button><button id="sample-face" class="action-primary" type="button" disabled>Sample 9 stickers</button></div>
      <p id="sampling-status" class="sampling-status" aria-live="polite">Choose a captured face to begin.</p>
      <div id="sticker-results" class="sticker-results" aria-label="Sticker colour measurements"></div>
    </section>
    <section class="net-panel" id="net-panel" aria-label="Six-face review net">
      <div class="net-heading">
        <div><span class="step-index">04</span><h2>Six-face review net</h2></div>
        <span id="net-progress" class="net-progress">0 / 6 sampled</span>
      </div>
      <p id="net-status" class="net-status">Sample all six faces to complete the snapshot (0 / 6 sampled). Raw uncalibrated RGB swatches — colour classification is not enabled yet.</p>
      <div id="cube-net" class="cube-net"></div>
    </section>
    <footer class="product-footer"><span>CubeGuide · Guided scan prototype</span><span>Automatic colour recognition is not enabled yet.</span></footer>
  </main>
</div>`;

const video = root.querySelector<HTMLVideoElement>('#camera-video')!;
const detectionOverlay = root.querySelector<HTMLCanvasElement>('#detection-overlay')!;
const detectionOverlayContext = detectionOverlay.getContext('2d');
const detectionBar = root.querySelector<HTMLElement>('#detection-bar')!;
const detectionBadge = root.querySelector<HTMLElement>('#detection-badge')!;
const detectionMessage = root.querySelector<HTMLElement>('#detection-message')!;
const cameraToggle = root.querySelector<HTMLButtonElement>('#camera-toggle')!;
const captureButton = root.querySelector<HTMLButtonElement>('#capture-button')!;
const cameraStatus = root.querySelector<HTMLElement>('#camera-status')!;
const cameraEmpty = root.querySelector<HTMLElement>('#camera-empty')!;
const cameraError = root.querySelector<HTMLElement>('#camera-error')!;
const faceList = root.querySelector<HTMLElement>('#face-list')!;
const selectedName = root.querySelector<HTMLElement>('#selected-face-name')!;
const selectedHint = root.querySelector<HTMLElement>('#selected-face-hint')!;
const progressCount = root.querySelector<HTMLElement>('#progress-count')!;
const progressFill = root.querySelector<HTMLElement>('#progress-fill')!;
const progressCaption = root.querySelector<HTMLElement>('#progress-caption')!;
const sampledCaption = root.querySelector<HTMLElement>('#sampled-caption')!;
const summaryTitle = root.querySelector<HTMLElement>('#summary-title')!;
const summaryCopy = root.querySelector<HTMLElement>('#summary-copy')!;
const resetButton = root.querySelector<HTMLButtonElement>('#reset-button')!;
const netProgress = root.querySelector<HTMLElement>('#net-progress')!;
const netStatus = root.querySelector<HTMLElement>('#net-status')!;
const cubeNet = root.querySelector<HTMLElement>('#cube-net')!;
const annotationPanel = root.querySelector<HTMLElement>('#annotation-panel')!;
const annotationCanvas = root.querySelector<HTMLCanvasElement>('#annotation-canvas')!;
const annotationContext = annotationCanvas.getContext('2d')!;
const annotationFaceLabel = root.querySelector<HTMLElement>('#annotation-face-label')!;
const annotationProgress = root.querySelector<HTMLElement>('#annotation-progress')!;
const undoCornerButton = root.querySelector<HTMLButtonElement>('#undo-corner')!;
const clearCornersButton = root.querySelector<HTMLButtonElement>('#clear-corners')!;
const sampleFaceButton = root.querySelector<HTMLButtonElement>('#sample-face')!;
const samplingStatus = root.querySelector<HTMLElement>('#sampling-status')!;
const stickerResults = root.querySelector<HTMLElement>('#sticker-results')!;

function renderFaces(): void {
  faceList.replaceChildren();
  for (const face of faces) {
    const readiness = annotationStore.getReadiness(face.id);
    const button = document.createElement('button');
    button.type = 'button';
    button.className = `face-choice${activeFace === face.id ? ' active' : ''}${readiness === 'sampled' ? ' sampled' : readiness === 'captured' ? ' captured' : ''}`;
    button.setAttribute('aria-pressed', String(activeFace === face.id));
    const marker = document.createElement('span');
    marker.className = 'face-choice-marker';
    marker.textContent = readiness === 'sampled' ? '✓' : readiness === 'captured' ? '•' : face.short;
    const copy = document.createElement('span');
    copy.className = 'face-choice-copy';
    const title = document.createElement('strong');
    title.textContent = face.label;
    const state = document.createElement('small');
    state.textContent =
      readiness === 'sampled'
        ? 'Sampled'
        : readiness === 'captured'
          ? 'Needs corners'
          : activeFace === face.id
            ? 'Ready to capture'
            : 'Not captured';
    copy.append(title, state);
    const action = document.createElement('span');
    action.className = 'face-choice-action';
    action.textContent =
      readiness === 'sampled' ? 'Review' : readiness === 'captured' ? 'Annotate' : 'Select';
    button.append(marker, copy, action);
    button.addEventListener('click', () => {
      activeFace = face.id;
      renderFaces();
      updateSelectedFace();
      openAnnotation(face.id);
      renderCubeNet();
    });
    faceList.append(button);
  }
}
function renderCubeNet(): void {
  const snapshot = annotationStore.buildSixFaceScanSnapshot();
  netProgress.textContent = `${snapshot.sampledCount} / 6 sampled`;
  netStatus.textContent = snapshot.complete
    ? 'All six faces sampled (54 raw RGB measurements ready for colour calibration). Raw uncalibrated RGB swatches — colour classification is not enabled yet.'
    : `Sample all six faces to complete the snapshot (${snapshot.sampledCount} / 6 sampled). Raw uncalibrated RGB swatches — colour classification is not enabled yet.`;

  cubeNet.replaceChildren();
  const netOrder: readonly Face[] = ['up', 'left', 'front', 'right', 'back', 'down'];
  for (const faceId of netOrder) {
    const meta = faces.find((item) => item.id === faceId)!;
    const record = annotationStore.get(faceId);
    const readiness = annotationStore.getReadiness(faceId);
    const tile = document.createElement('button');
    tile.type = 'button';
    tile.className = `net-face net-face-${faceId} is-${readiness}${activeFace === faceId ? ' is-active' : ''}`;
    tile.setAttribute(
      'aria-label',
      `${meta.label} face — ${readiness === 'sampled' ? 'sampled' : readiness === 'captured' ? 'needs corners' : 'not captured'}`,
    );
    const header = document.createElement('div');
    header.className = 'net-face-header';
    const label = document.createElement('strong');
    label.textContent = `${meta.short} · ${meta.label}`;
    const state = document.createElement('span');
    state.textContent =
      readiness === 'sampled' ? 'Sampled' : readiness === 'captured' ? 'Corners' : 'Empty';
    header.append(label, state);

    const grid = document.createElement('div');
    grid.className = 'net-mini-grid';
    const samples =
      readiness === 'sampled' && record?.samplingResult?.status === 'sampled'
        ? record.samplingResult.samples
        : null;
    for (let i = 0; i < 9; i += 1) {
      const cell = document.createElement('span');
      cell.className = 'net-mini-cell';
      const sample = samples?.[i];
      if (sample) {
        const r = Math.round(sample.rgb.r);
        const g = Math.round(sample.rgb.g);
        const b = Math.round(sample.rgb.b);
        cell.style.backgroundColor = `rgb(${r}, ${g}, ${b})`;
        cell.title = `${meta.label} #${i + 1}: RGB(${r}, ${g}, ${b})`;
      }
      grid.append(cell);
    }

    tile.append(header, grid);
    tile.addEventListener('click', () => {
      activeFace = faceId;
      renderFaces();
      updateSelectedFace();
      openAnnotation(faceId);
      renderCubeNet();
    });
    cubeNet.append(tile);
  }
}
function updateSelectedFace(): void {
  const face = faces.find((item) => item.id === activeFace)!;
  selectedName.textContent = `${face.label} face`;
  selectedHint.textContent = face.hint;
  root.querySelector('#capture-face')!.textContent = face.label;
  root.querySelector('#guide-caption')!.textContent = `FIT THE ${face.label.toUpperCase()} FACE INSIDE THE FRAME`;
}
function updateProgress(): void {
  const count = annotationStore.capturedCount;
  const sampled = annotationStore.sampledCount;
  progressCount.textContent = `${count} / 6`;
  progressFill.style.width = `${count / 6 * 100}%`;
  progressCaption.textContent = count === 6 ? 'All six sides captured' : `${6 - count} ${count === 5 ? 'face' : 'faces'} remaining`;
  sampledCaption.textContent = `Sampled: ${sampled} / 6`;
  summaryTitle.textContent = count ? `${count} of 6 faces captured · ${sampled} sampled` : 'No faces captured yet';
  summaryCopy.textContent =
    sampled === 6
      ? 'All six views are sampled and ready for colour calibration.'
      : count === 6
        ? 'All six views captured. Mark and sample each face boundary below.'
        : count
          ? 'Captured frames are held in memory for this session only.'
          : 'Your captured sides will appear here.';
  resetButton.disabled = count === 0;
  renderFaces();
  renderCubeNet();
}
function clearDetectionOverlay(): void {
  if (!detectionOverlayContext) return;
  detectionOverlayContext.clearRect(0, 0, detectionOverlay.width, detectionOverlay.height);
}

function setDetectionIdle(): void {
  clearDetectionOverlay();
  detectionBar.dataset.state = 'idle';
  detectionBadge.textContent = 'DETECTION IDLE';
  detectionMessage.textContent =
    'Start the camera to check for a cube face. Manual capture is always available.';
}

function renderDetectionOverlay(
  result: DetectionResult,
  frameSize: { width: number; height: number } | null,
): void {
  if (!detectionOverlayContext) return;
  const bounds = video.getBoundingClientRect();
  const cssW = Math.round(bounds.width);
  const cssH = Math.round(bounds.height);
  if (cssW <= 0 || cssH <= 0) {
    clearDetectionOverlay();
    return;
  }

  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);
  if (detectionOverlay.width !== targetW || detectionOverlay.height !== targetH) {
    detectionOverlay.width = targetW;
    detectionOverlay.height = targetH;
  }

  detectionOverlayContext.setTransform(dpr, 0, 0, dpr, 0, 0);
  detectionOverlayContext.clearRect(0, 0, cssW, cssH);

  if (
    !result.quad ||
    !frameSize ||
    (result.status !== 'detected' && result.status !== 'low_confidence')
  ) {
    return;
  }

  const displayRect = computeVideoDisplayRect(
    { width: cssW, height: cssH },
    { width: video.videoWidth || frameSize.width, height: video.videoHeight || frameSize.height },
  );
  if (!displayRect) return;

  const overlayQuad = mapFrameQuadToOverlayQuad(result.quad, frameSize, displayRect);
  if (!overlayQuad) return;

  const isDetected = result.status === 'detected';
  const stroke = isDetected ? '#b7e37b' : '#f5c451';
  const fill = isDetected ? 'rgba(183, 227, 123, 0.14)' : 'rgba(245, 196, 81, 0.12)';

  detectionOverlayContext.save();
  detectionOverlayContext.beginPath();
  detectionOverlayContext.moveTo(overlayQuad[0].x, overlayQuad[0].y);
  detectionOverlayContext.lineTo(overlayQuad[1].x, overlayQuad[1].y);
  detectionOverlayContext.lineTo(overlayQuad[2].x, overlayQuad[2].y);
  detectionOverlayContext.lineTo(overlayQuad[3].x, overlayQuad[3].y);
  detectionOverlayContext.closePath();
  detectionOverlayContext.fillStyle = fill;
  detectionOverlayContext.fill();
  detectionOverlayContext.lineWidth = 2.5;
  detectionOverlayContext.strokeStyle = stroke;
  if (!isDetected) detectionOverlayContext.setLineDash([7, 5]);
  detectionOverlayContext.stroke();
  detectionOverlayContext.setLineDash([]);

  for (const pt of overlayQuad) {
    detectionOverlayContext.beginPath();
    detectionOverlayContext.arc(pt.x, pt.y, 4.5, 0, Math.PI * 2);
    detectionOverlayContext.fillStyle = stroke;
    detectionOverlayContext.fill();
  }
  detectionOverlayContext.restore();
}

function updateDetectionUi(
  result: DetectionResult,
  frameSize: { width: number; height: number } | null,
): void {
  renderDetectionOverlay(result, frameSize);
  detectionBar.dataset.state = result.status;
  if (result.status === 'detected') {
    detectionBadge.textContent = 'FACE DETECTED';
    detectionMessage.textContent = `Heuristic score ${Math.round(result.confidence * 100)}% — capture manually when aligned.`;
  } else if (result.status === 'low_confidence') {
    detectionBadge.textContent = 'LOW CONFIDENCE';
    detectionMessage.textContent =
      result.message ?? 'Candidate is ambiguous or weak — hold steady or capture manually.';
  } else if (result.status === 'error') {
    detectionBadge.textContent = 'DETECTION ERROR';
    detectionMessage.textContent =
      result.message ?? 'Live detection hit an error. Manual capture is still available.';
  } else {
    detectionBadge.textContent = 'SEARCHING';
    detectionMessage.textContent =
      'No cube face detected yet. Align one full face or capture manually.';
  }
}

function readLiveVideoFrame(timestampMs: number): ImageFrame | null {
  if (!camera || !captureBufferContext || video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
    return null;
  }
  const scale = Math.min(1, 480 / video.videoWidth, 270 / video.videoHeight);
  const targetW = Math.max(1, Math.round(video.videoWidth * scale));
  const targetH = Math.max(1, Math.round(video.videoHeight * scale));
  if (captureBufferCanvas.width !== targetW || captureBufferCanvas.height !== targetH) {
    captureBufferCanvas.width = targetW;
    captureBufferCanvas.height = targetH;
  }
  captureBufferContext.drawImage(video, 0, 0, targetW, targetH);
  const imageData = captureBufferContext.getImageData(0, 0, targetW, targetH);
  return {
    width: imageData.width,
    height: imageData.height,
    data: imageData.data,
    timestampMs,
    sourceId: 'live-camera',
  };
}

const liveDetection = new LiveDetectionController({
  minIntervalMs: 160,
  readFrame: readLiveVideoFrame,
  detect: (frame) => faceDetector.detect(frame),
  onResult: (result, frameSize) => {
    if (!camera) return;
    if (result.status === 'detected' && result.quad && frameSize && video.videoWidth > 0 && video.videoHeight > 0) {
      latestLiveDetection = {
        result,
        frameSize,
        videoSize: { width: video.videoWidth, height: video.videoHeight },
        receivedAtMs: performance.now(),
      };
    } else {
      latestLiveDetection = null;
    }
    updateDetectionUi(result, frameSize);
  },
});

async function toggleCamera(): Promise<void> {
  cameraError.hidden = true;
  if (camera) {
    liveDetection.stop();
    latestLiveDetection = null;
    camera.stop(); camera = null;
    setDetectionIdle();
    cameraToggle.textContent = 'Start camera';
    captureButton.disabled = true;
    cameraStatus.textContent = 'CAMERA OFF';
    cameraStatus.classList.remove('online');
    cameraEmpty.hidden = false;
    return;
  }
  cameraToggle.disabled = true; cameraToggle.textContent = 'Starting…';
  try {
    camera = await startCameraSession({ video });
    latestLiveDetection = null;
    cameraEmpty.hidden = true;
    cameraToggle.textContent = 'Stop camera'; cameraToggle.disabled = false;
    captureButton.disabled = false;
    cameraStatus.textContent = 'CAMERA LIVE'; cameraStatus.classList.add('online');
    detectionBar.dataset.state = 'not_detected';
    detectionBadge.textContent = 'SEARCHING';
    detectionMessage.textContent =
      'Checking live preview locally for a 3×3 cube face…';
    liveDetection.start();
  } catch (error) {
    liveDetection.stop();
    latestLiveDetection = null;
    setDetectionIdle();
    cameraError.textContent = describeCameraError(error); cameraError.hidden = false;
    cameraToggle.textContent = 'Try camera again'; cameraToggle.disabled = false;
  }
}
function captureFace(): void {
  if (!camera || !video.videoWidth || !video.videoHeight) return;
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth; canvas.height = video.videoHeight;
  const context = canvas.getContext('2d');
  if (!context) { cameraError.textContent = 'Could not capture this frame. Please try again.'; cameraError.hidden = false; return; }
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  const capturedFace = activeFace;
  const freshDetection =
    latestLiveDetection !== null &&
    latestLiveDetection.result.status === 'detected' &&
    latestLiveDetection.result.quad !== null &&
    performance.now() - latestLiveDetection.receivedAtMs <= MAX_SUGGESTION_AGE_MS &&
    latestLiveDetection.videoSize.width === canvas.width &&
    latestLiveDetection.videoSize.height === canvas.height
      ? latestLiveDetection
      : null;
  const suggestedQuad = freshDetection
    ? scaleQuad(
        freshDetection.result.quad!,
        freshDetection.frameSize,
        { width: canvas.width, height: canvas.height },
      )
    : null;
  annotationStore.setCapture(
    capturedFace,
    canvas.toDataURL('image/jpeg', 0.88),
    suggestedQuad,
    { width: canvas.width, height: canvas.height },
  );
  activeAnnotationImage = null;
  updateProgress();
  const next = annotationStore.getFirstUncaptured(faceOrder);
  if (next) { activeFace = next; updateSelectedFace(); renderFaces(); renderCubeNet(); }
  else { summaryCopy.textContent = 'All six views captured. Mark each face boundary to measure its nine sticker colours.'; }
  openAnnotation(activeFace);
}
function resetScan(): void {
  annotationStore.resetAll();
  annotationRenderVersion += 1;
  activeAnnotationImage = null;
  annotationContext.clearRect(0, 0, annotationCanvas.width, annotationCanvas.height);
  annotationPanel.hidden = true;
  annotationFaceLabel.textContent = '';
  annotationProgress.textContent = '0 of 4 corners marked';
  undoCornerButton.disabled = true;
  clearCornersButton.disabled = true;
  sampleFaceButton.disabled = true;
  samplingStatus.textContent = 'Choose a captured face to begin.';
  stickerResults.replaceChildren();
  activeFace = 'front';
  updateSelectedFace();
  updateProgress();
}

function renderStickerResults(result: StickerSamplingResult | null): void {
  stickerResults.replaceChildren();
  if (!result || result.status !== 'sampled') return;
  for (const sample of result.samples) {
    const tile = document.createElement('div');
    tile.className = 'sticker-result';
    const swatch = document.createElement('span');
    swatch.className = 'sticker-swatch';
    const r = Math.round(sample.rgb.r);
    const g = Math.round(sample.rgb.g);
    const b = Math.round(sample.rgb.b);
    swatch.style.backgroundColor = `rgb(${r}, ${g}, ${b})`;
    const label = document.createElement('small');
    label.textContent = `${sample.stickerIndex + 1}: ${r}, ${g}, ${b}`;
    tile.append(swatch, label);
    stickerResults.append(tile);
  }
}

function syncAnnotationControls(face: Face): void {
  const record = annotationStore.get(face);
  if (!record) {
    annotationPanel.hidden = true;
    annotationFaceLabel.textContent = '';
    annotationProgress.textContent = '0 of 4 corners marked';
    undoCornerButton.disabled = true;
    clearCornersButton.disabled = true;
    sampleFaceButton.disabled = true;
    samplingStatus.textContent = 'Choose a captured face to begin.';
    renderStickerResults(null);
    return;
  }

  annotationPanel.hidden = false;
  annotationFaceLabel.textContent = `${faces.find((item) => item.id === face)!.label} face`;
  annotationProgress.textContent = `${record.points.length} of 4 corners marked`;
  undoCornerButton.disabled = record.points.length === 0;
  clearCornersButton.disabled = record.points.length === 0;
  sampleFaceButton.disabled = record.points.length !== 4;
  samplingStatus.textContent = record.statusMessage;
  renderStickerResults(record.samplingResult);
}

function drawAnnotationFrame(
  image: HTMLImageElement,
  rect: Rect,
  points: ReadonlyArray<{ x: number; y: number }>,
): void {
  const ctx = annotationContext;
  ctx.clearRect(0, 0, annotationCanvas.width, annotationCanvas.height);
  ctx.fillStyle = '#172019';
  ctx.fillRect(0, 0, annotationCanvas.width, annotationCanvas.height);
  ctx.drawImage(image, rect.x, rect.y, rect.width, rect.height);
  if (points.length === 0) return;

  const scaleX = rect.width / image.naturalWidth;
  const scaleY = rect.height / image.naturalHeight;
  ctx.strokeStyle = '#d9e7a7';
  ctx.lineWidth = 4;
  ctx.fillStyle = '#d9e7a7';
  ctx.beginPath();
  points.forEach((point, index) => {
    const px = rect.x + point.x * scaleX;
    const py = rect.y + point.y * scaleY;
    if (index === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  if (points.length === 4) ctx.closePath();
  ctx.stroke();

  points.forEach((point, index) => {
    const px = rect.x + point.x * scaleX;
    const py = rect.y + point.y * scaleY;
    ctx.beginPath();
    ctx.arc(px, py, 13, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#203027';
    ctx.font = 'bold 15px system-ui';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(String(index + 1), px, py);
    ctx.fillStyle = '#d9e7a7';
  });
}

function openAnnotation(face: Face): void {
  const record = annotationStore.get(face);
  annotationRenderVersion += 1;
  syncAnnotationControls(face);
  if (!record) {
    activeAnnotationImage = null;
    annotationContext.clearRect(0, 0, annotationCanvas.width, annotationCanvas.height);
    return;
  }

  if (
    activeAnnotationImage &&
    activeAnnotationImage.face === face &&
    activeAnnotationImage.source === record.source
  ) {
    drawAnnotationFrame(activeAnnotationImage.image, activeAnnotationImage.rect, record.points);
    return;
  }

  activeAnnotationImage = null;
  annotationContext.clearRect(0, 0, annotationCanvas.width, annotationCanvas.height);
  annotationContext.fillStyle = '#172019';
  annotationContext.fillRect(0, 0, annotationCanvas.width, annotationCanvas.height);

  const renderVersion = annotationRenderVersion;
  const targetFace = face;
  const targetSource = record.source;
  const image = new Image();
  image.onload = () => {
    if (renderVersion !== annotationRenderVersion) return;
    if (activeFace !== targetFace) return;
    const current = annotationStore.get(targetFace);
    if (!current || current.source !== targetSource) return;

    const rect = computeContainedRect(
      annotationCanvas.width,
      annotationCanvas.height,
      image.naturalWidth,
      image.naturalHeight,
    );
    if (!rect) return;

    activeAnnotationImage = { face: targetFace, source: targetSource, image, rect };
    drawAnnotationFrame(image, rect, current.points);
  };
  image.onerror = () => {
    if (renderVersion !== annotationRenderVersion) return;
    if (activeFace !== targetFace) return;
    const current = annotationStore.get(targetFace);
    if (!current || current.source !== targetSource) return;
    activeAnnotationImage = null;
    samplingStatus.textContent = 'Could not display the captured face image. Retake this face and try again.';
  };
  image.src = targetSource;
}

annotationCanvas.addEventListener('click', (event) => {
  const loaded = activeAnnotationImage;
  if (!loaded || loaded.face !== activeFace) return;
  const current = annotationStore.get(activeFace);
  if (!current || current.source !== loaded.source || current.points.length >= 4) return;

  const bounds = annotationCanvas.getBoundingClientRect();
  const mapped = mapClientPointToImagePoint({
    clientX: event.clientX,
    clientY: event.clientY,
    canvasBounds: { left: bounds.left, top: bounds.top, width: bounds.width, height: bounds.height },
    canvasBitmapSize: { width: annotationCanvas.width, height: annotationCanvas.height },
    imageRect: loaded.rect,
    imageSize: { width: loaded.image.naturalWidth, height: loaded.image.naturalHeight },
  });
  if (!mapped) return;

  const updated = annotationStore.addPoint(activeFace, loaded.source, mapped);
  if (!updated) return;
  syncAnnotationControls(activeFace);
  drawAnnotationFrame(loaded.image, loaded.rect, updated.points);
});

undoCornerButton.addEventListener('click', () => {
  const updated = annotationStore.undoPoint(activeFace);
  if (!updated) return;
  syncAnnotationControls(activeFace);
  updateProgress();
  if (
    activeAnnotationImage &&
    activeAnnotationImage.face === activeFace &&
    activeAnnotationImage.source === updated.source
  ) {
    drawAnnotationFrame(activeAnnotationImage.image, activeAnnotationImage.rect, updated.points);
  }
});

clearCornersButton.addEventListener('click', () => {
  const updated = annotationStore.clearPoints(activeFace);
  if (!updated) return;
  syncAnnotationControls(activeFace);
  updateProgress();
  if (
    activeAnnotationImage &&
    activeAnnotationImage.face === activeFace &&
    activeAnnotationImage.source === updated.source
  ) {
    drawAnnotationFrame(activeAnnotationImage.image, activeAnnotationImage.rect, updated.points);
  }
});

sampleFaceButton.addEventListener('click', () => {
  void (async () => {
    const currentFace = activeFace;
    const record = annotationStore.get(currentFace);
    if (!record) return;

    const validation = validateFaceQuad(record.points);
    if (!validation.valid) {
      annotationStore.setValidationFailure(currentFace, validation.message);
      if (activeFace === currentFace) syncAnnotationControls(currentFace);
      updateProgress();
      return;
    }

    const ticket = annotationStore.beginSampling(currentFace, validation.quad);
    if (!ticket) return;
    syncAnnotationControls(currentFace);
    updateProgress();

    try {
      const frame = await decodeCapturedImage(ticket.source, performance.now());
      const result = sampleStickerColors(frame, ticket.quad, frame.timestampMs);
      const committed = annotationStore.commitSamplingResult(ticket, result);
      if (committed && activeFace === ticket.face && annotationStore.get(ticket.face)?.source === ticket.source) {
        syncAnnotationControls(ticket.face);
      }
      if (committed) updateProgress();
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Sticker sampling failed.';
      const committed = annotationStore.commitSamplingError(ticket, message);
      if (committed && activeFace === ticket.face && annotationStore.get(ticket.face)?.source === ticket.source) {
        syncAnnotationControls(ticket.face);
      }
      if (committed) updateProgress();
    }
  })();
});

cameraToggle.addEventListener('click', () => void toggleCamera());
captureButton.addEventListener('click', captureFace);
resetButton.addEventListener('click', resetScan);
window.addEventListener('pagehide', () => {
  liveDetection.stop();
  latestLiveDetection = null;
  camera?.stop();
  camera = null;
  setDetectionIdle();
});
window.addEventListener('resize', () => {
  if (!camera) clearDetectionOverlay();
});
renderFaces(); updateSelectedFace(); updateProgress();
