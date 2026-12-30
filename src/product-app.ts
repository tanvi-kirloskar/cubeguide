import './styles.css';
import { startCameraSession, describeCameraError, type CameraSession } from './app/camera-session';
import type { Quad } from './core/types';
import { decodeCapturedImage, sampleStickerColors, type StickerSamplingResult } from './vision/capture';

type Face = 'front' | 'right' | 'back' | 'left' | 'up' | 'down';
const faces: ReadonlyArray<{ id: Face; label: string; hint: string }> = [
  { id: 'front', label: 'Front', hint: 'Keep this face toward the camera.' },
  { id: 'right', label: 'Right', hint: 'Rotate the whole cube to show its right face.' },
  { id: 'back', label: 'Back', hint: 'Turn the cube around to show the opposite face.' },
  { id: 'left', label: 'Left', hint: 'Rotate the cube to show its left face.' },
  { id: 'up', label: 'Up', hint: 'Tilt the cube so its top face is visible.' },
  { id: 'down', label: 'Down', hint: 'Tilt the cube to show its bottom face.' },
];

const rootElement = document.querySelector<HTMLElement>('#app');
if (!rootElement) throw new Error('Could not find #app mount element.');
const root: HTMLElement = rootElement;
let camera: CameraSession | null = null;
const captures = new Map<Face, string>();
const faceQuads = new Map<Face, Quad>();
const faceSamples = new Map<Face, StickerSamplingResult>();
let annotationPoints: Array<{ x: number; y: number }> = [];
let annotationImageRect: { x: number; y: number; width: number; height: number } | null = null;
let activeFace: Face = 'front';

root.innerHTML = `
<div class="product-shell">
  <header class="product-header">
    <a class="product-brand" href="#"><span class="brand-symbol">C</span> CubeGuide</a>
    <div class="header-right"><span class="header-pulse"></span> 3×3 CUBE TUTOR <span class="early-tag">PREVIEW</span></div>
  </header>
  <main class="product-main">
    <section class="welcome-row">
      <div><p class="product-eyebrow">YOUR CUBE. YOUR CAMERA. YOUR GUIDE.</p><h1>Let’s get your cube<br><em>into focus.</em></h1><p class="welcome-copy">Capture all six sides of your cube. CubeGuide will use those views as the starting point for your guided solve.</p></div>
      <div class="progress-panel"><div class="progress-heading"><span>SCAN PROGRESS</span><strong id="progress-count">0 / 6</strong></div><div class="progress-rail"><div id="progress-fill"></div></div><p id="progress-caption">Six faces to go</p></div>
    </section>
    <section class="scan-layout">
      <div class="camera-panel">
        <div class="panel-heading"><div><span class="step-index">01</span><h2>Camera view</h2></div><span id="camera-status" class="camera-state">CAMERA OFF</span></div>
        <div class="camera-viewport">
          <video id="camera-video" autoplay muted playsinline aria-label="Live camera preview"></video>
          <div class="camera-empty" id="camera-empty"><span class="camera-icon">◎</span><strong>Your camera view will appear here</strong><small>Place your cube on a plain, well-lit surface.</small></div>
          <div class="face-guide" aria-hidden="true"><i></i><i></i><i></i><i></i></div>
          <span class="guide-caption" id="guide-caption">FIT ONE FULL FACE INSIDE THE FRAME</span>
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
    <footer class="product-footer"><span>CubeGuide · Guided scan prototype</span><span>Automatic colour recognition is not enabled yet.</span></footer>
  </main>
</div>`;

const video = root.querySelector<HTMLVideoElement>('#camera-video')!;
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
const summaryTitle = root.querySelector<HTMLElement>('#summary-title')!;
const summaryCopy = root.querySelector<HTMLElement>('#summary-copy')!;
const resetButton = root.querySelector<HTMLButtonElement>('#reset-button')!;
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
    const captured = captures.has(face.id);
    const button = document.createElement('button');
    button.type = 'button';
    button.className = `face-choice${activeFace === face.id ? ' active' : ''}${captured ? ' captured' : ''}`;
    button.setAttribute('aria-pressed', String(activeFace === face.id));
    const marker = document.createElement('span');
    marker.className = 'face-choice-marker';
    marker.textContent = captured ? '✓' : face.label.slice(0, 1);
    const copy = document.createElement('span');
    copy.className = 'face-choice-copy';
    const title = document.createElement('strong');
    title.textContent = face.label;
    const state = document.createElement('small');
    state.textContent = captured ? 'Captured' : activeFace === face.id ? 'Ready to capture' : 'Not captured';
    copy.append(title, state);
    const action = document.createElement('span');
    action.className = 'face-choice-action';
    action.textContent = captured ? 'Retake' : 'Select';
    button.append(marker, copy, action);
    button.addEventListener('click', () => { activeFace = face.id; renderFaces(); updateSelectedFace(); void openAnnotation(face.id); });
    faceList.append(button);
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
  const count = captures.size;
  progressCount.textContent = `${count} / 6`;
  progressFill.style.width = `${count / 6 * 100}%`;
  progressCaption.textContent = count === 6 ? 'All six sides captured' : `${6 - count} ${count === 5 ? 'face' : 'faces'} remaining`;
  summaryTitle.textContent = count ? `${count} of 6 faces captured` : 'No faces captured yet';
  summaryCopy.textContent = count === 6 ? 'All six views are ready for the next processing milestone.' : count ? 'Captured frames are held in memory for this session only.' : 'Your captured sides will appear here.';
  resetButton.disabled = count === 0;
  renderFaces();
}
async function toggleCamera(): Promise<void> {
  cameraError.hidden = true;
  if (camera) {
    camera.stop(); camera = null;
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
    cameraEmpty.hidden = true;
    cameraToggle.textContent = 'Stop camera'; cameraToggle.disabled = false;
    captureButton.disabled = false;
    cameraStatus.textContent = 'CAMERA LIVE'; cameraStatus.classList.add('online');
  } catch (error) {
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
  captures.set(activeFace, canvas.toDataURL('image/jpeg', 0.88));
  faceQuads.delete(activeFace); faceSamples.delete(activeFace);
  annotationPoints = [];
  updateProgress();
  const next = faces.find((face) => !captures.has(face.id));
  if (next) { activeFace = next.id; updateSelectedFace(); renderFaces(); }
  else { summaryCopy.textContent = 'All six views captured. Mark each face boundary to measure its nine sticker colours.'; }
  void openAnnotation(activeFace);
}
function resetScan(): void {
  captures.clear(); faceQuads.clear(); faceSamples.clear(); annotationPoints = [];
  annotationPanel.hidden = true; stickerResults.replaceChildren();
  activeFace = 'front'; updateSelectedFace(); updateProgress();
}


async function openAnnotation(face: Face): Promise<void> {
  const source = captures.get(face);
  if (!source) { annotationPanel.hidden = true; return; }
  annotationPanel.hidden = false;
  annotationFaceLabel.textContent = faces.find((item) => item.id === face)!.label + ' face';
  annotationPoints = faceQuads.has(face) ? [...faceQuads.get(face)!] : [];
  samplingStatus.textContent = faceSamples.has(face) ? 'Measurements are available below. Mark again to replace them.' : 'Mark the four corners in the required order.';
  renderAnnotation(source);
}
function renderAnnotation(source: string): void {
  const image = new Image();
  image.onload = () => {
    const ctx = annotationContext;
    ctx.clearRect(0, 0, annotationCanvas.width, annotationCanvas.height);
    ctx.fillStyle = '#172019'; ctx.fillRect(0, 0, annotationCanvas.width, annotationCanvas.height);
    const scale = Math.min(annotationCanvas.width / image.naturalWidth, annotationCanvas.height / image.naturalHeight);
    const width = image.naturalWidth * scale; const height = image.naturalHeight * scale;
    const x = (annotationCanvas.width - width) / 2; const y = (annotationCanvas.height - height) / 2;
    annotationImageRect = { x, y, width, height };
    ctx.drawImage(image, x, y, width, height);
    if (annotationPoints.length) {
      ctx.strokeStyle = '#d9e7a7'; ctx.lineWidth = 4; ctx.fillStyle = '#d9e7a7';
      ctx.beginPath();
      annotationPoints.forEach((point, index) => {
        const px = x + point.x * scale; const py = y + point.y * scale;
        if (index === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      if (annotationPoints.length === 4) ctx.closePath();
      ctx.stroke();
      annotationPoints.forEach((point, index) => {
        const px = x + point.x * scale; const py = y + point.y * scale;
        ctx.beginPath(); ctx.arc(px, py, 13, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = '#203027'; ctx.font = 'bold 15px system-ui'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.fillText(String(index + 1), px, py); ctx.fillStyle = '#d9e7a7';
      });
    }
    annotationProgress.textContent = annotationPoints.length + ' of 4 corners marked';
    undoCornerButton.disabled = annotationPoints.length === 0;
    clearCornersButton.disabled = annotationPoints.length === 0;
    sampleFaceButton.disabled = annotationPoints.length !== 4;
  };
  image.src = source;
}
annotationCanvas.addEventListener('click', (event) => {
  if (!annotationImageRect || annotationPoints.length >= 4) return;
  const bounds = annotationCanvas.getBoundingClientRect();
  const x = (event.clientX - bounds.left) * annotationCanvas.width / bounds.width;
  const y = (event.clientY - bounds.top) * annotationCanvas.height / bounds.height;
  const rect = annotationImageRect;
  if (x < rect.x || x > rect.x + rect.width || y < rect.y || y > rect.y + rect.height) return;
  const source = captures.get(activeFace); if (!source) return;
  const image = new Image();
  image.onload = () => {
    annotationPoints.push({ x: (x - rect.x) / rect.width * image.naturalWidth, y: (y - rect.y) / rect.height * image.naturalHeight });
    faceQuads.delete(activeFace); faceSamples.delete(activeFace);
    samplingStatus.textContent = 'Corner recorded. Continue clockwise around the face.';
    renderAnnotation(source);
  };
  image.src = source;
});
undoCornerButton.addEventListener('click', () => { annotationPoints.pop(); const source = captures.get(activeFace); if (source) renderAnnotation(source); });
clearCornersButton.addEventListener('click', () => { annotationPoints = []; const source = captures.get(activeFace); if (source) renderAnnotation(source); });
sampleFaceButton.addEventListener('click', async () => {
  if (annotationPoints.length !== 4) return;
  const source = captures.get(activeFace); if (!source) return;
  const quad: Quad = [annotationPoints[0]!, annotationPoints[1]!, annotationPoints[2]!, annotationPoints[3]!];
  try {
    const frame = await decodeCapturedImage(source, performance.now());
    const result = sampleStickerColors(frame, quad, frame.timestampMs);
    if (result.status !== 'sampled') {
      samplingStatus.textContent = result.message ?? 'Could not sample all nine stickers. Adjust the corners and try again.';
      return;
    }
    faceQuads.set(activeFace, quad); faceSamples.set(activeFace, result);
    samplingStatus.textContent = 'Measured 9 sticker regions. These are raw RGB measurements, not colour classifications.';
    stickerResults.replaceChildren();
    result.samples.forEach((sample) => {
      const tile = document.createElement('div'); tile.className = 'sticker-result';
      const swatch = document.createElement('span'); swatch.className = 'sticker-swatch';
      swatch.style.backgroundColor = 'rgb(' + sample.rgb.r + ', ' + sample.rgb.g + ', ' + sample.rgb.b + ')';
      const label = document.createElement('small');
      label.textContent = (sample.stickerIndex + 1) + ': ' + Math.round(sample.rgb.r) + ', ' + Math.round(sample.rgb.g) + ', ' + Math.round(sample.rgb.b);
      tile.append(swatch, label); stickerResults.append(tile);
    });
  } catch (error) {
    samplingStatus.textContent = error instanceof Error ? error.message : 'Sticker sampling failed.';
  }
});

cameraToggle.addEventListener('click', () => void toggleCamera());
captureButton.addEventListener('click', captureFace);
resetButton.addEventListener('click', resetScan);
window.addEventListener('pagehide', () => camera?.stop(), { once: true });
renderFaces(); updateSelectedFace(); updateProgress();
