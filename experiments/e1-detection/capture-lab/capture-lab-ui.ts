import type { Point2D } from '../../../src/core/types';
import {
  isConvexQuad,
  normalizeCornerOrder,
} from '../../../src/vision/geometry';
import {
  DEFAULT_HOMOGRAPHY_QA_THRESHOLD_RATIO,
  extractCompleteQuad,
  runHomographyQA,
  type EvaluationTrack,
  type PointVisibility,
} from '../annotation';
import {
  CameraService,
  checkCameraSupport,
  formatSnapshotFilename,
  type CameraDeviceInfo,
} from './camera-service';
import { renderAnnotationCanvas, renderMagnifierLoupe } from './canvas-renderer';
import { verifyImageChecksum } from './checksum';
import {
  computeImageViewport,
  cssToImage,
  imageToCss,
  type ImageViewport,
} from './coord-transform';
import {
  ImageAssetRegistry,
  loadImageAsset,
  validateUploadBatchCount,
} from './image-loader';
import {
  DEFAULT_CUBE_PROFILE,
  parseCaptureDocumentJson,
  type CaptureAnnotationEntry,
  type CubeSurfaceFinish,
} from './schema';
import {
  addEntry,
  canRedo,
  canUndo,
  createCaptureSession,
  exportCaptureDocument,
  getSelectedEntry,
  importCaptureDocument,
  isSessionDirty,
  markSessionSaved,
  redo,
  removeEntry,
  replaceCorners,
  selectEntry,
  setActiveSlot,
  setActiveVisibility,
  setAnnotatedSlot,
  setCubePresent,
  undo,
  updateEntryMetadata,
  type AnnotationSlot,
  type CaptureSessionState,
} from './state';

/**
 * Desktop-first browser UI controller for CubeGuide Capture Lab (E1.1a Stage 2).
 * Connects Checkpoint A pure state/schema/coord modules with browser camera,
 * local file uploads, HiDPI non-destructive Canvas rendering, and JSON export/import.
 */

export interface CaptureLabHandle {
  readonly isDirty: () => boolean;
  readonly dispose: () => void;
}

type InputMode = 'camera' | 'upload';
type StatusTone = 'info' | 'warning' | 'error' | 'success';

const CORNER_LABELS = ['TL', 'TR', 'BR', 'BL'] as const;
const CONDITION_GROUPS = ['R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7', 'R8'] as const;
const LOUPE_CSS_SIZE = 180;
const DRAG_HIT_RADIUS_CSS = 11;

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className !== undefined) {
    node.className = className;
  }
  if (text !== undefined) {
    node.textContent = text;
  }
  return node;
}

function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  // Allow browser download manager to grab the blob before revoking.
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function formatPointShort(pt: Point2D | null, visibility: PointVisibility): string {
  if (visibility === 'occluded' || pt === null) {
    return 'null (occluded)';
  }
  const suffix = visibility === 'partially_occluded' ? ' (partial)' : '';
  return `(${Math.round(pt.x)}, ${Math.round(pt.y)})${suffix}`;
}

export function mountCaptureLab(container: HTMLElement): CaptureLabHandle {
  const camera = new CameraService();
  const assets = new ImageAssetRegistry();

  let state: CaptureSessionState = createCaptureSession('REC-E1-001-pilot', 'R');
  let mode: InputMode = 'upload';
  let zoom = 1;
  let panX = 0;
  let panY = 0;
  let autoAdvance = true;
  let showHomographyPreview = true;
  let qaThresholdPct = Math.round(DEFAULT_HOMOGRAPHY_QA_THRESHOLD_RATIO * 100);
  let hoverImagePoint: Point2D | null = null;
  let sequenceCounter = 1;
  let devices: readonly CameraDeviceInfo[] = [];
  let selectedDeviceId = '';
  let cameraResolutionText = 'Camera stopped';
  let cameraCapabilitiesText = '';
  let statusBanner: { tone: StatusTone; text: string } = {
    tone: 'info',
    text: 'Ready. Load local PNG/JPEG/WebP images or start live camera. All data stays strictly in your browser.',
  };

  let draggingPoint: { slot: AnnotationSlot; visibility: PointVisibility } | null = null;
  let panningOrigin: { startX: number; startY: number; basePanX: number; basePanY: number } | null =
    null;
  let currentViewport: ImageViewport | null = null;
  let disposed = false;

  // --- Root layout elements ---
  const root = el('section', 'capture-lab');

  // Top bar
  const topBar = el('div', 'cl-topbar');
  const modeGroup = el('div', 'cl-btn-group');
  const btnModeUpload = el('button', 'cl-btn', 'Load Images');
  const btnModeCamera = el('button', 'cl-btn', 'Live Camera');
  btnModeUpload.type = 'button';
  btnModeCamera.type = 'button';
  modeGroup.append(btnModeUpload, btnModeCamera);

  const sessionControls = el('div', 'cl-session-controls');
  const trackLabel = el('label', 'cl-inline-field', 'Track ');
  const trackSelect = el('select', 'cl-select');
  for (const t of ['R', 'P', 'S'] as const) {
    const opt = el('option', undefined, t);
    opt.value = t;
    trackSelect.append(opt);
  }
  trackLabel.append(trackSelect);

  const datasetLabel = el('label', 'cl-inline-field', 'Dataset ');
  const datasetInput = el('input', 'cl-input');
  datasetInput.type = 'text';
  datasetInput.value = state.datasetId;
  datasetInput.size = 18;
  datasetLabel.append(datasetInput);

  const dirtyPill = el('span', 'status-pill cl-dirty-pill', 'Clean');
  sessionControls.append(trackLabel, datasetLabel, dirtyPill);
  topBar.append(modeGroup, sessionControls);

  // Status banner
  const bannerEl = el('div', 'cl-banner');
  bannerEl.setAttribute('role', 'status');
  bannerEl.setAttribute('aria-live', 'polite');

  // Main 2-column grid
  const workspaceGrid = el('div', 'cl-workspace');
  const leftCol = el('div', 'cl-left');
  const rightCol = el('aside', 'cl-right');

  // Camera toolbar
  const cameraBar = el('div', 'cl-toolbar');
  const deviceSelect = el('select', 'cl-select');
  deviceSelect.setAttribute('aria-label', 'Camera device');
  const btnCamStart = el('button', 'cl-btn cl-btn-primary', 'Start Camera');
  const btnCamStop = el('button', 'cl-btn', 'Stop Camera');
  const btnCapturePng = el('button', 'cl-btn cl-btn-accent', 'Capture PNG');
  btnCamStart.type = 'button';
  btnCamStop.type = 'button';
  btnCapturePng.type = 'button';
  const resReadout = el('span', 'cl-mono-muted', cameraResolutionText);
  cameraBar.append(deviceSelect, btnCamStart, btnCamStop, btnCapturePng, resReadout);

  const capsReadout = el('div', 'cl-caps-readout cl-mono-muted');

  // Upload toolbar
  const uploadBar = el('div', 'cl-toolbar');
  const fileInput = el('input', 'cl-file-input');
  fileInput.type = 'file';
  fileInput.accept = 'image/png,image/jpeg,image/webp';
  fileInput.multiple = true;
  fileInput.setAttribute('aria-label', 'Upload local images');
  const btnAttachUpload = el('button', 'cl-btn cl-btn-primary', 'Choose Local Images');
  btnAttachUpload.type = 'button';
  const uploadHint = el(
    'span',
    'cl-mono-muted',
    'PNG / JPEG / WebP · max 15 MB each · max 50 files per batch',
  );
  uploadBar.append(btnAttachUpload, fileInput, uploadHint);

  // Viewport stage (live video OR annotatable canvas)
  const stageBox = el('div', 'cl-stage');
  const videoEl = el('video', 'cl-video');
  videoEl.muted = true;
  videoEl.playsInline = true;
  videoEl.autoplay = true;
  const mainCanvas = el('canvas', 'cl-canvas');
  mainCanvas.setAttribute('aria-label', 'Annotation canvas');
  const emptyStage = el(
    'div',
    'cl-empty-stage',
    'No image selected. Upload local images or capture a snapshot from the camera.',
  );
  stageBox.append(videoEl, mainCanvas, emptyStage);

  // Canvas controls bar
  const canvasBar = el('div', 'cl-toolbar');
  const btnZoomOut = el('button', 'cl-btn', '−');
  const zoomReadout = el('span', 'cl-mono-muted cl-zoom-readout', '100%');
  const btnZoomIn = el('button', 'cl-btn', '+');
  const btnZoomReset = el('button', 'cl-btn', 'Reset View');
  const btnUndo = el('button', 'cl-btn', 'Undo');
  btnUndo.title = 'Undo last edit on the selected image only (Ctrl+Z)';
  const btnRedo = el('button', 'cl-btn', 'Redo');
  btnRedo.title = 'Redo undone edit on the selected image only (Ctrl+Y)';
  const btnNormalize = el('button', 'cl-btn', 'Normalize CW Order');
  btnNormalize.title =
    'Deterministic image-space ordering only — does NOT identify physical 3D cube orientation.';
  for (const b of [
    btnZoomOut,
    btnZoomIn,
    btnZoomReset,
    btnUndo,
    btnRedo,
    btnNormalize,
  ]) {
    b.type = 'button';
  }

  const previewLabel = el('label', 'cl-check-field');
  const previewCheckbox = el('input');
  previewCheckbox.type = 'checkbox';
  previewCheckbox.checked = showHomographyPreview;
  previewLabel.append(previewCheckbox, el('span', undefined, 'Diagnostic H-centres'));

  const autoAdvLabel = el('label', 'cl-check-field');
  const autoAdvCheckbox = el('input');
  autoAdvCheckbox.type = 'checkbox';
  autoAdvCheckbox.checked = autoAdvance;
  autoAdvLabel.append(autoAdvCheckbox, el('span', undefined, 'Auto-advance'));

  canvasBar.append(
    btnZoomOut,
    zoomReadout,
    btnZoomIn,
    btnZoomReset,
    btnUndo,
    btnRedo,
    btnNormalize,
    previewLabel,
    autoAdvLabel,
  );

  // Queue panel
  const queuePanel = el('div', 'cl-panel');
  const queueHeader = el('div', 'cl-panel-header');
  queueHeader.append(el('h3', undefined, 'Image Queue'));
  const queueCount = el('span', 'cl-mono-muted', '0 items');
  queueHeader.append(queueCount);
  const queueList = el('ul', 'cl-queue-list');
  queuePanel.append(queueHeader, queueList);

  leftCol.append(cameraBar, capsReadout, uploadBar, stageBox, canvasBar, queuePanel);

  // --- Right panel ---
  // Magnifier loupe
  const loupePanel = el('div', 'cl-panel');
  loupePanel.append(el('h3', undefined, '6× Pixel Magnifier'));
  const loupeCanvas = el('canvas', 'cl-loupe');
  loupeCanvas.style.width = `${LOUPE_CSS_SIZE}px`;
  loupeCanvas.style.height = `${LOUPE_CSS_SIZE}px`;
  const coordReadout = el('div', 'cl-mono-muted cl-coord-readout', 'Image px: —');
  loupePanel.append(loupeCanvas, coordReadout);

  // Active slot & visibility
  const visPanel = el('div', 'cl-panel');
  const activeSlotLabel = el('h3', undefined, 'Active: Corner 0 (TL)');
  const visButtons = el('div', 'cl-btn-group');
  const btnVisVisible = el('button', 'cl-btn', 'Visible');
  const btnVisPartial = el('button', 'cl-btn', 'Partial');
  const btnVisOccluded = el('button', 'cl-btn', 'Occluded (null)');
  btnVisVisible.type = 'button';
  btnVisPartial.type = 'button';
  btnVisOccluded.type = 'button';
  visButtons.append(btnVisVisible, btnVisPartial, btnVisOccluded);
  const visHint = el(
    'p',
    'cl-help',
    'Visibility mode is a tool preference (not undone on its own). Clicking "Occluded (null)" records null and resets to Visible when Auto-advance is on.',
  );
  visPanel.append(activeSlotLabel, visButtons, visHint);

  // Corner & Centre lists
  const pointsPanel = el('div', 'cl-panel');
  pointsPanel.append(el('h3', undefined, 'Corners (0–3 CW) & Centres (0–8)'));
  const cornerListEl = el('div', 'cl-slot-list');
  const centerListEl = el('div', 'cl-slot-grid');
  pointsPanel.append(cornerListEl, centerListEl);

  // Metadata panel
  const metaPanel = el('div', 'cl-panel');
  metaPanel.append(el('h3', undefined, 'Frame Metadata'));
  const cubePresentLabel = el('label', 'cl-check-field');
  const cubePresentCheckbox = el('input');
  cubePresentCheckbox.type = 'checkbox';
  cubePresentCheckbox.checked = true;
  cubePresentLabel.append(cubePresentCheckbox, el('span', undefined, 'Cube present'));

  const groupRow = el('label', 'cl-field-row', 'Condition');
  const groupSelect = el('select', 'cl-select');
  for (const g of CONDITION_GROUPS) {
    const opt = el('option', undefined, g);
    opt.value = g;
    groupSelect.append(opt);
  }
  groupRow.append(groupSelect);

  const finishRow = el('label', 'cl-field-row', 'Finish');
  const finishSelect = el('select', 'cl-select');
  for (const f of ['unknown', 'matte', 'glossy', 'frosted'] as const) {
    const opt = el('option', undefined, f);
    opt.value = f;
    finishSelect.append(opt);
  }
  finishRow.append(finishSelect);

  const logoRow = el('label', 'cl-field-row', 'Centre logo');
  const logoSelect = el('select', 'cl-select');
  for (const [val, label] of [
    ['unknown', 'unknown'],
    ['true', 'yes'],
    ['false', 'no'],
  ] as const) {
    const opt = el('option', undefined, label);
    opt.value = val;
    logoSelect.append(opt);
  }
  logoRow.append(logoSelect);

  const lightingRow = el('label', 'cl-field-row', 'Lighting');
  const lightingInput = el('input', 'cl-input');
  lightingInput.type = 'text';
  lightingInput.placeholder = 'e.g., daylight from window';
  lightingRow.append(lightingInput);

  const notesRow = el('label', 'cl-field-row', 'Notes');
  const notesInput = el('input', 'cl-input');
  notesInput.type = 'text';
  notesInput.placeholder = 'Optional notes';
  notesRow.append(notesInput);

  metaPanel.append(
    cubePresentLabel,
    groupRow,
    finishRow,
    logoRow,
    lightingRow,
    notesRow,
  );

  // Homography QA & JSON import/export panel
  const qaPanel = el('div', 'cl-panel');
  qaPanel.append(el('h3', undefined, 'Homography QA & JSON'));
  const qaThreshRow = el('label', 'cl-field-row', 'Review threshold (%)');
  const qaThreshInput = el('input', 'cl-input');
  qaThreshInput.type = 'number';
  qaThreshInput.min = '1';
  qaThreshInput.max = '50';
  qaThreshInput.step = '0.5';
  qaThreshInput.value = String(qaThresholdPct);
  qaThreshRow.append(qaThreshInput);

  const qaReadout = el('div', 'cl-qa-readout cl-mono-muted', 'No frame selected.');
  const ioRow = el('div', 'cl-btn-group');
  const jsonFileInput = el('input', 'cl-file-input');
  jsonFileInput.type = 'file';
  jsonFileInput.accept = 'application/json,.json';
  const btnImportJson = el('button', 'cl-btn', 'Import JSON');
  const btnExportJson = el('button', 'cl-btn cl-btn-primary', 'Export JSON');
  btnImportJson.type = 'button';
  btnExportJson.type = 'button';
  ioRow.append(btnImportJson, jsonFileInput, btnExportJson);

  qaPanel.append(qaThreshRow, qaReadout, ioRow);

  rightCol.append(loupePanel, visPanel, pointsPanel, metaPanel, qaPanel);
  workspaceGrid.append(leftCol, rightCol);
  root.append(topBar, bannerEl, workspaceGrid);
  container.replaceChildren(root);

  // --- Helpers ---
  function setStatus(tone: StatusTone, text: string): void {
    statusBanner = { tone, text };
    bannerEl.className = `cl-banner cl-banner-${tone}`;
    bannerEl.textContent = text;
  }

  function refreshDeviceDropdown(): void {
    deviceSelect.replaceChildren();
    if (devices.length === 0) {
      const opt = el('option', undefined, 'Default camera');
      opt.value = '';
      deviceSelect.append(opt);
      return;
    }
    for (const d of devices) {
      const opt = el('option', undefined, d.label);
      opt.value = d.deviceId;
      if (d.deviceId === selectedDeviceId) {
        opt.selected = true;
      }
      deviceSelect.append(opt);
    }
  }

  function renderMainStage(): void {
    const selected = getSelectedEntry(state);
    const asset = selected !== null ? assets.get(selected.record.id) : undefined;
    const dpr = window.devicePixelRatio || 1;

    if (mode === 'camera') {
      videoEl.style.display = 'block';
      mainCanvas.style.display = 'none';
      emptyStage.style.display = camera.isActive ? 'none' : 'flex';
      emptyStage.textContent = camera.isActive
        ? ''
        : 'Camera stopped. Click "Start Camera" to begin live preview.';
      renderMagnifierLoupe(loupeCanvas, LOUPE_CSS_SIZE, null, null, dpr);
      return;
    }

    videoEl.style.display = 'none';
    if (selected === null || asset === undefined) {
      mainCanvas.style.display = 'none';
      emptyStage.style.display = 'flex';
      emptyStage.textContent =
        selected !== null && asset === undefined
          ? `Annotation "${selected.metadata.imageFilename}" loaded. Upload the matching image file to view/edit.`
          : 'No image selected. Upload local images or capture a snapshot from the camera.';
      currentViewport = null;
      renderMagnifierLoupe(loupeCanvas, LOUPE_CSS_SIZE, null, null, dpr);
      return;
    }

    mainCanvas.style.display = 'block';
    emptyStage.style.display = 'none';

    const rect = stageBox.getBoundingClientRect();
    const cssW = Math.max(200, Math.round(rect.width || 640));
    const cssH = Math.max(200, Math.round(rect.height || 440));
    mainCanvas.style.width = `${cssW}px`;
    mainCanvas.style.height = `${cssH}px`;

    const vp = computeImageViewport({
      imageWidth: asset.width,
      imageHeight: asset.height,
      canvasCssWidth: cssW,
      canvasCssHeight: cssH,
      zoom,
      panX,
      panY,
    });
    currentViewport = vp;
    if (vp === null) {
      return;
    }

    renderAnnotationCanvas(mainCanvas, {
      viewport: vp,
      drawable: asset.drawable,
      record: selected.record,
      activeSlot: state.activeSlot,
      hoverImagePoint,
      showHomographyPreview,
      devicePixelRatio: dpr,
    });

    renderMagnifierLoupe(
      loupeCanvas,
      LOUPE_CSS_SIZE,
      { drawable: asset.drawable, width: asset.width, height: asset.height },
      hoverImagePoint,
      dpr,
      6,
    );
  }

  function renderUI(): void {
    if (disposed) {
      return;
    }
    const dirty = isSessionDirty(state);
    dirtyPill.textContent = dirty ? 'Unsaved changes' : 'Clean';
    dirtyPill.className = dirty ? 'status-pill cl-dirty-pill is-dirty' : 'status-pill cl-dirty-pill';

    trackSelect.value = state.track;
    datasetInput.value = state.datasetId;

    btnModeUpload.classList.toggle('is-active', mode === 'upload');
    btnModeCamera.classList.toggle('is-active', mode === 'camera');
    cameraBar.style.display = mode === 'camera' ? 'flex' : 'none';
    capsReadout.style.display = mode === 'camera' && cameraCapabilitiesText ? 'block' : 'none';
    capsReadout.textContent = cameraCapabilitiesText;
    uploadBar.style.display = mode === 'upload' ? 'flex' : 'none';

    btnCamStart.disabled = camera.isActive;
    btnCamStop.disabled = !camera.isActive;
    btnCapturePng.disabled = !camera.isActive;
    resReadout.textContent = cameraResolutionText;

    zoomReadout.textContent = `${Math.round(zoom * 100)}%`;
    btnUndo.disabled = !canUndo(state);
    btnRedo.disabled = !canRedo(state);

    // Active slot & visibility
    const slotText =
      state.activeSlot.kind === 'corner'
        ? `Corner ${state.activeSlot.index} (${CORNER_LABELS[state.activeSlot.index]})`
        : `Sticker Centre S${state.activeSlot.index}`;
    activeSlotLabel.textContent = `Active: ${slotText}`;

    btnVisVisible.classList.toggle('is-active', state.activeVisibility === 'visible');
    btnVisPartial.classList.toggle(
      'is-active',
      state.activeVisibility === 'partially_occluded',
    );
    btnVisOccluded.classList.toggle('is-active', state.activeVisibility === 'occluded');

    coordReadout.textContent =
      hoverImagePoint !== null
        ? `Image px: (${hoverImagePoint.x.toFixed(1)}, ${hoverImagePoint.y.toFixed(1)})`
        : 'Image px: —';

    // Queue list
    queueCount.textContent = `${state.entries.length} item${state.entries.length === 1 ? '' : 's'}`;
    queueList.replaceChildren();
    for (const entry of state.entries) {
      const li = el('li', 'cl-queue-item');
      if (entry.record.id === state.selectedEntryId) {
        li.classList.add('is-selected');
      }
      const asset = assets.get(entry.record.id);
      const checksum = verifyImageChecksum(entry.metadata.imageSha256, asset?.sha256 ?? undefined);
      const badgeParts: string[] = [];
      if (!entry.record.isCubePresent) {
        badgeParts.push('NEG');
      } else {
        const cSet =
          entry.record.corners?.filter((c) => c.visibility !== 'occluded').length ?? 0;
        const sSet =
          entry.record.stickerCenters?.filter((s) => s.visibility !== 'occluded').length ?? 0;
        badgeParts.push(`C${cSet}/4 S${sSet}/9`);
      }
      if (asset === undefined) {
        badgeParts.push('no img');
      }
      if (checksum === 'mismatch') {
        badgeParts.push('SHA!');
      }

      const selectBtn = el('button', 'cl-queue-select', entry.metadata.imageFilename);
      selectBtn.type = 'button';
      selectBtn.addEventListener('click', () => {
        state = selectEntry(state, entry.record.id);
        mode = 'upload';
        camera.stop();
        cameraResolutionText = 'Camera stopped';
        zoom = 1;
        panX = 0;
        panY = 0;
        renderUI();
      });

      const badge = el('span', 'cl-mono-muted cl-queue-badge', badgeParts.join(' · '));
      const removeBtn = el('button', 'cl-btn-icon', '×');
      removeBtn.type = 'button';
      removeBtn.title = 'Remove entry and release image memory';
      removeBtn.addEventListener('click', () => {
        assets.delete(entry.record.id);
        state = removeEntry(state, entry.record.id);
        renderUI();
      });

      li.append(selectBtn, badge, removeBtn);
      queueList.append(li);
    }

    // Selected entry metadata + slot lists + QA
    const selected = getSelectedEntry(state);
    cornerListEl.replaceChildren();
    centerListEl.replaceChildren();

    if (selected === null) {
      cubePresentCheckbox.disabled = true;
      groupSelect.disabled = true;
      finishSelect.disabled = true;
      logoSelect.disabled = true;
      lightingInput.disabled = true;
      notesInput.disabled = true;
      btnNormalize.disabled = true;
      qaReadout.textContent = 'No frame selected.';
    } else {
      cubePresentCheckbox.disabled = false;
      cubePresentCheckbox.checked = selected.record.isCubePresent;
      groupSelect.disabled = false;
      groupSelect.value = CONDITION_GROUPS.includes(
        selected.record.conditionGroup as (typeof CONDITION_GROUPS)[number],
      )
        ? selected.record.conditionGroup
        : 'R1';
      finishSelect.disabled = false;
      finishSelect.value = selected.metadata.cubeProfile?.finish ?? 'unknown';
      logoSelect.disabled = false;
      logoSelect.value = String(selected.metadata.cubeProfile?.hasCenterLogo ?? 'unknown');
      lightingInput.disabled = false;
      lightingInput.value = selected.metadata.lightingNote ?? '';
      notesInput.disabled = false;
      notesInput.value = selected.record.notes ?? '';

      const allCornersNonNull =
        selected.record.corners !== null &&
        selected.record.corners.every((c) => c.point !== null);
      btnNormalize.disabled = !selected.record.isCubePresent || !allCornersNonNull;

      if (selected.record.isCubePresent) {
        for (let i = 0; i < 4; i += 1) {
          const idx = i as 0 | 1 | 2 | 3;
          const c = selected.record.corners?.[idx];
          const btn = el('button', 'cl-slot-btn');
          btn.type = 'button';
          if (state.activeSlot.kind === 'corner' && state.activeSlot.index === idx) {
            btn.classList.add('is-active');
          }
          btn.textContent = `C${idx} ${CORNER_LABELS[idx]}: ${formatPointShort(
            c?.point ?? null,
            c?.visibility ?? 'occluded',
          )}`;
          btn.addEventListener('click', () => {
            state = setActiveSlot(state, { kind: 'corner', index: idx });
            renderUI();
          });
          cornerListEl.append(btn);
        }

        for (let i = 0; i < 9; i += 1) {
          const idx = i as 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8;
          const s = selected.record.stickerCenters?.[idx];
          const btn = el('button', 'cl-slot-chip');
          btn.type = 'button';
          if (state.activeSlot.kind === 'center' && state.activeSlot.index === idx) {
            btn.classList.add('is-active');
          }
          const tag =
            s?.visibility === 'visible'
              ? '•'
              : s?.visibility === 'partially_occluded'
                ? '◐'
                : '○';
          btn.textContent = `S${idx} ${tag}`;
          btn.title = formatPointShort(s?.point ?? null, s?.visibility ?? 'occluded');
          btn.addEventListener('click', () => {
            state = setActiveSlot(state, { kind: 'center', index: idx });
            renderUI();
          });
          centerListEl.append(btn);
        }
      }

      const qa = runHomographyQA(selected.record, {
        reviewThresholdRatio: qaThresholdPct / 100,
      });
      if (qa.status === 'ok') {
        qaReadout.textContent = `QA OK (diagnostic): max ${((qa.maxResidualRatio ?? 0) * 100).toFixed(2)}% <= ${qaThresholdPct}% (${qa.visibleCentersChecked} centres)`;
      } else if (qa.status === 'needs_review') {
        qaReadout.textContent = `QA REVIEW: max ${((qa.maxResidualRatio ?? 0) * 100).toFixed(2)}% > ${qaThresholdPct}% (${qa.visibleCentersChecked} centres)`;
      } else {
        qaReadout.textContent = `QA ${qa.status}: ${qa.message}`;
      }
    }

    setStatus(statusBanner.tone, statusBanner.text);
    renderMainStage();
  }

  // --- Actions ---
  async function handleStartCamera(): Promise<void> {
    const supportErr = checkCameraSupport();
    if (supportErr !== null) {
      setStatus('error', supportErr.message);
      return;
    }
    setStatus('info', 'Requesting camera permission...');
    const result = await camera.start(videoEl, selectedDeviceId || undefined);
    if (!result.ok) {
      cameraResolutionText = 'Camera unavailable';
      cameraCapabilitiesText = '';
      setStatus('error', result.error.message);
      renderUI();
      return;
    }
    selectedDeviceId = result.info.deviceId ?? '';
    devices = await camera.listDevices();
    refreshDeviceDropdown();
    cameraResolutionText = `${result.info.width}×${result.info.height} (${result.info.deviceLabel})`;
    cameraCapabilitiesText =
      result.info.trackCapabilities !== null
        ? `Capabilities snapshot captured (read-only): ${Object.keys(result.info.trackCapabilities).join(', ')}`
        : 'track.getCapabilities() not exposed by this browser.';
    setStatus('success', 'Camera active (un-mirrored preview). Click "Capture PNG" to save a snapshot.');
    renderUI();
  }

  async function handleCapturePng(): Promise<void> {
    const res = await camera.capturePngSnapshot();
    if (!res.ok) {
      setStatus('error', res.error.message);
      return;
    }
    const group = groupSelect.value || 'R1';
    const filename = formatSnapshotFilename(state.datasetId, group, sequenceCounter);
    sequenceCounter += 1;

    // Trigger lossless browser download (user stores in gitignored local-data/).
    triggerDownload(res.snapshot.blob, filename);

    // Also load into the editable session queue for immediate annotation.
    const loaded = await loadImageAsset(res.snapshot.blob, {
      filename,
      source: 'camera_capture',
      capturedAtIso: res.snapshot.capturedAtIso,
    });
    if (!loaded.ok) {
      setStatus('error', loaded.error.message);
      return;
    }
    const now = new Date().toISOString();
    const id = filename.replace(/\.png$/i, '');
    const entry: CaptureAnnotationEntry = {
      record: {
        id,
        track: state.track,
        conditionGroup: group,
        imageWidth: loaded.asset.width,
        imageHeight: loaded.asset.height,
        isCubePresent: true,
        corners: [
          { index: 0, visibility: 'occluded', point: null },
          { index: 1, visibility: 'occluded', point: null },
          { index: 2, visibility: 'occluded', point: null },
          { index: 3, visibility: 'occluded', point: null },
        ],
        stickerCenters: null,
      },
      metadata: {
        imageFilename: filename,
        ...(loaded.asset.sha256 !== null ? { imageSha256: loaded.asset.sha256 } : {}),
        capturedAtIso: res.snapshot.capturedAtIso,
        source: 'camera_capture',
        deviceLabel: res.snapshot.deviceLabel,
        browserUserAgent: navigator.userAgent,
        ...(res.snapshot.trackCapabilities !== null
          ? { trackCapabilities: res.snapshot.trackCapabilities }
          : {}),
        cubeProfile: { ...DEFAULT_CUBE_PROFILE },
        annotationPass: 1,
        updatedAtIso: now,
      },
    };
    assets.set(id, loaded.asset);
    state = addEntry(state, entry);
    setStatus(
      'success',
      `Captured ${filename} (${loaded.asset.width}×${loaded.asset.height}). Save downloaded PNG into local-data/.`,
    );
    renderUI();
  }

  async function handleFilesUploaded(files: FileList | null): Promise<void> {
    if (files === null || files.length === 0) {
      return;
    }
    const batchErr = validateUploadBatchCount(files.length);
    if (batchErr !== null) {
      setStatus('error', batchErr);
      return;
    }

    const errors: string[] = [];
    let attached = 0;
    let added = 0;
    let hashMismatch = false;

    for (const file of Array.from(files)) {
      const loaded = await loadImageAsset(file, {
        filename: file.name,
        source: 'local_upload',
      });
      if (!loaded.ok) {
        errors.push(loaded.error.message);
        continue;
      }

      // If an imported annotation record matches this filename, attach asset & verify SHA-256.
      const existing = state.entries.find(
        (e) => e.metadata.imageFilename === loaded.asset.filename,
      );
      if (existing !== undefined) {
        assets.set(existing.record.id, loaded.asset);
        state = selectEntry(state, existing.record.id);
        attached += 1;
        const check = verifyImageChecksum(
          existing.metadata.imageSha256,
          loaded.asset.sha256 ?? undefined,
        );
        if (check === 'mismatch') {
          hashMismatch = true;
        }
        continue;
      }

      const id = loaded.asset.filename.replace(/\.[A-Za-z0-9]{2,5}$/, '');
      const uniqueId = state.entries.some((e) => e.record.id === id)
        ? `${id}_${sequenceCounter++}`
        : id;
      const now = new Date().toISOString();
      const entry: CaptureAnnotationEntry = {
        record: {
          id: uniqueId,
          track: state.track,
          conditionGroup: groupSelect.value || 'R1',
          imageWidth: loaded.asset.width,
          imageHeight: loaded.asset.height,
          isCubePresent: true,
          corners: [
            { index: 0, visibility: 'occluded', point: null },
            { index: 1, visibility: 'occluded', point: null },
            { index: 2, visibility: 'occluded', point: null },
            { index: 3, visibility: 'occluded', point: null },
          ],
          stickerCenters: null,
        },
        metadata: {
          imageFilename: loaded.asset.filename,
          ...(loaded.asset.sha256 !== null ? { imageSha256: loaded.asset.sha256 } : {}),
          source: 'local_upload',
          cubeProfile: { ...DEFAULT_CUBE_PROFILE },
          annotationPass: 1,
          updatedAtIso: now,
        },
      };
      assets.set(uniqueId, loaded.asset);
      state = addEntry(state, entry);
      added += 1;
    }

    zoom = 1;
    panX = 0;
    panY = 0;
    if (errors.length > 0) {
      setStatus(
        'warning',
        `Loaded ${added} new, attached ${attached}. Rejected: ${errors.join(' ')}`,
      );
    } else if (hashMismatch) {
      setStatus(
        'warning',
        `Loaded ${added} new, attached ${attached}. Warning: SHA-256 mismatch detected against imported JSON metadata.`,
      );
    } else {
      setStatus('success', `Loaded ${added} new image(s), attached ${attached} to existing record(s).`);
    }
    renderUI();
  }

  function hitTestExistingPoint(cssPt: Point2D): {
    slot: AnnotationSlot;
    visibility: PointVisibility;
  } | null {
    const selected = getSelectedEntry(state);
    if (selected === null || !selected.record.isCubePresent || currentViewport === null) {
      return null;
    }
    if (selected.record.corners !== null) {
      for (let i = 0; i < 4; i += 1) {
        const c = selected.record.corners[i]!;
        if (c.point === null) {
          continue;
        }
        const p = imageToCss(currentViewport, c.point);
        if (p !== null && Math.hypot(p.x - cssPt.x, p.y - cssPt.y) <= DRAG_HIT_RADIUS_CSS) {
          return { slot: { kind: 'corner', index: i as 0 | 1 | 2 | 3 }, visibility: c.visibility };
        }
      }
    }
    if (selected.record.stickerCenters !== null) {
      for (let i = 0; i < 9; i += 1) {
        const s = selected.record.stickerCenters[i]!;
        if (s.point === null) {
          continue;
        }
        const p = imageToCss(currentViewport, s.point);
        if (p !== null && Math.hypot(p.x - cssPt.x, p.y - cssPt.y) <= DRAG_HIT_RADIUS_CSS) {
          return {
            slot: {
              kind: 'center',
              index: i as 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8,
            },
            visibility: s.visibility,
          };
        }
      }
    }
    return null;
  }

  function canvasCssPoint(ev: PointerEvent | WheelEvent): Point2D {
    const rect = mainCanvas.getBoundingClientRect();
    return { x: ev.clientX - rect.left, y: ev.clientY - rect.top };
  }

  function markActiveOccluded(): void {
    const selected = getSelectedEntry(state);
    if (selected === null || !selected.record.isCubePresent) {
      return;
    }
    state = setActiveVisibility(state, 'occluded');
    state = setAnnotatedSlot(
      state,
      state.activeSlot,
      'occluded',
      null,
      new Date().toISOString(),
      { autoAdvance },
    );
    renderUI();
  }

  // --- Wire events ---
  btnModeUpload.addEventListener('click', () => {
    mode = 'upload';
    camera.stop();
    cameraResolutionText = 'Camera stopped';
    cameraCapabilitiesText = '';
    renderUI();
  });

  btnModeCamera.addEventListener('click', () => {
    mode = 'camera';
    void camera.listDevices().then((list) => {
      devices = list;
      refreshDeviceDropdown();
      renderUI();
    });
    renderUI();
  });

  deviceSelect.addEventListener('change', () => {
    selectedDeviceId = deviceSelect.value;
    if (camera.isActive) {
      void handleStartCamera();
    }
  });

  btnCamStart.addEventListener('click', () => void handleStartCamera());
  btnCamStop.addEventListener('click', () => {
    camera.stop();
    cameraResolutionText = 'Camera stopped';
    cameraCapabilitiesText = '';
    setStatus('info', 'Camera stopped and tracks released.');
    renderUI();
  });
  btnCapturePng.addEventListener('click', () => void handleCapturePng());

  btnAttachUpload.addEventListener('click', () => fileInput.click());
  fileInput.addEventListener('change', () => {
    void handleFilesUploaded(fileInput.files);
    fileInput.value = '';
  });

  trackSelect.addEventListener('change', () => {
    const nextTrack = trackSelect.value as EvaluationTrack;
    if (nextTrack === state.track) {
      return;
    }
    if (state.entries.length > 0 && !window.confirm(`Switch track to "${nextTrack}"? Current session queue will reset so tracks never mix.`)) {
      trackSelect.value = state.track;
      return;
    }
    assets.clear();
    state = createCaptureSession(datasetInput.value.trim() || 'REC-E1-001-pilot', nextTrack);
    renderUI();
  });

  datasetInput.addEventListener('change', () => {
    state = { ...state, datasetId: datasetInput.value.trim() || 'REC-E1-001-pilot' };
  });

  btnVisVisible.addEventListener('click', () => {
    state = setActiveVisibility(state, 'visible');
    renderUI();
  });
  btnVisPartial.addEventListener('click', () => {
    state = setActiveVisibility(state, 'partially_occluded');
    renderUI();
  });
  btnVisOccluded.addEventListener('click', markActiveOccluded);

  btnZoomIn.addEventListener('click', () => {
    zoom = Math.min(8, Number((zoom * 1.25).toFixed(2)));
    renderUI();
  });
  btnZoomOut.addEventListener('click', () => {
    zoom = Math.max(1, Number((zoom / 1.25).toFixed(2)));
    if (zoom === 1) {
      panX = 0;
      panY = 0;
    }
    renderUI();
  });
  btnZoomReset.addEventListener('click', () => {
    zoom = 1;
    panX = 0;
    panY = 0;
    renderUI();
  });

  btnUndo.addEventListener('click', () => {
    state = undo(state);
    renderUI();
  });
  btnRedo.addEventListener('click', () => {
    state = redo(state);
    renderUI();
  });

  previewCheckbox.addEventListener('change', () => {
    showHomographyPreview = previewCheckbox.checked;
    renderMainStage();
  });
  autoAdvCheckbox.addEventListener('change', () => {
    autoAdvance = autoAdvCheckbox.checked;
  });

  btnNormalize.addEventListener('click', () => {
    const selected = getSelectedEntry(state);
    if (selected === null || selected.record.corners === null) {
      return;
    }
    const rawQuad = extractCompleteQuad(selected.record);
    if (rawQuad === null) {
      return;
    }
    if (!isConvexQuad(rawQuad)) {
      setStatus('warning', 'Cannot normalize: corners are not strictly convex.');
      return;
    }
    const ordered = normalizeCornerOrder(rawQuad);
    const remaining = selected.record.corners.map((corner) => ({
      corner,
      used: false,
    }));
    const reorderedCorners = ordered.map((pt, newIdx) => {
      const match = remaining.find(
        (item) =>
          !item.used &&
          item.corner.point !== null &&
          item.corner.point.x === pt.x &&
          item.corner.point.y === pt.y,
      );
      if (match !== undefined) {
        match.used = true;
        return { index: newIdx, visibility: match.corner.visibility, point: pt };
      }
      return { index: newIdx, visibility: 'visible' as const, point: pt };
    });
    const now = new Date().toISOString();
    state = replaceCorners(
      state,
      [
        reorderedCorners[0]!,
        reorderedCorners[1]!,
        reorderedCorners[2]!,
        reorderedCorners[3]!,
      ],
      now,
    );
    setStatus(
      'info',
      'Normalized corners to clockwise image-space order while preserving visibility (does NOT identify 3D cube orientation).',
    );
    renderUI();
  });

  cubePresentCheckbox.addEventListener('change', () => {
    state = setCubePresent(state, cubePresentCheckbox.checked, new Date().toISOString());
    renderUI();
  });

  groupSelect.addEventListener('change', () => {
    state = updateEntryMetadata(state, {
      conditionGroup: groupSelect.value,
      metadata: { updatedAtIso: new Date().toISOString() },
    });
    renderUI();
  });

  const handleCubeProfileChange = (): void => {
    const selected = getSelectedEntry(state);
    if (selected === null) {
      return;
    }
    const logoVal =
      logoSelect.value === 'true'
        ? true
        : logoSelect.value === 'false'
          ? false
          : 'unknown';
    state = updateEntryMetadata(state, {
      metadata: {
        cubeProfile: {
          ...(selected.metadata.cubeProfile ?? DEFAULT_CUBE_PROFILE),
          finish: finishSelect.value as CubeSurfaceFinish,
          hasCenterLogo: logoVal,
        },
        updatedAtIso: new Date().toISOString(),
      },
    });
    renderUI();
  };
  finishSelect.addEventListener('change', handleCubeProfileChange);
  logoSelect.addEventListener('change', handleCubeProfileChange);

  lightingInput.addEventListener('change', () => {
    state = updateEntryMetadata(state, {
      metadata: { lightingNote: lightingInput.value, updatedAtIso: new Date().toISOString() },
    });
    renderUI();
  });
  notesInput.addEventListener('change', () => {
    state = updateEntryMetadata(state, {
      notes: notesInput.value,
      metadata: { updatedAtIso: new Date().toISOString() },
    });
    renderUI();
  });

  qaThreshInput.addEventListener('change', () => {
    const parsed = Number(qaThreshInput.value);
    if (Number.isFinite(parsed) && parsed >= 1 && parsed <= 50) {
      qaThresholdPct = parsed;
      renderUI();
    }
  });

  btnExportJson.addEventListener('click', () => {
    const doc = exportCaptureDocument(state, new Date().toISOString());
    const blob = new Blob([JSON.stringify(doc, null, 2)], {
      type: 'application/json',
    });
    const filename = `${state.datasetId}_annotations.json`;
    triggerDownload(blob, filename);
    state = markSessionSaved(state);
    setStatus('success', `Exported ${filename} (${doc.entries.length} record(s)).`);
    renderUI();
  });

  btnImportJson.addEventListener('click', () => jsonFileInput.click());
  jsonFileInput.addEventListener('change', () => {
    const file = jsonFileInput.files?.[0];
    jsonFileInput.value = '';
    if (file === undefined) {
      return;
    }
    void file.text().then((text) => {
      const parsed = parseCaptureDocumentJson(text);
      if (!parsed.ok) {
        setStatus('error', `Import rejected: ${parsed.errors.slice(0, 3).join(' ')}`);
        return;
      }
      const imported = importCaptureDocument(state, parsed.value);
      if (!imported.ok) {
        setStatus('error', `Import rejected: ${imported.errors.slice(0, 3).join(' ')}`);
        return;
      }
      state = imported.state;
      // Reconcile asset ownership atomically (strict 1-to-1, no aliasing) and
      // release unmatched stale assets exactly once.
      const releasedCount = assets.reconcileForEntries(
        state.entries.map((e) => ({
          id: e.record.id,
          imageFilename: e.metadata.imageFilename,
        })),
      );
      zoom = 1;
      panX = 0;
      panY = 0;
      let mismatches = 0;
      for (const entry of state.entries) {
        const asset = assets.get(entry.record.id);
        if (asset !== undefined) {
          if (
            verifyImageChecksum(entry.metadata.imageSha256, asset.sha256 ?? undefined) ===
            'mismatch'
          ) {
            mismatches += 1;
          }
        }
      }
      const releaseNote =
        releasedCount > 0 ? ` Released ${releasedCount} unused image asset(s).` : '';
      setStatus(
        mismatches > 0 ? 'warning' : 'success',
        mismatches > 0
          ? `Imported ${state.entries.length} record(s) with ${mismatches} SHA-256 mismatch warning(s).${releaseNote}`
          : `Imported ${state.entries.length} validated record(s). Upload matching images if needed.${releaseNote}`,
      );
      renderUI();
    });
  });

  // Canvas pointer & wheel interactions
  mainCanvas.addEventListener('pointerdown', (ev) => {
    if (currentViewport === null) {
      return;
    }
    const cssPt = canvasCssPoint(ev);
    if (ev.button === 1 || (ev.button === 0 && ev.altKey)) {
      panningOrigin = {
        startX: ev.clientX,
        startY: ev.clientY,
        basePanX: panX,
        basePanY: panY,
      };
      mainCanvas.setPointerCapture(ev.pointerId);
      return;
    }
    if (ev.button !== 0) {
      return;
    }

    const hit = hitTestExistingPoint(cssPt);
    if (hit !== null) {
      state = setActiveSlot(state, hit.slot);
      draggingPoint = hit;
      mainCanvas.setPointerCapture(ev.pointerId);
      renderUI();
      return;
    }

    const imgPt = cssToImage(currentViewport, cssPt);
    if (imgPt === null) {
      return;
    }
    hoverImagePoint = imgPt;
    if (state.activeVisibility === 'occluded') {
      markActiveOccluded();
      return;
    }
    state = setAnnotatedSlot(
      state,
      state.activeSlot,
      state.activeVisibility,
      imgPt,
      new Date().toISOString(),
      { autoAdvance },
    );
    renderUI();
  });

  mainCanvas.addEventListener('pointermove', (ev) => {
    if (panningOrigin !== null) {
      panX = panningOrigin.basePanX + (ev.clientX - panningOrigin.startX);
      panY = panningOrigin.basePanY + (ev.clientY - panningOrigin.startY);
      renderMainStage();
      return;
    }
    if (currentViewport === null) {
      return;
    }
    const cssPt = canvasCssPoint(ev);
    const imgPt = cssToImage(currentViewport, cssPt);
    hoverImagePoint = imgPt;
    coordReadout.textContent =
      imgPt !== null
        ? `Image px: (${imgPt.x.toFixed(1)}, ${imgPt.y.toFixed(1)})`
        : 'Image px: —';
    renderMainStage();
  });

  mainCanvas.addEventListener('pointerup', (ev) => {
    if (panningOrigin !== null) {
      panningOrigin = null;
      return;
    }
    if (draggingPoint !== null && currentViewport !== null) {
      const imgPt = cssToImage(currentViewport, canvasCssPoint(ev));
      if (imgPt !== null) {
        state = setAnnotatedSlot(
          state,
          draggingPoint.slot,
          draggingPoint.visibility,
          imgPt,
          new Date().toISOString(),
        );
      }
      draggingPoint = null;
      renderUI();
    }
  });

  mainCanvas.addEventListener('pointerleave', () => {
    if (draggingPoint === null && panningOrigin === null) {
      hoverImagePoint = null;
      coordReadout.textContent = 'Image px: —';
      renderMainStage();
    }
  });

  mainCanvas.addEventListener(
    'wheel',
    (ev) => {
      if (currentViewport === null) {
        return;
      }
      ev.preventDefault();
      const factor = ev.deltaY < 0 ? 1.15 : 1 / 1.15;
      zoom = Math.max(1, Math.min(8, Number((zoom * factor).toFixed(2))));
      if (zoom === 1) {
        panX = 0;
        panY = 0;
      }
      renderUI();
    },
    { passive: false },
  );

  // Keyboard shortcuts
  const onKeyDown = (ev: KeyboardEvent): void => {
    const tag = (ev.target as HTMLElement | null)?.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') {
      return;
    }
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'z') {
      ev.preventDefault();
      state = ev.shiftKey ? redo(state) : undo(state);
      renderUI();
      return;
    }
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'y') {
      ev.preventDefault();
      state = redo(state);
      renderUI();
      return;
    }
    if (ev.key.toLowerCase() === 'v') {
      state = setActiveVisibility(state, 'visible');
      renderUI();
    } else if (ev.key.toLowerCase() === 'p') {
      state = setActiveVisibility(state, 'partially_occluded');
      renderUI();
    } else if (ev.key.toLowerCase() === 'o') {
      markActiveOccluded();
    }
  };

  const onBeforeUnload = (ev: BeforeUnloadEvent): void => {
    camera.stop();
    if (isSessionDirty(state)) {
      ev.preventDefault();
      ev.returnValue = '';
    }
  };

  window.addEventListener('keydown', onKeyDown);
  window.addEventListener('beforeunload', onBeforeUnload);

  const resizeObserver =
    typeof ResizeObserver !== 'undefined'
      ? new ResizeObserver(() => renderMainStage())
      : null;
  resizeObserver?.observe(stageBox);

  camera.watchDeviceChanges(
    (nextDevices) => {
      devices = nextDevices;
      refreshDeviceDropdown();
    },
    (reason) => {
      cameraResolutionText = 'Camera disconnected';
      cameraCapabilitiesText = '';
      setStatus('warning', reason);
      renderUI();
    },
  );

  refreshDeviceDropdown();
  renderUI();

  return {
    isDirty: () => isSessionDirty(state),
    dispose: () => {
      disposed = true;
      camera.dispose();
      assets.clear();
      resizeObserver?.disconnect();
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('beforeunload', onBeforeUnload);
      container.replaceChildren();
    },
  };
}
