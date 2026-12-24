import { isJsonSafeValue, type JsonValue } from './schema';

/**
 * Browser camera service for CubeGuide Capture Lab.
 * Handles `getUserMedia` lifecycle, device enumeration/hot-plug, graceful error
 * classification, read-only capability snapshots, and un-mirrored native PNG capture.
 */

export type CameraErrorKind =
  | 'unsupported'
  | 'insecure_context'
  | 'permission_denied'
  | 'not_found'
  | 'busy'
  | 'overconstrained'
  | 'capture_failed'
  | 'unknown';

export interface CameraErrorInfo {
  readonly kind: CameraErrorKind;
  readonly message: string;
  readonly rawName?: string;
}

export interface CameraDeviceInfo {
  readonly deviceId: string;
  readonly label: string;
}

export interface CameraStartResult {
  readonly width: number;
  readonly height: number;
  readonly deviceId: string | null;
  readonly deviceLabel: string;
  readonly trackCapabilities: Readonly<Record<string, JsonValue>> | null;
}

export interface CameraSnapshotResult {
  readonly blob: Blob;
  readonly width: number;
  readonly height: number;
  readonly capturedAtIso: string;
  readonly deviceLabel: string;
  readonly trackCapabilities: Readonly<Record<string, JsonValue>> | null;
}

/** Filters arbitrary capability objects down to strictly JSON-safe keys/values. */
export function sanitizeJsonCapabilities(
  raw: unknown,
): Readonly<Record<string, JsonValue>> | null {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    return null;
  }
  const clean: Record<string, JsonValue> = {};
  for (const [key, value] of Object.entries(raw)) {
    if (isJsonSafeValue(value)) {
      clean[key] = value;
    }
  }
  return Object.keys(clean).length > 0 ? clean : null;
}

/** Maps DOM/WebRTC camera exceptions into actionable user-facing errors. */
export function classifyCameraError(error: unknown): CameraErrorInfo {
  const rawName =
    typeof error === 'object' && error !== null && 'name' in error
      ? String((error as { name: unknown }).name)
      : undefined;

  switch (rawName) {
    case 'NotAllowedError':
    case 'PermissionDeniedError':
    case 'SecurityError':
      return {
        kind: 'permission_denied',
        rawName,
        message:
          'Camera permission was denied. Allow camera access in your browser site settings and retry, or use Load Images instead.',
      };
    case 'NotFoundError':
    case 'DevicesNotFoundError':
      return {
        kind: 'not_found',
        rawName,
        message:
          'No camera device was found. Connect a webcam or switch to Load Images.',
      };
    case 'NotReadableError':
    case 'TrackStartError':
      return {
        kind: 'busy',
        rawName,
        message:
          'The camera appears to be in use by another application (e.g., Zoom, Teams, or OBS). Close it and click Retry.',
      };
    case 'OverconstrainedError':
    case 'ConstraintNotSatisfiedError':
      return {
        kind: 'overconstrained',
        rawName,
        message:
          'The selected camera does not support the requested resolution constraints. Try another camera or retry.',
      };
    default: {
      const detail =
        error instanceof Error && error.message.length > 0
          ? error.message
          : 'Unexpected camera error.';
      return {
        kind: 'unknown',
        ...(rawName !== undefined ? { rawName } : {}),
        message: `${detail} You can still use Load Images.`,
      };
    }
  }
}

/** Checks whether the current browser context supports `getUserMedia`. */
export function checkCameraSupport(): CameraErrorInfo | null {
  if (typeof window === 'undefined' || !window.isSecureContext) {
    return {
      kind: 'insecure_context',
      message:
        'Live camera access requires a secure context (HTTPS or localhost/127.0.0.1). Use Load Images otherwise.',
    };
  }
  if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== 'function') {
    return {
      kind: 'unsupported',
      message:
        'This browser does not support getUserMedia camera capture. Use Chrome/Edge desktop or switch to Load Images.',
    };
  }
  return null;
}

/** Builds a clean base filename matching the REC-E1-001 naming convention. */
export function formatSnapshotFilename(
  datasetId: string,
  conditionGroup: string,
  sequence: number,
): string {
  const safeDataset = datasetId.replace(/[^A-Za-z0-9._-]/g, '_');
  const safeGroup = conditionGroup.replace(/[^A-Za-z0-9_-]/g, '_');
  const seq = String(Math.max(1, Math.floor(sequence))).padStart(2, '0');
  return `${safeDataset}_${safeGroup}_${seq}.png`;
}

export class CameraService {
  private stream: MediaStream | null = null;
  private videoEl: HTMLVideoElement | null = null;
  private deviceChangeHandler: (() => void) | null = null;
  private onDevicesChanged: ((devices: readonly CameraDeviceInfo[]) => void) | null = null;
  private onStreamEnded: ((reason: string) => void) | null = null;
  private activeDeviceId: string | null = null;
  private activeDeviceLabel = '';
  private activeCapabilities: Readonly<Record<string, JsonValue>> | null = null;

  get isActive(): boolean {
    return this.stream !== null;
  }

  get currentDeviceId(): string | null {
    return this.activeDeviceId;
  }

  async listDevices(): Promise<readonly CameraDeviceInfo[]> {
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.enumerateDevices !== 'function') {
      return [];
    }
    const all = await navigator.mediaDevices.enumerateDevices();
    return all
      .filter((d) => d.kind === 'videoinput')
      .map((d, idx) => ({
        deviceId: d.deviceId,
        label: d.label.trim().length > 0 ? d.label : `Camera ${idx + 1}`,
      }));
  }

  watchDeviceChanges(
    onDevicesChanged: (devices: readonly CameraDeviceInfo[]) => void,
    onStreamEnded: (reason: string) => void,
  ): void {
    this.unwatchDeviceChanges();
    this.onDevicesChanged = onDevicesChanged;
    this.onStreamEnded = onStreamEnded;
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.addEventListener !== 'function') {
      return;
    }
    this.deviceChangeHandler = () => {
      void this.listDevices().then((devices) => {
        this.onDevicesChanged?.(devices);
        if (
          this.stream !== null &&
          this.activeDeviceId !== null &&
          devices.length > 0 &&
          !devices.some((d) => d.deviceId === this.activeDeviceId)
        ) {
          this.stop();
          this.onStreamEnded?.('Active camera was disconnected.');
        }
      });
    };
    navigator.mediaDevices.addEventListener('devicechange', this.deviceChangeHandler);
  }

  unwatchDeviceChanges(): void {
    if (
      this.deviceChangeHandler !== null &&
      navigator.mediaDevices &&
      typeof navigator.mediaDevices.removeEventListener === 'function'
    ) {
      navigator.mediaDevices.removeEventListener('devicechange', this.deviceChangeHandler);
    }
    this.deviceChangeHandler = null;
    this.onDevicesChanged = null;
    this.onStreamEnded = null;
  }

  async start(
    videoEl: HTMLVideoElement,
    deviceId?: string,
  ): Promise<
    | { readonly ok: true; readonly info: CameraStartResult }
    | { readonly ok: false; readonly error: CameraErrorInfo }
  > {
    const supportErr = checkCameraSupport();
    if (supportErr !== null) {
      return { ok: false, error: supportErr };
    }

    this.stop();

    const preferredConstraints: MediaStreamConstraints = {
      video: {
        ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    };

    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia(preferredConstraints);
    } catch (err) {
      const classified = classifyCameraError(err);
      if (classified.kind === 'overconstrained') {
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            video: deviceId ? { deviceId: { exact: deviceId } } : true,
            audio: false,
          });
        } catch (fallbackErr) {
          return { ok: false, error: classifyCameraError(fallbackErr) };
        }
      } else {
        return { ok: false, error: classified };
      }
    }

    this.stream = stream;
    this.videoEl = videoEl;
    videoEl.srcObject = stream;
    videoEl.muted = true;
    videoEl.playsInline = true;

    const track = stream.getVideoTracks()[0];
    if (track !== undefined) {
      track.addEventListener('ended', () => {
        if (this.stream === stream) {
          this.stop();
          this.onStreamEnded?.('Camera stream ended unexpectedly.');
        }
      });
      this.activeDeviceLabel = track.label || 'Webcam';
      const settings =
        typeof track.getSettings === 'function' ? track.getSettings() : undefined;
      this.activeDeviceId = settings?.deviceId ?? deviceId ?? null;
      const rawCaps =
        typeof track.getCapabilities === 'function' ? track.getCapabilities() : undefined;
      this.activeCapabilities = sanitizeJsonCapabilities(rawCaps);
    }

    try {
      await new Promise<void>((resolve, reject) => {
        if (videoEl.readyState >= HTMLMediaElement.HAVE_METADATA && videoEl.videoWidth > 0) {
          resolve();
          return;
        }
        const onLoaded = (): void => {
          cleanup();
          resolve();
        };
        const onError = (): void => {
          cleanup();
          reject(new Error('Failed to load camera video metadata.'));
        };
        const cleanup = (): void => {
          videoEl.removeEventListener('loadedmetadata', onLoaded);
          videoEl.removeEventListener('error', onError);
        };
        videoEl.addEventListener('loadedmetadata', onLoaded);
        videoEl.addEventListener('error', onError);
      });
      await videoEl.play();
    } catch (err) {
      this.stop();
      return { ok: false, error: classifyCameraError(err) };
    }

    return {
      ok: true,
      info: {
        width: videoEl.videoWidth,
        height: videoEl.videoHeight,
        deviceId: this.activeDeviceId,
        deviceLabel: this.activeDeviceLabel,
        trackCapabilities: this.activeCapabilities,
      },
    };
  }

  /** Stops all active tracks and detaches the video element immediately. */
  stop(): void {
    if (this.stream !== null) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
      this.stream = null;
    }
    if (this.videoEl !== null) {
      this.videoEl.srcObject = null;
      this.videoEl = null;
    }
    this.activeDeviceId = null;
    this.activeDeviceLabel = '';
    this.activeCapabilities = null;
  }

  /** Captures an un-mirrored PNG Blob at the video track's native resolution. */
  async capturePngSnapshot(): Promise<
    | { readonly ok: true; readonly snapshot: CameraSnapshotResult }
    | { readonly ok: false; readonly error: CameraErrorInfo }
  > {
    if (
      this.stream === null ||
      this.videoEl === null ||
      this.videoEl.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
      this.videoEl.videoWidth === 0 ||
      this.videoEl.videoHeight === 0
    ) {
      return {
        ok: false,
        error: {
          kind: 'capture_failed',
          message: 'Camera frame is not ready yet. Wait for the live preview and retry.',
        },
      };
    }

    const width = this.videoEl.videoWidth;
    const height = this.videoEl.videoHeight;
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (ctx === null) {
      return {
        ok: false,
        error: {
          kind: 'capture_failed',
          message: 'Could not create 2D canvas context for snapshot capture.',
        },
      };
    }

    // Un-mirrored raw frame draw preserves true physical left/right orientation.
    ctx.drawImage(this.videoEl, 0, 0, width, height);

    const blob = await new Promise<Blob | null>((resolve) => {
      canvas.toBlob(resolve, 'image/png');
    });
    if (blob === null) {
      return {
        ok: false,
        error: {
          kind: 'capture_failed',
          message: 'Browser failed to encode the captured frame as PNG.',
        },
      };
    }

    return {
      ok: true,
      snapshot: {
        blob,
        width,
        height,
        capturedAtIso: new Date().toISOString(),
        deviceLabel: this.activeDeviceLabel,
        trackCapabilities: this.activeCapabilities,
      },
    };
  }

  dispose(): void {
    this.stop();
    this.unwatchDeviceChanges();
  }
}
