export interface CameraSessionOptions {
  readonly video: HTMLVideoElement;
  readonly onStatus?: (message: string) => void;
}

export interface CameraSession {
  readonly stream: MediaStream;
  stop(): void;
}

export async function startCameraSession(
  options: CameraSessionOptions,
): Promise<CameraSession> {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error(
      'Camera access is unavailable. Open CubeGuide in a supported browser over HTTPS or localhost.',
    );
  }

  options.onStatus?.('Requesting camera permission…');
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: {
      facingMode: { ideal: 'environment' },
      width: { ideal: 1280 },
      height: { ideal: 720 },
      frameRate: { ideal: 30, max: 30 },
    },
  });

  options.video.srcObject = stream;
  options.video.muted = true;
  options.video.playsInline = true;

  try {
    await options.video.play();
  } catch (error) {
    stream.getTracks().forEach((track) => track.stop());
    options.video.srcObject = null;
    throw error;
  }

  options.onStatus?.('Camera ready');
  let stopped = false;

  return {
    stream,
    stop(): void {
      if (stopped) return;
      stopped = true;
      stream.getTracks().forEach((track) => track.stop());
      options.video.pause();
      options.video.srcObject = null;
      options.onStatus?.('Camera stopped');
    },
  };
}

export function describeCameraError(error: unknown): string {
  if (error instanceof DOMException) {
    if (error.name === 'NotAllowedError' || error.name === 'SecurityError') {
      return 'Camera permission was blocked. Allow camera access in your browser and try again.';
    }
    if (error.name === 'NotFoundError' || error.name === 'DevicesNotFoundError') {
      return 'No camera was found. Connect a camera and try again.';
    }
    if (error.name === 'NotReadableError' || error.name === 'TrackStartError') {
      return 'The camera is busy or unavailable. Close other apps using it and retry.';
    }
  }
  return error instanceof Error ? error.message : 'Could not start the camera. Please try again.';
}
