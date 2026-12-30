import type { ImageFrame } from '../detection';

/**
 * Decodes a captured browser image into the RGBA ImageFrame contract.
 * The image remains local to the browser; this helper performs no network I/O.
 */
export async function decodeCapturedImage(
  imageSource: string,
  timestampMs: number,
): Promise<ImageFrame> {
  if (!imageSource.startsWith('data:image/')) {
    throw new Error('Captured image must be a browser-local data image.');
  }
  if (!Number.isFinite(timestampMs) || timestampMs < 0) {
    throw new Error('timestampMs must be a finite non-negative number.');
  }

  const image = new Image();
  image.decoding = 'async';
  image.src = imageSource;
  try {
    await image.decode();
  } catch {
    throw new Error('Could not decode the captured face image.');
  }

  const canvas = document.createElement('canvas');
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  if (!context || canvas.width <= 0 || canvas.height <= 0) {
    throw new Error('Could not create a pixel buffer for the captured image.');
  }
  context.drawImage(image, 0, 0);
  const pixels = context.getImageData(0, 0, canvas.width, canvas.height);
  return {
    width: pixels.width,
    height: pixels.height,
    data: pixels.data,
    timestampMs,
  };
}
