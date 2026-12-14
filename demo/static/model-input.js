import { clamp } from './geometry.js';
import { prepare } from './prepare.js';

const MAX_SIDE = 640;

/** Normalize rotation angle in degrees to [0, 360). */
export function normalizeRotation(degrees = 0) {
  const n = Number(degrees);
  if (!Number.isFinite(n)) return 0;
  return ((Math.round(n) % 360) + 360) % 360;
}

/** Output canvas dimensions after rotating a width × height crop by degrees. */
export function rotatedDimensions(width, height, degrees = 0) {
  const angle = normalizeRotation(degrees);
  if (angle === 0 || angle === 180) return { width, height };
  if (angle === 90 || angle === 270) return { width: height, height: width };
  const rad = (angle * Math.PI) / 180;
  const c = Math.abs(Math.cos(rad));
  const s = Math.abs(Math.sin(rad));
  return {
    width: Math.max(1, Math.ceil(width * c + height * s)),
    height: Math.max(1, Math.ceil(width * s + height * c)),
  };
}

/** The crop's pixels, prepared for the model: its tensor and the greyscale frame it shows. */
export function modelInput(bitmap, source, crop, options = {}) {
  const sx = clamp(Math.floor(crop.x * source.width), 0, source.width - 1);
  const sy = clamp(Math.floor(crop.y * source.height), 0, source.height - 1);
  const ex = clamp(Math.ceil((crop.x + crop.w) * source.width), sx + 1, source.width);
  const ey = clamp(Math.ceil((crop.y + crop.h) * source.height), sy + 1, source.height);
  const scale = Math.min(1, MAX_SIDE / Math.max(ex - sx, ey - sy));
  const srcW = Math.max(1, Math.round((ex - sx) * scale));
  const srcH = Math.max(1, Math.round((ey - sy) * scale));
  const angle = normalizeRotation(options.rotation ?? 0);
  const { width, height } = rotatedDimensions(srcW, srcH, angle);

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  context.imageSmoothingEnabled = true;
  context.imageSmoothingQuality = 'high';
  if (angle !== 0) {
    context.fillStyle = source.inkLight ? '#000' : '#fff';
    context.fillRect(0, 0, width, height);
    context.translate(width / 2, height / 2);
    context.rotate((angle * Math.PI) / 180);
    context.drawImage(bitmap, sx, sy, ex - sx, ey - sy, -srcW / 2, -srcH / 2, srcW, srcH);
  } else {
    context.drawImage(bitmap, sx, sy, ex - sx, ey - sy, 0, 0, width, height);
  }
  return prepare({ data: context.getImageData(0, 0, width, height).data, width, height }, options);
}
