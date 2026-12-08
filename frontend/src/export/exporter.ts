import {
  BufferTarget,
  CanvasSource,
  Mp4OutputFormat,
  Output,
  Quality,
} from 'mediabunny';
import {
  DEFAULT_DURATION_FRAMES,
  FPS,
  type ExportPassName,
  type ProjectState,
  type RenderPassMode,
} from '../types/project';
import type { FrameBuffer } from '../net/vrf1';
import { apiClient } from '../net/apiClient';
import type { ExportFrameSource } from '../viewport/sceneController';
import {
  computeInverseDepthQuantiles,
  type DepthQuantileStats,
} from '../viewport/shaders';
import {
  buildCameraJson,
  buildCutsOtio,
  buildPose2DJson,
  renderPose2DCanvas,
} from './projection';

export type ExportPassOption = ExportPassName | 'otio';

export interface ExportOptions {
  width: number;
  height: number;
  fps?: number;
  bitrateMbps?: number;
  passes: readonly ExportPassOption[];
  downloadInBrowser?: boolean;
  uploadToServer?: boolean;
  jobId?: string;
  storyboardCols?: number;
  storyboardRows?: number;
  signal?: AbortSignal;
}

export interface VideoEncoderSessionConfig {
  passName: string;
  filename: string;
  width: number;
  height: number;
  fps: number;
  totalFrames: number;
  bitrateBps: number;
}

export interface VideoEncoderSession {
  addFrame(
    canvas: HTMLCanvasElement | OffscreenCanvas,
    frameIndex: number,
    timestampSec: number,
    durationSec: number,
  ): Promise<void>;
  finalize(): Promise<Blob>;
  abort?(): Promise<void> | void;
}

export type VideoEncoderFactory = (
  config: VideoEncoderSessionConfig,
) => Promise<VideoEncoderSession> | VideoEncoderSession;

export type ExportUploader = (
  jobId: string,
  filename: string,
  blob: Blob,
  contentType: string,
) => Promise<unknown>;

export interface ExportProgress {
  pass: string;
  frame: number;
  totalFrames: number;
  completedSteps: number;
  totalSteps: number;
  percent: number;
  message: string;
}

export interface ExportArtifact {
  pass: ExportPassName;
  filename: string;
  contentType: string;
  blob: Blob;
  sizeBytes: number;
}

export interface DepthMetaDocument {
  schema_version: string;
  project_id: string;
  rev: number;
  fps: number;
  duration_frames: number;
  width: number;
  height: number;
  formula: string;
  near: number;
  far: number;
  p01: number;
  p99: number;
  min: number;
  max: number;
  sample_count: number;
}

export interface ExportDependencies {
  encoderFactory?: VideoEncoderFactory;
  uploader?: ExportUploader;
  onProgress?: (progress: ExportProgress) => void;
  buildStoryboard?: (args: {
    frameSource: ExportFrameSource;
    totalFrames: number;
    width: number;
    height: number;
    cols: number;
    rows: number;
  }) => Promise<Blob>;
  createCanvas?: (width: number, height: number) => HTMLCanvasElement;
  downloadFile?: (blob: Blob, filename: string) => void;
}

export interface ExportResult {
  ok: boolean;
  error?: string;
  artifacts: ExportArtifact[];
  uploaded: string[];
  entityIds?: Record<string, string>;
  depthMeta?: DepthMetaDocument;
  durationMs: number;
}

export interface WebCodecsCapability {
  supported: boolean;
  secureContext: boolean;
  reason?: string;
}

const VIDEO_RENDER_PASSES: ReadonlySet<ExportPassName> = new Set<ExportPassName>([
  'color_clay',
  'true_grey',
  'depth',
  'normal',
  'id_mask',
]);

const ALL_VIDEO_PASSES: ReadonlySet<ExportPassName> = new Set<ExportPassName>([
  'color_clay',
  'true_grey',
  'depth',
  'normal',
  'id_mask',
  'pose_2d',
]);

export function checkWebCodecsCapability(): WebCodecsCapability {
  const secureContext =
    typeof globalThis.isSecureContext === 'boolean' ? globalThis.isSecureContext : true;
  if (typeof globalThis.VideoEncoder === 'undefined') {
    return {
      supported: false,
      secureContext,
      reason: secureContext
        ? 'WebCodecs VideoEncoder is unavailable in this browser. Use Chromium/Chrome 94+, Edge 94+, or Safari 16.4+ on the host GPU.'
        : 'WebCodecs VideoEncoder requires a secure context (https:// or http://localhost).',
    };
  }
  return { supported: true, secureContext };
}

export function isWebCodecsAvailable(): boolean {
  return checkWebCodecsCapability().supported;
}

function defaultCreateCanvas(width: number, height: number): HTMLCanvasElement {
  if (typeof document === 'undefined' || typeof document.createElement !== 'function') {
    throw new Error('HTMLCanvasElement creation requires a browser DOM or injected createCanvas.');
  }
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

function ensureEvenDimension(value: number): number {
  const rounded = Math.max(2, Math.round(value));
  return rounded % 2 === 0 ? rounded : rounded + 1;
}

/**
 * Default browser WebCodecs H.264 (`avc`) MP4 encoder backed by `mediabunny`
 * (`Output` + `Mp4OutputFormat` + `BufferTarget` + `CanvasSource`).
 */
export function createMediabunnyEncoderFactory(
  createCanvas: (width: number, height: number) => HTMLCanvasElement = defaultCreateCanvas,
): VideoEncoderFactory {
  return async (config: VideoEncoderSessionConfig): Promise<VideoEncoderSession> => {
    const cap = checkWebCodecsCapability();
    if (!cap.supported) {
      throw new Error(
        cap.reason ?? 'WebCodecs VideoEncoder is unavailable in this environment.',
      );
    }

    const muxCanvas = createCanvas(config.width, config.height);
    const muxCtx = muxCanvas.getContext('2d');
    if (!muxCtx) {
      throw new Error(`Failed to acquire 2D canvas context for ${config.filename}`);
    }

    const target = new BufferTarget();
    const output = new Output({
      format: new Mp4OutputFormat({ fastStart: 'in-memory' }),
      target,
    });

    const source = new CanvasSource(muxCanvas, {
      codec: 'avc',
      quality: new Quality({
        bitrate: Math.max(500_000, Math.round(config.bitrateBps)),
        bitrateMode: 'variable',
      }),
      keyFrameInterval: 1.0,
      latencyMode: 'quality',
      hardwareAcceleration: 'no-preference',
    });

    output.addVideoTrack(source, {
      frameRate: config.fps,
      name: config.passName,
    });

    await output.start();

    let closed = false;
    return {
      async addFrame(canvas, frameIndex, timestampSec, durationSec) {
        if (canvas !== muxCanvas) {
          muxCtx.clearRect(0, 0, config.width, config.height);
          muxCtx.drawImage(canvas as CanvasImageSource, 0, 0, config.width, config.height);
        }
        const keyFrame = frameIndex === 0 || frameIndex % Math.max(1, config.fps) === 0;
        await source.add(timestampSec, durationSec, { keyFrame });
      },
      async finalize() {
        if (!closed) {
          closed = true;
          source.close();
        }
        await output.finalize();
        if (!target.buffer || target.buffer.byteLength === 0) {
          throw new Error(`Mediabunny finalized an empty MP4 buffer for ${config.filename}`);
        }
        return new Blob([target.buffer], { type: 'video/mp4' });
      },
      async abort() {
        if (!closed) {
          closed = true;
          try {
            source.close();
          } catch {
            // ignore
          }
          try {
            await output.cancel();
          } catch {
            // ignore
          }
        }
      },
    };
  };
}

/** Triggers a standard browser file download for an exported `Blob`. */
export function triggerBlobDownload(blob: Blob, filename: string): void {
  if (typeof document === 'undefined' || typeof URL === 'undefined' || !URL.createObjectURL) {
    return;
  }
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.style.display = 'none';
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

async function canvasToPngBlob(canvas: HTMLCanvasElement): Promise<Blob> {
  if (typeof canvas.toBlob === 'function') {
    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob((b) => resolve(b), 'image/png'),
    );
    if (blob) return blob;
  }
  throw new Error('Browser canvas.toBlob("image/png") returned null.');
}

async function buildDefaultStoryboard(
  args: {
    frameSource: ExportFrameSource;
    totalFrames: number;
    width: number;
    height: number;
    cols: number;
    rows: number;
  },
  createCanvas: (w: number, h: number) => HTMLCanvasElement,
): Promise<Blob> {
  const cols = Math.max(1, args.cols);
  const rows = Math.max(1, args.rows);
  const tileCount = Math.min(args.totalFrames, cols * rows);
  const tileW = Math.max(160, Math.round(Math.min(320, args.width / 2)));
  const tileH = Math.max(90, Math.round((tileW * args.height) / Math.max(1, args.width)));
  const pad = 6;
  const headerH = 18;

  const sheetW = cols * tileW + (cols + 1) * pad;
  const sheetH = rows * (tileH + headerH) + (rows + 1) * pad;
  const sheet = createCanvas(sheetW, sheetH);
  const ctx = sheet.getContext('2d');
  if (!ctx) {
    throw new Error('Unable to create 2D context for storyboard.png');
  }

  ctx.fillStyle = '#09090b';
  ctx.fillRect(0, 0, sheetW, sheetH);
  ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';

  for (let i = 0; i < tileCount; i++) {
    const f =
      tileCount === 1
        ? 0
        : Math.min(
            args.totalFrames - 1,
            Math.round((i * (args.totalFrames - 1)) / (tileCount - 1)),
          );
    const frameCanvas = args.frameSource.renderFrameForExport(f, 'color_clay', tileW, tileH);
    const col = i % cols;
    const row = Math.floor(i / cols);
    const x = pad + col * (tileW + pad);
    const y = pad + row * (tileH + headerH + pad);

    ctx.fillStyle = '#18181b';
    ctx.fillRect(x, y, tileW, headerH);
    ctx.fillStyle = '#e4e4e7';
    ctx.fillText(`f${String(f).padStart(3, '0')} (${(f / FPS).toFixed(2)}s)`, x + 6, y + 12);
    ctx.drawImage(frameCanvas as CanvasImageSource, x, y + headerH, tileW, tileH);
  }

  return canvasToPngBlob(sheet);
}

function normalizePasses(raw: readonly ExportPassOption[]): ExportPassName[] {
  const seen = new Set<ExportPassName>();
  const out: ExportPassName[] = [];
  for (const item of raw) {
    const normalized: ExportPassName = item === 'otio' ? 'cuts_otio' : item;
    if (!seen.has(normalized)) {
      seen.add(normalized);
      out.push(normalized);
    }
  }
  return out;
}

function jsonBlob(data: unknown): Blob {
  return new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
}

function aggregateDepthStats(
  frameStats: readonly DepthQuantileStats[],
  near: number,
  far: number,
): { p01: number; p99: number; min: number; max: number; sampleCount: number } {
  const valid = frameStats.filter((s) => s.sampleCount > 0);
  if (valid.length === 0) {
    return { p01: 0, p99: 0, min: 0, max: 0, sampleCount: 0 };
  }

  let globalMin = Number.POSITIVE_INFINITY;
  let globalMax = 0;
  let totalSamples = 0;
  const p01Samples: number[] = [];
  const p99Samples: number[] = [];

  for (const s of valid) {
    if (s.min < globalMin) globalMin = s.min;
    if (s.max > globalMax) globalMax = s.max;
    totalSamples += s.sampleCount;
    p01Samples.push(s.p01);
    p99Samples.push(s.p99);
  }

  const lowerQ = computeInverseDepthQuantiles(p01Samples, near, far, {
    excludeZeroBackground: false,
  });
  const upperQ = computeInverseDepthQuantiles(p99Samples, near, far, {
    excludeZeroBackground: false,
  });

  return {
    p01: lowerQ.p01,
    p99: upperQ.p99,
    min: Number.isFinite(globalMin) ? globalMin : 0,
    max: globalMax,
    sampleCount: totalSamples,
  };
}

function checkAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw new Error('Export canceled by user.');
  }
}

/**
 * Deterministically steps `frame = 0 .. duration_frames - 1` at `24 FPS`
 * for every requested pass, muxing H.264 `.mp4` streams via WebCodecs + `mediabunny`
 * (or an injected mock `VideoEncoderFactory`), emitting sidecar metadata JSON/OTIO/PNG files,
 * and optionally downloading in browser and/or uploading via `POST /api/exports/{job_id}/upload`.
 *
 * Never rejects with an unhandled exception on missing WebCodecs `VideoEncoder` — instead
 * returns `{ ok: false, error, artifacts, uploaded, durationMs }`.
 */
export async function runMultiPassExport(
  options: ExportOptions,
  frameSource: ExportFrameSource,
  project: ProjectState,
  frameBuffer: FrameBuffer,
  deps: ExportDependencies = {},
): Promise<ExportResult> {
  const startedAt = Date.now();
  const resolvedJobId = options.jobId?.trim() || `local_${project.id}_${Date.now()}`;
  const artifacts: ExportArtifact[] = [];
  const uploaded: string[] = [];
  let entityIds: Record<string, string> | undefined;
  let depthMeta: DepthMetaDocument | undefined;

  const passes = normalizePasses(options.passes);
  if (passes.length === 0) {
    return {
      ok: false,
      error: 'No export passes selected.',
      artifacts,
      uploaded,
      durationMs: Date.now() - startedAt,
    };
  }

  const width = ensureEvenDimension(options.width || 1280);
  const height = ensureEvenDimension(options.height || 720);
  const fps = Math.max(1, Math.round(options.fps ?? project.fps ?? FPS));
  const totalFrames = Math.max(1, Math.round(project.duration_frames || DEFAULT_DURATION_FRAMES));
  const frameDurationSec = 1 / fps;
  const bitrateBps = Math.max(0.5, options.bitrateMbps ?? 6) * 1_000_000;
  const createCanvas = deps.createCanvas ?? defaultCreateCanvas;
  const downloadFile = deps.downloadFile ?? triggerBlobDownload;
  const uploader: ExportUploader =
    deps.uploader ??
    ((jobId, filename, blob, contentType) =>
      apiClient.uploadExportArtifact(jobId, filename, blob, contentType));

  const needsVideoEncoder = passes.some((p) => ALL_VIDEO_PASSES.has(p));
  if (needsVideoEncoder && !deps.encoderFactory) {
    const cap = checkWebCodecsCapability();
    if (!cap.supported) {
      return {
        ok: false,
        error:
          cap.reason ??
          'WebCodecs VideoEncoder is unavailable in this browser. Please open VideoRef3D in a Chromium/WebCodecs-capable host browser.',
        artifacts,
        uploaded,
        durationMs: Date.now() - startedAt,
      };
    }
  }

  const encoderFactory = deps.encoderFactory ?? createMediabunnyEncoderFactory(createCanvas);

  const totalSteps = passes.reduce(
    (sum, p) => sum + (ALL_VIDEO_PASSES.has(p) ? totalFrames : 1),
    0,
  );
  let completedSteps = 0;

  const emitProgress = (pass: string, frame: number, passTotal: number, message: string) => {
    deps.onProgress?.({
      pass,
      frame,
      totalFrames: passTotal,
      completedSteps,
      totalSteps,
      percent: totalSteps > 0 ? Math.min(100, Math.round((completedSteps / totalSteps) * 100)) : 100,
      message,
    });
  };

  const recordArtifact = async (
    pass: ExportPassName,
    filename: string,
    blob: Blob,
    contentType: string,
  ) => {
    artifacts.push({ pass, filename, contentType, blob, sizeBytes: blob.size });
    if (options.downloadInBrowser) {
      downloadFile(blob, filename);
    }
    if (options.uploadToServer) {
      await uploader(resolvedJobId, filename, blob, contentType);
      uploaded.push(filename);
    }
  };

  try {
    for (const pass of passes) {
      checkAborted(options.signal);

      if (VIDEO_RENDER_PASSES.has(pass)) {
        const renderMode = pass as RenderPassMode;
        const filename = `${pass}.mp4`;
        let lockedNear = 0.25;
        let lockedFar = 25.0;
        const perFrameDepthStats: DepthQuantileStats[] = [];

        if (pass === 'depth') {
          let minNear = Number.POSITIVE_INFINITY;
          let maxFar = 0;
          for (let f = 0; f < totalFrames; f++) {
            const r = frameSource.getDepthRange(f);
            if (Number.isFinite(r.near) && r.near > 0) minNear = Math.min(minNear, r.near);
            if (Number.isFinite(r.far) && r.far > 0) maxFar = Math.max(maxFar, r.far);
          }
          lockedNear = Number.isFinite(minNear) ? Math.max(0.05, minNear) : 0.25;
          lockedFar = maxFar > lockedNear ? maxFar : lockedNear + 5.0;
          frameSource.setExportDepthRange(lockedNear, lockedFar);
        }

        const session = await encoderFactory({
          passName: pass,
          filename,
          width,
          height,
          fps,
          totalFrames,
          bitrateBps,
        });

        try {
          for (let f = 0; f < totalFrames; f++) {
            checkAborted(options.signal);
            const canvas = frameSource.renderFrameForExport(f, renderMode, width, height);
            if (pass === 'depth') {
              const st = frameSource.getLastDepthStats();
              if (st) perFrameDepthStats.push(st);
            }
            await session.addFrame(canvas, f, f * frameDurationSec, frameDurationSec);
            completedSteps += 1;
            if (f === 0 || f === totalFrames - 1 || f % 6 === 0) {
              emitProgress(pass, f + 1, totalFrames, `Encoding ${filename} (${f + 1}/${totalFrames})`);
            }
          }

          emitProgress(pass, totalFrames, totalFrames, `Finalizing ${filename}...`);
          const mp4Blob = await session.finalize();
          await recordArtifact(pass, filename, mp4Blob, 'video/mp4');
        } catch (err) {
          await session.abort?.();
          throw err;
        } finally {
          if (pass === 'depth') {
            frameSource.setExportDepthRange(null, null);
          }
        }

        if (pass === 'depth') {
          const agg = aggregateDepthStats(perFrameDepthStats, lockedNear, lockedFar);
          depthMeta = {
            schema_version: project.schema_version,
            project_id: project.id,
            rev: project.rev,
            fps,
            duration_frames: totalFrames,
            width,
            height,
            formula: 'clamp((1/z - 1/far) / (1/near - 1/far), 0, 1)',
            near: lockedNear,
            far: lockedFar,
            p01: agg.p01,
            p99: agg.p99,
            min: agg.min,
            max: agg.max,
            sample_count: agg.sampleCount,
          };
          await recordArtifact('depth', 'depth_meta.json', jsonBlob(depthMeta), 'application/json');
        } else if (pass === 'id_mask') {
          entityIds = frameSource.getEntityIdMap();
          const idMeta = {
            schema_version: project.schema_version,
            project_id: project.id,
            rev: project.rev,
            fps,
            duration_frames: totalFrames,
            width,
            height,
            background: '#000000',
            antialiased: false,
            entity_ids: entityIds,
          };
          await recordArtifact('id_mask', 'id_mask_meta.json', jsonBlob(idMeta), 'application/json');
        }
        continue;
      }

      if (pass === 'pose_2d') {
        const poseDoc = buildPose2DJson(project, frameBuffer, width, height);
        const poseCanvas = createCanvas(width, height);
        const session = await encoderFactory({
          passName: 'pose_2d',
          filename: 'pose_2d.mp4',
          width,
          height,
          fps,
          totalFrames,
          bitrateBps,
        });

        try {
          for (let f = 0; f < totalFrames; f++) {
            checkAborted(options.signal);
            renderPose2DCanvas(poseDoc.frames[f], width, height, poseCanvas);
            await session.addFrame(poseCanvas, f, f * frameDurationSec, frameDurationSec);
            completedSteps += 1;
            if (f === 0 || f === totalFrames - 1 || f % 6 === 0) {
              emitProgress('pose_2d', f + 1, totalFrames, `Encoding pose_2d.mp4 (${f + 1}/${totalFrames})`);
            }
          }
          const mp4Blob = await session.finalize();
          await recordArtifact('pose_2d', 'pose_2d.mp4', mp4Blob, 'video/mp4');
        } catch (err) {
          await session.abort?.();
          throw err;
        }

        await recordArtifact('pose_2d', 'pose_2d.json', jsonBlob(poseDoc), 'application/json');
        continue;
      }

      if (pass === 'camera_json') {
        emitProgress('camera_json', 1, 1, 'Writing camera.json...');
        const camDoc = buildCameraJson(project, frameBuffer, width, height);
        await recordArtifact('camera_json', 'camera.json', jsonBlob(camDoc), 'application/json');
        completedSteps += 1;
        continue;
      }

      if (pass === 'cuts_otio') {
        emitProgress('cuts_otio', 1, 1, 'Writing cuts.otio...');
        const otioDoc = buildCutsOtio(project);
        await recordArtifact('cuts_otio', 'cuts.otio', jsonBlob(otioDoc), 'application/json');
        completedSteps += 1;
        continue;
      }

      if (pass === 'project_json') {
        emitProgress('project_json', 1, 1, 'Writing project.vref.json...');
        await recordArtifact('project_json', 'project.vref.json', jsonBlob(project), 'application/json');
        completedSteps += 1;
        continue;
      }

      if (pass === 'storyboard') {
        emitProgress('storyboard', 1, 1, 'Compositing storyboard.png...');
        const cols = options.storyboardCols ?? 4;
        const rows = options.storyboardRows ?? 3;
        const pngBlob = deps.buildStoryboard
          ? await deps.buildStoryboard({ frameSource, totalFrames, width, height, cols, rows })
          : await buildDefaultStoryboard(
              { frameSource, totalFrames, width, height, cols, rows },
              createCanvas,
            );
        await recordArtifact('storyboard', 'storyboard.png', pngBlob, 'image/png');
        completedSteps += 1;
        continue;
      }
    }

    emitProgress('done', totalFrames, totalFrames, `Exported ${artifacts.length} file(s).`);
    return {
      ok: true,
      artifacts,
      uploaded,
      entityIds,
      depthMeta,
      durationMs: Date.now() - startedAt,
    };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return {
      ok: false,
      error: message,
      artifacts,
      uploaded,
      entityIds,
      depthMeta,
      durationMs: Date.now() - startedAt,
    };
  }
}
