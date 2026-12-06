import React, { useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FileJson,
  Film,
  Image as ImageIcon,
  Loader2,
  Square,
  Upload,
} from 'lucide-react';
import type { ExportPassName, ProjectState } from '../types/project';
import {
  checkWebCodecsCapability,
  triggerBlobDownload,
  type ExportProgress,
  type ExportResult,
} from '../export/exporter';
import { formatBytes } from './studioHelpers';

export interface ExportPanelProps {
  project: ProjectState;
  isExporting: boolean;
  progress: ExportProgress | null;
  lastResult: ExportResult | null;
  onStartExport: (config: {
    width: number;
    height: number;
    bitrateMbps: number;
    passes: ExportPassName[];
    downloadInBrowser: boolean;
    uploadToServer: boolean;
    jobId?: string;
  }) => void;
  onCancelExport: () => void;
}

const RESOLUTION_PRESETS = [
  { label: '720p HD (1280×720)', width: 1280, height: 720 },
  { label: '1080p FHD (1920×1080)', width: 1920, height: 1080 },
  { label: '480p Fast (854×480)', width: 854, height: 480 },
] as const;

const PASS_CATALOG: readonly {
  id: ExportPassName;
  label: string;
  outputs: string;
  hint: string;
  kind: 'video' | 'meta' | 'image';
}[] = [
  {
    id: 'color_clay',
    label: 'Color Clay',
    outputs: 'color_clay.mp4',
    hint: 'Default Matcap actor colors + +Z visor strip',
    kind: 'video',
  },
  {
    id: 'true_grey',
    label: 'True Grey',
    outputs: 'true_grey.mp4',
    hint: 'Neutral 50% diffuse grey, zero specular/AO',
    kind: 'video',
  },
  {
    id: 'depth',
    label: 'Inverse Depth (1/z)',
    outputs: 'depth.mp4 + depth_meta.json',
    hint: 'Global locked near/far + p01/p99 quantiles',
    kind: 'video',
  },
  {
    id: 'normal',
    label: 'Camera Normal',
    outputs: 'normal.mp4',
    hint: 'Camera-space RGB normals',
    kind: 'video',
  },
  {
    id: 'id_mask',
    label: 'Entity ID Mask',
    outputs: 'id_mask.mp4 + id_mask_meta.json',
    hint: 'Un-antialiased flat instance IDs (no halo)',
    kind: 'video',
  },
  {
    id: 'pose_2d',
    label: '2D Skeleton Pose',
    outputs: 'pose_2d.mp4 + pose_2d.json',
    hint: 'Exact 3D worldJointPos projection (<0.001 px)',
    kind: 'video',
  },
  {
    id: 'camera_json',
    label: 'Camera Matrices',
    outputs: 'camera.json',
    hint: 'Per-frame OpenCV K intrinsics & 4×4 w2c',
    kind: 'meta',
  },
  {
    id: 'storyboard',
    label: 'Storyboard Grid',
    outputs: 'storyboard.png',
    hint: '4×3 keyframe contact sheet',
    kind: 'image',
  },
  {
    id: 'cuts_otio',
    label: 'OpenTimelineIO Cuts',
    outputs: 'cuts.otio',
    hint: 'Timeline.1 @ 24fps shot cuts',
    kind: 'meta',
  },
  {
    id: 'project_json',
    label: 'Project State',
    outputs: 'project.vref.json',
    hint: 'Reproducible source-of-truth snapshot',
    kind: 'meta',
  },
];

export const ExportPanel: React.FC<ExportPanelProps> = ({
  project,
  isExporting,
  progress,
  lastResult,
  onStartExport,
  onCancelExport,
}) => {
  const [resKey, setResKey] = useState('1280x720');
  const [bitrateMbps, setBitrateMbps] = useState(6);
  const [selectedPasses, setSelectedPasses] = useState<Set<ExportPassName>>(
    () => new Set<ExportPassName>(['color_clay']),
  );
  const [downloadInBrowser, setDownloadInBrowser] = useState(true);
  const [uploadToServer, setUploadToServer] = useState(false);
  const [jobId, setJobId] = useState('');

  const capability = useMemo(() => checkWebCodecsCapability(), []);

  const currentRes = useMemo(() => {
    const found = RESOLUTION_PRESETS.find((r) => `${r.width}x${r.height}` === resKey);
    return found ?? RESOLUTION_PRESETS[0];
  }, [resKey]);

  const togglePass = (id: ExportPassName) => {
    setSelectedPasses((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const selectAllPasses = () =>
    setSelectedPasses(new Set(PASS_CATALOG.map((p) => p.id)));

  const selectDefaultPasses = () =>
    setSelectedPasses(new Set<ExportPassName>(['color_clay']));

  const handleRun = () => {
    const passes = PASS_CATALOG.filter((p) => selectedPasses.has(p.id)).map((p) => p.id);
    if (passes.length === 0) return;
    onStartExport({
      width: currentRes.width,
      height: currentRes.height,
      bitrateMbps,
      passes,
      downloadInBrowser,
      uploadToServer,
      jobId: jobId.trim() || undefined,
    });
  };

  return (
    <aside className="w-[332px] shrink-0 bg-zinc-950 border-l border-zinc-800 flex flex-col min-h-0 overflow-hidden">
      <div className="px-3 py-2 border-b border-zinc-800 bg-zinc-900/60 flex items-center justify-between">
        <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-200 flex items-center gap-1.5">
          <Download className="w-3.5 h-3.5 text-emerald-400" />
          WebCodecs Multi-Pass Export
        </span>
        <span className="text-[10px] font-mono text-zinc-400 tabular-timecode">
          {project.duration_frames}f @ {project.fps}fps
        </span>
      </div>

      <div className="flex-1 overflow-y-auto p-3 space-y-3 min-h-0">
        {/* WebCodecs capability banner */}
        <div
          className={`p-2 rounded border text-[11px] flex items-start gap-2 ${
            capability.supported
              ? 'border-emerald-500/35 bg-emerald-950/20 text-emerald-200'
              : 'border-amber-500/45 bg-amber-950/25 text-amber-200'
          }`}
        >
          {capability.supported ? (
            <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
          ) : (
            <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
          )}
          <div className="leading-snug">
            <div className="font-semibold">
              {capability.supported
                ? 'WebCodecs H.264 Ready (Mediabunny)'
                : 'WebCodecs VideoEncoder Unavailable'}
            </div>
            <div className="text-[10px] opacity-85 mt-0.5">
              {capability.supported
                ? 'Zero-FFmpeg deterministic MP4 muxing via host GPU VideoEncoder.'
                : capability.reason}
            </div>
          </div>
        </div>

        {/* Resolution preset */}
        <div className="space-y-1">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
            Resolution
          </span>
          <select
            disabled={isExporting}
            value={resKey}
            onChange={(e) => setResKey(e.target.value)}
            className="w-full h-7 px-2 text-xs bg-zinc-900 border border-zinc-800 rounded text-zinc-100"
          >
            {RESOLUTION_PRESETS.map((r) => (
              <option key={r.label} value={`${r.width}x${r.height}`}>
                {r.label}
              </option>
            ))}
          </select>
        </div>

        {/* Bitrate slider */}
        <label className="block space-y-1">
          <div className="flex items-center justify-between text-[10px] text-zinc-400">
            <span className="font-semibold uppercase tracking-wider">H.264 Bitrate</span>
            <span className="font-mono text-zinc-200 tabular-timecode">{bitrateMbps} Mbps</span>
          </div>
          <input
            type="range"
            min={2}
            max={20}
            step={1}
            disabled={isExporting}
            value={bitrateMbps}
            onChange={(e) => setBitrateMbps(Number(e.target.value))}
            className="w-full studio-slider"
          />
        </label>

        {/* Pass checkboxes */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
              Passes ({selectedPasses.size}/{PASS_CATALOG.length})
            </span>
            <div className="flex items-center gap-1.5 text-[10px]">
              <button
                type="button"
                disabled={isExporting}
                onClick={selectDefaultPasses}
                className="text-zinc-400 hover:text-zinc-200"
              >
                default
              </button>
              <span className="text-zinc-700">|</span>
              <button
                type="button"
                disabled={isExporting}
                onClick={selectAllPasses}
                className="text-blue-400 hover:text-blue-300"
              >
                select all
              </button>
            </div>
          </div>

          <div className="space-y-1">
            {PASS_CATALOG.map((pass) => {
              const checked = selectedPasses.has(pass.id);
              return (
                <label
                  key={pass.id}
                  className={`flex items-start gap-2 p-1.5 rounded border cursor-pointer transition-colors ${
                    checked
                      ? 'bg-blue-500/10 border-blue-500/45'
                      : 'bg-zinc-900/40 border-zinc-800/80 hover:bg-zinc-900'
                  }`}
                >
                  <input
                    type="checkbox"
                    disabled={isExporting}
                    checked={checked}
                    onChange={() => togglePass(pass.id)}
                    className="mt-0.5 accent-blue-500"
                  />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-1 text-[11px] font-medium text-zinc-100">
                      {pass.kind === 'video' ? (
                        <Film className="w-3 h-3 text-blue-400 shrink-0" />
                      ) : pass.kind === 'image' ? (
                        <ImageIcon className="w-3 h-3 text-emerald-400 shrink-0" />
                      ) : (
                        <FileJson className="w-3 h-3 text-amber-400 shrink-0" />
                      )}
                      <span>{pass.label}</span>
                    </div>
                    <div className="text-[9px] font-mono text-zinc-400 truncate">
                      {pass.outputs}
                    </div>
                    <div className="text-[9px] text-zinc-500 leading-tight">{pass.hint}</div>
                  </div>
                </label>
              );
            })}
          </div>
        </div>

        {/* Output destination */}
        <div className="pt-2 border-t border-zinc-800 space-y-1.5">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
            Destination
          </span>
          <label className="flex items-center gap-2 text-[11px] text-zinc-300 cursor-pointer">
            <input
              type="checkbox"
              disabled={isExporting}
              checked={downloadInBrowser}
              onChange={(e) => setDownloadInBrowser(e.target.checked)}
              className="accent-blue-500"
            />
            <Download className="w-3 h-3 text-zinc-400" />
            Trigger browser download
          </label>
          <label className="flex items-center gap-2 text-[11px] text-zinc-300 cursor-pointer">
            <input
              type="checkbox"
              disabled={isExporting}
              checked={uploadToServer}
              onChange={(e) => setUploadToServer(e.target.checked)}
              className="accent-emerald-500"
            />
            <Upload className="w-3 h-3 text-zinc-400" />
            Upload to server <code>exports/</code>
          </label>
          {uploadToServer && (
            <input
              type="text"
              disabled={isExporting}
              value={jobId}
              onChange={(e) => setJobId(e.target.value)}
              placeholder="Optional job_id (auto-generated if blank)"
              className="w-full h-6 px-2 text-[10px] font-mono bg-zinc-900 border border-zinc-800 rounded text-zinc-200"
            />
          )}
        </div>

        {/* Action Button */}
        <div className="pt-1 flex items-center gap-2">
          <button
            type="button"
            disabled={isExporting || selectedPasses.size === 0}
            onClick={handleRun}
            className="flex-1 h-8 rounded bg-emerald-600 hover:bg-emerald-500 disabled:bg-zinc-800 disabled:text-zinc-500 text-white text-xs font-semibold flex items-center justify-center gap-1.5 transition-colors"
          >
            {isExporting ? (
              <>
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                <span>Exporting {progress?.percent ?? 0}%</span>
              </>
            ) : (
              <>
                <Download className="w-3.5 h-3.5" />
                <span>Export {selectedPasses.size} Pass(es)</span>
              </>
            )}
          </button>
          {isExporting && (
            <button
              type="button"
              onClick={onCancelExport}
              className="h-8 px-2.5 rounded bg-red-950 hover:bg-red-900 border border-red-500/50 text-red-200 text-xs flex items-center gap-1"
              title="Cancel export"
            >
              <Square className="w-3 h-3" />
              Stop
            </button>
          )}
        </div>

        {/* Progress bar */}
        {progress && (isExporting || progress.percent > 0) && (
          <div className="space-y-1 p-2 rounded bg-zinc-900/70 border border-zinc-800">
            <div className="flex items-center justify-between text-[10px] text-zinc-300">
              <span className="truncate">{progress.message}</span>
              <span className="font-mono tabular-timecode shrink-0 ml-2">{progress.percent}%</span>
            </div>
            <div className="h-1.5 rounded-full bg-zinc-800 overflow-hidden">
              <div
                style={{ width: `${progress.percent}%` }}
                className="h-full bg-emerald-500 transition-[width] duration-150"
              />
            </div>
          </div>
        )}

        {/* Result & per-file download list */}
        {lastResult && (
          <div className="space-y-1.5 pt-2 border-t border-zinc-800">
            {lastResult.ok ? (
              <div className="text-[11px] text-emerald-300 flex items-center justify-between">
                <span className="font-medium">
                  Done ({lastResult.artifacts.length} files)
                </span>
                <span className="text-[10px] font-mono text-zinc-400 tabular-timecode">
                  {(lastResult.durationMs / 1000).toFixed(2)}s
                </span>
              </div>
            ) : (
              <div className="p-2 rounded border border-red-500/40 bg-red-950/25 text-[11px] text-red-200 break-words">
                {lastResult.error || 'Export failed.'}
              </div>
            )}

            {lastResult.depthMeta && (
              <div className="text-[9px] font-mono text-zinc-400 bg-zinc-900/60 border border-zinc-800 rounded px-2 py-1 tabular-timecode">
                depth 1/z: near={lastResult.depthMeta.near.toFixed(2)}m far=
                {lastResult.depthMeta.far.toFixed(2)}m p01={lastResult.depthMeta.p01.toFixed(3)} p99=
                {lastResult.depthMeta.p99.toFixed(3)}
              </div>
            )}

            {lastResult.artifacts.length > 0 && (
              <div className="space-y-1">
                {lastResult.artifacts.map((art) => (
                  <div
                    key={art.filename}
                    className="flex items-center justify-between gap-2 px-2 py-1 rounded bg-zinc-900 border border-zinc-800 text-[10px]"
                  >
                    <div className="min-w-0">
                      <div className="font-mono text-zinc-200 truncate">{art.filename}</div>
                      <div className="text-[9px] text-zinc-500 tabular-timecode">
                        {formatBytes(art.sizeBytes)}
                        {lastResult.uploaded.includes(art.filename) ? ' · uploaded' : ''}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => triggerBlobDownload(art.blob, art.filename)}
                      className="px-2 py-0.5 rounded bg-zinc-800 hover:bg-zinc-700 text-zinc-200 shrink-0 flex items-center gap-1"
                    >
                      <Download className="w-2.5 h-2.5" />
                      Save
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  );
};
