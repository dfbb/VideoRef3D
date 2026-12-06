import React, { useMemo, useRef, useState } from 'react';
import { Activity, Plus, Trash2, X } from 'lucide-react';
import type {
  BezierKeyframe,
  CameraCurveChannel,
  ProjectState,
  ShotSpec,
} from '../types/project';
import type { FrameBuffer } from '../net/vrf1';
import { isPathLocked } from '../store/studioStore';
import {
  CAMERA_CURVE_CHANNELS,
  createDefaultCameraCurve,
  sampleBezierChannel,
  type DispatchPatchFn,
} from './studioHelpers';

export interface BezierEditorProps {
  project: ProjectState;
  shot: ShotSpec | null;
  frame: number;
  frameBuffer: FrameBuffer;
  onSetFrame: (frame: number) => void;
  onDispatchPatch: DispatchPatchFn;
  onClose: () => void;
}

type HandleDrag = {
  keyIdx: number;
  part: 'point' | 'in' | 'out';
};

const SVG_W = 860;
const SVG_H = 148;
const PAD_L = 44;
const PAD_R = 16;
const PAD_T = 12;
const PAD_B = 20;

export const BezierEditor: React.FC<BezierEditorProps> = ({
  project,
  shot,
  frame,
  frameBuffer,
  onSetFrame,
  onDispatchPatch,
  onClose,
}) => {
  const [channel, setChannel] = useState<CameraCurveChannel>('pos_x');
  const [selectedKeyIdx, setSelectedKeyIdx] = useState<number | null>(null);
  const [drag, setDrag] = useState<HandleDrag | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const channelMeta = useMemo(
    () => CAMERA_CURVE_CHANNELS.find((c) => c.key === channel) ?? CAMERA_CURVE_CHANNELS[0],
    [channel],
  );

  const curve = shot ? project.camera_curves[shot.id] : undefined;
  const keys: BezierKeyframe[] = useMemo(() => {
    if (!curve) return [];
    return [...(curve[channel] ?? [])].sort((a, b) => a.frame - b.frame);
  }, [curve, channel]);

  const fStart = shot?.frames.start ?? 0;
  const fEnd = Math.max(fStart + 1, (shot?.frames.end ?? project.duration_frames) - 1);
  const locked = shot ? isPathLocked(`shot.${shot.id}`, project.locks) : true;

  const { vMin, vMax } = useMemo(() => {
    if (keys.length === 0) return { vMin: channelMeta.min, vMax: channelMeta.max };
    let lo = Number.POSITIVE_INFINITY;
    let hi = Number.NEGATIVE_INFINITY;
    for (const k of keys) {
      lo = Math.min(lo, k.value, k.value + k.in_tangent[1], k.value + k.out_tangent[1]);
      hi = Math.max(hi, k.value, k.value + k.in_tangent[1], k.value + k.out_tangent[1]);
    }
    const span = Math.max(1.0, hi - lo);
    const pad = span * 0.25;
    return { vMin: lo - pad, vMax: hi + pad };
  }, [keys, channelMeta]);

  const plotW = SVG_W - PAD_L - PAD_R;
  const plotH = SVG_H - PAD_T - PAD_B;

  const xOf = (f: number) => PAD_L + ((f - fStart) / Math.max(1, fEnd - fStart)) * plotW;
  const yOf = (v: number) => PAD_T + (1 - (v - vMin) / Math.max(1e-4, vMax - vMin)) * plotH;

  const clientToDomain = (clientX: number, clientY: number): { f: number; v: number } => {
    const svg = svgRef.current;
    if (!svg) return { f: fStart, v: 0 };
    const rect = svg.getBoundingClientRect();
    const sx = ((clientX - rect.left) / Math.max(1, rect.width)) * SVG_W;
    const sy = ((clientY - rect.top) / Math.max(1, rect.height)) * SVG_H;
    const f = fStart + ((sx - PAD_L) / plotW) * (fEnd - fStart);
    const v = vMin + (1 - (sy - PAD_T) / plotH) * (vMax - vMin);
    return { f, v };
  };

  const commitChannel = (nextKeys: BezierKeyframe[], throttled = false) => {
    if (!shot || locked) return;
    const sorted = [...nextKeys].sort((a, b) => a.frame - b.frame);
    onDispatchPatch(
      [{ op: 'replace', path: `camera_curve.${shot.id}.${channel}`, value: sorted }],
      {
        coalesceKey: `bezier:${shot.id}:${channel}`,
        reason: `Edit Bezier ${shot.id}.${channel}`,
        throttled,
      },
    );
  };

  const handleInitCurve = () => {
    if (!shot || locked) return;
    const created = createDefaultCameraCurve(shot, project, frameBuffer);
    onDispatchPatch(
      [
        { op: 'set', path: `camera_curve.${shot.id}`, value: created },
        { op: 'replace', path: `shot.${shot.id}.use_curve`, value: true },
      ],
      { reason: `Initialize Bezier curve for ${shot.id}` },
    );
  };

  const pathD = useMemo(() => {
    if (keys.length === 0) return '';
    if (keys.length === 1) {
      const y = yOf(keys[0].value);
      return `M ${xOf(fStart)} ${y} L ${xOf(fEnd)} ${y}`;
    }
    const parts: string[] = [`M ${xOf(keys[0].frame).toFixed(2)} ${yOf(keys[0].value).toFixed(2)}`];
    for (let i = 0; i < keys.length - 1; i++) {
      const k0 = keys[i];
      const k1 = keys[i + 1];
      const span = Math.max(1e-3, k1.frame - k0.frame);
      const cp1x = xOf(k0.frame + Math.max(0, Math.min(span, k0.out_tangent[0])));
      const cp1y = yOf(k0.value + k0.out_tangent[1]);
      const cp2x = xOf(k1.frame + Math.min(0, Math.max(-span, k1.in_tangent[0])));
      const cp2y = yOf(k1.value + k1.in_tangent[1]);
      parts.push(
        `C ${cp1x.toFixed(2)} ${cp1y.toFixed(2)}, ${cp2x.toFixed(2)} ${cp2y.toFixed(2)}, ${xOf(k1.frame).toFixed(2)} ${yOf(k1.value).toFixed(2)}`,
      );
    }
    return parts.join(' ');
  }, [keys, fStart, fEnd, vMin, vMax]);

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!drag || !shot || locked || drag.keyIdx < 0 || drag.keyIdx >= keys.length) return;
    const { f, v } = clientToDomain(e.clientX, e.clientY);
    const next = keys.map((k) => ({
      ...k,
      in_tangent: [k.in_tangent[0], k.in_tangent[1]] as [number, number],
      out_tangent: [k.out_tangent[0], k.out_tangent[1]] as [number, number],
    }));
    const target = next[drag.keyIdx];

    if (drag.part === 'point') {
      const prevBound = drag.keyIdx > 0 ? next[drag.keyIdx - 1].frame + 1 : fStart;
      const nextBound = drag.keyIdx < next.length - 1 ? next[drag.keyIdx + 1].frame - 1 : fEnd;
      target.frame = Math.max(prevBound, Math.min(nextBound, Math.round(f)));
      target.value = Number(
        Math.max(channelMeta.min * 2, Math.min(channelMeta.max * 2, v)).toFixed(3),
      );
      onSetFrame(target.frame);
    } else if (drag.part === 'in') {
      target.in_tangent = [
        Number(Math.min(-0.5, f - target.frame).toFixed(2)),
        Number((v - target.value).toFixed(3)),
      ];
    } else {
      target.out_tangent = [
        Number(Math.max(0.5, f - target.frame).toFixed(2)),
        Number((v - target.value).toFixed(3)),
      ];
    }
    commitChannel(next, true);
  };

  const handleDoubleClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!shot || !curve || locked) return;
    const { f, v } = clientToDomain(e.clientX, e.clientY);
    const clampedF = Math.max(fStart, Math.min(fEnd, Math.round(f)));
    if (keys.some((k) => k.frame === clampedF)) return;
    const newKey: BezierKeyframe = {
      frame: clampedF,
      value: Number(v.toFixed(3)),
      in_tangent: [-4, 0],
      out_tangent: [4, 0],
    };
    commitChannel([...keys, newKey], false);
  };

  const handleAddKeyAtPlayhead = () => {
    if (!shot || !curve || locked) return;
    const clampedF = Math.max(fStart, Math.min(fEnd, Math.round(frame)));
    if (keys.some((k) => k.frame === clampedF)) return;
    const val = sampleBezierChannel(keys, clampedF);
    commitChannel(
      [
        ...keys,
        {
          frame: clampedF,
          value: Number(val.toFixed(3)),
          in_tangent: [-4, 0],
          out_tangent: [4, 0],
        },
      ],
      false,
    );
  };

  const handleDeleteSelected = () => {
    if (!shot || !curve || locked || selectedKeyIdx === null || keys.length <= 2) return;
    const next = keys.filter((_, idx) => idx !== selectedKeyIdx);
    setSelectedKeyIdx(null);
    commitChannel(next, false);
  };

  return (
    <div className="bg-zinc-950 border-t border-zinc-800 px-3 py-2 studio-no-select shrink-0">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5">
        <div className="flex items-center gap-2">
          <span className="text-[11px] font-semibold text-sky-300 flex items-center gap-1">
            <Activity className="w-3.5 h-3.5" />
            Cubic Bezier Camera Curve
          </span>
          {shot && (
            <span className="text-[10px] font-mono text-zinc-400">
              {shot.id} [{shot.frames.start}, {shot.frames.end})
              {locked ? ' · LOCKED' : ''}
            </span>
          )}
        </div>

        {/* Channel selector pills */}
        <div className="flex items-center gap-1 flex-wrap">
          {CAMERA_CURVE_CHANNELS.map((c) => {
            const active = c.key === channel;
            return (
              <button
                key={c.key}
                type="button"
                onClick={() => {
                  setChannel(c.key);
                  setSelectedKeyIdx(null);
                }}
                className={`px-2 py-0.5 rounded-full text-[10px] border transition-colors ${
                  active
                    ? 'bg-zinc-800 text-white border-zinc-500'
                    : 'bg-zinc-900/60 text-zinc-400 border-zinc-800 hover:text-zinc-200'
                }`}
              >
                <span
                  className="inline-block w-1.5 h-1.5 rounded-full mr-1 align-middle"
                  style={{ backgroundColor: c.color }}
                />
                {c.label}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-1">
          {shot && curve && (
            <>
              <button
                type="button"
                disabled={locked}
                onClick={handleAddKeyAtPlayhead}
                title="Add keyframe at playhead (or double-click curve)"
                className="h-6 px-2 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-800 text-[10px] text-zinc-200 disabled:opacity-40 flex items-center gap-0.5"
              >
                <Plus className="w-3 h-3" /> Key @f{frame}
              </button>
              <button
                type="button"
                disabled={locked || selectedKeyIdx === null || keys.length <= 2}
                onClick={handleDeleteSelected}
                title="Delete selected keyframe (min 2 keys)"
                className="h-6 px-1.5 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-800 text-zinc-400 hover:text-red-400 disabled:opacity-35"
              >
                <Trash2 className="w-3 h-3" />
              </button>
            </>
          )}
          <button
            type="button"
            onClick={onClose}
            className="h-6 w-6 rounded flex items-center justify-center text-zinc-500 hover:text-zinc-200 hover:bg-zinc-800"
            aria-label="Close Bezier editor"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {!shot ? (
        <div className="h-[116px] rounded border border-dashed border-zinc-800 flex items-center justify-center text-xs text-zinc-500">
          Select a camera shot on the timeline to edit its Cubic Bezier curves.
        </div>
      ) : !curve ? (
        <div className="h-[116px] rounded border border-dashed border-zinc-800 bg-zinc-900/30 flex flex-col items-center justify-center gap-2 text-xs text-zinc-400">
          <span>
            Shot <code className="text-sky-300">{shot.id}</code> currently uses preset{' '}
            <code className="text-zinc-200">{shot.preset}</code>.
          </span>
          <button
            type="button"
            disabled={locked}
            onClick={handleInitCurve}
            className="px-3 py-1 rounded bg-sky-600 hover:bg-sky-500 disabled:opacity-40 text-white text-[11px] font-medium"
          >
            Convert {shot.id} to Editable Bezier Curve
          </button>
        </div>
      ) : (
        <svg
          ref={svgRef}
          viewBox={`0 0 ${SVG_W} ${SVG_H}`}
          className="w-full h-[148px] bg-zinc-900/50 border border-zinc-800 rounded cursor-crosshair"
          onPointerMove={handlePointerMove}
          onPointerUp={() => setDrag(null)}
          onPointerCancel={() => setDrag(null)}
          onDoubleClick={handleDoubleClick}
        >
          {/* Horizontal grid & Y labels */}
          {[0, 0.25, 0.5, 0.75, 1].map((t) => {
            const val = vMin + t * (vMax - vMin);
            const y = yOf(val);
            return (
              <g key={t}>
                <line
                  x1={PAD_L}
                  x2={SVG_W - PAD_R}
                  y1={y}
                  y2={y}
                  stroke="#27272a"
                  strokeWidth={1}
                />
                <text
                  x={PAD_L - 6}
                  y={y + 3}
                  textAnchor="end"
                  fontSize={9}
                  fill="#71717a"
                  fontFamily="ui-monospace, monospace"
                >
                  {val.toFixed(1)}
                </text>
              </g>
            );
          })}

          {/* Frame ticks along bottom */}
          {[0, 0.25, 0.5, 0.75, 1].map((t) => {
            const ff = Math.round(fStart + t * (fEnd - fStart));
            const x = xOf(ff);
            return (
              <g key={t}>
                <line
                  x1={x}
                  x2={x}
                  y1={PAD_T}
                  y2={SVG_H - PAD_B}
                  stroke="#27272a"
                  strokeDasharray="2 3"
                  strokeWidth={1}
                />
                <text
                  x={x}
                  y={SVG_H - 5}
                  textAnchor="middle"
                  fontSize={9}
                  fill="#71717a"
                  fontFamily="ui-monospace, monospace"
                >
                  f{ff}
                </text>
              </g>
            );
          })}

          {/* Active playhead indicator */}
          {frame >= fStart && frame <= fEnd && (
            <line
              x1={xOf(frame)}
              x2={xOf(frame)}
              y1={PAD_T}
              y2={SVG_H - PAD_B}
              stroke="#f43f5e"
              strokeWidth={1.2}
            />
          )}

          {/* Cubic Bezier curve stroke */}
          <path d={pathD} fill="none" stroke={channelMeta.color} strokeWidth={2.2} />

          {/* Keyframe dots + tangent handles */}
          {keys.map((k, idx) => {
            const kx = xOf(k.frame);
            const ky = yOf(k.value);
            const inX = xOf(k.frame + k.in_tangent[0]);
            const inY = yOf(k.value + k.in_tangent[1]);
            const outX = xOf(k.frame + k.out_tangent[0]);
            const outY = yOf(k.value + k.out_tangent[1]);
            const isSel = selectedKeyIdx === idx;

            return (
              <g key={`${k.frame}_${idx}`}>
                {/* Tangent lines & handles */}
                {idx > 0 && (
                  <>
                    <line
                      x1={kx}
                      y1={ky}
                      x2={inX}
                      y2={inY}
                      stroke="#a1a1aa"
                      strokeOpacity={isSel ? 0.9 : 0.45}
                      strokeWidth={1}
                    />
                    <circle
                      cx={inX}
                      cy={inY}
                      r={3.5}
                      fill="#18181b"
                      stroke="#e4e4e7"
                      strokeWidth={1.3}
                      className="cursor-grab"
                      onPointerDown={(e) => {
                        e.stopPropagation();
                        setSelectedKeyIdx(idx);
                        if (!locked) {
                          svgRef.current?.setPointerCapture?.(e.pointerId);
                          setDrag({ keyIdx: idx, part: 'in' });
                        }
                      }}
                    />
                  </>
                )}

                {idx < keys.length - 1 && (
                  <>
                    <line
                      x1={kx}
                      y1={ky}
                      x2={outX}
                      y2={outY}
                      stroke="#a1a1aa"
                      strokeOpacity={isSel ? 0.9 : 0.45}
                      strokeWidth={1}
                    />
                    <circle
                      cx={outX}
                      cy={outY}
                      r={3.5}
                      fill="#18181b"
                      stroke="#e4e4e7"
                      strokeWidth={1.3}
                      className="cursor-grab"
                      onPointerDown={(e) => {
                        e.stopPropagation();
                        setSelectedKeyIdx(idx);
                        if (!locked) {
                          svgRef.current?.setPointerCapture?.(e.pointerId);
                          setDrag({ keyIdx: idx, part: 'out' });
                        }
                      }}
                    />
                  </>
                )}

                {/* Keyframe anchor */}
                <circle
                  cx={kx}
                  cy={ky}
                  r={isSel ? 6 : 4.8}
                  fill={isSel ? '#ffffff' : channelMeta.color}
                  stroke="#09090b"
                  strokeWidth={1.5}
                  className="cursor-grab"
                  onPointerDown={(e) => {
                    e.stopPropagation();
                    setSelectedKeyIdx(idx);
                    onSetFrame(k.frame);
                    if (!locked) {
                      svgRef.current?.setPointerCapture?.(e.pointerId);
                      setDrag({ keyIdx: idx, part: 'point' });
                    }
                  }}
                />
              </g>
            );
          })}

          <text
            x={SVG_W - PAD_R - 4}
            y={PAD_T + 10}
            textAnchor="end"
            fontSize={9}
            fill="#a1a1aa"
            fontFamily="ui-monospace, monospace"
          >
            {channelMeta.label} ({channelMeta.unit}) · double-click to add key
          </text>
        </svg>
      )}
    </div>
  );
};
