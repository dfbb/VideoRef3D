import React, { useMemo, useRef, useState } from 'react';
import {
  Activity,
  ChevronLeft,
  ChevronRight,
  Compass,
  Link2,
  Lock,
  Maximize2,
  Move,
  Pause,
  Play,
  Repeat,
  RotateCw,
  Scissors,
  SkipBack,
  SkipForward,
} from 'lucide-react';
import {
  FPS,
  type BeatSpec,
  type ProjectState,
  type QAIssue,
  type SelectionTarget,
  type ShotSpec,
} from '../types/project';
import { isPathLocked } from '../store/studioStore';
import type { GizmoMode, GizmoSpace } from '../viewport/sceneController';
import {
  formatTimecode,
  makeId,
  poseOverrideLockPath,
  type DispatchPatchFn,
} from './studioHelpers';

export interface TimelineProps {
  project: ProjectState;
  frame: number;
  playing: boolean;
  loop: boolean;
  selection: SelectionTarget;
  qaIssues: readonly QAIssue[];
  curveOpen: boolean;
  gizmoMode: GizmoMode;
  gizmoSpace: GizmoSpace;
  onSetFrame: (frame: number) => void;
  onStepFrame: (delta: number) => void;
  onTogglePlaying: () => void;
  onToggleLoop: () => void;
  onToggleCurve: () => void;
  onSetGizmoMode: (mode: GizmoMode) => void;
  onSetGizmoSpace: (space: GizmoSpace) => void;
  onSelect: (target: SelectionTarget) => void;
  onDispatchPatch: DispatchPatchFn;
}

type DragState =
  | { kind: 'scrub' }
  | {
      kind: 'beat';
      beatId: string;
      edge: 'move' | 'left' | 'right';
      originX: number;
      origStart: number;
      origEnd: number;
    }
  | {
      kind: 'shot';
      shotId: string;
      edge: 'move' | 'left' | 'right';
      originX: number;
      origStart: number;
      origEnd: number;
    };

const SHOT_COLORS = [
  'bg-sky-600/35 border-sky-400/60 text-sky-100',
  'bg-indigo-600/35 border-indigo-400/60 text-indigo-100',
  'bg-teal-600/35 border-teal-400/60 text-teal-100',
  'bg-violet-600/35 border-violet-400/60 text-violet-100',
  'bg-cyan-600/35 border-cyan-400/60 text-cyan-100',
];

const LABEL_COL_PX = 148;

export const Timeline: React.FC<TimelineProps> = ({
  project,
  frame,
  playing,
  loop,
  selection,
  qaIssues,
  curveOpen,
  gizmoMode,
  gizmoSpace,
  onSetFrame,
  onStepFrame,
  onTogglePlaying,
  onToggleLoop,
  onToggleCurve,
  onSetGizmoMode,
  onSetGizmoSpace,
  onSelect,
  onDispatchPatch,
}) => {
  const totalFrames = Math.max(1, project.duration_frames || 240);
  const fps = project.fps || FPS;
  const trackAreaRef = useRef<HTMLDivElement | null>(null);
  const [drag, setDrag] = useState<DragState | null>(null);

  const clientXToFrame = (clientX: number): number => {
    const el = trackAreaRef.current;
    if (!el) return frame;
    const rect = el.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    return Math.max(0, Math.min(totalFrames - 1, Math.round(frac * (totalFrames - 1))));
  };

  const clientDeltaToFrames = (dx: number): number => {
    const el = trackAreaRef.current;
    if (!el) return 0;
    const width = Math.max(1, el.getBoundingClientRect().width);
    return Math.round((dx / width) * totalFrames);
  };

  const pct = (f: number) => `${(Math.max(0, Math.min(totalFrames, f)) / totalFrames) * 100}%`;
  const widthPct = (start: number, end: number) =>
    `${(Math.max(1, end - start) / totalFrames) * 100}%`;

  const rulerTicks = useMemo(() => {
    const majorStep = totalFrames <= 120 ? 12 : totalFrames <= 360 ? 24 : 48;
    const ticks: Array<{ f: number; major: boolean }> = [];
    for (let f = 0; f <= totalFrames; f += majorStep / 2) {
      const fi = Math.round(f);
      if (fi > totalFrames) break;
      ticks.push({ f: fi, major: fi % majorStep === 0 });
    }
    return ticks;
  }, [totalFrames]);

  const hitMarkers = useMemo(
    () =>
      project.beats
        .filter((b) => b.contact)
        .map((b) => ({
          beatId: b.id,
          frame: b.contact!.hit_frame,
          hitstop: b.contact!.hitstop_frames,
        })),
    [project.beats],
  );

  const allPropEvents = useMemo(
    () =>
      project.stage.props.flatMap((prop) =>
        prop.prop_events.map((ev, eventIndex) => ({
          prop,
          ev,
          eventIndex,
        })),
      ),
    [project.stage.props],
  );

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!drag) return;
    if (drag.kind === 'scrub') {
      onSetFrame(clientXToFrame(e.clientX));
      return;
    }

    const df = clientDeltaToFrames(e.clientX - drag.originX);
    let nextStart = drag.origStart;
    let nextEnd = drag.origEnd;
    const span = drag.origEnd - drag.origStart;

    if (drag.edge === 'move') {
      nextStart = Math.max(0, Math.min(totalFrames - span, drag.origStart + df));
      nextEnd = nextStart + span;
    } else if (drag.edge === 'left') {
      nextStart = Math.max(0, Math.min(drag.origEnd - 2, drag.origStart + df));
    } else {
      nextEnd = Math.max(drag.origStart + 2, Math.min(totalFrames, drag.origEnd + df));
    }

    if (drag.kind === 'beat') {
      onDispatchPatch(
        [{ op: 'replace', path: `beat.${drag.beatId}.frames`, value: { start: nextStart, end: nextEnd } }],
        {
          coalesceKey: `timeline:beat:${drag.beatId}`,
          reason: `Adjust beat ${drag.beatId} frames`,
          throttled: true,
        },
      );
    } else if (drag.kind === 'shot') {
      onDispatchPatch(
        [{ op: 'replace', path: `shot.${drag.shotId}.frames`, value: { start: nextStart, end: nextEnd } }],
        {
          coalesceKey: `timeline:shot:${drag.shotId}`,
          reason: `Adjust shot ${drag.shotId} frames`,
          throttled: true,
        },
      );
    }
  };

  const handlePointerUp = () => {
    if (drag) setDrag(null);
  };

  const startBeatDrag = (
    e: React.PointerEvent,
    beat: BeatSpec,
    edge: 'move' | 'left' | 'right',
  ) => {
    e.stopPropagation();
    onSelect({ kind: 'beat', id: beat.id });
    if (isPathLocked(`beat.${beat.id}.frames`, project.locks)) return;
    (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
    setDrag({
      kind: 'beat',
      beatId: beat.id,
      edge,
      originX: e.clientX,
      origStart: beat.frames.start,
      origEnd: beat.frames.end,
    });
  };

  const startShotDrag = (
    e: React.PointerEvent,
    shot: ShotSpec,
    edge: 'move' | 'left' | 'right',
  ) => {
    e.stopPropagation();
    onSelect({ kind: 'shot', id: shot.id });
    if (isPathLocked(`shot.${shot.id}`, project.locks)) return;
    (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
    setDrag({
      kind: 'shot',
      shotId: shot.id,
      edge,
      originX: e.clientX,
      origStart: shot.frames.start,
      origEnd: shot.frames.end,
    });
  };

  const handleSplitShotAtPlayhead = () => {
    const active = project.shots.find(
      (s) => frame > s.frames.start + 1 && frame < s.frames.end - 1,
    );
    if (!active || isPathLocked(`shot.${active.id}`, project.locks)) return;
    const newId = makeId('shot');
    const second: ShotSpec = {
      ...structuredClone(active),
      id: newId,
      frames: { start: frame, end: active.frames.end },
      use_curve: false,
      notes: `${active.notes ? `${active.notes} ` : ''}(split @f${frame})`,
    };
    onDispatchPatch(
      [
        {
          op: 'replace',
          path: `shot.${active.id}.frames`,
          value: { start: active.frames.start, end: frame },
        },
        { op: 'add', path: `shot.${newId}`, value: second },
      ],
      { reason: `Split shot ${active.id} at frame ${frame}` },
    );
    onSelect({ kind: 'shot', id: newId });
  };

  const canSplitShot = project.shots.some(
    (s) => frame > s.frames.start + 1 && frame < s.frames.end - 1 && !isPathLocked(`shot.${s.id}`, project.locks),
  );

  return (
    <section
      className="bg-zinc-950 border-t border-zinc-800 flex flex-col studio-no-select shrink-0"
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
    >
      {/* Transport & Tool bar */}
      <div className="h-9 px-3 border-b border-zinc-800 bg-zinc-900/70 flex items-center justify-between gap-2">
        {/* Left: Transport */}
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => onSetFrame(0)}
            title="Jump to frame 0"
            className="w-6 h-6 rounded flex items-center justify-center text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800"
          >
            <SkipBack className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => onStepFrame(-1)}
            title="Previous frame (←)"
            className="w-6 h-6 rounded flex items-center justify-center text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800"
          >
            <ChevronLeft className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={onTogglePlaying}
            title="Play / Pause (Space)"
            className={`w-7 h-6 rounded flex items-center justify-center transition-colors ${
              playing
                ? 'bg-blue-600 text-white hover:bg-blue-500'
                : 'bg-zinc-800 text-zinc-100 hover:bg-zinc-700'
            }`}
          >
            {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5 ml-0.5" />}
          </button>
          <button
            type="button"
            onClick={() => onStepFrame(1)}
            title="Next frame (→)"
            className="w-6 h-6 rounded flex items-center justify-center text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800"
          >
            <ChevronRight className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => onSetFrame(totalFrames - 1)}
            title={`Jump to last frame (${totalFrames - 1})`}
            className="w-6 h-6 rounded flex items-center justify-center text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800"
          >
            <SkipForward className="w-3.5 h-3.5" />
          </button>

          <button
            type="button"
            onClick={onToggleLoop}
            title="Toggle loop playback"
            className={`ml-1 w-6 h-6 rounded flex items-center justify-center border transition-colors ${
              loop
                ? 'border-blue-500/50 bg-blue-500/15 text-blue-300'
                : 'border-transparent text-zinc-500 hover:text-zinc-200 hover:bg-zinc-800'
            }`}
          >
            <Repeat className="w-3 h-3" />
          </button>

          <div className="ml-2 px-2 py-0.5 rounded bg-zinc-950 border border-zinc-800 text-[11px] font-mono tabular-timecode text-zinc-200 flex items-center gap-1.5">
            <span>{formatTimecode(frame, fps)}</span>
            <span className="text-zinc-600">|</span>
            <span className="text-blue-300">{String(frame).padStart(3, '0')}</span>
            <span className="text-zinc-500">/ {totalFrames}f</span>
            <span className="text-[9px] text-zinc-500">{fps}fps</span>
          </div>
        </div>

        {/* Right: Gizmo mode/space + Split Shot + Curve toggle */}
        <div className="flex items-center gap-1.5">
          <div className="flex items-center bg-zinc-950 border border-zinc-800 rounded p-0.5">
            {(
              [
                ['translate', Move, 'W'],
                ['rotate', RotateCw, 'E'],
                ['scale', Maximize2, 'R'],
              ] as const
            ).map(([gm, Icon, key]) => (
              <button
                key={gm}
                type="button"
                onClick={() => onSetGizmoMode(gm)}
                title={`Gizmo: ${gm} (${key})`}
                className={`px-1.5 h-5 rounded flex items-center gap-0.5 text-[10px] ${
                  gizmoMode === gm
                    ? 'bg-zinc-700 text-white'
                    : 'text-zinc-500 hover:text-zinc-200'
                }`}
              >
                <Icon className="w-3 h-3" />
                <span className="hidden sm:inline font-mono text-[9px]">{key}</span>
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => onSetGizmoSpace(gizmoSpace === 'world' ? 'local' : 'world')}
            title="Toggle Gizmo coordinate space (world / local)"
            className="h-6 px-2 rounded bg-zinc-950 border border-zinc-800 hover:border-zinc-700 text-[10px] font-mono text-zinc-300 flex items-center gap-1"
          >
            <Compass className="w-3 h-3 text-zinc-400" />
            {gizmoSpace}
          </button>

          <button
            type="button"
            disabled={!canSplitShot}
            onClick={handleSplitShotAtPlayhead}
            title="Split active camera shot at playhead"
            className="h-6 px-2 rounded bg-zinc-950 border border-zinc-800 hover:border-zinc-700 disabled:opacity-35 text-[10px] text-zinc-300 flex items-center gap-1"
          >
            <Scissors className="w-3 h-3" />
            <span className="hidden md:inline">Split Shot</span>
          </button>

          <button
            type="button"
            onClick={onToggleCurve}
            title="Toggle Cubic Bezier Camera Curve Editor"
            className={`h-6 px-2 rounded border text-[10px] font-medium flex items-center gap-1 transition-colors ${
              curveOpen
                ? 'border-sky-500/60 bg-sky-500/20 text-sky-200'
                : 'border-zinc-800 bg-zinc-950 text-zinc-400 hover:text-zinc-200'
            }`}
          >
            <Activity className="w-3 h-3" />
            Curve
          </button>
        </div>
      </div>

      {/* Multi-track grid */}
      <div className="max-h-[210px] overflow-y-auto relative">
        <div className="flex min-w-0">
          {/* Left track labels */}
          <div
            style={{ width: LABEL_COL_PX }}
            className="shrink-0 border-r border-zinc-800 bg-zinc-950 z-10 text-[10px]"
          >
            <div className="h-5 px-2 border-b border-zinc-800 flex items-center text-zinc-500 font-mono text-[9px]">
              24fps Ruler
            </div>
            {project.cast.map((actor) => (
              <div
                key={actor.id}
                onClick={() => onSelect({ kind: 'actor', id: actor.id })}
                className="h-7 px-2 border-b border-zinc-800/70 flex items-center gap-1.5 cursor-pointer hover:bg-zinc-900/60"
              >
                <span
                  className="w-2 h-2 rounded-full shrink-0"
                  style={{ backgroundColor: actor.color }}
                />
                <span className="truncate text-zinc-300">{actor.name}</span>
              </div>
            ))}
            <div className="h-6 px-2 border-b border-zinc-800/70 flex items-center justify-between text-purple-300/90">
              <span>Props (dyn)</span>
              <span className="text-[9px] text-zinc-500 tabular-timecode">{allPropEvents.length}</span>
            </div>
            <div className="h-6 px-2 border-b border-zinc-800/70 flex items-center justify-between text-amber-300/90">
              <span>Pose Keys</span>
              <span className="text-[9px] text-zinc-500 tabular-timecode">
                {project.manual_pose_overrides.length}
              </span>
            </div>
            <div className="h-7 px-2 border-b border-zinc-800/70 flex items-center justify-between text-sky-300/90">
              <span>Camera Shots</span>
              <span className="text-[9px] text-zinc-500 tabular-timecode">{project.shots.length}</span>
            </div>
            <div className="h-5 px-2 flex items-center justify-between text-zinc-400">
              <span>QA Markers</span>
              <span className="text-[9px] text-zinc-500 tabular-timecode">{qaIssues.length}</span>
            </div>
          </div>

          {/* Right scalable track canvas */}
          <div ref={trackAreaRef} className="flex-1 min-w-0 relative bg-zinc-950">
            {/* Subtle vertical major grid lines */}
            <div className="absolute inset-0 pointer-events-none">
              {rulerTicks
                .filter((t) => t.major && t.f > 0 && t.f < totalFrames)
                .map((t) => (
                  <div
                    key={t.f}
                    style={{ left: pct(t.f) }}
                    className="absolute top-5 bottom-0 w-px bg-zinc-800/50"
                  />
                ))}
            </div>

            {/* Ruler (click/drag to scrub) */}
            <div
              onPointerDown={(e) => {
                (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
                setDrag({ kind: 'scrub' });
                onSetFrame(clientXToFrame(e.clientX));
              }}
              className="h-5 border-b border-zinc-800 relative cursor-ew-resize bg-zinc-900/50"
            >
              {rulerTicks.map((t) => (
                <div
                  key={t.f}
                  style={{ left: pct(t.f) }}
                  className="absolute bottom-0 flex flex-col items-start pointer-events-none"
                >
                  {t.major && t.f < totalFrames && (
                    <span className="text-[8px] font-mono text-zinc-500 pl-0.5 leading-none mb-0.5 tabular-timecode">
                      {t.f}
                    </span>
                  )}
                  <span
                    className={`w-px ${t.major ? 'h-2 bg-zinc-600' : 'h-1 bg-zinc-800'}`}
                  />
                </div>
              ))}
            </div>

            {/* Actor Beat Tracks */}
            {project.cast.map((actor) => {
              const actorBeats = project.beats.filter(
                (b) =>
                  (b.mode === 'single' && b.actor_id === actor.id) ||
                  (b.mode === 'paired' && (b.attacker === actor.id || b.defender === actor.id)),
              );
              return (
                <div
                  key={actor.id}
                  className="h-7 border-b border-zinc-800/70 relative bg-zinc-950/60"
                >
                  {actorBeats.map((beat) => {
                    const isSelected = selection?.kind === 'beat' && selection.id === beat.id;
                    const isPlaceholder = beat.resolution?.status === 'placeholder';
                    const isPaired = beat.mode === 'paired';
                    const locked =
                      isPathLocked(`beat.${beat.id}`, project.locks) ||
                      isPathLocked(`beat.${beat.id}.frames`, project.locks);
                    return (
                      <div
                        key={`${actor.id}_${beat.id}`}
                        style={{
                          left: pct(beat.frames.start),
                          width: widthPct(beat.frames.start, beat.frames.end),
                          borderColor: isSelected
                            ? '#ffffff'
                            : isPlaceholder
                              ? '#f59e0b'
                              : actor.color,
                          backgroundColor: isPlaceholder
                            ? 'rgba(245, 158, 11, 0.22)'
                            : `${actor.color}38`,
                        }}
                        onPointerDown={(e) => startBeatDrag(e, beat, 'move')}
                        title={`${beat.id} [${beat.frames.start}, ${beat.frames.end}) — ${beat.query}`}
                        className={`absolute top-1 bottom-1 rounded border flex items-center px-1.5 gap-1 overflow-hidden text-[10px] ${
                          locked ? 'cursor-not-allowed opacity-90' : 'cursor-grab active:cursor-grabbing'
                        }`}
                      >
                        {/* Left resize edge */}
                        {!locked && (
                          <div
                            onPointerDown={(e) => startBeatDrag(e, beat, 'left')}
                            className="absolute left-0 top-0 bottom-0 w-1.5 cursor-col-resize hover:bg-white/40"
                          />
                        )}
                        {isPaired && <Link2 className="w-2.5 h-2.5 text-indigo-200 shrink-0" />}
                        <span className="truncate font-medium text-zinc-100 leading-none">
                          {beat.id}
                        </span>
                        {isPlaceholder && (
                          <span className="text-[8px] px-1 rounded bg-amber-500/40 text-amber-100 shrink-0">
                            placeholder
                          </span>
                        )}
                        {locked && <Lock className="w-2.5 h-2.5 text-amber-300 shrink-0 ml-auto" />}
                        {/* Right resize edge */}
                        {!locked && (
                          <div
                            onPointerDown={(e) => startBeatDrag(e, beat, 'right')}
                            className="absolute right-0 top-0 bottom-0 w-1.5 cursor-col-resize hover:bg-white/40"
                          />
                        )}
                      </div>
                    );
                  })}
                </div>
              );
            })}

            {/* Props Dynamic Event Track */}
            <div className="h-6 border-b border-zinc-800/70 relative bg-zinc-900/20">
              {allPropEvents.map(({ prop, ev, eventIndex }) => {
                const isSelected =
                  selection?.kind === 'prop_event' &&
                  selection.propId === prop.id &&
                  selection.eventIndex === eventIndex;

                if (ev.kind === 'attach_socket') {
                  return (
                    <button
                      key={`${prop.id}_${eventIndex}`}
                      type="button"
                      onClick={() => {
                        onSelect({ kind: 'prop_event', propId: prop.id, eventIndex, eventId: ev.id });
                        onSetFrame(ev.frames.start);
                      }}
                      style={{
                        left: pct(ev.frames.start),
                        width: widthPct(ev.frames.start, ev.frames.end),
                      }}
                      title={`${prop.label}: attach_socket(${ev.actor_id}.${ev.socket_bone}) [${ev.frames.start},${ev.frames.end})`}
                      className={`absolute top-1 bottom-1 rounded border px-1 text-[9px] truncate text-left ${
                        isSelected
                          ? 'bg-purple-500/50 border-white text-white'
                          : 'bg-purple-600/30 border-purple-400/60 text-purple-200'
                      }`}
                    >
                      {prop.label}→{ev.socket_bone}
                    </button>
                  );
                }

                if (ev.kind === 'impulse') {
                  return (
                    <button
                      key={`${prop.id}_${eventIndex}`}
                      type="button"
                      onClick={() => {
                        onSelect({ kind: 'prop_event', propId: prop.id, eventIndex, eventId: ev.id });
                        onSetFrame(ev.frame);
                      }}
                      style={{ left: pct(ev.frame) }}
                      title={`${prop.label}: impulse @f${ev.frame} v=[${ev.velocity_xyz.join(', ')}]`}
                      className={`absolute top-1/2 -translate-x-1/2 -translate-y-1/2 px-1 h-4 rounded-sm text-[9px] font-bold border ${
                        isSelected
                          ? 'bg-fuchsia-500 border-white text-white'
                          : 'bg-fuchsia-500/35 border-fuchsia-400 text-fuchsia-200'
                      }`}
                    >
                      ⚡
                    </button>
                  );
                }

                return (
                  <button
                    key={`${prop.id}_${eventIndex}`}
                    type="button"
                    onClick={() => {
                      onSelect({ kind: 'prop_event', propId: prop.id, eventIndex, eventId: ev.id });
                      onSetFrame(ev.frame);
                    }}
                    style={{ left: pct(ev.frame) }}
                    title={`${prop.label}: keyframe @f${ev.frame}`}
                    className={`absolute top-1/2 -translate-x-1/2 -translate-y-1/2 w-2.5 h-2.5 rotate-45 border ${
                      isSelected
                        ? 'bg-purple-300 border-white'
                        : 'bg-purple-400/80 border-purple-200'
                    }`}
                  />
                );
              })}
            </div>

            {/* Pose Keys diamond lane */}
            <div className="h-6 border-b border-zinc-800/70 relative bg-zinc-950/60">
              {project.manual_pose_overrides.map((ov) => {
                const isSelected =
                  (selection?.kind === 'pose_override' && selection.id === ov.id) ||
                  (selection?.kind === 'joint' &&
                    selection.actorId === ov.actor_id &&
                    selection.joint === ov.joint &&
                    (selection.frame ?? frame) === ov.frame);
                const locked = isPathLocked(poseOverrideLockPath(ov), project.locks);
                return (
                  <button
                    key={ov.id}
                    type="button"
                    onClick={() => {
                      onSelect({ kind: 'pose_override', id: ov.id });
                      onSetFrame(ov.frame);
                    }}
                    style={{ left: pct(ov.frame) }}
                    title={`pose.${ov.actor_id}.${ov.joint}@${ov.frame} (${ov.mode})${locked ? ' [LOCKED]' : ''}`}
                    className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 flex items-center gap-0.5 group"
                  >
                    <span
                      className={`w-2.5 h-2.5 rotate-45 border block ${
                        isSelected
                          ? 'bg-white border-amber-300 scale-110'
                          : locked
                            ? 'bg-amber-400 border-amber-200'
                            : 'bg-amber-500/70 border-amber-300/80'
                      }`}
                    />
                    {locked && <Lock className="w-2 h-2 text-amber-300" />}
                  </button>
                );
              })}
            </div>

            {/* Camera Shots Track */}
            <div className="h-7 border-b border-zinc-800/70 relative bg-zinc-900/30">
              {project.shots.map((shot, idx) => {
                const isSelected = selection?.kind === 'shot' && selection.id === shot.id;
                const locked = isPathLocked(`shot.${shot.id}`, project.locks);
                const cls = SHOT_COLORS[idx % SHOT_COLORS.length];
                return (
                  <div
                    key={shot.id}
                    style={{
                      left: pct(shot.frames.start),
                      width: widthPct(shot.frames.start, shot.frames.end),
                    }}
                    onPointerDown={(e) => startShotDrag(e, shot, 'move')}
                    title={`${shot.id}: ${shot.preset} [${shot.frames.start}, ${shot.frames.end}) · ${shot.lens_mm}mm`}
                    className={`absolute top-1 bottom-1 rounded border px-1.5 flex items-center gap-1 overflow-hidden text-[10px] ${cls} ${
                      isSelected ? 'ring-1 ring-white border-white' : ''
                    } ${locked ? 'cursor-not-allowed' : 'cursor-grab active:cursor-grabbing'}`}
                  >
                    {!locked && (
                      <div
                        onPointerDown={(e) => startShotDrag(e, shot, 'left')}
                        className="absolute left-0 top-0 bottom-0 w-1.5 cursor-col-resize hover:bg-white/40"
                      />
                    )}
                    <span className="font-mono text-[9px] opacity-80 shrink-0">{shot.id}:</span>
                    <span className="truncate font-medium">{shot.preset}</span>
                    {shot.use_curve && (
                      <Activity className="w-2.5 h-2.5 text-amber-200 shrink-0" />
                    )}
                    {locked && <Lock className="w-2.5 h-2.5 text-amber-300 shrink-0 ml-auto" />}
                    {!locked && (
                      <div
                        onPointerDown={(e) => startShotDrag(e, shot, 'right')}
                        className="absolute right-0 top-0 bottom-0 w-1.5 cursor-col-resize hover:bg-white/40"
                      />
                    )}
                  </div>
                );
              })}
            </div>

            {/* QA Markers & Hit Frames Lane */}
            <div className="h-5 relative bg-zinc-950">
              {hitMarkers.map((hm) => (
                <button
                  key={`hit_${hm.beatId}`}
                  type="button"
                  onClick={() => {
                    onSetFrame(hm.frame);
                    onSelect({ kind: 'beat', id: hm.beatId });
                  }}
                  style={{ left: pct(hm.frame) }}
                  title={`Hit frame @f${hm.frame} (${hm.beatId}, hitstop ${hm.hitstop}f)`}
                  className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 text-[9px] text-rose-400 hover:text-rose-200 leading-none"
                >
                  ▲
                </button>
              ))}
              {qaIssues.map((issue, idx) => {
                const isErr = issue.severity === 'error';
                const isWarn = issue.severity === 'warning';
                return (
                  <button
                    key={`qa_${issue.code}_${issue.frame}_${idx}`}
                    type="button"
                    onClick={() => {
                      onSetFrame(issue.frame);
                      if (issue.actor_id && project.cast.some((a) => a.id === issue.actor_id)) {
                        onSelect({ kind: 'actor', id: issue.actor_id });
                      }
                    }}
                    style={{ left: pct(issue.frame) }}
                    title={`${issue.severity.toUpperCase()} @f${issue.frame}: ${issue.code} — ${issue.message}`}
                    className={`absolute top-1/2 -translate-x-1/2 -translate-y-1/2 text-[10px] font-bold leading-none px-0.5 ${
                      isErr
                        ? 'text-red-400 hover:text-red-200'
                        : isWarn
                          ? 'text-amber-400 hover:text-amber-200'
                          : 'text-sky-400'
                    }`}
                  >
                    {isErr ? '✕' : isWarn ? '!' : '·'}
                  </button>
                );
              })}
            </div>

            {/* Playhead vertical line */}
            <div
              style={{ left: pct(frame) }}
              className="absolute top-0 bottom-0 w-px bg-rose-500 pointer-events-none z-20"
            >
              <div className="w-2.5 h-2.5 -ml-[4.5px] bg-rose-500 rotate-45 -mt-1 rounded-[1px]" />
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
