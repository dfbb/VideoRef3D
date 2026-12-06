import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  Box,
  Copy,
  Info,
  Link2,
  Lock,
  Plus,
  RefreshCw,
  Search,
  Sparkles,
  Trash2,
  User,
  Video,
  Wand2,
} from 'lucide-react';
import {
  ACTOR_DEFAULT_COLORS,
  ERGONOMIC_PROPS,
  type ActorSpec,
  type MissingClipRecord,
  type ProjectState,
  type PropSpec,
  type QAIssue,
  type SelectionTarget,
  type StudioMode,
} from '../types/project';
import { isPathLocked } from '../store/studioStore';
import { makeId, type DispatchPatchFn } from './studioHelpers';

export type LeftDrawerTab = 'scene' | 'beats' | 'missing' | 'qa';

export interface LeftDrawerProps {
  project: ProjectState;
  mode: StudioMode;
  selection: SelectionTarget;
  onSelect: (target: SelectionTarget) => void;
  onJumpFrame: (frame: number) => void;
  onDispatchPatch: DispatchPatchFn;
  onGeneratePlan: (prompt: string) => void;
  onPatchInstruction: (instruction: string, targetIds: string[]) => void;
  onOpenMotionLibrary: (beatId?: string) => void;
  missingClips: readonly MissingClipRecord[];
  onRefreshMissingClips: () => void;
  onDeleteMissingClip: (id: number) => void;
  qaIssues: readonly QAIssue[];
  isBusy: boolean;
  onCopyText?: (text: string, label: string) => void;
}

export const LeftDrawer: React.FC<LeftDrawerProps> = ({
  project,
  mode,
  selection,
  onSelect,
  onJumpFrame,
  onDispatchPatch,
  onGeneratePlan,
  onPatchInstruction,
  onOpenMotionLibrary,
  missingClips,
  onRefreshMissingClips,
  onDeleteMissingClip,
  qaIssues,
  isBusy,
  onCopyText,
}) => {
  const [activeTab, setActiveTab] = useState<LeftDrawerTab>('scene');
  const [planPrompt, setPlanPrompt] = useState(project.source_prompt || '');
  const [patchText, setPatchText] = useState('');

  useEffect(() => {
    setPlanPrompt(project.source_prompt || '');
  }, [project.id, project.source_prompt]);

  const placeholderCount = useMemo(
    () => project.beats.filter((b) => b.resolution?.status === 'placeholder').length,
    [project.beats],
  );

  const errorCount = useMemo(
    () => qaIssues.filter((i) => i.severity === 'error').length,
    [qaIssues],
  );
  const warnCount = useMemo(
    () => qaIssues.filter((i) => i.severity === 'warning').length,
    [qaIssues],
  );

  const selectedTargetIds = useMemo(() => {
    if (!selection) return [];
    switch (selection.kind) {
      case 'actor':
      case 'prop':
      case 'beat':
      case 'shot':
      case 'pose_override':
        return [selection.id];
      case 'joint':
        return [selection.actorId];
      case 'prop_event':
        return [selection.propId];
    }
  }, [selection]);

  const handleAddCrate = (kind: keyof typeof ERGONOMIC_PROPS = 'crate') => {
    const size = ERGONOMIC_PROPS[kind] ?? [1.0, 0.9, 1.0];
    const idx = project.stage.props.length + 1;
    const id = makeId(`prop_${kind}`);
    const newProp: PropSpec = {
      id,
      label: `${kind[0].toUpperCase()}${kind.slice(1)} ${idx}`,
      kind: String(kind),
      size: [size[0], size[1], size[2]],
      position: [Number(((idx % 4) - 1.5).toFixed(2)), Number((size[1] * 0.5).toFixed(2)), -1.5],
      rotation_xyzw: [0, 0, 0, 1],
      yaw_deg: 0,
      color: '#71717a',
      display_mode: 'solid',
      mode: 'static',
      walkable_top: kind === 'crate' || kind === 'table' || kind === 'car',
      prop_events: [],
    };
    onDispatchPatch([{ op: 'add', path: `stage.prop.${id}`, value: newProp }], {
      reason: `Add ${newProp.label}`,
    });
    onSelect({ kind: 'prop', id });
  };

  const handleAddActor = () => {
    const idx = project.cast.length;
    const id = makeId('actor');
    const color = ACTOR_DEFAULT_COLORS[idx % ACTOR_DEFAULT_COLORS.length];
    const labelLetter = String.fromCharCode(65 + (idx % 26));
    const newActor: ActorSpec = {
      id,
      name: `Actor ${labelLetter}`,
      color,
      mannequin_id: 'kimodo-soma77',
      height_m: 1.76,
      spawn: {
        position: [Number(((idx % 2 === 0 ? -1 : 1) * (1.2 + idx * 0.4)).toFixed(2)), 0, 0.5],
        yaw_deg: idx % 2 === 0 ? 90 : -90,
      },
      hand_pose: 'relaxed',
    };
    onDispatchPatch([{ op: 'add', path: `cast.${id}`, value: newActor }], {
      reason: `Add ${newActor.name}`,
    });
    onSelect({ kind: 'actor', id });
  };

  const handleAddBeat = () => {
    const defaultActor = project.cast[0]?.id ?? 'actor_a';
    const lastEnd = project.beats.reduce((mx, b) => Math.max(mx, b.frames.end), 0);
    const start = Math.min(Math.max(0, project.duration_frames - 24), lastEnd);
    const end = Math.min(project.duration_frames, start + 48);
    const id = makeId('beat');
    onDispatchPatch(
      [
        {
          op: 'add',
          path: `beat.${id}`,
          value: {
            id,
            frames: { start, end: Math.max(start + 1, end) },
            mode: 'single',
            actor_id: defaultActor,
            category: 'idle',
            query: 'combat ready stance',
            tags: ['ready'],
            waypoints_2d: [],
            blend_in_frames: 6,
            resolution: null,
          },
        },
      ],
      { reason: `Add beat ${id}` },
    );
    onSelect({ kind: 'beat', id });
    setActiveTab('beats');
  };

  const handleAddShot = () => {
    const lastEnd = project.shots.reduce((mx, s) => Math.max(mx, s.frames.end), 0);
    const start = Math.min(Math.max(0, project.duration_frames - 24), lastEnd);
    const end = project.duration_frames;
    const id = makeId('shot');
    onDispatchPatch(
      [
        {
          op: 'add',
          path: `shot.${id}`,
          value: {
            id,
            frames: { start, end: Math.max(start + 1, end) },
            preset: 'dolly_in',
            subject_ids: project.cast.map((a) => a.id),
            lens_mm: project.camera_rules.default_lens_mm || 35,
            distance_m: 4.0,
            height_m: 1.5,
            azimuth_deg: 0,
            roll_deg: 0,
            shake_intensity: 0.05,
            cross_axis_allowed: false,
            use_curve: false,
            notes: '',
          },
        },
      ],
      { reason: `Add shot ${id}` },
    );
    onSelect({ kind: 'shot', id });
  };

  const actorColorMap = useMemo(
    () => new Map(project.cast.map((a) => [a.id, a.color])),
    [project.cast],
  );

  const selectedBeatId = selection?.kind === 'beat' ? selection.id : undefined;

  return (
    <aside className="w-[268px] shrink-0 bg-zinc-950 border-r border-zinc-800 flex flex-col min-h-0 overflow-hidden">
      {/* Compact Prompt & Local Patch Panel */}
      <div className="p-2.5 border-b border-zinc-800 space-y-2 bg-zinc-900/40">
        <div className="flex items-center justify-between">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
            Prompt &amp; 局部改词
          </span>
          <span className="text-[9px] px-1.5 py-0.5 rounded bg-zinc-800 text-zinc-400 uppercase">
            {mode}
          </span>
        </div>

        <textarea
          rows={2}
          value={planPrompt}
          onChange={(e) => setPlanPrompt(e.target.value)}
          placeholder="完整场景分镜提示词..."
          className="w-full px-2 py-1.5 text-[11px] leading-snug bg-zinc-900 border border-zinc-800 focus:border-blue-500 rounded text-zinc-100 placeholder:text-zinc-500 resize-none outline-none"
        />

        <div className="flex items-center gap-1.5">
          <input
            type="text"
            value={patchText}
            onChange={(e) => setPatchText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && patchText.trim() && !isBusy) {
                onPatchInstruction(patchText.trim(), selectedTargetIds);
                setPatchText('');
              }
            }}
            placeholder={
              selectedTargetIds.length > 0
                ? `改词 (${selectedTargetIds.join(', ')})...`
                : '局部改词指令 (自动避开 Lock)...'
            }
            className="flex-1 min-w-0 h-6 px-2 text-[11px] bg-zinc-900 border border-zinc-800 focus:border-amber-500 rounded text-zinc-100 placeholder:text-zinc-500 outline-none"
          />
          <button
            type="button"
            disabled={isBusy || !patchText.trim()}
            onClick={() => {
              if (!patchText.trim()) return;
              onPatchInstruction(patchText.trim(), selectedTargetIds);
              setPatchText('');
            }}
            title="Apply local LLM patch respecting Locks"
            className="h-6 px-2 rounded bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-amber-300 text-[10px] font-medium flex items-center gap-1 shrink-0"
          >
            <Wand2 className="w-3 h-3" />
            Patch
          </button>
          <button
            type="button"
            disabled={isBusy || !planPrompt.trim()}
            onClick={() => onGeneratePlan(planPrompt.trim())}
            title="Re-plan full project from prompt"
            className="h-6 px-2 rounded bg-blue-600/90 hover:bg-blue-500 disabled:opacity-40 text-white text-[10px] font-medium flex items-center gap-1 shrink-0"
          >
            <Sparkles className="w-3 h-3" />
            Plan
          </button>
        </div>
      </div>

      {/* Sub-tabs */}
      <div className="grid grid-cols-4 border-b border-zinc-800 bg-zinc-950 text-[10px] font-medium studio-no-select">
        {(
          [
            { id: 'scene', label: 'Scene', badge: project.cast.length + project.stage.props.length },
            { id: 'beats', label: 'Beats', badge: project.beats.length, warn: placeholderCount > 0 },
            { id: 'missing', label: 'Miss', badge: missingClips.length, warn: missingClips.length > 0 },
            {
              id: 'qa',
              label: 'QA',
              badge: qaIssues.length,
              err: errorCount > 0,
              warn: errorCount === 0 && warnCount > 0,
            },
          ] as const
        ).map((t) => {
          const active = activeTab === t.id;
          return (
            <button
              key={t.id}
              type="button"
              onClick={() => {
                setActiveTab(t.id);
                if (t.id === 'missing') onRefreshMissingClips();
              }}
              className={`py-2 px-1 border-b-2 flex items-center justify-center gap-1 transition-colors ${
                active
                  ? 'border-blue-500 text-zinc-100 bg-zinc-900/50'
                  : 'border-transparent text-zinc-500 hover:text-zinc-300'
              }`}
            >
              <span>{t.label}</span>
              {t.badge > 0 && (
                <span
                  className={`px-1 rounded-full text-[9px] tabular-timecode ${
                    'err' in t && t.err
                      ? 'bg-red-500/20 text-red-300'
                      : 'warn' in t && t.warn
                        ? 'bg-amber-500/20 text-amber-300'
                        : 'bg-zinc-800 text-zinc-400'
                  }`}
                >
                  {t.badge}
                </span>
              )}
            </button>
          );
        })}
      </div>

      {/* Motion Library quick launcher */}
      <div className="px-2.5 py-2 border-b border-zinc-800/80 flex items-center gap-1.5">
        <button
          type="button"
          onClick={() => onOpenMotionLibrary(selectedBeatId)}
          className="flex-1 h-7 px-2.5 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-700/80 text-[11px] text-zinc-200 flex items-center justify-center gap-1.5 transition-colors"
        >
          <Search className="w-3.5 h-3.5 text-blue-400" />
          <span>Motion Library (FBX)</span>
        </button>
      </div>

      {/* Tab Body */}
      <div className="flex-1 overflow-y-auto p-2 space-y-3 min-h-0">
        {activeTab === 'scene' && (
          <>
            {/* Cast / Actors */}
            <section className="space-y-1">
              <div className="flex items-center justify-between px-1">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                  Cast ({project.cast.length})
                </span>
                <button
                  type="button"
                  onClick={handleAddActor}
                  className="text-[10px] px-1.5 py-0.5 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-800 text-zinc-300 flex items-center gap-0.5"
                >
                  <Plus className="w-2.5 h-2.5" /> Add Actor
                </button>
              </div>

              {project.cast.map((actor) => {
                const isSelected =
                  (selection?.kind === 'actor' && selection.id === actor.id) ||
                  (selection?.kind === 'joint' && selection.actorId === actor.id);
                const locked = isPathLocked(`cast.${actor.id}.spawn`, project.locks);
                return (
                  <button
                    key={actor.id}
                    type="button"
                    onClick={() => onSelect({ kind: 'actor', id: actor.id })}
                    className={`w-full px-2 py-1.5 rounded border text-left flex items-center gap-2 transition-colors ${
                      isSelected
                        ? 'bg-blue-500/15 border-blue-500/60 text-zinc-100'
                        : 'bg-zinc-900/50 border-zinc-800/80 text-zinc-300 hover:bg-zinc-900'
                    }`}
                  >
                    <span
                      className="w-2.5 h-2.5 rounded-full shrink-0 border border-white/20"
                      style={{ backgroundColor: actor.color }}
                    />
                    <User className="w-3 h-3 text-zinc-500 shrink-0" />
                    <div className="min-w-0 flex-1">
                      <div className="text-xs font-medium truncate">{actor.name}</div>
                      <div className="text-[10px] text-zinc-500 truncate">
                        {actor.mannequin_id} · {actor.height_m.toFixed(2)}m
                      </div>
                    </div>
                    {locked && <Lock className="w-3 h-3 text-amber-400 shrink-0" />}
                  </button>
                );
              })}
            </section>

            {/* Stage Props */}
            <section className="space-y-1">
              <div className="flex items-center justify-between px-1">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                  Props ({project.stage.props.length})
                </span>
                <button
                  type="button"
                  onClick={() => handleAddCrate('crate')}
                  className="text-[10px] px-1.5 py-0.5 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-800 text-zinc-300 flex items-center gap-0.5"
                >
                  <Plus className="w-2.5 h-2.5" /> Add Crate
                </button>
              </div>

              <div className="flex flex-wrap gap-1 px-1 pb-0.5">
                {(['table', 'chair', 'pillar', 'wall', 'car'] as const).map((k) => (
                  <button
                    key={k}
                    type="button"
                    onClick={() => handleAddCrate(k)}
                    className="text-[9px] px-1.5 py-0.5 rounded bg-zinc-900/80 hover:bg-zinc-800 border border-zinc-800/80 text-zinc-400 hover:text-zinc-200"
                  >
                    +{k}
                  </button>
                ))}
              </div>

              {project.stage.props.length === 0 ? (
                <div className="text-[11px] text-zinc-600 px-2 py-2">No props on stage.</div>
              ) : (
                project.stage.props.map((prop) => {
                  const isSelected =
                    (selection?.kind === 'prop' && selection.id === prop.id) ||
                    (selection?.kind === 'prop_event' && selection.propId === prop.id);
                  const locked = isPathLocked(`stage.prop.${prop.id}`, project.locks);
                  return (
                    <button
                      key={prop.id}
                      type="button"
                      onClick={() => onSelect({ kind: 'prop', id: prop.id })}
                      className={`w-full px-2 py-1.5 rounded border text-left flex items-center gap-2 transition-colors ${
                        isSelected
                          ? 'bg-blue-500/15 border-blue-500/60 text-zinc-100'
                          : 'bg-zinc-900/50 border-zinc-800/80 text-zinc-300 hover:bg-zinc-900'
                      }`}
                    >
                      <Box className="w-3.5 h-3.5 text-zinc-400 shrink-0" />
                      <div className="min-w-0 flex-1">
                        <div className="text-xs font-medium truncate flex items-center gap-1.5">
                          <span className="truncate">{prop.label || prop.id}</span>
                          {prop.mode === 'dynamic' && (
                            <span className="text-[9px] px-1 rounded bg-purple-500/20 text-purple-300 shrink-0">
                              dyn·{prop.prop_events.length}
                            </span>
                          )}
                        </div>
                        <div className="text-[10px] text-zinc-500 tabular-timecode">
                          {prop.kind} · {prop.size.map((n) => n.toFixed(1)).join('×')}m
                        </div>
                      </div>
                      {locked && <Lock className="w-3 h-3 text-amber-400 shrink-0" />}
                    </button>
                  );
                })
              )}
            </section>

            {/* Camera Shots quick list */}
            <section className="space-y-1">
              <div className="flex items-center justify-between px-1">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                  Shots ({project.shots.length})
                </span>
                <button
                  type="button"
                  onClick={handleAddShot}
                  className="text-[10px] px-1.5 py-0.5 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-800 text-zinc-300 flex items-center gap-0.5"
                >
                  <Plus className="w-2.5 h-2.5" /> Shot
                </button>
              </div>
              {project.shots.map((shot) => {
                const isSelected = selection?.kind === 'shot' && selection.id === shot.id;
                const locked = isPathLocked(`shot.${shot.id}`, project.locks);
                return (
                  <button
                    key={shot.id}
                    type="button"
                    onClick={() => {
                      onSelect({ kind: 'shot', id: shot.id });
                      onJumpFrame(shot.frames.start);
                    }}
                    className={`w-full px-2 py-1.5 rounded border text-left flex items-center gap-2 transition-colors ${
                      isSelected
                        ? 'bg-blue-500/15 border-blue-500/60 text-zinc-100'
                        : 'bg-zinc-900/50 border-zinc-800/80 text-zinc-300 hover:bg-zinc-900'
                    }`}
                  >
                    <Video className="w-3.5 h-3.5 text-sky-400 shrink-0" />
                    <div className="min-w-0 flex-1">
                      <div className="text-xs font-medium truncate flex items-center gap-1">
                        <span>{shot.id}</span>
                        <span className="text-zinc-400 font-normal truncate">{shot.preset}</span>
                      </div>
                      <div className="text-[10px] text-zinc-500 tabular-timecode">
                        [{shot.frames.start}, {shot.frames.end}) · {shot.lens_mm}mm
                        {shot.use_curve ? ' · bezier' : ''}
                      </div>
                    </div>
                    {locked && <Lock className="w-3 h-3 text-amber-400 shrink-0" />}
                  </button>
                );
              })}
            </section>
          </>
        )}

        {activeTab === 'beats' && (
          <section className="space-y-1.5">
            <div className="flex items-center justify-between px-1">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                Action Beats ({project.beats.length})
              </span>
              <button
                type="button"
                onClick={handleAddBeat}
                className="text-[10px] px-1.5 py-0.5 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-800 text-zinc-300 flex items-center gap-0.5"
              >
                <Plus className="w-2.5 h-2.5" /> Add Beat
              </button>
            </div>

            {project.beats.map((beat) => {
              const isSelected = selection?.kind === 'beat' && selection.id === beat.id;
              const isPlaceholder = beat.resolution?.status === 'placeholder';
              const isPaired = beat.mode === 'paired';
              const locked =
                isPathLocked(`beat.${beat.id}`, project.locks) ||
                isPathLocked(`beat.${beat.id}.clip`, project.locks) ||
                isPathLocked(`beat.${beat.id}.frames`, project.locks);
              const colorA = actorColorMap.get(
                isPaired ? (beat.attacker ?? '') : (beat.actor_id ?? ''),
              );
              return (
                <button
                  key={beat.id}
                  type="button"
                  onClick={() => {
                    onSelect({ kind: 'beat', id: beat.id });
                    onJumpFrame(beat.frames.start);
                  }}
                  className={`w-full px-2 py-1.5 rounded border text-left space-y-1 transition-colors ${
                    isSelected
                      ? 'bg-blue-500/15 border-blue-500/60'
                      : isPlaceholder
                        ? 'bg-amber-950/20 border-amber-600/40 hover:bg-amber-950/35'
                        : 'bg-zinc-900/50 border-zinc-800/80 hover:bg-zinc-900'
                  }`}
                >
                  <div className="flex items-center gap-1.5">
                    <span
                      className="w-2 h-2 rounded-full shrink-0"
                      style={{ backgroundColor: colorA ?? '#71717a' }}
                    />
                    <span className="text-xs font-medium text-zinc-100 truncate flex-1">
                      {beat.id}
                    </span>
                    {isPaired && (
                      <span
                        title={`Paired: ${beat.attacker} ↔ ${beat.defender}`}
                        className="text-[9px] px-1 py-0.2 rounded bg-indigo-500/20 text-indigo-300 flex items-center gap-0.5 shrink-0"
                      >
                        <Link2 className="w-2.5 h-2.5" />
                        pair
                      </span>
                    )}
                    {isPlaceholder && (
                      <span className="text-[9px] px-1 rounded bg-amber-500/20 text-amber-300 border border-amber-500/40 shrink-0">
                        placeholder
                      </span>
                    )}
                    {locked && <Lock className="w-3 h-3 text-amber-400 shrink-0" />}
                  </div>
                  <div className="text-[10px] text-zinc-400 truncate">{beat.query}</div>
                  <div className="flex items-center justify-between text-[9px] text-zinc-500 tabular-timecode">
                    <span>{beat.category}</span>
                    <span>
                      [{beat.frames.start}, {beat.frames.end}) ·{' '}
                      {beat.frames.end - beat.frames.start}f
                    </span>
                  </div>
                </button>
              );
            })}
          </section>
        )}

        {activeTab === 'missing' && (
          <section className="space-y-2">
            <div className="flex items-center justify-between px-1">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                missing_clips Backlog
              </span>
              <button
                type="button"
                onClick={onRefreshMissingClips}
                className="text-[10px] p-1 rounded hover:bg-zinc-800 text-zinc-400 hover:text-zinc-200"
                title="Refresh missing_clips queue"
              >
                <RefreshCw className="w-3 h-3" />
              </button>
            </div>
            {missingClips.length === 0 ? (
              <div className="text-[11px] text-zinc-500 px-2 py-4 text-center border border-dashed border-zinc-800 rounded">
                No missing clips queued. Unmatched beats appear here with suggested Kimodo prompts.
              </div>
            ) : (
              missingClips.map((item) => (
                <div
                  key={item.id}
                  className="p-2 rounded bg-zinc-900/70 border border-amber-600/30 space-y-1.5"
                >
                  <div className="flex items-start justify-between gap-1.5">
                    <div className="min-w-0">
                      <div className="text-xs font-medium text-zinc-100 break-words">
                        {item.query}
                      </div>
                      <div className="text-[10px] text-zinc-500 flex items-center gap-1.5 mt-0.5">
                        <span>{item.category}</span>
                        {item.pair_mode && (
                          <span className="text-indigo-300 bg-indigo-500/15 px-1 rounded">
                            paired
                          </span>
                        )}
                        <span className="px-1 rounded bg-amber-500/20 text-amber-300 tabular-timecode">
                          ×{item.count}
                        </span>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => onDeleteMissingClip(item.id)}
                      title="Delete backlog item"
                      className="p-1 rounded text-zinc-500 hover:text-red-400 hover:bg-zinc-800 shrink-0"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </div>
                  {item.suggested_prompt && (
                    <div className="p-1.5 rounded bg-zinc-950 border border-zinc-800 text-[10px] text-zinc-300 space-y-1">
                      <div className="flex items-center justify-between text-[9px] text-zinc-500">
                        <span>Suggested Kimodo Prompt</span>
                        <button
                          type="button"
                          onClick={() => {
                            if (typeof navigator !== 'undefined' && navigator.clipboard) {
                              void navigator.clipboard.writeText(item.suggested_prompt);
                            }
                            onCopyText?.(item.suggested_prompt, 'Kimodo prompt');
                          }}
                          className="hover:text-zinc-200 flex items-center gap-0.5"
                        >
                          <Copy className="w-2.5 h-2.5" /> copy
                        </button>
                      </div>
                      <div className="font-mono text-[10px] leading-snug text-amber-200/90 break-words">
                        {item.suggested_prompt}
                      </div>
                    </div>
                  )}
                </div>
              ))
            )}
          </section>
        )}

        {activeTab === 'qa' && (
          <section className="space-y-1.5">
            <div className="flex items-center justify-between px-1 text-[10px] text-zinc-500">
              <span className="font-semibold uppercase tracking-wider">
                QA Diagnostics ({qaIssues.length})
              </span>
              <span className="tabular-timecode">
                {errorCount}E / {warnCount}W
              </span>
            </div>
            {qaIssues.length === 0 ? (
              <div className="text-[11px] text-emerald-400/80 px-2 py-4 text-center border border-dashed border-emerald-800/40 bg-emerald-950/10 rounded">
                All clear — zero kinematic or camera QA issues.
              </div>
            ) : (
              qaIssues.map((issue, idx) => {
                const isErr = issue.severity === 'error';
                const isWarn = issue.severity === 'warning';
                return (
                  <button
                    key={`${issue.code}_${issue.frame}_${idx}`}
                    type="button"
                    onClick={() => {
                      onJumpFrame(issue.frame);
                      if (issue.actor_id) {
                        const actorExists = project.cast.some((a) => a.id === issue.actor_id);
                        if (actorExists) {
                          onSelect({ kind: 'actor', id: issue.actor_id });
                        }
                      }
                    }}
                    className={`w-full p-2 rounded border text-left space-y-1 transition-colors ${
                      isErr
                        ? 'bg-red-950/25 border-red-500/40 hover:bg-red-950/40'
                        : isWarn
                          ? 'bg-amber-950/20 border-amber-500/35 hover:bg-amber-950/35'
                          : 'bg-zinc-900/60 border-zinc-800 hover:bg-zinc-900'
                    }`}
                  >
                    <div className="flex items-center gap-1.5">
                      {isErr ? (
                        <AlertCircle className="w-3.5 h-3.5 text-red-400 shrink-0" />
                      ) : isWarn ? (
                        <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                      ) : (
                        <Info className="w-3.5 h-3.5 text-blue-400 shrink-0" />
                      )}
                      <span className="text-[11px] font-mono font-semibold text-zinc-100 truncate flex-1">
                        {issue.code}
                      </span>
                      <span className="text-[10px] px-1 rounded bg-zinc-950 text-zinc-300 tabular-timecode shrink-0">
                        f{issue.frame}
                      </span>
                    </div>
                    <div className="text-[11px] text-zinc-300 leading-snug">{issue.message}</div>
                    <div className="flex items-center justify-between text-[9px] text-zinc-500 tabular-timecode">
                      <span>
                        {issue.actor_id ? `actor:${issue.actor_id}` : 'scene'} · val{' '}
                        {issue.value.toFixed(3)} / thr {issue.threshold.toFixed(3)}
                      </span>
                      {issue.auto_fixed && (
                        <span className="text-emerald-400 font-medium">auto-fixed</span>
                      )}
                    </div>
                    {issue.suggestion && (
                      <div className="text-[10px] text-blue-300/90 pt-0.5">
                        → {issue.suggestion}
                      </div>
                    )}
                  </button>
                );
              })
            )}
          </section>
        )}
      </div>
    </aside>
  );
};
