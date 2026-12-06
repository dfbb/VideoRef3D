import React from 'react';
import {
  Activity,
  Box,
  Crosshair,
  Film,
  Lock,
  Plus,
  Search,
  Sparkles,
  Trash2,
  Unlock,
  Video,
} from 'lucide-react';
import {
  ACTION_CATEGORIES,
  ACTOR_DEFAULT_COLORS,
  CAMERA_PRESETS,
  MANNEQUIN_IDS,
  VREF22_JOINTS,
  type ActionCategory,
  type ActorSpec,
  type BeatSpec,
  type CameraPreset,
  type ClipCandidate,
  type HandPosePreset,
  type ManualPoseOverride,
  type ProjectState,
  type PropAttachSocketEvent,
  type PropDisplayMode,
  type PropEvent,
  type PropEventKind,
  type PropImpulseEvent,
  type PropKeyframeEvent,
  type PropSpec,
  type RenderPassMode,
  type SelectionTarget,
  type ShotSpec,
  type Vec3,
  type Vref22JointName,
} from '../types/project';
import type { FrameBuffer } from '../net/vrf1';
import { isPathLocked, type DisplayToggleKey } from '../store/studioStore';
import {
  createDefaultCameraCurve,
  isExactPathLocked,
  makeId,
  yawDegToQuatXYZW,
  type DispatchPatchFn,
  type ToggleLockFn,
} from './studioHelpers';

export interface InspectorProps {
  project: ProjectState;
  frame: number;
  frameBuffer: FrameBuffer;
  selection: SelectionTarget;
  onSelect: (target: SelectionTarget) => void;
  onDispatchPatch: DispatchPatchFn;
  onToggleLock: ToggleLockFn;
  onOpenMotionLibrary: (beatId: string) => void;
  onOpenCurveEditor: () => void;
  displayOptions: {
    propDisplayMode: PropDisplayMode;
    passPreview: RenderPassMode;
    limbLuminance: boolean;
    showMarks: boolean;
    showAxis180: boolean;
    showSafeFrames: boolean;
    showVisor: boolean;
    showPiP: boolean;
  };
  onSetPropDisplayMode: (mode: PropDisplayMode) => void;
  onSetPassPreview: (pass: RenderPassMode) => void;
  onToggleDisplayOption: (key: DisplayToggleKey) => void;
}

const LockButton: React.FC<{
  path: string;
  locks: ProjectState['locks'];
  onToggle: ToggleLockFn;
  label?: string;
  compact?: boolean;
}> = ({ path, locks, onToggle, label, compact }) => {
  const exact = isExactPathLocked(path, locks);
  const inherited = !exact && isPathLocked(path, locks);
  return (
    <button
      type="button"
      onClick={() => onToggle(path)}
      title={
        exact
          ? `Unlock ${path}`
          : inherited
            ? `Inherited lock on ${path} (click to pin explicit lock)`
            : `Lock ${path}`
      }
      className={`inline-flex items-center gap-1 rounded border transition-colors ${
        compact ? 'px-1.5 py-0.5 text-[9px]' : 'px-2 py-0.5 text-[10px]'
      } ${
        exact
          ? 'border-amber-500/60 bg-amber-500/20 text-amber-300'
          : inherited
            ? 'border-amber-600/40 bg-amber-950/30 text-amber-400/80'
            : 'border-zinc-800 bg-zinc-900 text-zinc-400 hover:text-zinc-200 hover:border-zinc-700'
      }`}
    >
      {exact || inherited ? (
        <Lock className="w-2.5 h-2.5 shrink-0" />
      ) : (
        <Unlock className="w-2.5 h-2.5 shrink-0" />
      )}
      {label && <span>{label}</span>}
    </button>
  );
};

const Vec3Input: React.FC<{
  label: string;
  value: Vec3;
  step?: number;
  disabled?: boolean;
  onChange: (next: Vec3) => void;
}> = ({ label, value, step = 0.05, disabled, onChange }) => (
  <div className="space-y-1">
    <div className="text-[10px] text-zinc-400">{label}</div>
    <div className="grid grid-cols-3 gap-1">
      {(['X', 'Y', 'Z'] as const).map((axis, i) => (
        <label key={axis} className="flex items-center bg-zinc-900 border border-zinc-800 rounded px-1.5 h-6">
          <span
            className={`text-[9px] font-mono mr-1 ${
              i === 0 ? 'text-rose-400' : i === 1 ? 'text-emerald-400' : 'text-sky-400'
            }`}
          >
            {axis}
          </span>
          <input
            type="number"
            step={step}
            disabled={disabled}
            value={Number(value[i].toFixed(3))}
            onChange={(e) => {
              const num = parseFloat(e.target.value);
              if (!Number.isFinite(num)) return;
              const next: Vec3 = [value[0], value[1], value[2]];
              next[i] = num;
              onChange(next);
            }}
            className="w-full min-w-0 bg-transparent text-[11px] text-zinc-100 tabular-timecode outline-none disabled:opacity-50"
          />
        </label>
      ))}
    </div>
  </div>
);

export const Inspector: React.FC<InspectorProps> = ({
  project,
  frame,
  frameBuffer,
  selection,
  onSelect,
  onDispatchPatch,
  onToggleLock,
  onOpenMotionLibrary,
  onOpenCurveEditor,
  displayOptions,
  onSetPropDisplayMode,
  onSetPassPreview,
  onToggleDisplayOption,
}) => {
  const renderPropInspector = (prop: PropSpec, highlightEventIdx?: number) => {
    const lockPath = `stage.prop.${prop.id}`;
    const locked = isPathLocked(lockPath, project.locks);

    const patchProp = (field: string, value: unknown, coalesceKey?: string) => {
      onDispatchPatch([{ op: 'replace', path: `stage.prop.${prop.id}.${field}`, value }], {
        coalesceKey,
        reason: `Update prop ${prop.id}.${field}`,
      });
    };

    const updateEvents = (nextEvents: PropEvent[], reason: string) => {
      onDispatchPatch(
        [
          { op: 'replace', path: `stage.prop.${prop.id}.mode`, value: nextEvents.length > 0 ? 'dynamic' : prop.mode },
          { op: 'replace', path: `stage.prop.${prop.id}.prop_events`, value: nextEvents },
        ],
        { reason },
      );
    };

    const addEvent = (kind: PropEventKind) => {
      const id = makeId('ev');
      let ev: PropEvent;
      if (kind === 'attach_socket') {
        const actorId = project.cast[0]?.id ?? 'actor_a';
        const end = Math.min(project.duration_frames, frame + 48);
        ev = {
          id,
          kind: 'attach_socket',
          frames: { start: frame, end: Math.max(frame + 1, end) },
          actor_id: actorId,
          socket_bone: 'RightHand',
          local_offset: [0, 0, 0.25],
          local_rot_xyzw: [0, 0, 0, 1],
        } satisfies PropAttachSocketEvent;
      } else if (kind === 'impulse') {
        ev = {
          id,
          kind: 'impulse',
          frame,
          velocity_xyz: [2.5, 1.8, 0],
          angular_velocity_xyz: [0.4, 1.2, -0.6],
          restitution: 0.3,
          friction: 0.65,
        } satisfies PropImpulseEvent;
      } else {
        ev = {
          id,
          kind: 'keyframe',
          frame,
          position: [...prop.position] as Vec3,
          rotation_xyzw: [...prop.rotation_xyzw],
          interpolation: 'linear',
        } satisfies PropKeyframeEvent;
      }
      updateEvents([...prop.prop_events, ev], `Add ${kind} event on ${prop.id}`);
    };

    const replaceEvent = (idx: number, nextEv: PropEvent) => {
      const copy = prop.prop_events.map((item, i) => (i === idx ? nextEv : item));
      updateEvents(copy, `Edit prop event #${idx} on ${prop.id}`);
    };

    const removeEvent = (idx: number) => {
      const copy = prop.prop_events.filter((_, i) => i !== idx);
      updateEvents(copy, `Remove prop event #${idx} on ${prop.id}`);
    };

    return (
      <div className="space-y-3">
        <div className="flex items-center justify-between gap-2 pb-2 border-b border-zinc-800">
          <div className="flex items-center gap-1.5 min-w-0">
            <Box className="w-4 h-4 text-zinc-300 shrink-0" />
            <div className="min-w-0">
              <div className="text-xs font-semibold text-zinc-100 truncate">{prop.label || prop.id}</div>
              <div className="text-[10px] font-mono text-zinc-500 truncate">{prop.id}</div>
            </div>
          </div>
          <div className="flex items-center gap-1 shrink-0">
            <LockButton path={lockPath} locks={project.locks} onToggle={onToggleLock} />
            <button
              type="button"
              disabled={locked}
              onClick={() => {
                onDispatchPatch([{ op: 'remove', path: lockPath }], { reason: `Delete prop ${prop.id}` });
                onSelect(null);
              }}
              title="Delete prop"
              className="p-1 rounded text-zinc-500 hover:text-red-400 hover:bg-zinc-800 disabled:opacity-40"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <label className="space-y-1">
            <span className="text-[10px] text-zinc-400">label</span>
            <input
              type="text"
              disabled={locked}
              value={prop.label}
              onChange={(e) => patchProp('label', e.target.value, `prop:${prop.id}:label`)}
              className="w-full h-6 px-2 text-[11px] bg-zinc-900 border border-zinc-800 rounded text-zinc-100 outline-none disabled:opacity-50"
            />
          </label>
          <label className="space-y-1">
            <span className="text-[10px] text-zinc-400">kind</span>
            <input
              type="text"
              disabled={locked}
              value={prop.kind}
              onChange={(e) => patchProp('kind', e.target.value, `prop:${prop.id}:kind`)}
              className="w-full h-6 px-2 text-[11px] bg-zinc-900 border border-zinc-800 rounded text-zinc-100 outline-none disabled:opacity-50"
            />
          </label>
        </div>

        <Vec3Input
          label="position (m)"
          value={prop.position}
          disabled={locked}
          onChange={(v) => patchProp('position', v, `prop:${prop.id}:pos`)}
        />
        <Vec3Input
          label="size (W × H × D m)"
          value={prop.size}
          disabled={locked}
          onChange={(v) =>
            patchProp(
              'size',
              [Math.max(0.05, v[0]), Math.max(0.05, v[1]), Math.max(0.05, v[2])],
              `prop:${prop.id}:size`,
            )
          }
        />

        <div className="grid grid-cols-2 gap-2">
          <label className="space-y-1">
            <span className="text-[10px] text-zinc-400">yaw_deg</span>
            <input
              type="number"
              step={1}
              disabled={locked}
              value={Number(prop.yaw_deg.toFixed(1))}
              onChange={(e) => {
                const deg = parseFloat(e.target.value);
                if (!Number.isFinite(deg)) return;
                onDispatchPatch(
                  [
                    { op: 'replace', path: `stage.prop.${prop.id}.yaw_deg`, value: deg },
                    {
                      op: 'replace',
                      path: `stage.prop.${prop.id}.rotation_xyzw`,
                      value: yawDegToQuatXYZW(deg),
                    },
                  ],
                  { coalesceKey: `prop:${prop.id}:yaw`, reason: `Rotate prop ${prop.id}` },
                );
              }}
              className="w-full h-6 px-2 text-[11px] bg-zinc-900 border border-zinc-800 rounded text-zinc-100 tabular-timecode outline-none disabled:opacity-50"
            />
          </label>
          <label className="space-y-1">
            <span className="text-[10px] text-zinc-400">display_mode</span>
            <select
              disabled={locked}
              value={prop.display_mode}
              onChange={(e) => patchProp('display_mode', e.target.value as PropDisplayMode)}
              className="w-full h-6 px-1.5 text-[11px] bg-zinc-900 border border-zinc-800 rounded text-zinc-100 outline-none disabled:opacity-50"
            >
              <option value="solid">solid</option>
              <option value="wireframe">wireframe</option>
              <option value="ghost">ghost</option>
            </select>
          </label>
        </div>

        <div className="text-[9px] font-mono text-zinc-500 bg-zinc-900/60 border border-zinc-800/80 rounded px-2 py-1">
          rotation_xyzw: [{prop.rotation_xyzw.map((n) => n.toFixed(3)).join(', ')}]
        </div>

        <div className="flex items-center justify-between gap-2">
          <label className="flex items-center gap-1.5 text-[11px] text-zinc-300 cursor-pointer">
            <input
              type="checkbox"
              disabled={locked}
              checked={prop.walkable_top}
              onChange={(e) => patchProp('walkable_top', e.target.checked)}
              className="accent-blue-500"
            />
            walkable_top
          </label>
          <select
            aria-label="Prop physics mode"
            disabled={locked}
            value={prop.mode}
            onChange={(e) => patchProp('mode', e.target.value as 'static' | 'dynamic')}
            className="h-6 px-2 text-[11px] bg-zinc-900 border border-zinc-800 rounded text-zinc-200 outline-none disabled:opacity-50"
          >
            <option value="static">static</option>
            <option value="dynamic">dynamic</option>
          </select>
        </div>

        {/* Dynamic prop_events Editor */}
        <div className="pt-2 border-t border-zinc-800 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
              prop_events ({prop.prop_events.length})
            </span>
          </div>
          <div className="grid grid-cols-3 gap-1">
            {(['attach_socket', 'impulse', 'keyframe'] as const).map((kind) => (
              <button
                key={kind}
                type="button"
                disabled={locked}
                onClick={() => addEvent(kind)}
                className="px-1.5 py-1 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-800 text-[9px] text-zinc-300 disabled:opacity-40 flex items-center justify-center gap-0.5"
              >
                <Plus className="w-2.5 h-2.5" />
                {kind === 'attach_socket' ? 'attach' : kind}
              </button>
            ))}
          </div>

          {prop.prop_events.length === 0 ? (
            <div className="text-[10px] text-zinc-600 text-center py-2 border border-dashed border-zinc-800 rounded">
              No dynamic events. Add at playhead f{frame}.
            </div>
          ) : (
            <div className="space-y-2">
              {prop.prop_events.map((ev, idx) => (
                <div
                  key={ev.id ?? `${ev.kind}_${idx}`}
                  className={`p-2 rounded border space-y-1.5 ${
                    highlightEventIdx === idx
                      ? 'bg-purple-950/30 border-purple-500/60'
                      : 'bg-zinc-900/60 border-zinc-800'
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-[10px] font-mono font-semibold text-purple-300">
                      #{idx + 1} {ev.kind}
                    </span>
                    <button
                      type="button"
                      disabled={locked}
                      onClick={() => removeEvent(idx)}
                      className="p-0.5 text-zinc-500 hover:text-red-400 disabled:opacity-40"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </div>

                  {ev.kind === 'attach_socket' && (
                    <>
                      <div className="grid grid-cols-2 gap-1.5">
                        <label className="text-[9px] text-zinc-400">
                          start
                          <input
                            type="number"
                            disabled={locked}
                            value={ev.frames.start}
                            onChange={(e) => {
                              const start = Math.max(0, Math.round(Number(e.target.value) || 0));
                              replaceEvent(idx, {
                                ...ev,
                                frames: { start, end: Math.max(start + 1, ev.frames.end) },
                              });
                            }}
                            className="w-full h-5 px-1 mt-0.5 bg-zinc-950 border border-zinc-800 rounded text-[10px] text-zinc-100 tabular-timecode"
                          />
                        </label>
                        <label className="text-[9px] text-zinc-400">
                          end
                          <input
                            type="number"
                            disabled={locked}
                            value={ev.frames.end}
                            onChange={(e) => {
                              const end = Math.max(
                                ev.frames.start + 1,
                                Math.min(project.duration_frames, Math.round(Number(e.target.value) || 1)),
                              );
                              replaceEvent(idx, { ...ev, frames: { ...ev.frames, end } });
                            }}
                            className="w-full h-5 px-1 mt-0.5 bg-zinc-950 border border-zinc-800 rounded text-[10px] text-zinc-100 tabular-timecode"
                          />
                        </label>
                      </div>
                      <div className="grid grid-cols-2 gap-1.5">
                        <select
                          disabled={locked}
                          value={ev.actor_id}
                          onChange={(e) => replaceEvent(idx, { ...ev, actor_id: e.target.value })}
                          className="h-5 px-1 bg-zinc-950 border border-zinc-800 rounded text-[10px] text-zinc-200"
                        >
                          {project.cast.map((a) => (
                            <option key={a.id} value={a.id}>
                              {a.name}
                            </option>
                          ))}
                        </select>
                        <select
                          disabled={locked}
                          value={ev.socket_bone}
                          onChange={(e) =>
                            replaceEvent(idx, { ...ev, socket_bone: e.target.value as Vref22JointName })
                          }
                          className="h-5 px-1 bg-zinc-950 border border-zinc-800 rounded text-[10px] text-zinc-200"
                        >
                          {VREF22_JOINTS.map((j) => (
                            <option key={j} value={j}>
                              {j}
                            </option>
                          ))}
                        </select>
                      </div>
                      <Vec3Input
                        label="local_offset (m)"
                        value={ev.local_offset ?? [0, 0, 0]}
                        disabled={locked}
                        onChange={(v) => replaceEvent(idx, { ...ev, local_offset: v })}
                      />
                    </>
                  )}

                  {ev.kind === 'impulse' && (
                    <>
                      <div className="grid grid-cols-3 gap-1">
                        <label className="text-[9px] text-zinc-400">
                          frame
                          <input
                            type="number"
                            disabled={locked}
                            value={ev.frame}
                            onChange={(e) =>
                              replaceEvent(idx, {
                                ...ev,
                                frame: Math.max(
                                  0,
                                  Math.min(project.duration_frames - 1, Math.round(Number(e.target.value) || 0)),
                                ),
                              })
                            }
                            className="w-full h-5 px-1 mt-0.5 bg-zinc-950 border border-zinc-800 rounded text-[10px] text-zinc-100 tabular-timecode"
                          />
                        </label>
                        <label className="text-[9px] text-zinc-400">
                          restit.
                          <input
                            type="number"
                            step={0.05}
                            min={0}
                            max={1}
                            disabled={locked}
                            value={ev.restitution ?? 0.3}
                            onChange={(e) =>
                              replaceEvent(idx, { ...ev, restitution: Math.max(0, Math.min(1, Number(e.target.value) || 0)) })
                            }
                            className="w-full h-5 px-1 mt-0.5 bg-zinc-950 border border-zinc-800 rounded text-[10px] text-zinc-100 tabular-timecode"
                          />
                        </label>
                        <label className="text-[9px] text-zinc-400">
                          friction
                          <input
                            type="number"
                            step={0.05}
                            min={0}
                            max={1}
                            disabled={locked}
                            value={ev.friction ?? 0.65}
                            onChange={(e) =>
                              replaceEvent(idx, { ...ev, friction: Math.max(0, Math.min(1, Number(e.target.value) || 0)) })
                            }
                            className="w-full h-5 px-1 mt-0.5 bg-zinc-950 border border-zinc-800 rounded text-[10px] text-zinc-100 tabular-timecode"
                          />
                        </label>
                      </div>
                      <Vec3Input
                        label="velocity_xyz (m/s)"
                        value={ev.velocity_xyz}
                        step={0.2}
                        disabled={locked}
                        onChange={(v) => replaceEvent(idx, { ...ev, velocity_xyz: v })}
                      />
                    </>
                  )}

                  {ev.kind === 'keyframe' && (
                    <>
                      <div className="grid grid-cols-2 gap-1.5">
                        <label className="text-[9px] text-zinc-400">
                          frame
                          <input
                            type="number"
                            disabled={locked}
                            value={ev.frame}
                            onChange={(e) =>
                              replaceEvent(idx, {
                                ...ev,
                                frame: Math.max(
                                  0,
                                  Math.min(project.duration_frames - 1, Math.round(Number(e.target.value) || 0)),
                                ),
                              })
                            }
                            className="w-full h-5 px-1 mt-0.5 bg-zinc-950 border border-zinc-800 rounded text-[10px] text-zinc-100 tabular-timecode"
                          />
                        </label>
                        <label className="text-[9px] text-zinc-400">
                          interp
                          <select
                            disabled={locked}
                            value={ev.interpolation ?? 'linear'}
                            onChange={(e) =>
                              replaceEvent(idx, { ...ev, interpolation: e.target.value as 'linear' | 'bezier' })
                            }
                            className="w-full h-5 px-1 mt-0.5 bg-zinc-950 border border-zinc-800 rounded text-[10px] text-zinc-200"
                          >
                            <option value="linear">linear</option>
                            <option value="bezier">bezier</option>
                          </select>
                        </label>
                      </div>
                      <Vec3Input
                        label="position (m)"
                        value={ev.position}
                        disabled={locked}
                        onChange={(v) => replaceEvent(idx, { ...ev, position: v })}
                      />
                    </>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    );
  };

  const renderActorInspector = (actor: ActorSpec) => {
    const spawnLockPath = `cast.${actor.id}.spawn`;
    const spawnLocked = isPathLocked(spawnLockPath, project.locks);
    const actorLocked = isPathLocked(`cast.${actor.id}`, project.locks);

    const patchActor = (field: string, value: unknown, coalesceKey?: string) => {
      onDispatchPatch([{ op: 'replace', path: `cast.${actor.id}.${field}`, value }], {
        coalesceKey,
        reason: `Update actor ${actor.id}.${field}`,
      });
    };

    return (
      <div className="space-y-3">
        <div className="flex items-center justify-between gap-2 pb-2 border-b border-zinc-800">
          <div className="flex items-center gap-2 min-w-0">
            <span
              className="w-3.5 h-3.5 rounded-full border border-white/25 shrink-0"
              style={{ backgroundColor: actor.color }}
            />
            <div className="min-w-0">
              <div className="text-xs font-semibold text-zinc-100 truncate">{actor.name}</div>
              <div className="text-[10px] font-mono text-zinc-500 truncate">{actor.id}</div>
            </div>
          </div>
          <button
            type="button"
            disabled={actorLocked || project.cast.length <= 1}
            onClick={() => {
              onDispatchPatch([{ op: 'remove', path: `cast.${actor.id}` }], {
                reason: `Delete actor ${actor.id}`,
              });
              onSelect(null);
            }}
            title="Remove actor"
            className="p-1 rounded text-zinc-500 hover:text-red-400 hover:bg-zinc-800 disabled:opacity-40"
          >
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        </div>

        <label className="block space-y-1">
          <span className="text-[10px] text-zinc-400">name</span>
          <input
            type="text"
            disabled={actorLocked}
            value={actor.name}
            onChange={(e) => patchActor('name', e.target.value, `actor:${actor.id}:name`)}
            className="w-full h-6 px-2 text-[11px] bg-zinc-900 border border-zinc-800 rounded text-zinc-100 outline-none"
          />
        </label>

        {/* Mannequin Switcher */}
        <label className="block space-y-1">
          <span className="text-[10px] text-zinc-400">mannequin_id</span>
          <select
            disabled={actorLocked}
            value={actor.mannequin_id}
            onChange={(e) => patchActor('mannequin_id', e.target.value)}
            className="w-full h-7 px-2 text-[11px] bg-zinc-900 border border-zinc-800 rounded text-zinc-100 outline-none"
          >
            {MANNEQUIN_IDS.map((mid) => (
              <option key={mid} value={mid}>
                {mid} {mid === 'kimodo-soma77' ? '(Gate A/B baseline)' : ''}
              </option>
            ))}
          </select>
        </label>

        {/* Color picker + palette swatches */}
        <div className="space-y-1">
          <div className="flex items-center justify-between text-[10px] text-zinc-400">
            <span>color</span>
            <span className="font-mono text-zinc-500">{actor.color}</span>
          </div>
          <div className="flex items-center gap-1.5">
            <input
              type="color"
              disabled={actorLocked}
              value={actor.color}
              onChange={(e) => patchActor('color', e.target.value, `actor:${actor.id}:color`)}
              className="w-7 h-6 rounded border border-zinc-700 bg-zinc-900 cursor-pointer"
            />
            <div className="flex items-center gap-1 flex-wrap">
              {ACTOR_DEFAULT_COLORS.map((hex) => (
                <button
                  key={hex}
                  type="button"
                  disabled={actorLocked}
                  onClick={() => patchActor('color', hex)}
                  className={`w-5 h-5 rounded-full border ${
                    actor.color.toLowerCase() === hex.toLowerCase()
                      ? 'border-white scale-110'
                      : 'border-white/20'
                  }`}
                  style={{ backgroundColor: hex }}
                  title={hex}
                />
              ))}
            </div>
          </div>
        </div>

        {/* Height slider (1.2 - 2.2 m) */}
        <label className="block space-y-1">
          <div className="flex items-center justify-between text-[10px] text-zinc-400">
            <span>height_m</span>
            <span className="tabular-timecode text-zinc-200 font-mono">
              {actor.height_m.toFixed(2)} m
            </span>
          </div>
          <input
            type="range"
            min={1.2}
            max={2.2}
            step={0.01}
            disabled={actorLocked}
            value={actor.height_m}
            onChange={(e) =>
              patchActor('height_m', Number(parseFloat(e.target.value).toFixed(2)), `actor:${actor.id}:h`)
            }
            className="w-full studio-slider"
          />
        </label>

        {/* Hand pose preset */}
        <div className="space-y-1">
          <span className="text-[10px] text-zinc-400">hand_pose</span>
          <div className="grid grid-cols-3 gap-1">
            {(['relaxed', 'fist', 'open'] as const).map((hp) => (
              <button
                key={hp}
                type="button"
                disabled={actorLocked}
                onClick={() => patchActor('hand_pose', hp)}
                className={`h-6 rounded border text-[10px] transition-colors ${
                  actor.hand_pose === hp
                    ? 'border-blue-500 bg-blue-500/20 text-blue-200'
                    : 'border-zinc-800 bg-zinc-900 text-zinc-400 hover:text-zinc-200'
                }`}
              >
                {hp}
              </button>
            ))}
          </div>
        </div>

        {/* Spawn with Lock */}
        <div className="pt-2 border-t border-zinc-800 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
              spawn
            </span>
            <LockButton
              path={spawnLockPath}
              locks={project.locks}
              onToggle={onToggleLock}
              label="Lock Spawn"
              compact
            />
          </div>
          <Vec3Input
            label="spawn.position (m)"
            value={actor.spawn.position}
            disabled={spawnLocked}
            onChange={(v) => patchActor('spawn.position', v, `actor:${actor.id}:spawn_pos`)}
          />
          <label className="block space-y-1">
            <div className="flex items-center justify-between text-[10px] text-zinc-400">
              <span>spawn.yaw_deg</span>
              <span className="tabular-timecode text-zinc-200">{actor.spawn.yaw_deg.toFixed(1)}°</span>
            </div>
            <input
              type="range"
              min={-180}
              max={180}
              step={1}
              disabled={spawnLocked}
              value={actor.spawn.yaw_deg}
              onChange={(e) =>
                patchActor('spawn.yaw_deg', Number(e.target.value), `actor:${actor.id}:spawn_yaw`)
              }
              className="w-full studio-slider"
            />
          </label>
        </div>

        {/* Quick FK joint picker */}
        <div className="pt-2 border-t border-zinc-800 space-y-1">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
            Select Joint for FK / Root Override
          </span>
          <select
            value=""
            onChange={(e) => {
              if (!e.target.value) return;
              onSelect({
                kind: 'joint',
                actorId: actor.id,
                joint: e.target.value as Vref22JointName,
                frame,
              });
            }}
            className="w-full h-6 px-2 text-[11px] bg-zinc-900 border border-zinc-800 rounded text-zinc-300"
          >
            <option value="">Pick vref22 joint at f{frame}...</option>
            {VREF22_JOINTS.map((j) => (
              <option key={j} value={j}>
                {j} {j === 'Hips' ? '(root translate + rot)' : '(FK rot ring)'}
              </option>
            ))}
          </select>
        </div>
      </div>
    );
  };

  const renderBeatInspector = (beat: BeatSpec) => {
    const beatLock = `beat.${beat.id}`;
    const clipLock = `beat.${beat.id}.clip`;
    const framesLock = `beat.${beat.id}.frames`;
    const isBeatLocked = isPathLocked(beatLock, project.locks);
    const isClipLocked = isPathLocked(clipLock, project.locks);
    const isFramesLocked = isPathLocked(framesLock, project.locks);
    const res = beat.resolution;
    const candidates = res?.candidates_top5 ?? [];

    const patchBeat = (field: string, value: unknown, coalesceKey?: string) => {
      onDispatchPatch([{ op: 'replace', path: `beat.${beat.id}.${field}`, value }], {
        coalesceKey,
        reason: `Update beat ${beat.id}.${field}`,
      });
    };

    const swapCandidate = (cand: ClipCandidate) => {
      onDispatchPatch(
        [
          {
            op: 'replace',
            path: `beat.${beat.id}.resolution`,
            value: {
              clip_id: cand.clip_id,
              partner_clip_id: res?.partner_clip_id ?? null,
              pair_id: cand.pair_id ?? null,
              score: cand.score,
              status: 'manual',
              candidates_top5: candidates,
              trim_start: 0,
              trim_end: null,
              speed: res?.speed ?? 1.0,
            },
          },
        ],
        { reason: `Swap clip ${cand.clip_id} on beat ${beat.id}` },
      );
    };

    return (
      <div className="space-y-3">
        <div className="flex items-center justify-between gap-2 pb-2 border-b border-zinc-800">
          <div className="flex items-center gap-1.5 min-w-0">
            <Film className="w-4 h-4 text-blue-400 shrink-0" />
            <div className="min-w-0">
              <div className="text-xs font-semibold text-zinc-100 truncate">{beat.id}</div>
              <div className="text-[10px] text-zinc-500">
                {beat.mode === 'paired'
                  ? `paired: ${beat.attacker} ↔ ${beat.defender}`
                  : `single: ${beat.actor_id}`}
              </div>
            </div>
          </div>
          <div className="flex items-center gap-1 shrink-0">
            <LockButton path={beatLock} locks={project.locks} onToggle={onToggleLock} />
            <button
              type="button"
              disabled={isBeatLocked}
              onClick={() => {
                onDispatchPatch([{ op: 'remove', path: beatLock }], { reason: `Delete beat ${beat.id}` });
                onSelect(null);
              }}
              className="p-1 rounded text-zinc-500 hover:text-red-400 hover:bg-zinc-800 disabled:opacity-40"
              title="Delete beat"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Frames [start, end) + lock */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="text-[10px] text-zinc-400">frames [start, end)</span>
            <LockButton path={framesLock} locks={project.locks} onToggle={onToggleLock} label="frames" compact />
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            <input
              type="number"
              min={0}
              max={project.duration_frames - 1}
              disabled={isFramesLocked}
              value={beat.frames.start}
              onChange={(e) => {
                const start = Math.max(0, Math.min(beat.frames.end - 1, Math.round(Number(e.target.value) || 0)));
                patchBeat('frames', { start, end: beat.frames.end }, `beat:${beat.id}:frames`);
              }}
              className="h-6 px-2 text-[11px] bg-zinc-900 border border-zinc-800 rounded text-zinc-100 tabular-timecode disabled:opacity-50"
            />
            <input
              type="number"
              min={1}
              max={project.duration_frames}
              disabled={isFramesLocked}
              value={beat.frames.end}
              onChange={(e) => {
                const end = Math.max(
                  beat.frames.start + 1,
                  Math.min(project.duration_frames, Math.round(Number(e.target.value) || 1)),
                );
                patchBeat('frames', { start: beat.frames.start, end }, `beat:${beat.id}:frames`);
              }}
              className="h-6 px-2 text-[11px] bg-zinc-900 border border-zinc-800 rounded text-zinc-100 tabular-timecode disabled:opacity-50"
            />
          </div>
        </div>

        <div className="grid grid-cols-2 gap-1.5">
          <label className="space-y-1">
            <span className="text-[10px] text-zinc-400">category</span>
            <select
              disabled={isBeatLocked}
              value={beat.category}
              onChange={(e) => patchBeat('category', e.target.value as ActionCategory)}
              className="w-full h-6 px-1.5 text-[11px] bg-zinc-900 border border-zinc-800 rounded text-zinc-100 disabled:opacity-50"
            >
              {ACTION_CATEGORIES.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </label>
          <label className="space-y-1">
            <span className="text-[10px] text-zinc-400">hand_pose</span>
            <select
              disabled={isBeatLocked}
              value={beat.hand_pose ?? ''}
              onChange={(e) =>
                patchBeat('hand_pose', (e.target.value || null) as HandPosePreset | null)
              }
              className="w-full h-6 px-1.5 text-[11px] bg-zinc-900 border border-zinc-800 rounded text-zinc-100 disabled:opacity-50"
            >
              <option value="">(inherit actor)</option>
              <option value="relaxed">relaxed</option>
              <option value="fist">fist</option>
              <option value="open">open</option>
            </select>
          </label>
        </div>

        <label className="block space-y-1">
          <span className="text-[10px] text-zinc-400">query</span>
          <input
            type="text"
            disabled={isBeatLocked}
            value={beat.query}
            onChange={(e) => patchBeat('query', e.target.value, `beat:${beat.id}:query`)}
            className="w-full h-6 px-2 text-[11px] bg-zinc-900 border border-zinc-800 rounded text-zinc-100 disabled:opacity-50"
          />
        </label>

        {/* Resolution + Speed / Trim + Top-5 Quick Swapper */}
        <div className="pt-2 border-t border-zinc-800 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
              resolution &amp; clip
            </span>
            <LockButton path={clipLock} locks={project.locks} onToggle={onToggleLock} label="clip" compact />
          </div>

          <div className="p-2 rounded bg-zinc-900/70 border border-zinc-800 space-y-1 text-[11px]">
            <div className="flex items-center justify-between gap-2">
              <span className="font-mono text-zinc-200 truncate">
                {res?.clip_id ?? 'unassigned'}
              </span>
              <span
                className={`text-[9px] px-1.5 py-0.5 rounded shrink-0 ${
                  res?.status === 'placeholder'
                    ? 'bg-amber-500/20 text-amber-300'
                    : res?.status === 'manual'
                      ? 'bg-blue-500/20 text-blue-300'
                      : res?.status === 'matched'
                        ? 'bg-emerald-500/20 text-emerald-300'
                        : 'bg-zinc-800 text-zinc-400'
                }`}
              >
                {res?.status ?? 'unresolved'}
              </span>
            </div>
            {res && (
              <div className="grid grid-cols-3 gap-1 pt-1">
                <label className="text-[9px] text-zinc-400">
                  speed
                  <input
                    type="number"
                    step={0.05}
                    min={0.5}
                    max={2.0}
                    disabled={isClipLocked}
                    value={Number((res.speed ?? 1).toFixed(2))}
                    onChange={(e) => {
                      const speed = Math.max(0.5, Math.min(2.0, Number(e.target.value) || 1));
                      patchBeat('resolution.speed', speed, `beat:${beat.id}:speed`);
                    }}
                    className="w-full h-5 px-1 mt-0.5 bg-zinc-950 border border-zinc-800 rounded text-[10px] text-zinc-100 tabular-timecode"
                  />
                </label>
                <label className="text-[9px] text-zinc-400">
                  trim_start
                  <input
                    type="number"
                    min={0}
                    disabled={isClipLocked}
                    value={res.trim_start ?? 0}
                    onChange={(e) =>
                      patchBeat('resolution.trim_start', Math.max(0, Math.round(Number(e.target.value) || 0)))
                    }
                    className="w-full h-5 px-1 mt-0.5 bg-zinc-950 border border-zinc-800 rounded text-[10px] text-zinc-100 tabular-timecode"
                  />
                </label>
                <label className="text-[9px] text-zinc-400">
                  trim_end
                  <input
                    type="number"
                    min={0}
                    disabled={isClipLocked}
                    placeholder="auto"
                    value={res.trim_end ?? ''}
                    onChange={(e) => {
                      const v = e.target.value.trim();
                      patchBeat('resolution.trim_end', v === '' ? null : Math.max(1, Math.round(Number(v) || 1)));
                    }}
                    className="w-full h-5 px-1 mt-0.5 bg-zinc-950 border border-zinc-800 rounded text-[10px] text-zinc-100 tabular-timecode"
                  />
                </label>
              </div>
            )}
          </div>

          <button
            type="button"
            disabled={isClipLocked}
            onClick={() => onOpenMotionLibrary(beat.id)}
            className="w-full h-7 px-2 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-700 text-[11px] text-zinc-200 disabled:opacity-40 flex items-center justify-center gap-1.5"
          >
            <Search className="w-3 h-3 text-blue-400" />
            Browse Full FBX Library...
          </button>

          {candidates.length > 0 && (
            <div className="space-y-1">
              <div className="text-[10px] text-zinc-400">Top-5 Candidates (quick swap)</div>
              {candidates.slice(0, 5).map((cand) => {
                const active = res?.clip_id === cand.clip_id;
                return (
                  <button
                    key={cand.clip_id}
                    type="button"
                    disabled={isClipLocked}
                    onClick={() => swapCandidate(cand)}
                    className={`w-full px-2 py-1.5 rounded border text-left transition-colors disabled:opacity-40 ${
                      active
                        ? 'bg-blue-500/15 border-blue-500 text-zinc-100'
                        : 'bg-zinc-900/50 border-zinc-800 hover:bg-zinc-900 text-zinc-300'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span className="text-[11px] font-medium truncate">{cand.title || cand.clip_id}</span>
                      <span className="text-[10px] font-mono text-emerald-300 tabular-timecode shrink-0">
                        {cand.score.toFixed(2)}
                      </span>
                    </div>
                    <div className="text-[9px] text-zinc-500 tabular-timecode">
                      {cand.duration_frames}f · {cand.motion_type} · {cand.category}
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Contact / Hitstop */}
        <div className="pt-2 border-t border-zinc-800 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
              contact &amp; hitstop
            </span>
            {beat.contact ? (
              <button
                type="button"
                disabled={isBeatLocked}
                onClick={() => patchBeat('contact', null)}
                className="text-[10px] text-zinc-500 hover:text-red-400 disabled:opacity-40"
              >
                clear
              </button>
            ) : (
              <button
                type="button"
                disabled={isBeatLocked}
                onClick={() =>
                  patchBeat('contact', {
                    hit_frame: Math.round((beat.frames.start + beat.frames.end) / 2),
                    bone_a: 'RightHand',
                    bone_b: 'Chest',
                    hitstop_frames: 3,
                    impulse_shake: 0.25,
                    target_dist_m: 0.08,
                  })
                }
                className="text-[10px] text-blue-400 hover:text-blue-300 disabled:opacity-40"
              >
                + add hit_frame
              </button>
            )}
          </div>
          {beat.contact && (
            <div className="space-y-1.5 p-2 rounded bg-zinc-900/60 border border-zinc-800">
              <div className="grid grid-cols-2 gap-1.5">
                <label className="text-[9px] text-zinc-400">
                  hit_frame
                  <input
                    type="number"
                    min={beat.frames.start}
                    max={beat.frames.end - 1}
                    disabled={isBeatLocked}
                    value={beat.contact.hit_frame}
                    onChange={(e) =>
                      patchBeat('contact', {
                        ...beat.contact!,
                        hit_frame: Math.max(
                          beat.frames.start,
                          Math.min(beat.frames.end - 1, Math.round(Number(e.target.value) || beat.frames.start)),
                        ),
                      })
                    }
                    className="w-full h-5 px-1.5 mt-0.5 bg-zinc-950 border border-zinc-800 rounded text-[10px] text-zinc-100 tabular-timecode"
                  />
                </label>
                <label className="text-[9px] text-zinc-400">
                  hitstop_frames (in-beat)
                  <input
                    type="number"
                    min={0}
                    max={12}
                    disabled={isBeatLocked}
                    value={beat.contact.hitstop_frames}
                    onChange={(e) =>
                      patchBeat('contact', {
                        ...beat.contact!,
                        hitstop_frames: Math.max(0, Math.min(12, Math.round(Number(e.target.value) || 0))),
                      })
                    }
                    className="w-full h-5 px-1.5 mt-0.5 bg-zinc-950 border border-zinc-800 rounded text-[10px] text-zinc-100 tabular-timecode"
                  />
                </label>
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                <label className="text-[9px] text-zinc-400">
                  bone_a
                  <select
                    disabled={isBeatLocked}
                    value={beat.contact.bone_a}
                    onChange={(e) =>
                      patchBeat('contact', { ...beat.contact!, bone_a: e.target.value as Vref22JointName })
                    }
                    className="w-full h-5 px-1 mt-0.5 bg-zinc-950 border border-zinc-800 rounded text-[10px] text-zinc-200"
                  >
                    {VREF22_JOINTS.map((j) => (
                      <option key={j} value={j}>
                        {j}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="text-[9px] text-zinc-400">
                  bone_b
                  <select
                    disabled={isBeatLocked}
                    value={beat.contact.bone_b}
                    onChange={(e) =>
                      patchBeat('contact', { ...beat.contact!, bone_b: e.target.value as Vref22JointName })
                    }
                    className="w-full h-5 px-1 mt-0.5 bg-zinc-950 border border-zinc-800 rounded text-[10px] text-zinc-200"
                  >
                    {VREF22_JOINTS.map((j) => (
                      <option key={j} value={j}>
                        {j}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                <label className="text-[9px] text-zinc-400">
                  impulse_shake
                  <input
                    type="number"
                    step={0.05}
                    min={0}
                    max={2}
                    disabled={isBeatLocked}
                    value={beat.contact.impulse_shake}
                    onChange={(e) =>
                      patchBeat('contact', { ...beat.contact!, impulse_shake: Math.max(0, Number(e.target.value) || 0) })
                    }
                    className="w-full h-5 px-1.5 mt-0.5 bg-zinc-950 border border-zinc-800 rounded text-[10px] text-zinc-100 tabular-timecode"
                  />
                </label>
                <label className="text-[9px] text-zinc-400">
                  target_dist_m
                  <input
                    type="number"
                    step={0.01}
                    min={0}
                    max={0.5}
                    disabled={isBeatLocked}
                    value={beat.contact.target_dist_m}
                    onChange={(e) =>
                      patchBeat('contact', { ...beat.contact!, target_dist_m: Math.max(0, Number(e.target.value) || 0) })
                    }
                    className="w-full h-5 px-1.5 mt-0.5 bg-zinc-950 border border-zinc-800 rounded text-[10px] text-zinc-100 tabular-timecode"
                  />
                </label>
              </div>
            </div>
          )}
        </div>
      </div>
    );
  };

  const renderPoseOverrideInspector = (
    actorId: string,
    joint: Vref22JointName,
    targetFrame: number,
    existing?: ManualPoseOverride,
  ) => {
    const lockPath = `pose.${actorId}.${joint}@${targetFrame}`;
    const locked = isPathLocked(lockPath, project.locks);

    const saveOverride = (next: ManualPoseOverride) => {
      onDispatchPatch([{ op: 'set', path: lockPath, value: next }], {
        reason: `Update manual pose override ${lockPath}`,
      });
    };

    const ensureAndPatch = (patch: Partial<ManualPoseOverride>) => {
      const base: ManualPoseOverride = existing ?? {
        id: makeId('pose'),
        actor_id: actorId,
        frame: targetFrame,
        joint,
        mode: 'additive',
        quat_xyzw: [0, 0, 0, 1],
        root_delta_xyz: joint === 'Hips' ? [0, 0, 0] : null,
        ease_in_frames: 4,
        ease_out_frames: 4,
      };
      saveOverride({ ...base, ...patch });
    };

    return (
      <div className="space-y-3">
        <div className="flex items-center justify-between gap-2 pb-2 border-b border-zinc-800">
          <div className="flex items-center gap-1.5 min-w-0">
            <Crosshair className="w-4 h-4 text-amber-400 shrink-0" />
            <div className="min-w-0">
              <div className="text-xs font-semibold text-zinc-100 truncate">
                {actorId} · {joint}
              </div>
              <div className="text-[10px] font-mono text-zinc-500">frame @{targetFrame}</div>
            </div>
          </div>
          <LockButton path={lockPath} locks={project.locks} onToggle={onToggleLock} />
        </div>

        {/* Post-QA reminder badge */}
        <div className="p-2 rounded border border-amber-500/40 bg-amber-950/25 text-[10px] text-amber-200 leading-snug">
          <strong>Post-QA Override:</strong> Manual FK/root overrides are applied{' '}
          <span className="underline">after</span> automated kinematic QA fixes so hand-posed keys are strictly preserved.
        </div>

        <div className="space-y-1">
          <span className="text-[10px] text-zinc-400">mode</span>
          <div className="grid grid-cols-2 gap-1">
            {(['additive', 'replace'] as const).map((m) => (
              <button
                key={m}
                type="button"
                disabled={locked}
                onClick={() => ensureAndPatch({ mode: m })}
                className={`h-6 rounded border text-[10px] ${
                  (existing?.mode ?? 'additive') === m
                    ? 'border-blue-500 bg-blue-500/20 text-blue-200'
                    : 'border-zinc-800 bg-zinc-900 text-zinc-400'
                }`}
              >
                {m}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-2 gap-1.5">
          <label className="text-[10px] text-zinc-400">
            ease_in_frames
            <input
              type="number"
              min={0}
              max={60}
              disabled={locked}
              value={existing?.ease_in_frames ?? 4}
              onChange={(e) =>
                ensureAndPatch({ ease_in_frames: Math.max(0, Math.round(Number(e.target.value) || 0)) })
              }
              className="w-full h-6 px-2 mt-0.5 bg-zinc-900 border border-zinc-800 rounded text-[11px] text-zinc-100 tabular-timecode"
            />
          </label>
          <label className="text-[10px] text-zinc-400">
            ease_out_frames
            <input
              type="number"
              min={0}
              max={60}
              disabled={locked}
              value={existing?.ease_out_frames ?? 4}
              onChange={(e) =>
                ensureAndPatch({ ease_out_frames: Math.max(0, Math.round(Number(e.target.value) || 0)) })
              }
              className="w-full h-6 px-2 mt-0.5 bg-zinc-900 border border-zinc-800 rounded text-[11px] text-zinc-100 tabular-timecode"
            />
          </label>
        </div>

        {joint === 'Hips' && (
          <Vec3Input
            label="root_delta_xyz (m)"
            value={existing?.root_delta_xyz ?? [0, 0, 0]}
            step={0.02}
            disabled={locked}
            onChange={(v) => ensureAndPatch({ root_delta_xyz: v })}
          />
        )}

        <div className="text-[10px] font-mono text-zinc-400 bg-zinc-900/70 border border-zinc-800 rounded px-2 py-1.5">
          quat_xyzw: [
          {(existing?.quat_xyzw ?? [0, 0, 0, 1]).map((n) => n.toFixed(3)).join(', ')}]
        </div>

        <div className="flex items-center gap-1.5">
          {!existing ? (
            <button
              type="button"
              disabled={locked}
              onClick={() => ensureAndPatch({})}
              className="flex-1 h-7 rounded bg-blue-600 hover:bg-blue-500 disabled:opacity-40 text-white text-[11px] font-medium"
            >
              Set Pose Key @f{targetFrame}
            </button>
          ) : (
            <button
              type="button"
              disabled={locked}
              onClick={() => {
                onDispatchPatch([{ op: 'remove', path: lockPath }], {
                  reason: `Clear pose override ${lockPath}`,
                });
                onSelect({ kind: 'actor', id: actorId });
              }}
              className="flex-1 h-7 rounded bg-red-950/60 hover:bg-red-900/60 border border-red-500/40 disabled:opacity-40 text-red-200 text-[11px] flex items-center justify-center gap-1"
            >
              <Trash2 className="w-3 h-3" />
              Clear Keyframe
            </button>
          )}
        </div>
      </div>
    );
  };

  const renderShotInspector = (shot: ShotSpec) => {
    const lockPath = `shot.${shot.id}`;
    const locked = isPathLocked(lockPath, project.locks);
    const hasCurve = Boolean(project.camera_curves[shot.id]);

    const patchShot = (field: string, value: unknown, coalesceKey?: string) => {
      onDispatchPatch([{ op: 'replace', path: `shot.${shot.id}.${field}`, value }], {
        coalesceKey,
        reason: `Update shot ${shot.id}.${field}`,
      });
    };

    const toggleSubject = (actorId: string) => {
      const next = shot.subject_ids.includes(actorId)
        ? shot.subject_ids.filter((id) => id !== actorId)
        : [...shot.subject_ids, actorId];
      patchShot('subject_ids', next);
    };

    const handleConvertToBezier = () => {
      const curve =
        project.camera_curves[shot.id] ?? createDefaultCameraCurve(shot, project, frameBuffer);
      onDispatchPatch(
        [
          { op: 'set', path: `camera_curve.${shot.id}`, value: curve },
          { op: 'replace', path: `shot.${shot.id}.use_curve`, value: true },
        ],
        { reason: `Convert shot ${shot.id} to Bezier curve` },
      );
      onOpenCurveEditor();
    };

    return (
      <div className="space-y-3">
        <div className="flex items-center justify-between gap-2 pb-2 border-b border-zinc-800">
          <div className="flex items-center gap-1.5 min-w-0">
            <Video className="w-4 h-4 text-sky-400 shrink-0" />
            <div className="min-w-0">
              <div className="text-xs font-semibold text-zinc-100 truncate">{shot.id}</div>
              <div className="text-[10px] text-zinc-500 tabular-timecode">
                [{shot.frames.start}, {shot.frames.end}) · {shot.frames.end - shot.frames.start}f
              </div>
            </div>
          </div>
          <div className="flex items-center gap-1 shrink-0">
            <LockButton path={lockPath} locks={project.locks} onToggle={onToggleLock} />
            <button
              type="button"
              disabled={locked || project.shots.length <= 1}
              onClick={() => {
                onDispatchPatch([{ op: 'remove', path: lockPath }], { reason: `Delete shot ${shot.id}` });
                onSelect(null);
              }}
              className="p-1 rounded text-zinc-500 hover:text-red-400 hover:bg-zinc-800 disabled:opacity-40"
              title="Delete shot"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* 32-preset dropdown */}
        <label className="block space-y-1">
          <span className="text-[10px] text-zinc-400">preset (32 camera presets)</span>
          <select
            disabled={locked}
            value={shot.preset}
            onChange={(e) => patchShot('preset', e.target.value as CameraPreset)}
            className="w-full h-7 px-2 text-[11px] bg-zinc-900 border border-zinc-800 rounded text-zinc-100 disabled:opacity-50"
          >
            {CAMERA_PRESETS.map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </select>
        </label>

        {/* Subject IDs */}
        <div className="space-y-1">
          <span className="text-[10px] text-zinc-400">subject_ids</span>
          <div className="flex flex-wrap gap-1">
            {project.cast.map((actor) => {
              const active = shot.subject_ids.includes(actor.id);
              return (
                <button
                  key={actor.id}
                  type="button"
                  disabled={locked}
                  onClick={() => toggleSubject(actor.id)}
                  className={`px-2 py-0.5 rounded-full border text-[10px] flex items-center gap-1 ${
                    active
                      ? 'border-blue-500 bg-blue-500/20 text-zinc-100'
                      : 'border-zinc-800 bg-zinc-900 text-zinc-500'
                  }`}
                >
                  <span
                    className="w-2 h-2 rounded-full"
                    style={{ backgroundColor: actor.color }}
                  />
                  {actor.name}
                </button>
              );
            })}
          </div>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <label className="text-[10px] text-zinc-400">
            lens_mm
            <input
              type="number"
              min={12}
              max={150}
              step={1}
              disabled={locked}
              value={shot.lens_mm}
              onChange={(e) =>
                patchShot('lens_mm', Math.max(12, Math.min(150, Number(e.target.value) || 35)), `shot:${shot.id}:lens`)
              }
              className="w-full h-6 px-2 mt-0.5 bg-zinc-900 border border-zinc-800 rounded text-[11px] text-zinc-100 tabular-timecode"
            />
          </label>
          <label className="text-[10px] text-zinc-400">
            distance_m
            <input
              type="number"
              min={0.5}
              max={30}
              step={0.1}
              disabled={locked}
              value={shot.distance_m}
              onChange={(e) =>
                patchShot('distance_m', Math.max(0.5, Number(e.target.value) || 3.5), `shot:${shot.id}:dist`)
              }
              className="w-full h-6 px-2 mt-0.5 bg-zinc-900 border border-zinc-800 rounded text-[11px] text-zinc-100 tabular-timecode"
            />
          </label>
          <label className="text-[10px] text-zinc-400">
            height_m
            <input
              type="number"
              min={0.1}
              max={12}
              step={0.05}
              disabled={locked}
              value={shot.height_m}
              onChange={(e) =>
                patchShot('height_m', Math.max(0.1, Number(e.target.value) || 1.5), `shot:${shot.id}:height`)
              }
              className="w-full h-6 px-2 mt-0.5 bg-zinc-900 border border-zinc-800 rounded text-[11px] text-zinc-100 tabular-timecode"
            />
          </label>
          <label className="text-[10px] text-zinc-400">
            azimuth_deg
            <input
              type="number"
              min={-180}
              max={180}
              step={1}
              disabled={locked}
              value={shot.azimuth_deg}
              onChange={(e) =>
                patchShot('azimuth_deg', Number(e.target.value) || 0, `shot:${shot.id}:az`)
              }
              className="w-full h-6 px-2 mt-0.5 bg-zinc-900 border border-zinc-800 rounded text-[11px] text-zinc-100 tabular-timecode"
            />
          </label>
          <label className="text-[10px] text-zinc-400">
            roll_deg
            <input
              type="number"
              min={-45}
              max={45}
              step={0.5}
              disabled={locked}
              value={shot.roll_deg}
              onChange={(e) =>
                patchShot('roll_deg', Number(e.target.value) || 0, `shot:${shot.id}:roll`)
              }
              className="w-full h-6 px-2 mt-0.5 bg-zinc-900 border border-zinc-800 rounded text-[11px] text-zinc-100 tabular-timecode"
            />
          </label>
          <label className="text-[10px] text-zinc-400">
            shake_intensity
            <input
              type="number"
              min={0}
              max={1}
              step={0.02}
              disabled={locked}
              value={shot.shake_intensity}
              onChange={(e) =>
                patchShot(
                  'shake_intensity',
                  Math.max(0, Math.min(1, Number(e.target.value) || 0)),
                  `shot:${shot.id}:shake`,
                )
              }
              className="w-full h-6 px-2 mt-0.5 bg-zinc-900 border border-zinc-800 rounded text-[11px] text-zinc-100 tabular-timecode"
            />
          </label>
        </div>

        <label className="flex items-center gap-1.5 text-[11px] text-zinc-300 cursor-pointer">
          <input
            type="checkbox"
            disabled={locked}
            checked={shot.cross_axis_allowed}
            onChange={(e) => patchShot('cross_axis_allowed', e.target.checked)}
            className="accent-amber-500"
          />
          cross_axis_allowed (allow 180° cross)
        </label>

        {/* Convert to Bezier Curve */}
        <div className="pt-2 border-t border-zinc-800 space-y-1.5">
          <button
            type="button"
            disabled={locked}
            onClick={handleConvertToBezier}
            className="w-full h-7 px-2 rounded bg-sky-600/90 hover:bg-sky-500 disabled:opacity-40 text-white text-[11px] font-medium flex items-center justify-center gap-1.5"
          >
            <Activity className="w-3.5 h-3.5" />
            {hasCurve && shot.use_curve ? 'Edit Bezier Curve' : 'Convert to Bezier Curve'}
          </button>
          {hasCurve && (
            <label className="flex items-center gap-1.5 text-[10px] text-zinc-400 cursor-pointer">
              <input
                type="checkbox"
                disabled={locked}
                checked={shot.use_curve}
                onChange={(e) => patchShot('use_curve', e.target.checked)}
                className="accent-sky-500"
              />
              use_curve (override preset)
            </label>
          )}
        </div>

        <label className="block space-y-1">
          <span className="text-[10px] text-zinc-400">notes</span>
          <textarea
            rows={2}
            disabled={locked}
            value={shot.notes}
            onChange={(e) => patchShot('notes', e.target.value, `shot:${shot.id}:notes`)}
            className="w-full px-2 py-1 text-[11px] bg-zinc-900 border border-zinc-800 rounded text-zinc-200 resize-none outline-none"
          />
        </label>
      </div>
    );
  };

  const renderEmptyInspector = () => (
    <div className="space-y-4">
      <div className="pb-2 border-b border-zinc-800">
        <div className="text-xs font-semibold text-zinc-200 flex items-center gap-1.5">
          <Sparkles className="w-3.5 h-3.5 text-blue-400" />
          Viewport &amp; Camera Rules
        </div>
        <p className="text-[10px] text-zinc-500 mt-0.5">
          Click an actor, joint, prop, beat, or shot to inspect and lock properties.
        </p>
      </div>

      {/* Render pass preview */}
      <label className="block space-y-1">
        <span className="text-[10px] text-zinc-400">Preview Pass</span>
        <select
          value={displayOptions.passPreview}
          onChange={(e) => onSetPassPreview(e.target.value as RenderPassMode)}
          className="w-full h-7 px-2 text-[11px] bg-zinc-900 border border-zinc-800 rounded text-zinc-100"
        >
          <option value="color_clay">color_clay (Matcap + Visor)</option>
          <option value="true_grey">true_grey (50% Neutral)</option>
          <option value="depth">depth (Inverse 1/z)</option>
          <option value="normal">normal (Camera RGB)</option>
          <option value="id_mask">id_mask (Flat Entity ID)</option>
        </select>
      </label>

      {/* Global prop display mode */}
      <div className="space-y-1">
        <span className="text-[10px] text-zinc-400">Prop Cuboid Mode</span>
        <div className="grid grid-cols-3 gap-1">
          {(['solid', 'wireframe', 'ghost'] as const).map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => onSetPropDisplayMode(m)}
              className={`h-6 rounded border text-[10px] ${
                displayOptions.propDisplayMode === m
                  ? 'border-blue-500 bg-blue-500/20 text-blue-200'
                  : 'border-zinc-800 bg-zinc-900 text-zinc-400 hover:text-zinc-200'
              }`}
            >
              {m}
            </button>
          ))}
        </div>
      </div>

      {/* Readability toggles */}
      <div className="space-y-1.5">
        <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
          Zero-Light Overlays
        </span>
        {(
          [
            ['showVisor', 'Head +Z Visor Strip'],
            ['limbLuminance', 'L/R Limb ±6% Luminance'],
            ['showMarks', 'Spike-Tape & Path Ribbons'],
            ['showAxis180', '180° Line-of-Action & Ray'],
            ['showPiP', 'Shot Camera PiP Inset'],
            ['showSafeFrames', 'Safe Frame Guides'],
          ] as const
        ).map(([key, label]) => (
          <label key={key} className="flex items-center justify-between text-[11px] text-zinc-300 cursor-pointer">
            <span>{label}</span>
            <input
              type="checkbox"
              checked={displayOptions[key]}
              onChange={() => onToggleDisplayOption(key)}
              className="accent-blue-500"
            />
          </label>
        ))}
      </div>

      {/* Camera Rules */}
      <div className="pt-2 border-t border-zinc-800 space-y-1.5">
        <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
          Camera Rules
        </span>
        <label className="flex items-center justify-between text-[11px] text-zinc-300 cursor-pointer">
          <span>enforce_180_axis</span>
          <input
            type="checkbox"
            checked={project.camera_rules.enforce_180_axis}
            onChange={(e) =>
              onDispatchPatch([
                { op: 'replace', path: 'camera_rules.enforce_180_axis', value: e.target.checked },
              ])
            }
            className="accent-blue-500"
          />
        </label>
        <label className="flex items-center justify-between text-[11px] text-zinc-300 cursor-pointer">
          <span>avoid_occlusion</span>
          <input
            type="checkbox"
            checked={project.camera_rules.avoid_occlusion}
            onChange={(e) =>
              onDispatchPatch([
                { op: 'replace', path: 'camera_rules.avoid_occlusion', value: e.target.checked },
              ])
            }
            className="accent-blue-500"
          />
        </label>
        <div className="flex items-center justify-between text-[11px] text-zinc-300">
          <span>axis_side</span>
          <button
            type="button"
            onClick={() =>
              onDispatchPatch([
                {
                  op: 'replace',
                  path: 'camera_rules.axis_side',
                  value: project.camera_rules.axis_side === 1 ? -1 : 1,
                },
              ])
            }
            className="px-2 py-0.5 rounded bg-zinc-900 border border-zinc-800 font-mono text-[10px] hover:bg-zinc-800"
          >
            {project.camera_rules.axis_side === 1 ? '+1 (near)' : '-1 (far)'}
          </button>
        </div>
      </div>

      {/* Active Locks */}
      <div className="pt-2 border-t border-zinc-800 space-y-1.5">
        <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500 flex items-center gap-1">
          <Lock className="w-3 h-3 text-amber-400" />
          Active Locks ({project.locks.length})
        </div>
        {project.locks.length === 0 ? (
          <div className="text-[10px] text-zinc-600">No paths locked.</div>
        ) : (
          <div className="space-y-1">
            {project.locks.map((l) => (
              <div
                key={l.path}
                className="flex items-center justify-between gap-1 px-2 py-1 rounded bg-amber-950/20 border border-amber-600/30 text-[10px]"
              >
                <span className="font-mono text-amber-200 truncate">{l.path}</span>
                <button
                  type="button"
                  onClick={() => onToggleLock(l.path)}
                  className="text-amber-400 hover:text-zinc-100 shrink-0"
                  title="Unlock"
                >
                  <Unlock className="w-3 h-3" />
                </button>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );

  let body: React.ReactNode = null;
  if (selection?.kind === 'prop') {
    const prop = project.stage.props.find((p) => p.id === selection.id);
    body = prop ? renderPropInspector(prop) : renderEmptyInspector();
  } else if (selection?.kind === 'prop_event') {
    const prop = project.stage.props.find((p) => p.id === selection.propId);
    body = prop ? renderPropInspector(prop, selection.eventIndex) : renderEmptyInspector();
  } else if (selection?.kind === 'actor') {
    const actor = project.cast.find((a) => a.id === selection.id);
    body = actor ? renderActorInspector(actor) : renderEmptyInspector();
  } else if (selection?.kind === 'beat') {
    const beat = project.beats.find((b) => b.id === selection.id);
    body = beat ? renderBeatInspector(beat) : renderEmptyInspector();
  } else if (selection?.kind === 'shot') {
    const shot = project.shots.find((s) => s.id === selection.id);
    body = shot ? renderShotInspector(shot) : renderEmptyInspector();
  } else if (selection?.kind === 'joint') {
    const tf = selection.frame ?? frame;
    const ov = project.manual_pose_overrides.find(
      (o) => o.actor_id === selection.actorId && o.joint === selection.joint && o.frame === tf,
    );
    body = renderPoseOverrideInspector(selection.actorId, selection.joint, tf, ov);
  } else if (selection?.kind === 'pose_override') {
    const ov = project.manual_pose_overrides.find((o) => o.id === selection.id);
    body = ov
      ? renderPoseOverrideInspector(ov.actor_id, ov.joint, ov.frame, ov)
      : renderEmptyInspector();
  } else {
    body = renderEmptyInspector();
  }

  return (
    <aside className="w-[288px] shrink-0 bg-zinc-950 border-l border-zinc-800 flex flex-col min-h-0 overflow-hidden">
      <div className="px-3 py-2 border-b border-zinc-800 bg-zinc-900/50 flex items-center justify-between">
        <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
          Inspector
        </span>
        {selection && (
          <button
            type="button"
            onClick={() => onSelect(null)}
            className="text-[10px] text-zinc-500 hover:text-zinc-200"
          >
            clear
          </button>
        )}
      </div>
      <div className="flex-1 overflow-y-auto p-3 min-h-0">{body}</div>
      {project.manual_pose_overrides.length > 0 && selection?.kind !== 'pose_override' && (
        <div className="px-3 py-1.5 border-t border-zinc-800 bg-zinc-900/40 text-[10px] text-zinc-400 flex items-center justify-between">
          <span>Pose overrides (post-QA)</span>
          <span className="font-mono text-amber-300 tabular-timecode">
            {project.manual_pose_overrides.length} key(s)
          </span>
        </div>
      )}
    </aside>
  );
};
