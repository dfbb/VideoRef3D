import { create } from 'zustand';
import {
  DEFAULT_DURATION_FRAMES,
  type AppSettings,
  type ExportRequestJob,
  type LockEntry,
  type PatchOp,
  type ProjectState,
  type PropDisplayMode,
  type PublicLLMModel,
  type QAIssue,
  type RenderPassMode,
  type SelectionTarget,
  type StudioMode,
  type ThinkingMode,
} from '../types/project';
import { FrameBuffer, type Vrf1Packet } from '../net/vrf1';
import type { WsConnectionStatus } from '../net/wsClient';

export type ToastKind = 'info' | 'success' | 'warning' | 'error';

export interface ToastMessage {
  id: number;
  kind: ToastKind;
  message: string;
  durationMs: number;
}

export type DisplayToggleKey =
  | 'limbLuminance'
  | 'showMarks'
  | 'showAxis180'
  | 'showSafeFrames'
  | 'showVisor'
  | 'showPiP';

export interface StateSyncPayload {
  project?: ProjectState | null;
  state?: ProjectState | null;
  rev: number;
  qa_issues?: QAIssue[];
  skipped_locked?: string[];
}

function hasLockedDescendant(path: string, locks: readonly LockEntry[]): boolean {
  const prefix = `${path}.`;
  return locks.some((entry) => {
    const locked = entry.path.trim();
    return locked.length > 0 && locked.startsWith(prefix);
  });
}

/**
 * Hierarchical dot-delimited lock matcher mirroring backend `locks.py`:
 * locking `beat.b1` locks `beat.b1` and `beat.b1.clip`, NOT `beat.b10`.
 */
export function isPathLocked(path: string, locks: readonly LockEntry[]): boolean {
  const target = path.trim();
  if (!target) return false;
  for (const entry of locks) {
    const locked = entry.path.trim();
    if (!locked) continue;
    if (target === locked || target.startsWith(`${locked}.`)) {
      return true;
    }
  }
  return false;
}

/** Mirrors backend `filter_locked_ops` (also blocks `remove` of a locked descendant's parent). */
export function filterLockedOps(
  ops: readonly PatchOp[],
  locks: readonly LockEntry[],
): { allowed: PatchOp[]; skippedLocked: string[] } {
  const allowed: PatchOp[] = [];
  const skippedLocked: string[] = [];
  for (const op of ops) {
    const target = op.path.trim();
    const blocked =
      isPathLocked(target, locks) ||
      (op.op === 'remove' && hasLockedDescendant(target, locks));
    if (blocked) {
      skippedLocked.push(op.path);
    } else {
      allowed.push(op);
    }
  }
  return { allowed, skippedLocked };
}

function clampFrame(frame: number, durationFrames: number): number {
  const maxFrame = Math.max(0, durationFrames - 1);
  const rounded = Math.round(frame);
  if (!Number.isFinite(rounded)) return 0;
  return Math.max(0, Math.min(maxFrame, rounded));
}

function configureBufferForProject(fb: FrameBuffer, project: ProjectState): void {
  const actorIds = project.cast.map((_, idx) => idx);
  const propIds = project.stage.props.map((_, idx) => idx);
  const totalFrames = Math.max(1, project.duration_frames || DEFAULT_DURATION_FRAMES);
  fb.configure(totalFrames, actorIds, propIds, 22);
}

let toastSeq = 0;

export interface StudioState {
  project: ProjectState | null;
  projectId: string | null;
  rev: number;
  mode: StudioMode;
  selection: SelectionTarget;
  frame: number;
  playing: boolean;
  loop: boolean;
  qaIssues: QAIssue[];
  models: PublicLLMModel[];
  selectedModel: string | null;
  thinking: ThinkingMode;

  // Viewport display toggles
  propDisplayMode: PropDisplayMode;
  limbLuminance: boolean;
  showMarks: boolean;
  showAxis180: boolean;
  showSafeFrames: boolean;
  showVisor: boolean;
  showPiP: boolean;
  passPreview: RenderPassMode;

  // Binary VRF1 buffer & reactive version counter
  frameBuffer: FrameBuffer;
  frameVersion: number;

  // Session / export / feedback state
  connectionStatus: WsConnectionStatus;
  pendingExportJob: ExportRequestJob | null;
  toast: ToastMessage | null;
  isBusy: boolean;
  busyLabel: string | null;
  skippedLocked: string[];

  // Actions
  setProject: (project: ProjectState | null, projectId?: string | null) => void;
  applyStateSync: (sync: StateSyncPayload) => void;
  setRev: (rev: number) => void;
  setMode: (mode: StudioMode) => void;
  setSelection: (selection: SelectionTarget) => void;
  setFrame: (frame: number) => void;
  stepFrame: (delta: number) => void;
  setPlaying: (playing: boolean) => void;
  togglePlaying: () => void;
  setLoop: (loop: boolean) => void;
  setQaIssues: (issues: QAIssue[]) => void;
  setSettings: (settings: Partial<AppSettings>) => void;
  setSelectedModel: (model: string | null) => void;
  setThinking: (thinking: ThinkingMode) => void;
  setPropDisplayMode: (mode: PropDisplayMode) => void;
  setPassPreview: (pass: RenderPassMode) => void;
  toggleDisplayOption: (key: DisplayToggleKey) => void;
  setDisplayOption: (key: DisplayToggleKey, value: boolean) => void;
  mergeVrf1Packet: (pkt: Vrf1Packet) => void;
  resetFrameBuffer: () => void;
  setConnectionStatus: (status: WsConnectionStatus) => void;
  setPendingExportJob: (job: ExportRequestJob | null) => void;
  showToast: (message: string, kind?: ToastKind, durationMs?: number) => void;
  clearToast: () => void;
  setBusy: (busy: boolean, label?: string | null) => void;
  setSkippedLocked: (paths: string[]) => void;
}

export const useStudioStore = create<StudioState>((set, get) => ({
  project: null,
  projectId: null,
  rev: 0,
  mode: 'stage',
  selection: null,
  frame: 0,
  playing: false,
  loop: true,
  qaIssues: [],
  models: [],
  selectedModel: null,
  thinking: 'none',

  propDisplayMode: 'solid',
  limbLuminance: true,
  showMarks: true,
  showAxis180: true,
  showSafeFrames: false,
  showVisor: true,
  showPiP: true,
  passPreview: 'color_clay',

  frameBuffer: new FrameBuffer(),
  frameVersion: 0,

  connectionStatus: 'disconnected',
  pendingExportJob: null,
  toast: null,
  isBusy: false,
  busyLabel: null,
  skippedLocked: [],

  setProject: (project, explicitId) => {
    const fb = get().frameBuffer;
    if (project) {
      configureBufferForProject(fb, project);
      const nextFrame = clampFrame(get().frame, project.duration_frames);
      set((s) => ({
        project,
        projectId: explicitId !== undefined ? explicitId : (project.id ?? s.projectId),
        rev: project.rev,
        frame: nextFrame,
        frameVersion: s.frameVersion + 1,
      }));
    } else {
      fb.clear();
      set((s) => ({
        project: null,
        projectId: explicitId !== undefined ? explicitId : null,
        rev: 0,
        selection: null,
        frame: 0,
        playing: false,
        qaIssues: [],
        skippedLocked: [],
        frameVersion: s.frameVersion + 1,
      }));
    }
  },

  applyStateSync: (sync) => {
    const incoming = sync.project ?? sync.state ?? undefined;
    const current = get();
    if (incoming) {
      configureBufferForProject(current.frameBuffer, incoming);
    }
    const duration =
      incoming?.duration_frames ??
      current.project?.duration_frames ??
      DEFAULT_DURATION_FRAMES;

    set((s) => ({
      project: incoming !== undefined ? incoming : s.project,
      projectId: incoming?.id ?? s.projectId,
      rev: typeof sync.rev === 'number' ? sync.rev : (incoming?.rev ?? s.rev),
      frame: clampFrame(s.frame, duration),
      qaIssues: sync.qa_issues !== undefined ? sync.qa_issues : s.qaIssues,
      skippedLocked:
        sync.skipped_locked !== undefined ? sync.skipped_locked : s.skippedLocked,
    }));
  },

  setRev: (rev) => set({ rev }),
  setMode: (mode) => set({ mode }),
  setSelection: (selection) => set({ selection }),

  setFrame: (frame) => {
    const duration = get().project?.duration_frames ?? DEFAULT_DURATION_FRAMES;
    set({ frame: clampFrame(frame, duration) });
  },

  stepFrame: (delta) => {
    const { frame, loop, project } = get();
    const duration = Math.max(1, project?.duration_frames ?? DEFAULT_DURATION_FRAMES);
    const raw = Math.round(frame + delta);
    if (loop) {
      const wrapped = ((raw % duration) + duration) % duration;
      set({ frame: wrapped });
    } else {
      const clamped = Math.max(0, Math.min(duration - 1, raw));
      set({ frame: clamped, ...(clamped === duration - 1 && delta > 0 ? { playing: false } : {}) });
    }
  },

  setPlaying: (playing) => set({ playing }),
  togglePlaying: () => set((s) => ({ playing: !s.playing })),
  setLoop: (loop) => set({ loop }),
  setQaIssues: (qaIssues) => set({ qaIssues }),

  setSettings: (settings) =>
    set((s) => {
      const nextModels = settings.models ?? s.models;
      let nextSelected = s.selectedModel;
      if (settings.default_model !== undefined && nextSelected === null) {
        nextSelected = settings.default_model;
      }
      if (nextSelected && nextModels.length > 0) {
        const exists = nextModels.some((m) => m.model === nextSelected);
        if (!exists) {
          nextSelected = settings.default_model ?? nextModels[0].model;
        }
      } else if (!nextSelected && nextModels.length > 0) {
        const defaultEntry = nextModels.find((m) => m.is_default);
        nextSelected = settings.default_model ?? defaultEntry?.model ?? nextModels[0].model;
      }
      return {
        models: nextModels,
        selectedModel: nextSelected,
        thinking: settings.thinking ?? s.thinking,
      };
    }),

  setSelectedModel: (selectedModel) => set({ selectedModel }),
  setThinking: (thinking) => set({ thinking }),
  setPropDisplayMode: (propDisplayMode) => set({ propDisplayMode }),
  setPassPreview: (passPreview) => set({ passPreview }),

  toggleDisplayOption: (key) => set((s) => ({ [key]: !s[key] })),
  setDisplayOption: (key, value) => set({ [key]: value }),

  mergeVrf1Packet: (pkt) => {
    const fb = get().frameBuffer;
    fb.mergePacket(pkt);
    set((s) => ({
      rev: pkt.rev > s.rev ? pkt.rev : s.rev,
      frameVersion: s.frameVersion + 1,
    }));
  },

  resetFrameBuffer: () => {
    get().frameBuffer.clear();
    set((s) => ({ frameVersion: s.frameVersion + 1 }));
  },

  setConnectionStatus: (connectionStatus) => set({ connectionStatus }),
  setPendingExportJob: (pendingExportJob) => set({ pendingExportJob }),

  showToast: (message, kind = 'info', durationMs = 4000) =>
    set({
      toast: {
        id: ++toastSeq,
        kind,
        message,
        durationMs,
      },
    }),

  clearToast: () => set({ toast: null }),
  setBusy: (isBusy, label = null) => set({ isBusy, busyLabel: isBusy ? label : null }),
  setSkippedLocked: (skippedLocked) => set({ skippedLocked }),
}));
