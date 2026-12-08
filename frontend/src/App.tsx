import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Camera,
  Eye,
  Focus,
  Layers,
  X,
} from 'lucide-react';
import {
  DEFAULT_DURATION_FRAMES,
  type ExportPassName,
  type ExportRequestJob,
  type ManualPoseOverride,
  type MissingClipRecord,
  type MotionSearchItem,
  type PatchOp,
  type ProjectState,
  type ProjectSummary,
  type RenderPassMode,
  type RigProfile,
  type StudioMode,
  type ThinkingMode,
} from './types/project';
import { apiClient, ApiError } from './net/apiClient';
import { StudioWsClient } from './net/wsClient';
import { isPathLocked, useStudioStore } from './store/studioStore';
import {
  SceneController,
  type GizmoMode,
  type GizmoSpace,
  type TransformEvent,
} from './viewport/sceneController';
import {
  runMultiPassExport,
  triggerBlobDownload,
  type ExportProgress,
  type ExportResult,
} from './export/exporter';
import { TopBar } from './ui/TopBar';
import { LeftDrawer } from './ui/LeftDrawer';
import { Inspector } from './ui/Inspector';
import { Timeline } from './ui/Timeline';
import { BezierEditor } from './ui/BezierEditor';
import { MotionLibraryModal } from './ui/MotionLibraryModal';
import { ExportPanel } from './ui/ExportPanel';
import {
  applyLocalPatchOps,
  isExactPathLocked,
  makeDemoProject,
  makeId,
  roundVec3,
  type DispatchPatchFn,
  type ToggleLockFn,
} from './ui/studioHelpers';

interface LocalHistoryEntry {
  snapshot: ProjectState;
  coalesceKey?: string;
}

function isEditableElement(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  return (
    tag === 'INPUT' ||
    tag === 'TEXTAREA' ||
    tag === 'SELECT' ||
    target.isContentEditable
  );
}

export const App: React.FC = () => {
  const project = useStudioStore((s) => s.project);
  const rev = useStudioStore((s) => s.rev);
  const mode = useStudioStore((s) => s.mode);
  const selection = useStudioStore((s) => s.selection);
  const frame = useStudioStore((s) => s.frame);
  const playing = useStudioStore((s) => s.playing);
  const loop = useStudioStore((s) => s.loop);
  const qaIssues = useStudioStore((s) => s.qaIssues);
  const models = useStudioStore((s) => s.models);
  const selectedModel = useStudioStore((s) => s.selectedModel);
  const thinking = useStudioStore((s) => s.thinking);
  const propDisplayMode = useStudioStore((s) => s.propDisplayMode);
  const limbLuminance = useStudioStore((s) => s.limbLuminance);
  const showMarks = useStudioStore((s) => s.showMarks);
  const showAxis180 = useStudioStore((s) => s.showAxis180);
  const showSafeFrames = useStudioStore((s) => s.showSafeFrames);
  const showVisor = useStudioStore((s) => s.showVisor);
  const showPiP = useStudioStore((s) => s.showPiP);
  const passPreview = useStudioStore((s) => s.passPreview);
  const frameBuffer = useStudioStore((s) => s.frameBuffer);
  const frameVersion = useStudioStore((s) => s.frameVersion);
  const connectionStatus = useStudioStore((s) => s.connectionStatus);
  const pendingExportJob = useStudioStore((s) => s.pendingExportJob);
  const toast = useStudioStore((s) => s.toast);
  const isBusy = useStudioStore((s) => s.isBusy);
  const busyLabel = useStudioStore((s) => s.busyLabel);

  const [quickPrompt, setQuickPrompt] = useState('');
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [missingClips, setMissingClips] = useState<MissingClipRecord[]>([]);
  const [rigProfiles, setRigProfiles] = useState<RigProfile[] | undefined>(undefined);
  const [isOfflineDemo, setIsOfflineDemo] = useState(false);
  const [webglError, setWebglError] = useState<string | null>(null);

  const [gizmoMode, setGizmoMode] = useState<GizmoMode>('translate');
  const [gizmoSpace, setGizmoSpace] = useState<GizmoSpace>('world');
  const [useShotCameraAsMain, setUseShotCameraAsMain] = useState(false);
  const [curveOpen, setCurveOpen] = useState(false);

  const [motionModalOpen, setMotionModalOpen] = useState(false);
  const [motionModalBeatId, setMotionModalBeatId] = useState<string | null>(null);

  const [isExporting, setIsExporting] = useState(false);
  const [exportProgress, setExportProgress] = useState<ExportProgress | null>(null);
  const [lastExportResult, setLastExportResult] = useState<ExportResult | null>(null);
  const exportAbortRef = useRef<AbortController | null>(null);

  const [localHistoryCounts, setLocalHistoryCounts] = useState({ undo: 0, redo: 0 });
  const undoStackRef = useRef<LocalHistoryEntry[]>([]);
  const redoStackRef = useRef<LocalHistoryEntry[]>([]);

  const viewportHostRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const controllerRef = useRef<SceneController | null>(null);
  const wsRef = useRef<StudioWsClient | null>(null);
  const isOfflineDemoRef = useRef(false);

  useEffect(() => {
    isOfflineDemoRef.current = isOfflineDemo;
  }, [isOfflineDemo]);

  const showToast = useStudioStore((s) => s.showToast);

  // Auto-dismiss toast
  useEffect(() => {
    if (!toast) return;
    const timer = setTimeout(() => {
      if (useStudioStore.getState().toast?.id === toast.id) {
        useStudioStore.getState().clearToast();
      }
    }, toast.durationMs);
    return () => clearTimeout(timer);
  }, [toast]);

  // Core patch dispatcher (supports WS live session, REST fallback, and offline demo)
  const dispatchPatch: DispatchPatchFn = useCallback((ops, options = {}) => {
    if (ops.length === 0) return;
    const state = useStudioStore.getState();
    const current = state.project;
    if (!current) return;

    const { next, skippedLocked, applied } = applyLocalPatchOps(current, ops);
    if (skippedLocked.length > 0) {
      state.setSkippedLocked(skippedLocked);
      state.showToast(`Locked path skipped: ${skippedLocked.join(', ')}`, 'warning', 3200);
    }
    if (applied === 0) return;

    const ws = wsRef.current;
    const online = !isOfflineDemoRef.current && ws !== null && ws.status === 'connected';

    if (online && ws) {
      // Optimistically apply for silky dragging while server remains source of truth
      useStudioStore.setState({ project: next });
      ws.sendPatch(ops, {
        coalesceKey: options.coalesceKey,
        reason: options.reason,
        throttled: options.throttled,
      });
      return;
    }

    // Offline / local optimistic history with coalesceKey support
    const prevStack = undoStackRef.current;
    const last = prevStack[prevStack.length - 1];
    if (!options.coalesceKey || !last || last.coalesceKey !== options.coalesceKey) {
      prevStack.push({ snapshot: structuredClone(current), coalesceKey: options.coalesceKey });
      if (prevStack.length > 80) prevStack.shift();
    }
    redoStackRef.current = [];
    setLocalHistoryCounts({ undo: prevStack.length, redo: 0 });
    useStudioStore.setState({ project: next, rev: next.rev });

    // If project is server-backed but WS temporarily dropped, best-effort REST commit on non-throttled ops
    if (!isOfflineDemoRef.current && state.projectId && !options.throttled) {
      void apiClient
        .sendCommand(state.projectId, {
          base_rev: current.rev,
          ops,
          reason: options.reason,
          source: 'ui',
          coalesce_key: options.coalesceKey ?? null,
        })
        .then((res) => {
          useStudioStore.getState().applyStateSync({
            project: res.project,
            rev: res.rev,
            qa_issues: res.qa_issues,
            skipped_locked: res.skipped_locked,
          });
          wsRef.current?.setBaseRev(res.rev);
        })
        .catch((err) => {
          if (err instanceof ApiError && err.isRevConflict && state.projectId) {
            void apiClient.getProject(state.projectId).then((fresh) => {
              useStudioStore.getState().setProject(fresh, fresh.id);
              wsRef.current?.setBaseRev(fresh.rev);
            });
            state.showToast('Revision conflict resolved — synced latest server state.', 'warning');
          }
        });
    }
  }, []);

  const handleToggleLock: ToggleLockFn = useCallback((path, reason) => {
    const state = useStudioStore.getState();
    const current = state.project;
    if (!current) return;
    const lockedNow = isExactPathLocked(path, current.locks);
    const nextLocked = !lockedNow;

    const ws = wsRef.current;
    if (!isOfflineDemoRef.current && ws && ws.status === 'connected') {
      ws.sendCommand('set_lock', { paths: [path], locked: nextLocked }, undefined, reason);
      const nextLocks = nextLocked
        ? [...current.locks, { path, reason: reason ?? 'UI lock', locked_by: 'user' as const }]
        : current.locks.filter((l) => l.path.trim() !== path.trim());
      useStudioStore.setState({ project: { ...current, locks: nextLocks } });
      return;
    }

    const op: PatchOp = nextLocked
      ? { op: 'add', path: 'locks', value: { path, reason: reason ?? 'UI lock', locked_by: 'user' } }
      : { op: 'remove', path: 'locks', value: path };
    const { next } = applyLocalPatchOps(current, [op]);
    undoStackRef.current.push({ snapshot: structuredClone(current) });
    redoStackRef.current = [];
    setLocalHistoryCounts({ undo: undoStackRef.current.length, redo: 0 });
    useStudioStore.setState({ project: next, rev: next.rev });
  }, []);

  // Build PatchOps from Three.js TransformControls events
  const transformEventToOps = useCallback(
    (ev: TransformEvent): { ops: PatchOp[]; lockPath: string } | null => {
      const current = useStudioStore.getState().project;
      if (!current) return null;

      if (ev.kind === 'prop') {
        const lockPath = `stage.prop.${ev.propId}`;
        return {
          lockPath,
          ops: [
            { op: 'replace', path: `${lockPath}.position`, value: roundVec3(ev.position, 3) },
            {
              op: 'replace',
              path: `${lockPath}.rotation_xyzw`,
              value: ev.rotation_xyzw.map((n) => Number(n.toFixed(5))),
            },
            { op: 'replace', path: `${lockPath}.yaw_deg`, value: Number(ev.yaw_deg.toFixed(2)) },
            { op: 'replace', path: `${lockPath}.size`, value: roundVec3(ev.size, 3) },
          ],
        };
      }

      if (ev.kind === 'actor_spawn') {
        const lockPath = `cast.${ev.actorId}.spawn`;
        return {
          lockPath,
          ops: [
            { op: 'replace', path: `${lockPath}.position`, value: roundVec3(ev.position, 3) },
            { op: 'replace', path: `${lockPath}.yaw_deg`, value: Number(ev.yaw_deg.toFixed(2)) },
          ],
        };
      }

      if (ev.kind === 'joint_root') {
        const lockPath = `pose.${ev.actorId}.Hips@${ev.frame}`;
        const existing = current.manual_pose_overrides.find(
          (o) => o.actor_id === ev.actorId && o.joint === 'Hips' && o.frame === ev.frame,
        );
        const override: ManualPoseOverride = {
          id: existing?.id ?? makeId('pose'),
          actor_id: ev.actorId,
          frame: ev.frame,
          joint: 'Hips',
          mode: existing?.mode ?? 'additive',
          quat_xyzw: existing?.quat_xyzw ?? null,
          root_delta_xyz: roundVec3(ev.root_delta_xyz, 4),
          ease_in_frames: existing?.ease_in_frames ?? 4,
          ease_out_frames: existing?.ease_out_frames ?? 4,
        };
        return { lockPath, ops: [{ op: 'set', path: lockPath, value: override }] };
      }

      const lockPath = `pose.${ev.actorId}.${ev.joint}@${ev.frame}`;
      const existing = current.manual_pose_overrides.find(
        (o) => o.actor_id === ev.actorId && o.joint === ev.joint && o.frame === ev.frame,
      );
      const override: ManualPoseOverride = {
        id: existing?.id ?? makeId('pose'),
        actor_id: ev.actorId,
        frame: ev.frame,
        joint: ev.joint,
        mode: existing?.mode ?? 'additive',
        quat_xyzw: [
          Number(ev.quat_xyzw[0].toFixed(5)),
          Number(ev.quat_xyzw[1].toFixed(5)),
          Number(ev.quat_xyzw[2].toFixed(5)),
          Number(ev.quat_xyzw[3].toFixed(5)),
        ],
        root_delta_xyz: existing?.root_delta_xyz ?? null,
        ease_in_frames: existing?.ease_in_frames ?? 4,
        ease_out_frames: existing?.ease_out_frames ?? 4,
      };
      return { lockPath, ops: [{ op: 'set', path: lockPath, value: override }] };
    },
    [],
  );

  // Initialize WebSocket client once
  useEffect(() => {
    const ws = new StudioWsClient({
      onStatusChange: (status) => {
        useStudioStore.getState().setConnectionStatus(status);
      },
      onStateSync: (msg) => {
        useStudioStore.getState().applyStateSync({
          project: msg.project,
          state: msg.state,
          rev: msg.rev,
          qa_issues: msg.qa_issues,
          skipped_locked: msg.skipped_locked,
        });
        if (msg.skipped_locked && msg.skipped_locked.length > 0) {
          useStudioStore
            .getState()
            .showToast(`Locked paths protected: ${msg.skipped_locked.join(', ')}`, 'warning', 3200);
        }
      },
      onQaReport: (msg) => {
        useStudioStore.getState().setQaIssues(msg.qa_issues);
      },
      onExportRequest: (job) => {
        useStudioStore.getState().setPendingExportJob(job);
        useStudioStore
          .getState()
          .showToast(`Received MCP export request (${job.job_id})...`, 'info', 4000);
      },
      onRevConflict: (msg) => {
        const latest = msg.project ?? msg.state;
        if (latest) {
          useStudioStore.getState().setProject(latest, latest.id);
        }
        useStudioStore
          .getState()
          .showToast('Revision conflict (concurrent edit) — synced latest state.', 'warning', 4500);
      },
      onError: (err) => {
        const text = err instanceof Error ? err.message : err.message;
        if (!text.includes('WebSocket connection error')) {
          useStudioStore.getState().showToast(text, 'error', 4500);
        }
      },
      onVrf1Packet: (pkt) => {
        useStudioStore.getState().mergeVrf1Packet(pkt);
      },
    });
    wsRef.current = ws;
    return () => {
      ws.disconnect();
      wsRef.current = null;
    };
  }, []);

  // Bootstrap settings, rig profiles & initial project
  const refreshProjects = useCallback(async () => {
    try {
      const list = await apiClient.listProjects();
      setProjects(list);
    } catch {
      // Backend offline — keep existing list
    }
  }, []);

  const refreshMissingClips = useCallback(async () => {
    try {
      const list = await apiClient.listMissingClips();
      setMissingClips(list);
    } catch {
      // Backend offline
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    const bootstrap = async () => {
      try {
        const [settingsRes, profilesRes, listRes] = await Promise.allSettled([
          apiClient.getSettings(),
          apiClient.listRigProfiles(),
          apiClient.listProjects(),
        ]);

        if (cancelled) return;

        if (settingsRes.status === 'fulfilled') {
          useStudioStore.getState().setSettings(settingsRes.value);
        }
        if (profilesRes.status === 'fulfilled' && profilesRes.value.length > 0) {
          setRigProfiles(profilesRes.value);
        }

        if (listRes.status === 'fulfilled') {
          setProjects(listRes.value);
          let loaded: ProjectState;
          if (listRes.value.length > 0) {
            loaded = await apiClient.getProject(listRes.value[0].id);
          } else {
            loaded = await apiClient.createProject({
              name: 'Untitled Duel',
              duration_frames: DEFAULT_DURATION_FRAMES,
            });
            setProjects([
              {
                id: loaded.id,
                name: loaded.name,
                rev: loaded.rev,
                duration_frames: loaded.duration_frames,
                fps: loaded.fps,
                source_prompt: loaded.source_prompt,
              },
            ]);
          }
          if (cancelled) return;
          setIsOfflineDemo(false);
          useStudioStore.getState().setProject(loaded, loaded.id);
          setQuickPrompt(loaded.source_prompt || '');
          wsRef.current?.connect(loaded.id, loaded.rev);
          void refreshMissingClips();
          return;
        }
      } catch {
        // Fall through to offline demo project
      }

      if (cancelled) return;
      const demo = makeDemoProject();
      setIsOfflineDemo(true);
      useStudioStore.getState().setProject(demo, demo.id);
      setQuickPrompt(demo.source_prompt);
      useStudioStore
        .getState()
        .showToast(
          'Offline demo loaded — start `videoref3d serve` for live LLM planning, Motion Library search & VRF1 streaming.',
          'info',
          6000,
        );
    };

    void bootstrap();
    return () => {
      cancelled = true;
    };
  }, [refreshMissingClips]);

  // Mount imperative Three.js SceneController (single RAF loop)
  const hasProject = Boolean(project);
  useEffect(() => {
    if (!hasProject) return;
    const canvas = canvasRef.current;
    const host = viewportHostRef.current;
    if (!canvas || !host) return;

    let ctrl: SceneController;
    try {
      ctrl = new SceneController(
        canvas,
        {
          onSelect: (target) => {
            useStudioStore.getState().setSelection(target);
          },
          onTransformPreview: (ev) => {
            const mapped = transformEventToOps(ev);
            if (!mapped) return;
            const cur = useStudioStore.getState().project;
            if (cur && isPathLocked(mapped.lockPath, cur.locks)) return;
            dispatchPatch(mapped.ops, {
              coalesceKey: ev.coalesceKey,
              reason: `Drag ${ev.kind}`,
              throttled: true,
            });
          },
          onTransformCommit: (ev) => {
            const mapped = transformEventToOps(ev);
            if (!mapped) return;
            const cur = useStudioStore.getState().project;
            if (cur && isPathLocked(mapped.lockPath, cur.locks)) {
              useStudioStore.getState().showToast(`Locked: ${mapped.lockPath}`, 'warning', 2500);
              return;
            }
            dispatchPatch(mapped.ops, {
              coalesceKey: ev.coalesceKey,
              reason: `Commit ${ev.kind}`,
              throttled: false,
            });
            wsRef.current?.flushThrottled(ev.coalesceKey);
          },
          onFrameTick: (f) => {
            if (useStudioStore.getState().frame !== f) {
              useStudioStore.setState({ frame: f });
            }
          },
        },
        {
          assetBaseUrl: '/api/assets/mannequins',
          maxPixelRatio: 2,
        },
      );
    } catch (err) {
      setWebglError(
        err instanceof Error ? err.message : 'Unable to initialize WebGL2 viewport.',
      );
      return;
    }

    controllerRef.current = ctrl;
    setWebglError(null);

    const rect = host.getBoundingClientRect();
    ctrl.resize(Math.max(1, rect.width), Math.max(1, rect.height));

    const curState = useStudioStore.getState();
    if (curState.project) {
      ctrl.syncProject(curState.project, rigProfiles);
      ctrl.setFrameBuffer(curState.frameBuffer);
      ctrl.applyFrame(curState.frame, curState.frameBuffer);
      ctrl.focusCameraOnScene();
    }
    ctrl.startLoop();

    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        if (width > 0 && height > 0) {
          ctrl.resize(width, height);
        }
      }
    });
    ro.observe(host);

    return () => {
      ro.disconnect();
      ctrl.stopLoop();
      ctrl.dispose();
      controllerRef.current = null;
    };
  }, [hasProject, dispatchPatch, transformEventToOps]);

  // Sync project schema changes into SceneController
  useEffect(() => {
    const ctrl = controllerRef.current;
    if (!ctrl || !project) return;
    ctrl.syncProject(project, rigProfiles);
    ctrl.setFrameBuffer(frameBuffer);
    ctrl.applyFrame(useStudioStore.getState().frame, frameBuffer);
  }, [project, rigProfiles, frameBuffer]);

  // Sync incoming VRF1 frame buffer updates
  useEffect(() => {
    const ctrl = controllerRef.current;
    if (!ctrl) return;
    ctrl.setFrameBuffer(frameBuffer);
    ctrl.rebuildMotionPaths(frameBuffer);
    ctrl.applyFrame(useStudioStore.getState().frame, frameBuffer);
  }, [frameVersion, frameBuffer]);

  // Sync display & gizmo options
  useEffect(() => {
    controllerRef.current?.setDisplayOptions({
      mode,
      propDisplayMode,
      limbLuminance,
      showMarks,
      showAxis180,
      showSafeFrames,
      showVisor,
      showPiP,
      passPreview,
      useShotCameraAsMain,
      gizmoMode,
      gizmoSpace,
    });
  }, [
    mode,
    propDisplayMode,
    limbLuminance,
    showMarks,
    showAxis180,
    showSafeFrames,
    showVisor,
    showPiP,
    passPreview,
    useShotCameraAsMain,
    gizmoMode,
    gizmoSpace,
  ]);

  // Sync selection
  useEffect(() => {
    controllerRef.current?.setSelection(selection);
  }, [selection]);

  // Sync playback state
  useEffect(() => {
    controllerRef.current?.setPlayback(playing, loop);
  }, [playing, loop]);

  // Apply manual frame scrubs (avoid circular re-apply while playing ticks forward)
  useEffect(() => {
    const ctrl = controllerRef.current;
    if (!ctrl) return;
    if (ctrl.getCurrentFrame() !== frame) {
      ctrl.applyFrame(frame);
    }
  }, [frame]);

  // Undo / Redo handlers
  const handleUndo = useCallback(async () => {
    const st = useStudioStore.getState();
    if (!st.project) return;
    if (!isOfflineDemoRef.current && st.projectId) {
      try {
        const res = await apiClient.undo(st.projectId);
        st.applyStateSync({
          project: res.project,
          rev: res.rev,
          qa_issues: res.qa_issues,
          skipped_locked: res.skipped_locked,
        });
        wsRef.current?.setBaseRev(res.rev);
        return;
      } catch (err) {
        st.showToast(err instanceof Error ? err.message : 'Nothing to undo.', 'info', 2500);
        return;
      }
    }
    const entry = undoStackRef.current.pop();
    if (!entry) return;
    redoStackRef.current.push({ snapshot: structuredClone(st.project) });
    setLocalHistoryCounts({
      undo: undoStackRef.current.length,
      redo: redoStackRef.current.length,
    });
    useStudioStore.setState({ project: entry.snapshot, rev: entry.snapshot.rev });
  }, []);

  const handleRedo = useCallback(async () => {
    const st = useStudioStore.getState();
    if (!st.project) return;
    if (!isOfflineDemoRef.current && st.projectId) {
      try {
        const res = await apiClient.redo(st.projectId);
        st.applyStateSync({
          project: res.project,
          rev: res.rev,
          qa_issues: res.qa_issues,
          skipped_locked: res.skipped_locked,
        });
        wsRef.current?.setBaseRev(res.rev);
        return;
      } catch (err) {
        st.showToast(err instanceof Error ? err.message : 'Nothing to redo.', 'info', 2500);
        return;
      }
    }
    const entry = redoStackRef.current.pop();
    if (!entry) return;
    undoStackRef.current.push({ snapshot: structuredClone(st.project) });
    setLocalHistoryCounts({
      undo: undoStackRef.current.length,
      redo: redoStackRef.current.length,
    });
    useStudioStore.setState({ project: entry.snapshot, rev: entry.snapshot.rev });
  }, []);

  // Global keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (motionModalOpen) return;
      if (isEditableElement(e.target)) return;

      const meta = e.ctrlKey || e.metaKey;
      const lower = e.key.toLowerCase();

      if (meta && lower === 'z') {
        e.preventDefault();
        if (e.shiftKey) void handleRedo();
        else void handleUndo();
        return;
      }
      if (meta && lower === 'y') {
        e.preventDefault();
        void handleRedo();
        return;
      }
      if (meta || e.altKey) return;

      if (e.code === 'Space') {
        e.preventDefault();
        useStudioStore.getState().togglePlaying();
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        useStudioStore.getState().setPlaying(false);
        useStudioStore.getState().stepFrame(e.shiftKey ? -10 : -1);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        useStudioStore.getState().setPlaying(false);
        useStudioStore.getState().stepFrame(e.shiftKey ? 10 : 1);
      } else if (lower === 'w') {
        setGizmoMode('translate');
      } else if (lower === 'e') {
        setGizmoMode('rotate');
      } else if (lower === 'r') {
        setGizmoMode('scale');
      } else if (lower === 'f') {
        controllerRef.current?.focusCameraOnScene();
      } else if (e.key === '1') {
        useStudioStore.getState().setMode('stage');
      } else if (e.key === '2') {
        useStudioStore.getState().setMode('move');
      } else if (e.key === '3') {
        useStudioStore.getState().setMode('shoot');
      } else if (e.key === '4') {
        useStudioStore.getState().setMode('export');
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleUndo, handleRedo, motionModalOpen]);

  // LLM Plan & Patch
  const handleGeneratePlan = useCallback(
    async (prompt: string) => {
      const st = useStudioStore.getState();
      if (!st.projectId || isOfflineDemoRef.current) {
        st.showToast(
          'Backend offline: start `videoref3d serve` to run LLM planning.',
          'warning',
          4000,
        );
        return;
      }
      st.setBusy(true, 'Planning...');
      try {
        const res = await apiClient.llmPlan(st.projectId, {
          prompt,
          duration_frames: st.project?.duration_frames ?? DEFAULT_DURATION_FRAMES,
          model: st.selectedModel,
          thinking: st.thinking,
        });
        st.applyStateSync({
          project: res.project,
          rev: res.rev,
          qa_issues: res.qa_issues,
        });
        wsRef.current?.setBaseRev(res.rev);
        setQuickPrompt(prompt);
        void refreshMissingClips();
        st.showToast(
          res.fallback_used
            ? `Planned with deterministic fallback (${res.repairs_used} repair).`
            : `Scene planned (rev ${res.rev}, ${res.qa_issues.length} QA note(s)).`,
          res.fallback_used ? 'warning' : 'success',
          4000,
        );
      } catch (err) {
        st.showToast(err instanceof Error ? err.message : 'LLM plan failed.', 'error', 5000);
      } finally {
        st.setBusy(false);
      }
    },
    [refreshMissingClips],
  );

  const handlePatchInstruction = useCallback(
    async (instruction: string, targetIds: string[]) => {
      const st = useStudioStore.getState();
      if (!st.projectId || isOfflineDemoRef.current) {
        st.showToast('Backend offline: local 局部改词 requires `videoref3d serve`.', 'warning', 3800);
        return;
      }
      st.setBusy(true, 'Patching...');
      try {
        const res = await apiClient.llmPatch(st.projectId, {
          instruction,
          target_ids: targetIds.length > 0 ? targetIds : undefined,
          base_rev: st.rev,
          model: st.selectedModel,
          thinking: st.thinking,
        });
        st.applyStateSync({
          project: res.project,
          rev: res.rev,
          qa_issues: res.qa_issues,
          skipped_locked: res.skipped_locked,
        });
        wsRef.current?.setBaseRev(res.rev);
        void refreshMissingClips();
        st.showToast(
          res.skipped_locked.length > 0
            ? `Patched (skipped locked: ${res.skipped_locked.join(', ')})`
            : res.diff_summary || `Applied ${res.ops.length} patch op(s) (rev ${res.rev}).`,
          res.skipped_locked.length > 0 ? 'warning' : 'success',
          4000,
        );
      } catch (err) {
        st.showToast(err instanceof Error ? err.message : 'LLM patch failed.', 'error', 5000);
      } finally {
        st.setBusy(false);
      }
    },
    [refreshMissingClips],
  );

  // Settings changes
  const handleModelChange = useCallback((model: string) => {
    useStudioStore.getState().setSelectedModel(model || null);
    if (!isOfflineDemoRef.current && model) {
      void apiClient.updateSettings({ default_model: model }).catch(() => {});
    }
  }, []);

  const handleThinkingChange = useCallback((next: ThinkingMode) => {
    useStudioStore.getState().setThinking(next);
    if (!isOfflineDemoRef.current) {
      void apiClient.updateSettings({ thinking: next }).catch(() => {});
    }
  }, []);

  // Project menu actions
  const handleNewProject = useCallback(async () => {
    const st = useStudioStore.getState();
    try {
      const created = await apiClient.createProject({
        name: `Project ${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`,
        duration_frames: DEFAULT_DURATION_FRAMES,
      });
      setIsOfflineDemo(false);
      undoStackRef.current = [];
      redoStackRef.current = [];
      setLocalHistoryCounts({ undo: 0, redo: 0 });
      st.setProject(created, created.id);
      setQuickPrompt('');
      wsRef.current?.connect(created.id, created.rev);
      void refreshProjects();
      st.showToast(`Created project ${created.name}.`, 'success');
    } catch {
      const demo = makeDemoProject();
      demo.id = makeId('local');
      demo.name = 'Local Offline Project';
      setIsOfflineDemo(true);
      undoStackRef.current = [];
      redoStackRef.current = [];
      setLocalHistoryCounts({ undo: 0, redo: 0 });
      st.setProject(demo, demo.id);
      setQuickPrompt(demo.source_prompt);
      st.showToast('Created new local offline project.', 'info');
    }
  }, [refreshProjects]);

  const handleSaveProject = useCallback(async () => {
    const st = useStudioStore.getState();
    if (!st.project) return;
    if (!isOfflineDemoRef.current && st.projectId) {
      try {
        const saved = await apiClient.saveProject(st.projectId, st.project);
        st.setProject(saved, saved.id);
        st.showToast(`Saved ${saved.name} (rev ${saved.rev}).`, 'success');
        return;
      } catch (err) {
        st.showToast(
          `Server save failed (${err instanceof Error ? err.message : 'offline'}) — downloading JSON.`,
          'warning',
        );
      }
    }
    const blob = new Blob([JSON.stringify(st.project, null, 2)], { type: 'application/json' });
    triggerBlobDownload(blob, `${st.project.id || 'project'}.vref.json`);
    st.showToast('Downloaded project.vref.json snapshot.', 'success');
  }, []);

  const handleOpenProject = useCallback(
    async (id: string) => {
      const st = useStudioStore.getState();
      try {
        const loaded = await apiClient.getProject(id);
        setIsOfflineDemo(false);
        st.setProject(loaded, loaded.id);
        setQuickPrompt(loaded.source_prompt || '');
        wsRef.current?.connect(loaded.id, loaded.rev);
        void refreshMissingClips();
        st.showToast(`Opened ${loaded.name || loaded.id} (rev ${loaded.rev}).`, 'success');
      } catch (err) {
        st.showToast(err instanceof Error ? err.message : 'Failed to open project.', 'error');
      }
    },
    [refreshMissingClips],
  );

  // Assign clip from MotionLibraryModal
  const handleAssignClip = useCallback(
    (beatId: string, clip: MotionSearchItem) => {
      const cur = useStudioStore.getState().project;
      const beat = cur?.beats.find((b) => b.id === beatId);
      if (!beat) return;
      const prevRes = beat.resolution;
      dispatchPatch(
        [
          {
            op: 'replace',
            path: `beat.${beatId}.resolution`,
            value: {
              clip_id: clip.clip_id,
              partner_clip_id: prevRes?.partner_clip_id ?? null,
              pair_id: clip.pair_id ?? null,
              score: clip.score ?? 1.0,
              status: 'manual',
              candidates_top5: prevRes?.candidates_top5 ?? [],
              trim_start: 0,
              trim_end: null,
              speed: prevRes?.speed ?? 1.0,
            },
          },
        ],
        { reason: `Manual assign clip ${clip.clip_id} to ${beatId}` },
      );
      showToast(`Assigned "${clip.name || clip.clip_id}" to ${beatId} (manual).`, 'success');
    },
    [dispatchPatch, showToast],
  );

  const handleDeleteMissingClip = useCallback(
    async (id: number) => {
      try {
        await apiClient.deleteMissingClip(id);
        setMissingClips((prev) => prev.filter((item) => item.id !== id));
      } catch (err) {
        showToast(err instanceof Error ? err.message : 'Delete failed.', 'error');
      }
    },
    [showToast],
  );

  // Multi-pass WebCodecs export runner
  const executeExport = useCallback(
    async (config: {
      width: number;
      height: number;
      bitrateMbps?: number;
      passes: ExportPassName[];
      downloadInBrowser: boolean;
      uploadToServer: boolean;
      jobId?: string;
    }) => {
      const ctrl = controllerRef.current;
      const st = useStudioStore.getState();
      if (!ctrl || !st.project) {
        showToast('Viewport is not ready for export.', 'error');
        return;
      }
      if (isExporting) return;

      st.setPlaying(false);
      setIsExporting(true);
      setLastExportResult(null);
      setExportProgress({
        pass: config.passes[0] ?? 'export',
        frame: 0,
        totalFrames: st.project.duration_frames,
        completedSteps: 0,
        totalSteps: 1,
        percent: 0,
        message: 'Starting deterministic export...',
      });

      const ac = new AbortController();
      exportAbortRef.current = ac;

      const result = await runMultiPassExport(
        {
          width: config.width,
          height: config.height,
          fps: st.project.fps,
          bitrateMbps: config.bitrateMbps ?? 6,
          passes: config.passes,
          downloadInBrowser: config.downloadInBrowser,
          uploadToServer: config.uploadToServer,
          jobId: config.jobId,
          signal: ac.signal,
        },
        ctrl,
        st.project,
        st.frameBuffer,
        {
          onProgress: (p) => setExportProgress(p),
        },
      );

      exportAbortRef.current = null;
      setIsExporting(false);
      setLastExportResult(result);

      if (result.ok) {
        showToast(
          `Export complete: ${result.artifacts.length} file(s) in ${(result.durationMs / 1000).toFixed(1)}s.`,
          'success',
          5000,
        );
      } else {
        showToast(result.error || 'Export failed.', 'error', 6500);
      }
    },
    [isExporting, showToast],
  );

  // Auto-fulfill incoming MCP `export_request` jobs pushed over WebSocket
  useEffect(() => {
    if (!pendingExportJob || isExporting || !controllerRef.current || !project) return;
    const job: ExportRequestJob = pendingExportJob;
    useStudioStore.getState().setPendingExportJob(null);
    useStudioStore.getState().setMode('export');
    void executeExport({
      width: job.width ?? 1280,
      height: job.height ?? 720,
      bitrateMbps: 6,
      passes: job.passes.length > 0 ? job.passes : ['color_clay'],
      downloadInBrowser: false,
      uploadToServer: true,
      jobId: job.job_id,
    });
  }, [pendingExportJob, isExporting, project, executeExport]);

  const activeShot = useMemo(() => {
    if (!project) return null;
    if (selection?.kind === 'shot') {
      return project.shots.find((s) => s.id === selection.id) ?? null;
    }
    return (
      project.shots.find((s) => frame >= s.frames.start && frame < s.frames.end) ??
      project.shots[0] ??
      null
    );
  }, [project, selection, frame]);

  const motionModalTargetBeat = useMemo(() => {
    if (!project || !motionModalBeatId) return null;
    return project.beats.find((b) => b.id === motionModalBeatId) ?? null;
  }, [project, motionModalBeatId]);

  const handleModeChange = useCallback((next: StudioMode) => {
    useStudioStore.getState().setMode(next);
    if (next === 'shoot') {
      useStudioStore.getState().setDisplayOption('showPiP', true);
    }
  }, []);

  if (!project) {
    return (
      <div className="h-screen w-screen bg-zinc-950 text-zinc-300 flex items-center justify-center text-xs font-mono">
        Loading VideoRef3D Studio...
      </div>
    );
  }

  const canUndo = !isOfflineDemo || localHistoryCounts.undo > 0;
  const canRedo = !isOfflineDemo || localHistoryCounts.redo > 0;

  return (
    <div className="h-screen w-screen bg-zinc-950 text-zinc-100 flex flex-col overflow-hidden">
      {/* Top Bar */}
      <TopBar
        projectName={project.name || project.id}
        rev={rev}
        mode={mode}
        onModeChange={handleModeChange}
        quickPrompt={quickPrompt}
        onQuickPromptChange={setQuickPrompt}
        onGenerate={(p) => void handleGeneratePlan(p)}
        models={models}
        selectedModel={selectedModel}
        onModelChange={handleModelChange}
        thinking={thinking}
        onThinkingChange={handleThinkingChange}
        onUndo={() => void handleUndo()}
        onRedo={() => void handleRedo()}
        canUndo={canUndo}
        canRedo={canRedo}
        connectionStatus={connectionStatus}
        isBusy={isBusy}
        busyLabel={busyLabel}
        projects={projects}
        onRefreshProjects={() => void refreshProjects()}
        onNewProject={() => void handleNewProject()}
        onSaveProject={() => void handleSaveProject()}
        onOpenProject={(id) => void handleOpenProject(id)}
      />

      {/* Main 3-Column Studio Body */}
      <div className="flex-1 flex min-h-0 overflow-hidden">
        <LeftDrawer
          project={project}
          mode={mode}
          selection={selection}
          onSelect={(t) => useStudioStore.getState().setSelection(t)}
          onJumpFrame={(f) => {
            useStudioStore.getState().setPlaying(false);
            useStudioStore.getState().setFrame(f);
          }}
          onDispatchPatch={dispatchPatch}
          onGeneratePlan={(p) => void handleGeneratePlan(p)}
          onPatchInstruction={(ins, ids) => void handlePatchInstruction(ins, ids)}
          onOpenMotionLibrary={(beatId) => {
            const fallbackId =
              beatId ??
              (selection?.kind === 'beat' ? selection.id : project.beats[0]?.id ?? null);
            setMotionModalBeatId(fallbackId);
            setMotionModalOpen(true);
          }}
          missingClips={missingClips}
          onRefreshMissingClips={() => void refreshMissingClips()}
          onDeleteMissingClip={(id) => void handleDeleteMissingClip(id)}
          qaIssues={qaIssues}
          isBusy={isBusy}
          onCopyText={(_text, label) => showToast(`Copied ${label} to clipboard.`, 'info', 2200)}
        />

        {/* Center Imperative Three.js Viewport */}
        <main
          ref={viewportHostRef}
          className="flex-1 min-w-0 relative bg-zinc-900 overflow-hidden"
        >
          <canvas ref={canvasRef} className="w-full h-full block outline-none" />

          {webglError && (
            <div className="absolute inset-0 flex items-center justify-center p-6 bg-zinc-950/90">
              <div className="max-w-md p-4 rounded-lg border border-red-500/40 bg-red-950/25 text-xs text-red-200 space-y-1.5">
                <div className="font-semibold text-sm">WebGL2 Viewport Unavailable</div>
                <p className="text-red-300/90">{webglError}</p>
              </div>
            </div>
          )}

          {/* Safe frame dashed overlay */}
          {showSafeFrames && (
            <div className="absolute inset-0 pointer-events-none flex items-center justify-center">
              <div className="w-[90%] h-[90%] border border-dashed border-white/25 relative flex items-center justify-center">
                <div className="w-[88.8%] h-[88.8%] border border-dashed border-amber-300/25" />
              </div>
            </div>
          )}

          {/* Top-left Viewport Compact HUD */}
          <div className="absolute top-2.5 left-2.5 flex flex-wrap items-center gap-1.5 z-10 studio-no-select">
            <button
              type="button"
              onClick={() => setUseShotCameraAsMain((v) => !v)}
              className={`h-6 px-2 rounded border text-[10px] font-medium flex items-center gap-1 backdrop-blur-sm transition-colors ${
                useShotCameraAsMain
                  ? 'bg-sky-600/80 border-sky-400 text-white'
                  : 'bg-zinc-950/75 border-zinc-700/80 text-zinc-200 hover:bg-zinc-900'
              }`}
              title="Toggle Director Orbit vs Shot Camera in main viewport"
            >
              <Camera className="w-3 h-3" />
              {useShotCameraAsMain ? 'Shot Cam' : 'Director'}
            </button>

            <button
              type="button"
              onClick={() => controllerRef.current?.focusCameraOnScene()}
              className="h-6 px-2 rounded bg-zinc-950/75 hover:bg-zinc-900 border border-zinc-700/80 text-[10px] text-zinc-300 flex items-center gap-1 backdrop-blur-sm"
              title="Focus camera on scene (F)"
            >
              <Focus className="w-3 h-3" />
              Focus
            </button>

            <div className="hidden md:flex items-center gap-0.5 bg-zinc-950/75 border border-zinc-700/80 rounded p-0.5 backdrop-blur-sm text-[9px]">
              {(
                [
                  ['showVisor', 'Visor'],
                  ['limbLuminance', '±6%'],
                  ['showMarks', 'Marks'],
                  ['showAxis180', '180°'],
                  ['showPiP', 'PiP'],
                  ['showSafeFrames', 'Safe'],
                ] as const
              ).map(([key, label]) => {
                const active = {
                  showVisor,
                  limbLuminance,
                  showMarks,
                  showAxis180,
                  showPiP,
                  showSafeFrames,
                }[key];
                return (
                  <button
                    key={key}
                    type="button"
                    onClick={() => useStudioStore.getState().toggleDisplayOption(key)}
                    className={`px-1.5 py-0.5 rounded transition-colors ${
                      active
                        ? 'bg-zinc-700 text-zinc-100'
                        : 'text-zinc-500 hover:text-zinc-300'
                    }`}
                  >
                    {label}
                  </button>
                );
              })}
            </div>

            <div className="flex items-center gap-1 bg-zinc-950/75 border border-zinc-700/80 rounded px-1.5 h-6 backdrop-blur-sm">
              <Layers className="w-3 h-3 text-zinc-400" />
              <select
                aria-label="Viewport pass preview"
                value={passPreview}
                onChange={(e) =>
                  useStudioStore.getState().setPassPreview(e.target.value as RenderPassMode)
                }
                className="bg-transparent text-[10px] text-zinc-200 outline-none cursor-pointer"
              >
                <option value="color_clay" className="bg-zinc-900">
                  clay
                </option>
                <option value="true_grey" className="bg-zinc-900">
                  grey
                </option>
                <option value="depth" className="bg-zinc-900">
                  depth 1/z
                </option>
                <option value="normal" className="bg-zinc-900">
                  normal
                </option>
                <option value="id_mask" className="bg-zinc-900">
                  id_mask
                </option>
              </select>
            </div>
          </div>

          {/* PiP label chip when Shot Camera inset is visible */}
          {showPiP && !useShotCameraAsMain && (
            <div className="absolute top-2.5 right-2.5 px-1.5 py-0.5 rounded bg-zinc-950/80 border border-zinc-700/80 text-[9px] font-mono text-sky-300 pointer-events-none flex items-center gap-1">
              <Eye className="w-2.5 h-2.5" />
              PiP · {activeShot ? `${activeShot.id}:${activeShot.preset}` : 'shot'}
            </div>
          )}

          {/* Offline demo indicator */}
          {isOfflineDemo && (
            <div className="absolute bottom-2.5 left-2.5 px-2 py-0.5 rounded-full bg-amber-950/80 border border-amber-500/40 text-[10px] text-amber-200 pointer-events-none">
              Offline Demo Mode · Local Undo/Redo active
            </div>
          )}

          {/* Active toast notification */}
          {toast && (
            <div
              role="status"
              className={`absolute bottom-3 right-3 max-w-sm px-3 py-2 rounded-md border shadow-xl text-xs flex items-start gap-2 z-30 backdrop-blur-md ${
                toast.kind === 'error'
                  ? 'bg-red-950/95 border-red-500/60 text-red-100'
                  : toast.kind === 'warning'
                    ? 'bg-amber-950/95 border-amber-500/60 text-amber-100'
                    : toast.kind === 'success'
                      ? 'bg-emerald-950/95 border-emerald-500/60 text-emerald-100'
                      : 'bg-zinc-900/95 border-zinc-700 text-zinc-100'
              }`}
            >
              <span className="flex-1 leading-snug">{toast.message}</span>
              <button
                type="button"
                onClick={() => useStudioStore.getState().clearToast()}
                className="text-current opacity-60 hover:opacity-100 shrink-0"
                aria-label="Dismiss notification"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}
        </main>

        {/* Right Panel: ExportPanel in Export mode, Inspector otherwise */}
        {mode === 'export' ? (
          <ExportPanel
            project={project}
            isExporting={isExporting}
            progress={exportProgress}
            lastResult={lastExportResult}
            onStartExport={(cfg) => void executeExport(cfg)}
            onCancelExport={() => exportAbortRef.current?.abort()}
          />
        ) : (
          <Inspector
            project={project}
            frame={frame}
            frameBuffer={frameBuffer}
            selection={selection}
            onSelect={(t) => useStudioStore.getState().setSelection(t)}
            onDispatchPatch={dispatchPatch}
            onToggleLock={handleToggleLock}
            onOpenMotionLibrary={(beatId) => {
              setMotionModalBeatId(beatId);
              setMotionModalOpen(true);
            }}
            onOpenCurveEditor={() => setCurveOpen(true)}
            displayOptions={{
              propDisplayMode,
              passPreview,
              limbLuminance,
              showMarks,
              showAxis180,
              showSafeFrames,
              showVisor,
              showPiP,
            }}
            onSetPropDisplayMode={(m) => useStudioStore.getState().setPropDisplayMode(m)}
            onSetPassPreview={(p) => useStudioStore.getState().setPassPreview(p)}
            onToggleDisplayOption={(k) => useStudioStore.getState().toggleDisplayOption(k)}
          />
        )}
      </div>

      {/* Collapsible Cubic Bezier Camera Curve Editor */}
      {curveOpen && (
        <BezierEditor
          project={project}
          shot={activeShot}
          frame={frame}
          frameBuffer={frameBuffer}
          onSetFrame={(f) => {
            useStudioStore.getState().setPlaying(false);
            useStudioStore.getState().setFrame(f);
          }}
          onDispatchPatch={dispatchPatch}
          onClose={() => setCurveOpen(false)}
        />
      )}

      {/* Bottom 24 FPS Multi-Track Timeline */}
      <Timeline
        project={project}
        frame={frame}
        playing={playing}
        loop={loop}
        selection={selection}
        qaIssues={qaIssues}
        curveOpen={curveOpen}
        gizmoMode={gizmoMode}
        gizmoSpace={gizmoSpace}
        onSetFrame={(f) => {
          useStudioStore.getState().setPlaying(false);
          useStudioStore.getState().setFrame(f);
        }}
        onStepFrame={(d) => {
          useStudioStore.getState().setPlaying(false);
          useStudioStore.getState().stepFrame(d);
        }}
        onTogglePlaying={() => useStudioStore.getState().togglePlaying()}
        onToggleLoop={() => useStudioStore.getState().setLoop(!loop)}
        onToggleCurve={() => setCurveOpen((v) => !v)}
        onSetGizmoMode={setGizmoMode}
        onSetGizmoSpace={setGizmoSpace}
        onSelect={(t) => useStudioStore.getState().setSelection(t)}
        onDispatchPatch={dispatchPatch}
      />

      {/* Full Motion Library Search Modal */}
      <MotionLibraryModal
        open={motionModalOpen}
        onClose={() => setMotionModalOpen(false)}
        targetBeat={motionModalTargetBeat}
        onAssignClip={handleAssignClip}
      />
    </div>
  );
};

export default App;
