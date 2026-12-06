import React, { useEffect, useRef, useState } from 'react';
import {
  ChevronDown,
  Film,
  FolderOpen,
  FolderPlus,
  Loader2,
  Redo2,
  Save,
  Sparkles,
  Undo2,
  Wifi,
  WifiOff,
} from 'lucide-react';
import type { ProjectSummary, PublicLLMModel, StudioMode, ThinkingMode } from '../types/project';
import type { WsConnectionStatus } from '../net/wsClient';

export interface TopBarProps {
  projectName: string;
  rev: number;
  mode: StudioMode;
  onModeChange: (mode: StudioMode) => void;
  quickPrompt: string;
  onQuickPromptChange: (value: string) => void;
  onGenerate: (prompt: string) => void;
  models: readonly PublicLLMModel[];
  selectedModel: string | null;
  onModelChange: (model: string) => void;
  thinking: ThinkingMode;
  onThinkingChange: (thinking: ThinkingMode) => void;
  onUndo: () => void;
  onRedo: () => void;
  canUndo?: boolean;
  canRedo?: boolean;
  connectionStatus: WsConnectionStatus;
  isBusy: boolean;
  busyLabel: string | null;
  projects: readonly ProjectSummary[];
  onRefreshProjects: () => void;
  onNewProject: () => void;
  onSaveProject: () => void;
  onOpenProject: (projectId: string) => void;
}

const STAGE_TABS: readonly { id: StudioMode; label: string; shortcut: string }[] = [
  { id: 'stage', label: 'Stage', shortcut: '1' },
  { id: 'move', label: 'Move', shortcut: '2' },
  { id: 'shoot', label: 'Shoot', shortcut: '3' },
  { id: 'export', label: 'Export', shortcut: '4' },
] as const;

function connectionBadgeStyle(status: WsConnectionStatus): {
  dot: string;
  pill: string;
  label: string;
  online: boolean;
} {
  switch (status) {
    case 'connected':
      return {
        dot: 'bg-emerald-400',
        pill: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300',
        label: 'WS Live',
        online: true,
      };
    case 'connecting':
    case 'reconnecting':
      return {
        dot: 'bg-amber-400 animate-pulse',
        pill: 'border-amber-500/30 bg-amber-500/10 text-amber-300',
        label: status === 'connecting' ? 'Connecting' : 'Retry',
        online: false,
      };
    case 'error':
      return {
        dot: 'bg-red-400',
        pill: 'border-red-500/30 bg-red-500/10 text-red-300',
        label: 'WS Error',
        online: false,
      };
    default:
      return {
        dot: 'bg-zinc-500',
        pill: 'border-zinc-700 bg-zinc-900 text-zinc-400',
        label: 'Offline',
        online: false,
      };
  }
}

export const TopBar: React.FC<TopBarProps> = ({
  projectName,
  rev,
  mode,
  onModeChange,
  quickPrompt,
  onQuickPromptChange,
  onGenerate,
  models,
  selectedModel,
  onModelChange,
  thinking,
  onThinkingChange,
  onUndo,
  onRedo,
  canUndo = true,
  canRedo = true,
  connectionStatus,
  isBusy,
  busyLabel,
  projects,
  onRefreshProjects,
  onNewProject,
  onSaveProject,
  onOpenProject,
}) => {
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!menuOpen) return;
    const handleOutside = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    window.addEventListener('mousedown', handleOutside);
    return () => window.removeEventListener('mousedown', handleOutside);
  }, [menuOpen]);

  const badge = connectionBadgeStyle(connectionStatus);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = quickPrompt.trim();
    if (!trimmed || isBusy) return;
    onGenerate(trimmed);
  };

  return (
    <header className="h-12 shrink-0 bg-zinc-950 border-b border-zinc-800 px-3 flex items-center gap-2.5 studio-no-select z-30">
      {/* Brand + Project Menu */}
      <div className="relative flex items-center gap-1.5" ref={menuRef}>
        <button
          type="button"
          onClick={() => {
            const next = !menuOpen;
            setMenuOpen(next);
            if (next) onRefreshProjects();
          }}
          className="flex items-center gap-2 px-2 py-1 rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-800 text-left transition-colors"
          title="Project menu (New / Save / Open)"
        >
          <span className="w-5 h-5 rounded bg-gradient-to-br from-rose-500 to-blue-500 flex items-center justify-center shrink-0">
            <Film className="w-3.5 h-3.5 text-white" />
          </span>
          <span className="flex flex-col leading-none max-w-[130px]">
            <span className="text-[11px] font-semibold tracking-tight text-zinc-100 truncate">
              VideoRef3D
            </span>
            <span className="text-[9px] text-zinc-400 truncate">
              {projectName} · r{rev}
            </span>
          </span>
          <ChevronDown className="w-3 h-3 text-zinc-500 shrink-0" />
        </button>

        {menuOpen && (
          <div className="absolute left-0 top-10 w-64 rounded-md bg-zinc-900 border border-zinc-700 shadow-2xl py-1 z-50">
            <button
              type="button"
              onClick={() => {
                setMenuOpen(false);
                onNewProject();
              }}
              className="w-full px-3 py-1.5 text-xs text-zinc-200 hover:bg-zinc-800 flex items-center gap-2"
            >
              <FolderPlus className="w-3.5 h-3.5 text-blue-400" />
              New Project (240f / 24fps)
            </button>
            <button
              type="button"
              onClick={() => {
                setMenuOpen(false);
                onSaveProject();
              }}
              className="w-full px-3 py-1.5 text-xs text-zinc-200 hover:bg-zinc-800 flex items-center gap-2"
            >
              <Save className="w-3.5 h-3.5 text-emerald-400" />
              Save Project (project.vref.json)
            </button>

            <div className="my-1 border-t border-zinc-800" />
            <div className="px-3 py-1 text-[10px] font-medium uppercase tracking-wider text-zinc-500 flex items-center gap-1.5">
              <FolderOpen className="w-3 h-3" />
              Server Projects
            </div>
            {projects.length === 0 ? (
              <div className="px-3 py-1.5 text-[11px] text-zinc-500">
                No server projects loaded
              </div>
            ) : (
              <div className="max-h-48 overflow-y-auto">
                {projects.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => {
                      setMenuOpen(false);
                      onOpenProject(p.id);
                    }}
                    className="w-full px-3 py-1.5 text-left hover:bg-zinc-800 flex items-center justify-between gap-2"
                  >
                    <span className="text-xs text-zinc-200 truncate">{p.name || p.id}</span>
                    <span className="text-[10px] text-zinc-500 tabular-timecode shrink-0">
                      r{p.rev} · {p.duration_frames}f
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      {/* 4-stage CozyClay Mode Tabs */}
      <nav
        aria-label="Studio stages"
        className="flex items-center bg-zinc-900 border border-zinc-800 rounded-md p-0.5 shrink-0"
      >
        {STAGE_TABS.map((tab) => {
          const active = mode === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => onModeChange(tab.id)}
              title={`${tab.label} (${tab.shortcut})`}
              className={`px-2.5 py-1 text-xs font-medium rounded transition-colors flex items-center gap-1 ${
                active
                  ? 'bg-zinc-100 text-zinc-950 shadow-sm'
                  : 'text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800/70'
              }`}
            >
              <span>{tab.label}</span>
              <span
                className={`text-[9px] tabular-timecode ${
                  active ? 'text-zinc-500' : 'text-zinc-600'
                }`}
              >
                {tab.shortcut}
              </span>
            </button>
          );
        })}
      </nav>

      {/* Inline Quick Prompt + Generate */}
      <form onSubmit={handleSubmit} className="flex-1 min-w-[180px] flex items-center gap-1.5">
        <input
          type="text"
          value={quickPrompt}
          onChange={(e) => onQuickPromptChange(e.target.value)}
          placeholder="输入中文/英文打斗分镜提示词，一键生成 10s 240f 预演..."
          className="flex-1 min-w-0 h-7 px-2.5 text-xs bg-zinc-900 border border-zinc-800 focus:border-blue-500 rounded text-zinc-100 placeholder:text-zinc-500 outline-none"
        />
        <button
          type="submit"
          disabled={isBusy || !quickPrompt.trim()}
          className="h-7 px-2.5 rounded bg-blue-600 hover:bg-blue-500 disabled:bg-zinc-800 disabled:text-zinc-500 text-white text-xs font-medium flex items-center gap-1 shrink-0 transition-colors"
        >
          {isBusy ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
          ) : (
            <Sparkles className="w-3.5 h-3.5" />
          )}
          <span>{isBusy && busyLabel ? busyLabel : 'Generate'}</span>
        </button>
      </form>

      {/* Model Selector (redacted /api/settings) */}
      <div className="hidden lg:flex items-center gap-1 shrink-0">
        <select
          aria-label="LLM Model"
          value={selectedModel ?? ''}
          onChange={(e) => onModelChange(e.target.value)}
          className="h-7 max-w-[148px] px-2 text-[11px] bg-zinc-900 border border-zinc-800 rounded text-zinc-200 outline-none focus:border-blue-500"
          title="Active LLM model from redacted /api/settings"
        >
          {models.length === 0 ? (
            <option value="">deepseek-flash (default)</option>
          ) : (
            models.map((m) => (
              <option key={m.model} value={m.model}>
                {m.model} ({m.llm_type.replace('openai_', 'oai_').replace('anthropic_', 'ant_')})
              </option>
            ))
          )}
        </select>

        {/* Thinking toggle: none | max */}
        <button
          type="button"
          onClick={() => onThinkingChange(thinking === 'none' ? 'max' : 'none')}
          title="LLM reasoning mode (default: none for low latency & cost)"
          className={`h-7 px-2 rounded border text-[10px] font-mono transition-colors ${
            thinking === 'max'
              ? 'border-amber-500/50 bg-amber-500/15 text-amber-300'
              : 'border-zinc-800 bg-zinc-900 text-zinc-400 hover:text-zinc-200'
          }`}
        >
          think:{thinking}
        </button>
      </div>

      {/* Undo / Redo */}
      <div className="flex items-center gap-0.5 shrink-0 border-l border-zinc-800 pl-2">
        <button
          type="button"
          onClick={onUndo}
          disabled={!canUndo}
          title="Undo (Ctrl/Cmd+Z)"
          className="h-7 w-7 rounded flex items-center justify-center text-zinc-300 hover:bg-zinc-800 disabled:text-zinc-600 disabled:hover:bg-transparent transition-colors"
        >
          <Undo2 className="w-3.5 h-3.5" />
        </button>
        <button
          type="button"
          onClick={onRedo}
          disabled={!canRedo}
          title="Redo (Ctrl/Cmd+Shift+Z)"
          className="h-7 w-7 rounded flex items-center justify-center text-zinc-300 hover:bg-zinc-800 disabled:text-zinc-600 disabled:hover:bg-transparent transition-colors"
        >
          <Redo2 className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Connection badge */}
      <div
        className={`h-6 px-2 rounded-full border text-[10px] font-medium flex items-center gap-1.5 shrink-0 ${badge.pill}`}
        title={`WebSocket status: ${connectionStatus}`}
      >
        <span className={`w-1.5 h-1.5 rounded-full ${badge.dot}`} />
        {badge.online ? <Wifi className="w-3 h-3" /> : <WifiOff className="w-3 h-3" />}
        <span className="hidden xl:inline">{badge.label}</span>
      </div>
    </header>
  );
};
