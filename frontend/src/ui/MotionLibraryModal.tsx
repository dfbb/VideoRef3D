import React, { useCallback, useEffect, useState } from 'react';
import { Check, Link2, Loader2, Search, X } from 'lucide-react';
import {
  ACTION_CATEGORIES,
  type ActionCategory,
  type BeatSpec,
  type MotionSearchItem,
} from '../types/project';
import { apiClient } from '../net/apiClient';

export interface MotionLibraryModalProps {
  open: boolean;
  onClose: () => void;
  targetBeat: BeatSpec | null;
  onAssignClip: (beatId: string, clip: MotionSearchItem) => void;
}

const PAGE_LIMIT = 40;

export const MotionLibraryModal: React.FC<MotionLibraryModalProps> = ({
  open,
  onClose,
  targetBeat,
  onAssignClip,
}) => {
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState<ActionCategory | ''>('');
  const [pairedOnly, setPairedOnly] = useState(false);
  const [items, setItems] = useState<MotionSearchItem[]>([]);
  const [total, setTotal] = useState(0);
  const [queryMs, setQueryMs] = useState<number | undefined>(undefined);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [offset, setOffset] = useState(0);

  // Sync default filter when opening for a specific beat
  useEffect(() => {
    if (!open) return;
    if (targetBeat) {
      setQuery(targetBeat.query || '');
      setCategory(targetBeat.category);
      setPairedOnly(targetBeat.mode === 'paired');
    } else {
      setCategory('');
      setPairedOnly(false);
    }
    setOffset(0);
  }, [open, targetBeat?.id]);

  const runSearch = useCallback(
    async (nextOffset = 0) => {
      setLoading(true);
      setError(null);
      try {
        const res = await apiClient.searchMotions({
          q: query.trim() || undefined,
          category: category || undefined,
          paired: pairedOnly ? true : undefined,
          limit: PAGE_LIMIT,
          offset: nextOffset,
        });
        setItems(res.items);
        setTotal(res.total);
        setQueryMs(res.query_ms);
        setOffset(nextOffset);
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : 'Unable to query /api/motions/search (backend offline?)',
        );
        setItems([]);
        setTotal(0);
      } finally {
        setLoading(false);
      }
    },
    [query, category, pairedOnly],
  );

  useEffect(() => {
    if (!open) return;
    const handle = setTimeout(() => {
      void runSearch(0);
    }, 180);
    return () => clearTimeout(handle);
  }, [open, runSearch]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const currentClipId = targetBeat?.resolution?.clip_id ?? null;

  return (
    <div
      className="fixed inset-0 z-50 bg-black/75 backdrop-blur-[2px] flex items-center justify-center p-4"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-4xl max-h-[82vh] bg-zinc-950 border border-zinc-700 rounded-lg shadow-2xl flex flex-col overflow-hidden">
        {/* Header */}
        <div className="px-4 py-3 border-b border-zinc-800 flex items-center justify-between gap-3 bg-zinc-900/60">
          <div>
            <h2 className="text-sm font-semibold text-zinc-100 flex items-center gap-2">
              <Search className="w-4 h-4 text-blue-400" />
              Motion Library Search (FBX / .vrefclip.npz)
            </h2>
            <p className="text-[11px] text-zinc-400 mt-0.5">
              {targetBeat
                ? `Assigning to beat "${targetBeat.id}" [${targetBeat.frames.start}, ${targetBeat.frames.end}) — selection sets status: "manual"`
                : 'Select a beat in the timeline or drawer first to assign a clip directly.'}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800"
            aria-label="Close motion library"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Filter bar */}
        <div className="px-4 py-2.5 border-b border-zinc-800 flex flex-wrap items-center gap-2 bg-zinc-950">
          <div className="relative flex-1 min-w-[200px]">
            <Search className="w-3.5 h-3.5 text-zinc-500 absolute left-2.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              autoFocus
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search query (EN/ZH tags, motion name, summary)..."
              className="w-full h-8 pl-8 pr-3 text-xs bg-zinc-900 border border-zinc-800 focus:border-blue-500 rounded text-zinc-100 outline-none"
            />
          </div>

          <select
            aria-label="Category filter"
            value={category}
            onChange={(e) => setCategory(e.target.value as ActionCategory | '')}
            className="h-8 px-2.5 text-xs bg-zinc-900 border border-zinc-800 rounded text-zinc-200 outline-none focus:border-blue-500"
          >
            <option value="">All 16 Categories</option>
            {ACTION_CATEGORIES.map((cat) => (
              <option key={cat} value={cat}>
                {cat}
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => setPairedOnly((v) => !v)}
            className={`h-8 px-2.5 rounded border text-xs flex items-center gap-1.5 transition-colors ${
              pairedOnly
                ? 'border-indigo-500/60 bg-indigo-500/20 text-indigo-200'
                : 'border-zinc-800 bg-zinc-900 text-zinc-400 hover:text-zinc-200'
            }`}
          >
            <Link2 className="w-3.5 h-3.5" />
            Paired Only
          </button>

          <span className="text-[11px] text-zinc-500 tabular-timecode ml-auto">
            {loading ? 'Searching...' : `${total} clips`}
            {queryMs !== undefined && !loading ? ` · ${queryMs.toFixed(1)} ms` : ''}
          </span>
        </div>

        {/* Category pills */}
        <div className="px-4 py-1.5 border-b border-zinc-800/80 flex items-center gap-1 overflow-x-auto bg-zinc-900/30">
          <button
            type="button"
            onClick={() => setCategory('')}
            className={`px-2 py-0.5 rounded-full text-[10px] shrink-0 transition-colors ${
              category === ''
                ? 'bg-blue-600 text-white'
                : 'bg-zinc-900 text-zinc-400 hover:text-zinc-200'
            }`}
          >
            all
          </button>
          {ACTION_CATEGORIES.map((cat) => (
            <button
              key={cat}
              type="button"
              onClick={() => setCategory(cat)}
              className={`px-2 py-0.5 rounded-full text-[10px] shrink-0 transition-colors ${
                category === cat
                  ? 'bg-blue-600 text-white'
                  : 'bg-zinc-900 text-zinc-400 hover:text-zinc-200'
              }`}
            >
              {cat}
            </button>
          ))}
        </div>

        {/* Results */}
        <div className="flex-1 overflow-y-auto p-3 min-h-[260px]">
          {loading ? (
            <div className="h-48 flex items-center justify-center gap-2 text-xs text-zinc-400">
              <Loader2 className="w-4 h-4 animate-spin text-blue-400" />
              Querying SQLite FTS5 + vector index...
            </div>
          ) : error ? (
            <div className="p-4 rounded border border-amber-500/30 bg-amber-950/20 text-xs text-amber-200 space-y-1">
              <div className="font-semibold">Motion search unavailable</div>
              <div className="text-amber-300/80">{error}</div>
            </div>
          ) : items.length === 0 ? (
            <div className="h-48 flex items-center justify-center text-xs text-zinc-500">
              No matching clips found. Try clearing the category filter or paired toggle.
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
              {items.map((clip) => {
                const isActive = currentClipId === clip.clip_id;
                return (
                  <button
                    key={clip.clip_id}
                    type="button"
                    disabled={!targetBeat}
                    onClick={() => {
                      if (!targetBeat) return;
                      onAssignClip(targetBeat.id, clip);
                      onClose();
                    }}
                    className={`p-2.5 rounded-md border text-left space-y-1.5 transition-colors ${
                      isActive
                        ? 'bg-blue-500/15 border-blue-500 text-zinc-100'
                        : targetBeat
                          ? 'bg-zinc-900/60 border-zinc-800 hover:border-blue-500/60 hover:bg-zinc-900'
                          : 'bg-zinc-900/40 border-zinc-800/70 opacity-80 cursor-default'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="text-xs font-semibold text-zinc-100 truncate flex items-center gap-1.5">
                          {isActive && <Check className="w-3.5 h-3.5 text-emerald-400 shrink-0" />}
                          <span className="truncate">{clip.name || clip.clip_id}</span>
                        </div>
                        <div className="text-[10px] font-mono text-zinc-500 truncate">
                          {clip.clip_id}
                        </div>
                      </div>
                      <div className="flex items-center gap-1 shrink-0">
                        {clip.pair_id && (
                          <span className="text-[9px] px-1.5 py-0.5 rounded bg-indigo-500/20 text-indigo-300">
                            {clip.role || 'paired'}
                          </span>
                        )}
                        {clip.score !== undefined && (
                          <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 tabular-timecode font-mono">
                            {clip.score.toFixed(2)}
                          </span>
                        )}
                      </div>
                    </div>

                    {(clip.summary_zh || clip.summary_en) && (
                      <p className="text-[11px] text-zinc-400 line-clamp-2 leading-snug">
                        {clip.summary_zh || clip.summary_en}
                      </p>
                    )}

                    <div className="flex flex-wrap items-center gap-1.5 text-[10px] text-zinc-400 tabular-timecode">
                      <span className="px-1.5 py-0.5 rounded bg-zinc-800 text-zinc-200">
                        {clip.category}
                      </span>
                      <span className="px-1.5 py-0.5 rounded bg-zinc-950 border border-zinc-800">
                        {clip.duration_frames}f ({(clip.duration_frames / (clip.fps || 24)).toFixed(1)}s)
                      </span>
                      <span className="px-1.5 py-0.5 rounded bg-zinc-950 border border-zinc-800">
                        {clip.motion_type}
                      </span>
                      {clip.is_loopable && (
                        <span className="px-1 rounded bg-sky-500/15 text-sky-300">loop</span>
                      )}
                      {clip.strike_candidates.length > 0 && (
                        <span className="px-1 rounded bg-rose-500/15 text-rose-300">
                          hit@{clip.strike_candidates[0]}
                        </span>
                      )}
                    </div>

                    {clip.tags.length > 0 && (
                      <div className="flex flex-wrap gap-1 pt-0.5">
                        {clip.tags.slice(0, 8).map((tag) => (
                          <span
                            key={tag}
                            className="text-[9px] px-1 py-0.2 rounded bg-zinc-950 text-zinc-500"
                          >
                            #{tag}
                          </span>
                        ))}
                      </div>
                    )}
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Pagination footer */}
        <div className="px-4 py-2 border-t border-zinc-800 bg-zinc-900/50 flex items-center justify-between text-[11px] text-zinc-400">
          <span className="tabular-timecode">
            Showing {items.length === 0 ? 0 : offset + 1}–{offset + items.length} of {total}
          </span>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={offset === 0 || loading}
              onClick={() => void runSearch(Math.max(0, offset - PAGE_LIMIT))}
              className="px-2.5 py-1 rounded bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200"
            >
              Prev
            </button>
            <button
              type="button"
              disabled={offset + items.length >= total || loading}
              onClick={() => void runSearch(offset + PAGE_LIMIT)}
              className="px-2.5 py-1 rounded bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200"
            >
              Next
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
