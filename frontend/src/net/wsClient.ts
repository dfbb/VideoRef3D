import type {
  CommandMessage,
  DirtySet,
  ExportRequestJob,
  PatchOp,
  ProjectState,
  QAIssue,
} from '../types/project';
import { decodeVrf1, type Vrf1Packet } from './vrf1';

export type WsConnectionStatus =
  | 'disconnected'
  | 'connecting'
  | 'connected'
  | 'reconnecting'
  | 'error';

export interface WsStateSyncMessage {
  event: 'state_sync';
  rev: number;
  project?: ProjectState;
  state?: ProjectState;
  dirty?: DirtySet;
  patch?: PatchOp[];
  qa_issues?: QAIssue[];
  skipped_locked?: string[];
  cmd_id?: string;
}

export interface WsQaReportMessage {
  event: 'qa_report';
  rev: number;
  qa_issues: QAIssue[];
}

export interface WsExportRequestMessage {
  event: 'export_request';
  rev?: number;
  job_id: string;
  project_id?: string;
  passes: ExportRequestJob['passes'];
  width?: number;
  height?: number;
  output_dir?: string | null;
  requested_at?: string;
}

export interface WsErrorMessage {
  event: 'error' | 'rev_conflict';
  code?: string;
  message: string;
  rev?: number;
  current_rev?: number;
  project?: ProjectState;
  state?: ProjectState;
  cmd_id?: string;
}

export type WsServerMessage =
  | WsStateSyncMessage
  | WsQaReportMessage
  | WsExportRequestMessage
  | WsErrorMessage;

export interface StudioWsClientCallbacks {
  onStatusChange?: (status: WsConnectionStatus) => void;
  onStateSync?: (msg: WsStateSyncMessage) => void;
  onQaReport?: (msg: WsQaReportMessage) => void;
  onExportRequest?: (job: ExportRequestJob) => void;
  onRevConflict?: (msg: WsErrorMessage) => void;
  onError?: (err: WsErrorMessage | Error) => void;
  onVrf1Packet?: (pkt: Vrf1Packet) => void;
}

export interface StudioWsClientOptions extends StudioWsClientCallbacks {
  /** Base WebSocket URL (e.g. `ws://127.0.0.1:8765`). Defaults to current browser origin. */
  baseUrl?: string;
  reconnectBaseMs?: number;
  reconnectMaxMs?: number;
  dragThrottleMs?: number;
  webSocketFactory?: (url: string) => WebSocket;
}

interface PendingThrottledEntry {
  op: string;
  payload: Record<string, unknown>;
  coalesceKey: string;
  reason?: string;
  timer: ReturnType<typeof setTimeout> | null;
  lastSentAt: number;
}

function defaultWsBaseUrl(): string {
  if (typeof window !== 'undefined' && window.location) {
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    return `${proto}//${window.location.host}`;
  }
  return 'ws://127.0.0.1:8765';
}

function generateCmdId(seq: number): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `cmd_${Date.now().toString(36)}_${seq.toString(36)}`;
}

/**
 * Auto-reconnecting WebSocket client for `/ws/session/{project_id}`.
 * Handles JSON control/state events, binary `VRF1` frame streams,
 * `base_rev` optimistic-lock tracking, and `coalesce_key` drag throttling.
 */
export class StudioWsClient {
  private readonly baseUrl: string;
  private readonly reconnectBaseMs: number;
  private readonly reconnectMaxMs: number;
  private readonly dragThrottleMs: number;
  private readonly wsFactory: (url: string) => WebSocket;

  private callbacks: StudioWsClientCallbacks;
  private ws: WebSocket | null = null;
  private projectId: string | null = null;
  private _status: WsConnectionStatus = 'disconnected';
  private _baseRev = 0;
  private shouldReconnect = false;
  private reconnectAttempts = 0;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private cmdSeq = 0;
  private outboundQueue: CommandMessage[] = [];
  private throttled = new Map<string, PendingThrottledEntry>();

  constructor(options: StudioWsClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? defaultWsBaseUrl()).replace(/\/+$/, '');
    this.reconnectBaseMs = options.reconnectBaseMs ?? 500;
    this.reconnectMaxMs = options.reconnectMaxMs ?? 10_000;
    this.dragThrottleMs = options.dragThrottleMs ?? 33;
    this.wsFactory = options.webSocketFactory ?? ((url) => new WebSocket(url));
    this.callbacks = {
      onStatusChange: options.onStatusChange,
      onStateSync: options.onStateSync,
      onQaReport: options.onQaReport,
      onExportRequest: options.onExportRequest,
      onRevConflict: options.onRevConflict,
      onError: options.onError,
      onVrf1Packet: options.onVrf1Packet,
    };
  }

  get status(): WsConnectionStatus {
    return this._status;
  }

  get baseRev(): number {
    return this._baseRev;
  }

  get currentProjectId(): string | null {
    return this.projectId;
  }

  setBaseRev(rev: number): void {
    if (Number.isInteger(rev) && rev >= 0) {
      this._baseRev = rev;
    }
  }

  setCallbacks(callbacks: StudioWsClientCallbacks): void {
    this.callbacks = { ...this.callbacks, ...callbacks };
  }

  private setStatus(next: WsConnectionStatus): void {
    if (this._status === next) return;
    this._status = next;
    this.callbacks.onStatusChange?.(next);
  }

  connect(projectId: string, initialRev?: number): void {
    if (this.projectId === projectId && this.ws && this.ws.readyState <= WebSocket.OPEN) {
      if (initialRev !== undefined) this.setBaseRev(initialRev);
      return;
    }

    this.teardownSocket();
    this.clearReconnectTimer();
    this.clearThrottledTimers();
    this.outboundQueue = [];

    this.projectId = projectId;
    if (initialRev !== undefined) {
      this.setBaseRev(initialRev);
    }
    this.shouldReconnect = true;
    this.reconnectAttempts = 0;
    this.openSocket(false);
  }

  disconnect(): void {
    this.shouldReconnect = false;
    this.clearReconnectTimer();
    this.clearThrottledTimers();
    this.outboundQueue = [];
    this.teardownSocket();
    this.projectId = null;
    this.setStatus('disconnected');
  }

  sendCommand(
    op: string,
    payload: Record<string, unknown>,
    coalesceKey?: string,
    reason?: string,
  ): string {
    const cmdId = generateCmdId(++this.cmdSeq);
    const msg: CommandMessage = {
      op,
      cmd_id: cmdId,
      base_rev: this._baseRev,
      ...(coalesceKey ? { coalesce_key: coalesceKey } : {}),
      ...(reason ? { reason } : {}),
      payload,
    };

    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(msg));
    } else if (coalesceKey) {
      const idx = this.outboundQueue.findIndex((item) => item.coalesce_key === coalesceKey);
      if (idx >= 0) {
        this.outboundQueue[idx] = msg;
      } else {
        this.outboundQueue.push(msg);
      }
    } else {
      this.outboundQueue.push(msg);
    }
    return cmdId;
  }

  /**
   * Throttled command dispatch for high-frequency Gizmo / timeline drags.
   * Fires immediately if the throttle window has elapsed, otherwise coalesces
   * intermediate updates under `coalesceKey` and sends the latest payload on trailing edge.
   */
  sendThrottledCommand(
    op: string,
    payload: Record<string, unknown>,
    coalesceKey: string,
    reason?: string,
  ): void {
    const now = Date.now();
    const existing = this.throttled.get(coalesceKey);

    if (!existing) {
      this.sendCommand(op, payload, coalesceKey, reason);
      this.throttled.set(coalesceKey, {
        op,
        payload,
        coalesceKey,
        reason,
        timer: null,
        lastSentAt: now,
      });
      return;
    }

    const elapsed = now - existing.lastSentAt;
    if (elapsed >= this.dragThrottleMs && existing.timer === null) {
      existing.lastSentAt = now;
      existing.op = op;
      existing.payload = payload;
      existing.reason = reason;
      this.sendCommand(op, payload, coalesceKey, reason);
      return;
    }

    existing.op = op;
    existing.payload = payload;
    existing.reason = reason;

    if (existing.timer === null) {
      const delay = Math.max(0, this.dragThrottleMs - elapsed);
      existing.timer = setTimeout(() => {
        const entry = this.throttled.get(coalesceKey);
        if (!entry) return;
        entry.timer = null;
        entry.lastSentAt = Date.now();
        this.sendCommand(entry.op, entry.payload, entry.coalesceKey, entry.reason);
      }, delay);
    }
  }

  /** Immediately dispatches any trailing throttled drag update (call on pointer-up). */
  flushThrottled(coalesceKey?: string): void {
    if (coalesceKey !== undefined) {
      const entry = this.throttled.get(coalesceKey);
      if (!entry) return;
      if (entry.timer !== null) {
        clearTimeout(entry.timer);
        entry.timer = null;
        entry.lastSentAt = Date.now();
        this.sendCommand(entry.op, entry.payload, entry.coalesceKey, entry.reason);
      }
      this.throttled.delete(coalesceKey);
      return;
    }

    for (const key of Array.from(this.throttled.keys())) {
      this.flushThrottled(key);
    }
  }

  sendPatch(
    ops: PatchOp[],
    options: { coalesceKey?: string; reason?: string; throttled?: boolean } = {},
  ): string | undefined {
    const payload: Record<string, unknown> = { ops };
    if (options.reason) payload.reason = options.reason;
    if (options.throttled && options.coalesceKey) {
      this.sendThrottledCommand('apply_patch', payload, options.coalesceKey, options.reason);
      return undefined;
    }
    return this.sendCommand('apply_patch', payload, options.coalesceKey, options.reason);
  }

  private openSocket(isReconnect: boolean): void {
    if (!this.projectId) return;
    const url = `${this.baseUrl}/ws/session/${encodeURIComponent(this.projectId)}`;
    this.setStatus(isReconnect ? 'reconnecting' : 'connecting');

    let socket: WebSocket;
    try {
      socket = this.wsFactory(url);
    } catch (err) {
      this.setStatus('error');
      this.callbacks.onError?.(err instanceof Error ? err : new Error(String(err)));
      this.scheduleReconnect();
      return;
    }

    socket.binaryType = 'arraybuffer';
    this.ws = socket;

    socket.onopen = () => {
      if (this.ws !== socket) return;
      this.reconnectAttempts = 0;
      this.setStatus('connected');
      this.flushOutboundQueue();
    };

    socket.onmessage = (event: MessageEvent) => {
      if (this.ws !== socket) return;
      this.handleMessage(event.data);
    };

    socket.onerror = () => {
      if (this.ws !== socket) return;
      this.callbacks.onError?.(new Error(`WebSocket connection error on ${url}`));
    };

    socket.onclose = () => {
      if (this.ws !== socket) return;
      this.ws = null;
      if (this.shouldReconnect) {
        this.scheduleReconnect();
      } else {
        this.setStatus('disconnected');
      }
    };
  }

  private flushOutboundQueue(): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    while (this.outboundQueue.length > 0) {
      const msg = this.outboundQueue.shift()!;
      msg.base_rev = this._baseRev;
      this.ws.send(JSON.stringify(msg));
    }
  }

  private handleMessage(data: unknown): void {
    if (data instanceof ArrayBuffer) {
      this.handleBinaryFrame(data);
      return;
    }
    if (typeof Blob !== 'undefined' && data instanceof Blob) {
      data
        .arrayBuffer()
        .then((buf) => this.handleBinaryFrame(buf))
        .catch((err) =>
          this.callbacks.onError?.(err instanceof Error ? err : new Error(String(err))),
        );
      return;
    }
    if (typeof data === 'string') {
      this.handleTextFrame(data);
    }
  }

  private handleBinaryFrame(buffer: ArrayBuffer): void {
    try {
      const pkt = decodeVrf1(buffer);
      if (pkt.rev > this._baseRev) {
        this._baseRev = pkt.rev;
      }
      this.callbacks.onVrf1Packet?.(pkt);
    } catch (err) {
      this.callbacks.onError?.(err instanceof Error ? err : new Error(String(err)));
    }
  }

  private handleTextFrame(text: string): void {
    let parsed: WsServerMessage;
    try {
      parsed = JSON.parse(text) as WsServerMessage;
    } catch (err) {
      this.callbacks.onError?.(
        new Error(`Invalid WS JSON payload: ${err instanceof Error ? err.message : String(err)}`),
      );
      return;
    }

    switch (parsed.event) {
      case 'state_sync': {
        if (typeof parsed.rev === 'number' && parsed.rev >= 0) {
          this._baseRev = parsed.rev;
        }
        this.callbacks.onStateSync?.(parsed);
        break;
      }
      case 'qa_report': {
        if (typeof parsed.rev === 'number' && parsed.rev > this._baseRev) {
          this._baseRev = parsed.rev;
        }
        this.callbacks.onQaReport?.(parsed);
        break;
      }
      case 'export_request': {
        this.callbacks.onExportRequest?.({
          job_id: parsed.job_id,
          project_id: parsed.project_id ?? this.projectId ?? undefined,
          passes: parsed.passes,
          width: parsed.width,
          height: parsed.height,
          output_dir: parsed.output_dir,
          requested_at: parsed.requested_at,
        });
        break;
      }
      case 'rev_conflict': {
        const latestRev = parsed.current_rev ?? parsed.rev;
        if (typeof latestRev === 'number' && latestRev >= 0) {
          this._baseRev = latestRev;
        }
        this.callbacks.onRevConflict?.(parsed);
        this.callbacks.onError?.(parsed);
        break;
      }
      case 'error': {
        if (parsed.code === 'rev_conflict') {
          const latestRev = parsed.current_rev ?? parsed.rev;
          if (typeof latestRev === 'number' && latestRev >= 0) {
            this._baseRev = latestRev;
          }
          this.callbacks.onRevConflict?.(parsed);
        }
        this.callbacks.onError?.(parsed);
        break;
      }
    }
  }

  private scheduleReconnect(): void {
    this.clearReconnectTimer();
    this.setStatus('reconnecting');
    const exp = Math.min(
      this.reconnectMaxMs,
      this.reconnectBaseMs * Math.pow(2, this.reconnectAttempts),
    );
    const jitter = Math.round(exp * 0.2 * Math.random());
    this.reconnectAttempts += 1;
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      if (this.shouldReconnect) {
        this.openSocket(true);
      }
    }, exp + jitter);
  }

  private teardownSocket(): void {
    if (!this.ws) return;
    const socket = this.ws;
    this.ws = null;
    socket.onopen = null;
    socket.onmessage = null;
    socket.onerror = null;
    socket.onclose = null;
    try {
      socket.close();
    } catch {
      // Ignore already-closed sockets
    }
  }

  private clearReconnectTimer(): void {
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  private clearThrottledTimers(): void {
    for (const entry of this.throttled.values()) {
      if (entry.timer !== null) {
        clearTimeout(entry.timer);
      }
    }
    this.throttled.clear();
  }
}
