import type {
  ActionCategory,
  AppSettings,
  CommandMessage,
  DefaultApplied,
  DirtySet,
  ExportPassName,
  MissingClipRecord,
  MotionSearchItem,
  PatchOp,
  ProjectState,
  ProjectSummary,
  QAIssue,
  RigProfile,
  ThinkingMode,
} from '../types/project';

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly detail: unknown;

  constructor(status: number, message: string, detail?: unknown, code?: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
    this.code = code ?? (status === 409 ? 'rev_conflict' : `http_${status}`);
  }

  get isRevConflict(): boolean {
    return this.status === 409 || this.code === 'rev_conflict';
  }
}

export interface CreateProjectRequest {
  name?: string;
  source_prompt?: string;
  duration_frames?: number;
  seed?: number;
}

export interface MotionSearchParams {
  q?: string;
  category?: ActionCategory | string;
  paired?: boolean;
  limit?: number;
  offset?: number;
}

export interface MotionSearchResponse {
  items: MotionSearchItem[];
  total: number;
  query_ms?: number;
}

export interface LLMPlanRequest {
  prompt: string;
  duration_frames?: number;
  seed?: number;
  model?: string | null;
  thinking?: ThinkingMode;
}

export interface LLMPlanResponse {
  project: ProjectState;
  rev: number;
  qa_issues: QAIssue[];
  defaults_applied: DefaultApplied[];
  repairs_used: number;
  fallback_used: boolean;
  usage?: Record<string, number>;
}

export interface LLMPatchRequest {
  instruction: string;
  target_ids?: string[];
  base_rev?: number;
  model?: string | null;
  thinking?: ThinkingMode;
}

export interface LLMPatchResponse {
  project: ProjectState;
  rev: number;
  ops: PatchOp[];
  dirty?: DirtySet;
  skipped_locked: string[];
  qa_issues: QAIssue[];
  repairs_used: number;
  diff_summary?: string;
}

export interface CommandResponse {
  project?: ProjectState;
  rev: number;
  dirty?: DirtySet;
  skipped_locked: string[];
  qa_issues: QAIssue[];
  diff_summary?: string;
}

export interface ExportMetaBundle {
  camera_json: Record<string, unknown>;
  pose_2d_json: Record<string, unknown>;
  cuts_otio: Record<string, unknown>;
}

export interface UploadArtifactResponse {
  job_id: string;
  filename: string;
  bytes_written: number;
  path: string;
}

export interface UpdateSettingsRequest {
  default_model?: string | null;
  thinking?: ThinkingMode;
  default_export?: {
    width?: number;
    height?: number;
    bitrate_mbps?: number;
    passes?: ExportPassName[];
  };
}

export interface ApiClientOptions {
  baseUrl?: string;
  fetchImpl?: typeof fetch;
}

const SAFE_FILENAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;

function assertSafeFilename(filename: string): void {
  if (
    !SAFE_FILENAME_RE.test(filename) ||
    filename.includes('..') ||
    filename.includes('/') ||
    filename.includes('\\')
  ) {
    throw new ApiError(400, `Unsafe export filename: ${filename}`, undefined, 'invalid_filename');
  }
}

function encodePathSegments(filePath: string): string {
  return filePath
    .split('/')
    .filter((seg) => seg.length > 0)
    .map((seg) => encodeURIComponent(seg))
    .join('/');
}

export class ApiClient {
  private readonly baseUrl: string;
  private readonly fetchImpl: typeof fetch;

  constructor(options: ApiClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? '').replace(/\/+$/, '');
    this.fetchImpl = options.fetchImpl ?? ((...args) => globalThis.fetch(...args));
  }

  private url(path: string, query?: Record<string, string | number | boolean | undefined>): string {
    const full = `${this.baseUrl}${path.startsWith('/') ? path : `/${path}`}`;
    if (!query) return full;
    const params = new URLSearchParams();
    for (const [k, v] of Object.entries(query)) {
      if (v !== undefined && v !== '') {
        params.set(k, String(v));
      }
    }
    const qs = params.toString();
    return qs ? `${full}?${qs}` : full;
  }

  private async requestJson<T>(
    path: string,
    init: RequestInit = {},
    query?: Record<string, string | number | boolean | undefined>,
  ): Promise<T> {
    const headers = new Headers(init.headers);
    if (init.body !== undefined && !(init.body instanceof FormData) && !headers.has('Content-Type')) {
      headers.set('Content-Type', 'application/json');
    }
    if (!headers.has('Accept')) {
      headers.set('Accept', 'application/json');
    }

    const res = await this.fetchImpl(this.url(path, query), { ...init, headers });
    const contentType = res.headers.get('content-type') ?? '';
    const isJson = contentType.includes('application/json');

    if (!res.ok) {
      let detail: unknown;
      let message = `Request failed (${res.status} ${res.statusText})`;
      let code: string | undefined;
      if (isJson) {
        try {
          const body = (await res.json()) as Record<string, unknown>;
          detail = body.detail ?? body;
          if (typeof body.detail === 'string') {
            message = body.detail;
          } else if (typeof body.message === 'string') {
            message = body.message;
          } else if (typeof body.error === 'string') {
            message = body.error;
          }
          if (typeof body.code === 'string') {
            code = body.code;
          }
        } catch {
          // Ignore malformed JSON error payload
        }
      } else {
        const text = await res.text().catch(() => '');
        if (text) message = text.slice(0, 300);
      }
      throw new ApiError(res.status, message, detail, code);
    }

    if (res.status === 204) {
      return undefined as T;
    }
    return (await res.json()) as T;
  }

  // ---- Projects ----

  async listProjects(): Promise<ProjectSummary[]> {
    const data = await this.requestJson<ProjectSummary[] | { projects: ProjectSummary[] }>(
      '/api/projects',
    );
    return Array.isArray(data) ? data : data.projects;
  }

  async createProject(body: CreateProjectRequest = {}): Promise<ProjectState> {
    return this.requestJson<ProjectState>('/api/projects', {
      method: 'POST',
      body: JSON.stringify(body),
    });
  }

  async getProject(projectId: string): Promise<ProjectState> {
    return this.requestJson<ProjectState>(`/api/projects/${encodeURIComponent(projectId)}`);
  }

  async saveProject(projectId: string, project: ProjectState): Promise<ProjectState> {
    return this.requestJson<ProjectState>(`/api/projects/${encodeURIComponent(projectId)}`, {
      method: 'PUT',
      body: JSON.stringify(project),
    });
  }

  async deleteProject(projectId: string): Promise<{ deleted: boolean; id: string }> {
    return this.requestJson<{ deleted: boolean; id: string }>(
      `/api/projects/${encodeURIComponent(projectId)}`,
      { method: 'DELETE' },
    );
  }

  // ---- Assets ----

  getMannequinUrl(filePath: string): string {
    return this.url(`/api/assets/mannequins/${encodePathSegments(filePath)}`);
  }

  async fetchMannequin(filePath: string): Promise<ArrayBuffer> {
    const res = await this.fetchImpl(this.getMannequinUrl(filePath));
    if (!res.ok) {
      throw new ApiError(res.status, `Failed to load mannequin asset "${filePath}" (${res.status})`);
    }
    return res.arrayBuffer();
  }

  async listRigProfiles(): Promise<RigProfile[]> {
    const data = await this.requestJson<
      RigProfile[] | { profiles: RigProfile[] } | Record<string, RigProfile>
    >('/api/assets/rig-profiles');
    if (Array.isArray(data)) return data;
    if ('profiles' in data && Array.isArray(data.profiles)) return data.profiles;
    return Object.values(data as Record<string, RigProfile>);
  }

  // ---- Motions ----

  async searchMotions(params: MotionSearchParams = {}): Promise<MotionSearchResponse> {
    const data = await this.requestJson<MotionSearchResponse | MotionSearchItem[]>(
      '/api/motions/search',
      {},
      {
        q: params.q,
        category: params.category,
        paired: params.paired,
        limit: params.limit,
        offset: params.offset,
      },
    );
    if (Array.isArray(data)) {
      return { items: data, total: data.length };
    }
    return data;
  }

  async listMissingClips(): Promise<MissingClipRecord[]> {
    const data = await this.requestJson<MissingClipRecord[] | { items: MissingClipRecord[] }>(
      '/api/motions/missing',
    );
    return Array.isArray(data) ? data : data.items;
  }

  async deleteMissingClip(id: number): Promise<{ deleted: boolean; id: number }> {
    return this.requestJson<{ deleted: boolean; id: number }>(
      `/api/motions/missing/${encodeURIComponent(String(id))}`,
      { method: 'DELETE' },
    );
  }

  // ---- LLM Planning & Patching ----

  async llmPlan(projectId: string, body: LLMPlanRequest): Promise<LLMPlanResponse> {
    return this.requestJson<LLMPlanResponse>(
      `/api/projects/${encodeURIComponent(projectId)}/llm/plan`,
      {
        method: 'POST',
        body: JSON.stringify({
          thinking: 'none',
          ...body,
        }),
      },
    );
  }

  async llmPatch(projectId: string, body: LLMPatchRequest): Promise<LLMPatchResponse> {
    return this.requestJson<LLMPatchResponse>(
      `/api/projects/${encodeURIComponent(projectId)}/llm/patch`,
      {
        method: 'POST',
        body: JSON.stringify({
          thinking: 'none',
          ...body,
        }),
      },
    );
  }

  // ---- Commands / Undo / Redo ----

  async sendCommand(projectId: string, command: CommandMessage): Promise<CommandResponse> {
    return this.requestJson<CommandResponse>(
      `/api/projects/${encodeURIComponent(projectId)}/command`,
      {
        method: 'POST',
        body: JSON.stringify(command),
      },
    );
  }

  async undo(projectId: string): Promise<CommandResponse> {
    return this.requestJson<CommandResponse>(
      `/api/projects/${encodeURIComponent(projectId)}/undo`,
      { method: 'POST' },
    );
  }

  async redo(projectId: string): Promise<CommandResponse> {
    return this.requestJson<CommandResponse>(
      `/api/projects/${encodeURIComponent(projectId)}/redo`,
      { method: 'POST' },
    );
  }

  // ---- Exports ----

  async getExportMeta(
    projectId: string,
    params?: { width?: number; height?: number },
  ): Promise<ExportMetaBundle> {
    return this.requestJson<ExportMetaBundle>(
      `/api/projects/${encodeURIComponent(projectId)}/export-meta`,
      {},
      params,
    );
  }

  async uploadExportArtifact(
    jobId: string,
    filename: string,
    data: Blob | ArrayBuffer | Uint8Array | string,
    contentType = 'application/octet-stream',
  ): Promise<UploadArtifactResponse> {
    assertSafeFilename(filename);
    let blob: Blob;
    if (data instanceof Blob) {
      blob = data;
    } else if (data instanceof Uint8Array) {
      const copy = new Uint8Array(data.byteLength);
      copy.set(data);
      blob = new Blob([copy], { type: contentType });
    } else {
      blob = new Blob([data], { type: contentType });
    }

    const form = new FormData();
    form.append('file', blob, filename);
    form.append('filename', filename);

    return this.requestJson<UploadArtifactResponse>(
      `/api/exports/${encodeURIComponent(jobId)}/upload`,
      {
        method: 'POST',
        body: form,
      },
    );
  }

  // ---- Settings (redacted, never includes auth tokens) ----

  async getSettings(): Promise<AppSettings> {
    return this.requestJson<AppSettings>('/api/settings');
  }

  async updateSettings(body: UpdateSettingsRequest): Promise<AppSettings> {
    return this.requestJson<AppSettings>('/api/settings', {
      method: 'PUT',
      body: JSON.stringify(body),
    });
  }
}

export function createApiClient(options?: ApiClientOptions): ApiClient {
  return new ApiClient(options);
}

export const apiClient = new ApiClient();
