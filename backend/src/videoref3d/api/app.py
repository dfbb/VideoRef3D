"""FastAPI REST and WebSocket backend server for VideoRef3D.

Owns single-source-of-truth ``ProjectSession`` state, ``project.vref.json`` persistence,
redacted ``config.yaml`` LLM registry settings, motion search / ``missing_clips`` endpoints,
path-traversal-safe asset serving and export artifact upload, and multi-client
``WS /ws/session/{project_id}`` state sync + 4-byte-aligned ``VRF1`` binary frame streaming.
"""

from __future__ import annotations

import asyncio
import json
import mimetypes
import os
import re
import uuid
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, StrictInt, ValidationError

from videoref3d.engine.exporters import (
    build_camera_json,
    build_cuts_otio,
    build_pose_2d_json,
)
from videoref3d.engine.layout import project_from_shot_dsl
from videoref3d.engine.session import ApplyResult, ProjectSession, RevConflictError
from videoref3d.generators.clients import GeneratorConfig
from videoref3d.generators.router import GenerativeMotionRouter
from videoref3d.llm.config import LLMRegistry, ThinkingMode
from videoref3d.llm.planner import DirectorPlanner
from videoref3d.llm.providers import LLMProviderError
from videoref3d.motions.clip_io import ClipCache
from videoref3d.motions.retarget import default_rig_profiles_dir, load_rig_profiles
from videoref3d.motions.retriever import HybridRetriever
from videoref3d.motions.starters import populate_starter_library
from videoref3d.motions.store import ClipRecord, MotionStore
from videoref3d.protocol.vrf1 import encode_dirty_vrf1, encode_vrf1
from videoref3d.schema.constants import DEFAULT_DURATION_FRAMES, SCHEMA_VERSION
from videoref3d.schema.models import (
    Command,
    DirtySet,
    FrameRange,
    PatchOp,
    ProjectState,
    QAIssue,
)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_UPLOAD_CHUNK_BYTES = 1024 * 1024
_DEFAULT_EXPORT_PASSES = ["color_clay", "camera_json", "pose_2d", "cuts_otio"]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _validate_safe_id(value: str, label: str = "id") -> str:
    if not value or not _SAFE_ID_RE.fullmatch(value) or value in (".", ".."):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid {label}: must match ^[A-Za-z0-9_-]{{1,64}}$",
        )
    return value


def _validate_upload_filename(raw: str | None) -> str:
    if raw is None or not raw:
        raise HTTPException(status_code=400, detail="Missing export upload filename")
    if len(raw) > 128:
        raise HTTPException(status_code=400, detail="Export filename exceeds 128 characters")
    if (
        "\x00" in raw
        or "/" in raw
        or "\\" in raw
        or ".." in raw
        or raw.startswith(".")
        or any(ord(ch) < 32 for ch in raw)
        or Path(raw).name != raw
        or raw in (".", "..")
        or not _SAFE_FILENAME_RE.fullmatch(raw)
    ):
        raise HTTPException(status_code=400, detail=f"Unsafe export filename rejected: {raw!r}")
    return raw


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


def summarize_qa_issues(issues: list[QAIssue]) -> dict[str, Any]:
    """Build compact counts grouped by severity and code for REST/MCP responses."""
    errors = 0
    warnings = 0
    info = 0
    by_code: dict[str, int] = {}
    for iss in issues:
        if iss.severity == "error":
            errors += 1
        elif iss.severity == "warning":
            warnings += 1
        else:
            info += 1
        by_code[iss.code] = by_code.get(iss.code, 0) + 1
    return {
        "total": len(issues),
        "errors": errors,
        "warnings": warnings,
        "info": info,
        "by_code": by_code,
    }


def _parse_frame_range_arg(raw: Any, duration_frames: int) -> FrameRange | None:
    if raw is None:
        return None
    if isinstance(raw, FrameRange):
        return raw
    if isinstance(raw, dict):
        start = int(raw["start"])
        end = int(raw["end"])
    elif isinstance(raw, (list, tuple)) and len(raw) == 2:
        start = int(raw[0])
        end = int(raw[1])
    else:
        raise ValueError("frames must be {start, end} or [start, end]")
    if start < 0 or end <= start or end > duration_frames:
        raise ValueError(
            f"frames [{start}, {end}) out of bounds for duration_frames={duration_frames}"
        )
    return FrameRange(start=start, end=end)


def _repo_assets_dir() -> Path:
    return Path(__file__).resolve().parents[4] / "assets"


def _clip_record_to_search_item(
    rec: ClipRecord,
    *,
    score: float | None = None,
    pair_id: str | None = None,
    role: str | None = None,
    partner_clip_id: str | None = None,
) -> dict[str, Any]:
    meta = rec.metadata or {}
    item: dict[str, Any] = {
        "clip_id": rec.clip_id,
        "name": rec.title,
        "title": rec.title,
        "category": rec.category,
        "tags": list(rec.tags),
        "summary_zh": rec.summary_zh,
        "summary_en": rec.summary_en,
        "duration_frames": int(rec.duration_frames),
        "fps": int(rec.fps),
        "motion_type": rec.motion_type,
        "displacement_xz": float(rec.displacement_xz),
        "delta_yaw_deg": float(rec.delta_yaw_deg),
        "is_loopable": bool(rec.is_loopable),
        "has_airtime": bool(rec.has_airtime),
        "strike_candidates": list(rec.strike_candidates),
        "has_fingers": bool(meta.get("has_fingers", False)),
        "source_height_m": float(rec.source_height_m),
        "pair_id": pair_id,
        "role": role or ("single" if pair_id is None else None),
    }
    if score is not None:
        item["score"] = float(score)
    if partner_clip_id is not None:
        item["partner_clip_id"] = partner_clip_id
    return item


# --- Request DTOs matching frontend/src/net/apiClient.ts ---


class CreateProjectRequest(BaseModel):
    id: str | None = None
    name: str | None = None
    source_prompt: str = ""
    duration_frames: StrictInt = Field(default=DEFAULT_DURATION_FRAMES, gt=0)
    seed: StrictInt = 42


class LLMPlanRequest(BaseModel):
    prompt: str = Field(min_length=1)
    duration_frames: StrictInt | None = Field(default=None, gt=0)
    seed: StrictInt | None = None
    model: str | None = None
    thinking: ThinkingMode | None = None
    motion_mode: Literal["auto", "generate", "library"] = "auto"


class LLMPatchRequest(BaseModel):
    instruction: str = Field(min_length=1)
    target_ids: list[str] | None = None
    base_rev: StrictInt | None = Field(default=None, ge=0)
    model: str | None = None
    thinking: ThinkingMode | None = None


class SetLockRequest(BaseModel):
    paths: list[str] = Field(default_factory=list)
    locked: bool
    locked_by: Literal["user", "mcp", "system"] = "user"
    reason: str = ""
    base_rev: StrictInt | None = Field(default=None, ge=0)


class ValidateRequest(BaseModel):
    frames: Any = None


class ExportRequestBody(BaseModel):
    passes: list[str] = Field(default_factory=lambda: list(_DEFAULT_EXPORT_PASSES))
    output_dir: str | None = None
    width: StrictInt = Field(default=1280, gt=0, le=7680)
    height: StrictInt = Field(default=720, gt=0, le=4320)
    job_id: str | None = None


class DefaultExportUpdate(BaseModel):
    width: StrictInt | None = Field(default=None, gt=0, le=7680)
    height: StrictInt | None = Field(default=None, gt=0, le=4320)
    bitrate_mbps: float | None = Field(default=None, gt=0.1, le=200.0)
    passes: list[str] | None = None


class UpdateSettingsRequest(BaseModel):
    default_model: str | None = None
    thinking: ThinkingMode | None = None
    default_export: DefaultExportUpdate | None = None


class ServerState:
    """In-memory runtime registry shared across REST and WebSocket endpoints."""

    def __init__(
        self,
        workspace_root: Path,
        *,
        config_path: Path | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        auto_init_starters: bool = True,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.projects_dir = self.workspace_root / "projects"
        self.exports_dir = self.workspace_root / "exports"
        self.motion_lib_dir = self.workspace_root / "motion_lib"
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self.motion_lib_dir.mkdir(parents=True, exist_ok=True)

        local_assets = self.workspace_root / "assets"
        repo_assets = _repo_assets_dir()
        self.assets_dir = local_assets if local_assets.is_dir() else repo_assets
        self.mannequins_dir = (
            local_assets / "mannequins"
            if (local_assets / "mannequins").is_dir()
            else repo_assets / "mannequins"
        )
        self.rig_profiles_dir = (
            local_assets / "rig_profiles"
            if (local_assets / "rig_profiles").is_dir()
            else default_rig_profiles_dir()
        )

        self.config_path = (
            Path(config_path) if config_path is not None else self.workspace_root / "config.yaml"
        )
        self.registry: LLMRegistry = LLMRegistry.from_yaml(self.config_path, missing_ok=True)
        self.transport = transport

        self.default_model: str | None = self.registry.default_model_name
        self.thinking: ThinkingMode = "none"
        env_mm = os.environ.get("VIDEOREF3D_MOTION_MODE", "library").strip().lower()
        self.motion_mode: Literal["generate", "library"] = (
            "generate" if env_mm == "generate" else "library"
        )
        self.generator_config = GeneratorConfig.from_env()
        self.default_export: dict[str, Any] = {
            "width": 1280,
            "height": 720,
            "bitrate_mbps": 6,
            "passes": list(_DEFAULT_EXPORT_PASSES),
        }

        self.db_path = self.motion_lib_dir / "index.sqlite"
        self.emb_path = self.motion_lib_dir / "embeddings.npy"
        self._store: MotionStore | None = None
        self._retriever: HybridRetriever | None = None
        self.clip_cache = ClipCache(max_items=256)

        if auto_init_starters:
            need_seed = not self.db_path.exists()
            if not need_seed:
                need_seed = self.store.count_clips() == 0
            if need_seed:
                populate_starter_library(self.motion_lib_dir, self.assets_dir)
                if self._retriever is not None:
                    self._retriever.invalidate_cache()

        self.sessions: dict[str, ProjectSession] = {}
        self.project_locks: dict[str, asyncio.Lock] = {}
        self.ws_rooms: dict[str, set[WebSocket]] = {}
        self.export_jobs: dict[str, dict[str, Any]] = {}

    @property
    def store(self) -> MotionStore:
        if self._store is None:
            self._store = MotionStore(self.db_path, self.emb_path)
            self._retriever = HybridRetriever(self._store)
        return self._store

    @property
    def retriever(self) -> HybridRetriever:
        _ = self.store
        assert self._retriever is not None
        return self._retriever

    def close(self) -> None:
        if self._store is not None:
            self._store.close()
            self._store = None
            self._retriever = None

    def get_lock(self, project_id: str) -> asyncio.Lock:
        lock = self.project_locks.get(project_id)
        if lock is None:
            lock = asyncio.Lock()
            self.project_locks[project_id] = lock
        return lock

    def project_file(self, project_id: str) -> Path:
        safe_id = _validate_safe_id(project_id, "project_id")
        target = (self.projects_dir / f"{safe_id}.vref.json").resolve()
        if not target.is_relative_to(self.projects_dir.resolve()):
            raise HTTPException(status_code=400, detail="Unsafe project_id path")
        return target

    def save_project(self, project: ProjectState) -> Path:
        target = self.project_file(project.id)
        payload = json.dumps(project.model_dump(mode="json"), ensure_ascii=False, indent=2)
        _atomic_write_text(target, payload)
        return target

    def get_session(self, project_id: str) -> ProjectSession:
        safe_id = _validate_safe_id(project_id, "project_id")
        sess = self.sessions.get(safe_id)
        if sess is not None:
            return sess
        fpath = self.project_file(safe_id)
        if not fpath.is_file():
            raise HTTPException(status_code=404, detail=f"Project {safe_id!r} not found")
        try:
            proj = ProjectState.model_validate_json(fpath.read_text(encoding="utf-8"))
        except (ValidationError, ValueError) as exc:
            raise HTTPException(status_code=500, detail=f"Corrupt project file {safe_id!r}: {exc}") from exc
        if proj.id != safe_id:
            proj = proj.model_copy(update={"id": safe_id})
        sess = ProjectSession(proj, store=self.store, cache=self.clip_cache)
        self.sessions[safe_id] = sess
        return sess

    def list_project_summaries(self) -> list[dict[str, Any]]:
        summaries: dict[str, dict[str, Any]] = {}
        if self.projects_dir.is_dir():
            for path in sorted(self.projects_dir.glob("*.vref.json")):
                pid = path.name[: -len(".vref.json")]
                if not _SAFE_ID_RE.fullmatch(pid):
                    continue
                mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).isoformat(
                    timespec="seconds"
                )
                if pid in self.sessions:
                    proj = self.sessions[pid].project
                else:
                    try:
                        raw = json.loads(path.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    summaries[pid] = {
                        "id": str(raw.get("id", pid)),
                        "name": str(raw.get("name", pid)),
                        "rev": int(raw.get("rev", 0)),
                        "duration_frames": int(raw.get("duration_frames", DEFAULT_DURATION_FRAMES)),
                        "fps": int(raw.get("fps", 24)),
                        "source_prompt": str(raw.get("source_prompt", "")),
                        "updated_at": mtime,
                    }
                    continue
                summaries[pid] = {
                    "id": proj.id,
                    "name": proj.name,
                    "rev": int(proj.rev),
                    "duration_frames": int(proj.duration_frames),
                    "fps": int(proj.fps),
                    "source_prompt": proj.source_prompt,
                    "updated_at": mtime,
                }
        for pid, sess in self.sessions.items():
            if pid not in summaries:
                proj = sess.project
                summaries[pid] = {
                    "id": proj.id,
                    "name": proj.name,
                    "rev": int(proj.rev),
                    "duration_frames": int(proj.duration_frames),
                    "fps": int(proj.fps),
                    "source_prompt": proj.source_prompt,
                    "updated_at": _utc_now(),
                }
        return sorted(summaries.values(), key=lambda x: str(x.get("updated_at", "")), reverse=True)

    def public_settings(self) -> dict[str, Any]:
        """Return strictly redacted settings payload containing ZERO auth tokens."""
        models = []
        for entry in self.registry.list_public():
            clean = {
                "model": entry["model"],
                "base_url": entry["base_url"],
                "llm_type": entry["llm_type"],
                "max_output_tokens": entry["max_output_tokens"],
                "thinking": entry["thinking"],
                "is_default": entry["model"] == self.default_model,
            }
            models.append(clean)
        return {
            "models": models,
            "default_model": self.default_model,
            "thinking": self.thinking,
            "default_export": {
                "width": int(self.default_export["width"]),
                "height": int(self.default_export["height"]),
                "bitrate_mbps": float(self.default_export["bitrate_mbps"]),
                "passes": list(self.default_export["passes"]),
            },
        }

    def planner(self) -> DirectorPlanner:
        return DirectorPlanner(self.registry, transport=self.transport)

    async def broadcast_json(self, project_id: str, payload: dict[str, Any]) -> int:
        sockets = list(self.ws_rooms.get(project_id, ()))
        if not sockets:
            return 0
        text = json.dumps(payload, ensure_ascii=False)
        dead: list[WebSocket] = []
        sent = 0
        for ws in sockets:
            try:
                await ws.send_text(text)
                sent += 1
            except Exception:  # noqa: BLE001
                dead.append(ws)
        if dead:
            room = self.ws_rooms.get(project_id)
            if room is not None:
                for ws in dead:
                    room.discard(ws)
        return sent

    async def broadcast_bytes(self, project_id: str, data: bytes) -> int:
        sockets = list(self.ws_rooms.get(project_id, ()))
        if not sockets:
            return 0
        dead: list[WebSocket] = []
        sent = 0
        for ws in sockets:
            try:
                await ws.send_bytes(data)
                sent += 1
            except Exception:  # noqa: BLE001
                dead.append(ws)
        if dead:
            room = self.ws_rooms.get(project_id)
            if room is not None:
                for ws in dead:
                    room.discard(ws)
        return sent

    async def broadcast_state_and_vrf1(
        self,
        project_id: str,
        session: ProjectSession,
        *,
        dirty: DirtySet | None = None,
        patch: list[PatchOp] | None = None,
        qa_issues: list[QAIssue] | None = None,
        skipped_locked: list[str] | None = None,
        cmd_id: str | None = None,
        send_full_vrf1: bool = False,
        include_vrf1: bool = True,
    ) -> None:
        if not self.ws_rooms.get(project_id):
            return
        bundle = session.get_compiled_frame_bundle()
        issues = qa_issues if qa_issues is not None else bundle.qa_issues
        sync_msg: dict[str, Any] = {
            "event": "state_sync",
            "rev": int(session.project.rev),
            "project": session.project.model_dump(mode="json"),
            "qa_issues": [iss.model_dump(mode="json") for iss in issues],
            "skipped_locked": list(skipped_locked or []),
        }
        if dirty is not None:
            sync_msg["dirty"] = dirty.model_dump(mode="json")
        if patch is not None:
            sync_msg["patch"] = [op.model_dump(mode="json") for op in patch]
        if cmd_id:
            sync_msg["cmd_id"] = cmd_id
        await self.broadcast_json(project_id, sync_msg)

        if not include_vrf1:
            return
        if send_full_vrf1 or dirty is None:
            pkt = encode_vrf1(bundle, session.project.rev)
        else:
            pkt = encode_dirty_vrf1(bundle, session.project.rev, dirty)
        if pkt is not None:
            await self.broadcast_bytes(project_id, pkt)


def _conflict_response(exc: RevConflictError, project: ProjectState) -> JSONResponse:
    return JSONResponse(
        status_code=409,
        content={
            "detail": str(exc),
            "code": "rev_conflict",
            "expected_rev": exc.expected_rev,
            "actual_rev": exc.actual_rev,
            "project": project.model_dump(mode="json"),
        },
    )


def _command_response_dict(session: ProjectSession, res: ApplyResult) -> dict[str, Any]:
    return {
        "project": session.project.model_dump(mode="json"),
        "rev": int(res.rev),
        "dirty": res.dirty.model_dump(mode="json"),
        "skipped_locked": list(res.skipped_locked),
        "qa_issues": [iss.model_dump(mode="json") for iss in res.qa_issues],
        "diff_summary": "; ".join(res.diff_summary),
        "diff_items": list(res.diff_summary),
    }


def _dedupe_preserve(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def create_app(
    workspace_root: Path | str,
    *,
    config_path: Path | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    auto_init_starters: bool = True,
) -> FastAPI:
    """Create and configure the VideoRef3D FastAPI application."""
    state = ServerState(
        Path(workspace_root),
        config_path=config_path,
        transport=transport,
        auto_init_starters=auto_init_starters,
    )

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            state.close()

    app = FastAPI(title="VideoRef3D API", version="0.1.0", lifespan=_lifespan)
    app.state.server_state = state

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ---- Health ----

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "schema_version": SCHEMA_VERSION,
            "clips_count": state.store.count_clips(),
            "models_count": len(state.registry),
        }

    # ---- Projects ----

    @app.get("/api/projects")
    async def list_projects() -> list[dict[str, Any]]:
        return state.list_project_summaries()

    @app.post("/api/projects")
    async def create_project(body: CreateProjectRequest | None = None) -> dict[str, Any]:
        req = body or CreateProjectRequest()
        if req.id is not None:
            pid = _validate_safe_id(req.id, "project_id")
            if pid in state.sessions or state.project_file(pid).exists():
                raise HTTPException(status_code=409, detail=f"Project {pid!r} already exists")
        else:
            pid = f"proj_{uuid.uuid4().hex[:8]}"

        project = ProjectState(
            id=pid,
            name=(req.name or "").strip() or f"Project {pid}",
            duration_frames=int(req.duration_frames),
            seed=int(req.seed),
            source_prompt=req.source_prompt,
        )
        async with state.get_lock(pid):
            session = ProjectSession(project, store=state.store, cache=state.clip_cache)
            state.sessions[pid] = session
            state.save_project(session.project)
        return session.project.model_dump(mode="json")

    @app.get("/api/projects/{project_id}")
    async def get_project(project_id: str) -> dict[str, Any]:
        safe_id = _validate_safe_id(project_id, "project_id")
        async with state.get_lock(safe_id):
            session = state.get_session(safe_id)
            return session.project.model_dump(mode="json")

    @app.put("/api/projects/{project_id}")
    async def save_project(project_id: str, project: ProjectState) -> dict[str, Any]:
        safe_id = _validate_safe_id(project_id, "project_id")
        updated = project.model_copy(update={"id": safe_id})
        async with state.get_lock(safe_id):
            session = ProjectSession(updated, store=state.store, cache=state.clip_cache)
            state.sessions[safe_id] = session
            state.save_project(session.project)
            await state.broadcast_state_and_vrf1(
                safe_id,
                session,
                dirty=DirtySet(full=True, props_dirty=True, camera_dirty=True, qa_dirty=True),
                send_full_vrf1=True,
            )
            return session.project.model_dump(mode="json")

    @app.delete("/api/projects/{project_id}")
    async def delete_project(project_id: str) -> dict[str, Any]:
        safe_id = _validate_safe_id(project_id, "project_id")
        async with state.get_lock(safe_id):
            fpath = state.project_file(safe_id)
            existed = safe_id in state.sessions or fpath.is_file()
            if not existed:
                raise HTTPException(status_code=404, detail=f"Project {safe_id!r} not found")
            state.sessions.pop(safe_id, None)
            if fpath.is_file():
                fpath.unlink()
            sockets = list(state.ws_rooms.pop(safe_id, ()))
            for ws in sockets:
                with suppress(Exception):
                    await ws.close(code=1001, reason="Project deleted")
        return {"deleted": True, "id": safe_id}

    # ---- Assets ----

    @app.get("/api/assets/mannequins/{file_path:path}")
    async def get_mannequin_asset(file_path: str) -> FileResponse:
        if (
            not file_path
            or "\x00" in file_path
            or "\\" in file_path
            or file_path.startswith("/")
            or ".." in file_path.split("/")
            or any(seg.startswith(".") for seg in file_path.split("/") if seg)
        ):
            raise HTTPException(status_code=400, detail="Unsafe mannequin asset path")

        root = state.mannequins_dir.resolve()
        candidate = (root / file_path).resolve()
        if not candidate.is_relative_to(root):
            raise HTTPException(status_code=400, detail="Mannequin asset path escapes root")
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail=f"Mannequin asset not found: {file_path}")

        suffix = candidate.suffix.lower()
        if suffix == ".glb":
            media_type = "model/gltf-binary"
        elif suffix == ".gltf":
            media_type = "model/gltf+json"
        else:
            media_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
        return FileResponse(candidate, media_type=media_type)

    @app.get("/api/assets/rig-profiles")
    async def list_rig_profiles() -> list[dict[str, Any]]:
        if not state.rig_profiles_dir.is_dir():
            return []
        profiles = load_rig_profiles(state.rig_profiles_dir)
        out: list[dict[str, Any]] = []
        for prof in profiles.values():
            out.append(
                {
                    "name": prof.name,
                    "detect_patterns": list(prof.detect_patterns),
                    "strip_suffix_regex": prof.strip_suffix_regex,
                    "source_up_axis": prof.source_up_axis,
                    "default_scale": float(prof.default_scale),
                    "joint_map": {k: list(v) for k, v in prof.joint_map.items()},
                    "spine_split": {k: dict(v) for k, v in prof.spine_split.items()},
                    "twist_bones": {k: [v[0], float(v[1])] for k, v in prof.twist_bones.items()},
                    "is_rigid_flat": bool(prof.is_rigid_flat),
                }
            )
        return out

    # ---- Motions ----

    @app.get("/api/generators/status")
    async def generators_status() -> dict[str, Any]:
        router = GenerativeMotionRouter(
            state.store,
            state.motion_lib_dir,
            config=state.generator_config,
        )
        avail = await router.probe_backends()
        return {
            "motion_mode": state.motion_mode,
            "hymotion_url": state.generator_config.hymotion_url,
            "kimodo_url": state.generator_config.kimodo_url,
            "backends": avail,
        }

    @app.get("/api/motions/search")
    async def search_motions(
        q: str = Query(default=""),
        category: str | None = Query(default=None),
        paired: bool = Query(default=False),
        limit: int = Query(default=20, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        log_missing: bool = Query(default=False),
    ) -> dict[str, Any]:
        cat_clean = category.strip() if category and category.strip() else None
        q_clean = q.strip()

        pairs = state.store.list_pairs(limit=10000)
        clip_pair_role: dict[str, tuple[str, str, str]] = {}
        for pr in pairs:
            clip_pair_role.setdefault(pr.attacker_clip_id, (pr.pair_id, "attacker", pr.defender_clip_id))
            clip_pair_role.setdefault(pr.defender_clip_id, (pr.pair_id, "defender", pr.attacker_clip_id))

        if q_clean or paired:
            fetch_limit = min(500, offset + limit)
            res = state.retriever.search(
                query=q_clean,
                category=cat_clean,
                paired=paired,
                limit=fetch_limit,
                log_missing=log_missing,
            )
            cands = res.candidates
            total = len(cands)
            page = cands[offset : offset + limit]
            recs = state.store.get_clips_by_ids([c.clip_id for c in page])
            items: list[dict[str, Any]] = []
            for cand in page:
                rec = recs.get(cand.clip_id)
                if rec is None:
                    continue
                pr_info = clip_pair_role.get(cand.clip_id)
                pair_id = cand.pair_id or (pr_info[0] if pr_info else None)
                role = "attacker" if cand.pair_id else (pr_info[1] if pr_info else "single")
                partner = res.partner_clip_ids.get(cand.clip_id) or (pr_info[2] if pr_info else None)
                item = _clip_record_to_search_item(
                    rec,
                    score=float(cand.score),
                    pair_id=pair_id,
                    role=role,
                    partner_clip_id=partner,
                )
                if cand.title:
                    item["name"] = cand.title
                    item["title"] = cand.title
                items.append(item)
            return {
                "items": items,
                "total": total,
                "query_ms": round(float(res.query_ms), 3),
                "is_placeholder": bool(res.is_placeholder),
            }

        recs_list = state.store.list_clips(category=cat_clean, limit=limit, offset=offset)
        total_count = state.store.count_clips(category=cat_clean)
        items = []
        for rec in recs_list:
            pr_info = clip_pair_role.get(rec.clip_id)
            items.append(
                _clip_record_to_search_item(
                    rec,
                    pair_id=pr_info[0] if pr_info else None,
                    role=pr_info[1] if pr_info else "single",
                    partner_clip_id=pr_info[2] if pr_info else None,
                )
            )
        return {"items": items, "total": total_count, "query_ms": 0.0, "is_placeholder": False}

    @app.get("/api/motions/missing")
    async def list_missing_clips(limit: int = Query(default=200, ge=1, le=1000)) -> list[dict[str, Any]]:
        records = state.store.list_missing_clips(limit=limit)
        return [
            {
                "id": int(r.id),
                "query": r.query,
                "category": r.category,
                "pair_mode": bool(r.pair_mode),
                "count": int(r.count),
                "suggested_prompt": r.suggested_prompt,
                "source_prompt": r.source_prompt,
                "created_at": r.created_at,
                "updated_at": r.updated_at,
            }
            for r in records
        ]

    @app.delete("/api/motions/missing/{record_id}")
    async def delete_missing_clip(record_id: int) -> dict[str, Any]:
        deleted = state.store.delete_missing_clip(record_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Missing clip record {record_id} not found")
        return {"deleted": True, "id": int(record_id)}

    # ---- LLM Planning & Patching ----

    @app.post("/api/projects/{project_id}/llm/plan")
    async def llm_plan(project_id: str, body: LLMPlanRequest) -> dict[str, Any]:
        safe_id = _validate_safe_id(project_id, "project_id")
        async with state.get_lock(safe_id):
            existing = state.get_session(safe_id)
            dur = int(body.duration_frames or existing.project.duration_frames or DEFAULT_DURATION_FRAMES)
            seed = int(body.seed if body.seed is not None else existing.project.seed)
            prev_name = existing.project.name
            prev_rev = int(existing.project.rev)
            model_name = body.model if body.model is not None else state.default_model
            thinking_mode: ThinkingMode = body.thinking if body.thinking is not None else state.thinking

            try:
                plan_res = await state.planner().plan_from_prompt(
                    prompt=body.prompt,
                    duration_frames=dur,
                    seed=seed,
                    model=model_name,
                    thinking=thinking_mode,
                )
            except KeyError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except LLMProviderError as exc:
                raise HTTPException(status_code=502, detail=f"LLM provider error: {exc}") from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            resolved = project_from_shot_dsl(
                plan_res.dsl,
                retriever=state.retriever,
                project_id=safe_id,
                name=plan_res.dsl.title.strip() or prev_name,
                source_prompt=body.prompt,
                seed=seed,
            )
            gen_trace: list[dict[str, Any]] = []
            effective_mode = state.motion_mode if body.motion_mode == "auto" else body.motion_mode
            if effective_mode == "generate":
                gen_router = GenerativeMotionRouter(
                    state.store,
                    state.motion_lib_dir,
                    config=state.generator_config,
                    llm_registry=state.registry,
                )
                resolved, trace_entries = await gen_router.resolve_project_beats(resolved)
                gen_trace = [asdict(t) for t in trace_entries]
                if trace_entries:
                    state.retriever.invalidate_cache()
            resolved = resolved.model_copy(update={"rev": prev_rev + 1})
            session = ProjectSession(resolved, store=state.store, cache=state.clip_cache)
            state.sessions[safe_id] = session
            bundle = session.get_compiled_frame_bundle()
            state.save_project(session.project)

            full_dirty = DirtySet(full=True, props_dirty=True, camera_dirty=True, qa_dirty=True)
            await state.broadcast_state_and_vrf1(
                safe_id,
                session,
                dirty=full_dirty,
                qa_issues=bundle.qa_issues,
                send_full_vrf1=True,
            )

            return {
                "project": session.project.model_dump(mode="json"),
                "rev": int(session.project.rev),
                "qa_issues": [iss.model_dump(mode="json") for iss in bundle.qa_issues],
                "defaults_applied": [d.model_dump(mode="json") for d in session.project.defaults_applied],
                "repairs_used": int(plan_res.repairs_used),
                "fallback_used": bool(plan_res.fallback_used),
                "usage": dict(plan_res.usage),
                "motion_mode": effective_mode,
                "generation_trace": gen_trace,
            }

    @app.post("/api/projects/{project_id}/llm/patch", response_model=None)
    async def llm_patch(project_id: str, body: LLMPatchRequest) -> dict[str, Any] | JSONResponse:
        safe_id = _validate_safe_id(project_id, "project_id")
        async with state.get_lock(safe_id):
            session = state.get_session(safe_id)
            if body.base_rev is not None and int(body.base_rev) != int(session.project.rev):
                return _conflict_response(
                    RevConflictError(int(body.base_rev), int(session.project.rev)),
                    session.project,
                )

            model_name = body.model if body.model is not None else state.default_model
            thinking_mode: ThinkingMode = body.thinking if body.thinking is not None else state.thinking

            try:
                patch_res = await state.planner().patch_from_instruction(
                    session.project,
                    body.instruction,
                    target_ids=body.target_ids,
                    model=model_name,
                    thinking=thinking_mode,
                )
            except KeyError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except LLMProviderError as exc:
                raise HTTPException(status_code=502, detail=f"LLM provider error: {exc}") from exc

            cmd = Command(
                base_rev=body.base_rev,
                ops=patch_res.ops,
                reason=f"llm_patch: {body.instruction[:120]}",
                source="llm",
            )
            try:
                apply_res = session.apply_command(cmd)
            except RevConflictError as exc:
                return _conflict_response(exc, session.project)
            except (ValidationError, KeyError, ValueError, TypeError, IndexError) as exc:
                raise HTTPException(status_code=400, detail=f"Invalid LLM patch op: {exc}") from exc

            merged_skipped = _dedupe_preserve([*patch_res.skipped_locked, *apply_res.skipped_locked])
            if apply_res.diff_summary:
                state.save_project(session.project)
                await state.broadcast_state_and_vrf1(
                    safe_id,
                    session,
                    dirty=apply_res.dirty,
                    patch=patch_res.ops,
                    qa_issues=apply_res.qa_issues,
                    skipped_locked=merged_skipped,
                )
            elif merged_skipped:
                await state.broadcast_state_and_vrf1(
                    safe_id,
                    session,
                    dirty=apply_res.dirty,
                    qa_issues=apply_res.qa_issues,
                    skipped_locked=merged_skipped,
                    include_vrf1=False,
                )

            return {
                "project": session.project.model_dump(mode="json"),
                "rev": int(apply_res.rev),
                "ops": [op.model_dump(mode="json") for op in patch_res.ops],
                "dirty": apply_res.dirty.model_dump(mode="json"),
                "skipped_locked": merged_skipped,
                "qa_issues": [iss.model_dump(mode="json") for iss in apply_res.qa_issues],
                "repairs_used": int(patch_res.repairs_used),
                "fallback_used": bool(patch_res.fallback_used),
                "diff_summary": "; ".join(apply_res.diff_summary),
                "diff_items": list(apply_res.diff_summary),
            }

    # ---- Commands / Undo / Redo / Locks / Validate ----

    @app.post("/api/projects/{project_id}/command", response_model=None)
    async def send_command(project_id: str, command: Command) -> dict[str, Any] | JSONResponse:
        safe_id = _validate_safe_id(project_id, "project_id")
        async with state.get_lock(safe_id):
            session = state.get_session(safe_id)
            try:
                res = session.apply_command(command)
            except RevConflictError as exc:
                return _conflict_response(exc, session.project)
            except (ValidationError, KeyError, ValueError, TypeError, IndexError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            if res.diff_summary:
                state.save_project(session.project)
                await state.broadcast_state_and_vrf1(
                    safe_id,
                    session,
                    dirty=res.dirty,
                    patch=command.ops,
                    qa_issues=res.qa_issues,
                    skipped_locked=res.skipped_locked,
                    cmd_id=command.cmd_id or None,
                )
            elif res.skipped_locked:
                await state.broadcast_state_and_vrf1(
                    safe_id,
                    session,
                    dirty=res.dirty,
                    qa_issues=res.qa_issues,
                    skipped_locked=res.skipped_locked,
                    cmd_id=command.cmd_id or None,
                    include_vrf1=False,
                )
            return _command_response_dict(session, res)

    @app.post("/api/projects/{project_id}/undo")
    async def undo_command(project_id: str) -> dict[str, Any]:
        safe_id = _validate_safe_id(project_id, "project_id")
        async with state.get_lock(safe_id):
            session = state.get_session(safe_id)
            res = session.undo()
            if res.diff_summary:
                state.save_project(session.project)
                await state.broadcast_state_and_vrf1(
                    safe_id,
                    session,
                    dirty=res.dirty,
                    qa_issues=res.qa_issues,
                )
            return _command_response_dict(session, res)

    @app.post("/api/projects/{project_id}/redo")
    async def redo_command(project_id: str) -> dict[str, Any]:
        safe_id = _validate_safe_id(project_id, "project_id")
        async with state.get_lock(safe_id):
            session = state.get_session(safe_id)
            res = session.redo()
            if res.diff_summary:
                state.save_project(session.project)
                await state.broadcast_state_and_vrf1(
                    safe_id,
                    session,
                    dirty=res.dirty,
                    qa_issues=res.qa_issues,
                )
            return _command_response_dict(session, res)

    @app.post("/api/projects/{project_id}/locks", response_model=None)
    async def set_locks(project_id: str, body: SetLockRequest) -> dict[str, Any] | JSONResponse:
        safe_id = _validate_safe_id(project_id, "project_id")
        async with state.get_lock(safe_id):
            session = state.get_session(safe_id)
            if body.base_rev is not None and int(body.base_rev) != int(session.project.rev):
                return _conflict_response(
                    RevConflictError(int(body.base_rev), int(session.project.rev)),
                    session.project,
                )
            res = session.set_lock(
                body.paths,
                body.locked,
                locked_by=body.locked_by,
                reason=body.reason,
            )
            if res.diff_summary:
                state.save_project(session.project)
                await state.broadcast_state_and_vrf1(
                    safe_id,
                    session,
                    dirty=res.dirty,
                    qa_issues=res.qa_issues,
                    include_vrf1=False,
                )
            return _command_response_dict(session, res)

    @app.post("/api/projects/{project_id}/validate")
    async def validate_project(
        project_id: str,
        body: ValidateRequest | None = None,
    ) -> dict[str, Any]:
        safe_id = _validate_safe_id(project_id, "project_id")
        async with state.get_lock(safe_id):
            session = state.get_session(safe_id)
            try:
                fr = _parse_frame_range_arg(
                    body.frames if body is not None else None,
                    int(session.project.duration_frames),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            issues = session.validate(fr)
            return {
                "project_id": safe_id,
                "rev": int(session.project.rev),
                "frame_range": fr.model_dump(mode="json") if fr is not None else None,
                "qa_issues": [iss.model_dump(mode="json") for iss in issues],
                "summary": summarize_qa_issues(issues),
            }

    # ---- Exports ----

    @app.get("/api/projects/{project_id}/export-meta")
    async def get_export_meta(
        project_id: str,
        width: int = Query(default=1280, gt=0, le=7680),
        height: int = Query(default=720, gt=0, le=4320),
    ) -> dict[str, Any]:
        safe_id = _validate_safe_id(project_id, "project_id")
        async with state.get_lock(safe_id):
            session = state.get_session(safe_id)
            bundle = session.get_compiled_frame_bundle()
            cam_json = build_camera_json(
                bundle.camera, bundle.shot_idx, session.project, width=width, height=height
            )
            pose_json = build_pose_2d_json(
                bundle.world_joint_pos,
                bundle.actor_ids,
                bundle.camera,
                width=width,
                height=height,
                fps=int(session.project.fps),
            )
            otio_json = build_cuts_otio(session.project)
            return {
                "camera_json": cam_json,
                "pose_2d_json": pose_json,
                "cuts_otio": otio_json,
            }

    @app.post("/api/projects/{project_id}/export-request")
    async def request_export(
        project_id: str,
        request: Request,
        body: ExportRequestBody | None = None,
    ) -> dict[str, Any]:
        safe_id = _validate_safe_id(project_id, "project_id")
        req = body or ExportRequestBody()
        job_id = (
            _validate_safe_id(req.job_id, "job_id")
            if req.job_id is not None
            else f"job_{uuid.uuid4().hex[:12]}"
        )
        passes = list(req.passes) if req.passes else list(_DEFAULT_EXPORT_PASSES)
        requested_at = _utc_now()
        base = str(request.base_url).rstrip("/")
        browser_url = f"{base}/?project={safe_id}"

        async with state.get_lock(safe_id):
            session = state.get_session(safe_id)
            connected = len(state.ws_rooms.get(safe_id, ()))
            if connected == 0:
                job_info = {
                    "job_id": job_id,
                    "project_id": safe_id,
                    "status": "no_browser_connected",
                    "connected_clients": 0,
                    "browser_url": browser_url,
                    "passes": passes,
                    "width": int(req.width),
                    "height": int(req.height),
                    "output_dir": req.output_dir,
                    "requested_at": requested_at,
                    "files": [],
                    "message": (
                        "No browser viewport is currently connected to this project. "
                        f"Open {browser_url} in the host browser to render and upload WebCodecs passes."
                    ),
                }
                state.export_jobs[job_id] = job_info
                return dict(job_info)

            ws_msg = {
                "event": "export_request",
                "rev": int(session.project.rev),
                "job_id": job_id,
                "project_id": safe_id,
                "passes": passes,
                "width": int(req.width),
                "height": int(req.height),
                "output_dir": req.output_dir,
                "requested_at": requested_at,
            }
            sent = await state.broadcast_json(safe_id, ws_msg)
            status_val = "dispatched" if sent > 0 else "no_browser_connected"
            job_info = {
                "job_id": job_id,
                "project_id": safe_id,
                "status": status_val,
                "connected_clients": sent,
                "browser_url": browser_url,
                "upload_url": f"/api/exports/{job_id}/upload",
                "passes": passes,
                "width": int(req.width),
                "height": int(req.height),
                "output_dir": req.output_dir,
                "requested_at": requested_at,
                "files": [],
            }
            if sent == 0:
                job_info["message"] = (
                    "No browser viewport is currently connected to this project. "
                    f"Open {browser_url} in the host browser to render and upload WebCodecs passes."
                )
            state.export_jobs[job_id] = job_info
            return dict(job_info)

    @app.get("/api/exports/{job_id}")
    async def get_export_job(job_id: str) -> dict[str, Any]:
        safe_job = _validate_safe_id(job_id, "job_id")
        exports_root = state.exports_dir.resolve()
        job_dir = (exports_root / safe_job).resolve()
        if not job_dir.is_relative_to(exports_root):
            raise HTTPException(status_code=400, detail="Unsafe job_id path")

        meta = state.export_jobs.get(safe_job)
        disk_files: list[dict[str, Any]] = []
        if job_dir.is_dir():
            for entry in sorted(job_dir.iterdir()):
                if entry.is_file() and not entry.is_symlink() and not entry.name.startswith("."):
                    disk_files.append(
                        {
                            "filename": entry.name,
                            "bytes": int(entry.stat().st_size),
                            "path": f"exports/{safe_job}/{entry.name}",
                        }
                    )

        if meta is None and not job_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Export job {safe_job!r} not found")

        status_val = meta["status"] if meta else "uploaded"
        if disk_files and status_val in ("dispatched", "no_browser_connected"):
            status_val = "uploaded"

        return {
            "job_id": safe_job,
            "status": status_val,
            "project_id": meta.get("project_id") if meta else None,
            "passes": list(meta.get("passes", [])) if meta else [],
            "requested_at": meta.get("requested_at") if meta else None,
            "browser_url": meta.get("browser_url") if meta else None,
            "files": disk_files,
            "export_dir": f"exports/{safe_job}",
        }

    @app.post("/api/exports/{job_id}/upload")
    async def upload_export_artifact(
        job_id: str,
        file: Annotated[UploadFile, File()],
        filename: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        safe_job = _validate_safe_id(job_id, "job_id")

        # Validate both explicit form filename and multipart header filename against traversal.
        if file.filename is not None and file.filename != "":
            _validate_upload_filename(file.filename)
        chosen_name = filename if filename is not None else file.filename
        safe_name = _validate_upload_filename(chosen_name)

        exports_root = state.exports_dir.resolve()
        job_dir = (exports_root / safe_job).resolve()
        if not job_dir.is_relative_to(exports_root):
            raise HTTPException(status_code=400, detail="Unsafe export job directory")
        job_dir.mkdir(parents=True, exist_ok=True)

        target = (job_dir / safe_name).resolve()
        if not target.is_relative_to(job_dir) or target.parent != job_dir:
            raise HTTPException(status_code=400, detail="Export target escapes job directory")
        if target.is_symlink():
            raise HTTPException(status_code=400, detail="Refusing to overwrite symlink")

        tmp_path = job_dir / f".{safe_name}.{uuid.uuid4().hex[:8]}.tmp"
        bytes_written = 0
        try:
            with tmp_path.open("wb") as out_fh:
                while True:
                    chunk = await file.read(_UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    out_fh.write(chunk)
                    bytes_written += len(chunk)
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        finally:
            await file.close()

        rel_path = f"exports/{safe_job}/{safe_name}"
        job_entry = state.export_jobs.setdefault(
            safe_job,
            {
                "job_id": safe_job,
                "project_id": None,
                "status": "uploaded",
                "passes": [],
                "files": [],
                "requested_at": _utc_now(),
            },
        )
        job_entry["status"] = "uploaded"
        existing_files: list[dict[str, Any]] = [
            f for f in job_entry.get("files", []) if f.get("filename") != safe_name
        ]
        existing_files.append({"filename": safe_name, "bytes": bytes_written, "path": rel_path})
        job_entry["files"] = existing_files

        return {
            "job_id": safe_job,
            "filename": safe_name,
            "bytes_written": int(bytes_written),
            "path": rel_path,
        }

    # ---- Settings (strictly redacted — NEVER leaks auth_token / llm_auth_token) ----

    @app.get("/api/settings")
    async def get_settings() -> dict[str, Any]:
        return state.public_settings()

    @app.put("/api/settings")
    async def update_settings(body: UpdateSettingsRequest) -> dict[str, Any]:
        fields_set = body.model_fields_set
        if "default_model" in fields_set:
            if body.default_model is None:
                state.default_model = state.registry.default_model_name
            else:
                model_clean = body.default_model.strip()
                if len(state.registry) > 0 and model_clean not in state.registry:
                    raise HTTPException(
                        status_code=400, detail=f"Unknown LLM model: {body.default_model!r}"
                    )
                state.default_model = model_clean or state.registry.default_model_name

        if body.thinking is not None:
            state.thinking = body.thinking

        if body.default_export is not None:
            upd = body.default_export
            if upd.width is not None:
                state.default_export["width"] = int(upd.width)
            if upd.height is not None:
                state.default_export["height"] = int(upd.height)
            if upd.bitrate_mbps is not None:
                state.default_export["bitrate_mbps"] = float(upd.bitrate_mbps)
            if upd.passes is not None:
                state.default_export["passes"] = [str(p) for p in upd.passes]

        return state.public_settings()

    # ---- WebSocket Session ----

    @app.websocket("/ws/session/{project_id}")
    async def ws_session(websocket: WebSocket, project_id: str) -> None:
        if not _SAFE_ID_RE.fullmatch(project_id) or project_id in (".", ".."):
            await websocket.close(code=1008, reason="Invalid project_id")
            return

        await websocket.accept()
        try:
            async with state.get_lock(project_id):
                session = state.get_session(project_id)
                bundle = session.get_compiled_frame_bundle()
                room = state.ws_rooms.setdefault(project_id, set())
                room.add(websocket)
                initial_sync = {
                    "event": "state_sync",
                    "rev": int(session.project.rev),
                    "project": session.project.model_dump(mode="json"),
                    "qa_issues": [iss.model_dump(mode="json") for iss in bundle.qa_issues],
                    "skipped_locked": [],
                }
                initial_vrf1 = encode_vrf1(bundle, session.project.rev)
            await websocket.send_text(json.dumps(initial_sync, ensure_ascii=False))
            await websocket.send_bytes(initial_vrf1)
        except HTTPException as exc:
            await websocket.send_text(
                json.dumps(
                    {
                        "event": "error",
                        "code": "not_found" if exc.status_code == 404 else f"http_{exc.status_code}",
                        "message": str(exc.detail),
                    },
                    ensure_ascii=False,
                )
            )
            await websocket.close(code=4404 if exc.status_code == 404 else 1008)
            return

        async def _send_error(
            code: str,
            message: str,
            *,
            cmd_id: str | None = None,
            project: ProjectState | None = None,
            expected_rev: int | None = None,
            actual_rev: int | None = None,
        ) -> None:
            err_msg: dict[str, Any] = {
                "event": "error",
                "code": code,
                "message": message,
            }
            if cmd_id:
                err_msg["cmd_id"] = cmd_id
            if actual_rev is not None:
                err_msg["rev"] = int(actual_rev)
                err_msg["current_rev"] = int(actual_rev)
                err_msg["actual_rev"] = int(actual_rev)
            if expected_rev is not None:
                err_msg["expected_rev"] = int(expected_rev)
            if project is not None:
                err_msg["project"] = project.model_dump(mode="json")
            await websocket.send_text(json.dumps(err_msg, ensure_ascii=False))

        try:
            while True:
                raw_text = await websocket.receive_text()
                try:
                    msg = json.loads(raw_text)
                except ValueError as exc:
                    await _send_error("invalid_json", f"Invalid JSON message: {exc}")
                    continue

                if not isinstance(msg, dict):
                    await _send_error("invalid_message", "WS message must be a JSON object")
                    continue

                op = str(msg.get("op", "")).strip()
                cmd_id = str(msg["cmd_id"]) if msg.get("cmd_id") is not None else None
                base_rev_raw = msg.get("base_rev")
                base_rev = int(base_rev_raw) if isinstance(base_rev_raw, int) and not isinstance(base_rev_raw, bool) else None
                coalesce_key = msg.get("coalesce_key")
                payload_raw = msg.get("payload")
                payload = payload_raw if isinstance(payload_raw, dict) else {}
                reason = str(payload.get("reason") or msg.get("reason") or "")

                if op == "ping":
                    cur_rev = state.sessions[project_id].project.rev if project_id in state.sessions else 0
                    await websocket.send_text(
                        json.dumps({"event": "pong", "cmd_id": cmd_id, "rev": int(cur_rev)})
                    )
                    continue

                async with state.get_lock(project_id):
                    try:
                        session = state.get_session(project_id)
                    except HTTPException as exc:
                        await _send_error("not_found", str(exc.detail), cmd_id=cmd_id)
                        continue

                    if op == "apply_patch":
                        raw_ops = payload.get("ops", msg.get("ops"))
                        if not isinstance(raw_ops, list):
                            await _send_error("invalid_payload", "apply_patch requires 'ops' list", cmd_id=cmd_id)
                            continue
                        try:
                            parsed_ops = [PatchOp.model_validate(item) for item in raw_ops]
                            cmd = Command(
                                cmd_id=cmd_id or "",
                                base_rev=base_rev,
                                ops=parsed_ops,
                                reason=reason,
                                source="ui",
                                coalesce_key=str(coalesce_key) if coalesce_key else None,
                            )
                            res = session.apply_command(cmd)
                        except RevConflictError as exc:
                            await _send_error(
                                "rev_conflict",
                                str(exc),
                                cmd_id=cmd_id,
                                project=session.project,
                                expected_rev=exc.expected_rev,
                                actual_rev=exc.actual_rev,
                            )
                            continue
                        except (ValidationError, KeyError, ValueError, TypeError, IndexError) as exc:
                            await _send_error("invalid_patch", str(exc), cmd_id=cmd_id)
                            continue

                        if res.diff_summary:
                            state.save_project(session.project)
                            await state.broadcast_state_and_vrf1(
                                project_id,
                                session,
                                dirty=res.dirty,
                                patch=parsed_ops,
                                qa_issues=res.qa_issues,
                                skipped_locked=res.skipped_locked,
                                cmd_id=cmd_id,
                            )
                        else:
                            await state.broadcast_state_and_vrf1(
                                project_id,
                                session,
                                dirty=res.dirty,
                                qa_issues=res.qa_issues,
                                skipped_locked=res.skipped_locked,
                                cmd_id=cmd_id,
                                include_vrf1=False,
                            )

                    elif op == "set_lock":
                        if base_rev is not None and base_rev != int(session.project.rev):
                            await _send_error(
                                "rev_conflict",
                                f"Revision conflict: expected base_rev={base_rev}, actual rev={session.project.rev}",
                                cmd_id=cmd_id,
                                project=session.project,
                                expected_rev=base_rev,
                                actual_rev=int(session.project.rev),
                            )
                            continue
                        paths = payload.get("paths", msg.get("paths"))
                        locked_flag = payload.get("locked", msg.get("locked"))
                        if not isinstance(paths, list) or not isinstance(locked_flag, bool):
                            await _send_error(
                                "invalid_payload",
                                "set_lock requires 'paths' list and boolean 'locked'",
                                cmd_id=cmd_id,
                            )
                            continue
                        locked_by = str(payload.get("locked_by", "user"))
                        if locked_by not in ("user", "mcp", "system"):
                            locked_by = "user"
                        res = session.set_lock(
                            [str(p) for p in paths],
                            locked_flag,
                            locked_by=locked_by,  # type: ignore[arg-type]
                            reason=reason,
                        )
                        if res.diff_summary:
                            state.save_project(session.project)
                        await state.broadcast_state_and_vrf1(
                            project_id,
                            session,
                            dirty=res.dirty,
                            qa_issues=res.qa_issues,
                            cmd_id=cmd_id,
                            include_vrf1=False,
                        )

                    elif op == "undo":
                        if base_rev is not None and base_rev != int(session.project.rev):
                            await _send_error(
                                "rev_conflict",
                                f"Revision conflict: expected base_rev={base_rev}, actual rev={session.project.rev}",
                                cmd_id=cmd_id,
                                project=session.project,
                                expected_rev=base_rev,
                                actual_rev=int(session.project.rev),
                            )
                            continue
                        res = session.undo()
                        if res.diff_summary:
                            state.save_project(session.project)
                            await state.broadcast_state_and_vrf1(
                                project_id,
                                session,
                                dirty=res.dirty,
                                qa_issues=res.qa_issues,
                                cmd_id=cmd_id,
                            )
                        else:
                            await state.broadcast_state_and_vrf1(
                                project_id,
                                session,
                                dirty=res.dirty,
                                qa_issues=res.qa_issues,
                                cmd_id=cmd_id,
                                include_vrf1=False,
                            )

                    elif op == "redo":
                        if base_rev is not None and base_rev != int(session.project.rev):
                            await _send_error(
                                "rev_conflict",
                                f"Revision conflict: expected base_rev={base_rev}, actual rev={session.project.rev}",
                                cmd_id=cmd_id,
                                project=session.project,
                                expected_rev=base_rev,
                                actual_rev=int(session.project.rev),
                            )
                            continue
                        res = session.redo()
                        if res.diff_summary:
                            state.save_project(session.project)
                            await state.broadcast_state_and_vrf1(
                                project_id,
                                session,
                                dirty=res.dirty,
                                qa_issues=res.qa_issues,
                                cmd_id=cmd_id,
                            )
                        else:
                            await state.broadcast_state_and_vrf1(
                                project_id,
                                session,
                                dirty=res.dirty,
                                qa_issues=res.qa_issues,
                                cmd_id=cmd_id,
                                include_vrf1=False,
                            )

                    elif op == "validate":
                        try:
                            fr = _parse_frame_range_arg(
                                payload.get("frames", msg.get("frames")),
                                int(session.project.duration_frames),
                            )
                        except (KeyError, TypeError, ValueError) as exc:
                            await _send_error("invalid_payload", str(exc), cmd_id=cmd_id)
                            continue
                        issues = session.validate(fr)
                        await websocket.send_text(
                            json.dumps(
                                {
                                    "event": "qa_report",
                                    "rev": int(session.project.rev),
                                    "qa_issues": [iss.model_dump(mode="json") for iss in issues],
                                    "cmd_id": cmd_id,
                                },
                                ensure_ascii=False,
                            )
                        )

                    elif op == "llm_plan":
                        prompt_text = str(payload.get("prompt") or msg.get("prompt") or "").strip()
                        if not prompt_text:
                            await _send_error("invalid_payload", "llm_plan requires 'prompt'", cmd_id=cmd_id)
                            continue
                        dur = int(payload.get("duration_frames") or session.project.duration_frames)
                        seed = int(payload["seed"]) if "seed" in payload and payload["seed"] is not None else int(session.project.seed)
                        model_name = payload.get("model") if payload.get("model") is not None else state.default_model
                        thinking_mode: ThinkingMode = payload.get("thinking") or state.thinking
                        try:
                            plan_res = await state.planner().plan_from_prompt(
                                prompt=prompt_text,
                                duration_frames=dur,
                                seed=seed,
                                model=model_name,
                                thinking=thinking_mode,
                            )
                        except (KeyError, ValueError, LLMProviderError) as exc:
                            await _send_error("llm_error", str(exc), cmd_id=cmd_id)
                            continue
                        resolved = project_from_shot_dsl(
                            plan_res.dsl,
                            retriever=state.retriever,
                            project_id=project_id,
                            name=plan_res.dsl.title.strip() or session.project.name,
                            source_prompt=prompt_text,
                            seed=seed,
                        )
                        resolved = resolved.model_copy(update={"rev": int(session.project.rev) + 1})
                        new_session = ProjectSession(resolved, store=state.store, cache=state.clip_cache)
                        state.sessions[project_id] = new_session
                        bundle = new_session.get_compiled_frame_bundle()
                        state.save_project(new_session.project)
                        await state.broadcast_state_and_vrf1(
                            project_id,
                            new_session,
                            dirty=DirtySet(full=True, props_dirty=True, camera_dirty=True, qa_dirty=True),
                            qa_issues=bundle.qa_issues,
                            cmd_id=cmd_id,
                            send_full_vrf1=True,
                        )

                    elif op == "llm_patch":
                        if base_rev is not None and base_rev != int(session.project.rev):
                            await _send_error(
                                "rev_conflict",
                                f"Revision conflict: expected base_rev={base_rev}, actual rev={session.project.rev}",
                                cmd_id=cmd_id,
                                project=session.project,
                                expected_rev=base_rev,
                                actual_rev=int(session.project.rev),
                            )
                            continue
                        instruction = str(payload.get("instruction") or msg.get("instruction") or "").strip()
                        if not instruction:
                            await _send_error("invalid_payload", "llm_patch requires 'instruction'", cmd_id=cmd_id)
                            continue
                        target_ids = payload.get("target_ids")
                        model_name = payload.get("model") if payload.get("model") is not None else state.default_model
                        thinking_mode = payload.get("thinking") or state.thinking
                        try:
                            patch_res = await state.planner().patch_from_instruction(
                                session.project,
                                instruction,
                                target_ids=target_ids,
                                model=model_name,
                                thinking=thinking_mode,
                            )
                            apply_res = session.apply_command(
                                Command(
                                    cmd_id=cmd_id or "",
                                    base_rev=base_rev,
                                    ops=patch_res.ops,
                                    reason=f"llm_patch: {instruction[:120]}",
                                    source="llm",
                                )
                            )
                        except RevConflictError as exc:
                            await _send_error(
                                "rev_conflict",
                                str(exc),
                                cmd_id=cmd_id,
                                project=session.project,
                                expected_rev=exc.expected_rev,
                                actual_rev=exc.actual_rev,
                            )
                            continue
                        except (KeyError, ValueError, TypeError, ValidationError, LLMProviderError) as exc:
                            await _send_error("llm_error", str(exc), cmd_id=cmd_id)
                            continue
                        merged_skipped = _dedupe_preserve(
                            [*patch_res.skipped_locked, *apply_res.skipped_locked]
                        )
                        if apply_res.diff_summary:
                            state.save_project(session.project)
                        await state.broadcast_state_and_vrf1(
                            project_id,
                            session,
                            dirty=apply_res.dirty,
                            patch=patch_res.ops,
                            qa_issues=apply_res.qa_issues,
                            skipped_locked=merged_skipped,
                            cmd_id=cmd_id,
                            include_vrf1=bool(apply_res.diff_summary),
                        )

                    else:
                        await _send_error("unknown_op", f"Unsupported WS op: {op!r}", cmd_id=cmd_id)
        except WebSocketDisconnect:
            pass
        finally:
            room = state.ws_rooms.get(project_id)
            if room is not None:
                room.discard(websocket)
                if not room:
                    state.ws_rooms.pop(project_id, None)

    # ---- Optional built frontend static files ----

    frontend_dist = state.workspace_root / "frontend" / "dist"
    if frontend_dist.is_dir() and (frontend_dist / "index.html").is_file():
        dist_root = frontend_dist.resolve()

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_frontend(full_path: str) -> FileResponse:
            if full_path.startswith(("api/", "ws/")) or full_path in ("api", "ws"):
                raise HTTPException(status_code=404, detail="Not found")
            if full_path and ".." not in full_path.split("/") and "\\" not in full_path:
                cand = (dist_root / full_path).resolve()
                if cand.is_relative_to(dist_root) and cand.is_file():
                    return FileResponse(cand)
            return FileResponse(dist_root / "index.html")

    return app
