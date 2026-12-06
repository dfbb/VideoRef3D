"""JSON-RPC 2.0 stdio MCP server exposing exactly 6 transactional VideoRef3D tools.

Two execution modes (spec §12):
1. Default thin HTTP proxy mode (``server_url="http://127.0.0.1:8765"``) sharing the live
   ``ProjectSession``, Undo/Redo stack, optimistic ``rev`` lock, and WS broadcast with
   connected host browsers. Accepts injectable ``httpx.AsyncBaseTransport`` or client for
   zero-socket testing against FastAPI ASGI.
2. Offline direct-file mode (``offline_path=<project.vref.json>``) editing a local project
   file directly via ``ProjectSession`` while honoring ``Locks`` and ``rev``.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Self, TextIO

import httpx
from pydantic import ValidationError

from videoref3d.api.app import _clip_record_to_search_item, _parse_frame_range_arg, summarize_qa_issues
from videoref3d.engine.session import ProjectSession, RevConflictError
from videoref3d.motions.retriever import HybridRetriever
from videoref3d.motions.store import MotionStore
from videoref3d.schema.models import Command, PatchOp, ProjectState

MCP_PROTOCOL_VERSION: str = "2024-11-05"
SERVER_NAME: str = "videoref3d"
SERVER_VERSION: str = "0.1.0"

TOOL_NAMES: tuple[str, ...] = (
    "get_state",
    "apply_patch",
    "search_clips",
    "validate",
    "set_lock",
    "trigger_export",
)

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "get_state",
        "description": (
            "Read current project state: stable IDs, rev, actors, props, beats, shots, "
            "active locks, or QA summary/issues."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "scope": {
                    "type": "string",
                    "enum": ["summary", "full", "qa"],
                    "default": "summary",
                    "description": "Level of detail to return.",
                },
                "project_id": {
                    "type": "string",
                    "description": "Target project ID (optional when default --project is set).",
                },
                "ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional entity IDs (actor/prop/beat/shot/override) to filter.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "apply_patch",
        "description": (
            "Atomically apply PatchOp mutations to actors, props (incl. prop_events), beats, "
            "shots, or manual_pose_overrides. Respects Locks and base_rev optimistic locking; "
            "returns compact spatial diff, affected dirty tracks, skipped_locked, new rev, and QA summary."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["ops"],
            "properties": {
                "ops": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["op", "path"],
                        "properties": {
                            "op": {"type": "string", "enum": ["add", "replace", "remove", "set"]},
                            "path": {"type": "string"},
                            "value": {},
                        },
                    },
                    "description": "Ordered list of dot-path PatchOp edits.",
                },
                "base_rev": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional expected project revision for optimistic locking.",
                },
                "reason": {
                    "type": "string",
                    "default": "",
                    "description": "Human-readable reason recorded on the Undo/Redo stack.",
                },
                "project_id": {
                    "type": "string",
                    "description": "Target project ID (optional in single-project or offline mode).",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "search_clips",
        "description": "Search the local canonical vref22 motion library (including paired combat clips).",
        "inputSchema": {
            "type": "object",
            "required": ["query"],
            "properties": {
                "query": {"type": "string", "description": "Bilingual (EN/ZH) motion search query."},
                "category": {"type": "string", "description": "Optional canonical ActionCategory filter."},
                "paired": {
                    "type": "boolean",
                    "default": False,
                    "description": "Whether to prioritize two-actor paired clip encounters.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "default": 10,
                    "description": "Maximum number of results to return.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "validate",
        "description": "Run read-only deterministic kinematic and camera QA validation over all or a frame slice.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "frames": {
                    "description": "Optional half-open frame range as {start, end} or [start, end].",
                    "oneOf": [
                        {
                            "type": "object",
                            "required": ["start", "end"],
                            "properties": {
                                "start": {"type": "integer", "minimum": 0},
                                "end": {"type": "integer", "minimum": 1},
                            },
                        },
                        {
                            "type": "array",
                            "items": {"type": "integer", "minimum": 0},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                    ],
                },
                "project_id": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "set_lock",
        "description": "Lock or unlock canonical dot-delimited project paths against LLM/auto modifications.",
        "inputSchema": {
            "type": "object",
            "required": ["paths", "locked"],
            "properties": {
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Dot-delimited lock paths (e.g. 'beat.b1', 'stage.prop.crate_1').",
                },
                "locked": {"type": "boolean", "description": "True to add locks, False to remove locks."},
                "reason": {"type": "string", "default": ""},
                "project_id": {"type": "string"},
                "base_rev": {"type": "integer", "minimum": 0},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "trigger_export",
        "description": (
            "Dispatch a multi-pass WebCodecs export request via 'videoref3d serve' to a connected host "
            "browser viewport. Returns 'no_browser_connected' with browser URL when no viewport is open, "
            "or 'offline_mode' when running with --offline."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["passes"],
            "properties": {
                "passes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Requested export passes (e.g. color_clay, depth, normal, id_mask, pose_2d, camera_json, cuts_otio).",
                },
                "output_dir": {"type": "string", "description": "Optional logical output subdirectory hint."},
                "project_id": {"type": "string"},
                "width": {"type": "integer", "minimum": 64, "maximum": 7680, "default": 1280},
                "height": {"type": "integer", "minimum": 64, "maximum": 4320, "default": 720},
            },
            "additionalProperties": False,
        },
    },
]


def _round_vec(vals: Any, digits: int = 3) -> list[float]:
    return [round(float(v), digits) for v in vals]


def _summarize_issue_dicts(issues: list[dict[str, Any]]) -> dict[str, Any]:
    errors = 0
    warnings = 0
    info = 0
    by_code: dict[str, int] = {}
    for iss in issues:
        sev = str(iss.get("severity", "info"))
        if sev == "error":
            errors += 1
        elif sev == "warning":
            warnings += 1
        else:
            info += 1
        code = str(iss.get("code", "unknown"))
        by_code[code] = by_code.get(code, 0) + 1
    return {
        "total": len(issues),
        "errors": errors,
        "warnings": warnings,
        "info": info,
        "by_code": by_code,
    }


def build_state_summary(
    project: dict[str, Any],
    qa_issues: list[dict[str, Any]] | None = None,
    ids: list[str] | None = None,
) -> dict[str, Any]:
    """Build a compact context-friendly summary of a ``ProjectState`` dict."""
    id_filter = {str(x) for x in ids} if ids else None

    def _keep(item_id: str) -> bool:
        return id_filter is None or item_id in id_filter

    actors = []
    for a in project.get("cast", []):
        aid = str(a.get("id", ""))
        if not _keep(aid):
            continue
        sp = a.get("spawn") or {}
        actors.append(
            {
                "id": aid,
                "name": a.get("name", aid),
                "color": a.get("color"),
                "mannequin_id": a.get("mannequin_id"),
                "height_m": round(float(a.get("height_m", 1.76)), 3),
                "spawn_position": _round_vec(sp.get("position", [0.0, 0.0, 0.0])),
                "yaw_deg": round(float(sp.get("yaw_deg", 0.0)), 2),
            }
        )

    props = []
    for p in (project.get("stage") or {}).get("props", []):
        pid = str(p.get("id", ""))
        if not _keep(pid):
            continue
        props.append(
            {
                "id": pid,
                "label": p.get("label", pid),
                "kind": p.get("kind", "box"),
                "mode": p.get("mode", "static"),
                "size": _round_vec(p.get("size", [1.0, 1.0, 1.0])),
                "position": _round_vec(p.get("position", [0.0, 0.0, 0.0])),
                "yaw_deg": round(float(p.get("yaw_deg", 0.0)), 2),
                "walkable_top": bool(p.get("walkable_top", False)),
                "event_count": len(p.get("prop_events") or []),
            }
        )

    beats = []
    for b in project.get("beats", []):
        bid = str(b.get("id", ""))
        if not _keep(bid):
            continue
        fr = b.get("frames") or {}
        res = b.get("resolution") or {}
        contact = b.get("contact")
        beats.append(
            {
                "id": bid,
                "mode": b.get("mode", "single"),
                "frames": [int(fr.get("start", 0)), int(fr.get("end", 0))],
                "actor_id": b.get("actor_id"),
                "attacker": b.get("attacker"),
                "defender": b.get("defender"),
                "category": b.get("category"),
                "query": b.get("query", ""),
                "clip_id": res.get("clip_id"),
                "pair_id": res.get("pair_id"),
                "status": res.get("status", "unresolved"),
                "hit_frame": int(contact["hit_frame"]) if isinstance(contact, dict) and "hit_frame" in contact else None,
            }
        )

    shots = []
    for s in project.get("shots", []):
        sid = str(s.get("id", ""))
        if not _keep(sid):
            continue
        fr = s.get("frames") or {}
        shots.append(
            {
                "id": sid,
                "frames": [int(fr.get("start", 0)), int(fr.get("end", 0))],
                "preset": s.get("preset"),
                "lens_mm": round(float(s.get("lens_mm", 35.0)), 1),
                "distance_m": round(float(s.get("distance_m", 4.2)), 2),
                "azimuth_deg": round(float(s.get("azimuth_deg", 0.0)), 1),
                "subject_ids": list(s.get("subject_ids") or []),
                "use_curve": bool(s.get("use_curve", False)),
            }
        )

    overrides = []
    for ov in project.get("manual_pose_overrides", []):
        oid = str(ov.get("id", ""))
        if not _keep(oid):
            continue
        overrides.append(
            {
                "id": oid,
                "actor_id": ov.get("actor_id"),
                "frame": int(ov.get("frame", 0)),
                "joint": ov.get("joint"),
                "mode": ov.get("mode", "additive"),
            }
        )

    locks = [
        {
            "path": lk.get("path"),
            "locked_by": lk.get("locked_by", "user"),
            "reason": lk.get("reason", ""),
        }
        for lk in project.get("locks", [])
    ]

    out: dict[str, Any] = {
        "id": project.get("id"),
        "name": project.get("name"),
        "rev": int(project.get("rev", 0)),
        "fps": int(project.get("fps", 24)),
        "duration_frames": int(project.get("duration_frames", 240)),
        "seed": int(project.get("seed", 42)),
        "source_prompt": project.get("source_prompt", ""),
        "actors": actors,
        "props": props,
        "beats": beats,
        "shots": shots,
        "manual_pose_overrides": overrides,
        "locks": locks,
    }
    if qa_issues is not None:
        out["qa_summary"] = _summarize_issue_dicts(qa_issues)
    return out


def build_spatial_diff(before: dict[str, Any] | None, after: dict[str, Any] | None) -> dict[str, Any]:
    """Compute a compact spatial & structural diff between two ``ProjectState`` dicts."""
    if not before or not after:
        return {}

    diff: dict[str, Any] = {}

    b_props = {str(p["id"]): p for p in (before.get("stage") or {}).get("props", []) if "id" in p}
    a_props = {str(p["id"]): p for p in (after.get("stage") or {}).get("props", []) if "id" in p}
    props_changed: dict[str, Any] = {}
    for pid in sorted(set(b_props) | set(a_props)):
        if pid not in b_props:
            props_changed[pid] = {"change": "added", "position": _round_vec(a_props[pid].get("position", [0, 0, 0]))}
        elif pid not in a_props:
            props_changed[pid] = {"change": "removed"}
        elif b_props[pid] != a_props[pid]:
            entry: dict[str, Any] = {"change": "updated"}
            bp = b_props[pid].get("position")
            ap = a_props[pid].get("position")
            if bp != ap and bp is not None and ap is not None:
                entry["position"] = {"from": _round_vec(bp), "to": _round_vec(ap)}
                entry["delta_m"] = _round_vec([float(ap[i]) - float(bp[i]) for i in range(3)])
            if b_props[pid].get("yaw_deg") != a_props[pid].get("yaw_deg"):
                entry["yaw_deg"] = {
                    "from": round(float(b_props[pid].get("yaw_deg", 0.0)), 2),
                    "to": round(float(a_props[pid].get("yaw_deg", 0.0)), 2),
                }
            if b_props[pid].get("size") != a_props[pid].get("size"):
                entry["size"] = {
                    "from": _round_vec(b_props[pid].get("size", [0, 0, 0])),
                    "to": _round_vec(a_props[pid].get("size", [0, 0, 0])),
                }
            if b_props[pid].get("prop_events") != a_props[pid].get("prop_events"):
                entry["event_count"] = {
                    "from": len(b_props[pid].get("prop_events") or []),
                    "to": len(a_props[pid].get("prop_events") or []),
                }
            props_changed[pid] = entry
    if props_changed:
        diff["props"] = props_changed

    b_cast = {str(a["id"]): a for a in before.get("cast", []) if "id" in a}
    a_cast = {str(a["id"]): a for a in after.get("cast", []) if "id" in a}
    actors_changed: dict[str, Any] = {}
    for aid in sorted(set(b_cast) | set(a_cast)):
        if aid not in b_cast:
            actors_changed[aid] = {"change": "added"}
        elif aid not in a_cast:
            actors_changed[aid] = {"change": "removed"}
        elif b_cast[aid] != a_cast[aid]:
            entry = {"change": "updated"}
            bsp = (b_cast[aid].get("spawn") or {}).get("position")
            asp = (a_cast[aid].get("spawn") or {}).get("position")
            if bsp != asp and bsp is not None and asp is not None:
                entry["spawn_position"] = {"from": _round_vec(bsp), "to": _round_vec(asp)}
                entry["delta_m"] = _round_vec([float(asp[i]) - float(bsp[i]) for i in range(3)])
            byaw = (b_cast[aid].get("spawn") or {}).get("yaw_deg")
            ayaw = (a_cast[aid].get("spawn") or {}).get("yaw_deg")
            if byaw != ayaw:
                entry["yaw_deg"] = {"from": round(float(byaw or 0.0), 2), "to": round(float(ayaw or 0.0), 2)}
            actors_changed[aid] = entry
    if actors_changed:
        diff["actors"] = actors_changed

    for key in ("beats", "shots", "manual_pose_overrides"):
        bm = {str(x["id"]): x for x in before.get(key, []) if isinstance(x, dict) and "id" in x}
        am = {str(x["id"]): x for x in after.get(key, []) if isinstance(x, dict) and "id" in x}
        changed_ids = sorted(
            [k for k in set(bm) ^ set(am)]
            + [k for k in set(bm) & set(am) if bm[k] != am[k]]
        )
        if changed_ids:
            diff[key] = changed_ids

    return diff


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": int(code), "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _tool_result(payload: dict[str, Any], *, is_error: bool = False) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
        "structuredContent": payload,
        "isError": bool(is_error),
    }


class VideoRefMCPServer:
    """Minimal 6-tool JSON-RPC 2.0 MCP server in HTTP proxy or ``--offline`` direct-file mode."""

    def __init__(
        self,
        *,
        server_url: str = "http://127.0.0.1:8765",
        default_project_id: str | None = None,
        offline_path: Path | str | None = None,
        lib_dir: Path | str = Path("motion_lib"),
        transport: httpx.AsyncBaseTransport | None = None,
        client: httpx.Client | httpx.AsyncClient | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.default_project_id = default_project_id
        self.offline_path = Path(offline_path) if offline_path is not None else None
        self.lib_dir = Path(lib_dir)
        self._transport = transport
        self._external_client = client
        self._async_client: httpx.AsyncClient | None = None
        self._timeout = float(timeout)

        self._offline_store: MotionStore | None = None
        self._offline_retriever: HybridRetriever | None = None
        self._offline_session: ProjectSession | None = None

        if self.offline_path is not None:
            self._init_offline()

    @property
    def is_offline(self) -> bool:
        return self.offline_path is not None

    def _init_offline(self) -> None:
        assert self.offline_path is not None
        if not self.offline_path.is_file():
            raise FileNotFoundError(f"Offline project file not found: {self.offline_path}")
        db_path = self.lib_dir / "index.sqlite"
        if db_path.is_file():
            self._offline_store = MotionStore(db_path, self.lib_dir / "embeddings.npy")
            self._offline_retriever = HybridRetriever(self._offline_store)
        project = ProjectState.model_validate_json(self.offline_path.read_text(encoding="utf-8"))
        self._offline_session = ProjectSession(project, store=self._offline_store)
        if self.default_project_id is None:
            self.default_project_id = project.id

    def _save_offline(self) -> None:
        assert self.offline_path is not None
        assert self._offline_session is not None
        _atomic_write_json(self.offline_path, self._offline_session.project.model_dump(mode="json"))

    def _get_async_client(self) -> httpx.AsyncClient:
        if isinstance(self._external_client, httpx.AsyncClient):
            return self._external_client
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(
                base_url=self.server_url,
                transport=self._transport,
                timeout=self._timeout,
            )
        return self._async_client

    async def _http_request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> httpx.Response:
        clean_params = {k: v for k, v in (params or {}).items() if v is not None}
        if isinstance(self._external_client, httpx.Client):
            return self._external_client.request(
                method, path, params=clean_params or None, json=json_body
            )
        client = self._get_async_client()
        return await client.request(method, path, params=clean_params or None, json=json_body)

    async def aclose(self) -> None:
        if self._async_client is not None:
            await self._async_client.aclose()
            self._async_client = None
        if self._offline_store is not None:
            self._offline_store.close()
            self._offline_store = None
            self._offline_retriever = None

    def close(self) -> None:
        if self._offline_store is not None:
            self._offline_store.close()
            self._offline_store = None
            self._offline_retriever = None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def _resolve_project_id(self, args: dict[str, Any]) -> str:
        explicit = args.get("project_id")
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()
        if self.default_project_id:
            return self.default_project_id
        if self.is_offline and self._offline_session is not None:
            return self._offline_session.project.id
        resp = await self._http_request("GET", "/api/projects")
        if resp.status_code != 200:
            raise RuntimeError(f"Failed to list projects ({resp.status_code}): {resp.text[:200]}")
        data = resp.json()
        items = data if isinstance(data, list) else data.get("projects", [])
        if not items:
            raise ValueError("No active projects found on server; create a project or specify project_id.")
        return str(items[0]["id"])

    # ---- Tool implementations ----

    async def _tool_get_state(self, args: dict[str, Any]) -> dict[str, Any]:
        scope = str(args.get("scope") or "summary")
        if scope not in ("summary", "full", "qa"):
            return _tool_result({"error": "invalid_scope", "message": f"Unsupported scope: {scope!r}"}, is_error=True)
        raw_ids = args.get("ids")
        ids = [str(x) for x in raw_ids] if isinstance(raw_ids, list) else None

        if self.is_offline:
            assert self._offline_session is not None
            proj_dict = self._offline_session.project.model_dump(mode="json")
            issues = [iss.model_dump(mode="json") for iss in self._offline_session.validate()]
            if scope == "qa":
                return _tool_result(
                    {
                        "project_id": proj_dict["id"],
                        "rev": int(proj_dict["rev"]),
                        "qa_issues": issues,
                        "summary": _summarize_issue_dicts(issues),
                    }
                )
            if scope == "full":
                out: dict[str, Any] = {"project": proj_dict, "qa_summary": _summarize_issue_dicts(issues)}
                if ids is not None:
                    out["filtered"] = build_state_summary(proj_dict, issues, ids=ids)
                return _tool_result(out)
            return _tool_result(build_state_summary(proj_dict, issues, ids=ids))

        pid = await self._resolve_project_id(args)
        if scope == "qa":
            val_resp = await self._http_request("POST", f"/api/projects/{pid}/validate", json_body={})
            if val_resp.status_code != 200:
                return _tool_result(
                    {"error": f"http_{val_resp.status_code}", "message": val_resp.text[:300]},
                    is_error=True,
                )
            return _tool_result(val_resp.json())

        proj_resp = await self._http_request("GET", f"/api/projects/{pid}")
        if proj_resp.status_code != 200:
            return _tool_result(
                {"error": f"http_{proj_resp.status_code}", "message": proj_resp.text[:300]},
                is_error=True,
            )
        proj_dict = proj_resp.json()
        val_resp = await self._http_request("POST", f"/api/projects/{pid}/validate", json_body={})
        issues = val_resp.json().get("qa_issues", []) if val_resp.status_code == 200 else []
        if scope == "full":
            out = {"project": proj_dict, "qa_summary": _summarize_issue_dicts(issues)}
            if ids is not None:
                out["filtered"] = build_state_summary(proj_dict, issues, ids=ids)
            return _tool_result(out)
        return _tool_result(build_state_summary(proj_dict, issues, ids=ids))

    async def _tool_apply_patch(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_ops = args.get("ops")
        if not isinstance(raw_ops, list):
            return _tool_result({"error": "invalid_args", "message": "apply_patch requires 'ops' array"}, is_error=True)
        base_rev = args.get("base_rev")
        if base_rev is not None and (isinstance(base_rev, bool) or not isinstance(base_rev, int)):
            return _tool_result({"error": "invalid_args", "message": "base_rev must be an integer"}, is_error=True)
        reason = str(args.get("reason") or "")

        try:
            parsed_ops = [PatchOp.model_validate(item) for item in raw_ops]
        except ValidationError as exc:
            return _tool_result({"error": "invalid_patch", "message": str(exc)}, is_error=True)

        if self.is_offline:
            assert self._offline_session is not None
            before_dict = self._offline_session.project.model_dump(mode="json")
            cmd = Command(base_rev=base_rev, ops=parsed_ops, reason=reason, source="mcp")
            try:
                res = self._offline_session.apply_command(cmd)
            except RevConflictError as exc:
                return _tool_result(
                    {
                        "error": "rev_conflict",
                        "project_id": self._offline_session.project.id,
                        "expected_rev": exc.expected_rev,
                        "actual_rev": exc.actual_rev,
                        "message": str(exc),
                    },
                    is_error=True,
                )
            except (ValidationError, KeyError, ValueError, TypeError, IndexError) as exc:
                return _tool_result({"error": "invalid_patch", "message": str(exc)}, is_error=True)

            if res.diff_summary:
                self._save_offline()
            after_dict = self._offline_session.project.model_dump(mode="json")
            issues_json = [iss.model_dump(mode="json") for iss in res.qa_issues]
            return _tool_result(
                {
                    "project_id": self._offline_session.project.id,
                    "rev": int(res.rev),
                    "dirty": res.dirty.model_dump(mode="json"),
                    "diff_summary": "; ".join(res.diff_summary),
                    "spatial_diff": build_spatial_diff(before_dict, after_dict),
                    "skipped_locked": list(res.skipped_locked),
                    "qa_summary": summarize_qa_issues(res.qa_issues),
                    "qa_issues": issues_json[:20],
                }
            )

        pid = await self._resolve_project_id(args)
        before_resp = await self._http_request("GET", f"/api/projects/{pid}")
        before_dict = before_resp.json() if before_resp.status_code == 200 else None

        body: dict[str, Any] = {
            "ops": [op.model_dump(mode="json") for op in parsed_ops],
            "reason": reason,
            "source": "mcp",
        }
        if base_rev is not None:
            body["base_rev"] = base_rev

        resp = await self._http_request("POST", f"/api/projects/{pid}/command", json_body=body)
        if resp.status_code == 409:
            err_body = resp.json()
            return _tool_result(
                {
                    "error": "rev_conflict",
                    "project_id": pid,
                    "expected_rev": err_body.get("expected_rev", base_rev),
                    "actual_rev": err_body.get("actual_rev"),
                    "message": err_body.get("detail", "Revision conflict"),
                },
                is_error=True,
            )
        if resp.status_code != 200:
            return _tool_result(
                {"error": f"http_{resp.status_code}", "message": resp.text[:300]},
                is_error=True,
            )

        data = resp.json()
        after_dict = data.get("project")
        issues_json = list(data.get("qa_issues") or [])
        return _tool_result(
            {
                "project_id": pid,
                "rev": int(data["rev"]),
                "dirty": data.get("dirty"),
                "diff_summary": data.get("diff_summary", ""),
                "spatial_diff": build_spatial_diff(before_dict, after_dict),
                "skipped_locked": list(data.get("skipped_locked") or []),
                "qa_summary": _summarize_issue_dicts(issues_json),
                "qa_issues": issues_json[:20],
            }
        )

    async def _tool_search_clips(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query") or "")
        category = args.get("category")
        cat_clean = str(category).strip() if isinstance(category, str) and category.strip() else None
        paired = bool(args.get("paired", False))
        limit = max(1, min(100, int(args.get("limit", 10))))

        if self.is_offline:
            if self._offline_store is None or self._offline_retriever is None:
                return _tool_result(
                    {
                        "items": [],
                        "total": 0,
                        "query_ms": 0.0,
                        "is_placeholder": bool(query.strip()),
                    }
                )
            pairs = self._offline_store.list_pairs(limit=10000)
            clip_pair_role: dict[str, tuple[str, str, str]] = {}
            for pr in pairs:
                clip_pair_role.setdefault(pr.attacker_clip_id, (pr.pair_id, "attacker", pr.defender_clip_id))
                clip_pair_role.setdefault(pr.defender_clip_id, (pr.pair_id, "defender", pr.attacker_clip_id))
            if query.strip() or paired:
                res = self._offline_retriever.search(
                    query=query,
                    category=cat_clean,
                    paired=paired,
                    limit=limit,
                    log_missing=False,
                )
                recs = self._offline_store.get_clips_by_ids([c.clip_id for c in res.candidates])
                items = []
                for cand in res.candidates:
                    rec = recs.get(cand.clip_id)
                    if rec is None:
                        continue
                    pr_info = clip_pair_role.get(cand.clip_id)
                    item = _clip_record_to_search_item(
                        rec,
                        score=float(cand.score),
                        pair_id=cand.pair_id or (pr_info[0] if pr_info else None),
                        role="attacker" if cand.pair_id else (pr_info[1] if pr_info else "single"),
                        partner_clip_id=res.partner_clip_ids.get(cand.clip_id)
                        or (pr_info[2] if pr_info else None),
                    )
                    if cand.title:
                        item["name"] = cand.title
                        item["title"] = cand.title
                    items.append(item)
                return _tool_result(
                    {
                        "items": items,
                        "total": len(items),
                        "query_ms": round(float(res.query_ms), 3),
                        "is_placeholder": bool(res.is_placeholder),
                    }
                )
            recs_list = self._offline_store.list_clips(category=cat_clean, limit=limit)
            return _tool_result(
                {
                    "items": [_clip_record_to_search_item(r) for r in recs_list],
                    "total": self._offline_store.count_clips(category=cat_clean),
                    "query_ms": 0.0,
                    "is_placeholder": False,
                }
            )

        resp = await self._http_request(
            "GET",
            "/api/motions/search",
            params={
                "q": query,
                "category": cat_clean,
                "paired": "true" if paired else "false",
                "limit": limit,
            },
        )
        if resp.status_code != 200:
            return _tool_result(
                {"error": f"http_{resp.status_code}", "message": resp.text[:300]},
                is_error=True,
            )
        return _tool_result(resp.json())

    async def _tool_validate(self, args: dict[str, Any]) -> dict[str, Any]:
        frames_arg = args.get("frames")
        if self.is_offline:
            assert self._offline_session is not None
            try:
                fr = _parse_frame_range_arg(frames_arg, int(self._offline_session.project.duration_frames))
            except (KeyError, TypeError, ValueError) as exc:
                return _tool_result({"error": "invalid_frames", "message": str(exc)}, is_error=True)
            issues = self._offline_session.validate(fr)
            return _tool_result(
                {
                    "project_id": self._offline_session.project.id,
                    "rev": int(self._offline_session.project.rev),
                    "frame_range": fr.model_dump(mode="json") if fr is not None else None,
                    "qa_issues": [iss.model_dump(mode="json") for iss in issues],
                    "summary": summarize_qa_issues(issues),
                }
            )

        pid = await self._resolve_project_id(args)
        resp = await self._http_request(
            "POST",
            f"/api/projects/{pid}/validate",
            json_body={"frames": frames_arg},
        )
        if resp.status_code != 200:
            return _tool_result(
                {"error": f"http_{resp.status_code}", "message": resp.text[:300]},
                is_error=True,
            )
        return _tool_result(resp.json())

    async def _tool_set_lock(self, args: dict[str, Any]) -> dict[str, Any]:
        paths = args.get("paths")
        locked = args.get("locked")
        if not isinstance(paths, list) or not isinstance(locked, bool):
            return _tool_result(
                {"error": "invalid_args", "message": "set_lock requires 'paths' array and boolean 'locked'"},
                is_error=True,
            )
        reason = str(args.get("reason") or "")
        base_rev = args.get("base_rev")
        str_paths = [str(p) for p in paths]

        if self.is_offline:
            assert self._offline_session is not None
            if base_rev is not None and int(base_rev) != int(self._offline_session.project.rev):
                return _tool_result(
                    {
                        "error": "rev_conflict",
                        "project_id": self._offline_session.project.id,
                        "expected_rev": int(base_rev),
                        "actual_rev": int(self._offline_session.project.rev),
                        "message": (
                            f"Revision conflict: expected base_rev={base_rev}, "
                            f"actual rev={self._offline_session.project.rev}"
                        ),
                    },
                    is_error=True,
                )
            res = self._offline_session.set_lock(str_paths, locked, locked_by="mcp", reason=reason)
            if res.diff_summary:
                self._save_offline()
            return _tool_result(
                {
                    "project_id": self._offline_session.project.id,
                    "rev": int(res.rev),
                    "locks": [lk.model_dump(mode="json") for lk in self._offline_session.project.locks],
                    "diff_summary": "; ".join(res.diff_summary),
                }
            )

        pid = await self._resolve_project_id(args)
        body: dict[str, Any] = {
            "paths": str_paths,
            "locked": locked,
            "locked_by": "mcp",
            "reason": reason,
        }
        if base_rev is not None:
            body["base_rev"] = int(base_rev)
        resp = await self._http_request("POST", f"/api/projects/{pid}/locks", json_body=body)
        if resp.status_code == 409:
            err_body = resp.json()
            return _tool_result(
                {
                    "error": "rev_conflict",
                    "project_id": pid,
                    "expected_rev": err_body.get("expected_rev", base_rev),
                    "actual_rev": err_body.get("actual_rev"),
                    "message": err_body.get("detail", "Revision conflict"),
                },
                is_error=True,
            )
        if resp.status_code != 200:
            return _tool_result(
                {"error": f"http_{resp.status_code}", "message": resp.text[:300]},
                is_error=True,
            )
        data = resp.json()
        proj = data.get("project") or {}
        return _tool_result(
            {
                "project_id": pid,
                "rev": int(data["rev"]),
                "locks": list(proj.get("locks") or []),
                "diff_summary": data.get("diff_summary", ""),
            }
        )

    async def _tool_trigger_export(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_passes = args.get("passes")
        if not isinstance(raw_passes, list) or not raw_passes:
            return _tool_result(
                {"error": "invalid_args", "message": "trigger_export requires non-empty 'passes' array"},
                is_error=True,
            )
        passes = [str(p) for p in raw_passes]
        output_dir = args.get("output_dir")
        width = int(args.get("width", 1280))
        height = int(args.get("height", 720))

        if self.is_offline:
            assert self._offline_session is not None
            return _tool_result(
                {
                    "status": "offline_mode",
                    "project_id": self._offline_session.project.id,
                    "passes": passes,
                    "output_dir": output_dir,
                    "width": width,
                    "height": height,
                    "message": (
                        "Cannot trigger WebCodecs browser export in --offline mode. "
                        "Start 'videoref3d serve' and open the host browser viewport first."
                    ),
                }
            )

        pid = await self._resolve_project_id(args)
        resp = await self._http_request(
            "POST",
            f"/api/projects/{pid}/export-request",
            json_body={
                "passes": passes,
                "output_dir": output_dir,
                "width": width,
                "height": height,
            },
        )
        if resp.status_code != 200:
            return _tool_result(
                {"error": f"http_{resp.status_code}", "message": resp.text[:300]},
                is_error=True,
            )
        return _tool_result(resp.json())

    # ---- JSON-RPC 2.0 dispatch ----

    async def handle_request(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 MCP message; returns ``None`` for notifications."""
        if not isinstance(msg, dict):
            return _jsonrpc_error(None, -32600, "Invalid Request: expected JSON object")

        has_id = "id" in msg and msg["id"] is not None
        req_id = msg.get("id")
        method = msg.get("method")
        if not isinstance(method, str) or not method:
            return _jsonrpc_error(req_id, -32600, "Invalid Request: missing 'method'")

        params_raw = msg.get("params")
        params = params_raw if isinstance(params_raw, dict) else {}

        if method == "notifications/initialized" or (method.startswith("notifications/") and not has_id):
            return None

        if method == "initialize":
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                },
            )

        if method == "ping":
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return _jsonrpc_result(req_id, {"tools": TOOL_DEFINITIONS})

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(tool_name, str) or tool_name not in TOOL_NAMES:
                return _jsonrpc_error(req_id, -32602, f"Unknown tool: {tool_name!r}")
            if not isinstance(arguments, dict):
                return _jsonrpc_error(req_id, -32602, "Tool 'arguments' must be a JSON object")

            dispatch = {
                "get_state": self._tool_get_state,
                "apply_patch": self._tool_apply_patch,
                "search_clips": self._tool_search_clips,
                "validate": self._tool_validate,
                "set_lock": self._tool_set_lock,
                "trigger_export": self._tool_trigger_export,
            }
            try:
                result = await dispatch[tool_name](arguments)
            except (ValueError, RuntimeError, httpx.HTTPError) as exc:
                result = _tool_result({"error": "tool_error", "message": str(exc)}, is_error=True)
            return _jsonrpc_result(req_id, result) if has_id else None

        if not has_id:
            return None
        return _jsonrpc_error(req_id, -32601, f"Method not found: {method!r}")

    async def run_stdio(
        self,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> None:
        """Run newline-delimited JSON-RPC 2.0 loop over ``stdin``/``stdout`` until EOF."""
        in_stream = stdin if stdin is not None else sys.stdin
        out_stream = stdout if stdout is not None else sys.stdout
        try:
            while True:
                line = await asyncio.to_thread(in_stream.readline)
                if not line:
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    msg = json.loads(stripped)
                except ValueError as exc:
                    resp: dict[str, Any] | None = _jsonrpc_error(None, -32700, f"Parse error: {exc}")
                else:
                    resp = await self.handle_request(msg)
                if resp is not None:
                    out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    out_stream.flush()
        finally:
            await self.aclose()
