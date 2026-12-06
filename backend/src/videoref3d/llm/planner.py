"""Bounded ShotDSL planner and lock-aware incremental patch generator."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import httpx
from pydantic import ValidationError

from videoref3d.llm.config import LLMRegistry, ThinkingMode
from videoref3d.llm.prompts import (
    DIRECTOR_SYSTEM_PROMPT,
    PATCH_OPS_JSON_SCHEMA,
    PATCH_SYSTEM_PROMPT,
    SHOT_DSL_JSON_SCHEMA,
    PatchEnvelope,
    build_default_beats_dicts,
    build_default_shots_dicts,
    build_default_title,
    build_deterministic_fallback_dsl,
    build_patch_repair_user_prompt,
    build_patch_user_prompt,
    build_plan_user_prompt,
    build_repair_user_prompt,
    extract_json_object,
)
from videoref3d.llm.providers import LLMClient, LLMProviderError
from videoref3d.schema import (
    ACTOR_DEFAULT_COLORS,
    DEFAULT_DURATION_FRAMES,
    ERGONOMIC_PROPS,
    FPS,
    VREF22_CANONICAL_HEIGHT_M,
    DefaultApplied,
    PatchOp,
    ProjectState,
    ShotDSL,
    filter_locked_ops,
)


@dataclass(slots=True)
class PlanResult:
    """Result of DirectorPlanner.plan_from_prompt."""

    dsl: ShotDSL
    repairs_used: int
    fallback_used: bool
    defaults_applied: list[DefaultApplied]
    usage: dict[str, Any]
    model: str


@dataclass(slots=True)
class PatchResult:
    """Result of DirectorPlanner.patch_from_instruction."""

    ops: list[PatchOp]
    skipped_locked: list[str]
    repairs_used: int
    fallback_used: bool
    usage: dict[str, Any]
    model: str


def _merge_usage(acc: dict[str, int], incoming: Mapping[str, Any]) -> None:
    for key, value in incoming.items():
        if isinstance(value, int) and not isinstance(value, bool):
            acc[key] = acc.get(key, 0) + value


def _format_errors(exc: Exception) -> list[str]:
    if isinstance(exc, ValidationError):
        formatted: list[str] = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", ()))
            msg = str(err.get("msg", "invalid value"))
            formatted.append(f"{loc}: {msg}" if loc else msg)
        return formatted or [str(exc)]
    return [str(exc)]


def _is_strict_pos_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _default_actor_spawn(index: int, total: int, actor_ids: list[str]) -> dict[str, Any]:
    if total == 1:
        return {"position": [0.0, 0.0, 0.0], "yaw_deg": 0.0}
    if total == 2:
        if index == 0:
            return {
                "position": [-1.1, 0.0, 0.0],
                "yaw_deg": 90.0,
                "facing_actor_id": actor_ids[1],
            }
        return {
            "position": [1.1, 0.0, 0.0],
            "yaw_deg": -90.0,
            "relation": {"relation": "facing", "target_id": actor_ids[0], "distance_m": 2.2},
            "facing_actor_id": actor_ids[0],
        }
    angle = (2.0 * math.pi * index) / total
    radius = 1.8
    px = round(math.cos(angle) * radius, 3)
    pz = round(math.sin(angle) * radius, 3)
    yaw_deg = round(math.degrees(math.atan2(-px, -pz)), 1)
    return {"position": [px, 0.0, pz], "yaw_deg": yaw_deg}


def _apply_underspecified_defaults(
    raw: dict[str, Any],
    *,
    prompt: str,
    duration_frames: int,
) -> tuple[dict[str, Any], list[DefaultApplied]]:
    """Fill omitted optional fields deterministically without masking invalid fields."""
    data = copy.deepcopy(raw)
    applied: list[DefaultApplied] = []

    raw_actors = data.get("actors")
    if not isinstance(raw_actors, list) or len(raw_actors) == 0:
        raise ValueError("ShotDSL requires a non-empty 'actors' list")

    if not data.get("title"):
        title = build_default_title(prompt)
        data["title"] = title
        applied.append(
            DefaultApplied(path="title", value=title, reason="Derived title from user prompt")
        )

    if "duration_frames" not in data or data["duration_frames"] is None:
        data["duration_frames"] = int(duration_frames)
        applied.append(
            DefaultApplied(
                path="duration_frames",
                value=int(duration_frames),
                reason="Defaulted to requested duration_frames",
            )
        )
    effective_duration = (
        data["duration_frames"] if _is_strict_pos_int(data["duration_frames"]) else int(duration_frames)
    )

    if "fps" not in data or data["fps"] is None:
        data["fps"] = FPS
        applied.append(DefaultApplied(path="fps", value=FPS, reason="Canonical 24 FPS timeline"))

    actor_ids: list[str] = []
    for idx, actor in enumerate(raw_actors):
        if isinstance(actor, dict) and isinstance(actor.get("id"), str) and actor["id"].strip():
            actor_ids.append(actor["id"].strip())
        else:
            actor_ids.append(f"actor_{idx + 1}")

    total_actors = len(raw_actors)
    for idx, actor in enumerate(raw_actors):
        if not isinstance(actor, dict):
            continue
        aid = actor_ids[idx]
        if not actor.get("name"):
            default_name = f"Fighter {aid}"
            actor["name"] = default_name
            applied.append(
                DefaultApplied(
                    path=f"actors.{aid}.name",
                    value=default_name,
                    reason="Default display name for actor",
                )
            )
        if not actor.get("color"):
            color = ACTOR_DEFAULT_COLORS[idx % len(ACTOR_DEFAULT_COLORS)]
            actor["color"] = color
            applied.append(
                DefaultApplied(
                    path=f"actors.{aid}.color",
                    value=color,
                    reason="Assigned default high-contrast identity color",
                )
            )
        if "height_m" not in actor or actor["height_m"] is None:
            actor["height_m"] = VREF22_CANONICAL_HEIGHT_M
            applied.append(
                DefaultApplied(
                    path=f"actors.{aid}.height_m",
                    value=VREF22_CANONICAL_HEIGHT_M,
                    reason="Canonical SOMA-77 reference height (m)",
                )
            )
        if "mannequin_id" not in actor or actor["mannequin_id"] is None:
            actor["mannequin_id"] = "kimodo-soma77"
            applied.append(
                DefaultApplied(
                    path=f"actors.{aid}.mannequin_id",
                    value="kimodo-soma77",
                    reason="Default Gate A/B reference mannequin",
                )
            )
        default_spawn = _default_actor_spawn(idx, total_actors, actor_ids)
        if "spawn" not in actor or actor["spawn"] is None:
            actor["spawn"] = default_spawn
            applied.append(
                DefaultApplied(
                    path=f"actors.{aid}.spawn",
                    value=default_spawn["position"],
                    reason="Default non-overlapping facing spawn placement",
                )
            )
        elif isinstance(actor["spawn"], dict) and (
            "position" not in actor["spawn"] or actor["spawn"]["position"] is None
        ):
            actor["spawn"]["position"] = default_spawn["position"]
            if "yaw_deg" not in actor["spawn"] or actor["spawn"]["yaw_deg"] is None:
                actor["spawn"]["yaw_deg"] = default_spawn["yaw_deg"]
            applied.append(
                DefaultApplied(
                    path=f"actors.{aid}.spawn.position",
                    value=default_spawn["position"],
                    reason="Default non-overlapping spawn coordinates",
                )
            )

    raw_props = data.get("props")
    if isinstance(raw_props, list):
        for idx, prop in enumerate(raw_props):
            if not isinstance(prop, dict):
                continue
            pid = prop.get("id") if isinstance(prop.get("id"), str) and prop["id"].strip() else f"p{idx + 1}"
            if "kind" not in prop or not prop["kind"]:
                prop["kind"] = "crate"
                applied.append(
                    DefaultApplied(
                        path=f"props.{pid}.kind",
                        value="crate",
                        reason="Default ergonomic prop category",
                    )
                )
            kind_key = str(prop["kind"]).strip().lower()
            if not prop.get("label"):
                prop["label"] = kind_key
            if "size" not in prop or prop["size"] is None:
                ergo_size = list(ERGONOMIC_PROPS.get(kind_key, ERGONOMIC_PROPS["crate"]))
                prop["size"] = ergo_size
                applied.append(
                    DefaultApplied(
                        path=f"props.{pid}.size",
                        value=ergo_size,
                        reason=f"Ergonomic default cuboid size for kind={kind_key!r}",
                    )
                )
            if "position" not in prop or prop["position"] is None:
                size_val = prop.get("size")
                half_y = 0.45
                if (
                    isinstance(size_val, (list, tuple))
                    and len(size_val) == 3
                    and isinstance(size_val[1], (int, float))
                    and not isinstance(size_val[1], bool)
                    and math.isfinite(size_val[1])
                    and size_val[1] > 0
                ):
                    half_y = float(size_val[1]) / 2.0
                side = -1.0 if idx % 2 == 0 else 1.0
                tier = idx // 2
                default_pos = [round(side * (2.6 + 1.4 * tier), 3), round(half_y, 4), -1.6]
                prop["position"] = default_pos
                applied.append(
                    DefaultApplied(
                        path=f"props.{pid}.position",
                        value=default_pos,
                        reason="Floor-grounded prop placement clear of central combat lane",
                    )
                )

    if "beats" not in data or data["beats"] is None or data["beats"] == []:
        default_beats = build_default_beats_dicts(actor_ids, effective_duration)
        data["beats"] = default_beats
        applied.append(
            DefaultApplied(
                path="beats",
                value=[b["id"] for b in default_beats],
                reason=f"Synthesized default beat timeline over [0, {effective_duration})",
            )
        )

    if "camera_rules" not in data or data["camera_rules"] is None:
        data["camera_rules"] = {"enforce_180_axis": True, "axis_side": 1, "avoid_occlusion": True}
        applied.append(
            DefaultApplied(
                path="camera_rules",
                value=data["camera_rules"],
                reason="Default 180-degree line-of-action and occlusion rules",
            )
        )

    if "shots" not in data or data["shots"] is None or data["shots"] == []:
        default_shots = build_default_shots_dicts(actor_ids, effective_duration)
        data["shots"] = default_shots
        applied.append(
            DefaultApplied(
                path="shots",
                value=[s["id"] for s in default_shots],
                reason=f"Synthesized multi-camera cut plan over [0, {effective_duration})",
            )
        )

    return data, applied


def _check_unique_ids(items: list[Any], label: str) -> set[str]:
    seen: set[str] = set()
    for item in items:
        if item.id in seen:
            raise ValueError(f"Duplicate {label} id: {item.id!r}")
        seen.add(item.id)
    return seen


def _validate_semantic_refs(dsl: ShotDSL) -> None:
    actor_ids = _check_unique_ids(dsl.actors, "actor")
    prop_ids = _check_unique_ids(dsl.props, "prop")
    _check_unique_ids(dsl.beats, "beat")
    _check_unique_ids(dsl.shots, "shot")

    for beat in dsl.beats:
        if beat.mode == "single" and beat.actor_id not in actor_ids:
            raise ValueError(f"Beat {beat.id!r} references unknown actor_id {beat.actor_id!r}")
        if beat.mode == "paired":
            if beat.attacker not in actor_ids:
                raise ValueError(f"Beat {beat.id!r} references unknown attacker {beat.attacker!r}")
            if beat.defender not in actor_ids:
                raise ValueError(f"Beat {beat.id!r} references unknown defender {beat.defender!r}")

    for prop in dsl.props:
        for ev in prop.prop_events:
            if ev.actor_id is not None and ev.actor_id not in actor_ids:
                raise ValueError(
                    f"Prop {prop.id!r} event {ev.id!r} references unknown actor_id {ev.actor_id!r}"
                )

    valid_subjects = actor_ids | prop_ids
    for shot in dsl.shots:
        for sid in shot.subject_ids:
            if sid not in valid_subjects:
                raise ValueError(f"Shot {shot.id!r} references unknown subject_id {sid!r}")


def _parse_and_validate_dsl(
    text: str,
    *,
    prompt: str,
    duration_frames: int,
) -> tuple[ShotDSL, list[DefaultApplied]]:
    raw = extract_json_object(text)
    enriched, auto_defaults = _apply_underspecified_defaults(
        raw, prompt=prompt, duration_frames=duration_frames
    )
    dsl = ShotDSL.model_validate(enriched)
    _validate_semantic_refs(dsl)

    merged_defaults: list[DefaultApplied] = list(dsl.defaults_applied)
    seen_paths = {d.path for d in merged_defaults}
    for entry in auto_defaults:
        if entry.path not in seen_paths:
            merged_defaults.append(entry)
            seen_paths.add(entry.path)

    dsl = dsl.model_copy(update={"defaults_applied": merged_defaults})
    return dsl, merged_defaults


class DirectorPlanner:
    """High-level LLM shot planner and lock-respecting patch planner (max 1 repair call)."""

    def __init__(
        self,
        registry: LLMRegistry,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 60.0,
    ) -> None:
        self._registry = registry
        self._transport = transport
        self._timeout = timeout

    async def plan_from_prompt(
        self,
        prompt: str,
        duration_frames: int = DEFAULT_DURATION_FRAMES,
        seed: int = 42,
        model: str | None = None,
        thinking: ThinkingMode = "none",
    ) -> PlanResult:
        """Generate a validated ShotDSL with at most 1 repair call and deterministic fallback."""
        if duration_frames <= 0:
            raise ValueError(f"duration_frames must be positive, got {duration_frames}")

        cfg = self._registry.get(model)
        client = LLMClient(cfg, transport=self._transport, timeout=self._timeout)
        total_usage: dict[str, int] = {}

        user_prompt = build_plan_user_prompt(prompt, duration_frames, seed)
        first_resp = await client.complete_json(
            system=DIRECTOR_SYSTEM_PROMPT,
            user=user_prompt,
            json_schema=SHOT_DSL_JSON_SCHEMA,
            thinking=thinking,
            schema_name="shot_dsl",
        )
        _merge_usage(total_usage, first_resp.usage)

        try:
            dsl, defaults = _parse_and_validate_dsl(
                first_resp.text, prompt=prompt, duration_frames=duration_frames
            )
            return PlanResult(
                dsl=dsl,
                repairs_used=0,
                fallback_used=False,
                defaults_applied=defaults,
                usage=total_usage,
                model=cfg.model,
            )
        except (ValueError, ValidationError) as first_err:
            first_errors = _format_errors(first_err)

        # Single bounded deterministic repair call (max 2 logical attempts total).
        repair_prompt = build_repair_user_prompt(prompt, first_resp.text, first_errors, duration_frames)
        last_errors = first_errors
        try:
            repair_resp = await client.complete_json(
                system=DIRECTOR_SYSTEM_PROMPT,
                user=repair_prompt,
                json_schema=SHOT_DSL_JSON_SCHEMA,
                thinking=thinking,
                schema_name="shot_dsl",
            )
            _merge_usage(total_usage, repair_resp.usage)
            dsl, defaults = _parse_and_validate_dsl(
                repair_resp.text, prompt=prompt, duration_frames=duration_frames
            )
            return PlanResult(
                dsl=dsl,
                repairs_used=1,
                fallback_used=False,
                defaults_applied=defaults,
                usage=total_usage,
                model=cfg.model,
            )
        except (ValueError, ValidationError, LLMProviderError) as second_err:
            last_errors = _format_errors(second_err)

        fallback_dsl, fallback_defaults = build_deterministic_fallback_dsl(
            prompt, duration_frames=duration_frames, seed=seed
        )
        summary = "; ".join(last_errors[:3])
        if len(summary) > 240:
            summary = f"{summary[:237]}..."
        fallback_defaults.append(
            DefaultApplied(
                path="plan.repair_exhausted",
                value=True,
                reason=f"Fell back after 1 repair attempt failed: {summary}",
            )
        )
        fallback_dsl = fallback_dsl.model_copy(update={"defaults_applied": list(fallback_defaults)})
        return PlanResult(
            dsl=fallback_dsl,
            repairs_used=1,
            fallback_used=True,
            defaults_applied=fallback_defaults,
            usage=total_usage,
            model=cfg.model,
        )

    async def patch_from_instruction(
        self,
        project: ProjectState,
        instruction: str,
        target_ids: list[str] | None = None,
        model: str | None = None,
        thinking: ThinkingMode = "none",
    ) -> PatchResult:
        """Generate lock-filtered PatchOp mutations with at most 1 repair call."""
        cfg = self._registry.get(model)
        client = LLMClient(cfg, transport=self._transport, timeout=self._timeout)
        total_usage: dict[str, int] = {}
        lock_paths = [lock.path for lock in project.locks]

        user_prompt = build_patch_user_prompt(project, instruction, target_ids=target_ids)
        first_resp = await client.complete_json(
            system=PATCH_SYSTEM_PROMPT,
            user=user_prompt,
            json_schema=PATCH_OPS_JSON_SCHEMA,
            thinking=thinking,
            schema_name="patch_ops",
        )
        _merge_usage(total_usage, first_resp.usage)

        try:
            envelope = PatchEnvelope.model_validate(extract_json_object(first_resp.text))
            allowed, skipped = filter_locked_ops(envelope.ops, project.locks)
            return PatchResult(
                ops=allowed,
                skipped_locked=skipped,
                repairs_used=0,
                fallback_used=False,
                usage=total_usage,
                model=cfg.model,
            )
        except (ValueError, ValidationError) as first_err:
            first_errors = _format_errors(first_err)

        repair_prompt = build_patch_repair_user_prompt(
            instruction, first_resp.text, first_errors, lock_paths
        )
        try:
            repair_resp = await client.complete_json(
                system=PATCH_SYSTEM_PROMPT,
                user=repair_prompt,
                json_schema=PATCH_OPS_JSON_SCHEMA,
                thinking=thinking,
                schema_name="patch_ops",
            )
            _merge_usage(total_usage, repair_resp.usage)
            envelope = PatchEnvelope.model_validate(extract_json_object(repair_resp.text))
            allowed, skipped = filter_locked_ops(envelope.ops, project.locks)
            return PatchResult(
                ops=allowed,
                skipped_locked=skipped,
                repairs_used=1,
                fallback_used=False,
                usage=total_usage,
                model=cfg.model,
            )
        except (ValueError, ValidationError, LLMProviderError):
            return PatchResult(
                ops=[],
                skipped_locked=[],
                repairs_used=1,
                fallback_used=True,
                usage=total_usage,
                model=cfg.model,
            )
