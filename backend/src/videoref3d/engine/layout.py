"""Deterministic stage layout solver and ShotDSL -> ProjectState resolver."""

from __future__ import annotations

import math

import numpy as np

from videoref3d.motions.quat import q_from_axis_angle
from videoref3d.motions.retriever import HybridRetriever
from videoref3d.schema.constants import (
    ACTOR_DEFAULT_COLORS,
    ERGONOMIC_PROPS,
    SPATIAL_RELATIONS,
)
from videoref3d.schema.locks import is_path_locked
from videoref3d.schema.models import (
    ActorSpec,
    BeatResolution,
    DefaultApplied,
    LockEntry,
    ProjectState,
    PropSpec,
    ShotDSL,
    StageSpec,
)

MIN_CLEARANCE_M: float = 0.40
ACTOR_RADIUS_M: float = 0.30
DEFAULT_FIGHTER_SPACING_M: float = 2.0
_DEFAULT_PROP_SIZE: tuple[float, float, float] = (1.0, 0.9, 1.0)
_DEFAULT_PROP_POS_Y: float = 0.45
_IDENTITY_QUAT: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
_VALID_RELATIONS: frozenset[str] = frozenset(
    (*SPATIAL_RELATIONS, "flanking_left", "flanking_right", "beside", "next_to")
)


def _norm_relation(raw: str) -> str:
    return raw.strip().lower().replace("-", "_").replace(" ", "_")


def _yaw_to_quat_xyzw(yaw_deg: float) -> tuple[float, float, float, float]:
    q = q_from_axis_angle(np.array([0.0, 1.0, 0.0], dtype=np.float64), math.radians(yaw_deg))
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _yaw_facing_deg(src_xz: tuple[float, float], dst_xz: tuple[float, float]) -> float:
    dx = dst_xz[0] - src_xz[0]
    dz = dst_xz[1] - src_xz[1]
    if dx * dx + dz * dz < 1e-10:
        return 0.0
    return float(math.degrees(math.atan2(dx, dz)))


def _is_identity_quat(q: tuple[float, float, float, float]) -> bool:
    return (
        abs(q[0]) < 1e-6
        and abs(q[1]) < 1e-6
        and abs(q[2]) < 1e-6
        and abs(abs(q[3]) - 1.0) < 1e-6
    )


def _prop_half_extents_xz(prop: PropSpec) -> tuple[float, float]:
    """Axis-aligned XZ half-extents enveloping the rotated cuboid OBB."""
    hx = 0.5 * float(prop.size[0])
    hz = 0.5 * float(prop.size[2])
    yaw = math.radians(float(prop.yaw_deg))
    if abs(yaw) < 1e-6 and not _is_identity_quat(prop.rotation_xyzw):
        qx, qy, qz, qw = prop.rotation_xyzw
        siny_cosp = 2.0 * (qw * qy + qx * qz)
        cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
        yaw = math.atan2(siny_cosp, cosy_cosp)
    c = abs(math.cos(yaw))
    s = abs(math.sin(yaw))
    return (hx * c + hz * s, hx * s + hz * c)


def _is_prop_locked(prop_id: str, locks: list[LockEntry]) -> bool:
    return any(
        is_path_locked(candidate, locks)
        for candidate in (
            f"stage.prop.{prop_id}",
            f"stage.props.{prop_id}",
            f"prop.{prop_id}",
            f"props.{prop_id}",
        )
    )


def _is_spawn_locked(actor_id: str, locks: list[LockEntry]) -> bool:
    return any(
        is_path_locked(candidate, locks)
        for candidate in (
            f"cast.{actor_id}.spawn",
            f"cast.{actor_id}",
            f"actor.{actor_id}.spawn",
            f"actor.{actor_id}",
            f"actors.{actor_id}.spawn",
        )
    )


def _dir_axes_xz(yaw_deg: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return unit ``(fwd_xz, left_xz)`` for right-handed Y-up (+Z forward at yaw=0)."""
    r = math.radians(yaw_deg)
    fwd = (math.sin(r), math.cos(r))
    left = (math.cos(r), -math.sin(r))
    return fwd, left


def _directional_offset_xz(
    relation: str,
    target_yaw_deg: float,
    self_hx: float,
    self_hz: float,
    target_hx: float,
    target_hz: float,
    distance_m: float | None,
    flank_sign: float,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Compute center-to-center XZ displacement from target satisfying >= MIN_CLEARANCE_M."""
    fwd, left = _dir_axes_xz(target_yaw_deg)
    right = (-left[0], -left[1])
    back = (-fwd[0], -fwd[1])

    if relation in ("facing", "in_front_of"):
        ux, uz = fwd
    elif relation == "behind":
        ux, uz = back
    elif relation == "left_of":
        ux, uz = left
    elif relation == "right_of":
        ux, uz = right
    elif relation == "flanking_left":
        inv = 1.0 / math.sqrt(2.0)
        ux, uz = (fwd[0] + left[0]) * inv, (fwd[1] + left[1]) * inv
    elif relation == "flanking_right":
        inv = 1.0 / math.sqrt(2.0)
        ux, uz = (fwd[0] + right[0]) * inv, (fwd[1] + right[1]) * inv
    elif relation == "flanking":
        inv = 1.0 / math.sqrt(2.0)
        lat = left if flank_sign >= 0 else right
        ux, uz = (fwd[0] + lat[0]) * inv, (fwd[1] + lat[1]) * inv
    elif relation in ("near", "beside", "next_to"):
        angle = float(rng.uniform(-0.35, 0.35))
        ca, sa = math.cos(angle), math.sin(angle)
        ux = left[0] * ca + fwd[0] * sa
        uz = left[1] * ca + fwd[1] * sa
    else:
        ux, uz = fwd

    norm = math.hypot(ux, uz)
    if norm < 1e-8:
        ux, uz = 0.0, 1.0
    else:
        ux, uz = ux / norm, uz / norm

    # Projected half-extent along direction u
    proj_self = abs(ux) * self_hx + abs(uz) * self_hz
    proj_target = abs(ux) * target_hx + abs(uz) * target_hz
    min_center_dist = proj_self + proj_target + MIN_CLEARANCE_M

    if relation == "facing":
        base = DEFAULT_FIGHTER_SPACING_M if distance_m is None else float(distance_m)
        dist = max(base, min_center_dist)
    elif distance_m is not None:
        # Respect requested distance while strictly guaranteeing surface clearance >= 0.40 m
        dist = max(float(distance_m), min_center_dist)
    else:
        default_gap = 0.60 if relation in ("behind", "in_front_of", "left_of", "right_of") else 0.75
        dist = proj_self + proj_target + max(default_gap, MIN_CLEARANCE_M)

    return (ux * dist, uz * dist)


def _clamp_to_stage_xz(
    x: float,
    z: float,
    hx: float,
    hz: float,
    bounds_xz: tuple[float, float],
) -> tuple[float, float]:
    max_x = max(0.0, 0.5 * float(bounds_xz[0]) - hx)
    max_z = max(0.0, 0.5 * float(bounds_xz[1]) - hz)
    return (max(-max_x, min(max_x, x)), max(-max_z, min(max_z, z)))


def resolve_stage_layout(project: ProjectState) -> tuple[ProjectState, list[DefaultApplied]]:
    """Resolve ergonomic cuboid sizes, relative spatial relations, and >=0.40 m AABB clearance.

    Strictly skips any prop locked under ``stage.prop.<id>`` (or alias) and any actor
    spawn locked under ``cast.<id>.spawn`` (or alias).
    """
    proj = project.model_copy(deep=True)
    rng = np.random.default_rng(int(proj.seed))
    floor_y = float(proj.stage.floor_y)
    bounds_xz = (float(proj.stage.bounds_xz[0]), float(proj.stage.bounds_xz[1]))
    locks = list(proj.locks)
    applied: list[DefaultApplied] = []

    props_by_id: dict[str, PropSpec] = {p.id: p for p in proj.stage.props}
    actors_by_id: dict[str, ActorSpec] = {a.id: a for a in proj.cast}
    stacked_on: dict[str, str] = {}

    # 1. Ergonomic default cuboid sizes & upright floor grounding for unlocked props
    for prop in proj.stage.props:
        if _is_prop_locked(prop.id, locks):
            continue
        kind_key = prop.kind.strip().lower()
        size_changed = False
        if (
            kind_key in ERGONOMIC_PROPS
            and kind_key != "crate"
            and tuple(round(c, 5) for c in prop.size) == _DEFAULT_PROP_SIZE
        ):
            erg = ERGONOMIC_PROPS[kind_key]
            prop.size = erg
            size_changed = True
            applied.append(
                DefaultApplied(
                    path=f"stage.prop.{prop.id}.size",
                    value=list(erg),
                    reason=f"ergonomic_default:{kind_key}",
                )
            )

        if abs(prop.yaw_deg) > 1e-6 and _is_identity_quat(prop.rotation_xyzw):
            prop.rotation_xyzw = _yaw_to_quat_xyzw(prop.yaw_deg)

        rel_kind = _norm_relation(prop.relation.relation) if prop.relation else ""
        if rel_kind != "on_top_of":
            target_y = floor_y + 0.5 * float(prop.size[1])
            if size_changed and abs(prop.position[1] - _DEFAULT_PROP_POS_Y) < 1e-4:
                prop.position = (prop.position[0], target_y, prop.position[2])
            elif prop.position[1] < target_y - 1e-4:
                prop.position = (prop.position[0], target_y, prop.position[2])
                applied.append(
                    DefaultApplied(
                        path=f"stage.prop.{prop.id}.position.y",
                        value=round(target_y, 4),
                        reason="floor_grounding",
                    )
                )

    def _lookup_target(tid: str | None) -> tuple[tuple[float, float, float], float, float, float, float] | None:
        if not tid:
            return None
        if tid in props_by_id:
            tp = props_by_id[tid]
            thx, thz = _prop_half_extents_xz(tp)
            top_y = float(tp.position[1]) + 0.5 * float(tp.size[1])
            return (tp.position, float(tp.yaw_deg), thx, thz, top_y)
        if tid in actors_by_id:
            ta = actors_by_id[tid]
            return (ta.spawn.position, float(ta.spawn.yaw_deg), ACTOR_RADIUS_M, ACTOR_RADIUS_M, floor_y)
        return None

    # 2. Resolve relative spatial relations on unlocked props (up to 3 passes for chains)
    flank_counter: dict[str, int] = {}
    for _pass in range(3):
        for prop in proj.stage.props:
            if _is_prop_locked(prop.id, locks) or prop.relation is None:
                continue
            rel = prop.relation
            rname = _norm_relation(rel.relation)
            if rname not in _VALID_RELATIONS:
                continue
            tinfo = _lookup_target(rel.target_id)
            if tinfo is None:
                continue
            tpos, tyaw, thx, thz, t_top_y = tinfo
            shx, shz = _prop_half_extents_xz(prop)
            if rname == "on_top_of" and rel.target_id in props_by_id:
                new_y = t_top_y + 0.5 * float(prop.size[1])
                prop.position = (float(tpos[0]), new_y, float(tpos[2]))
                stacked_on[f"prop:{prop.id}"] = str(rel.target_id)
            else:
                cnt = flank_counter.get(str(rel.target_id), 0)
                flank_sign = 1.0 if (cnt % 2 == 0) else -1.0
                if _pass == 0 and rname == "flanking":
                    flank_counter[str(rel.target_id)] = cnt + 1
                dx, dz = _directional_offset_xz(
                    rname, tyaw, shx, shz, thx, thz, rel.distance_m, flank_sign, rng
                )
                nx, nz = _clamp_to_stage_xz(tpos[0] + dx, tpos[2] + dz, shx, shz, bounds_xz)
                prop.position = (nx, floor_y + 0.5 * float(prop.size[1]), nz)
            if _pass == 0:
                applied.append(
                    DefaultApplied(
                        path=f"stage.prop.{prop.id}.position",
                        value=[round(v, 4) for v in prop.position],
                        reason=f"relation:{rname}:{rel.target_id}",
                    )
                )

    # 3. Auto-place colocated unlocked actors without explicit relations (~2.0 m close-quarters default)
    unlocked_no_rel = [
        a for a in proj.cast if not _is_spawn_locked(a.id, locks) and a.spawn.relation is None
    ]
    if len(unlocked_no_rel) >= 2:
        pts = np.array([[a.spawn.position[0], a.spawn.position[2]] for a in unlocked_no_rel], dtype=np.float64)
        max_pair_dist = 0.0
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                max_pair_dist = max(max_pair_dist, float(np.hypot(pts[i, 0] - pts[j, 0], pts[i, 1] - pts[j, 1])))
        if max_pair_dist < 0.15:
            cx, cz = float(pts[0, 0]), float(pts[0, 1])
            if len(unlocked_no_rel) == 2:
                half = 0.5 * DEFAULT_FIGHTER_SPACING_M
                a0, a1 = unlocked_no_rel[0], unlocked_no_rel[1]
                a0.spawn.position = (cx - half, floor_y, cz)
                a0.spawn.yaw_deg = 90.0
                a1.spawn.position = (cx + half, floor_y, cz)
                a1.spawn.yaw_deg = -90.0
                for act in (a0, a1):
                    applied.append(
                        DefaultApplied(
                            path=f"cast.{act.id}.spawn",
                            value={"position": list(act.spawn.position), "yaw_deg": act.spawn.yaw_deg},
                            reason="default_dual_fighter_spacing_2m",
                        )
                    )
            else:
                radius = 1.6
                n_act = len(unlocked_no_rel)
                for idx, act in enumerate(unlocked_no_rel):
                    ang = 2.0 * math.pi * idx / n_act
                    px = cx + radius * math.cos(ang)
                    pz = cz + radius * math.sin(ang)
                    act.spawn.position = (px, floor_y, pz)
                    act.spawn.yaw_deg = _yaw_facing_deg((px, pz), (cx, cz))
                    applied.append(
                        DefaultApplied(
                            path=f"cast.{act.id}.spawn",
                            value={"position": [round(v, 4) for v in act.spawn.position], "yaw_deg": round(act.spawn.yaw_deg, 2)},
                            reason="default_group_circle_spacing",
                        )
                    )

    # 4. Resolve relative spatial relations on unlocked actors
    for actor in proj.cast:
        if _is_spawn_locked(actor.id, locks) or actor.spawn.relation is None:
            continue
        rel = actor.spawn.relation
        rname = _norm_relation(rel.relation)
        if rname not in _VALID_RELATIONS:
            continue
        tinfo = _lookup_target(rel.target_id)
        if tinfo is None:
            continue
        tpos, tyaw, thx, thz, t_top_y = tinfo
        if rname == "on_top_of" and rel.target_id in props_by_id:
            actor.spawn.position = (float(tpos[0]), t_top_y, float(tpos[2]))
            stacked_on[f"actor:{actor.id}"] = str(rel.target_id)
        else:
            cnt = flank_counter.get(str(rel.target_id), 0)
            flank_sign = 1.0 if (cnt % 2 == 0) else -1.0
            if rname == "flanking":
                flank_counter[str(rel.target_id)] = cnt + 1
            dx, dz = _directional_offset_xz(
                rname, tyaw, ACTOR_RADIUS_M, ACTOR_RADIUS_M, thx, thz, rel.distance_m, flank_sign, rng
            )
            nx, nz = _clamp_to_stage_xz(tpos[0] + dx, tpos[2] + dz, ACTOR_RADIUS_M, ACTOR_RADIUS_M, bounds_xz)
            actor.spawn.position = (nx, floor_y, nz)
            if rname == "facing":
                actor.spawn.yaw_deg = _yaw_facing_deg((nx, nz), (tpos[0], tpos[2]))
        applied.append(
            DefaultApplied(
                path=f"cast.{actor.id}.spawn.position",
                value=[round(v, 4) for v in actor.spawn.position],
                reason=f"relation:{rname}:{rel.target_id}",
            )
        )

    # 5. Iterative AABB-vs-AABB and spawn-vs-AABB separation (>= 0.40 m clearance)
    props_list = proj.stage.props
    actors_list = proj.cast
    eps = 1e-4

    def _is_actor_on_prop(act: ActorSpec, pr: PropSpec) -> bool:
        if stacked_on.get(f"actor:{act.id}") == pr.id:
            return True
        if not pr.walkable_top:
            return False
        hx, hz = _prop_half_extents_xz(pr)
        top_y = float(pr.position[1]) + 0.5 * float(pr.size[1])
        return (
            abs(act.spawn.position[0] - pr.position[0]) <= hx + 0.05
            and abs(act.spawn.position[2] - pr.position[2]) <= hz + 0.05
            and act.spawn.position[1] >= top_y - 0.12
        )

    moved_props: set[str] = set()
    moved_actors: set[str] = set()

    for _it in range(40):
        any_moved = False

        # Prop vs Prop
        for i in range(len(props_list)):
            pi = props_list[i]
            hxi, hzi = _prop_half_extents_xz(pi)
            lock_i = _is_prop_locked(pi.id, locks)
            for j in range(i + 1, len(props_list)):
                pj = props_list[j]
                if (
                    stacked_on.get(f"prop:{pi.id}") == pj.id
                    or stacked_on.get(f"prop:{pj.id}") == pi.id
                ):
                    continue
                if abs(pi.position[1] - pj.position[1]) >= 0.5 * (pi.size[1] + pj.size[1]) - 1e-3:
                    continue
                lock_j = _is_prop_locked(pj.id, locks)
                if lock_i and lock_j:
                    continue
                hxj, hzj = _prop_half_extents_xz(pj)
                dx = pj.position[0] - pi.position[0]
                dz = pj.position[2] - pi.position[2]
                need_x = hxi + hxj + MIN_CLEARANCE_M
                need_z = hzi + hzj + MIN_CLEARANCE_M
                ov_x = need_x - abs(dx)
                ov_z = need_z - abs(dz)
                if ov_x > eps and ov_z > eps:
                    if ov_x <= ov_z:
                        sign = 1.0 if dx >= 0.0 else -1.0
                        sx, sz = sign * (ov_x + 1e-3), 0.0
                    else:
                        sign = 1.0 if dz >= 0.0 else -1.0
                        sx, sz = 0.0, sign * (ov_z + 1e-3)
                    if not lock_i and not lock_j:
                        pi.position = (pi.position[0] - 0.5 * sx, pi.position[1], pi.position[2] - 0.5 * sz)
                        pj.position = (pj.position[0] + 0.5 * sx, pj.position[1], pj.position[2] + 0.5 * sz)
                        moved_props.add(pi.id)
                        moved_props.add(pj.id)
                    elif lock_i:
                        pj.position = (pj.position[0] + sx, pj.position[1], pj.position[2] + sz)
                        moved_props.add(pj.id)
                    else:
                        pi.position = (pi.position[0] - sx, pi.position[1], pi.position[2] - sz)
                        moved_props.add(pi.id)
                    any_moved = True

        # Actor spawn vs Prop
        for act in actors_list:
            if _is_spawn_locked(act.id, locks):
                continue
            for pr in props_list:
                if _is_actor_on_prop(act, pr):
                    continue
                hx, hz = _prop_half_extents_xz(pr)
                dx = act.spawn.position[0] - pr.position[0]
                dz = act.spawn.position[2] - pr.position[2]
                need_x = hx + ACTOR_RADIUS_M + MIN_CLEARANCE_M
                need_z = hz + ACTOR_RADIUS_M + MIN_CLEARANCE_M
                ov_x = need_x - abs(dx)
                ov_z = need_z - abs(dz)
                if ov_x > eps and ov_z > eps:
                    if ov_x <= ov_z:
                        sign = 1.0 if dx >= 0.0 else -1.0
                        nx = act.spawn.position[0] + sign * (ov_x + 1e-3)
                        nz = act.spawn.position[2]
                    else:
                        sign = 1.0 if dz >= 0.0 else -1.0
                        nx = act.spawn.position[0]
                        nz = act.spawn.position[2] + sign * (ov_z + 1e-3)
                    act.spawn.position = (nx, act.spawn.position[1], nz)
                    moved_actors.add(act.id)
                    any_moved = True

        # Actor spawn vs Actor spawn
        for i in range(len(actors_list)):
            ai = actors_list[i]
            lock_i = _is_spawn_locked(ai.id, locks)
            for j in range(i + 1, len(actors_list)):
                aj = actors_list[j]
                lock_j = _is_spawn_locked(aj.id, locks)
                if lock_i and lock_j:
                    continue
                dx = aj.spawn.position[0] - ai.spawn.position[0]
                dz = aj.spawn.position[2] - ai.spawn.position[2]
                dist = math.hypot(dx, dz)
                min_dist = 2.0 * ACTOR_RADIUS_M + MIN_CLEARANCE_M
                if dist < min_dist - eps:
                    if dist < 1e-6:
                        ux, uz = 1.0, 0.0
                    else:
                        ux, uz = dx / dist, dz / dist
                    push = (min_dist - dist) + 1e-3
                    if not lock_i and not lock_j:
                        ai.spawn.position = (
                            ai.spawn.position[0] - 0.5 * push * ux,
                            ai.spawn.position[1],
                            ai.spawn.position[2] - 0.5 * push * uz,
                        )
                        aj.spawn.position = (
                            aj.spawn.position[0] + 0.5 * push * ux,
                            aj.spawn.position[1],
                            aj.spawn.position[2] + 0.5 * push * uz,
                        )
                        moved_actors.add(ai.id)
                        moved_actors.add(aj.id)
                    elif lock_i:
                        aj.spawn.position = (
                            aj.spawn.position[0] + push * ux,
                            aj.spawn.position[1],
                            aj.spawn.position[2] + push * uz,
                        )
                        moved_actors.add(aj.id)
                    else:
                        ai.spawn.position = (
                            ai.spawn.position[0] - push * ux,
                            ai.spawn.position[1],
                            ai.spawn.position[2] - push * uz,
                        )
                        moved_actors.add(ai.id)
                    any_moved = True

        if not any_moved:
            break

    for pid in sorted(moved_props):
        p = props_by_id[pid]
        applied.append(
            DefaultApplied(
                path=f"stage.prop.{pid}.position",
                value=[round(v, 4) for v in p.position],
                reason="aabb_clearance_separation",
            )
        )
    for aid in sorted(moved_actors):
        a = actors_by_id[aid]
        applied.append(
            DefaultApplied(
                path=f"cast.{aid}.spawn.position",
                value=[round(v, 4) for v in a.spawn.position],
                reason="spawn_clearance_separation",
            )
        )

    # 6. Final facing yaw pass for unlocked actors
    for actor in proj.cast:
        if _is_spawn_locked(actor.id, locks):
            continue
        face_target = actor.spawn.facing_actor_id
        if (
            not face_target
            and actor.spawn.relation is not None
            and _norm_relation(actor.spawn.relation.relation) == "facing"
        ):
            face_target = actor.spawn.relation.target_id
        if face_target:
            tinfo = _lookup_target(face_target)
            if tinfo is not None:
                tpos = tinfo[0]
                actor.spawn.yaw_deg = _yaw_facing_deg(
                    (actor.spawn.position[0], actor.spawn.position[2]),
                    (tpos[0], tpos[2]),
                )

    proj.defaults_applied.extend(applied)
    return proj, applied


def project_from_shot_dsl(
    dsl: ShotDSL,
    retriever: HybridRetriever | None = None,
    project_id: str = "proj_1",
    name: str = "Untitled",
    source_prompt: str = "",
    seed: int = 42,
) -> ProjectState:
    """Convert an LLM ``ShotDSL`` into a resolved ``ProjectState`` with layout and clip bindings."""
    actors: list[ActorSpec] = []
    for idx, actor in enumerate(dsl.actors):
        ac = actor.model_copy(deep=True)
        if not ac.color:
            ac.color = ACTOR_DEFAULT_COLORS[idx % len(ACTOR_DEFAULT_COLORS)]
        if not ac.name:
            ac.name = ac.id
        actors.append(ac)

    beats = [b.model_copy(deep=True) for b in dsl.beats]

    if retriever is not None:
        prev_exit: dict[str, np.ndarray | None] = {}
        ordered_indices = sorted(range(len(beats)), key=lambda i: (beats[i].frames.start, beats[i].id))
        for b_idx in ordered_indices:
            beat = beats[b_idx]
            if beat.resolution is not None and beat.resolution.status == "manual" and beat.resolution.clip_id:
                continue
            primary_actor = beat.attacker if beat.mode == "paired" else beat.actor_id
            prev_feat = prev_exit.get(primary_actor) if primary_actor else None

            target_disp: float | None = None
            if len(beat.waypoints_2d) >= 2:
                total = 0.0
                for k in range(len(beat.waypoints_2d) - 1):
                    p0, p1 = beat.waypoints_2d[k], beat.waypoints_2d[k + 1]
                    total += math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                target_disp = total

            query_text = beat.query.strip() or " ".join(beat.tags).strip() or beat.category.replace("_", " ")
            res = retriever.search(
                query=query_text,
                category=beat.category,
                paired=(beat.mode == "paired"),
                target_duration_frames=beat.frames.duration,
                target_displacement_m=target_disp,
                prev_exit_feat=prev_feat,
                limit=5,
                log_missing=True,
                source_prompt=source_prompt,
            )
            top = res.candidates[0] if res.candidates else None
            partner_cid = res.best_partner_clip_id if beat.mode == "paired" else None
            if beat.mode == "paired" and not partner_cid:
                def_q = beat.defender_query.strip() or f"{beat.category.replace('_', ' ')} block dodge react"
                def_prev = prev_exit.get(beat.defender) if beat.defender else None
                def_res = retriever.search(
                    query=def_q,
                    category="combat_block" if beat.category == "paired_strike" else beat.category,
                    paired=False,
                    target_duration_frames=beat.frames.duration,
                    prev_exit_feat=def_prev,
                    limit=3,
                    log_missing=False,
                    source_prompt=source_prompt,
                )
                if def_res.candidates:
                    partner_cid = def_res.candidates[0].clip_id

            beat.resolution = BeatResolution(
                clip_id=top.clip_id if top is not None else None,
                partner_clip_id=partner_cid,
                pair_id=res.best_pair_id if (beat.mode == "paired" and res.best_partner_clip_id) else (top.pair_id if top else None),
                score=float(top.score) if top is not None else 0.0,
                status="placeholder" if (res.is_placeholder or top is None) else "matched",
                candidates_top5=list(res.candidates[:5]),
            )

            if top is not None and primary_actor:
                rec = retriever.store.get_clip(top.clip_id)
                if rec is not None:
                    prev_exit[primary_actor] = rec.exit_feat_array()
            if beat.mode == "paired" and beat.defender and partner_cid:
                rec_d = retriever.store.get_clip(partner_cid)
                if rec_d is not None:
                    prev_exit[beat.defender] = rec_d.exit_feat_array()

    project = ProjectState(
        id=project_id,
        name=dsl.title.strip() or name,
        seed=int(seed),
        fps=int(dsl.fps),
        duration_frames=int(dsl.duration_frames),
        source_prompt=source_prompt,
        stage=StageSpec(props=[p.model_copy(deep=True) for p in dsl.props]),
        cast=actors,
        beats=beats,
        camera_rules=dsl.camera_rules.model_copy(deep=True),
        shots=[s.model_copy(deep=True) for s in dsl.shots],
        defaults_applied=[d.model_copy(deep=True) for d in dsl.defaults_applied],
    )
    resolved, _ = resolve_stage_layout(project)
    return resolved
