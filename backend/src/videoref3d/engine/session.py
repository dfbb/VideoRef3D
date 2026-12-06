"""Transactional ProjectSession with rev optimistic locks, path locks, Undo/Redo, and dirty-track cache."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from videoref3d.engine.camera import solve_camera_tracks
from videoref3d.engine.compiler import CompiledActors, compile_actor_tracks
from videoref3d.engine.overrides import apply_manual_pose_overrides
from videoref3d.engine.props import solve_dynamic_props
from videoref3d.engine.qa import run_kinematic_qa
from videoref3d.motions.clip_io import ClipCache, MotionClip, load_clip
from videoref3d.motions.store import ClipPairRecord, MotionStore
from videoref3d.schema.locks import filter_locked_ops, is_path_locked
from videoref3d.schema.models import (
    Command,
    DirtySet,
    FrameRange,
    LockEntry,
    PatchOp,
    ProjectState,
    QAIssue,
)

MAX_UNDO_STEPS: int = 200
_POSE_KEY_RE = re.compile(r"^([^.@]+)@(\d+)$")


@dataclass
class CompiledBundle:
    """Complete compiled frame bundle ready for ``VRF1`` binary encoding and export."""

    duration_frames: int
    actor_ids: list[str]
    root_pos: np.ndarray  # (N, T, 3) float32
    delta_rot_xyzw: np.ndarray  # (N, T, 22, 4) float32
    world_joint_pos: np.ndarray  # (N, T, 22, 3) float32
    finger_rot_xyzw: np.ndarray | None  # (N, T, 30, 4) float32 | None
    prop_ids: list[str]
    prop_pose: np.ndarray  # (P, T, 7) float32
    camera: np.ndarray  # (T, 10) float32
    shot_idx: np.ndarray  # (T,) uint16
    qa_issues: list[QAIssue] = field(default_factory=list)


class RevConflictError(Exception):
    """Raised when ``Command.base_rev`` does not match the session's current ``project.rev``."""

    def __init__(self, expected_rev: int, actual_rev: int, message: str | None = None) -> None:
        self.expected_rev = int(expected_rev)
        self.actual_rev = int(actual_rev)
        super().__init__(
            message or f"Revision conflict: expected base_rev={self.expected_rev}, actual rev={self.actual_rev}"
        )


@dataclass
class ApplyResult:
    """Result returned by ``apply_command``, ``undo``, ``redo``, and ``set_lock``."""

    rev: int
    dirty: DirtySet
    skipped_locked: list[str]
    qa_issues: list[QAIssue]
    diff_summary: list[str]


@dataclass
class _UndoEntry:
    before_data: dict[str, Any]
    after_data: dict[str, Any]
    dirty: DirtySet
    reason: str
    coalesce_key: str | None = None


def _canonicalize_lock_path(path: str) -> str:
    """Normalize shorthand path aliases into canonical lock hierarchy prefixes."""
    parts = [p for p in path.strip().split(".") if p]
    if not parts:
        return ""
    head = parts[0]
    rest = parts[1:]
    if head in ("beats", "beat"):
        return ".".join(["beat", *rest])
    if head in ("shots", "shot"):
        return ".".join(["shot", *rest])
    if head in ("actor", "actors", "cast"):
        return ".".join(["cast", *rest])
    if head in ("prop", "props"):
        return ".".join(["stage", "prop", *rest])
    if head == "stage" and rest and rest[0] in ("prop", "props"):
        return ".".join(["stage", "prop", *rest[1:]])
    if head in ("camera_curve", "camera_curves"):
        return ".".join(["camera_curves", *rest])
    return ".".join(parts)


def _pose_lock_path(ov: dict[str, Any]) -> str:
    return f"pose.{ov['actor_id']}.{ov['joint']}@{int(ov['frame'])}"


def _filter_ops_with_aliases(
    ops: list[PatchOp],
    locks: list[LockEntry],
    project_data: dict[str, Any],
) -> tuple[list[PatchOp], list[str]]:
    """Filter locked PatchOps honoring both exact ``filter_locked_ops`` and canonical aliases."""
    if not locks:
        return list(ops), []

    direct_allowed, direct_skipped = filter_locked_ops(ops, locks)
    skipped_set = set(direct_skipped)
    norm_locks = [
        LockEntry(path=_canonicalize_lock_path(lk.path), reason=lk.reason, locked_by=lk.locked_by)
        for lk in locks
        if _canonicalize_lock_path(lk.path)
    ]

    overrides_list = project_data.get("manual_pose_overrides", [])
    allowed: list[PatchOp] = []
    skipped: list[str] = []

    for op in ops:
        if op.path in skipped_set and op not in direct_allowed:
            skipped.append(op.path)
            continue
        norm_path = _canonicalize_lock_path(op.path)
        norm_op = PatchOp(op=op.op, path=norm_path or op.path, value=op.value)
        norm_ok, _ = filter_locked_ops([norm_op], norm_locks)
        if not norm_ok:
            skipped.append(op.path)
            continue

        # Also protect manual_pose_overrides.<id_or_idx> when pose.<actor>.<joint>@<frame> is locked
        parts = op.path.strip().split(".")
        if parts[0] == "manual_pose_overrides" and len(parts) >= 2:
            target_ov = _find_list_item(overrides_list, parts[1])
            if target_ov is not None:
                plp = _pose_lock_path(target_ov)
                if is_path_locked(plp, locks):
                    skipped.append(op.path)
                    continue
        if (
            parts[0] == "manual_pose_overrides"
            and op.op == "add"
            and isinstance(op.value, dict)
            and {"actor_id", "joint", "frame"}.issubset(op.value.keys())
        ):
            plp = _pose_lock_path(op.value)
            if is_path_locked(plp, locks):
                skipped.append(op.path)
                continue

        allowed.append(op)

    return allowed, skipped


def _find_list_index(items: list[dict[str, Any]], key: str) -> int | None:
    for idx, item in enumerate(items):
        if isinstance(item, dict) and str(item.get("id", "")) == key:
            return idx
    if key.isdigit():
        idx = int(key)
        if 0 <= idx < len(items):
            return idx
    return None


def _find_list_item(items: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    idx = _find_list_index(items, key)
    return items[idx] if idx is not None else None


def _set_nested(container: Any, tokens: list[str], op_kind: str, value: Any) -> None:
    """Mutate a nested dict/list path in ``container``."""
    if not tokens:
        raise ValueError("Cannot apply nested patch with empty token list")

    cur = container
    for tok in tokens[:-1]:
        if isinstance(cur, list):
            idx = _find_list_index(cur, tok)
            if idx is None:
                raise KeyError(f"List item {tok!r} not found")
            cur = cur[idx]
        elif isinstance(cur, dict):
            if tok not in cur or cur[tok] is None:
                if op_kind in ("add", "set", "replace"):
                    cur[tok] = {}
                else:
                    raise KeyError(f"Key {tok!r} not found")
            cur = cur[tok]
        else:
            raise TypeError(f"Cannot traverse token {tok!r} on {type(cur).__name__}")

    leaf = tokens[-1]
    if isinstance(cur, list):
        if op_kind == "add" and leaf == "-":
            cur.append(copy.deepcopy(value))
            return
        idx = _find_list_index(cur, leaf)
        if op_kind == "remove":
            if idx is None:
                raise KeyError(f"List item {leaf!r} not found for remove")
            cur.pop(idx)
        elif op_kind == "add":
            if idx is None:
                item = copy.deepcopy(value)
                if isinstance(item, dict) and "id" not in item and not leaf.isdigit():
                    item["id"] = leaf
                cur.append(item)
            else:
                cur[idx] = copy.deepcopy(value)
        else:
            if idx is None:
                raise KeyError(f"List item {leaf!r} not found for {op_kind}")
            cur[idx] = copy.deepcopy(value)
    elif isinstance(cur, dict):
        if op_kind == "remove":
            if leaf not in cur:
                raise KeyError(f"Key {leaf!r} not found for remove")
            del cur[leaf]
        elif op_kind == "add" and isinstance(cur.get(leaf), list) and not isinstance(value, list):
            cur[leaf].append(copy.deepcopy(value))
        else:
            cur[leaf] = copy.deepcopy(value)
    else:
        raise TypeError(f"Cannot set leaf {leaf!r} on {type(cur).__name__}")


def _apply_single_op(data: dict[str, Any], op: PatchOp) -> None:
    """Apply one validated ``PatchOp`` to a serialized ``ProjectState`` dict."""
    parts = [p for p in op.path.strip().split(".") if p]
    if not parts:
        raise ValueError("Empty patch path")

    head = parts[0]
    rest = parts[1:]
    val = copy.deepcopy(op.value)

    # Shorthand: pose.<actor_id>.<joint>@<frame>[.<field>...]
    if head == "pose":
        overrides: list[dict[str, Any]] = data.setdefault("manual_pose_overrides", [])
        if not rest:
            if op.op == "add":
                overrides.append(val)
                return
            raise ValueError(f"Unsupported op {op.op!r} on root 'pose'")
        if len(rest) < 2:
            raise ValueError(f"Invalid pose path {op.path!r}; expected pose.<actor>.<joint>@<frame>")
        actor_id = rest[0]
        m = _POSE_KEY_RE.match(rest[1])
        if m is None:
            raise ValueError(f"Invalid pose joint@frame token {rest[1]!r} in {op.path!r}")
        joint = m.group(1)
        frame = int(m.group(2))
        sub = rest[2:]

        match_idx: int | None = None
        for idx, ov in enumerate(overrides):
            if ov.get("actor_id") == actor_id and ov.get("joint") == joint and int(ov.get("frame", -1)) == frame:
                match_idx = idx
                break

        if not sub:
            if op.op == "remove":
                if match_idx is None:
                    raise KeyError(f"Pose override {op.path!r} not found")
                overrides.pop(match_idx)
            else:
                if not isinstance(val, dict):
                    raise ValueError(f"Pose override value at {op.path!r} must be a dict")
                val.setdefault("id", f"pose_{actor_id}_{joint}_{frame}")
                val["actor_id"] = actor_id
                val["joint"] = joint
                val["frame"] = frame
                if match_idx is None:
                    overrides.append(val)
                else:
                    overrides[match_idx] = val
            return

        if match_idx is None:
            if op.op in ("add", "set"):
                new_ov: dict[str, Any] = {
                    "id": f"pose_{actor_id}_{joint}_{frame}",
                    "actor_id": actor_id,
                    "joint": joint,
                    "frame": frame,
                    "mode": "additive",
                }
                _set_nested(new_ov, sub, op.op, val)
                overrides.append(new_ov)
                return
            raise KeyError(f"Pose override {actor_id}.{joint}@{frame} not found")
        _set_nested(overrides[match_idx], sub, op.op, val)
        return

    # Collection root aliases
    if head in ("beat", "beats"):
        if not rest:
            if op.op == "add":
                data.setdefault("beats", []).append(val)
            else:
                data["beats"] = val
            return
        # Special alias: beat.<id>.clip -> resolution.clip_id (or full resolution dict)
        if len(rest) == 2 and rest[1] == "clip":
            b_item = _find_list_item(data.setdefault("beats", []), rest[0])
            if b_item is None:
                raise KeyError(f"Beat {rest[0]!r} not found")
            if op.op == "remove":
                b_item["resolution"] = None
            elif isinstance(val, dict):
                b_item["resolution"] = val
            else:
                res = b_item.get("resolution")
                if not isinstance(res, dict):
                    res = {"status": "manual", "score": 1.0, "candidates_top5": []}
                res["clip_id"] = val
                res["status"] = "manual"
                b_item["resolution"] = res
            return
        _set_nested(data, ["beats", *rest], op.op, val)
        return

    if head in ("shot", "shots"):
        if not rest:
            if op.op == "add":
                data.setdefault("shots", []).append(val)
            else:
                data["shots"] = val
            return
        _set_nested(data, ["shots", *rest], op.op, val)
        return

    if head in ("cast", "actor", "actors"):
        if not rest:
            if op.op == "add":
                data.setdefault("cast", []).append(val)
            else:
                data["cast"] = val
            return
        _set_nested(data, ["cast", *rest], op.op, val)
        return

    if head in ("prop", "props"):
        if not rest:
            if op.op == "add":
                data.setdefault("stage", {}).setdefault("props", []).append(val)
            else:
                data.setdefault("stage", {})["props"] = val
            return
        _set_nested(data, ["stage", "props", *rest], op.op, val)
        return

    if head == "stage" and rest and rest[0] in ("prop", "props"):
        sub = rest[1:]
        if not sub:
            if op.op == "add":
                data.setdefault("stage", {}).setdefault("props", []).append(val)
            else:
                data.setdefault("stage", {})["props"] = val
            return
        _set_nested(data, ["stage", "props", *sub], op.op, val)
        return

    if head in ("camera_curve", "camera_curves"):
        if not rest:
            data["camera_curves"] = val
            return
        _set_nested(data, ["camera_curves", *rest], op.op, val)
        return

    if head == "manual_pose_overrides" and not rest and op.op == "add":
        data.setdefault("manual_pose_overrides", []).append(val)
        return

    _set_nested(data, parts, op.op, val)


def _merge_frame_ranges(a: FrameRange | None, b: FrameRange | None) -> FrameRange | None:
    if a is None:
        return b
    if b is None:
        return a
    return FrameRange(start=min(a.start, b.start), end=max(a.end, b.end))


def _union_dirty(a: DirtySet, b: DirtySet) -> DirtySet:
    if a.full or b.full:
        return DirtySet(full=True, props_dirty=True, camera_dirty=True, qa_dirty=True)
    actors = sorted(set(a.actor_ids) | set(b.actor_ids))
    props = sorted(set(a.prop_ids) | set(b.prop_ids))
    props_dirty = a.props_dirty or b.props_dirty
    qa_dirty = a.qa_dirty or b.qa_dirty
    cam_dirty = a.camera_dirty or b.camera_dirty
    cam_only = cam_dirty and not actors and not props and not props_dirty and not qa_dirty
    return DirtySet(
        full=False,
        camera_only=cam_only,
        actor_ids=actors,
        prop_ids=props,
        frame_range=_merge_frame_ranges(a.frame_range, b.frame_range),
        props_dirty=props_dirty,
        camera_dirty=cam_dirty,
        qa_dirty=qa_dirty,
    )


def _expand_paired_actors(project: ProjectState, seed_actors: set[str]) -> list[str]:
    """Expand actor set to include coupled partners on shared paired beats."""
    out = set(seed_actors)
    changed = True
    while changed:
        changed = False
        for beat in project.beats:
            if beat.mode == "paired" and beat.attacker and beat.defender:
                if beat.attacker in out and beat.defender not in out:
                    out.add(beat.defender)
                    changed = True
                elif beat.defender in out and beat.attacker not in out:
                    out.add(beat.attacker)
                    changed = True
    valid = {a.id for a in project.cast}
    return sorted(aid for aid in out if aid in valid)


def _has_attached_prop_for_actors(project: ProjectState, actors: set[str]) -> bool:
    for prop in project.stage.props:
        if prop.mode != "dynamic":
            continue
        for ev in prop.prop_events:
            if ev.kind == "attach_socket" and ev.actor_id in actors:
                return True
    return False


def _classify_dirty(
    ops: list[PatchOp],
    before: ProjectState,
    after: ProjectState,
) -> DirtySet:
    """Compute minimal ``DirtySet`` between ``before`` and ``after`` for the applied ``ops``."""
    if (
        before.duration_frames != after.duration_frames
        or before.fps != after.fps
        or before.seed != after.seed
        or [a.id for a in before.cast] != [a.id for a in after.cast]
    ):
        return DirtySet(full=True, props_dirty=True, camera_dirty=True, qa_dirty=True)

    before_beats = {b.id: b for b in before.beats}
    after_beats = {b.id: b for b in after.beats}
    before_props = {p.id: p for p in before.stage.props}
    after_props = {p.id: p for p in after.stage.props}

    actor_ids: set[str] = set()
    prop_ids: set[str] = set()
    fr: FrameRange | None = None
    props_dirty = False
    qa_dirty = False
    camera_dirty = False
    non_camera_seen = False

    t_max = int(after.duration_frames)

    def _add_range(s: int, e: int) -> None:
        nonlocal fr
        cs = max(0, min(t_max - 1, s))
        ce = max(cs + 1, min(t_max, e))
        fr = _merge_frame_ranges(fr, FrameRange(start=cs, end=ce))

    for op in ops:
        parts = [p for p in op.path.strip().split(".") if p]
        if not parts:
            continue
        head = parts[0]

        if head in ("shot", "shots", "camera_curve", "camera_curves", "camera_rules"):
            camera_dirty = True
            continue

        if head in ("name", "source_prompt"):
            continue

        non_camera_seen = True

        if head in ("beat", "beats"):
            qa_dirty = True
            camera_dirty = True
            if len(parts) >= 2:
                bid = parts[1]
                bb = before_beats.get(bid)
                ab = after_beats.get(bid)
                for b_obj in (bb, ab):
                    if b_obj is not None:
                        for aid in (b_obj.actor_id, b_obj.attacker, b_obj.defender):
                            if aid:
                                actor_ids.add(aid)
                        _add_range(b_obj.frames.start - b_obj.blend_in_frames, t_max)
                if bb is None and ab is None:
                    return DirtySet(full=True, props_dirty=True, camera_dirty=True, qa_dirty=True)
            else:
                # Beat appended or replaced wholesale: inspect diff
                changed_ids = set(before_beats.keys()) ^ set(after_beats.keys())
                for bid in set(before_beats.keys()) & set(after_beats.keys()):
                    if before_beats[bid] != after_beats[bid]:
                        changed_ids.add(bid)
                for bid in changed_ids:
                    for b_obj in (before_beats.get(bid), after_beats.get(bid)):
                        if b_obj is not None:
                            for aid in (b_obj.actor_id, b_obj.attacker, b_obj.defender):
                                if aid:
                                    actor_ids.add(aid)
                            _add_range(b_obj.frames.start - b_obj.blend_in_frames, t_max)

        elif head in ("cast", "actor", "actors"):
            qa_dirty = True
            camera_dirty = True
            if len(parts) >= 2:
                actor_ids.add(parts[1])
            else:
                actor_ids.update(a.id for a in after.cast)
            _add_range(0, t_max)

        elif head in ("pose", "manual_pose_overrides"):
            # Pose overrides execute strictly after auto-QA; mark qa_dirty + camera_dirty only
            qa_dirty = True
            camera_dirty = True
            if head == "pose" and len(parts) >= 2:
                m = _POSE_KEY_RE.match(parts[2]) if len(parts) >= 3 else None
                if m is not None:
                    f_ov = int(m.group(2))
                    _add_range(f_ov - 10, f_ov + 11)

        elif head in ("prop", "props") or (head == "stage" and len(parts) >= 2 and parts[1] in ("prop", "props")):
            props_dirty = True
            qa_dirty = True
            camera_dirty = True
            pid = parts[1] if head in ("prop", "props") and len(parts) >= 2 else (
                parts[2] if head == "stage" and len(parts) >= 3 else None
            )
            if pid and (pid in before_props or pid in after_props):
                prop_ids.add(pid)
            else:
                prop_ids.update(set(before_props.keys()) | set(after_props.keys()))

        elif head == "stage":
            return DirtySet(full=True, props_dirty=True, camera_dirty=True, qa_dirty=True)

        else:
            return DirtySet(full=True, props_dirty=True, camera_dirty=True, qa_dirty=True)

    expanded_actors = _expand_paired_actors(after, actor_ids) if actor_ids else []
    if expanded_actors and _has_attached_prop_for_actors(after, set(expanded_actors)):
        props_dirty = True

    if not non_camera_seen and camera_dirty:
        return DirtySet(camera_only=True, camera_dirty=True)

    return DirtySet(
        full=False,
        camera_only=False,
        actor_ids=expanded_actors,
        prop_ids=sorted(prop_ids),
        frame_range=fr,
        props_dirty=props_dirty,
        camera_dirty=camera_dirty,
        qa_dirty=qa_dirty,
    )


def _restore_preserving_locks(
    current: ProjectState,
    target_data: dict[str, Any],
) -> ProjectState:
    """Restore a snapshot dict on Undo/Redo while strictly keeping active ``current.locks``."""
    restored = copy.deepcopy(target_data)
    restored["locks"] = [lk.model_dump(mode="python") for lk in current.locks]
    restored["rev"] = current.rev + 1

    # Also protect any item locked AFTER the undone edit was recorded
    cur_data = current.model_dump(mode="python")
    locks = list(current.locks)
    if locks:
        # Preserve locked beats
        cur_beats = {b["id"]: b for b in cur_data.get("beats", [])}
        new_beats: list[dict[str, Any]] = []
        seen_b: set[str] = set()
        for b in restored.get("beats", []):
            bid = b["id"]
            seen_b.add(bid)
            if is_path_locked(f"beat.{bid}", locks) and bid in cur_beats:
                new_beats.append(cur_beats[bid])
            else:
                new_beats.append(b)
        for bid, b in cur_beats.items():
            if bid not in seen_b and is_path_locked(f"beat.{bid}", locks):
                new_beats.append(b)
        restored["beats"] = new_beats

        # Preserve locked pose overrides
        cur_ovs = {_pose_lock_path(ov): ov for ov in cur_data.get("manual_pose_overrides", [])}
        new_ovs: list[dict[str, Any]] = []
        seen_p: set[str] = set()
        for ov in restored.get("manual_pose_overrides", []):
            pk = _pose_lock_path(ov)
            seen_p.add(pk)
            if is_path_locked(pk, locks) and pk in cur_ovs:
                new_ovs.append(cur_ovs[pk])
            else:
                new_ovs.append(ov)
        for pk, ov in cur_ovs.items():
            if pk not in seen_p and is_path_locked(pk, locks):
                new_ovs.append(ov)
        restored["manual_pose_overrides"] = new_ovs

        # Preserve locked props
        cur_props = {p["id"]: p for p in cur_data.get("stage", {}).get("props", [])}
        new_props: list[dict[str, Any]] = []
        seen_pr: set[str] = set()
        for pr in restored.get("stage", {}).get("props", []):
            pid = pr["id"]
            seen_pr.add(pid)
            if is_path_locked(f"stage.prop.{pid}", locks) and pid in cur_props:
                new_props.append(cur_props[pid])
            else:
                new_props.append(pr)
        for pid, pr in cur_props.items():
            if pid not in seen_pr and is_path_locked(f"stage.prop.{pid}", locks):
                new_props.append(pr)
        restored.setdefault("stage", {})["props"] = new_props

    return ProjectState.model_validate(restored)


class ProjectSession:
    """Single-source-of-truth transactional editing session with incremental dirty-track cache."""

    def __init__(
        self,
        project: ProjectState,
        store: MotionStore | None = None,
        cache: ClipCache | None = None,
        clips_override: dict[str, MotionClip] | None = None,
        pairs_override: dict[str, ClipPairRecord] | None = None,
    ) -> None:
        self.project: ProjectState = project.model_copy(deep=True)
        self.store: MotionStore | None = store
        self.cache: ClipCache = cache if cache is not None else ClipCache(max_items=256)
        self.clips_override: dict[str, MotionClip] = dict(clips_override or {})
        self.pairs_override: dict[str, ClipPairRecord] = dict(pairs_override or {})

        self._undo_stack: list[_UndoEntry] = []
        self._redo_stack: list[_UndoEntry] = []

        self.compile_counts: dict[str, int] = {
            "motion_runs": 0,
            "prop_runs": 0,
            "qa_runs": 0,
            "camera_runs": 0,
        }
        self.last_compiled_actor_ids: list[str] = []

        self._cached_pre_qa: CompiledActors | None = None
        self._cached_post_qa: CompiledActors | None = None
        self._cached_final: CompiledActors | None = None
        self._cached_prop_poses: np.ndarray | None = None
        self._cached_camera: np.ndarray | None = None
        self._cached_shot_idx: np.ndarray | None = None
        self._cached_qa_issues: list[QAIssue] = []
        self._cached_cam_issues: list[QAIssue] = []
        self._cached_bundle: CompiledBundle | None = None

        # Perform initial deterministic full compilation so baseline counts & QA are populated
        self._compile(DirtySet(full=True, props_dirty=True, camera_dirty=True, qa_dirty=True))

    @property
    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    @property
    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def _resolve_clips_and_pairs(self) -> tuple[dict[str, MotionClip], dict[str, ClipPairRecord]]:
        needed_clips: set[str] = set()
        needed_pairs: set[str] = set()
        for beat in self.project.beats:
            res = beat.resolution
            if res is None:
                continue
            if res.clip_id:
                needed_clips.add(res.clip_id)
            if res.partner_clip_id:
                needed_clips.add(res.partner_clip_id)
            if res.pair_id:
                needed_pairs.add(res.pair_id)

        pairs: dict[str, ClipPairRecord] = dict(self.pairs_override)
        if self.store is not None:
            for pid in needed_pairs:
                if pid not in pairs:
                    rec = self.store.get_pair(pid)
                    if rec is not None:
                        pairs[pid] = rec
            for pr in pairs.values():
                needed_clips.add(pr.attacker_clip_id)
                needed_clips.add(pr.defender_clip_id)

        clips: dict[str, MotionClip] = {}
        for cid in needed_clips:
            if cid in self.clips_override:
                clips[cid] = self.clips_override[cid]
                continue
            cached = self.cache.get(cid)
            if cached is not None:
                clips[cid] = cached
                continue
            if self.store is not None:
                rec = self.store.get_clip(cid)
                if rec is not None:
                    fpath = Path(rec.file_path)
                    if not fpath.is_absolute() and not fpath.is_file():
                        db_path = getattr(self.store, "db_path", None)
                        if db_path is not None:
                            rel_cand = Path(db_path).parent / fpath
                            if rel_cand.is_file():
                                fpath = rel_cand
                    if fpath.is_file():
                        clip = load_clip(fpath)
                        self.cache.put(cid, clip)
                        clips[cid] = clip
        return clips, pairs

    def _snapshot_data(self, proj: ProjectState) -> dict[str, Any]:
        return proj.model_dump(mode="python")

    def _compile(self, dirty: DirtySet) -> CompiledBundle:
        """Execute strict spec pipeline order incrementally based on ``dirty``."""
        t_len = int(self.project.duration_frames)
        actor_ids = [a.id for a in self.project.cast]
        prop_ids = [p.id for p in self.project.stage.props]

        need_full = (
            dirty.full
            or self._cached_pre_qa is None
            or self._cached_post_qa is None
            or self._cached_final is None
            or self._cached_prop_poses is None
            or self._cached_camera is None
            or self._cached_shot_idx is None
            or self._cached_pre_qa.actor_ids != actor_ids
        )

        # Fast path: camera-only edit -> ZERO motion/prop/QA recomputation!
        if not need_full and dirty.camera_only:
            assert self._cached_final is not None
            assert self._cached_prop_poses is not None
            cam, sidx, cam_issues = solve_camera_tracks(
                self.project,
                self._cached_final.world_pos,
                self._cached_prop_poses,
                self._cached_final.hit_impulses,
            )
            self.compile_counts["camera_runs"] += 1
            self._cached_camera = cam
            self._cached_shot_idx = sidx
            self._cached_cam_issues = cam_issues
            return self._assemble_bundle(actor_ids, prop_ids, t_len)

        # Step 1: Motion compilation (full or scoped to dirty.actor_ids + paired partners)
        run_motion = need_full or bool(dirty.actor_ids)
        if run_motion:
            clips, pairs = self._resolve_clips_and_pairs()
            if need_full or self._cached_pre_qa is None:
                pre_qa = compile_actor_tracks(self.project, clips, pairs, actor_ids=None)
                self.last_compiled_actor_ids = list(pre_qa.actor_ids)
            else:
                scoped_ids = _expand_paired_actors(self.project, set(dirty.actor_ids))
                partial = compile_actor_tracks(self.project, clips, pairs, actor_ids=scoped_ids)
                self.last_compiled_actor_ids = list(partial.actor_ids)
                pre_qa = self._cached_pre_qa.copy()
                for aid in partial.actor_ids:
                    pre_qa.root_pos[aid] = partial.root_pos[aid]
                    pre_qa.delta_rot[aid] = partial.delta_rot[aid]
                    pre_qa.world_pos[aid] = partial.world_pos[aid]
                    pre_qa.world_rot[aid] = partial.world_rot[aid]
                    pre_qa.foot_contact[aid] = partial.foot_contact[aid]
                    pre_qa.height_scales[aid] = partial.height_scales[aid]
                    if partial.finger_rot is not None and aid in partial.finger_rot:
                        if pre_qa.finger_rot is None:
                            pre_qa.finger_rot = {}
                        pre_qa.finger_rot[aid] = partial.finger_rot[aid]

                # Rebuild hit_impulses, contact_events, and compiler issues cleanly
                scoped_set = set(partial.actor_ids)
                pre_qa.issues = [
                    iss for iss in pre_qa.issues if iss.actor_id not in scoped_set
                ] + list(partial.issues)
                pre_qa.contact_events = [
                    ev
                    for ev in pre_qa.contact_events
                    if ev.get("attacker") not in scoped_set and ev.get("defender") not in scoped_set
                ] + list(partial.contact_events)
                imp = np.zeros((t_len,), dtype=np.float32)
                for beat in self.project.beats:
                    if beat.contact is not None and 0 <= beat.contact.hit_frame < t_len:
                        imp[beat.contact.hit_frame] = max(
                            float(imp[beat.contact.hit_frame]), float(beat.contact.impulse_shake)
                        )
                pre_qa.hit_impulses = imp

            self._cached_pre_qa = pre_qa
            self.compile_counts["motion_runs"] += 1

        assert self._cached_pre_qa is not None

        # Step 2: Dynamic cuboid props
        run_props = (
            need_full
            or dirty.props_dirty
            or self._cached_prop_poses is None
            or self._cached_prop_poses.shape != (len(prop_ids), t_len, 7)
        )
        if run_props:
            self._cached_prop_poses = solve_dynamic_props(
                self.project.stage.props,
                self._cached_pre_qa.world_pos,
                self._cached_pre_qa.world_rot,
                num_frames=t_len,
                fps=int(self.project.fps),
                floor_y=float(self.project.stage.floor_y),
            )
            self.compile_counts["prop_runs"] += 1

        assert self._cached_prop_poses is not None

        # Step 3: Automatic kinematic QA fixes (ONLY re-run when motion or props changed!)
        run_auto_qa = need_full or run_motion or run_props or self._cached_post_qa is None
        if run_auto_qa:
            post_qa = self._cached_pre_qa.copy()
            run_kinematic_qa(
                self.project,
                post_qa,
                self._cached_prop_poses,
                mutate=True,
                floor_y=float(self.project.stage.floor_y),
            )
            self._cached_post_qa = post_qa
            self.compile_counts["qa_runs"] += 1

        assert self._cached_post_qa is not None

        # Step 4: Manual pose overrides STRICTLY AFTER auto-QA (never silently overwritten!)
        # Step 5: Read-only QA re-check
        run_overrides_and_check = run_auto_qa or dirty.qa_dirty or self._cached_final is None
        if run_overrides_and_check:
            final_actors = self._cached_post_qa.copy()
            apply_manual_pose_overrides(final_actors, self.project.manual_pose_overrides, t_len)
            recheck_issues = run_kinematic_qa(
                self.project,
                final_actors,
                self._cached_prop_poses,
                mutate=False,
                floor_y=float(self.project.stage.floor_y),
            )
            self._cached_final = final_actors
            self._cached_qa_issues = [*self._cached_pre_qa.issues, *recheck_issues]

        assert self._cached_final is not None

        # Step 6: Constrained camera solver
        if need_full or dirty.camera_dirty or run_overrides_and_check or self._cached_camera is None:
            cam, sidx, cam_issues = solve_camera_tracks(
                self.project,
                self._cached_final.world_pos,
                self._cached_prop_poses,
                self._cached_final.hit_impulses,
            )
            self.compile_counts["camera_runs"] += 1
            self._cached_camera = cam
            self._cached_shot_idx = sidx
            self._cached_cam_issues = cam_issues

        return self._assemble_bundle(actor_ids, prop_ids, t_len)

    def _assemble_bundle(
        self,
        actor_ids: list[str],
        prop_ids: list[str],
        t_len: int,
    ) -> CompiledBundle:
        assert self._cached_final is not None
        assert self._cached_prop_poses is not None
        assert self._cached_camera is not None
        assert self._cached_shot_idx is not None

        n_act = len(actor_ids)
        if n_act > 0:
            root_pos = np.stack([self._cached_final.root_pos[aid] for aid in actor_ids], axis=0).astype(
                np.float32, copy=False
            )
            delta_rot = np.stack([self._cached_final.delta_rot[aid] for aid in actor_ids], axis=0).astype(
                np.float32, copy=False
            )
            world_pos = np.stack([self._cached_final.world_pos[aid] for aid in actor_ids], axis=0).astype(
                np.float32, copy=False
            )
            if self._cached_final.finger_rot is not None and all(
                aid in self._cached_final.finger_rot for aid in actor_ids
            ):
                finger_rot: np.ndarray | None = np.stack(
                    [self._cached_final.finger_rot[aid] for aid in actor_ids], axis=0
                ).astype(np.float32, copy=False)
            else:
                finger_rot = None
        else:
            root_pos = np.zeros((0, t_len, 3), dtype=np.float32)
            delta_rot = np.zeros((0, t_len, 22, 4), dtype=np.float32)
            world_pos = np.zeros((0, t_len, 22, 3), dtype=np.float32)
            finger_rot = None

        all_issues = [*self._cached_qa_issues, *self._cached_cam_issues]
        bundle = CompiledBundle(
            duration_frames=t_len,
            actor_ids=list(actor_ids),
            root_pos=np.ascontiguousarray(root_pos),
            delta_rot_xyzw=np.ascontiguousarray(delta_rot),
            world_joint_pos=np.ascontiguousarray(world_pos),
            finger_rot_xyzw=np.ascontiguousarray(finger_rot) if finger_rot is not None else None,
            prop_ids=list(prop_ids),
            prop_pose=np.ascontiguousarray(self._cached_prop_poses.astype(np.float32, copy=False)),
            camera=np.ascontiguousarray(self._cached_camera.astype(np.float32, copy=False)),
            shot_idx=np.ascontiguousarray(self._cached_shot_idx.astype(np.uint16, copy=False)),
            qa_issues=all_issues,
        )
        self._cached_bundle = bundle
        return bundle

    def apply_command(self, cmd: Command) -> ApplyResult:
        """Apply an atomic ``Command`` with optimistic ``base_rev`` check, locks, and Undo/Redo."""
        if cmd.base_rev is not None and int(cmd.base_rev) != int(self.project.rev):
            raise RevConflictError(expected_rev=int(cmd.base_rev), actual_rev=int(self.project.rev))

        before_proj = self.project
        before_data = self._snapshot_data(before_proj)

        allowed_ops, skipped_locked = _filter_ops_with_aliases(
            list(cmd.ops), list(before_proj.locks), before_data
        )
        if not allowed_ops:
            all_issues = [*self._cached_qa_issues, *self._cached_cam_issues]
            return ApplyResult(
                rev=int(self.project.rev),
                dirty=DirtySet(),
                skipped_locked=skipped_locked,
                qa_issues=all_issues,
                diff_summary=[],
            )

        candidate_data = copy.deepcopy(before_data)
        diff_summary: list[str] = []
        for op in allowed_ops:
            _apply_single_op(candidate_data, op)
            diff_summary.append(f"{op.op} {op.path}")

        candidate_data["rev"] = int(before_proj.rev) + 1
        # Validate atomically BEFORE mutating self.project or Undo stack
        after_proj = ProjectState.model_validate(candidate_data)
        after_data = self._snapshot_data(after_proj)

        dirty = _classify_dirty(allowed_ops, before_proj, after_proj)

        # Coalesce consecutive edits sharing a non-empty coalesce_key into 1 Undo step
        ckey = cmd.coalesce_key.strip() if cmd.coalesce_key else None
        if ckey and self._undo_stack and self._undo_stack[-1].coalesce_key == ckey:
            top = self._undo_stack[-1]
            top.after_data = after_data
            top.dirty = _union_dirty(top.dirty, dirty)
            if cmd.reason:
                top.reason = cmd.reason
        else:
            self._undo_stack.append(
                _UndoEntry(
                    before_data=before_data,
                    after_data=after_data,
                    dirty=dirty,
                    reason=cmd.reason,
                    coalesce_key=ckey,
                )
            )
            if len(self._undo_stack) > MAX_UNDO_STEPS:
                self._undo_stack.pop(0)

        self._redo_stack.clear()
        self.project = after_proj

        if dirty.full or dirty.camera_only or dirty.actor_ids or dirty.props_dirty or dirty.qa_dirty or dirty.camera_dirty:
            bundle = self._compile(dirty)
            qa_out = bundle.qa_issues
        else:
            qa_out = [*self._cached_qa_issues, *self._cached_cam_issues]

        return ApplyResult(
            rev=int(self.project.rev),
            dirty=dirty,
            skipped_locked=skipped_locked,
            qa_issues=qa_out,
            diff_summary=diff_summary,
        )

    def undo(self) -> ApplyResult:
        """Revert the latest Undo entry while preserving active path locks."""
        if not self._undo_stack:
            return ApplyResult(
                rev=int(self.project.rev),
                dirty=DirtySet(),
                skipped_locked=[],
                qa_issues=[*self._cached_qa_issues, *self._cached_cam_issues],
                diff_summary=[],
            )
        entry = self._undo_stack.pop()
        self._redo_stack.append(entry)
        self.project = _restore_preserving_locks(self.project, entry.before_data)
        bundle = self._compile(entry.dirty)
        return ApplyResult(
            rev=int(self.project.rev),
            dirty=entry.dirty,
            skipped_locked=[],
            qa_issues=bundle.qa_issues,
            diff_summary=[f"undo: {entry.reason or 'command'}"],
        )

    def redo(self) -> ApplyResult:
        """Re-apply the latest undone entry while preserving active path locks."""
        if not self._redo_stack:
            return ApplyResult(
                rev=int(self.project.rev),
                dirty=DirtySet(),
                skipped_locked=[],
                qa_issues=[*self._cached_qa_issues, *self._cached_cam_issues],
                diff_summary=[],
            )
        entry = self._redo_stack.pop()
        self._undo_stack.append(entry)
        self.project = _restore_preserving_locks(self.project, entry.after_data)
        bundle = self._compile(entry.dirty)
        return ApplyResult(
            rev=int(self.project.rev),
            dirty=entry.dirty,
            skipped_locked=[],
            qa_issues=bundle.qa_issues,
            diff_summary=[f"redo: {entry.reason or 'command'}"],
        )

    def set_lock(
        self,
        paths: list[str],
        locked: bool,
        locked_by: Literal["user", "mcp", "system"] = "user",
        reason: str = "",
    ) -> ApplyResult:
        """Add or remove explicit path locks (persists deterministically across Undo/Redo)."""
        existing = {lk.path: lk for lk in self.project.locks}
        diff: list[str] = []
        for raw_p in paths:
            p = raw_p.strip()
            if not p:
                continue
            if locked:
                if p not in existing:
                    existing[p] = LockEntry(path=p, locked_by=locked_by, reason=reason)
                    diff.append(f"lock {p}")
            else:
                if p in existing:
                    del existing[p]
                    diff.append(f"unlock {p}")

        if diff:
            self.project.locks = list(existing.values())
            self.project.rev = int(self.project.rev) + 1

        return ApplyResult(
            rev=int(self.project.rev),
            dirty=DirtySet(),
            skipped_locked=[],
            qa_issues=[*self._cached_qa_issues, *self._cached_cam_issues],
            diff_summary=diff,
        )

    def validate(self, frame_range: FrameRange | None = None) -> list[QAIssue]:
        """Run read-only QA validation across the compiled scene (optionally filtered to ``frame_range``)."""
        bundle = self.get_compiled_frame_bundle()
        issues = list(bundle.qa_issues)
        if frame_range is None:
            return issues
        return [iss for iss in issues if frame_range.start <= iss.frame < frame_range.end]

    def get_compiled_frame_bundle(self, dirty: DirtySet | None = None) -> CompiledBundle:
        """Return cached ``CompiledBundle``, or perform incremental recompile if ``dirty`` is specified."""
        if dirty is not None:
            return self._compile(dirty)
        if self._cached_bundle is None:
            return self._compile(DirtySet(full=True, props_dirty=True, camera_dirty=True, qa_dirty=True))
        return self._cached_bundle
