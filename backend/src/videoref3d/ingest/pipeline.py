"""Offline large-scale native motion directory streaming ingestion pipeline."""

from __future__ import annotations

import hashlib
import logging
import re
from collections import defaultdict
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from videoref3d.ingest.captioner import rule_caption_clip
from videoref3d.ingest.extractors import (
    NativeBvhExtractor,
    NativeGltfExtractor,
    extract_npz_auto,
)
from videoref3d.ingest.features import extract_kinematic_features
from videoref3d.ingest.pairing import (
    _extract_stem_role,
    _match_record_ref,
    _parse_pairs_yaml,
    detect_pairs,
)
from videoref3d.motions.clip_io import MotionClip, load_clip, save_clip
from videoref3d.motions.retarget import (
    RigProfile,
    detect_rig_profile,
    load_rig_profiles,
    retarget_raw_motion,
)
from videoref3d.motions.store import ClipRecord, MotionStore
from videoref3d.schema.constants import FPS

_NATIVE_EXTS: frozenset[str] = frozenset({".bvh", ".glb", ".gltf", ".npz"})
_UNSUPPORTED_EXTS: frozenset[str] = frozenset({".fbx"})
_SUPPORTED_PAIR_RULES: frozenset[str] = frozenset({"auto", "manual", "none"})
_BATCH_SIZE: int = 64
_LOGGER = logging.getLogger(__name__)

# Per-process cache so ProcessPoolExecutor workers load rig_profiles JSON once.
_PROFILES_CACHE: dict[str | None, dict[str, RigProfile]] = {}


def _get_profiles(profiles_dir: Path | None) -> dict[str, RigProfile]:
    key = str(profiles_dir.resolve()) if profiles_dir is not None else None
    cached = _PROFILES_CACHE.get(key)
    if cached is None:
        cached = load_rig_profiles(profiles_dir)
        _PROFILES_CACHE[key] = cached
    return cached


@dataclass
class IngestSummary:
    """Aggregate report returned by :func:`ingest_directory`."""

    total_files: int = 0
    ingested_clips: int = 0
    skipped_existing: int = 0
    skipped_unsupported: int = 0
    skipped_poses: int = 0
    pairs_created: int = 0
    errors: list[dict[str, Any]] = field(default_factory=list)
    clip_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _FileTask:
    file_path: Path
    file_sha256: str
    rel_file: str
    rel_dir: str
    lib_root: Path
    precision: Literal["fp16", "fp32"]
    profiles_dir: Path | None
    force: bool
    include_poses: bool
    existing_for_sha: frozenset[tuple[str, int]]


@dataclass
class _FileResult:
    records: list[ClipRecord] = field(default_factory=list)
    runs: list[tuple[str, str, int, str, str]] = field(default_factory=list)
    errors: list[tuple[str, str, str, int]] = field(default_factory=list)
    skipped_existing: int = 0
    skipped_poses: int = 0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _slugify(value: str, max_len: int = 40) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return cleaned[:max_len] or "clip"


def _make_clip_id(
    file_path: Path,
    file_sha256: str,
    action_name: str,
    armature_index: int,
    has_multi_armature: bool,
) -> str:
    stem_slug = _slugify(file_path.stem, max_len=36)
    act_slug = _slugify(action_name, max_len=28)
    parts = [stem_slug]
    if act_slug and act_slug not in (stem_slug, "default"):
        parts.append(act_slug)
    if has_multi_armature or armature_index > 0:
        parts.append(f"a{armature_index}")
    parts.append(file_sha256[:8])
    cid = "_".join(parts)
    if len(cid) < 2:
        cid = f"c_{cid}"
    return cid


def _clip_prefix(clip_id: str) -> str:
    alnum = re.sub(r"[^a-z0-9]", "", clip_id.lower())
    return alnum[:2] if len(alnum) >= 2 else (alnum.ljust(2, "x") if alnum else "xx")


def _is_hidden_relative(path: Path, root: Path) -> bool:
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        parts = path.parts
    return any(p.startswith(".") for p in parts)


def _discover_files(source_dir: Path) -> tuple[list[Path], int]:
    """Return ``(sorted_native_files, skipped_unsupported_count)`` under ``source_dir``."""
    native_files: list[Path] = []
    skipped_unsupported = 0
    for path in sorted(source_dir.rglob("*")):
        if not path.is_file():
            continue
        if _is_hidden_relative(path, source_dir):
            continue
        low_name = path.name.lower()
        if low_name.endswith(".vrefclip.npz"):
            continue
        ext = path.suffix.lower()
        if ext in _UNSUPPORTED_EXTS:
            skipped_unsupported += 1
        elif ext in _NATIVE_EXTS:
            native_files.append(path)
    return native_files, skipped_unsupported


def _sanitize_json_metadata(raw_meta: Mapping[str, Any]) -> dict[str, Any]:
    """Copy metadata omitting non-JSON-serializable numpy arrays such as ``source_foot_contacts``."""
    out: dict[str, Any] = {}
    for k, v in raw_meta.items():
        if k == "source_foot_contacts" or isinstance(v, np.ndarray):
            continue
        out[k] = v
    return out


def _process_single_file(task: _FileTask) -> _FileResult:
    """Picklable per-file worker: extract -> pose filter -> retarget -> features -> caption -> save."""
    result = _FileResult()
    fp = task.file_path
    ext = fp.suffix.lower()

    try:
        if ext == ".bvh":
            raw_motions = NativeBvhExtractor().extract_file(fp)
        elif ext in (".glb", ".gltf"):
            raw_motions = NativeGltfExtractor(sample_fps=FPS).extract_file(fp)
        elif ext == ".npz":
            raw_motions = extract_npz_auto(fp)
        else:  # pragma: no cover
            return result
    except Exception as exc:  # noqa: BLE001
        result.errors.append((task.rel_file, str(exc), "", 0))
        return result

    profiles = _get_profiles(task.profiles_dir)

    # Count distinct armature indices per action name inside this file
    arm_counts: dict[str, set[int]] = {}
    for rm in raw_motions:
        arm_counts.setdefault(rm.name, set()).add(int(rm.armature_index))

    seen_local_ids: set[str] = set()
    existing_slugs = {(_slugify(act), arm) for act, arm in task.existing_for_sha}
    for rm in raw_motions:
        action_name = rm.name or fp.stem
        arm_idx = int(rm.armature_index)

        if not task.force and (
            (action_name, arm_idx) in task.existing_for_sha
            or (_slugify(action_name), arm_idx) in existing_slugs
        ):
            result.skipped_existing += 1
            continue

        soma_meta = rm.metadata.get("soma77_meta")
        is_pose_flag = bool(soma_meta.get("is_pose", False)) if isinstance(soma_meta, Mapping) else False
        raw_num_frames = int(rm.local_rot_xyzw.shape[0])
        if not task.include_poses and (is_pose_flag or raw_num_frames < 2):
            result.skipped_poses += 1
            continue

        try:
            profile = detect_rig_profile(rm.bone_names, profiles)
            has_multi_arm = len(arm_counts.get(rm.name, ())) > 1
            clip_id = _make_clip_id(fp, task.file_sha256, action_name, arm_idx, has_multi_arm)
            if clip_id in seen_local_ids:
                suffix = 2
                while f"{clip_id}_{suffix}" in seen_local_ids:
                    suffix += 1
                clip_id = f"{clip_id}_{suffix}"
            seen_local_ids.add(clip_id)

            clip = retarget_raw_motion(
                rm,
                profile,
                target_fps=FPS,
                clip_id=clip_id,
            )
            features = extract_kinematic_features(clip)
            caption_filename = fp.name
            if action_name.lower() not in (fp.stem.lower(), "default"):
                caption_filename = f"{fp.stem}_{action_name}{fp.suffix}"
            caption = rule_caption_clip(
                caption_filename,
                task.rel_dir,
                features,
                extra_meta=rm.metadata,
            )
            clip.hand_pose = str(caption.get("hand_pose", "relaxed"))

            resolved_motion_type: Literal["root_motion", "in_place"] = (
                "root_motion"
                if str(caption.get("motion_type") or features["motion_type"]) == "root_motion"
                else "in_place"
            )
            is_loopable = bool(features["is_loopable"])

            meta = _sanitize_json_metadata(rm.metadata)
            meta.update(
                {
                    "action_name": action_name,
                    "armature_index": arm_idx,
                    "source_file": fp.name,
                    "source_path": str(fp.resolve()),
                    "rel_file": task.rel_file,
                    "rel_dir": task.rel_dir,
                    "file_sha256": task.file_sha256,
                    "rig_profile": profile.name,
                    "motion_type": resolved_motion_type,
                    "is_loopable": is_loopable,
                    "displacement_xz_vec": list(features["displacement_xz"]),
                    "strike_candidates_detail": features["strike_candidates"],
                    "limb": caption["limb"],
                    "height_level": caption["height_level"],
                    "intensity": caption["intensity"],
                    "role": caption["role"],
                }
            )
            clip.metadata = meta

            prefix = _clip_prefix(clip_id)
            rel_clip_path = Path("clips") / prefix / f"{clip_id}.vrefclip.npz"
            save_clip(clip, task.lib_root / rel_clip_path, precision=task.precision)

            rec = ClipRecord(
                clip_id=clip_id,
                title=str(caption["title"]),
                category=str(caption["category"]),
                file_path=rel_clip_path.as_posix(),
                duration_frames=int(features["duration_frames"]),
                fps=clip.fps,
                motion_type=resolved_motion_type,
                displacement_xz=float(features["displacement_m"]),
                delta_yaw_deg=float(features["delta_yaw_deg"]),
                is_loopable=is_loopable,
                has_airtime=bool(features["has_airtime"]),
                source_hip_height_m=clip.source_hip_height_m,
                source_height_m=clip.source_height_m,
                hand_pose=clip.hand_pose,
                tags=[str(t) for t in caption["tags"]],
                summary_en=str(caption["summary_en"]),
                summary_zh=str(caption["summary_zh"]),
                strike_candidates=[int(c["frame"]) for c in features["strike_candidates"]],
                quality_flags=[str(q) for q in features["quality_flags"]],
                source_file=task.rel_file,
                rig_profile=profile.name,
                entry_feat_bytes=(
                    clip.entry_feat.astype(np.float16).tobytes()
                    if clip.entry_feat is not None
                    else None
                ),
                exit_feat_bytes=(
                    clip.exit_feat.astype(np.float16).tobytes()
                    if clip.exit_feat is not None
                    else None
                ),
                metadata=meta,
            )
            result.records.append(rec)
            result.runs.append((task.file_sha256, action_name, arm_idx, clip_id, task.rel_file))
        except Exception as exc:  # noqa: BLE001
            result.errors.append((task.rel_file, str(exc), action_name, arm_idx))

    return result


def _collect_pair_candidate_ids(
    all_records: list[ClipRecord],
    pairs_yaml: Path | None,
    *,
    allow_auto: bool,
) -> set[str]:
    """Identify only clip IDs eligible for pairing so ``detect_pairs`` lazy-loads minimally."""
    candidate_ids: set[str] = set()

    # 1. Explicit pairs.yaml manifest entries
    if pairs_yaml is not None and Path(pairs_yaml).is_file():
        for entry in _parse_pairs_yaml(Path(pairs_yaml)):
            atk_ref = str(entry.get("attacker_clip_id") or entry.get("attacker") or "")
            dfn_ref = str(entry.get("defender_clip_id") or entry.get("defender") or "")
            atk = _match_record_ref(atk_ref, all_records)
            dfn = _match_record_ref(dfn_ref, all_records)
            if atk is not None and dfn is not None and atk.clip_id != dfn.clip_id:
                candidate_ids.add(atk.clip_id)
                candidate_ids.add(dfn.clip_id)

    if not allow_auto:
        return candidate_ids

    # 2. Multi-armature single-file groups
    multi_groups: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
    for rec in all_records:
        src_key = str(rec.metadata.get("source_path") or rec.source_file or "").strip()
        if not src_key:
            continue
        act_name = str(rec.metadata.get("action_name") or "").strip()
        arm_idx = int(rec.metadata.get("armature_index", 0))
        multi_groups[(src_key, act_name)].append((arm_idx, rec.clip_id))
    for items in multi_groups.values():
        if len({arm_idx for arm_idx, _ in items}) >= 2:
            for _, cid in items:
                candidate_ids.add(cid)

    # 3. Filename suffix/prefix regex buckets having both attacker and defender
    file_buckets: dict[tuple[str, str, str, str], dict[str, list[str]]] = defaultdict(
        lambda: {"atk": [], "def": []}
    )
    for rec in all_records:
        src_name = Path(rec.source_file).name if rec.source_file else rec.clip_id
        stem = Path(src_name).stem
        parsed = _extract_stem_role(stem)
        if parsed is None:
            continue
        rule_name, base_key, role = parsed
        rel_dir = str(rec.metadata.get("rel_dir", "")).strip().lower()
        act = str(rec.metadata.get("action_name", "")).strip()
        act_scope = "" if not act or act.lower() in (stem.lower(), "default") else act.lower()
        file_buckets[(rel_dir, rule_name, base_key, act_scope)][role].append(rec.clip_id)
    for bucket in file_buckets.values():
        if bucket["atk"] and bucket["def"]:
            candidate_ids.update(bucket["atk"])
            candidate_ids.update(bucket["def"])

    return candidate_ids


def ingest_directory(
    source_dir: Path,
    lib_dir: Path,
    *,
    precision: str = "fp16",
    pair_rules: str = "auto",
    pairs_yaml: Path | None = None,
    profiles_dir: Path | None = None,
    force: bool = False,
    workers: int = 1,
    include_poses: bool = False,
) -> IngestSummary:
    """Recursively ingest native NPZ/BVH/GLB/glTF files into a canonical motion library.

    - Silently skips legacy ``.fbx`` files and counts them under ``summary.skipped_unsupported``.
    - Deduplicates incrementally by ``(file_sha256, action_name, armature_index)`` via
      ``MotionStore.list_ingest_keys`` / ``MotionStore.record_ingest_runs`` unless ``force=True``.
    - Filters 1-frame static poses (``soma77_meta.is_pose`` or ``num_frames < 2``) unless
      ``include_poses=True``, counting skipped clips under ``summary.skipped_poses``.
    - Streams batches of 64 files through in-process execution (``workers <= 1``) or
      ``ProcessPoolExecutor(max_workers=workers)``, committing each batch in a single SQLite
      transaction without holding all ``MotionClip`` payloads in memory.
    - Lazy-loads only candidate pair clips from disk for ``detect_pairs``.
    """
    if precision not in ("fp16", "fp32"):
        raise ValueError(f"Unsupported precision {precision!r}; expected 'fp16' or 'fp32'")
    if pair_rules not in _SUPPORTED_PAIR_RULES:
        raise ValueError(f"Unsupported pair_rules {pair_rules!r}; expected one of {sorted(_SUPPORTED_PAIR_RULES)}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")

    prec_lit: Literal["fp16", "fp32"] = "fp32" if precision == "fp32" else "fp16"
    src_root = Path(source_dir)
    lib_root = Path(lib_dir)
    if not src_root.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src_root}")

    lib_root.mkdir(parents=True, exist_ok=True)
    (lib_root / "clips").mkdir(parents=True, exist_ok=True)

    # Validate rig profiles eagerly before starting worker pool
    _get_profiles(profiles_dir)

    native_files, skipped_unsupported = _discover_files(src_root)
    summary = IngestSummary(
        total_files=len(native_files) + skipped_unsupported,
        skipped_unsupported=skipped_unsupported,
    )

    if not native_files:
        with MotionStore(lib_root / "index.sqlite"):
            pass
        return summary

    with MotionStore(lib_root / "index.sqlite") as store:

        def _record_error(
            source_file: str,
            message: str,
            action_name: str = "",
            armature_index: int = 0,
        ) -> None:
            store.record_ingest_error(
                source_file=source_file,
                error_message=message,
                action_name=action_name,
                armature_index=armature_index,
            )
            summary.errors.append(
                {
                    "source_file": source_file,
                    "action_name": action_name,
                    "armature_index": armature_index,
                    "error": message,
                }
            )

        existing_keys: set[tuple[str, str, int]] = set() if force else store.list_ingest_keys()
        existing_by_sha: dict[str, set[tuple[str, int]]] = {}
        for sha, act, arm in existing_keys:
            existing_by_sha.setdefault(sha, set()).add((act, arm))

        use_pool = workers > 1 and len(native_files) > 1
        executor: ProcessPoolExecutor | None = (
            ProcessPoolExecutor(max_workers=workers) if use_pool else None
        )

        try:
            pending_files: list[Path] = list(native_files)
            while pending_files:
                batch_files = pending_files[:_BATCH_SIZE]
                pending_files = pending_files[_BATCH_SIZE:]
                deferred_files: list[Path] = []
                batch_tasks: list[_FileTask] = []
                in_flight_targets: set[tuple[str, str]] = set()

                for fp in batch_files:
                    rel_file = fp.relative_to(src_root).as_posix()
                    rel_dir = fp.parent.relative_to(src_root).as_posix()
                    if rel_dir == ".":
                        rel_dir = ""

                    try:
                        file_sha = _sha256_file(fp)
                    except OSError as exc:
                        _record_error(rel_file, str(exc))
                        continue

                    sha_entries = existing_by_sha.get(file_sha, set())
                    stem_slug = _slugify(fp.stem)
                    if not force and fp.suffix.lower() == ".npz":
                        matched = sum(
                            1
                            for act, arm in sha_entries
                            if arm == 0 and (act == fp.stem or _slugify(act) == stem_slug)
                        )
                        if matched > 0:
                            summary.skipped_existing += matched
                            continue

                    target_key = (file_sha, stem_slug)
                    if target_key in in_flight_targets:
                        deferred_files.append(fp)
                        continue
                    in_flight_targets.add(target_key)

                    batch_tasks.append(
                        _FileTask(
                            file_path=fp,
                            file_sha256=file_sha,
                            rel_file=rel_file,
                            rel_dir=rel_dir,
                            lib_root=lib_root,
                            precision=prec_lit,
                            profiles_dir=profiles_dir,
                            force=force,
                            include_poses=include_poses,
                            existing_for_sha=frozenset(sha_entries),
                        )
                    )

                if not batch_tasks:
                    if deferred_files:
                        pending_files = deferred_files + pending_files
                    continue

                batch_results: list[tuple[_FileTask, _FileResult]] = []
                if executor is not None:
                    futures = [(task, executor.submit(_process_single_file, task)) for task in batch_tasks]
                    for task, fut in futures:
                        try:
                            batch_results.append((task, fut.result()))
                        except Exception as exc:  # noqa: BLE001
                            _record_error(task.rel_file, str(exc))
                else:
                    for task in batch_tasks:
                        batch_results.append((task, _process_single_file(task)))

                batch_records: list[ClipRecord] = []
                batch_runs: list[tuple[str, str, int, str, str]] = []
                for _, res in batch_results:
                    summary.skipped_existing += res.skipped_existing
                    summary.skipped_poses += res.skipped_poses
                    for src_file, msg, act_name, arm_idx in res.errors:
                        _record_error(src_file, msg, action_name=act_name, armature_index=arm_idx)
                    batch_records.extend(res.records)
                    batch_runs.extend(res.runs)

                if batch_records:
                    store.upsert_clips(batch_records)
                    summary.ingested_clips += len(batch_records)
                    summary.clip_ids.extend(r.clip_id for r in batch_records)
                if batch_runs:
                    store.record_ingest_runs(batch_runs)
                    for sha, act_name, arm_idx, _, _ in batch_runs:
                        existing_by_sha.setdefault(sha, set()).add((act_name, arm_idx))
                if deferred_files:
                    pending_files = deferred_files + pending_files
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

        # Step 4: Pair detection — lazy-load ONLY candidate pair clips from disk
        if pair_rules != "none" and (summary.ingested_clips > 0 or force):
            total_catalog = store.count_clips()
            all_records = store.list_clips(limit=max(total_catalog, 1))
            allow_auto = pair_rules == "auto"
            candidate_ids = _collect_pair_candidate_ids(
                all_records,
                pairs_yaml,
                allow_auto=allow_auto,
            )
            if candidate_ids:
                candidate_records = [r for r in all_records if r.clip_id in candidate_ids]
                clips_by_id: dict[str, MotionClip] = {}
                for rec in candidate_records:
                    clip_path = lib_root / rec.file_path
                    if clip_path.is_file():
                        try:
                            clips_by_id[rec.clip_id] = load_clip(clip_path)
                        except Exception:
                            _LOGGER.debug(
                                "Skipping unreadable candidate clip %s", clip_path, exc_info=True
                            )

                existing_pairs = store.list_pairs(limit=max(total_catalog, 1000))
                existing_unordered = {
                    frozenset((p.attacker_clip_id, p.defender_clip_id)) for p in existing_pairs
                }
                detected = detect_pairs(
                    candidate_records,
                    clips_by_id,
                    pairs_yaml=pairs_yaml,
                    allow_auto=allow_auto,
                )
                for pair in detected:
                    pair_key = frozenset((pair.attacker_clip_id, pair.defender_clip_id))
                    if pair_key in existing_unordered and not force:
                        continue
                    store.upsert_pair(pair)
                    if pair_key not in existing_unordered:
                        existing_unordered.add(pair_key)
                        summary.pairs_created += 1

    return summary
