"""Offline large-scale motion directory ingestion pipeline with dedup & error isolation."""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from videoref3d.ingest.captioner import rule_caption_clip
from videoref3d.ingest.extractors import (
    BlenderExtractor,
    Fbx2GltfExtractor,
    NativeBvhExtractor,
    NativeGltfExtractor,
    SubprocessRunner,
    extract_npz_auto,
)
from videoref3d.ingest.features import extract_kinematic_features
from videoref3d.ingest.pairing import _extract_stem_role, detect_pairs
from videoref3d.motions.clip_io import MotionClip, load_clip, save_clip
from videoref3d.motions.retarget import (
    RawSkeletonMotion,
    detect_rig_profile,
    load_rig_profiles,
    retarget_raw_motion,
)
from videoref3d.motions.store import ClipRecord, MotionStore
from videoref3d.schema.constants import FPS

_NATIVE_EXTS: frozenset[str] = frozenset({".bvh", ".glb", ".gltf", ".npz"})
_SUPPORTED_EXTRACTORS: frozenset[str] = frozenset({"native", "blender", "blender-ssh", "fbx2gltf"})
_SUPPORTED_PAIR_RULES: frozenset[str] = frozenset({"auto", "manual", "none"})
_DEFAULT_VM_ROOT = Path("/Sites/tmp/VideoRef3D")
_DEFAULT_HOST_ROOT = Path("/Users/dfbb/Sites/tmp/VideoRef3D")
_LOGGER = logging.getLogger(__name__)


@dataclass
class IngestSummary:
    """Aggregate report returned by :func:`ingest_directory`."""

    total_files: int = 0
    ingested_clips: int = 0
    skipped_existing: int = 0
    pairs_created: int = 0
    errors: list[dict[str, Any]] = field(default_factory=list)
    clip_ids: list[str] = field(default_factory=list)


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


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _discover_files(source_dir: Path, include_fbx: bool) -> tuple[list[Path], list[Path]]:
    """Return sorted ``(fbx_files, native_files)`` under ``source_dir``."""
    fbx_files: list[Path] = []
    native_files: list[Path] = []
    for path in sorted(source_dir.rglob("*")):
        if not path.is_file():
            continue
        if _is_hidden_relative(path, source_dir):
            continue
        low_name = path.name.lower()
        if low_name.endswith(".vrefclip.npz"):
            continue
        ext = path.suffix.lower()
        if ext == ".fbx":
            if include_fbx:
                fbx_files.append(path)
        elif ext in _NATIVE_EXTS:
            native_files.append(path)
    return fbx_files, native_files


def _select_work_dir(
    extractor: str,
    lib_dir: Path,
    source_dir: Path,
    vm_root: Path,
) -> Path:
    tag = uuid.uuid4().hex[:12]
    if extractor == "blender-ssh":
        if _is_within(lib_dir, vm_root):
            return lib_dir / ".ingest_tmp" / tag
        if _is_within(source_dir, vm_root):
            return source_dir / ".ingest_tmp" / tag
        raise ValueError(
            f"For extractor='blender-ssh', either lib_dir ({lib_dir}) or source_dir ({source_dir}) "
            f"must reside inside vm_root ({vm_root})"
        )
    return lib_dir / ".ingest_tmp" / tag


def _load_existing_partner_clips(
    lib_dir: Path,
    all_records: list[ClipRecord],
    new_records: list[ClipRecord],
    clips_by_id: dict[str, MotionClip],
    pairs_yaml: Path | None,
) -> None:
    """Lazy-load existing catalog clips only when they could pair with a newly ingested clip."""
    new_src_keys = {str(r.metadata.get("source_path") or r.source_file) for r in new_records}
    new_stem_bases: set[str] = set()
    for r in new_records:
        parsed = _extract_stem_role(Path(r.source_file).stem if r.source_file else r.clip_id)
        if parsed is not None:
            new_stem_bases.add(parsed[1])

    load_all = pairs_yaml is not None and pairs_yaml.is_file() and len(all_records) <= 512
    for rec in all_records:
        if rec.clip_id in clips_by_id:
            continue
        src_key = str(rec.metadata.get("source_path") or rec.source_file)
        parsed = _extract_stem_role(Path(rec.source_file).stem if rec.source_file else rec.clip_id)
        stem_hit = parsed is not None and parsed[1] in new_stem_bases
        if not (load_all or src_key in new_src_keys or stem_hit):
            continue
        clip_path = lib_dir / rec.file_path
        if clip_path.is_file():
            try:
                clips_by_id[rec.clip_id] = load_clip(clip_path)
            except Exception:
                _LOGGER.debug("Skipping unreadable existing partner clip %s", clip_path, exc_info=True)


def ingest_directory(
    source_dir: Path,
    lib_dir: Path,
    *,
    extractor: str = "native",
    ssh_host: str = "dfbb@mac-host",
    vm_root: Path = _DEFAULT_VM_ROOT,
    host_root: Path = _DEFAULT_HOST_ROOT,
    precision: str = "fp16",
    pair_rules: str = "auto",
    pairs_yaml: Path | None = None,
    profiles_dir: Path | None = None,
    blender_runner: SubprocessRunner | None = None,
    force: bool = False,
    blender_bin: str = "blender",
    batch_size: int = 32,
) -> IngestSummary:
    """Recursively ingest FBX/BVH/GLB/glTF/Kimodo/SMPL-X files into a canonical motion library.

    - Deduplicates incrementally by ``(file_sha256, action_name, armature_index)`` via
      ``MotionStore.has_ingest_run`` / ``MotionStore.record_ingest_run`` unless ``force=True``.
    - Writes canonical 24 FPS ``vref22`` archives to ``lib_dir/clips/<prefix>/<clip_id>.vrefclip.npz``.
    - Isolates per-file / per-action failures into ``ingest_errors`` without aborting siblings.
    - Updates ``clips``, ``clips_fts``, and ``clip_pairs`` inside ``lib_dir/index.sqlite``.
    """
    if extractor not in _SUPPORTED_EXTRACTORS:
        raise ValueError(f"Unsupported extractor {extractor!r}; expected one of {sorted(_SUPPORTED_EXTRACTORS)}")
    if precision not in ("fp16", "fp32"):
        raise ValueError(f"Unsupported precision {precision!r}; expected 'fp16' or 'fp32'")
    if pair_rules not in _SUPPORTED_PAIR_RULES:
        raise ValueError(f"Unsupported pair_rules {pair_rules!r}; expected one of {sorted(_SUPPORTED_PAIR_RULES)}")

    prec_lit: Literal["fp16", "fp32"] = "fp32" if precision == "fp32" else "fp16"
    src_root = Path(source_dir)
    lib_root = Path(lib_dir)
    if not src_root.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src_root}")

    lib_root.mkdir(parents=True, exist_ok=True)
    (lib_root / "clips").mkdir(parents=True, exist_ok=True)
    profiles = load_rig_profiles(profiles_dir)

    include_fbx = extractor != "native"
    fbx_files, native_files = _discover_files(src_root, include_fbx=include_fbx)
    all_files = [*fbx_files, *native_files]
    summary = IngestSummary(total_files=len(all_files))

    if not all_files:
        # Ensure index.sqlite exists even for an empty directory
        with MotionStore(lib_root / "index.sqlite"):
            pass
        return summary

    # Map absolute resolved path and filename -> Path, compute streaming SHA-256 per file
    path_by_resolved: dict[str, Path] = {}
    path_by_name: dict[str, list[Path]] = {}
    sha_by_path: dict[Path, str] = {}
    rel_by_path: dict[Path, str] = {}
    for fp in all_files:
        res = str(fp.resolve())
        path_by_resolved[res] = fp
        path_by_name.setdefault(fp.name, []).append(fp)
        sha_by_path[fp] = _sha256_file(fp)
        rel_by_path[fp] = fp.relative_to(src_root).as_posix()

    def _resolve_source_path(source_file: str, vm_path: str = "") -> Path | None:
        if vm_path:
            if vm_path in path_by_resolved:
                return path_by_resolved[vm_path]
            try:
                norm = str(Path(vm_path).resolve())
                if norm in path_by_resolved:
                    return path_by_resolved[norm]
            except OSError:
                pass
        if source_file:
            base = Path(source_file).name
            cands = path_by_name.get(base, [])
            if len(cands) == 1:
                return cands[0]
            for c in cands:
                if rel_by_path[c] == source_file:
                    return c
            if cands:
                return cands[0]
        return None

    extracted: list[tuple[Path, RawSkeletonMotion]] = []
    work_dir: Path | None = None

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

        try:
            # 1. Extract FBX files via configured extractor
            if fbx_files:
                work_dir = _select_work_dir(extractor, lib_root, src_root, Path(vm_root))
                work_dir.mkdir(parents=True, exist_ok=True)
                if extractor in ("blender", "blender-ssh"):
                    mode_lit: Literal["blender", "blender-ssh"] = (
                        "blender-ssh" if extractor == "blender-ssh" else "blender"
                    )
                    b_ext = BlenderExtractor(
                        mode=mode_lit,
                        ssh_host=ssh_host,
                        blender_bin=blender_bin,
                        vm_root=Path(vm_root),
                        host_root=Path(host_root),
                        runner=blender_runner,
                    )
                    raw_motions, b_errors = b_ext.extract_batch(
                        fbx_files, work_dir, batch_size=batch_size
                    )
                    for err in b_errors:
                        fp = _resolve_source_path(
                            str(err.get("source_file", "")),
                            str(err.get("vm_path", "")),
                        )
                        rel_label = rel_by_path[fp] if fp is not None else str(err.get("source_file", ""))
                        _record_error(
                            source_file=rel_label,
                            message=str(err.get("error", "unknown blender error")),
                            action_name=str(err.get("action_name", "")),
                            armature_index=int(err.get("armature_index", 0)),
                        )
                    for rm in raw_motions:
                        fp = _resolve_source_path(
                            rm.source_file,
                            str(rm.metadata.get("source_path", "")),
                        )
                        if fp is None:
                            _record_error(
                                source_file=rm.source_file or "<unknown>",
                                message="Extracted motion could not be matched to any input FBX file",
                                action_name=rm.name,
                                armature_index=rm.armature_index,
                            )
                            continue
                        extracted.append((fp, rm))
                elif extractor == "fbx2gltf":
                    f2g = Fbx2GltfExtractor(runner=blender_runner)
                    for fp in fbx_files:
                        try:
                            sub_work = work_dir / _slugify(fp.stem, 24)
                            for rm in f2g.extract_file(fp, sub_work):
                                extracted.append((fp, rm))
                        except Exception as exc:  # noqa: BLE001
                            _record_error(rel_by_path[fp], str(exc))

            # 2. Extract native formats (.bvh, .glb, .gltf, .npz)
            bvh_ext = NativeBvhExtractor()
            gltf_ext = NativeGltfExtractor(sample_fps=FPS)
            for fp in native_files:
                ext = fp.suffix.lower()
                try:
                    if ext == ".bvh":
                        rms = bvh_ext.extract_file(fp)
                    elif ext in (".glb", ".gltf"):
                        rms = gltf_ext.extract_file(fp)
                    elif ext == ".npz":
                        rms = extract_npz_auto(fp)
                    else:  # pragma: no cover
                        continue
                    for rm in rms:
                        extracted.append((fp, rm))
                except Exception as exc:  # noqa: BLE001
                    _record_error(rel_by_path[fp], str(exc))

            # Count armatures per (file, action_name) so multi-armature files get clean _a0/_a1 suffixes
            arm_counts: dict[tuple[Path, str], set[int]] = {}
            for fp, rm in extracted:
                arm_counts.setdefault((fp, rm.name), set()).add(int(rm.armature_index))

            # 3. Retarget, featurize, caption, write .vrefclip.npz, and record dedup runs
            new_records: list[ClipRecord] = []
            clips_by_id: dict[str, MotionClip] = {}
            seen_ids: set[str] = set()

            for fp, rm in extracted:
                file_sha = sha_by_path[fp]
                rel_file = rel_by_path[fp]
                rel_dir = fp.parent.relative_to(src_root).as_posix()
                if rel_dir == ".":
                    rel_dir = ""
                action_name = rm.name or fp.stem
                arm_idx = int(rm.armature_index)

                if not force and store.has_ingest_run(file_sha, action_name, arm_idx):
                    summary.skipped_existing += 1
                    continue

                try:
                    profile = detect_rig_profile(rm.bone_names, profiles)
                    has_multi_arm = len(arm_counts.get((fp, rm.name), ())) > 1
                    clip_id = _make_clip_id(fp, file_sha, action_name, arm_idx, has_multi_arm)
                    if clip_id in seen_ids:
                        suffix = 2
                        while f"{clip_id}_{suffix}" in seen_ids:
                            suffix += 1
                        clip_id = f"{clip_id}_{suffix}"
                    seen_ids.add(clip_id)

                    clip = retarget_raw_motion(
                        rm,
                        profile,
                        target_fps=FPS,
                        clip_id=clip_id,
                    )
                    features = extract_kinematic_features(clip)
                    # Incorporate distinct take/action name into rule captioning
                    caption_filename = fp.name
                    if action_name.lower() not in (fp.stem.lower(), "default"):
                        caption_filename = f"{fp.stem}_{action_name}{fp.suffix}"
                    caption = rule_caption_clip(caption_filename, rel_dir, features)
                    clip.hand_pose = str(caption.get("hand_pose", "relaxed"))

                    meta: dict[str, Any] = dict(rm.metadata)
                    meta.update(
                        {
                            "action_name": action_name,
                            "armature_index": arm_idx,
                            "source_file": fp.name,
                            "source_path": str(fp.resolve()),
                            "rel_file": rel_file,
                            "rel_dir": rel_dir,
                            "file_sha256": file_sha,
                            "rig_profile": profile.name,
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
                    save_clip(clip, lib_root / rel_clip_path, precision=prec_lit)

                    rec = ClipRecord(
                        clip_id=clip_id,
                        title=str(caption["title"]),
                        category=str(caption["category"]),
                        file_path=rel_clip_path.as_posix(),
                        duration_frames=int(features["duration_frames"]),
                        fps=clip.fps,
                        motion_type=features["motion_type"],
                        displacement_xz=float(features["displacement_m"]),
                        delta_yaw_deg=float(features["delta_yaw_deg"]),
                        is_loopable=bool(features["is_loopable"]),
                        has_airtime=bool(features["has_airtime"]),
                        source_hip_height_m=clip.source_hip_height_m,
                        source_height_m=clip.source_height_m,
                        hand_pose=clip.hand_pose,
                        tags=[str(t) for t in caption["tags"]],
                        summary_en=str(caption["summary_en"]),
                        summary_zh=str(caption["summary_zh"]),
                        strike_candidates=[int(c["frame"]) for c in features["strike_candidates"]],
                        quality_flags=[str(q) for q in features["quality_flags"]],
                        source_file=rel_file,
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
                    store.upsert_clip(rec)
                    store.record_ingest_run(
                        file_sha256=file_sha,
                        action_name=action_name,
                        armature_index=arm_idx,
                        clip_id=clip_id,
                        source_file=rel_file,
                    )
                    new_records.append(rec)
                    clips_by_id[clip_id] = clip
                    summary.ingested_clips += 1
                    summary.clip_ids.append(clip_id)
                except Exception as exc:  # noqa: BLE001
                    _record_error(
                        source_file=rel_file,
                        message=str(exc),
                        action_name=action_name,
                        armature_index=arm_idx,
                    )

            # 4. Pair detection (only when pair_rules != "none" and new clips or explicit force/yaml)
            if pair_rules != "none" and (new_records or force):
                total_catalog = store.count_clips()
                all_records = store.list_clips(limit=max(total_catalog, 1))
                _load_existing_partner_clips(lib_root, all_records, new_records, clips_by_id, pairs_yaml)

                existing_pairs = store.list_pairs(limit=max(total_catalog, 1000))
                existing_unordered = {
                    frozenset((p.attacker_clip_id, p.defender_clip_id)) for p in existing_pairs
                }
                detected = detect_pairs(
                    all_records,
                    clips_by_id,
                    pairs_yaml=pairs_yaml,
                    allow_auto=(pair_rules == "auto"),
                )
                for pair in detected:
                    pair_key = frozenset((pair.attacker_clip_id, pair.defender_clip_id))
                    if pair_key in existing_unordered and not force:
                        continue
                    store.upsert_pair(pair)
                    if pair_key not in existing_unordered:
                        existing_unordered.add(pair_key)
                        summary.pairs_created += 1
        finally:
            if work_dir is not None and work_dir.exists():
                shutil.rmtree(work_dir, ignore_errors=True)
                parent_tmp = work_dir.parent
                if parent_tmp.name == ".ingest_tmp":
                    try:
                        parent_tmp.rmdir()
                    except OSError:
                        pass

    return summary
