"""Content-addressed generative motion cache that persists vref22 clips into motion_lib."""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from videoref3d.ingest.extractors import extract_npz_auto
from videoref3d.ingest.features import extract_kinematic_features
from videoref3d.motions.clip_io import MotionClip, load_clip, save_clip
from videoref3d.motions.retarget import RigProfile, detect_rig_profile, load_rig_profiles, retarget_raw_motion
from videoref3d.motions.store import ClipRecord, MotionStore
from videoref3d.schema.constants import ACTION_CATEGORIES, FPS


def compute_generation_clip_id(
    engine: str,
    prompts: Sequence[str],
    durations: Sequence[float],
    *,
    seed: int,
    diffusion_steps: int = 0,
    constraints: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Compute a deterministic, filesystem-safe clip_id for a generative motion request."""
    norm_payload = {
        "engine": engine.strip().lower(),
        "prompts": [p.strip() for p in prompts],
        "durations": [round(float(d), 2) for d in durations],
        "seed": int(seed),
        "steps": int(diffusion_steps),
        "constraints": list(constraints or []),
    }
    blob = json.dumps(norm_payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(blob).hexdigest()[:14]
    prefix = "gen_hy" if engine == "hymotion" else "gen_km"
    return f"{prefix}_{digest}"


def lookup_cached_generated_clip(
    clip_id: str,
    lib_root: Path,
    store: MotionStore,
) -> tuple[MotionClip, ClipRecord] | None:
    """Return ``(MotionClip, ClipRecord)`` if already generated and persisted in ``motion_lib``."""
    rec = store.get_clip(clip_id)
    if rec is None:
        return None
    clip_path = lib_root / rec.file_path
    if not clip_path.is_file():
        return None
    try:
        return load_clip(clip_path), rec
    except Exception:  # noqa: BLE001
        return None


def ingest_generated_npz(
    npz_bytes: bytes,
    *,
    clip_id: str,
    title: str,
    category: str,
    prompt_text: str,
    engine: str,
    lib_root: Path,
    store: MotionStore,
    profiles: Mapping[str, RigProfile] | Sequence[RigProfile] | None = None,
    extra_tags: Sequence[str] = (),
) -> tuple[MotionClip, ClipRecord]:
    """Extract, retarget to 24 FPS vref22, persist `.vrefclip.npz`, and upsert into MotionStore."""
    rig_profiles = profiles if profiles is not None else load_rig_profiles()
    safe_category = category if category in ACTION_CATEGORIES else "combat_punch"

    with tempfile.NamedTemporaryFile(prefix=f"{clip_id}_", suffix=".npz", delete=False) as tmp:
        tmp.write(npz_bytes)
        tmp_path = Path(tmp.name)

    try:
        raws = extract_npz_auto(tmp_path)
        if not raws:
            raise ValueError(f"Generated NPZ from {engine} yielded 0 motions")
        rm = raws[0]
        profile = detect_rig_profile(rm.bone_names, rig_profiles)
        clip = retarget_raw_motion(rm, profile, target_fps=FPS, clip_id=clip_id)
        features = extract_kinematic_features(clip)
    finally:
        tmp_path.unlink(missing_ok=True)

    motion_type = "root_motion" if str(features["motion_type"]) == "root_motion" else "in_place"
    is_loopable = bool(features["is_loopable"])
    clip.metadata = {
        "engine": engine,
        "generated_prompt": prompt_text,
        "rig_profile": profile.name,
        "motion_type": motion_type,
        "is_loopable": is_loopable,
        "displacement_xz_vec": list(features["displacement_xz"]),
        "strike_candidates_detail": features["strike_candidates"],
    }

    rel_clip_path = Path("clips") / "gen" / f"{clip_id}.vrefclip.npz"
    save_clip(clip, lib_root / rel_clip_path, precision="fp16")

    tags = list(dict.fromkeys([engine, "generated", safe_category, motion_type, *extra_tags]))
    rec = ClipRecord(
        clip_id=clip_id,
        title=title.strip()[:80] or clip_id,
        category=safe_category,
        file_path=rel_clip_path.as_posix(),
        duration_frames=int(features["duration_frames"]),
        fps=int(clip.fps),
        motion_type=motion_type,
        displacement_xz=float(features["displacement_m"]),
        delta_yaw_deg=float(features["delta_yaw_deg"]),
        is_loopable=is_loopable,
        has_airtime=bool(features["has_airtime"]),
        source_hip_height_m=clip.source_hip_height_m,
        source_height_m=clip.source_height_m,
        hand_pose=clip.hand_pose,
        tags=tags,
        summary_en=prompt_text.strip()[:240],
        summary_zh=f"神经生成动作({engine}): {title.strip()[:80]}",
        strike_candidates=[int(c["frame"]) for c in features["strike_candidates"]],
        quality_flags=[str(q) for q in features["quality_flags"]],
        source_file=f"generated:{engine}",
        rig_profile=profile.name,
        entry_feat_bytes=clip.entry_feat.tobytes() if clip.entry_feat is not None else None,
        exit_feat_bytes=clip.exit_feat.tobytes() if clip.exit_feat is not None else None,
        metadata={"engine": engine, "generated_prompt": prompt_text[:240]},
    )
    store.upsert_clips([rec])
    return clip, rec
