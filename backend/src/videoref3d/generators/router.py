"""Dual-engine motion router (HY-Motion-1.0 + Kimodo-SOMA-RP) with Leader-Follower pairing."""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from videoref3d.generators.cache import (
    compute_generation_clip_id,
    ingest_generated_npz,
    lookup_cached_generated_clip,
)
from videoref3d.generators.clients import GeneratorConfig, HyMotionClient, KimodoClient
from videoref3d.llm.config import LLMRegistry
from videoref3d.llm.providers import LLMClient
from videoref3d.motions.clip_io import MotionClip
from videoref3d.motions.retarget import RigProfile, load_rig_profiles
from videoref3d.motions.skeleton import forward_kinematics
from videoref3d.motions.store import MotionStore
from videoref3d.schema.constants import FPS, VREF22_INDEX
from videoref3d.schema.models import BeatResolution, BeatSpec, ClipCandidate, ProjectState

logger = logging.getLogger(__name__)

_ASCII_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9'-]*")

_CATEGORY_EN_FALLBACK: dict[str, str] = {
    "idle": "A person stands upright with feet shoulder-width apart, hands raised near chest height, shifting weight lightly.",
    "locomotion": "A person walks briskly forward with natural upright posture and balanced arm swing.",
    "turn": "A person pivots cleanly on the balls of the feet to face the opposite direction while standing upright.",
    "combat_punch": "A person stands upright, steps forward with the left foot, and throws a fast left jab followed by a right cross.",
    "combat_kick": "A person pivots on the supporting foot and throws a crisp roundhouse kick, then sets the foot down upright.",
    "combat_block": "A person stands upright and raises both forearms in front of the face to block an incoming strike.",
    "combat_dodge": "A person slips the head and upper torso quickly to the side while stepping lightly to evade.",
    "combat_hit_react": "A person recoils backward from a torso impact and takes two quick steps back to regain upright balance.",
    "combat_knockdown": "A person stumbles backward off balance and falls flat onto the floor.",
    "combat_grapple": "A person steps forward closely, wraps both arms forward in a clinch, twists the torso, and completes a throw.",
    "paired_strike": "A person steps forward from an upright guard and throws a sharp left jab and right straight punch.",
    "paired_grapple": "A person steps in closely, grips forward with both hands, pivots the hips, and throws forward.",
    "prop_interact": "A person steps forward upright, reaches out cleanly with the right hand, and swings an object forward.",
    "acrobatic": "A person sprints forward, leaps upward smoothly, and lands lightly on both feet before standing tall.",
    "getup": "A person pushes off the floor with both hands, rises through one knee, and stands straight up.",
    "gesture": "A person stands tall with feet together, nods briefly, and raises both hands into a calm guard.",
}

_DEFENDER_EN_FALLBACK: dict[str, str] = {
    "combat_punch": "A person stands upright, raises both forearms in front of the chin to block, and steps back smoothly.",
    "combat_kick": "A person leans the torso slightly back, raises crossed forearms to block, and takes one step back.",
    "combat_grapple": "A person braces upright with forearms forward, resists briefly, then steps back and rolls onto the floor.",
    "paired_strike": "A person raises both forearms in a tight high guard, absorbs a strike, and slips sideways to counter.",
    "paired_grapple": "A person braces briefly, loses balance backward, and falls cleanly onto the floor.",
    "combat_knockdown": "A person absorbs a heavy impact to the chest, staggers two steps back, and collapses onto the floor.",
    "gesture": "A person stands upright, nods calmly, and raises both hands to chest height.",
}

_VFX_ENV_STRIP_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Remove leading colon labels like "Burst-state blitz:" or "Full-power final exchange:"
    (re.compile(r"^[A-Za-z0-9' -]{2,36}:\s*"), ""),
    # Strip VFX/energy/glow clauses that push HY-Motion out-of-distribution into horse-stance collapse
    (re.compile(r"\b(?:wrapped|wreathed|cloaked|charged|pulsing|blazing|glowing|flaring)\s+(?:in|with)\s+(?:[a-z]+\s+){0,3}(?:energy|light|aura|flame|flames|fire|lightning|gold|red|blue|orange)\b", re.IGNORECASE), ""),
    (re.compile(r"\bwith\s+(?:[a-z]+\s+){0,2}(?:energy|aura|light|sparks|flames|lightning)\s+(?:flaring|glowing|blazing|building|erupting|cracking)\b", re.IGNORECASE), ""),
    (re.compile(r"\bas\s+(?:[a-z]+\s+){0,3}(?:energy|light|aura|ground|shockwave|crater)\s+[a-z]+(?:s|ing|ed)?(?:\s+[a-z]+){0,3}", re.IGNORECASE), ""),
    (re.compile(r"\b(?:fiery|golden|crimson|blue|orange|red|glowing|flaring|blazing|crackling)\s+(?:energy|light|aura|flames|sparks|shockwave|orb|beam)\b", re.IGNORECASE), ""),
    (re.compile(r"\b(?:energy|shockwave|aura|lightning|fiery|flaring|glowing|blazing|vfx|burst-state|blitz)\b", re.IGNORECASE), ""),
    # Strip scenery/altitude phrases unsupported by single-person motion models
    (re.compile(r"\b(?:five|\d+)\s*meters?\s+in\s+the\s+air\b", re.IGNORECASE), ""),
    (re.compile(r"\b(?:on|across|from|into)\s+the\s+(?:grass|turf|canvas|concrete|asphalt|mud|pavement|ring|arena)\b", re.IGNORECASE), ""),
    # Replace explicit horse-stance / overly wide squat cues with balanced upright athletic footwork
    (re.compile(r"\bslow\s+wide\s+stance\s+shift\b", re.IGNORECASE), "balanced upright stance"),
    (re.compile(r"\bplant\s+both\s+feet\s+wide\b", re.IGNORECASE), "stands balanced with feet shoulder-width apart"),
    (re.compile(r"\b(?:wide|broad|deep|low)\s+(?:stance|horse\s+stance)\b", re.IGNORECASE), "upright balanced stance"),
    (re.compile(r"\bdrop\s+hips\s+low\b", re.IGNORECASE), "shifts weight forward"),
    (re.compile(r"\bfeet\s+wide\b", re.IGNORECASE), "feet shoulder-width apart"),
)

_THIRD_PERSON_SUBJECT_RE = re.compile(
    r"^(?:a\s+person|a\s+man|a\s+woman|a\s+fighter|a\s+boxer|an\s+athlete|a\s+martial\s+artist|someone|the\s+person)\b",
    re.IGNORECASE,
)


@dataclass
class GenerationTraceEntry:
    """Debug record for a single beat slot resolved by the generative motion router."""

    beat_id: str
    slot: str  # "primary" | "defender"
    engine: str
    prompt: str
    duration_sec: float
    seed: int
    clip_id: str | None = None
    cache_hit: bool = False
    elapsed_sec: float = 0.0
    constraints_count: int = 0
    error: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def _has_english_motion_text(text: str) -> bool:
    return len(_ASCII_WORD_RE.findall((text or "").strip())) >= 4


def _waypoints_path_length(waypoints_2d: list[tuple[float, float]]) -> float:
    if len(waypoints_2d) < 2:
        return 0.0
    total = 0.0
    for i in range(len(waypoints_2d) - 1):
        p0, p1 = waypoints_2d[i], waypoints_2d[i + 1]
        total += math.hypot(float(p1[0]) - float(p0[0]), float(p1[1]) - float(p0[1]))
    return total


def _ensure_english_prompt(text: str, category: str, *, is_defender: bool = False) -> str:
    """Normalize a beat query into HY-Motion/Kimodo-native third-person physical English (<=38 words).

    Strips CJK fragments, VFX/energy/scenery buzzwords, and unintended wide/horse-stance triggers
    that push HY-Motion-1.0 out of its mocap training distribution.
    """
    clean = (text or "").strip()
    ascii_words = _ASCII_WORD_RE.findall(clean)
    if len(ascii_words) >= 4:
        # Strip CJK noise while preserving punctuation and English words
        s = re.sub(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]+", " ", clean)
        for pat, repl in _VFX_ENV_STRIP_PATTERNS:
            s = pat.sub(repl, s)
        # Clean dangling punctuation left by removed clauses
        s = re.sub(r"\s*,\s*,+", ", ", s)
        s = re.sub(r"\s+([,.;!?])", r"\1", s)
        s = re.sub(r"\s+", " ", s).strip(" ,;:-!")
        if s and not _THIRD_PERSON_SUBJECT_RE.match(s):
            first_ch = s[0].lower() + s[1:] if len(s) > 1 else s.lower()
            # Keep natural grammar when converting imperative/noun phrases into "A person ..."
            if re.match(r"^(?:rapid|quick|fast|explosive|heavy|sharp|tight|high|low|clean|full)\b", first_ch):
                s = f"A person performs {first_ch}"
            else:
                s = f"A person stands upright and proceeds to {first_ch}"
        words = s.split()
        if len(words) > 38:
            s = " ".join(words[:38]).rstrip(" ,;:-")
        if s:
            if s[-1] not in ".!?":
                s += "."
            return s

    if is_defender:
        return _DEFENDER_EN_FALLBACK.get(
            category,
            "A person stands upright, raises both forearms in a high guard to block, and steps back smoothly.",
        )
    return _CATEGORY_EN_FALLBACK.get(
        category,
        "A person stands upright and performs a clean athletic combat step forward.",
    )


def _split_long_duration(total_sec: float, max_seg_sec: float = 10.0) -> list[float]:
    """Split a long beat duration into <= max_seg_sec segments for Kimodo multi_prompt."""
    if total_sec <= max_seg_sec:
        return [round(max(0.5, total_sec), 2)]
    n = max(2, math.ceil(total_sec / max_seg_sec))
    seg = round(total_sec / n, 2)
    return [seg] * n


def _build_root2d_constraints_from_waypoints(
    waypoints_2d: list[tuple[float, float]],
    duration_sec: float,
    fps_gen: float = 30.0,
) -> list[dict[str, Any]]:
    """Convert beat waypoints into a Kimodo Root2DConstraintSet (origin-normalized local path)."""
    if len(waypoints_2d) < 2:
        return []
    total_f = max(10, round(duration_sec * fps_gen))
    x0, z0 = float(waypoints_2d[0][0]), float(waypoints_2d[0][1])
    n = len(waypoints_2d)
    frame_indices: list[int] = []
    smooth_root_2d: list[list[float]] = []
    headings: list[list[float]] = []

    for i, (wx, wz) in enumerate(waypoints_2d):
        f_idx = round(i * (total_f - 1) / max(n - 1, 1))
        if frame_indices and f_idx <= frame_indices[-1]:
            f_idx = min(total_f - 1, frame_indices[-1] + 1)
        frame_indices.append(f_idx)
        smooth_root_2d.append([round(float(wx) - x0, 4), round(float(wz) - z0, 4)])
        nxt = waypoints_2d[min(i + 1, n - 1)]
        prv = waypoints_2d[max(i - 1, 0)]
        dx = float(nxt[0]) - float(prv[0])
        dz = float(nxt[1]) - float(prv[1])
        norm = math.hypot(dx, dz)
        if norm > 1e-4:
            # Kimodo heading angle: [cos, sin] aligned with forward direction
            yaw = math.atan2(dx, dz)
            headings.append([round(math.cos(yaw), 4), round(math.sin(yaw), 4)])
        else:
            headings.append([1.0, 0.0])

    return [
        {
            "type": "root2d",
            "frame_indices": frame_indices,
            "smooth_root_2d": smooth_root_2d,
            "global_root_heading": headings,
        }
    ]


def _build_follower_root2d_constraints(
    leader_clip: MotionClip,
    beat: BeatSpec,
    duration_sec: float,
    fps_gen: float = 30.0,
) -> list[dict[str, Any]]:
    """Derive Kimodo Root2D spatial-timing constraints for the defender from the leader's 3D motion.

    Keeps the defender anchored facing the attacker at the strike peak and yielding naturally
    along the impulse vector afterward.
    """
    total_f30 = max(10, round(duration_sec * fps_gen))
    t_leader = max(1, leader_clip.num_frames)
    wpos, _ = forward_kinematics(leader_clip.root_pos, leader_clip.local_rot_xyzw)

    if beat.contact is not None and beat.frames.start <= beat.contact.hit_frame < beat.frames.end:
        rel_frac = (beat.contact.hit_frame - beat.frames.start) / max(beat.frames.duration, 1)
        peak_24 = max(0, min(t_leader - 1, round(rel_frac * (t_leader - 1))))
    else:
        # Detect peak strike extension frame from hand/foot reach speed
        bone_idx = VREF22_INDEX.get(beat.contact.bone_a, VREF22_INDEX["RightHand"]) if beat.contact else VREF22_INDEX["RightHand"]
        ee_rel = wpos[:, bone_idx, :] - wpos[:, 0, :]
        peak_24 = int(np.argmax(np.linalg.norm(ee_rel, axis=-1)))
        rel_frac = peak_24 / max(t_leader - 1, 1)

    peak_30 = max(2, min(total_f30 - 3, round(rel_frac * (total_f30 - 1))))

    # Leader advances mostly along +Z in canonical frame-0 coordinates; compute recoil shift
    leader_disp = leader_clip.root_pos[peak_24, [0, 2]] - leader_clip.root_pos[0, [0, 2]]
    advance_z = max(0.0, min(0.8, float(leader_disp[1])))
    recoil_z = round(min(0.75, 0.25 + 0.5 * advance_z), 4)

    # Local defender coordinate frame starts at (0, 0) facing +Z (compiler aligns opposite attacker).
    # Before peak: brace/hold near origin; after peak: absorb impact & step back (-Z in local frame).
    return [
        {
            "type": "root2d",
            "frame_indices": [0, peak_30, total_f30 - 1],
            "smooth_root_2d": [[0.0, 0.0], [0.0, 0.05], [0.0, -recoil_z]],
            "global_root_heading": [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
        }
    ]


class GenerativeMotionRouter:
    """Orchestrates HY-Motion-1.0 + Kimodo-SOMA-RP generation with cache and Leader-Follower sync."""

    def __init__(
        self,
        store: MotionStore,
        lib_root: Path,
        *,
        config: GeneratorConfig | None = None,
        hymotion_client: HyMotionClient | None = None,
        kimodo_client: KimodoClient | None = None,
        profiles: Mapping[str, RigProfile] | None = None,
        llm_registry: LLMRegistry | None = None,
    ) -> None:
        self.store = store
        self.lib_root = Path(lib_root)
        self.config = config or GeneratorConfig.from_env()
        self.hymotion = hymotion_client or HyMotionClient(self.config)
        self.kimodo = kimodo_client or KimodoClient(self.config)
        self._profiles: Mapping[str, RigProfile] = profiles if profiles is not None else load_rig_profiles()
        self._llm_registry = llm_registry

    async def _translate_non_english_beats(self, project: ProjectState) -> dict[tuple[str, str], str]:
        """Batch-translate any remaining non-English beat queries into vivid English motion prompts."""
        if self._llm_registry is None or len(self._llm_registry) == 0:
            return {}
        to_translate: list[dict[str, str]] = []
        for beat in project.beats:
            if beat.query.strip() and not _has_english_motion_text(beat.query):
                to_translate.append(
                    {
                        "key": f"{beat.id}:primary",
                        "role": "attacker/actor",
                        "category": beat.category,
                        "text": beat.query.strip(),
                    }
                )
            if beat.mode == "paired":
                dq = (getattr(beat, "defender_query", "") or "").strip()
                if dq and not _has_english_motion_text(dq):
                    to_translate.append(
                        {
                            "key": f"{beat.id}:defender",
                            "role": "defender/reacting opponent",
                            "category": beat.category,
                            "text": dq,
                        }
                    )
                elif not dq and beat.query.strip() and not _has_english_motion_text(beat.query):
                    to_translate.append(
                        {
                            "key": f"{beat.id}:defender",
                            "role": "defender/reacting opponent responding to the attacker",
                            "category": beat.category,
                            "text": beat.query.strip(),
                        }
                    )
        if not to_translate:
            return {}

        try:
            cfg = self._llm_registry.get(None)
            client = LLMClient(cfg, timeout=30.0)
            sys_p = (
                "Translate each 3D character action item into a clean third-person ENGLISH mocap prompt "
                "starting with 'A person ...' (12-30 words, 1-2 sequential body/limb/footwork actions, "
                "natural upright or compact boxing stance; NO VFX/energy/glowing, NO scenery, NO armor, "
                "NO camera, NO 'wide stance' or 'drop hips low'). "
                "Output ONLY JSON object {\"translations\": {\"<key>\": \"<english prompt>\"}}."
            )
            resp = await client.complete_json(
                system=sys_p,
                user=json.dumps({"items": to_translate}, ensure_ascii=False),
                thinking="none",
                schema_name="motion_prompt_translations",
            )
            raw = resp.text.strip()
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
            parsed = json.loads(raw)
            trans_map = parsed.get("translations") if isinstance(parsed, dict) else None
            if not isinstance(trans_map, dict):
                return {}
            out: dict[tuple[str, str], str] = {}
            for k, v in trans_map.items():
                if isinstance(k, str) and ":" in k and isinstance(v, str) and _has_english_motion_text(v):
                    bid, slot = k.rsplit(":", 1)
                    out[(bid, slot)] = v.strip()
            return out
        except Exception as exc:  # noqa: BLE001
            logger.warning("Batch English motion prompt translation skipped: %s", exc)
            return {}

    async def probe_backends(self) -> dict[str, bool]:
        hy_ok = await self.hymotion.health()
        km_ok = await self.kimodo.health()
        return {"hymotion": hy_ok, "kimodo": km_ok}

    def choose_engine(
        self,
        beat: BeatSpec,
        duration_sec: float,
        *,
        hy_ok: bool,
        km_ok: bool,
        is_defender: bool = False,
        has_constraints: bool = False,
    ) -> str | None:
        """Select the optimal generation backend for a beat slot.

        - HY-Motion-1.0 (MPS GPU, 1B MMDiT, 1 seed): primary combat/action/stunt leader beats <= 12s.
        - Kimodo-SOMA-RP (CPU, native SOMA-77 + Root2D constraints): defender beats with Leader-Follower
          constraints, long >12s beats, or explicit >= 2.0m locomotion/acrobatic path traversals.
        """
        pref = getattr(beat, "generator", "auto")
        if pref == "library":
            return None
        if pref == "hymotion" and hy_ok and duration_sec <= HyMotionClient.MAX_SECONDS:
            return "hymotion"
        if pref == "kimodo" and km_ok:
            return "kimodo"

        is_long_path = (
            beat.category in ("locomotion", "acrobatic")
            and _waypoints_path_length(beat.waypoints_2d) >= 2.0
        )
        if (is_defender or has_constraints or duration_sec > HyMotionClient.MAX_SECONDS or is_long_path) and km_ok:
            return "kimodo"

        if hy_ok and duration_sec <= HyMotionClient.MAX_SECONDS:
            return "hymotion"
        if km_ok:
            return "kimodo"
        return None

    async def _generate_or_load(
        self,
        *,
        engine: str,
        prompts: list[str],
        durations: list[float],
        category: str,
        title: str,
        seed: int,
        constraints: list[dict[str, Any]] | None = None,
    ) -> tuple[MotionClip, str, bool, float, dict[str, Any]]:
        steps = self.config.kimodo_diffusion_steps if engine == "kimodo" else 0
        clip_id = compute_generation_clip_id(
            engine,
            prompts,
            durations,
            seed=seed,
            diffusion_steps=steps,
            constraints=constraints,
        )
        cached = lookup_cached_generated_clip(clip_id, self.lib_root, self.store)
        if cached is not None:
            clip, _ = cached
            return clip, clip_id, True, 0.0, {"cached": True}

        if engine == "hymotion":
            sample = await self.hymotion.generate(
                prompts[0],
                sum(durations),
                seed=seed,
            )
        else:
            sample = await self.kimodo.generate(
                prompts,
                durations,
                seed=seed,
                diffusion_steps=steps,
                constraints=constraints,
            )

        clip, _ = ingest_generated_npz(
            sample.npz_bytes,
            clip_id=clip_id,
            title=title,
            category=category,
            prompt_text=" ".join(prompts),
            engine=engine,
            lib_root=self.lib_root,
            store=self.store,
            profiles=self._profiles,
        )
        return clip, clip_id, False, sample.elapsed_sec, sample.meta

    async def resolve_project_beats(
        self,
        project: ProjectState,
    ) -> tuple[ProjectState, list[GenerationTraceEntry]]:
        """Resolve all eligible beats using HY-Motion-1.0 + Kimodo-SOMA-RP (Leader-Follower)."""
        avail = await self.probe_backends()
        hy_ok, km_ok = avail["hymotion"], avail["kimodo"]
        if not hy_ok and not km_ok:
            logger.warning("Neither HY-Motion (:9560) nor Kimodo (:9555) is reachable; keeping library bindings.")
            return project, []

        updated = project.model_copy(deep=True)
        translated_map = await self._translate_non_english_beats(updated)
        traces: list[GenerationTraceEntry] = []
        ordered_indices = sorted(
            range(len(updated.beats)),
            key=lambda i: (updated.beats[i].frames.start, updated.beats[i].id),
        )

        for idx, b_idx in enumerate(ordered_indices):
            beat = updated.beats[b_idx]
            if beat.resolution is not None and beat.resolution.status == "manual" and beat.resolution.clip_id:
                continue
            if getattr(beat, "generator", "auto") == "library":
                continue

            dur_sec = max(1.0, float(beat.frames.duration) / float(updated.fps or FPS))
            beat_seed = int(updated.seed) + idx * 17
            raw_primary = translated_map.get((beat.id, "primary"), beat.query)
            primary_prompt = _ensure_english_prompt(raw_primary, beat.category, is_defender=False)
            is_long_path = (
                beat.category in ("locomotion", "acrobatic")
                and _waypoints_path_length(beat.waypoints_2d) >= 2.0
            )
            wp_constraints = (
                _build_root2d_constraints_from_waypoints(beat.waypoints_2d, dur_sec) if is_long_path else []
            )

            # 1. Leader / Single generation
            engine = self.choose_engine(
                beat,
                dur_sec,
                hy_ok=hy_ok,
                km_ok=km_ok,
                is_defender=False,
                has_constraints=bool(wp_constraints),
            )
            if engine is None:
                continue

            if engine == "kimodo":
                segs = _split_long_duration(dur_sec, max_seg_sec=10.0)
                prompts_list = [primary_prompt] * len(segs)
                durs_list = segs
                constraints_used = wp_constraints if len(segs) == 1 else []
            else:
                prompts_list = [primary_prompt]
                durs_list = [min(dur_sec, HyMotionClient.MAX_SECONDS)]
                constraints_used = []

            leader_clip: MotionClip | None = None
            leader_cid: str | None = None
            try:
                leader_clip, leader_cid, cache_hit, elapsed, meta = await self._generate_or_load(
                    engine=engine,
                    prompts=prompts_list,
                    durations=durs_list,
                    category=beat.category,
                    title=f"{beat.id}_{engine}",
                    seed=beat_seed,
                    constraints=constraints_used,
                )
                traces.append(
                    GenerationTraceEntry(
                        beat_id=beat.id,
                        slot="primary",
                        engine=engine,
                        prompt=primary_prompt,
                        duration_sec=dur_sec,
                        seed=beat_seed,
                        clip_id=leader_cid,
                        cache_hit=cache_hit,
                        elapsed_sec=elapsed,
                        constraints_count=len(constraints_used),
                        meta=meta,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Primary generation failed for beat %s (%s): %s", beat.id, engine, exc)
                traces.append(
                    GenerationTraceEntry(
                        beat_id=beat.id,
                        slot="primary",
                        engine=engine,
                        prompt=primary_prompt,
                        duration_sec=dur_sec,
                        seed=beat_seed,
                        error=str(exc),
                    )
                )
                continue

            # 2. Follower (Defender) conditioned generation for paired beats
            partner_cid: str | None = None
            if beat.mode == "paired" and leader_clip is not None:
                def_raw = translated_map.get((beat.id, "defender")) or getattr(beat, "defender_query", "") or ""
                def_prompt = _ensure_english_prompt(def_raw, beat.category, is_defender=True)
                follower_constraints = (
                    _build_follower_root2d_constraints(leader_clip, beat, dur_sec) if km_ok else []
                )
                def_engine = self.choose_engine(
                    beat,
                    dur_sec,
                    hy_ok=hy_ok,
                    km_ok=km_ok,
                    is_defender=True,
                    has_constraints=bool(follower_constraints),
                )
                if def_engine is not None:
                    def_seed = beat_seed + 1009
                    if def_engine == "kimodo":
                        d_segs = _split_long_duration(dur_sec, max_seg_sec=10.0)
                        d_prompts = [def_prompt] * len(d_segs)
                        d_durs = d_segs
                        d_cons = follower_constraints if len(d_segs) == 1 else []
                    else:
                        d_prompts = [def_prompt]
                        d_durs = [min(dur_sec, HyMotionClient.MAX_SECONDS)]
                        d_cons = []
                    try:
                        _, partner_cid, d_cache, d_elapsed, d_meta = await self._generate_or_load(
                            engine=def_engine,
                            prompts=d_prompts,
                            durations=d_durs,
                            category="combat_block" if beat.category == "paired_strike" else beat.category,
                            title=f"{beat.id}_def_{def_engine}",
                            seed=def_seed,
                            constraints=d_cons,
                        )
                        traces.append(
                            GenerationTraceEntry(
                                beat_id=beat.id,
                                slot="defender",
                                engine=def_engine,
                                prompt=def_prompt,
                                duration_sec=dur_sec,
                                seed=def_seed,
                                clip_id=partner_cid,
                                cache_hit=d_cache,
                                elapsed_sec=d_elapsed,
                                constraints_count=len(d_cons),
                                meta=d_meta,
                            )
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Defender generation failed for beat %s (%s): %s", beat.id, def_engine, exc)
                        traces.append(
                            GenerationTraceEntry(
                                beat_id=beat.id,
                                slot="defender",
                                engine=def_engine,
                                prompt=def_prompt,
                                duration_sec=dur_sec,
                                seed=def_seed,
                                error=str(exc),
                            )
                        )

            # Bind generated clip(s) into BeatResolution (preserve top-5 library alternatives)
            prev_cands = list(beat.resolution.candidates_top5) if beat.resolution else []
            gen_cand = ClipCandidate(
                clip_id=leader_cid,
                pair_id=None,
                score=1.0,
                title=f"[{engine}] {primary_prompt[:56]}",
                category=beat.category,
                duration_frames=leader_clip.num_frames,
                motion_type=str(leader_clip.metadata.get("motion_type", "root_motion")),
                tags=[engine, "generated"],
            )
            beat.resolution = BeatResolution(
                clip_id=leader_cid,
                partner_clip_id=partner_cid or (beat.resolution.partner_clip_id if beat.resolution else None),
                pair_id=None,
                score=1.0,
                status="matched",
                candidates_top5=[gen_cand, *prev_cands[:4]],
            )

        return updated, traces
