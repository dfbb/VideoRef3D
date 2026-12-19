"""Static cache-friendly director prompts, JSON fence extraction, and deterministic fallback DSL."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel

from videoref3d.schema import (
    ACTION_CATEGORIES,
    ACTOR_DEFAULT_COLORS,
    CAMERA_PRESETS,
    DEFAULT_DURATION_FRAMES,
    ERGONOMIC_PROPS,
    FPS,
    SPATIAL_RELATIONS,
    VREF22_CANONICAL_HEIGHT_M,
    VREF22_JOINTS,
    ActorSpec,
    BeatSpec,
    CameraRules,
    DefaultApplied,
    PatchOp,
    ProjectState,
    PropEvent,
    PropSpec,
    ShotDSL,
    ShotSpec,
    SpatialRelation,
    SpawnSpec,
)

_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*\n?(.*?)```", re.DOTALL)


class PatchEnvelope(BaseModel):
    """Wrapper schema for incremental LLM patch output (`{"ops": [...]}`)."""

    ops: list[PatchOp]


SHOT_DSL_JSON_SCHEMA: dict[str, Any] = ShotDSL.model_json_schema()
PATCH_OPS_JSON_SCHEMA: dict[str, Any] = PatchEnvelope.model_json_schema()


def _format_ergonomic_props() -> str:
    return ", ".join(
        f"{kind}: [{w}, {h}, {d}]" for kind, (w, h, d) in ERGONOMIC_PROPS.items()
    )


def _build_director_system_prompt() -> str:
    categories = ", ".join(ACTION_CATEGORIES)
    presets = ", ".join(CAMERA_PRESETS)
    relations = ", ".join(SPATIAL_RELATIONS)
    joints = ", ".join(VREF22_JOINTS)
    props = _format_ergonomic_props()
    return (
        "You are the VideoRef3D 3D animation previsualization director planner.\n"
        "Output ONLY a single valid JSON object conforming to the ShotDSL schema (no prose).\n\n"
        "## World & Time Conventions\n"
        "- Coordinate system: right-handed Y-up, +Z forward, 1.0 = 1 meter, floor Y = 0.\n"
        "- Time: strict integer 24 FPS, half-open frame ranges [start, end) with 0 <= start < end "
        "<= duration_frames.\n"
        "- Quaternions: strictly unit [x, y, z, w] order. Angles (yaw_deg, azimuth_deg, roll_deg) "
        "are in degrees.\n\n"
        "## ShotDSL Schema Summary\n"
        "- title (str), duration_frames (int > 0, default 240), fps (int, 24)\n"
        "- props[]: {id, label, kind, size:[wx,hy,dz], position:[x,y,z], rotation_xyzw:[x,y,z,w], "
        "yaw_deg, color, display_mode:'solid'|'wireframe'|'ghost', mode:'static'|'dynamic', "
        "walkable_top:bool, relation?:{relation,target_id,distance_m}, prop_events[]}. "
        "Supported low-poly prop kinds: crate, table, wall, pillar, car, bar, ledge, platform, "
        "sword, blade, staff, pistol, pan, stool, ring, bag.\n"
        "- actors[]: {id, name, color, mannequin_id, height_m (0.8..2.6, default 1.760515), "
        "spawn:{position:[x,y,z], yaw_deg, relation?, facing_actor_id?}, "
        "hand_pose:'relaxed'|'fist'|'open'}\n"
        "- beats[]: {id, frames:[start,end], mode:'single'|'paired', actor_id? (single), "
        "attacker? & defender? (paired, distinct), category, "
        "query (third-person 'A person ...' pure physical English motion prompt, 12-30 words), "
        "defender_query (for paired beats: third-person 'A person ...' pure physical reaction/defense prompt, 12-30 words), "
        "generator?:'auto'|'hymotion'|'kimodo'|'library', "
        "tags[], waypoints_2d:[[x,z],...], altitude_y?:[y0,y1,...] (optional meters above floor ONLY for flying/hovering/diving/takeoff, e.g. [5.0,0.0] to dive to ground or [0.0,3.5] to take off; omit or [] for grounded beats), "
        "blend_in_frames (0..30), hand_pose?, "
        "contact?:{hit_frame (strictly inside [start,end)), bone_a (ONLY a vref22 human joint, NEVER a prop), "
        "bone_b (ONLY a vref22 human joint, NEVER a prop), hitstop_frames (0..12), "
        "impulse_shake (0..2), target_dist_m (0..0.5)}}\n"
        "- camera_rules: {enforce_180_axis:bool, axis_side:1|-1, avoid_occlusion:bool, "
        "max_angular_vel_deg_per_frame, default_lens_mm, sensor_height_mm}\n"
        "- shots[]: {id, frames:[start,end], preset, subject_ids[], lens_mm (10..200), "
        "distance_m (0.5..40), height_m (0.1..20), azimuth_deg, roll_deg, shake_intensity (0..2), "
        "cross_axis_allowed:bool, notes}\n"
        "- defaults_applied[]: {path, value, reason} (log every assumption made for underspecified "
        "prompts).\n\n"
        "## Action Generation & Retrieval Rules\n"
        "- Do NOT invent library IDs or filenames. Emit semantic `category`, `tags`, and native neural-mocap "
        "ENGLISH `query` (plus `defender_query` on every paired beat).\n"
        "- CRITICAL Motion Prompt Format (matches HY-Motion-1.0 & Kimodo training distribution):\n"
        "  1. Start EVERY `query` and `defender_query` with 'A person ...' (third-person singular, 12-30 words).\n"
        "  2. Focus on 1-2 clean sequential body/limb/footwork actions per beat (e.g. 'A person stands upright, "
        "steps forward with the left foot, and throws a fast left jab followed by a right cross.').\n"
        "  3. NEVER include VFX/glowing/energy/aura/shockwave/lightning, clothing/armor/appearance, "
        "environment/grass/concrete/height-in-meters, camera angles, or multi-person words ('opponent', 'heroine').\n"
        "  4. Keep natural upright posture or compact front-back boxing/athletic footwork (shoulder-width feet). "
        "NEVER write 'wide stance', 'plant both feet wide', 'drop hips low', 'crouch low', or 'horse stance' "
        "unless the user explicitly asks for a squat or horse stance.\n"
        "- Group choreography into coherent 3-8 second action phrases (72-192 frames per beat; ~2-3 beats "
        "for 6s, ~3-5 beats for 10-15s, ~6-8 beats for 30s) rather than tiny 1-second fragments. "
        "Every beat MUST satisfy 0 <= start < end <= duration_frames.\n"
        "- For flying/air-to-ground scenes, use `altitude_y` on the beat (e.g. [5.0, 5.0] to hover, [5.0, 0.0] "
        "to dive down to ground combat, [0.0, 4.0] to ascend) so grounded exchanges actually happen at floor Y=0.\n"
        "- Set `contact.bone_a` and `contact.bone_b` strictly to valid vref22 human joint names (NEVER prop "
        "names); model weapon/prop hits via `prop_events` (attach_socket / impulse / keyframe).\n\n"
        f"## Allowed Action Categories (16)\n{categories}\n\n"
        f"## Allowed Camera Presets (32)\n{presets}\n\n"
        f"## Ergonomic Prop Defaults [width_x, height_y, depth_z] (meters)\n{props}\n\n"
        f"## Spatial Relations\n{relations}\n\n"
        f"## Canonical vref22 Joint Names (for contact bones & socket_bone)\n{joints}\n\n"
        "## Dynamic Prop Events (set prop.mode='dynamic')\n"
        "- attach_socket: {id, kind:'attach_socket', frames:[start,end], actor_id, socket_bone, "
        "local_offset:[x,y,z], local_rot_xyzw:[x,y,z,w]} (e.g. RightHand/LeftHand pickup/carry).\n"
        "- impulse: {id, kind:'impulse', frame, velocity_xyz:[vx,vy,vz], "
        "angular_velocity_xyz:[wx,wy,wz], restitution (0..1), friction (0..2)} (kicked/thrown).\n"
        "- keyframe: {id, kind:'keyframe', frame, position:[x,y,z], rotation_xyzw?:[x,y,z,w], "
        "interpolation:'linear'|'bezier'}.\n\n"
        "## Cinematography & 180-Degree Line-of-Action Rule\n"
        "- Keep camera_rules.enforce_180_axis=true and keep consecutive shots on the same side of "
        "the primary actor line-of-action unless an intentional crossing sets "
        "cross_axis_allowed=true.\n"
        "- `azimuth_deg=0` is perpendicular to the actors' line-of-action on the allowed 180-deg side "
        "(prefer `-65..+65`; NEVER set `azimuth_deg=±90` which sits directly on the line-of-action).\n"
        "- Keep `subject_ids` in consistent order `[actorA, actorB]` across shots (only reverse order on "
        "`over_the_shoulder` when intentionally framing over B's shoulder toward A).\n"
        "- Keep camera motion cinematic and steady: prefer shot lengths >= 36-48 frames (1.5-2.0s+), "
        "`shake_intensity` in `0.0..0.35` (0.0 for static/establishing, <=0.5 even for intense action), "
        "and `contact.impulse_shake` in `0.2..0.6`.\n"
        "- Ensure shots cover [0, duration_frames) cleanly with no frame bounds overflow.\n"
        "- Default 2-fighter close-combat spacing is 1.8-2.5 m with >= 0.40 m prop clearance.\n"
    )


def _build_patch_system_prompt() -> str:
    categories = ", ".join(ACTION_CATEGORIES)
    presets = ", ".join(CAMERA_PRESETS)
    return (
        "You are the VideoRef3D incremental scene patch planner.\n"
        "Output ONLY a single JSON object of shape {\"ops\": [PatchOp, ...]} (no prose).\n\n"
        "## PatchOp Schema\n"
        "- op: 'add' | 'replace' | 'remove' | 'set'\n"
        "- path: dot-delimited canonical path, e.g. beat.<id>.query, beat.<id>.frames, "
        "shot.<id>.preset, shot.<id>.lens_mm, actor.<id>.spawn.position, prop.<id>.position, "
        "prop.<id>.prop_events, pose.<actor_id>.<joint>@<frame>, camera_rules.enforce_180_axis.\n"
        "- value: replacement payload (omit or null for 'remove').\n\n"
        "## Strict Lock Rule\n"
        "- NEVER modify, replace, set, or remove any locked path, any descendant under a locked "
        "path, or any ancestor container of a locked path.\n"
        "- Respect integer 24 FPS half-open [start, end) ranges within [0, duration_frames).\n"
        "- Preserve unit [x, y, z, w] quaternions and the 180-degree line-of-action rule.\n\n"
        f"## Allowed Action Categories (16)\n{categories}\n\n"
        f"## Allowed Camera Presets (32)\n{presets}\n"
    )


# Static module-level constants for maximum provider prompt-caching hit rates.
DIRECTOR_SYSTEM_PROMPT: str = _build_director_system_prompt()
PATCH_SYSTEM_PROMPT: str = _build_patch_system_prompt()


def _iter_balanced_brace_slices(text: str) -> list[str]:
    """Return candidate top-level `{...}` substrings while ignoring braces inside JSON strings."""
    candidates: list[str] = []
    n = len(text)
    search_from = 0

    while search_from < n:
        start = text.find("{", search_from)
        if start == -1:
            break
        depth = 0
        in_string = False
        escaped = False
        matched_end = -1
        for i in range(start, n):
            ch = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    matched_end = i
                    break
        if matched_end != -1:
            candidates.append(text[start : matched_end + 1])
        search_from = start + 1

    return candidates


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object dict from raw, markdown-fenced, or chatter-wrapped LLM text."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("Empty LLM response; expected JSON object")

    saw_non_dict_json = False

    # 1. Direct JSON parse fast-path
    if stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(stripped)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            return parsed
        if parsed is not None:
            saw_non_dict_json = True

    # 2. Markdown code fences (```json ... ``` or ``` ... ```)
    for match in _FENCE_RE.finditer(stripped):
        block = match.group(1).strip()
        if not block:
            continue
        try:
            parsed = json.loads(block)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
        saw_non_dict_json = True

    # 3. Balanced-brace scan across prose / unclosed fences
    for candidate in _iter_balanced_brace_slices(stripped):
        try:
            parsed = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed

    if saw_non_dict_json:
        raise ValueError("Expected JSON object (dict) in LLM response, got non-object JSON")
    raise ValueError("No valid JSON object found in LLM response")


def build_default_title(prompt: str) -> str:
    """Derive a concise deterministic scene title from the user prompt."""
    cleaned = " ".join(prompt.strip().split())
    if not cleaned:
        return "Two-Fighter Clash"
    if len(cleaned) <= 48:
        return cleaned
    return f"{cleaned[:45].rstrip()}..."


def _split_four_phases(duration_frames: int) -> tuple[int, int, int]:
    """Split duration_frames >= 4 into 4 strictly positive integer phase boundaries."""
    t1 = max(1, duration_frames // 4)
    t2 = max(t1 + 1, duration_frames // 2)
    t3 = max(t2 + 1, (3 * duration_frames) // 4)
    if t3 >= duration_frames:
        t3 = duration_frames - 1
        t2 = min(t2, t3 - 1)
        t1 = min(t1, t2 - 1)
    return int(t1), int(t2), int(t3)


def build_default_beats_dicts(actor_ids: Sequence[str], duration_frames: int) -> list[dict[str, Any]]:
    """Construct valid deterministic beat dicts covering [0, duration_frames)."""
    if not actor_ids:
        return []
    primary = actor_ids[0]
    if len(actor_ids) == 1:
        return [
            {
                "id": "b1_idle",
                "frames": [0, int(duration_frames)],
                "mode": "single",
                "actor_id": primary,
                "category": "idle",
                "query": "ready stance idle",
                "tags": ["idle", "default"],
            }
        ]

    secondary = actor_ids[1]
    if duration_frames < 4:
        return [
            {
                "id": "b1_clash",
                "frames": [0, int(duration_frames)],
                "mode": "paired",
                "attacker": primary,
                "defender": secondary,
                "category": "paired_strike",
                "query": "close combat strike block",
                "tags": ["combat", "paired"],
            }
        ]

    t1, t2, t3 = _split_four_phases(duration_frames)
    hit1 = min(t2 - 1, max(t1, t1 + (t2 - t1) // 2))
    hit2 = min(t3 - 1, max(t2, t2 + (t3 - t2) // 2))
    hitstop1 = min(3, max(0, (t2 - t1) // 8))
    hitstop2 = min(3, max(0, (t3 - t2) // 8))

    beats: list[dict[str, Any]] = [
        {
            "id": "b1_a",
            "frames": [0, t1],
            "mode": "single",
            "actor_id": primary,
            "category": "locomotion",
            "query": "martial arts rush approach forward",
            "tags": ["approach", "combat"],
            "waypoints_2d": [[-1.1, 0.0], [-0.75, 0.0]],
        },
        {
            "id": "b1_b",
            "frames": [0, t1],
            "mode": "single",
            "actor_id": secondary,
            "category": "combat_block",
            "query": "combat guard stance ready",
            "tags": ["guard", "combat"],
        },
        {
            "id": "b2_clash",
            "frames": [t1, t2],
            "mode": "paired",
            "attacker": primary,
            "defender": secondary,
            "category": "paired_strike",
            "query": "flying high kick blocked",
            "tags": ["kick", "block", "paired"],
            "contact": {
                "hit_frame": int(hit1),
                "bone_a": "RightFoot",
                "bone_b": "LeftForeArm",
                "hitstop_frames": int(hitstop1),
                "impulse_shake": 0.35,
                "target_dist_m": 0.06,
            },
        },
        {
            "id": "b3_counter",
            "frames": [t2, t3],
            "mode": "paired",
            "attacker": secondary,
            "defender": primary,
            "category": "paired_strike",
            "query": "counter punch straight strike hit",
            "tags": ["punch", "counter", "paired"],
            "contact": {
                "hit_frame": int(hit2),
                "bone_a": "RightHand",
                "bone_b": "Chest",
                "hitstop_frames": int(hitstop2),
                "impulse_shake": 0.45,
                "target_dist_m": 0.06,
            },
        },
        {
            "id": "b4_a",
            "frames": [t3, int(duration_frames)],
            "mode": "single",
            "actor_id": primary,
            "category": "combat_fall",
            "query": "knockback stagger fall recovery",
            "tags": ["stagger", "recovery", "combat"],
        },
        {
            "id": "b4_b",
            "frames": [t3, int(duration_frames)],
            "mode": "single",
            "actor_id": secondary,
            "category": "idle",
            "query": "fighting stance idle watch",
            "tags": ["idle", "combat"],
        },
    ]

    for extra_id in actor_ids[2:]:
        beats.append(
            {
                "id": f"b_idle_{extra_id}",
                "frames": [0, int(duration_frames)],
                "mode": "single",
                "actor_id": extra_id,
                "category": "idle",
                "query": "ready stance watch fight",
                "tags": ["idle", "default"],
            }
        )
    return beats


def build_default_shots_dicts(actor_ids: Sequence[str], duration_frames: int) -> list[dict[str, Any]]:
    """Construct deterministic multi-camera shots respecting the 180-degree rule."""
    subjects = list(actor_ids[:2]) if actor_ids else []
    rev_subjects = list(reversed(subjects)) if len(subjects) == 2 else subjects

    if duration_frames < 4:
        return [
            {
                "id": "s1",
                "frames": [0, int(duration_frames)],
                "preset": "two_shot",
                "subject_ids": subjects,
                "lens_mm": 35.0,
                "distance_m": 4.2,
                "height_m": 1.5,
                "azimuth_deg": 0.0,
                "notes": "Default establishing two-shot",
            }
        ]

    t1, t2, t3 = _split_four_phases(duration_frames)
    return [
        {
            "id": "s1",
            "frames": [0, t1],
            "preset": "low_angle_dolly_in",
            "subject_ids": subjects,
            "lens_mm": 35.0,
            "distance_m": 4.6,
            "height_m": 1.2,
            "azimuth_deg": 0.0,
            "notes": "Establishing approach on +Z axis side",
        },
        {
            "id": "s2",
            "frames": [t1, t2],
            "preset": "fast_orbit",
            "subject_ids": subjects,
            "lens_mm": 40.0,
            "distance_m": 3.6,
            "height_m": 1.5,
            "azimuth_deg": 15.0,
            "notes": "Opening clash orbit staying on +Z axis side",
        },
        {
            "id": "s3",
            "frames": [t2, t3],
            "preset": "close_up_impact",
            "subject_ids": rev_subjects,
            "lens_mm": 50.0,
            "distance_m": 2.8,
            "height_m": 1.55,
            "azimuth_deg": -15.0,
            "shake_intensity": 0.3,
            "notes": "Counter-strike impact close-up",
        },
        {
            "id": "s4",
            "frames": [t3, int(duration_frames)],
            "preset": "over_the_shoulder",
            "subject_ids": subjects,
            "lens_mm": 35.0,
            "distance_m": 4.0,
            "height_m": 1.6,
            "azimuth_deg": 10.0,
            "notes": "Recovery follow-through framing",
        },
    ]


def build_deterministic_fallback_dsl(
    prompt: str,
    duration_frames: int = DEFAULT_DURATION_FRAMES,
    seed: int = 42,
) -> tuple[ShotDSL, list[DefaultApplied]]:
    """Build a valid seeded 2-fighter, 2-crate, multi-camera fallback ShotDSL."""
    if duration_frames <= 0:
        raise ValueError(f"duration_frames must be positive, got {duration_frames}")

    rng = random.Random(seed)
    z_jitter_1 = round(rng.uniform(-0.2, 0.2), 2)
    z_jitter_2 = round(rng.uniform(-0.2, 0.2), 2)
    crate_size = ERGONOMIC_PROPS["crate"]
    crate_half_y = crate_size[1] / 2.0

    crate_2_events: list[PropEvent] = []
    if duration_frames >= 4:
        _, t2, t3 = _split_four_phases(duration_frames)
        impulse_frame = min(duration_frames - 1, t2 + max(0, (t3 - t2) // 2))
        crate_2_events.append(
            PropEvent(
                id="ev_crate2_kick",
                kind="impulse",
                frame=int(impulse_frame),
                velocity_xyz=(2.2, 1.4, -0.8),
                angular_velocity_xyz=(0.0, 1.5, -2.0),
                restitution=0.25,
                friction=0.6,
            )
        )

    props = [
        PropSpec(
            id="crate_1",
            label="crate",
            kind="crate",
            size=crate_size,
            position=(-2.6, crate_half_y, -1.6 + z_jitter_1),
            mode="static",
            walkable_top=True,
        ),
        PropSpec(
            id="crate_2",
            label="crate",
            kind="crate",
            size=crate_size,
            position=(2.4, crate_half_y, -1.4 + z_jitter_2),
            mode="dynamic",
            walkable_top=True,
            prop_events=crate_2_events,
        ),
    ]

    actors = [
        ActorSpec(
            id="A",
            name="Fighter A",
            color=ACTOR_DEFAULT_COLORS[0],
            mannequin_id="kimodo-soma77",
            height_m=VREF22_CANONICAL_HEIGHT_M,
            spawn=SpawnSpec(
                position=(-1.1, 0.0, 0.0),
                yaw_deg=90.0,
                facing_actor_id="B",
            ),
            hand_pose="fist",
        ),
        ActorSpec(
            id="B",
            name="Fighter B",
            color=ACTOR_DEFAULT_COLORS[1],
            mannequin_id="kimodo-soma77",
            height_m=VREF22_CANONICAL_HEIGHT_M,
            spawn=SpawnSpec(
                position=(1.1, 0.0, 0.0),
                yaw_deg=-90.0,
                relation=SpatialRelation(relation="facing", target_id="A", distance_m=2.2),
                facing_actor_id="A",
            ),
            hand_pose="fist",
        ),
    ]

    beats = [
        BeatSpec.model_validate(item)
        for item in build_default_beats_dicts(["A", "B"], duration_frames)
    ]
    shots = [
        ShotSpec.model_validate(item)
        for item in build_default_shots_dicts(["A", "B"], duration_frames)
    ]

    defaults = [
        DefaultApplied(
            path="fallback",
            value="deterministic_fight_template",
            reason=f"Synthesized seeded fallback ShotDSL (seed={seed})",
        ),
        DefaultApplied(
            path="actors",
            value=["A", "B"],
            reason="Default 2-fighter cast spaced 2.2 m apart at canonical 1.7605 m height",
        ),
        DefaultApplied(
            path="props",
            value=["crate_1", "crate_2"],
            reason=f"Default 2 ergonomic crates sized {list(crate_size)} m (1 static, 1 dynamic)",
        ),
        DefaultApplied(
            path="beats",
            value=[b.id for b in beats],
            reason=f"Default action beat breakdown covering [0, {duration_frames}) at {FPS} FPS",
        ),
        DefaultApplied(
            path="shots",
            value=[s.id for s in shots],
            reason="Default multi-camera cut sequence with enforce_180_axis=true",
        ),
    ]

    dsl = ShotDSL(
        title=build_default_title(prompt),
        duration_frames=int(duration_frames),
        fps=FPS,
        props=props,
        actors=actors,
        beats=beats,
        camera_rules=CameraRules(enforce_180_axis=True, axis_side=1, avoid_occlusion=True),
        shots=shots,
        defaults_applied=list(defaults),
    )
    return dsl, defaults


def build_plan_user_prompt(prompt: str, duration_frames: int, seed: int) -> str:
    """Build the compact user prompt for ShotDSL planning."""
    duration_sec = duration_frames / FPS
    return (
        f"Plan a ShotDSL JSON object for the following scene request.\n"
        f"Target duration_frames: {duration_frames} ({duration_sec:.2f} s at {FPS} FPS).\n"
        f"Deterministic layout seed: {seed}.\n"
        f"User prompt: {prompt.strip()}\n"
        "CRITICAL: Even if the user prompt is in Chinese, write EVERY beat's `query` and "
        "(for paired beats) `defender_query` in clean third-person ENGLISH starting with 'A person ...' "
        "(12-30 words, 1-2 pure body/limb/footwork actions, natural upright or compact front-back stance; "
        "NO VFX/energy/glowing, NO scenery/height text, NO armor/clothing, NO 'wide stance' or 'drop hips low'). "
        "For aerial/flying/dive scenes, encode vertical elevation changes via `altitude_y` (e.g. [5.0, 0.0] to land). "
        "Group beats into 3-8s phrases, use ONLY vref22 human joints in contact.bone_a/bone_b, "
        "and ensure 0 <= start < end <= duration_frames.\n"
        "Return ONLY the raw JSON object."
    )


def build_repair_user_prompt(
    original_prompt: str,
    previous_output: str,
    errors: Sequence[str],
    duration_frames: int,
) -> str:
    """Build a compact single-shot repair request listing validation errors."""
    error_lines = "\n".join(f"- {err}" for err in errors[:12])
    snippet = previous_output.strip()
    if len(snippet) > 2500:
        snippet = f"{snippet[:2500]}...[truncated]"
    return (
        "Your previous ShotDSL JSON failed strict validation. Fix ALL errors below and return "
        "ONLY the corrected ShotDSL JSON object.\n"
        f"Original prompt: {original_prompt.strip()}\n"
        f"Required duration_frames: {duration_frames} (fps={FPS}, half-open [start, end)).\n"
        f"Validation errors:\n{error_lines}\n\n"
        f"Previous output:\n{snippet}"
    )


def build_patch_user_prompt(
    project: ProjectState,
    instruction: str,
    target_ids: Sequence[str] | None = None,
) -> str:
    """Build a compact state summary + lock list for incremental patch generation."""
    compact_state = {
        "id": project.id,
        "name": project.name,
        "rev": project.rev,
        "fps": project.fps,
        "duration_frames": project.duration_frames,
        "stage_bounds_xz": list(project.stage.bounds_xz),
        "props": [
            {
                "id": p.id,
                "kind": p.kind,
                "mode": p.mode,
                "size": list(p.size),
                "position": list(p.position),
                "num_events": len(p.prop_events),
            }
            for p in project.stage.props
        ],
        "actors": [
            {
                "id": a.id,
                "name": a.name,
                "height_m": a.height_m,
                "spawn_pos": list(a.spawn.position),
                "spawn_yaw_deg": a.spawn.yaw_deg,
            }
            for a in project.cast
        ],
        "beats": [
            {
                "id": b.id,
                "frames": [b.frames.start, b.frames.end],
                "mode": b.mode,
                "actor_id": b.actor_id,
                "attacker": b.attacker,
                "defender": b.defender,
                "category": b.category,
                "query": b.query,
            }
            for b in project.beats
        ],
        "shots": [
            {
                "id": s.id,
                "frames": [s.frames.start, s.frames.end],
                "preset": s.preset,
                "subject_ids": s.subject_ids,
                "lens_mm": s.lens_mm,
            }
            for s in project.shots
        ],
        "locked_paths": [lock.path for lock in project.locks],
        "target_ids": list(target_ids) if target_ids else [],
    }
    state_json = json.dumps(compact_state, ensure_ascii=False, separators=(",", ":"))
    return (
        f"Current project summary:\n{state_json}\n\n"
        f"Edit instruction: {instruction.strip()}\n"
        "Return ONLY {\"ops\": [...]} avoiding all locked_paths."
    )


def build_patch_repair_user_prompt(
    instruction: str,
    previous_output: str,
    errors: Sequence[str],
    lock_paths: Sequence[str],
) -> str:
    """Build a compact single-shot repair request for invalid patch output."""
    error_lines = "\n".join(f"- {err}" for err in errors[:12])
    snippet = previous_output.strip()
    if len(snippet) > 1800:
        snippet = f"{snippet[:1800]}...[truncated]"
    locks_json = json.dumps(list(lock_paths), ensure_ascii=False)
    return (
        "Your previous patch JSON failed validation. Fix ALL errors and return ONLY "
        "{\"ops\": [PatchOp, ...]}.\n"
        f"Instruction: {instruction.strip()}\n"
        f"Locked paths (DO NOT touch): {locks_json}\n"
        f"Validation errors:\n{error_lines}\n\n"
        f"Previous output:\n{snippet}"
    )
