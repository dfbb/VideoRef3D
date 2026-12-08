"""Zero-cost rule-based bilingual captioner and optional batched LLM captioner."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from videoref3d.llm.prompts import extract_json_object
from videoref3d.llm.providers import LLMClient, LLMProviderError
from videoref3d.schema.constants import ACTION_CATEGORIES

_VALID_CATEGORIES: frozenset[str] = frozenset(ACTION_CATEGORIES)

_SEP_RE = re.compile(r"[/\\_\-.\s]+")
_DECODED_SEP_RE = re.compile(r"[/\\_\-\s]+")
_DECODED_EXT_RE = re.compile(r"\.[A-Za-z0-9]{2,10}$")
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]+")
_CAMEL_1_RE = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_2_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_VERSION_RE = re.compile(r"^v\d+$", re.IGNORECASE)

_NOISE_TOKENS = frozenset(
    {
        "fbx",
        "bvh",
        "glb",
        "gltf",
        "npz",
        "vrefclip",
        "anim",
        "animation",
        "bake",
        "baked",
        "export",
        "final",
        "mixamo",
        "ue4",
        "ue5",
        "soma",
        "smplx",
        "take",
        "clip",
        "raw",
        "rm",
        "ip",
        "inplace",
        "rootmotion",
    }
)

_ROLE_MAP: dict[str, str] = {
    "atk": "attacker",
    "attack": "attacker",
    "attacker": "attacker",
    "striker": "attacker",
    "p1": "attacker",
    "def": "defender",
    "defense": "defender",
    "defend": "defender",
    "defender": "defender",
    "victim": "defender",
    "target": "defender",
    "p2": "defender",
}

_STYLE_ZH: dict[str, str] = {
    "karate": "空手道",
    "boxing": "拳击",
    "box": "拳击",
    "muay": "泰拳",
    "thai": "泰拳",
    "kungfu": "功夫",
    "wushu": "武术",
    "taekwondo": "跆拳道",
    "tkd": "跆拳道",
    "judo": "柔道",
    "mma": "综合格斗",
    "capoeira": "卡波耶拉",
    "ninja": "忍者",
    "stealth": "潜行",
    "sneak": "潜行",
    "sword": "剑术",
    "martial": "武术",
    "street": "街头格斗",
}

_CATEGORY_ZH: dict[str, str] = {
    "idle": "站立待机",
    "locomotion": "移动步态",
    "turn": "转身",
    "dodge": "闪避",
    "combat_punch": "拳击攻击",
    "combat_kick": "踢击",
    "combat_block": "格挡防御",
    "combat_hit": "受击反应",
    "combat_grapple": "擒拿摔投",
    "combat_fall": "击倒倒地",
    "getup": "起身",
    "acrobatic": "特技翻滚",
    "prop_interact": "道具交互",
    "gesture": "姿态手势",
    "paired_strike": "双人打击对抗",
    "paired_grapple": "双人擒拿对抗",
}

_CATEGORY_EN: dict[str, str] = {
    "idle": "idle stance",
    "locomotion": "locomotion",
    "turn": "turn",
    "dodge": "dodge",
    "combat_punch": "punch strike",
    "combat_kick": "kick",
    "combat_block": "block guard",
    "combat_hit": "hit reaction",
    "combat_grapple": "grapple throw",
    "combat_fall": "knockdown fall",
    "getup": "get up",
    "acrobatic": "acrobatic move",
    "prop_interact": "prop interaction",
    "gesture": "gesture",
    "paired_strike": "paired strike",
    "paired_grapple": "paired grapple",
}

# Ordered keyword match rules strictly mapping into ACTION_CATEGORIES.
_CATEGORY_RULES: tuple[tuple[str, frozenset[str]], ...] = (
    ("paired_grapple", frozenset({"pairgrapple", "pairedgrapple"})),
    ("paired_strike", frozenset({"pairstrike", "pairedstrike", "duel"})),
    (
        "combat_kick",
        frozenset(
            {
                "kick",
                "kicking",
                "roundhouse",
                "sidekick",
                "frontkick",
                "backkick",
                "highkick",
                "lowkick",
                "sweep",
                "knee",
                "stomp",
                "axe",
                "crescent",
                "spinkick",
                "dropkick",
            }
        ),
    ),
    (
        "combat_punch",
        frozenset(
            {
                "punch",
                "punching",
                "jab",
                "cross",
                "hook",
                "uppercut",
                "elbow",
                "slap",
                "palm",
                "chop",
                "backfist",
                "haymaker",
                "fist",
                "strike",
                "slash",
                "combo",
                "smash",
            }
        ),
    ),
    (
        "combat_block",
        frozenset({"block", "blocking", "parry", "parrying", "guard", "deflect", "shield", "brace", "cover"}),
    ),
    (
        "combat_fall",
        frozenset({"fall", "falling", "knockdown", "knockback", "death", "die", "collapse", "ko", "tripped"}),
    ),
    (
        "getup",
        frozenset({"getup", "standup", "rise", "rising", "recover", "recovery", "kipup"}),
    ),
    (
        "combat_hit",
        frozenset({"hit", "stagger", "flinch", "hurt", "damage", "react", "reaction", "recoil", "stunned"}),
    ),
    (
        "combat_grapple",
        frozenset({"grapple", "grab", "throw", "takedown", "slam", "choke", "wrestle", "clinch", "shove", "push"}),
    ),
    (
        "dodge",
        frozenset({"dodge", "evade", "weave", "slip", "duck", "sidestep", "bob", "dashback"}),
    ),
    (
        "acrobatic",
        frozenset({"flip", "backflip", "frontflip", "roll", "somersault", "cartwheel", "vault", "jump", "leap", "hop", "parkour"}),
    ),
    (
        "prop_interact",
        frozenset({"pickup", "pick", "carry", "lift", "open", "close", "sit", "climb", "crate", "chair", "table", "door", "drink", "hold"}),
    ),
    (
        "turn",
        frozenset({"turn", "turning", "pivot", "rotate", "spin"}),
    ),
    (
        "locomotion",
        frozenset({"walk", "walking", "run", "running", "jog", "jogging", "sprint", "strafe", "step", "advance", "retreat", "crawl", "dash", "sneak"}),
    ),
    (
        "gesture",
        frozenset({"wave", "nod", "agree", "shake", "headshake", "point", "clap", "bow", "taunt", "cheer", "talk", "salute", "shrug", "sad", "angry", "laugh"}),
    ),
    (
        "idle",
        frozenset({"idle", "stand", "standing", "wait", "breathing", "breathe", "pose", "ready", "stance", "crouch", "rest"}),
    ),
)

_HIGH_TOKENS = frozenset({"high", "head", "overhead", "jump", "jumping", "flying", "air", "aerial", "upper", "sky"})
_LOW_TOKENS = frozenset({"low", "sweep", "crouch", "crouching", "ground", "shin", "ankle", "floor", "prone", "kneel"})
_INTENSITY_HIGH = frozenset(
    {"heavy", "power", "strong", "fast", "sprint", "flying", "spin", "spinning", "combo", "hard", "smash", "slam", "high", "roundhouse", "uppercut", "haymaker", "dropkick"}
)
_INTENSITY_LOW = frozenset(
    {"light", "soft", "slow", "idle", "relax", "relaxed", "calm", "subtle", "walk", "gentle", "pose", "breathing", "wait"}
)

_TOKEN_ZH_EXTRA: dict[str, str] = {
    "high": "高位",
    "low": "低位",
    "mid": "中位",
    "kick": "踢击",
    "punch": "出拳",
    "jab": "刺拳",
    "cross": "直拳",
    "hook": "摆拳",
    "uppercut": "勾拳",
    "roundhouse": "回旋踢",
    "sweep": "扫腿",
    "flying": "飞踢",
    "block": "格挡",
    "parry": "招架",
    "guard": "架势",
    "dodge": "闪避",
    "weave": "摇闪",
    "stagger": "踉跄",
    "hit": "受击",
    "fall": "倒地",
    "knockdown": "击倒",
    "getup": "起身",
    "walk": "行走",
    "run": "奔跑",
    "sprint": "冲刺",
    "jump": "跳跃",
    "flip": "空翻",
    "roll": "翻滚",
    "turn": "转身",
    "idle": "待机",
    "grab": "抓取",
    "throw": "摔投",
    "grapple": "擒拿",
    "knee": "膝击",
    "elbow": "肘击",
    "counter": "反击",
    "evade": "闪避",
    "melee": "近身",
    "unarmed": "徒手",
}

_TOKEN_ZH_SYNONYMS: dict[str, tuple[str, ...]] = {
    "roundhouse": ("鞭腿", "高鞭腿"),
    "highkick": ("高踢", "高鞭腿"),
    "punch": ("挥拳",),
    "boxing": ("拳击", "挥拳"),
    "unarmed": ("近身",),
    "parry": ("格挡",),
}

_LIMB_ZH: dict[str, str] = {
    "right_leg": "右腿",
    "left_leg": "左腿",
    "both_legs": "双腿",
    "right_arm": "右臂",
    "left_arm": "左臂",
    "both_arms": "双臂",
    "right": "右侧",
    "left": "左侧",
    "full_body": "全身",
}

_ROLE_ZH: dict[str, str] = {
    "attacker": "攻击方",
    "defender": "防御方",
    "neutral": "",
}

_HEIGHT_ZH: dict[str, str] = {
    "high": "高位",
    "mid": "中位",
    "low": "低位",
}


def _split_tokens(text: str) -> list[str]:
    """Split path/filename text on delimiters and CamelCase boundaries."""
    out: list[str] = []
    for chunk in _SEP_RE.split(text):
        if not chunk:
            continue
        expanded = _CAMEL_2_RE.sub(r"\1 \2", chunk)
        expanded = _CAMEL_1_RE.sub(r"\1 \2", expanded)
        for part in expanded.split():
            if part:
                out.append(part)
    return out


def _extract_decoded_zh_tokens(source_path_decoded: str) -> list[str]:
    """Extract ordered, deduplicated Chinese stem and parent-dir tokens from ``source_path_decoded``."""
    raw = source_path_decoded.strip()
    if not raw:
        return []
    parts = [p.strip() for p in re.split(r"[/\\]+", raw) if p.strip()]
    if not parts:
        return []
    stem_part = _DECODED_EXT_RE.sub("", parts[-1])
    candidates: list[str] = [stem_part]
    if len(parts) >= 2:
        candidates.append(parts[-2])

    out: list[str] = []
    seen: set[str] = set()
    for segment in candidates:
        for piece in _DECODED_SEP_RE.split(segment):
            if not piece:
                continue
            for zh_run in _CJK_RE.findall(piece):
                if zh_run and zh_run not in seen:
                    seen.add(zh_run)
                    out.append(zh_run)
    return out


def _infer_category(tokens_lower: Sequence[str], role: str, features: Mapping[str, Any]) -> str:
    token_set = set(tokens_lower)
    # Also form adjacent bigrams to catch e.g. "get" + "up" -> "getup", "stand" + "up" -> "standup"
    bigrams = {f"{tokens_lower[i]}{tokens_lower[i + 1]}" for i in range(len(tokens_lower) - 1)}
    combined = token_set | bigrams

    # Handle paired cues explicitly
    if "paired" in token_set or "pair" in token_set:
        if combined & {"grapple", "throw", "takedown", "clinch", "wrestle"}:
            return "paired_grapple"
        if combined & {"punch", "kick", "strike", "jab", "cross", "block", "parry", "hit", "combat"}:
            return "paired_strike"

    # Special case: "high kick" / "roundhouse" on a defender filename (`Karate_Kick_def.fbx`)
    if role == "defender":
        if combined & {"block", "parry", "guard", "deflect"}:
            return "combat_block"
        if combined & {"fall", "knockdown", "knockback", "death", "collapse"}:
            return "combat_fall"
        if combined & {"dodge", "evade", "weave", "slip", "duck"}:
            return "dodge"
        if combined & {"hit", "stagger", "flinch", "hurt", "react", "reaction", "victim"}:
            return "combat_hit"

    for cat, keywords in _CATEGORY_RULES:
        if combined & keywords:
            return cat

    # Kinematic fallback when filename tokens are opaque (e.g. "clip_0042.fbx")
    disp_m = float(features.get("displacement_m", 0.0))
    if disp_m == 0.0 and isinstance(features.get("displacement_xz"), (int, float)):
        disp_m = float(features["displacement_xz"])
    delta_yaw = abs(float(features.get("delta_yaw_deg", 0.0)))
    has_airtime = bool(features.get("has_airtime", False))
    strikes = features.get("strike_candidates") or []

    if strikes and isinstance(strikes, list):
        first = strikes[0]
        bone = str(first.get("bone", "")) if isinstance(first, Mapping) else ""
        if "Foot" in bone or "Shin" in bone:
            return "combat_kick"
        if "Hand" in bone:
            return "combat_punch"
    if has_airtime:
        return "acrobatic"
    if disp_m > 0.40:
        return "locomotion"
    if delta_yaw > 45.0:
        return "turn"
    return "idle"


def _infer_limb(tokens_lower: Sequence[str], category: str) -> str:
    has_left = any(t in ("l", "left", "lh", "lf") for t in tokens_lower)
    has_right = any(t in ("r", "right", "rh", "rf") for t in tokens_lower)
    is_leg = category == "combat_kick" or bool(
        set(tokens_lower) & {"leg", "foot", "feet", "shin", "knee", "kick", "sweep", "stomp", "lf", "rf"}
    )
    is_arm = category in ("combat_punch", "combat_block") or bool(
        set(tokens_lower) & {"arm", "hand", "fist", "elbow", "palm", "punch", "jab", "cross", "hook", "lh", "rh"}
    )

    if is_leg:
        if has_right and not has_left:
            return "right_leg"
        if has_left and not has_right:
            return "left_leg"
        if has_left and has_right:
            return "both_legs"
        return "right_leg" if category == "combat_kick" else "both_legs"

    if is_arm:
        if has_right and not has_left:
            return "right_arm"
        if has_left and not has_right:
            return "left_arm"
        if has_left and has_right:
            return "both_arms"
        return "right_arm" if category == "combat_punch" else "both_arms"

    if has_right and not has_left:
        return "right"
    if has_left and not has_right:
        return "left"
    return "full_body"


def _infer_hand_pose(category: str) -> str:
    if category in ("combat_punch", "combat_kick", "combat_block", "paired_strike"):
        return "fist"
    if category in ("combat_grapple", "paired_grapple", "prop_interact"):
        return "open"
    return "relaxed"


def rule_caption_clip(
    filename: str,
    rel_dir: str,
    features: Mapping[str, Any],
    *,
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a zero-cost structured bilingual caption from path tokens and kinematic features.

    Optionally consumes ``extra_meta["soma77_meta"]`` (from ``soma77_v1 .npz`` archives) to reuse
    pre-labeled categories, tags, decoded Chinese path tokens, and ``is_in_place`` hints.
    Guaranteed to map ``category`` strictly into the 16 canonical ``ACTION_CATEGORIES``.
    """
    stem = Path(filename).name
    if stem.lower().endswith(".vrefclip.npz"):
        stem = stem[: -len(".vrefclip.npz")]
    else:
        stem = Path(stem).stem

    raw_soma = extra_meta.get("soma77_meta") if isinstance(extra_meta, Mapping) else None
    soma77_meta: Mapping[str, Any] | None = raw_soma if isinstance(raw_soma, Mapping) else None

    dir_tokens = _split_tokens(rel_dir or "")
    file_tokens = _split_tokens(stem)
    all_tokens = [*dir_tokens, *file_tokens]
    tokens_lower = [t.lower() for t in all_tokens]
    file_lower = [t.lower() for t in file_tokens]

    soma_raw_tags: list[str] = []
    soma_tag_tokens_lower: list[str] = []
    zh_source_tokens: list[str] = []
    if soma77_meta is not None:
        raw_tags = soma77_meta.get("tags")
        if isinstance(raw_tags, (list, tuple)):
            for item in raw_tags:
                tag_str = str(item).strip()
                if tag_str:
                    soma_raw_tags.append(tag_str)
                    soma_tag_tokens_lower.extend(t.lower() for t in _split_tokens(tag_str))
        decoded_path = soma77_meta.get("source_path_decoded")
        if isinstance(decoded_path, str) and decoded_path.strip():
            zh_source_tokens = _extract_decoded_zh_tokens(decoded_path)

    enriched_lower = [*tokens_lower, *soma_tag_tokens_lower]

    # Role detection (prefer filename tokens over parent folder)
    role = "neutral"
    for tok in file_lower:
        if tok in _ROLE_MAP:
            role = _ROLE_MAP[tok]
            break
    if role == "neutral":
        for tok in tokens_lower:
            if tok in _ROLE_MAP:
                role = _ROLE_MAP[tok]
                break

    category = _infer_category(tokens_lower, role, features)
    if soma77_meta is not None:
        meta_cat = str(soma77_meta.get("videoref3d_category") or "").strip()
        meta_exact = bool(soma77_meta.get("videoref3d_category_exact", False))
        if meta_cat in _VALID_CATEGORIES and (meta_exact or category in ("idle", "gesture")):
            category = meta_cat
    if category not in _VALID_CATEGORIES:  # pragma: no cover - defensive invariant
        category = "idle"

    token_set = set(enriched_lower)
    limb = _infer_limb(enriched_lower, category)

    if token_set & _HIGH_TOKENS:
        height_level = "high"
    elif token_set & _LOW_TOKENS:
        height_level = "low"
    else:
        height_level = "mid"

    strikes = features.get("strike_candidates") or []
    max_speed = 0.0
    for s in strikes:
        if isinstance(s, Mapping):
            max_speed = max(max_speed, float(s.get("peak_speed_mps", 0.0)))

    if (token_set & _INTENSITY_HIGH) or max_speed >= 6.0 or bool(features.get("has_airtime", False)):
        intensity = "high"
    elif (token_set & _INTENSITY_LOW) or category in ("idle", "gesture"):
        intensity = "low"
    else:
        intensity = "medium"

    # Motion type hint (combine explicit RM/IP token, kinematic feature, and soma77_meta.is_in_place)
    motion_type = str(features.get("motion_type", ""))
    disp_m_val = features.get("displacement_m")
    meta_in_place = soma77_meta.get("is_in_place") if soma77_meta is not None else None
    if "rm" in file_lower or "rootmotion" in file_lower:
        motion_tag = "root_motion"
    elif "ip" in file_lower or "inplace" in file_lower:
        motion_tag = "in_place"
    elif isinstance(meta_in_place, bool) and (
        motion_type not in ("root_motion", "in_place")
        or (isinstance(disp_m_val, (int, float)) and 0.15 <= float(disp_m_val) <= 0.35)
    ):
        motion_tag = "in_place" if meta_in_place else "root_motion"
    elif motion_type in ("root_motion", "in_place"):
        motion_tag = motion_type
    else:
        motion_tag = "in_place"

    # Clean human-readable title
    title_parts: list[str] = []
    for raw_t in file_tokens:
        low = raw_t.lower()
        if low in _NOISE_TOKENS or _VERSION_RE.match(low):
            continue
        if low in ("atk", "def", "p1", "p2"):
            continue
        if len(raw_t) == 1 and low in ("l", "r"):
            title_parts.append(raw_t.upper())
        else:
            title_parts.append(raw_t.capitalize() if raw_t.islower() or raw_t.isupper() else raw_t)
    title = " ".join(title_parts) if title_parts else stem

    # Style tokens
    styles_en: list[str] = []
    styles_zh: list[str] = []
    for tok in enriched_lower:
        if tok in _STYLE_ZH and tok not in styles_en:
            styles_en.append(tok)
            zh = _STYLE_ZH[tok]
            if zh not in styles_zh:
                styles_zh.append(zh)

    # Deduplicated bilingual tags
    tags: list[str] = []
    seen: set[str] = set()

    def _add_tag(tag: str) -> None:
        cleaned = tag.strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            tags.append(cleaned)

    _add_tag(category)
    for tok in enriched_lower:
        if tok in _NOISE_TOKENS or _VERSION_RE.match(tok):
            continue
        if len(tok) == 1 and tok in ("l", "r"):
            continue
        if tok in _ROLE_MAP:
            continue
        _add_tag(tok)
        if tok in _STYLE_ZH:
            _add_tag(_STYLE_ZH[tok])
        if tok in _TOKEN_ZH_EXTRA:
            _add_tag(_TOKEN_ZH_EXTRA[tok])
        for syn in _TOKEN_ZH_SYNONYMS.get(tok, ()):
            _add_tag(syn)
    if "high" in token_set and "kick" in token_set:
        _add_tag("高踢")
        _add_tag("高鞭腿")
    for raw_tag in soma_raw_tags:
        low_tag = raw_tag.lower()
        if low_tag in _NOISE_TOKENS or _VERSION_RE.match(low_tag):
            continue
        _add_tag(raw_tag)
    for zh_tok in zh_source_tokens:
        _add_tag(zh_tok)

    _add_tag(limb)
    _add_tag(_LIMB_ZH.get(limb, ""))
    if height_level != "mid":
        _add_tag(height_level)
        _add_tag(_HEIGHT_ZH[height_level])
    if role != "neutral":
        _add_tag(role)
        _add_tag(_ROLE_ZH[role])
    _add_tag(motion_tag)
    if bool(features.get("is_loopable", False)):
        _add_tag("loop")
        _add_tag("循环")
    if bool(features.get("has_airtime", False)):
        _add_tag("airtime")
        _add_tag("腾空")
    _add_tag(_CATEGORY_ZH[category])

    # Bilingual concise summaries
    role_prefix_en = f"{role.capitalize()} " if role != "neutral" else ""
    style_prefix_en = f"{' '.join(styles_en)} " if styles_en else ""
    height_prefix_en = f"{height_level} " if height_level != "mid" else ""
    limb_str_en = limb.replace("_", " ")
    mtype_en = "root motion" if motion_tag == "root_motion" else "in-place"
    summary_en = (
        f"{role_prefix_en}{style_prefix_en}{height_prefix_en}{_CATEGORY_EN[category]} "
        f"({limb_str_en}, {intensity} intensity, {mtype_en})."
    ).strip()
    summary_en = summary_en[0].upper() + summary_en[1:]

    role_zh = _ROLE_ZH[role]
    style_zh = "".join(styles_zh)
    height_zh = _HEIGHT_ZH[height_level] if height_level != "mid" else ""
    limb_zh = _LIMB_ZH.get(limb, "全身")
    mtype_zh = "位移根运动" if motion_tag == "root_motion" else "原地动作"
    base_zh = f"{role_zh}{style_zh}{height_zh}{_CATEGORY_ZH[category]}动作"
    extra_zh_terms = [t for t in zh_source_tokens if t and t not in base_zh]
    if extra_zh_terms:
        summary_zh = f"{base_zh}：{'、'.join(extra_zh_terms[:3])}（{limb_zh}，{mtype_zh}）。"
    else:
        summary_zh = f"{base_zh}（{limb_zh}，{mtype_zh}）。"

    return {
        "title": title,
        "category": category,
        "motion_type": motion_tag,
        "tags": tags,
        "summary_en": summary_en,
        "summary_zh": summary_zh,
        "limb": limb,
        "height_level": height_level,
        "intensity": intensity,
        "role": role,
        "hand_pose": _infer_hand_pose(category),
    }


_BATCH_CAPTION_SYSTEM_PROMPT = (
    "You are a 3D motion library cataloger for VideoRef3D. "
    "For each input clip item, return a concise bilingual JSON caption with "
    "strict category membership in the allowed enum, accurate tags (English + Chinese), "
    "short summary_en, and short summary_zh. Respond with JSON only."
)


def _build_batch_caption_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["items"],
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["clip_id", "title", "category", "tags", "summary_en", "summary_zh"],
                    "properties": {
                        "clip_id": {"type": "string"},
                        "title": {"type": "string"},
                        "category": {"type": "string", "enum": list(ACTION_CATEGORIES)},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "summary_en": {"type": "string"},
                        "summary_zh": {"type": "string"},
                    },
                },
            }
        },
    }


async def batch_llm_caption(
    items: list[dict[str, Any]],
    client: LLMClient,
    batch_size: int = 50,
) -> dict[str, dict[str, Any]]:
    """Optionally enrich clip captions in batches via an async ``LLMClient``.

    Each element of ``items`` should provide ``clip_id`` plus ``filename`` (and optionally
    ``rel_dir``, ``features``, and precomputed ``rule_caption``). Any provider error,
    malformed JSON, missing item, or invalid ``category`` outside ``ACTION_CATEGORIES``
    cleanly falls back to ``rule_caption_clip``.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if not items:
        return {}

    fallbacks: dict[str, dict[str, Any]] = {}
    compact_inputs: list[dict[str, Any]] = []
    for item in items:
        cid = str(item["clip_id"])
        filename = str(item.get("filename") or item.get("source_file") or cid)
        rel_dir = str(item.get("rel_dir") or "")
        features = item.get("features") if isinstance(item.get("features"), Mapping) else {}
        extra_meta = item.get("extra_meta") if isinstance(item.get("extra_meta"), Mapping) else None
        if isinstance(item.get("rule_caption"), Mapping):
            fb = dict(item["rule_caption"])
            if fb.get("category") not in _VALID_CATEGORIES:
                fb["category"] = rule_caption_clip(filename, rel_dir, features, extra_meta=extra_meta)[
                    "category"
                ]
        else:
            fb = rule_caption_clip(filename, rel_dir, features, extra_meta=extra_meta)
        fallbacks[cid] = fb
        compact_inputs.append(
            {
                "clip_id": cid,
                "filename": filename,
                "rel_dir": rel_dir,
                "duration_frames": features.get("duration_frames"),
                "motion_type": features.get("motion_type"),
                "displacement_m": features.get("displacement_m"),
                "delta_yaw_deg": features.get("delta_yaw_deg"),
                "is_loopable": features.get("is_loopable"),
                "has_airtime": features.get("has_airtime"),
                "rule_hint_category": fb["category"],
            }
        )

    schema = _build_batch_caption_schema()
    results: dict[str, dict[str, Any]] = {}

    for start in range(0, len(compact_inputs), batch_size):
        chunk = compact_inputs[start : start + batch_size]
        chunk_ids = [entry["clip_id"] for entry in chunk]
        user_prompt = (
            "Allowed categories: "
            + ", ".join(ACTION_CATEGORIES)
            + "\nClips JSON:\n"
            + json.dumps(chunk, ensure_ascii=False)
        )
        parsed_by_id: dict[str, Mapping[str, Any]] = {}
        try:
            resp = await client.complete_json(
                system=_BATCH_CAPTION_SYSTEM_PROMPT,
                user=user_prompt,
                json_schema=schema,
                thinking="none",
                schema_name="motion_batch_caption",
            )
            obj = extract_json_object(resp.text)
            raw_items = obj.get("items")
            if isinstance(raw_items, list):
                for entry in raw_items:
                    if isinstance(entry, Mapping) and entry.get("clip_id"):
                        parsed_by_id[str(entry["clip_id"])] = entry
        except (LLMProviderError, ValueError, TypeError):
            parsed_by_id = {}

        for cid in chunk_ids:
            fb = dict(fallbacks[cid])
            llm_entry = parsed_by_id.get(cid)
            if llm_entry is None:
                fb["caption_source"] = "rule_fallback"
                results[cid] = fb
                continue

            cat = str(llm_entry.get("category", "")).strip()
            if cat not in _VALID_CATEGORIES:
                fb["caption_source"] = "rule_fallback"
                results[cid] = fb
                continue

            title = str(llm_entry.get("title") or fb["title"]).strip() or fb["title"]
            summary_en = str(llm_entry.get("summary_en") or "").strip()
            summary_zh = str(llm_entry.get("summary_zh") or "").strip()
            raw_tags = llm_entry.get("tags")
            if isinstance(raw_tags, list):
                tags = list(dict.fromkeys(str(t).strip() for t in raw_tags if str(t).strip()))
            else:
                tags = list(fb.get("tags", []))
            if not summary_en or not summary_zh:
                fb["caption_source"] = "rule_fallback"
                results[cid] = fb
                continue

            merged = dict(fb)
            merged.update(
                {
                    "title": title,
                    "category": cat,
                    "tags": tags or list(fb.get("tags", [])),
                    "summary_en": summary_en,
                    "summary_zh": summary_zh,
                    "hand_pose": _infer_hand_pose(cat),
                    "caption_source": "llm",
                }
            )
            results[cid] = merged

    return results
