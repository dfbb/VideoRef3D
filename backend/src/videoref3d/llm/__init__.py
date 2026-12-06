"""Model-agnostic LLM configuration, 3-protocol client, prompts, and ShotDSL planner."""

from videoref3d.llm.config import (
    DEFAULT_PREFERRED_MODEL,
    LLMModelConfig,
    LLMRegistry,
    LLMType,
    ThinkingMode,
    normalize_base_url,
)
from videoref3d.llm.planner import DirectorPlanner, PatchResult, PlanResult
from videoref3d.llm.prompts import (
    DIRECTOR_SYSTEM_PROMPT,
    PATCH_OPS_JSON_SCHEMA,
    PATCH_SYSTEM_PROMPT,
    SHOT_DSL_JSON_SCHEMA,
    PatchEnvelope,
    build_deterministic_fallback_dsl,
    build_patch_user_prompt,
    build_plan_user_prompt,
    extract_json_object,
)
from videoref3d.llm.providers import LLMClient, LLMProviderError, LLMResponse, build_endpoint_url

__all__ = [
    "DEFAULT_PREFERRED_MODEL",
    "DIRECTOR_SYSTEM_PROMPT",
    "PATCH_OPS_JSON_SCHEMA",
    "PATCH_SYSTEM_PROMPT",
    "SHOT_DSL_JSON_SCHEMA",
    "DirectorPlanner",
    "LLMClient",
    "LLMModelConfig",
    "LLMProviderError",
    "LLMRegistry",
    "LLMResponse",
    "LLMType",
    "PatchEnvelope",
    "PatchResult",
    "PlanResult",
    "ThinkingMode",
    "build_deterministic_fallback_dsl",
    "build_endpoint_url",
    "build_patch_user_prompt",
    "build_plan_user_prompt",
    "extract_json_object",
    "normalize_base_url",
]
