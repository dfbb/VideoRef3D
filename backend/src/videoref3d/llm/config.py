"""YAML configuration loader and redacted model registry for VideoRef3D LLM providers."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

logger = logging.getLogger(__name__)

LLMType = Literal["openai_completion", "openai_response", "anthropic_message"]
EFFORT_LEVELS: tuple[str, ...] = ("minimal", "low", "medium", "high", "xhigh", "max")
THINKING_PROFILES: tuple[str, ...] = ("none", *EFFORT_LEVELS)
ThinkingMode = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]

DEFAULT_PREFERRED_MODEL: str = "deepseek-flash"

_ENV_VAR_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ENV_BRACE_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_MODEL_ALIAS_RE = re.compile(r"^(.+?)\s*\(([^()]+)\)\s*$")


def resolve_auth_token(raw: str | SecretStr | None) -> str:
    """Resolve an auth token from ``${ENV_VAR}`` or bare env var name (PureGameBenchmark compat)."""
    if raw is None:
        return ""
    value = (raw.get_secret_value() if isinstance(raw, SecretStr) else str(raw)).strip()
    if not value:
        return ""
    match = _ENV_BRACE_RE.fullmatch(value)
    if match:
        var_name = match.group(1)
        resolved = os.environ.get(var_name)
        if not resolved:
            logger.warning("Environment variable %s referenced in config is not set.", var_name)
            return ""
        return resolved.strip()
    if _ENV_VAR_RE.fullmatch(value) and value in os.environ:
        return os.environ[value].strip()
    return value


def normalize_thinking_profile(thinking: object = None, effort: object = None) -> ThinkingMode:
    """Resolve optional ``thinking`` + ``effort`` config values into a canonical thinking profile."""
    norm_effort: str | None = None
    if effort is not None:
        if isinstance(effort, bool) or not isinstance(effort, str):
            raise ValueError(f"Invalid effort: expected one of {EFFORT_LEVELS}, got {effort!r}")
        norm_effort = effort.strip().lower()
        if norm_effort not in EFFORT_LEVELS:
            raise ValueError(f"Invalid effort: expected one of {EFFORT_LEVELS}, got {effort!r}")

    if thinking is None:
        return (norm_effort or "none")  # type: ignore[return-value]
    if isinstance(thinking, bool):
        if not thinking:
            if norm_effort is not None:
                raise ValueError(f"Conflicting thinking=false and effort={norm_effort!r}")
            return "none"
        return (norm_effort or "max")  # type: ignore[return-value]
    if not isinstance(thinking, str):
        raise TypeError(f"Invalid thinking: expected one of {THINKING_PROFILES}, got {thinking!r}")
    norm_thinking = thinking.strip().lower()
    if norm_thinking not in THINKING_PROFILES:
        raise ValueError(f"Invalid thinking: expected one of {THINKING_PROFILES}, got {thinking!r}")
    if norm_effort is not None:
        if norm_thinking == "none":
            raise ValueError(f"Conflicting thinking='none' and effort={norm_effort!r}")
        if norm_thinking != norm_effort:
            raise ValueError(f"Conflicting thinking={norm_thinking!r} and effort={norm_effort!r}")
        return norm_effort  # type: ignore[return-value]
    return norm_thinking  # type: ignore[return-value]


def _split_model_tokens(raw: str) -> list[str]:
    """Split comma-separated ``llm_model`` values while ignoring commas inside parentheses."""
    tokens: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in raw:
        if ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")" and depth > 0:
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            tok = "".join(buf).strip()
            if tok:
                tokens.append(tok)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        tokens.append(tail)
    return tokens


def parse_model_entries(raw: str) -> list[tuple[str, tuple[str, ...]]]:
    """Parse ``llm_model`` into ``(real_model, aliases)`` pairs, supporting ``real(alias1,alias2)``."""
    entries: list[tuple[str, tuple[str, ...]]] = []
    for tok in _split_model_tokens(raw):
        match = _MODEL_ALIAS_RE.fullmatch(tok)
        if match:
            real_name = match.group(1).strip()
            aliases = tuple(a.strip() for a in match.group(2).split(",") if a.strip())
            if real_name and aliases:
                entries.append((real_name, aliases))
                continue
        entries.append((tok, ()))
    return entries


def normalize_base_url(url: str) -> str:
    """Strip surrounding whitespace and trailing slashes from an HTTP(S) base URL."""
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        raise ValueError("LLM base_url must not be empty")
    if not cleaned.startswith(("http://", "https://")):
        raise ValueError(f"LLM base_url must start with http:// or https://, got {cleaned!r}")
    return cleaned


class LLMModelConfig(BaseModel):
    """Single expanded LLM model entry with strict secret token redaction."""

    model_config = ConfigDict(frozen=True)

    model: str = Field(min_length=1)
    aliases: tuple[str, ...] = Field(default=())
    base_url: str = Field(min_length=1)
    auth_token: SecretStr = Field(repr=False, exclude=True)
    llm_type: LLMType
    max_output_tokens: int | None = Field(default=None, gt=0)
    thinking: ThinkingMode = "none"

    @field_validator("model")
    @classmethod
    def _clean_model(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("LLM model name must not be blank")
        return stripped

    @field_validator("base_url")
    @classmethod
    def _clean_base_url(cls, value: str) -> str:
        return normalize_base_url(value)

    @field_validator("auth_token", mode="before")
    @classmethod
    def _resolve_auth_token_before(cls, value: Any) -> SecretStr:
        raw_str = (
            value.get_secret_value() if isinstance(value, SecretStr) else str(value or "")
        ).strip()
        if not raw_str:
            raise ValueError("LLM auth_token must not be empty")
        # Match PureGameBenchmark: unset ${ENV_VAR} warns and yields empty token so sibling
        # entries in config.yaml still load; LLMClient validates non-empty token on request.
        resolved = resolve_auth_token(value)
        return SecretStr(resolved)

    @field_validator("thinking", mode="before")
    @classmethod
    def _default_thinking(cls, value: Any) -> Any:
        return normalize_thinking_profile(value)

    def to_public_dict(self, *, is_default: bool = False) -> dict[str, Any]:
        """Return a token-free public dictionary suitable for REST/WS settings responses."""
        return {
            "model": self.model,
            "base_url": self.base_url,
            "llm_type": self.llm_type,
            "max_output_tokens": self.max_output_tokens,
            "thinking": self.thinking,
            "is_default": is_default,
        }


def _expand_entry(entry: Mapping[str, Any] | LLMModelConfig, index: int) -> list[LLMModelConfig]:
    """Expand a single config.yaml entry (including comma-separated llm_model) to configs."""
    if isinstance(entry, LLMModelConfig):
        return [entry]
    if not isinstance(entry, Mapping):
        raise TypeError(f"LLM config entry #{index} must be a mapping")

    raw_models = entry.get("llm_model", entry.get("model"))
    if isinstance(raw_models, str):
        parsed = parse_model_entries(raw_models)
    else:
        raise TypeError(f"LLM config entry #{index} requires string field 'llm_model'")

    if not parsed:
        raise ValueError(f"LLM config entry #{index} 'llm_model' must list at least one model")

    raw_base_url = entry.get("llm_base_url", entry.get("base_url"))
    if not isinstance(raw_base_url, str):
        raise TypeError(f"LLM config entry #{index} requires string field 'llm_base_url'")

    raw_token = entry.get("llm_auth_token", entry.get("auth_token"))
    if raw_token is None:
        raise ValueError(f"LLM config entry #{index} requires field 'llm_auth_token'")

    raw_type = entry.get("llm_type")
    max_output_tokens = entry.get("max_output_tokens")
    thinking = normalize_thinking_profile(entry.get("thinking"), entry.get("effort"))

    return [
        LLMModelConfig(
            model=real_name,
            aliases=aliases,
            base_url=raw_base_url,
            auth_token=raw_token,
            llm_type=raw_type,
            max_output_tokens=max_output_tokens,
            thinking=thinking,
        )
        for real_name, aliases in parsed
    ]


class LLMRegistry:
    """In-memory ordered registry of expanded LLMModelConfig instances (secrets redacted)."""

    def __init__(
        self,
        models: Sequence[LLMModelConfig] = (),
        *,
        default_model: str | None = None,
    ) -> None:
        ordered: list[LLMModelConfig] = []
        by_name: dict[str, LLMModelConfig] = {}
        by_alias: dict[str, LLMModelConfig] = {}
        for cfg in models:
            if cfg.model in by_name:
                continue
            by_name[cfg.model] = cfg
            ordered.append(cfg)
            for alias in cfg.aliases:
                if alias not in by_name and alias not in by_alias:
                    by_alias[alias] = cfg
        self._models: tuple[LLMModelConfig, ...] = tuple(ordered)
        self._by_name: dict[str, LLMModelConfig] = by_name
        self._by_alias: dict[str, LLMModelConfig] = by_alias
        self._preferred_default: str | None = default_model.strip() if default_model else None

    @classmethod
    def empty(cls) -> LLMRegistry:
        """Return an empty LLMRegistry."""
        return cls(())

    @classmethod
    def from_entries(
        cls,
        entries: Sequence[Mapping[str, Any] | LLMModelConfig],
        *,
        default_model: str | None = None,
    ) -> LLMRegistry:
        """Build a registry from raw YAML-shaped mappings or LLMModelConfig objects."""
        expanded: list[LLMModelConfig] = []
        for idx, entry in enumerate(entries):
            expanded.extend(_expand_entry(entry, idx))
        return cls(expanded, default_model=default_model)

    @classmethod
    def from_yaml(
        cls,
        path: Path | str,
        *,
        missing_ok: bool = False,
        default_model: str | None = None,
    ) -> LLMRegistry:
        """Load and expand a top-level YAML list matching config.example.yaml."""
        yaml_path = Path(path)
        if not yaml_path.exists():
            if missing_ok:
                return cls.empty()
            raise FileNotFoundError(f"LLM config file not found: {yaml_path}")

        content = yaml_path.read_text(encoding="utf-8")
        data = yaml.safe_load(content)
        if data is None:
            return cls.empty()
        if not isinstance(data, list):
            raise TypeError(f"LLM config YAML at {yaml_path} must be a top-level list")
        return cls.from_entries(data, default_model=default_model)

    def _lookup(self, name: str) -> LLMModelConfig | None:
        return self._by_name.get(name) or self._by_alias.get(name)

    @property
    def default_model_name(self) -> str | None:
        """Return the resolved default model name, preferring deepseek-flash then first entry."""
        if not self._models:
            return None
        if self._preferred_default:
            cfg = self._lookup(self._preferred_default)
            if cfg is not None:
                return cfg.model
        pref = self._lookup(DEFAULT_PREFERRED_MODEL)
        if pref is not None:
            return pref.model
        return self._models[0].model

    @property
    def model_names(self) -> list[str]:
        """Return registered model names in preserved declaration order."""
        return [cfg.model for cfg in self._models]

    def get(self, model_name: str | None = None) -> LLMModelConfig:
        """Return config for model_name (real name or alias), or the default model when None."""
        if model_name is None:
            default_name = self.default_model_name
            if default_name is None:
                raise KeyError("LLMRegistry is empty; no models registered")
            return self._by_name[default_name]

        key = model_name.strip()
        cfg = self._lookup(key)
        if cfg is None:
            raise KeyError(f"Unknown LLM model: {model_name!r}")
        return cfg

    def list_public(self) -> list[dict[str, Any]]:
        """Return redacted model descriptors containing ZERO token fields."""
        default_name = self.default_model_name
        return [cfg.to_public_dict(is_default=(cfg.model == default_name)) for cfg in self._models]

    def __len__(self) -> int:
        return len(self._models)

    def __contains__(self, model_name: object) -> bool:
        return isinstance(model_name, str) and (
            model_name in self._by_name or model_name in self._by_alias
        )

    def __iter__(self) -> Iterator[LLMModelConfig]:
        return iter(self._models)

    def __repr__(self) -> str:
        return f"LLMRegistry(models={self.model_names!r}, default={self.default_model_name!r})"
