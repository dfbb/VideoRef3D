"""YAML configuration loader and redacted model registry for VideoRef3D LLM providers."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

LLMType = Literal["openai_completion", "openai_response", "anthropic_message"]
ThinkingMode = Literal["none", "max"]

DEFAULT_PREFERRED_MODEL: str = "deepseek-flash"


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

    @field_validator("auth_token", mode="after")
    @classmethod
    def _clean_auth_token(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value().strip()
        if not raw:
            raise ValueError("LLM auth_token must not be empty")
        return SecretStr(raw)

    @field_validator("thinking", mode="before")
    @classmethod
    def _default_thinking(cls, value: Any) -> Any:
        if value is None:
            return "none"
        if isinstance(value, str):
            return value.strip()
        return value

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
        names = [part.strip() for part in raw_models.split(",") if part.strip()]
    else:
        raise TypeError(f"LLM config entry #{index} requires string field 'llm_model'")

    if not names:
        raise ValueError(f"LLM config entry #{index} 'llm_model' must list at least one model")

    raw_base_url = entry.get("llm_base_url", entry.get("base_url"))
    if not isinstance(raw_base_url, str):
        raise TypeError(f"LLM config entry #{index} requires string field 'llm_base_url'")

    raw_token = entry.get("llm_auth_token", entry.get("auth_token"))
    if raw_token is None:
        raise ValueError(f"LLM config entry #{index} requires field 'llm_auth_token'")

    raw_type = entry.get("llm_type")
    max_output_tokens = entry.get("max_output_tokens")
    thinking = entry.get("thinking", "none")

    return [
        LLMModelConfig(
            model=name,
            base_url=raw_base_url,
            auth_token=raw_token,
            llm_type=raw_type,
            max_output_tokens=max_output_tokens,
            thinking=thinking,
        )
        for name in names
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
        for cfg in models:
            if cfg.model in by_name:
                continue
            by_name[cfg.model] = cfg
            ordered.append(cfg)
        self._models: tuple[LLMModelConfig, ...] = tuple(ordered)
        self._by_name: dict[str, LLMModelConfig] = by_name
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

    @property
    def default_model_name(self) -> str | None:
        """Return the resolved default model name, preferring deepseek-flash then first entry."""
        if not self._models:
            return None
        if self._preferred_default and self._preferred_default in self._by_name:
            return self._preferred_default
        if DEFAULT_PREFERRED_MODEL in self._by_name:
            return DEFAULT_PREFERRED_MODEL
        return self._models[0].model

    @property
    def model_names(self) -> list[str]:
        """Return registered model names in preserved declaration order."""
        return [cfg.model for cfg in self._models]

    def get(self, model_name: str | None = None) -> LLMModelConfig:
        """Return config for model_name, or the default model when model_name is None."""
        if model_name is None:
            default_name = self.default_model_name
            if default_name is None:
                raise KeyError("LLMRegistry is empty; no models registered")
            return self._by_name[default_name]

        key = model_name.strip()
        if key not in self._by_name:
            raise KeyError(f"Unknown LLM model: {model_name!r}")
        return self._by_name[key]

    def list_public(self) -> list[dict[str, Any]]:
        """Return redacted model descriptors containing ZERO token fields."""
        default_name = self.default_model_name
        return [cfg.to_public_dict(is_default=(cfg.model == default_name)) for cfg in self._models]

    def __len__(self) -> int:
        return len(self._models)

    def __contains__(self, model_name: object) -> bool:
        return isinstance(model_name, str) and model_name in self._by_name

    def __iter__(self) -> Iterator[LLMModelConfig]:
        return iter(self._models)

    def __repr__(self) -> str:
        return f"LLMRegistry(models={self.model_names!r}, default={self.default_model_name!r})"
