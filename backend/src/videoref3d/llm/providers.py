"""Model-agnostic async HTTP client supporting 3 native LLM wire protocols."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import httpx

from videoref3d.llm.config import LLMModelConfig, LLMType, ThinkingMode, normalize_base_url

ANTHROPIC_VERSION: str = "2023-06-01"
_FALLBACK_STATUS_CODES: frozenset[int] = frozenset({400, 422})
_ENDPOINT_SUFFIXES: dict[LLMType, str] = {
    "openai_completion": "chat/completions",
    "openai_response": "responses",
    "anthropic_message": "messages",
}


class LLMProviderError(RuntimeError):
    """Sanitized provider transport or HTTP error (guaranteed secret-free)."""

    def __init__(
        self,
        message: str,
        *,
        protocol: str,
        model: str,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.protocol = protocol
        self.model = model
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalized text + usage result returned by LLMClient.complete_json."""

    text: str
    raw: dict[str, Any]
    usage: dict[str, Any]
    protocol: str
    model: str
    used_schema: bool


def _redact_secret(text: str, secret: str) -> str:
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def build_endpoint_url(base_url: str, llm_type: LLMType) -> str:
    """Resolve the protocol endpoint URL without double slashes or duplicate /v1."""
    base = normalize_base_url(base_url)
    suffix = _ENDPOINT_SUFFIXES[llm_type]
    if base.endswith((f"/v1/{suffix}", f"/{suffix}")):
        return base
    if base.endswith("/v1"):
        return f"{base}/{suffix}"
    return f"{base}/v1/{suffix}"


def _extract_openai_completion_text(raw: dict[str, Any]) -> str:
    choices = raw.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = first.get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return ""


def _extract_openai_response_text(raw: dict[str, Any]) -> str:
    direct = raw.get("output_text")
    if isinstance(direct, str) and direct:
        return direct
    output = raw.get("output")
    if not isinstance(output, list):
        return ""
    parts: list[str] = []
    for item in output:
        if not isinstance(item, dict):
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") in ("output_text", "text") and isinstance(block.get("text"), str):
                parts.append(block["text"])
    return "".join(parts)


def _extract_anthropic_message_text(raw: dict[str, Any]) -> str:
    content = raw.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype in ("thinking", "redacted_thinking"):
            continue
        if btype == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
        elif btype == "tool_use" and isinstance(block.get("input"), dict):
            parts.append(json.dumps(block["input"], ensure_ascii=False))
    return "".join(parts)


class LLMClient:
    """Async JSON completion client supporting OpenAI completion/response & Anthropic messages."""

    def __init__(
        self,
        config: LLMModelConfig,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.config = config
        self._transport = transport
        self._timeout = timeout
        self._endpoint_url = build_endpoint_url(config.base_url, config.llm_type)
        self._unsupported_modes: set[str] = set()

    def _build_headers(self, token: str) -> dict[str, str]:
        if self.config.llm_type == "anthropic_message":
            return {
                "x-api-key": token,
                "anthropic-version": ANTHROPIC_VERSION,
                "content-type": "application/json",
            }
        return {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

    def _mode_ladder(self, json_schema: dict[str, Any] | None) -> list[str]:
        if json_schema is None:
            return ["plain"]
        if self.config.llm_type == "anthropic_message":
            candidates = ("json_schema", "plain")
        else:
            candidates = ("json_schema", "json_object", "plain")
        ladder = [m for m in candidates if m == "plain" or m not in self._unsupported_modes]
        return ladder or ["plain"]

    def _build_payload(
        self,
        *,
        system: str,
        user: str,
        json_schema: dict[str, Any] | None,
        mode: str,
        thinking: ThinkingMode,
        max_output_tokens: int | None,
        schema_name: str,
    ) -> dict[str, Any]:
        effective_max = (
            max_output_tokens if max_output_tokens is not None else self.config.max_output_tokens
        )
        proto = self.config.llm_type

        if proto == "openai_completion":
            payload: dict[str, Any] = {
                "model": self.config.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
            if effective_max is not None:
                payload["max_tokens"] = effective_max
            if thinking == "max":
                payload["reasoning_effort"] = "high"
            else:
                payload["temperature"] = 0.0
            if mode == "json_schema" and json_schema is not None:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "strict": True,
                        "schema": json_schema,
                    },
                }
            elif mode == "json_object":
                payload["response_format"] = {"type": "json_object"}
            return payload

        if proto == "openai_response":
            payload = {
                "model": self.config.model,
                "instructions": system,
                "input": [{"role": "user", "content": user}],
            }
            if effective_max is not None:
                payload["max_output_tokens"] = effective_max
            if thinking == "max":
                payload["reasoning"] = {"effort": "high"}
            if mode == "json_schema" and json_schema is not None:
                payload["text"] = {
                    "format": {
                        "type": "json_schema",
                        "name": schema_name,
                        "strict": True,
                        "schema": json_schema,
                    }
                }
            elif mode == "json_object":
                payload["text"] = {"format": {"type": "json_object"}}
            return payload

        # anthropic_message
        default_max = 16384 if thinking == "max" else 4096
        max_tok = effective_max if effective_max is not None else default_max
        payload = {
            "model": self.config.model,
            "max_tokens": max_tok,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        if thinking == "max":
            if max_tok <= 1024:
                max_tok = 2048
                payload["max_tokens"] = max_tok
            budget = max(1024, min(max_tok - 1024, int(max_tok * 0.75)))
            payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
        else:
            payload["temperature"] = 0.0
        if mode == "json_schema" and json_schema is not None:
            payload["output_config"] = {
                "format": {"type": "json_schema", "schema": json_schema}
            }
        return payload

    def _parse_text(self, raw: dict[str, Any]) -> str:
        proto = self.config.llm_type
        if proto == "openai_completion":
            return _extract_openai_completion_text(raw)
        if proto == "openai_response":
            return _extract_openai_response_text(raw)
        return _extract_anthropic_message_text(raw)

    async def complete_json(
        self,
        system: str,
        user: str,
        json_schema: dict[str, Any] | None = None,
        thinking: ThinkingMode = "none",
        max_output_tokens: int | None = None,
        schema_name: str = "videoref3d_output",
    ) -> LLMResponse:
        """Send a structured-output completion request with 400/422 format fallback."""
        token = self.config.auth_token.get_secret_value()
        headers = self._build_headers(token)
        ladder = self._mode_ladder(json_schema)

        async with httpx.AsyncClient(transport=self._transport, timeout=self._timeout) as client:
            for idx, mode in enumerate(ladder):
                payload = self._build_payload(
                    system=system,
                    user=user,
                    json_schema=json_schema,
                    mode=mode,
                    thinking=thinking,
                    max_output_tokens=max_output_tokens,
                    schema_name=schema_name,
                )
                try:
                    response = await client.post(self._endpoint_url, headers=headers, json=payload)
                except httpx.HTTPError as exc:
                    safe_msg = _redact_secret(str(exc), token)
                    raise LLMProviderError(
                        f"LLM transport error ({self.config.llm_type}/{self.config.model}): "
                        f"{safe_msg}",
                        protocol=self.config.llm_type,
                        model=self.config.model,
                    ) from exc

                has_fallback = idx < len(ladder) - 1
                if response.status_code in _FALLBACK_STATUS_CODES and has_fallback:
                    self._unsupported_modes.add(mode)
                    continue

                if response.status_code < 200 or response.status_code >= 300:
                    snippet = _redact_secret(response.text[:300], token)
                    raise LLMProviderError(
                        f"LLM HTTP {response.status_code} "
                        f"({self.config.llm_type}/{self.config.model}): {snippet}",
                        protocol=self.config.llm_type,
                        model=self.config.model,
                        status_code=response.status_code,
                    )

                try:
                    raw = response.json()
                except ValueError as exc:
                    raise LLMProviderError(
                        f"LLM returned non-JSON response body "
                        f"({self.config.llm_type}/{self.config.model})",
                        protocol=self.config.llm_type,
                        model=self.config.model,
                        status_code=response.status_code,
                    ) from exc

                if not isinstance(raw, dict):
                    raise LLMProviderError(
                        f"LLM returned non-object JSON payload "
                        f"({self.config.llm_type}/{self.config.model})",
                        protocol=self.config.llm_type,
                        model=self.config.model,
                        status_code=response.status_code,
                    )

                raw_usage = raw.get("usage")
                usage = dict(raw_usage) if isinstance(raw_usage, dict) else {}
                return LLMResponse(
                    text=self._parse_text(raw),
                    raw=raw,
                    usage=usage,
                    protocol=self.config.llm_type,
                    model=self.config.model,
                    used_schema=(mode == "json_schema"),
                )

        raise LLMProviderError(
            f"LLM format fallback ladder exhausted ({self.config.llm_type}/{self.config.model})",
            protocol=self.config.llm_type,
            model=self.config.model,
        )

    def __repr__(self) -> str:
        return (
            f"LLMClient(model={self.config.model!r}, protocol={self.config.llm_type!r}, "
            f"endpoint={self._endpoint_url!r})"
        )
