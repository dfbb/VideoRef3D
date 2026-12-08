"""Offline unit tests for videoref3d.llm (100% httpx.MockTransport, zero real HTTP)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from videoref3d.llm import (
    DIRECTOR_SYSTEM_PROMPT,
    DirectorPlanner,
    LLMClient,
    LLMModelConfig,
    LLMProviderError,
    LLMRegistry,
    build_deterministic_fallback_dsl,
    extract_json_object,
)
from videoref3d.schema import (
    ACTION_CATEGORIES,
    CAMERA_PRESETS,
    ERGONOMIC_PROPS,
    SPATIAL_RELATIONS,
    ActorSpec,
    BeatSpec,
    FrameRange,
    LockEntry,
    ProjectState,
    ShotDSL,
    ShotSpec,
)

SENTINEL_TOKENS = (
    "sk-SENTINEL-ALPHA-999111",
    "sk-ant-SENTINEL-BETA-888222",
    "sk-oai-SENTINEL-GAMMA-777333",
)


def _assert_no_secrets(text: str) -> None:
    for secret in SENTINEL_TOKENS:
        assert secret not in text, f"Secret token leaked in output: {secret}"


def _valid_minimal_fight_dict() -> dict:
    return {
        "title": "Rooftop Clash",
        "duration_frames": 240,
        "fps": 24,
        "props": [
            {
                "id": "crate_1",
                "label": "crate",
                "kind": "crate",
                "size": [1.0, 0.9, 1.0],
                "position": [-2.5, 0.45, -1.5],
                "mode": "static",
            }
        ],
        "actors": [
            {
                "id": "A",
                "name": "Fighter A",
                "color": "#D94E4E",
                "spawn": {"position": [-1.1, 0.0, 0.0], "yaw_deg": 90.0},
            },
            {
                "id": "B",
                "name": "Fighter B",
                "color": "#3B82C4",
                "spawn": {"position": [1.1, 0.0, 0.0], "yaw_deg": -90.0},
            },
        ],
        "beats": [
            {
                "id": "b1",
                "frames": [0, 120],
                "mode": "paired",
                "attacker": "A",
                "defender": "B",
                "category": "paired_strike",
                "query": "high kick blocked",
                "contact": {
                    "hit_frame": 60,
                    "bone_a": "RightFoot",
                    "bone_b": "LeftForeArm",
                    "hitstop_frames": 3,
                },
            },
            {
                "id": "b2",
                "frames": [120, 240],
                "mode": "single",
                "actor_id": "B",
                "category": "idle",
                "query": "combat guard stance",
            },
        ],
        "shots": [
            {
                "id": "s1",
                "frames": [0, 120],
                "preset": "low_angle_dolly_in",
                "subject_ids": ["A", "B"],
            },
            {
                "id": "s2",
                "frames": [120, 240],
                "preset": "over_the_shoulder",
                "subject_ids": ["B", "A"],
            },
        ],
    }


def test_config_yaml_expansion_and_secret_redaction(tmp_path: Path) -> None:
    """Expands single + comma-separated models, prefers deepseek-flash, never leaks tokens."""
    yaml_path = tmp_path / "synthetic_config.yaml"
    yaml_path.write_text(
        f"""
- llm_model: claude-sonnet-5-5, claude-opus-5-5
  llm_base_url: https://api.anthropic.com/
  llm_auth_token: {SENTINEL_TOKENS[1]}
  llm_type: anthropic_message
  thinking: max

- llm_model: deepseek-flash
  llm_base_url: https://api.deepseek.com///
  llm_auth_token: {SENTINEL_TOKENS[0]}
  llm_type: openai_completion
  max_output_tokens: 4096
  thinking: none

- llm_model: gpt-5-mini,gpt-5-nano
  llm_base_url: https://api.openai.com/v1/
  llm_auth_token: {SENTINEL_TOKENS[2]}
  llm_type: openai_response
  max_output_tokens: 8192
""",
        encoding="utf-8",
    )

    registry = LLMRegistry.from_yaml(yaml_path)
    assert len(registry) == 5

    public = registry.list_public()
    assert [item["model"] for item in public] == [
        "claude-sonnet-5-5",
        "claude-opus-5-5",
        "deepseek-flash",
        "gpt-5-mini",
        "gpt-5-nano",
    ]

    expected_keys = {"model", "base_url", "llm_type", "max_output_tokens", "thinking", "is_default"}
    for item in public:
        assert set(item.keys()) == expected_keys
        assert not item["base_url"].endswith("/")

    # Prefers deepseek-flash even when it is NOT the first entry
    default_cfg = registry.get()
    assert default_cfg.model == "deepseek-flash"
    assert default_cfg.base_url == "https://api.deepseek.com"
    assert default_cfg.max_output_tokens == 4096
    assert default_cfg.thinking == "none"
    assert default_cfg.auth_token.get_secret_value() == SENTINEL_TOKENS[0]
    assert [item["model"] for item in public if item["is_default"]] == ["deepseek-flash"]

    # Check secret redaction across every serialization / string form
    _assert_no_secrets(json.dumps(public))
    _assert_no_secrets(repr(registry))
    _assert_no_secrets(str(registry))
    for item in public:
        cfg = registry.get(item["model"])
        _assert_no_secrets(repr(cfg))
        _assert_no_secrets(str(cfg))
        _assert_no_secrets(repr(cfg.auth_token))
        _assert_no_secrets(str(cfg.auth_token))
        _assert_no_secrets(str(cfg.model_dump()))
        _assert_no_secrets(json.dumps(cfg.model_dump(mode="json")))
        _assert_no_secrets(cfg.model_dump_json())
        assert "auth_token" not in cfg.model_dump()

    # Unknown model raises KeyError
    with pytest.raises(KeyError):
        registry.get("nonexistent-model")

    # Without deepseek-flash, default falls back to first registered entry
    no_ds = LLMRegistry.from_entries(
        [
            {
                "llm_model": "model-first, model-second",
                "llm_base_url": "https://example.invalid/",
                "llm_auth_token": SENTINEL_TOKENS[2],
                "llm_type": "openai_response",
            }
        ]
    )
    assert no_ds.get().model == "model-first"

    # Empty registry behaves gracefully
    empty = LLMRegistry.empty()
    assert len(empty) == 0
    assert empty.list_public() == []
    with pytest.raises(KeyError):
        empty.get()


async def test_three_wire_protocols_mock_transport() -> None:
    """Verifies exact URLs (with/without /v1), auth headers, bodies, and thinking mode."""
    captured: list[tuple[str, dict[str, str], dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        headers = {k.lower(): v for k, v in request.headers.items()}
        captured.append((str(request.url), headers, body))

        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"ok": "completion"}'}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )
        if request.url.path.endswith("/responses"):
            return httpx.Response(
                200,
                json={
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": '{"ok": "response"}'}],
                        }
                    ],
                    "usage": {"input_tokens": 12, "output_tokens": 6, "total_tokens": 18},
                },
            )
        if request.url.path.endswith("/messages"):
            return httpx.Response(
                200,
                json={
                    "content": [
                        {"type": "thinking", "thinking": "internal thoughts"},
                        {"type": "text", "text": '{"ok": "anthropic"}'},
                    ],
                    "usage": {"input_tokens": 20, "output_tokens": 8},
                },
            )
        return httpx.Response(404, json={"error": "unexpected path"})

    transport = httpx.MockTransport(handler)
    sample_schema = {"type": "object", "properties": {"ok": {"type": "string"}}}

    # 1. openai_completion (root URL with slash AND URL ending in /v1)
    for base in ("https://api.deepseek.com/", "https://api.deepseek.com/v1"):
        cfg = LLMModelConfig(
            model="deepseek-flash",
            base_url=base,
            auth_token=SENTINEL_TOKENS[0],
            llm_type="openai_completion",
            max_output_tokens=2048,
        )
        resp = await LLMClient(cfg, transport=transport).complete_json(
            system="sys", user="usr", json_schema=sample_schema, thinking="none"
        )
        assert resp.protocol == "openai_completion"
        assert resp.used_schema is True
        assert json.loads(resp.text) == {"ok": "completion"}
        url, headers, body = captured[-1]
        assert url == "https://api.deepseek.com/v1/chat/completions"
        assert headers["authorization"] == f"Bearer {SENTINEL_TOKENS[0]}"
        assert body["response_format"]["type"] == "json_schema"
        assert body["max_tokens"] == 2048
        assert body["reasoning_effort"] == "none"

    # 2. openai_response (root URL AND /v1, thinking none vs max)
    for base, thinking in (("https://api.openai.com", "none"), ("https://api.openai.com/v1/", "max")):
        cfg = LLMModelConfig(
            model="gpt-5-mini",
            base_url=base,
            auth_token=SENTINEL_TOKENS[2],
            llm_type="openai_response",
            max_output_tokens=4096,
        )
        resp = await LLMClient(cfg, transport=transport).complete_json(
            system="sys", user="usr", json_schema=sample_schema, thinking=thinking
        )
        assert resp.protocol == "openai_response"
        assert resp.used_schema is True
        assert json.loads(resp.text) == {"ok": "response"}
        url, headers, body = captured[-1]
        assert url == "https://api.openai.com/v1/responses"
        assert headers["authorization"] == f"Bearer {SENTINEL_TOKENS[2]}"
        assert body["text"]["format"]["type"] == "json_schema"
        assert body["max_output_tokens"] == 4096
        if thinking == "none":
            assert body["reasoning"]["effort"] == "none"
        else:
            assert body["reasoning"]["effort"] == "max"

    # 3. anthropic_message (thinking="none" sends disabled; thinking="max" enables it)
    for base, thinking in (
        ("https://api.anthropic.com", "none"),
        ("https://api.anthropic.com/v1", "max"),
    ):
        cfg = LLMModelConfig(
            model="claude-sonnet-5-5",
            base_url=base,
            auth_token=SENTINEL_TOKENS[1],
            llm_type="anthropic_message",
            max_output_tokens=8192,
        )
        resp = await LLMClient(cfg, transport=transport).complete_json(
            system="sys", user="usr", json_schema=sample_schema, thinking=thinking
        )
        assert resp.protocol == "anthropic_message"
        assert json.loads(resp.text) == {"ok": "anthropic"}
        url, headers, body = captured[-1]
        assert url == "https://api.anthropic.com/v1/messages"
        assert headers["x-api-key"] == SENTINEL_TOKENS[1]
        assert headers["anthropic-version"] == "2023-06-01"
        assert body["system"] == "sys"
        assert body["messages"] == [{"role": "user", "content": "usr"}]
        if thinking == "none":
            assert body["thinking"] == {"type": "disabled"}
        else:
            assert body["thinking"]["type"] == "enabled"
            assert body["thinking"]["budget_tokens"] >= 1024
            assert body["thinking"]["budget_tokens"] < body["max_tokens"]

    # 4. Provider error message never leaks secret token even if upstream echoes it
    def err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=f"upstream failed for key {SENTINEL_TOKENS[0]}")

    err_cfg = LLMModelConfig(
        model="deepseek-flash",
        base_url="https://api.deepseek.com",
        auth_token=SENTINEL_TOKENS[0],
        llm_type="openai_completion",
    )
    with pytest.raises(LLMProviderError) as exc_info:
        await LLMClient(err_cfg, transport=httpx.MockTransport(err_handler)).complete_json(
            system="s", user="u"
        )
    _assert_no_secrets(str(exc_info.value))

    # 5. openai_response and anthropic_message 400 fallback ladders
    resp_modes: list[str | None] = []

    def resp_fallback_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        fmt = body.get("text", {}).get("format", {}).get("type")
        resp_modes.append(fmt)
        if fmt == "json_schema":
            return httpx.Response(400, json={"error": "schema unsupported"})
        return httpx.Response(200, json={"output_text": '{"ok": "fallback"}'})

    oai_resp_cfg = LLMModelConfig(
        model="gpt-5-nano",
        base_url="https://api.openai.com",
        auth_token=SENTINEL_TOKENS[2],
        llm_type="openai_response",
    )
    fb_resp = await LLMClient(
        oai_resp_cfg, transport=httpx.MockTransport(resp_fallback_handler)
    ).complete_json(system="s", user="u", json_schema=sample_schema)
    assert resp_modes == ["json_schema", "json_object"]
    assert fb_resp.used_schema is False
    assert json.loads(fb_resp.text) == {"ok": "fallback"}

    ant_has_output_cfg: list[bool] = []

    def ant_fallback_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        has_cfg = "output_config" in body
        ant_has_output_cfg.append(has_cfg)
        if has_cfg:
            return httpx.Response(400, json={"error": "output_config unsupported"})
        return httpx.Response(200, json={"content": [{"type": "text", "text": '{"ok": "plain"}'}]})

    ant_cfg = LLMModelConfig(
        model="claude-opus-5-5",
        base_url="https://api.anthropic.com",
        auth_token=SENTINEL_TOKENS[1],
        llm_type="anthropic_message",
    )
    ant_fb = await LLMClient(
        ant_cfg, transport=httpx.MockTransport(ant_fallback_handler)
    ).complete_json(system="s", user="u", json_schema=sample_schema)
    assert ant_has_output_cfg == [True, False]
    assert ant_fb.used_schema is False
    assert json.loads(ant_fb.text) == {"ok": "plain"}


async def test_underspecified_prompt_and_fenced_fallback() -> None:
    """HTTP 400 on json_schema -> 422 on json_object -> fenced JSON for '两个人打架'."""
    seen_formats: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        rf = body.get("response_format")
        rf_type = rf.get("type") if isinstance(rf, dict) else None
        seen_formats.append(rf_type)
        if rf_type == "json_schema":
            return httpx.Response(400, json={"error": "json_schema unsupported"})
        if rf_type == "json_object":
            return httpx.Response(422, json={"error": "json_object unsupported"})

        fenced_payload = (
            "Here is the minimal fight plan for {two fighters}:\n"
            "```json\n"
            '{"actors": [{"id": "A"}, {"id": "B"}], '
            '"props": [{"id": "crate_1", "kind": "crate"}]}\n'
            "```\n"
            "Done!"
        )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": fenced_payload}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140},
            },
        )

    registry = LLMRegistry.from_entries(
        [
            {
                "llm_model": "deepseek-flash",
                "llm_base_url": "https://api.deepseek.com/",
                "llm_auth_token": SENTINEL_TOKENS[0],
                "llm_type": "openai_completion",
            }
        ]
    )
    planner = DirectorPlanner(registry, transport=httpx.MockTransport(handler))
    result = await planner.plan_from_prompt("两个人打架", duration_frames=240, seed=42)

    assert seen_formats == ["json_schema", "json_object", None]
    assert result.repairs_used == 0
    assert result.fallback_used is False
    assert result.model == "deepseek-flash"
    assert isinstance(result.dsl, ShotDSL)
    assert result.dsl.duration_frames == 240
    assert result.dsl.fps == 24
    assert len(result.dsl.actors) == 2
    assert {a.id for a in result.dsl.actors} == {"A", "B"}
    assert result.dsl.actors[0].spawn.position != result.dsl.actors[1].spawn.position
    assert result.dsl.props[0].size == ERGONOMIC_PROPS["crate"]
    assert result.dsl.props[0].position[1] == pytest.approx(ERGONOMIC_PROPS["crate"][1] / 2.0)
    assert len(result.dsl.beats) >= 1
    assert len(result.dsl.shots) >= 1

    applied_paths = {d.path for d in result.defaults_applied}
    assert "actors.A.spawn" in applied_paths
    assert "actors.B.spawn" in applied_paths
    assert "props.crate_1.size" in applied_paths
    assert "beats" in applied_paths
    assert "shots" in applied_paths
    assert len(result.dsl.defaults_applied) == len(result.defaults_applied)

    # Verify static cache-friendly system prompt content (and ZERO clip catalog)
    for cat in ACTION_CATEGORIES:
        assert cat in DIRECTOR_SYSTEM_PROMPT
    for preset in CAMERA_PRESETS:
        assert preset in DIRECTOR_SYSTEM_PROMPT
    for prop_key in ERGONOMIC_PROPS:
        assert prop_key in DIRECTOR_SYSTEM_PROMPT
    for rel in SPATIAL_RELATIONS:
        assert rel in DIRECTOR_SYSTEM_PROMPT
    for ev_kind in ("attach_socket", "impulse", "keyframe"):
        assert ev_kind in DIRECTOR_SYSTEM_PROMPT
    assert "180" in DIRECTOR_SYSTEM_PROMPT
    assert ".vrefclip" not in DIRECTOR_SYSTEM_PROMPT
    assert "clip_id" not in DIRECTOR_SYSTEM_PROMPT

    # Verify extract_json_object handles unclosed chatter & nested braces in strings
    parsed = extract_json_object('note {bad} prefix {"msg": "a {b} c", "n": 2} trailing')
    assert parsed == {"msg": "a {b} c", "n": 2}


async def test_max_one_repair_call() -> None:
    """At most 1 repair HTTP call: invalid->valid succeeds; invalid->invalid falls back cleanly."""
    registry = LLMRegistry.from_entries(
        [
            {
                "llm_model": "deepseek-flash",
                "llm_base_url": "https://api.deepseek.com",
                "llm_auth_token": SENTINEL_TOKENS[0],
                "llm_type": "openai_completion",
            }
        ]
    )

    # Subcase A: invalid attempt 1 (bad FrameRange end <= start) -> valid attempt 2
    bad_dsl = _valid_minimal_fight_dict()
    bad_dsl["beats"][0]["frames"] = [120, 60]
    calls_a: list[dict] = []

    def handler_a(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls_a.append(body)
        if len(calls_a) == 1:
            content = json.dumps(bad_dsl)
        else:
            content = json.dumps(_valid_minimal_fight_dict())
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75},
            },
        )

    res_a = await DirectorPlanner(registry, transport=httpx.MockTransport(handler_a)).plan_from_prompt(
        "two fighters clash", duration_frames=240, seed=7
    )
    assert len(calls_a) == 2
    assert res_a.repairs_used == 1
    assert res_a.fallback_used is False
    assert res_a.usage["total_tokens"] == 150
    assert "120" in calls_a[1]["messages"][-1]["content"]

    # Subcase B: invalid attempt 1 -> invalid attempt 2 => EXACTLY 2 HTTP requests + fallback DSL
    calls_b = 0

    def handler_b(_request: httpx.Request) -> httpx.Response:
        nonlocal calls_b
        calls_b += 1
        if calls_b == 1:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "totally not json"}}], "usage": {"total_tokens": 10}},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "{}"}}], "usage": {"total_tokens": 12}},
        )

    res_b = await DirectorPlanner(registry, transport=httpx.MockTransport(handler_b)).plan_from_prompt(
        "warehouse fight", duration_frames=240, seed=42
    )
    assert calls_b == 2
    assert res_b.repairs_used == 1
    assert res_b.fallback_used is True
    assert res_b.usage["total_tokens"] == 22
    assert len(res_b.dsl.actors) == 2
    assert len(res_b.dsl.props) == 2
    assert len(res_b.dsl.shots) >= 3
    assert res_b.dsl.duration_frames == 240
    assert any(d.path == "fallback" for d in res_b.defaults_applied)
    assert any(d.path == "plan.repair_exhausted" for d in res_b.defaults_applied)

    # Deterministic fallback reproducibility & short duration bounds safety
    fb1, _ = build_deterministic_fallback_dsl("fight", duration_frames=240, seed=42)
    fb2, _ = build_deterministic_fallback_dsl("fight", duration_frames=240, seed=42)
    assert fb1.model_dump() == fb2.model_dump()
    for dur in (1, 4, 12, 60, 120):
        short_fb, _ = build_deterministic_fallback_dsl("quick clash", duration_frames=dur, seed=1)
        assert short_fb.duration_frames == dur
        assert all(b.frames.end <= dur for b in short_fb.beats)
        assert all(s.frames.end <= dur for s in short_fb.shots)


async def test_patch_respects_locks() -> None:
    """Locked direct paths, descendants, and ancestor removals are filtered into skipped_locked."""
    project = ProjectState(
        id="p1",
        name="Fight Test",
        rev=3,
        duration_frames=240,
        cast=[ActorSpec(id="A", name="Red"), ActorSpec(id="B", name="Blue")],
        beats=[
            BeatSpec(id="b1", frames=FrameRange(start=0, end=120), actor_id="A", category="combat_kick"),
            BeatSpec(id="b10", frames=FrameRange(start=120, end=240), actor_id="B", category="idle"),
        ],
        shots=[
            ShotSpec(id="s1", frames=FrameRange(start=0, end=240), preset="orbit", subject_ids=["A", "B"]),
        ],
        locks=[
            LockEntry(path="beat.b1", reason="approved beat"),
            LockEntry(path="shot.s1.preset", reason="locked preset"),
            LockEntry(path="pose.A.RightHand@50", reason="manual keyframe"),
        ],
    )

    seen_prompts: list[str] = []
    mock_ops = {
        "ops": [
            {"op": "replace", "path": "beat.b1.clip", "value": "clip_new"},
            {"op": "replace", "path": "beat.b1.frames", "value": [0, 100]},
            {"op": "replace", "path": "beat.b10.query", "value": "heavy punch"},
            {"op": "replace", "path": "shot.s1.preset", "value": "whip_pan"},
            {"op": "replace", "path": "shot.s1.lens_mm", "value": 50.0},
            {"op": "remove", "path": "shot.s1"},
            {"op": "set", "path": "pose.A.RightHand@50", "value": [0.0, 0.0, 0.0, 1.0]},
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_prompts.append(body["messages"][-1]["content"])
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(mock_ops)}}],
                "usage": {"total_tokens": 33},
            },
        )

    registry = LLMRegistry.from_entries(
        [
            {
                "llm_model": "deepseek-flash",
                "llm_base_url": "https://api.deepseek.com",
                "llm_auth_token": SENTINEL_TOKENS[0],
                "llm_type": "openai_completion",
            }
        ]
    )
    planner = DirectorPlanner(registry, transport=httpx.MockTransport(handler))
    res = await planner.patch_from_instruction(
        project,
        instruction="make b10 a heavy punch and tighten shot s1 lens",
        target_ids=["b10", "s1"],
    )

    assert res.repairs_used == 0
    assert res.fallback_used is False
    assert [op.path for op in res.ops] == ["beat.b10.query", "shot.s1.lens_mm"]
    assert res.skipped_locked == [
        "beat.b1.clip",
        "beat.b1.frames",
        "shot.s1.preset",
        "shot.s1",
        "pose.A.RightHand@50",
    ]
    assert "beat.b1" in seen_prompts[0]
    assert "shot.s1.preset" in seen_prompts[0]
    assert "b10" in seen_prompts[0]


async def test_patch_max_one_repair_and_fallback() -> None:
    """patch_from_instruction caps repair at 1 call and returns empty ops on failure."""
    project = ProjectState(id="p2", duration_frames=240)
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"not_ops": 123}'}}], "usage": {"total_tokens": 5}},
        )

    registry = LLMRegistry.from_entries(
        [
            {
                "llm_model": "deepseek-flash",
                "llm_base_url": "https://api.deepseek.com",
                "llm_auth_token": SENTINEL_TOKENS[0],
                "llm_type": "openai_completion",
            }
        ]
    )
    res = await DirectorPlanner(registry, transport=httpx.MockTransport(handler)).patch_from_instruction(
        project, instruction="invalid"
    )
    assert calls == 2
    assert res.repairs_used == 1
    assert res.fallback_used is True
    assert res.ops == []
    assert res.skipped_locked == []
    assert res.usage["total_tokens"] == 10


async def test_puregamebenchmark_compat_env_tokens_aliases_and_effort_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies ${ENV_VAR}/bare env token expansion, model aliases, custom paths, and effort fallback."""
    monkeypatch.setenv("VREF_TEST_DS_TOKEN", SENTINEL_TOKENS[0])
    monkeypatch.setenv("VREF_TEST_BARE_TOKEN", SENTINEL_TOKENS[2])
    monkeypatch.delenv("VREF_UNSET_TOKEN", raising=False)

    registry = LLMRegistry.from_entries(
        [
            {
                "llm_model": "deepseek-ai/DeepSeek-V4.1-Flash(deepseek-flash,ds-fast)",
                "llm_base_url": "https://api.deepseek.com/",
                "llm_auth_token": "${VREF_TEST_DS_TOKEN}",
                "llm_type": "openai_completion",
                "thinking": False,
            },
            {
                "llm_model": "glm-5",
                "llm_base_url": "https://open.bigmodel.cn/api/paas/v4/",
                "llm_auth_token": "VREF_TEST_BARE_TOKEN",
                "llm_type": "openai_completion",
                "effort": "medium",
            },
        ]
    )

    assert "deepseek-flash" in registry
    assert "ds-fast" in registry
    cfg = registry.get("deepseek-flash")
    assert cfg.model == "deepseek-ai/DeepSeek-V4.1-Flash"
    assert cfg.auth_token.get_secret_value() == SENTINEL_TOKENS[0]
    assert cfg.thinking == "none"
    assert registry.default_model_name == "deepseek-ai/DeepSeek-V4.1-Flash"
    _assert_no_secrets(json.dumps(registry.list_public()))

    glm = registry.get("glm-5")
    assert glm.auth_token.get_secret_value() == SENTINEL_TOKENS[2]
    assert glm.thinking == "medium"

    # Unset ${ENV_VAR} warns and loads empty token without breaking sibling models;
    # invoking that model raises LLMProviderError cleanly.
    unset_reg = LLMRegistry.from_entries(
        [
            {
                "llm_model": "broken",
                "llm_base_url": "https://api.deepseek.com/",
                "llm_auth_token": "${VREF_UNSET_TOKEN}",
                "llm_type": "openai_completion",
            }
        ]
    )
    assert unset_reg.get("broken").auth_token.get_secret_value() == ""
    with pytest.raises(LLMProviderError, match="auth_token"):
        await LLMClient(unset_reg.get("broken")).complete_json(system="s", user="u")

    # Custom path base_url does not inject duplicate /v1
    seen_urls: list[str] = []
    seen_efforts: list[str | None] = []

    def fallback_handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        body = json.loads(request.content.decode("utf-8"))
        eff = body.get("reasoning_effort")
        seen_efforts.append(eff)
        if eff == "max":
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Invalid reasoning_effort: max. Valid values are: high, low, medium, none, xhigh"
                    }
                },
            )
        if eff == "xhigh":
            return httpx.Response(
                400,
                json={"error": {"message": "reasoning_effort xhigh is not supported"}},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"ok": true}'}}], "usage": {"total_tokens": 9}},
        )

    client = LLMClient(glm, transport=httpx.MockTransport(fallback_handler))
    r1 = await client.complete_json(
        system="s",
        user="u",
        json_schema={"type": "object"},
        thinking="max",
    )
    r2 = await client.complete_json(
        system="s",
        user="u",
        json_schema={"type": "object"},
        thinking="max",
    )
    assert seen_urls[0] == "https://open.bigmodel.cn/api/paas/v4/chat/completions"
    # Turn 1 steps down max -> xhigh -> high; turn 2 reuses cached high without retrying
    assert seen_efforts == ["max", "xhigh", "high", "high"]
    assert r1.used_schema is True
    assert r2.used_schema is True

    # Legacy model rejecting reasoning_effort=none falls back to omitting field & caches None
    legacy_efforts: list[str | None] = []

    def legacy_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        eff = body.get("reasoning_effort")
        legacy_efforts.append(eff)
        if eff is not None:
            return httpx.Response(
                400,
                json={"error": {"message": "Unrecognized request argument supplied: reasoning_effort"}},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"ok": true}'}}], "usage": {"total_tokens": 7}},
        )

    legacy_client = LLMClient(cfg, transport=httpx.MockTransport(legacy_handler))
    await legacy_client.complete_json(system="s", user="u", json_schema={"type": "object"}, thinking="none")
    await legacy_client.complete_json(system="s", user="u", json_schema={"type": "object"}, thinking="none")
    assert legacy_efforts == ["none", None, None]
