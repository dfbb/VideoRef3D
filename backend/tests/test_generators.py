"""Offline mocked tests for dual-engine HY-Motion + Kimodo generative motion router & extractors."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from videoref3d.generators.clients import GeneratorConfig, HyMotionClient, KimodoClient
from videoref3d.generators.router import GenerativeMotionRouter
from videoref3d.ingest.extractors import SOMA77_JOINT_NAMES, extract_npz_auto
from videoref3d.motions.store import MotionStore
from videoref3d.schema.models import ActorSpec, BeatSpec, ContactSpec, FrameRange, ProjectState, SpawnSpec


def _make_synthetic_hymotion_npz(n_frames: int = 60, fps: int = 30) -> bytes:
    poses = np.zeros((n_frames, 156), dtype=np.float32)
    t = np.linspace(0.0, 1.0, n_frames, dtype=np.float32)
    poses[:, 17 * 3 + 2] = 0.8 * np.sin(np.pi * t)  # right shoulder swing
    rh = np.zeros((n_frames, 3), dtype=np.float32)
    trans = np.stack([np.zeros_like(t), np.full_like(t, 1.18), 0.5 * t], axis=-1)
    kp = np.zeros((n_frames, 22, 3), dtype=np.float32)
    kp[:, 0, :] = np.stack([np.zeros_like(t), np.full_like(t, 0.96), 0.5 * t], axis=-1)
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        text=np.array("A boxer throws a sharp right cross."),
        gender=np.array("neutral"),
        poses=poses,
        trans=trans,
        Rh=rh,
        betas=np.zeros((1, 16), dtype=np.float64),
        keypoints3d=kp,
        mocap_framerate=np.array(fps, dtype=np.int64),
    )
    return buf.getvalue()


def _make_synthetic_kimodo_npz(n_frames: int = 60, fps: float = 30.0) -> bytes:
    n_j = len(SOMA77_JOINT_NAMES)
    local_mats = np.broadcast_to(np.eye(3, dtype=np.float32), (n_frames, n_j, 3, 3)).copy()
    t = np.linspace(0.0, 1.0, n_frames, dtype=np.float32)
    root_pos = np.stack([np.zeros_like(t), np.full_like(t, 0.94), -0.3 * t], axis=-1)
    fc6 = np.zeros((n_frames, 6), dtype=np.float32)
    fc6[:30, 1] = 1.0  # left grounded first half
    fc6[30:, 4] = 1.0  # right grounded second half
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        local_rot_mats=local_mats,
        root_positions=root_pos,
        foot_contacts=fc6,
        fps=np.array(fps, dtype=np.float32),
    )
    return buf.getvalue()


def test_hymotion_and_kimodo_npz_extractor_compat(tmp_path: Path) -> None:
    hy_file = tmp_path / "hy_sample.npz"
    hy_file.write_bytes(_make_synthetic_hymotion_npz(60, 30))
    hy_raw = extract_npz_auto(hy_file)[0]
    assert len(hy_raw.bone_names) == 52
    assert "jaw" not in hy_raw.bone_names
    assert abs(float(hy_raw.root_pos[0, 1]) - 0.96) < 1e-4

    km_file = tmp_path / "km_sample.npz"
    km_file.write_bytes(_make_synthetic_kimodo_npz(60, 30.0))
    km_raw = extract_npz_auto(km_file)[0]
    fc = km_raw.metadata.get("source_foot_contacts")
    assert isinstance(fc, np.ndarray)
    assert fc.shape == (60, 2)
    assert float(fc[0, 0]) == 1.0 and float(fc[0, 1]) == 0.0
    assert float(fc[-1, 0]) == 0.0 and float(fc[-1, 1]) == 1.0


async def test_dual_engine_leader_follower_routing_and_caching(tmp_path: Path) -> None:
    hy_bytes = _make_synthetic_hymotion_npz(72, 30)
    km_bytes = _make_synthetic_kimodo_npz(72, 30.0)
    hy_requests: list[dict[str, Any]] = []
    km_requests: list[dict[str, Any]] = []

    def hy_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "model": "HY-Motion-1.0"})
        if req.url.path == "/generate":
            body = json.loads(req.content.decode())
            hy_requests.append(body)
            return httpx.Response(
                200,
                json={
                    "id": "hy1",
                    "fps": 30,
                    "num_frames": 72,
                    "duration": body["duration"],
                    "elapsed_seconds": 0.1,
                    "samples": [{"seed": body["seeds"][0], "url": "/files/hy1_00.npz"}],
                },
            )
        if req.url.path == "/files/hy1_00.npz":
            return httpx.Response(200, content=hy_bytes)
        return httpx.Response(404)

    def km_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "model": "kimodo-soma-rp"})
        if req.url.path == "/generate":
            body = json.loads(req.content.decode())
            km_requests.append(body)
            return httpx.Response(
                200,
                json={
                    "id": "km1",
                    "fps": 30,
                    "num_frames": 72,
                    "duration": sum(body["durations"]),
                    "elapsed_seconds": 0.1,
                    "samples": [{"seed": body["seed"], "url": "/files/km1_00.npz"}],
                },
            )
        if req.url.path == "/files/km1_00.npz":
            return httpx.Response(200, content=km_bytes)
        return httpx.Response(404)

    cfg = GeneratorConfig(
        hymotion_url="http://mock-hy",
        kimodo_url="http://mock-km",
        kimodo_cli_fallback=False,
        kimodo_diffusion_steps=30,
    )
    hy_client = HyMotionClient(cfg, transport=httpx.MockTransport(hy_handler))
    km_client = KimodoClient(cfg, transport=httpx.MockTransport(km_handler))

    lib_dir = tmp_path / "motion_lib"
    lib_dir.mkdir()
    proj = ProjectState(
        id="proj_gen",
        name="Duel",
        duration_frames=144,
        cast=[
            ActorSpec(id="A", spawn=SpawnSpec(position=(-0.9, 0.0, 0.0), yaw_deg=90.0)),
            ActorSpec(id="B", spawn=SpawnSpec(position=(0.9, 0.0, 0.0), yaw_deg=-90.0)),
        ],
        beats=[
            BeatSpec(
                id="b1",
                frames=FrameRange(start=0, end=72),
                mode="paired",
                attacker="A",
                defender="B",
                category="paired_strike",
                query="A boxer steps forward and throws a right cross to the jaw.",
                defender_query="A boxer blocks with both forearms and slips sideways.",
                contact=ContactSpec(hit_frame=36, bone_a="RightHand", bone_b="LeftForeArm"),
            ),
            BeatSpec(
                id="b2",
                frames=FrameRange(start=72, end=144),
                mode="single",
                actor_id="A",
                category="acrobatic",
                query="An athlete sprints forward and vaults cleanly over a crate.",
                waypoints_2d=[(-0.9, 0.0), (0.0, 1.5), (1.0, 3.0)],
            ),
        ],
    )

    with MotionStore(lib_dir / "index.sqlite") as store:
        router = GenerativeMotionRouter(store, lib_dir, config=cfg, hymotion_client=hy_client, kimodo_client=km_client)
        resolved1, traces1 = await router.resolve_project_beats(proj)

        # b1 primary -> HY-Motion (strictly 1 seed!), b1 defender -> Kimodo with root2d constraint, b2 waypoints -> Kimodo
        assert len(hy_requests) == 1
        assert len(hy_requests[0]["seeds"]) == 1
        assert len(km_requests) == 2
        assert km_requests[0]["constraints"][0]["type"] == "root2d"
        assert km_requests[1]["constraints"][0]["type"] == "root2d"
        assert resolved1.beats[0].resolution is not None
        assert resolved1.beats[0].resolution.clip_id.startswith("gen_hy_")
        assert resolved1.beats[0].resolution.partner_clip_id.startswith("gen_km_")
        assert resolved1.beats[1].resolution is not None
        assert resolved1.beats[1].resolution.clip_id.startswith("gen_km_")
        assert len(traces1) == 3 and all(not t.cache_hit for t in traces1)

        # Second call hits local motion_lib cache with ZERO new HTTP generate calls
        _, traces2 = await router.resolve_project_beats(proj)
        assert len(hy_requests) == 1
        assert len(km_requests) == 2
        assert len(traces2) == 3 and all(t.cache_hit for t in traces2)


def test_motion_prompt_sanitization_normalizes_third_person_and_strips_vfx_horse_stance() -> None:
    """HY-Motion/Kimodo prompts stay third-person physical without VFX or horse-stance triggers."""
    from videoref3d.generators.router import _ensure_english_prompt

    noisy = (
        "Burst-state blitz: rapid straight punches wrapped in fiery orange energy flaring, "
        "slow wide stance shift on the grass five meters in the air!"
    )
    cleaned = _ensure_english_prompt(noisy, "paired_strike")
    low = cleaned.lower()
    assert cleaned.startswith("A person "), f"Expected third-person 'A person ...', got: {cleaned!r}"
    for banned in ("energy", "fiery", "flaring", "wide stance", "five meters"):
        assert banned not in low, f"Found banned token {banned!r} in {cleaned!r}"
    assert "punch" in low
    assert len(cleaned.split()) <= 38

    # Clean native HY-Motion prompts remain faithful
    native = "A person stands upright, steps forward with the left foot, and throws a fast left jab."
    assert _ensure_english_prompt(native, "combat_punch") == native
