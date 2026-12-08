"""Offline tests for VRF1 binary codec, FastAPI REST/WS server, 6-tool MCP server, and CLI."""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from videoref3d.api.app import create_app
from videoref3d.cli import build_parser
from videoref3d.cli import main as cli_main
from videoref3d.engine.session import CompiledBundle
from videoref3d.mcp.server import TOOL_NAMES, VideoRefMCPServer
from videoref3d.motions.starters import populate_starter_library
from videoref3d.protocol.vrf1 import (
    FLAG_CAMERA_DIRTY,
    FLAG_HAS_FINGERS,
    FLAG_HAS_WORLD_POS,
    FLAG_PROPS_DIRTY,
    VRF1_HEADER_BYTES,
    VRF1_HEADER_STRUCT,
    decode_vrf1,
    encode_vrf1,
)
from videoref3d.schema.models import (
    ActorSpec,
    FrameRange,
    ProjectState,
    PropSpec,
    ShotSpec,
    SpawnSpec,
    StageSpec,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_FIXTURE_PATH = REPO_ROOT / "frontend" / "src" / "net" / "__tests__" / "vrf1_fixture.bin"


def _make_bundle(
    *,
    num_frames: int,
    num_actors: int,
    num_props: int,
    num_joints: int = 22,
    num_fingers: int = 0,
) -> CompiledBundle:
    rng = np.random.default_rng(123)
    root_pos = rng.normal(0.0, 1.0, size=(num_actors, num_frames, 3)).astype(np.float32)
    delta_rot = np.zeros((num_actors, num_frames, num_joints, 4), dtype=np.float32)
    delta_rot[..., 3] = 1.0
    world_pos = rng.normal(0.0, 1.0, size=(num_actors, num_frames, num_joints, 3)).astype(np.float32)
    finger_rot = None
    if num_fingers > 0:
        finger_rot = np.zeros((num_actors, num_frames, num_fingers, 4), dtype=np.float32)
        finger_rot[..., 3] = 1.0
    prop_pose = np.zeros((num_props, num_frames, 7), dtype=np.float32)
    prop_pose[..., :3] = rng.normal(0.0, 2.0, size=(num_props, num_frames, 3)).astype(np.float32)
    prop_pose[..., 6] = 1.0
    camera = np.zeros((num_frames, 10), dtype=np.float32)
    camera[:, :3] = np.array([0.0, 1.6, 4.5], dtype=np.float32)
    camera[:, 4] = 1.0
    camera[:, 6] = 39.6
    shot_idx = (np.arange(num_frames, dtype=np.uint16) % 4).astype(np.uint16)
    return CompiledBundle(
        duration_frames=num_frames,
        actor_ids=[f"actor_{i}" for i in range(num_actors)],
        root_pos=root_pos,
        delta_rot_xyzw=delta_rot,
        world_joint_pos=world_pos,
        finger_rot_xyzw=finger_rot,
        prop_ids=[f"prop_{i}" for i in range(num_props)],
        prop_pose=prop_pose,
        camera=camera,
        shot_idx=shot_idx,
    )


def _write_temp_config(tmp_path: Path, token: str = "sk-SUPER-SECRET-999") -> Path:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        f"""- llm_model: "deepseek-flash,gpt-5-mini"
  llm_base_url: "https://mock-llm.local/v1"
  llm_auth_token: "{token}"
  llm_type: "openai_completion"
  max_output_tokens: 4096
  thinking: "none"
- llm_model: "claude-mock"
  llm_base_url: "https://mock-anthropic.local"
  llm_auth_token: "{token}-SECOND"
  llm_type: "anthropic_message"
  thinking: "max"
""",
        encoding="utf-8",
    )
    return cfg


def _sample_project(project_id: str = "demo_1", duration_frames: int = 120) -> ProjectState:
    return ProjectState(
        id=project_id,
        name="Demo Arena",
        rev=0,
        seed=7,
        duration_frames=duration_frames,
        stage=StageSpec(
            props=[
                PropSpec(
                    id="crate_1",
                    label="Crate 1",
                    kind="crate",
                    size=(1.0, 0.85, 1.0),
                    position=(-2.5, 0.425, -2.0),
                    mode="static",
                    walkable_top=True,
                ),
                PropSpec(
                    id="crate_2",
                    label="Crate 2",
                    kind="crate",
                    size=(0.8, 0.8, 0.8),
                    position=(2.5, 0.4, -2.0),
                    mode="dynamic",
                ),
            ]
        ),
        cast=[
            ActorSpec(id="A", name="Fighter A", spawn=SpawnSpec(position=(-1.0, 0.0, 0.0), yaw_deg=90.0)),
            ActorSpec(id="B", name="Fighter B", spawn=SpawnSpec(position=(1.0, 0.0, 0.0), yaw_deg=-90.0)),
        ],
        shots=[
            ShotSpec(
                id="s1",
                frames=FrameRange(start=0, end=duration_frames // 2),
                preset="two_shot",
                subject_ids=["A", "B"],
                lens_mm=35.0,
            ),
            ShotSpec(
                id="s2",
                frames=FrameRange(start=duration_frames // 2, end=duration_frames),
                preset="over_the_shoulder",
                subject_ids=["A", "B"],
                lens_mm=50.0,
            ),
        ],
    )


def test_vrf1_header_32_bytes_and_odd_counts_aligned() -> None:
    """Verifies 32-byte header, odd-count padding, 4-byte offsets, ~324 KiB full payload, and golden fixture."""
    assert VRF1_HEADER_BYTES == 32
    assert VRF1_HEADER_STRUCT.size == 32

    # Odd counts: N=1, P=3, T=5 (triggers 2-byte trailing pad after shot_idx)
    b_odd = _make_bundle(num_frames=20, num_actors=1, num_props=3)
    raw_odd = encode_vrf1(
        b_odd,
        rev=7,
        start_frame=12,
        num_frames=5,
        include_world_pos=True,
        include_props=True,
        include_camera=True,
    )
    assert raw_odd[:4] == b"VRF1"
    assert len(raw_odd) % 4 == 0
    assert raw_odd[-2:] == b"\x00\x00"

    dec_odd = decode_vrf1(raw_odd)
    assert dec_odd["version"] == 1
    assert dec_odd["rev"] == 7
    assert dec_odd["start_frame"] == 12
    assert dec_odd["num_frames"] == 5
    assert dec_odd["num_actors"] == 1
    assert dec_odd["num_joints"] == 22
    assert dec_odd["num_props"] == 3
    assert dec_odd["flags"] == (FLAG_HAS_WORLD_POS | FLAG_PROPS_DIRTY | FLAG_CAMERA_DIRTY)
    for seg_name, off in dec_odd["offsets"].items():
        if seg_name != "shot_idx":
            assert off % 4 == 0, f"segment {seg_name} offset {off} not 4-byte aligned"
        else:
            assert off % 2 == 0
    assert dec_odd["actor_ids"].tolist() == [0]
    assert dec_odd["prop_ids"].tolist() == [0, 1, 2]
    assert np.allclose(dec_odd["root_pos"], b_odd.root_pos[:, 12:17, :])
    assert np.allclose(dec_odd["world_joint_pos"], b_odd.world_joint_pos[:, 12:17, :, :])
    assert np.allclose(dec_odd["prop_pose"], b_odd.prop_pose[:, 12:17, :])
    assert np.allclose(dec_odd["camera"], b_odd.camera[12:17, :])
    assert np.array_equal(dec_odd["shot_idx"], b_odd.shot_idx[12:17])

    # Full 10s 240-frame packet: N=2, P=3, T=240 == 331,732 bytes (~323.96 KiB)
    b_full = _make_bundle(num_frames=240, num_actors=2, num_props=3)
    raw_full = encode_vrf1(b_full, rev=1, include_world_pos=True, include_props=True, include_camera=True)
    assert len(raw_full) == 331_732
    kib = len(raw_full) / 1024.0
    assert 320.0 < kib < 328.0
    dec_full = decode_vrf1(raw_full)
    assert dec_full["actor_ids"].tolist() == [0, 1]
    assert dec_full["prop_ids"].tolist() == [0, 1, 2]
    for off in dec_full["offsets"].values():
        assert off % 4 == 0

    # Optional finger channel & camera-only packet
    b_fing = _make_bundle(num_frames=4, num_actors=1, num_props=0, num_fingers=30)
    raw_fing = encode_vrf1(
        b_fing, rev=2, include_world_pos=False, include_camera=False, include_props=False, include_fingers=True
    )
    dec_fing = decode_vrf1(raw_fing)
    assert dec_fing["flags"] == FLAG_HAS_FINGERS
    assert dec_fing["num_finger_joints"] == 30
    assert dec_fing["finger_rot_xyzw"].shape == (1, 4, 30, 4)

    raw_cam = encode_vrf1(
        b_full,
        rev=3,
        start_frame=10,
        num_frames=3,
        actor_indices=[],
        include_props=False,
        include_camera=True,
    )
    assert len(raw_cam) == 32 + 3 * 10 * 4 + 3 * 2 + 2
    dec_cam = decode_vrf1(raw_cam)
    assert dec_cam["num_actors"] == 0
    assert dec_cam["actor_ids"] is None
    assert dec_cam["camera"].shape == (3, 10)

    # Error rejections
    with pytest.raises(ValueError, match="short"):
        decode_vrf1(b"VRF1")
    with pytest.raises(ValueError, match="magic"):
        decode_vrf1(b"XXXX" + raw_odd[4:])
    bad_ver = bytearray(raw_odd)
    struct.pack_into("<H", bad_ver, 4, 9)
    with pytest.raises(ValueError, match="version"):
        decode_vrf1(bytes(bad_ver))
    with pytest.raises(ValueError, match="truncated"):
        decode_vrf1(raw_odd[:-8])
    bad_len = bytearray(raw_odd)
    struct.pack_into("<I", bad_len, 28, 16)
    with pytest.raises(ValueError, match="payload_bytes"):
        decode_vrf1(bytes(bad_len))

    # Golden cross-language fixture sanity
    assert GOLDEN_FIXTURE_PATH.is_file(), "Golden vrf1_fixture.bin must exist"
    fix_bytes = GOLDEN_FIXTURE_PATH.read_bytes()
    assert len(fix_bytes) == 331_732
    fix_dec = decode_vrf1(fix_bytes)
    assert fix_dec["num_frames"] == 240
    assert fix_dec["num_actors"] == 2
    assert fix_dec["num_props"] == 3
    assert fix_dec["num_joints"] == 22


def test_settings_redacts_tokens(tmp_path: Path) -> None:
    """Review Focus #5: auth tokens NEVER appear in GET/PUT /api/settings responses."""
    sentinel = "sk-SUPER-SECRET-999"
    cfg_path = _write_temp_config(tmp_path, token=sentinel)
    app = create_app(tmp_path / "ws", config_path=cfg_path, auto_init_starters=False)

    with TestClient(app) as client:
        r_get = client.get("/api/settings")
        assert r_get.status_code == 200
        assert sentinel not in r_get.text
        assert "auth_token" not in r_get.text
        assert "llm_auth_token" not in r_get.text

        data = r_get.json()
        assert data["default_model"] == "deepseek-flash"
        assert data["thinking"] == "none"
        model_names = [m["model"] for m in data["models"]]
        assert model_names == ["deepseek-flash", "gpt-5-mini", "claude-mock"]
        for entry in data["models"]:
            assert set(entry.keys()) == {
                "model",
                "base_url",
                "llm_type",
                "max_output_tokens",
                "thinking",
                "is_default",
            }

        r_put = client.put(
            "/api/settings",
            json={
                "default_model": "gpt-5-mini",
                "thinking": "max",
                "default_export": {"width": 1920, "height": 1080, "bitrate_mbps": 12},
            },
        )
        assert r_put.status_code == 200
        assert sentinel not in r_put.text
        assert "auth_token" not in r_put.text
        updated = r_put.json()
        assert updated["default_model"] == "gpt-5-mini"
        assert updated["thinking"] == "max"
        assert updated["default_export"]["width"] == 1920
        defaults = [m["model"] for m in updated["models"] if m["is_default"]]
        assert defaults == ["gpt-5-mini"]

        r_bad = client.put("/api/settings", json={"default_model": "nonexistent-model"})
        assert r_bad.status_code == 400


def test_upload_rejects_path_traversal(tmp_path: Path) -> None:
    """Review Focus #5: rejects traversal filenames & bad job_ids with HTTP 400; stores safe uploads."""
    ws = tmp_path / "ws"
    cfg_path = tmp_path / "missing_config.yaml"
    app = create_app(ws, config_path=cfg_path, auto_init_starters=False)

    with TestClient(app) as client:
        bad_filenames = [
            "../escape.mp4",
            "..\\escape.mp4",
            "/etc/passwd",
            "a/b.mp4",
            "a\\b.mp4",
            ".hidden.mp4",
            "sub/../evil.mp4",
            "bad\x00name.mp4",
        ]
        for bad_name in bad_filenames:
            r1 = client.post(
                "/api/exports/job_safe_1/upload",
                files={"file": (bad_name, b"evil", "application/octet-stream")},
            )
            assert r1.status_code == 400, f"expected 400 for file.filename={bad_name!r}, got {r1.status_code}"

            r2 = client.post(
                "/api/exports/job_safe_1/upload",
                files={"file": ("ok.mp4", b"evil", "application/octet-stream")},
                data={"filename": bad_name},
            )
            assert r2.status_code == 400, f"expected 400 for form filename={bad_name!r}, got {r2.status_code}"

        # Raw multipart payload with literal NUL byte (bypassing httpx percent-encoding)
        boundary = "vrf3dtestbound"
        raw_nul_body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="evil\x00.mp4"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
            "evil\r\n"
            f"--{boundary}--\r\n"
        ).encode("latin1")
        r_nul = client.post(
            "/api/exports/job_safe_1/upload",
            content=raw_nul_body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        assert r_nul.status_code == 400

        # Bad job IDs (single-segment invalid IDs strictly 400; encoded slash rejected with 400 or 404 by router)
        for bad_job in ("bad..id", "bad$id", "a" * 65, ".dot", "job%20space"):
            r_job = client.post(
                f"/api/exports/{bad_job}/upload",
                files={"file": ("color_clay.mp4", b"payload", "video/mp4")},
                data={"filename": "color_clay.mp4"},
            )
            assert r_job.status_code == 400, f"expected 400 for job_id={bad_job!r}, got {r_job.status_code}"

        r_slash_job = client.post(
            "/api/exports/..%2Fevil/upload",
            files={"file": ("color_clay.mp4", b"payload", "video/mp4")},
            data={"filename": "color_clay.mp4"},
        )
        assert r_slash_job.status_code in (400, 404)

        # Ensure nothing leaked outside exports/
        assert not (ws / "escape.mp4").exists()
        assert not (ws / "exports" / "escape.mp4").exists()

        # Valid upload writes exact bytes & appears in GET /api/exports/{job_id}
        payload = b"\x00\x00\x00\x18ftypmp42-mock-video-bytes-12345"
        r_ok = client.post(
            "/api/exports/job_ok_01/upload",
            files={"file": ("color_clay.mp4", payload, "video/mp4")},
            data={"filename": "color_clay.mp4"},
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["job_id"] == "job_ok_01"
        assert body["filename"] == "color_clay.mp4"
        assert body["bytes_written"] == len(payload)
        assert body["path"] == "exports/job_ok_01/color_clay.mp4"

        saved_path = ws / "exports" / "job_ok_01" / "color_clay.mp4"
        assert saved_path.is_file()
        assert saved_path.read_bytes() == payload

        r_inspect = client.get("/api/exports/job_ok_01")
        assert r_inspect.status_code == 200
        assert r_inspect.json()["status"] == "uploaded"
        assert [f["filename"] for f in r_inspect.json()["files"]] == ["color_clay.mp4"]

        # Mannequin path traversal check
        r_trav = client.get("/api/assets/mannequins/..%2F..%2Fconfig.example.yaml")
        assert r_trav.status_code == 400


def test_projects_assets_and_motions_rest_crud(tmp_path: Path) -> None:
    """Verifies health, project CRUD, rig profiles, mannequin download, motion search, and missing queue."""
    ws = tmp_path / "ws"
    app = create_app(ws, config_path=tmp_path / "no_cfg.yaml", auto_init_starters=True)

    with TestClient(app) as client:
        rh = client.get("/api/health")
        assert rh.status_code == 200
        assert rh.json()["status"] == "ok"
        assert rh.json()["clips_count"] >= 17

        # Rig profiles & mannequin asset
        r_rp = client.get("/api/assets/rig-profiles")
        assert r_rp.status_code == 200
        names = {p["name"] for p in r_rp.json()}
        assert {"soma77", "mixamo", "ue5"}.issubset(names)

        r_glb = client.get("/api/assets/mannequins/kimodo-soma77.glb")
        assert r_glb.status_code == 200
        assert r_glb.content[:4] == b"glTF"

        # Project CRUD
        r_create = client.post(
            "/api/projects",
            json={"id": "p_crud", "name": "CRUD Test", "duration_frames": 120, "seed": 9},
        )
        assert r_create.status_code == 200
        assert (ws / "projects" / "p_crud.vref.json").is_file()

        assert any(p["id"] == "p_crud" for p in client.get("/api/projects").json())
        assert client.get("/api/projects/bad..id").status_code == 400

        proj = _sample_project("p_crud", duration_frames=120)
        r_put = client.put("/api/projects/p_crud", json=proj.model_dump(mode="json"))
        assert r_put.status_code == 200
        assert len(r_put.json()["cast"]) == 2

        # Export meta bundle
        r_meta = client.get("/api/projects/p_crud/export-meta", params={"width": 640, "height": 360})
        assert r_meta.status_code == 200
        meta = r_meta.json()
        assert set(meta.keys()) == {"camera_json", "pose_2d_json", "cuts_otio"}
        assert meta["camera_json"]["duration_frames"] == 120
        assert meta["pose_2d_json"]["duration_frames"] == 120

        # Motions search + FTS5 punctuation safety + missing clips log/delete
        r_search = client.get("/api/motions/search", params={"q": "直拳: 'parry' - /", "paired": True, "limit": 5})
        assert r_search.status_code == 200
        assert r_search.json()["total"] >= 1
        assert "name" in r_search.json()["items"][0]

        r_miss_q = client.get(
            "/api/motions/search",
            params={"q": "zyxwvut_nonexistent_backflip_999", "log_missing": True},
        )
        assert r_miss_q.status_code == 200
        assert r_miss_q.json()["is_placeholder"] is True

        missing = client.get("/api/motions/missing").json()
        assert len(missing) >= 1
        rec_id = missing[0]["id"]
        assert client.delete(f"/api/motions/missing/{rec_id}").json() == {"deleted": True, "id": rec_id}
        assert client.delete(f"/api/motions/missing/{rec_id}").status_code == 404

        # Delete project
        r_del = client.delete("/api/projects/p_crud")
        assert r_del.status_code == 200
        assert r_del.json() == {"deleted": True, "id": "p_crud"}
        assert client.get("/api/projects/p_crud").status_code == 404


def test_ws_command_broadcast_and_binary_vrf1(tmp_path: Path) -> None:
    """2 WS clients receive state_sync + binary VRF1 on apply_patch; stale base_rev gives rev_conflict; Undo/Redo works."""
    ws = tmp_path / "ws"
    app = create_app(ws, config_path=tmp_path / "no_cfg.yaml", auto_init_starters=False)

    with TestClient(app) as client:
        proj = _sample_project("ws_proj", duration_frames=60)
        assert client.put("/api/projects/ws_proj", json=proj.model_dump(mode="json")).status_code == 200

        with (
            client.websocket_connect("/ws/session/ws_proj") as ws1,
            client.websocket_connect("/ws/session/ws_proj") as ws2,
        ):
            # Initial sync + full VRF1 on both clients
            s1_init = ws1.receive_json()
            b1_init = ws1.receive_bytes()
            s2_init = ws2.receive_json()
            b2_init = ws2.receive_bytes()
            assert s1_init["event"] == "state_sync" and s1_init["rev"] == 0
            assert s2_init["event"] == "state_sync" and s2_init["rev"] == 0
            assert b1_init[:4] == b"VRF1" and b2_init[:4] == b"VRF1"
            dec_init = decode_vrf1(b1_init)
            assert dec_init["num_frames"] == 60
            assert dec_init["num_actors"] == 2
            assert dec_init["num_props"] == 2

            # Ping
            ws1.send_json({"op": "ping", "cmd_id": "p1"})
            assert ws1.receive_json()["event"] == "pong"

            # Client 1 moves crate_1 -> BOTH clients receive state_sync + binary VRF1
            ws1.send_json(
                {
                    "op": "apply_patch",
                    "cmd_id": "c1",
                    "base_rev": 0,
                    "reason": "move crate",
                    "payload": {
                        "ops": [{"op": "replace", "path": "stage.prop.crate_1.position", "value": [-3.2, 0.425, -2.1]}]
                    },
                }
            )
            msg1 = ws1.receive_json()
            bin1 = ws1.receive_bytes()
            msg2 = ws2.receive_json()
            bin2 = ws2.receive_bytes()
            assert msg1["event"] == "state_sync" and msg1["rev"] == 1
            assert msg2["event"] == "state_sync" and msg2["rev"] == 1
            assert msg2["project"]["stage"]["props"][0]["position"][0] == pytest.approx(-3.2)
            assert bin1[:4] == b"VRF1" and bin2[:4] == b"VRF1"
            assert decode_vrf1(bin2)["rev"] == 1

            # Camera-only patch -> minimal camera-only VRF1 (num_actors == 0, no props)
            ws1.send_json(
                {
                    "op": "apply_patch",
                    "cmd_id": "c2",
                    "base_rev": 1,
                    "payload": {"ops": [{"op": "replace", "path": "shot.s1.lens_mm", "value": 50.0}]},
                }
            )
            _ = ws1.receive_json()
            cam_bin1 = ws1.receive_bytes()
            _ = ws2.receive_json()
            _ = ws2.receive_bytes()
            dec_cam = decode_vrf1(cam_bin1)
            assert dec_cam["num_actors"] == 0
            assert dec_cam["num_props"] == 0
            assert dec_cam["flags"] == FLAG_CAMERA_DIRTY

            # Stale base_rev -> rev_conflict returned to sender with latest project
            ws2.send_json(
                {
                    "op": "apply_patch",
                    "cmd_id": "stale_1",
                    "base_rev": 0,
                    "payload": {"ops": [{"op": "replace", "path": "shot.s1.lens_mm", "value": 24.0}]},
                }
            )
            err = ws2.receive_json()
            assert err["event"] == "error"
            assert err["code"] == "rev_conflict"
            assert err["actual_rev"] == 2
            assert err["expected_rev"] == 0
            assert err["project"]["rev"] == 2

            # REST 409 Conflict check too
            r_409 = client.post(
                "/api/projects/ws_proj/command",
                json={
                    "base_rev": 1,
                    "ops": [{"op": "replace", "path": "shot.s1.lens_mm", "value": 28.0}],
                },
            )
            assert r_409.status_code == 409
            assert r_409.json()["expected_rev"] == 1
            assert r_409.json()["actual_rev"] == 2

            # Lock + Undo + Redo over WS (lock survives Undo/Redo)
            ws1.send_json(
                {
                    "op": "set_lock",
                    "cmd_id": "lk1",
                    "base_rev": 2,
                    "reason": "keep s2",
                    "payload": {"paths": ["shot.s2"], "locked": True},
                }
            )
            assert ws1.receive_json()["rev"] == 3
            assert ws2.receive_json()["rev"] == 3

            ws1.send_json({"op": "undo", "cmd_id": "u1", "base_rev": 3, "payload": {}})
            u_sync1 = ws1.receive_json()
            _ = ws1.receive_bytes()
            u_sync2 = ws2.receive_json()
            _ = ws2.receive_bytes()
            assert u_sync1["project"]["shots"][0]["lens_mm"] == pytest.approx(35.0)
            assert u_sync2["project"]["locks"][0]["path"] == "shot.s2"

            ws1.send_json({"op": "redo", "cmd_id": "r1", "base_rev": u_sync1["rev"], "payload": {}})
            r_sync1 = ws1.receive_json()
            _ = ws1.receive_bytes()
            _ = ws2.receive_json()
            _ = ws2.receive_bytes()
            assert r_sync1["project"]["shots"][0]["lens_mm"] == pytest.approx(50.0)
            assert r_sync1["project"]["locks"][0]["path"] == "shot.s2"

            # Export request dispatched to connected WS client
            r_exp = client.post(
                "/api/projects/ws_proj/export-request",
                json={"passes": ["color_clay", "camera_json"], "width": 1280, "height": 720},
            )
            assert r_exp.status_code == 200
            assert r_exp.json()["status"] == "dispatched"
            assert r_exp.json()["connected_clients"] == 2
            ev1 = ws1.receive_json()
            ev2 = ws2.receive_json()
            assert ev1["event"] == "export_request" and ev1["job_id"] == r_exp.json()["job_id"]
            assert ev2["event"] == "export_request" and ev2["passes"] == ["color_clay", "camera_json"]


def _parse_mcp_tool_payload(resp: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    res = resp["result"]
    text = res["content"][0]["text"]
    parsed = json.loads(text)
    assert parsed == res["structuredContent"]
    return parsed, bool(res["isError"])


async def test_mcp_6_tools_proxy_and_offline(tmp_path: Path) -> None:
    """Verifies exact 6 MCP tools in both ASGI HTTP proxy mode and --offline direct-file mode."""
    ws = tmp_path / "ws"
    app = create_app(ws, config_path=tmp_path / "no_cfg.yaml", auto_init_starters=True)

    # Seed project via ASGI transport (zero sockets!)
    proj = _sample_project("mcp_proj", duration_frames=120)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as ac:
        r_put = await ac.put("/api/projects/mcp_proj", json=proj.model_dump(mode="json"))
        assert r_put.status_code == 200

    # --- 1. Proxy mode ---
    async with VideoRefMCPServer(
        server_url="http://127.0.0.1:8765",
        default_project_id="mcp_proj",
        transport=httpx.ASGITransport(app=app),
    ) as proxy:
        init_r = await proxy.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init_r is not None and init_r["result"]["serverInfo"]["name"] == "videoref3d"
        assert await proxy.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
        ping_r = await proxy.handle_request({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        assert ping_r == {"jsonrpc": "2.0", "id": 2, "result": {}}

        list_r = await proxy.handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
        assert list_r is not None
        names = [t["name"] for t in list_r["result"]["tools"]]
        assert len(names) == 6
        assert tuple(names) == TOOL_NAMES

        # 1) get_state (summary + full + qa + ids filter)
        st_r = await proxy.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "get_state", "arguments": {"scope": "summary", "ids": ["crate_1", "A"]}},
            }
        )
        st, is_err = _parse_mcp_tool_payload(st_r)
        assert not is_err
        assert st["rev"] == 0
        assert [p["id"] for p in st["props"]] == ["crate_1"]
        assert [a["id"] for a in st["actors"]] == ["A"]

        # 2) set_lock
        lk_r = await proxy.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "set_lock",
                    "arguments": {"paths": ["stage.prop.crate_2"], "locked": True, "reason": "pin crate 2"},
                },
            }
        )
        lk, is_err = _parse_mcp_tool_payload(lk_r)
        assert not is_err and lk["rev"] == 1
        assert lk["locks"][0]["path"] == "stage.prop.crate_2"

        # 3) apply_patch (one allowed + one locked skipped + spatial diff)
        ap_r = await proxy.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "apply_patch",
                    "arguments": {
                        "base_rev": 1,
                        "reason": "shift crate 1",
                        "ops": [
                            {"op": "replace", "path": "stage.prop.crate_1.position", "value": [-1.5, 0.425, -2.0]},
                            {"op": "replace", "path": "stage.prop.crate_2.position", "value": [9.0, 0.4, -2.0]},
                        ],
                    },
                },
            }
        )
        ap, is_err = _parse_mcp_tool_payload(ap_r)
        assert not is_err and ap["rev"] == 2
        assert ap["skipped_locked"] == ["stage.prop.crate_2.position"]
        assert ap["spatial_diff"]["props"]["crate_1"]["delta_m"] == [1.0, 0.0, 0.0]
        assert ap["dirty"]["props_dirty"] is True
        assert "total" in ap["qa_summary"]

        # Stale base_rev -> rev_conflict error
        stale_r = await proxy.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "apply_patch",
                    "arguments": {
                        "base_rev": 0,
                        "ops": [{"op": "replace", "path": "shot.s1.lens_mm", "value": 24.0}],
                    },
                },
            }
        )
        stale, is_err = _parse_mcp_tool_payload(stale_r)
        assert is_err and stale["error"] == "rev_conflict" and stale["actual_rev"] == 2

        # 4) search_clips
        sc_r = await proxy.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {"name": "search_clips", "arguments": {"query": "kick", "paired": True, "limit": 5}},
            }
        )
        sc, is_err = _parse_mcp_tool_payload(sc_r)
        assert not is_err and len(sc["items"]) >= 1

        # 5) validate
        val_r = await proxy.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {"name": "validate", "arguments": {"frames": [0, 60]}},
            }
        )
        val, is_err = _parse_mcp_tool_payload(val_r)
        assert not is_err and val["frame_range"] == {"start": 0, "end": 60}

        # 6) trigger_export with 0 WS browsers -> clean no_browser_connected + URL
        exp_r = await proxy.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "trigger_export", "arguments": {"passes": ["color_clay", "depth"]}},
            }
        )
        exp, is_err = _parse_mcp_tool_payload(exp_r)
        assert not is_err
        assert exp["status"] == "no_browser_connected"
        assert "http://127.0.0.1:8765" in exp["browser_url"]
        assert "mcp_proj" in exp["browser_url"]

    app.state.server_state.close()

    # --- 2. Offline direct-file mode + stdio loop ---
    offline_file = tmp_path / "offline_scene.vref.json"
    offline_file.write_text(json.dumps(proj.model_dump(mode="json")), encoding="utf-8")

    async with VideoRefMCPServer(offline_path=offline_file, lib_dir=ws / "motion_lib") as offline:
        off_list = await offline.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert tuple(t["name"] for t in off_list["result"]["tools"]) == TOOL_NAMES

        _, err_lk = _parse_mcp_tool_payload(
            await offline.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "set_lock", "arguments": {"paths": ["shot.s2"], "locked": True}},
                }
            )
        )
        assert not err_lk

        ap_off, err_ap = _parse_mcp_tool_payload(
            await offline.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "apply_patch",
                        "arguments": {
                            "base_rev": 1,
                            "reason": "offline lens edit",
                            "ops": [
                                {"op": "replace", "path": "shot.s1.lens_mm", "value": 28.0},
                                {"op": "replace", "path": "shot.s2.lens_mm", "value": 85.0},
                            ],
                        },
                    },
                }
            )
        )
        assert not err_ap and ap_off["rev"] == 2
        assert ap_off["skipped_locked"] == ["shot.s2.lens_mm"]

        # Verify persisted back to offline JSON file
        saved = ProjectState.model_validate_json(offline_file.read_text(encoding="utf-8"))
        assert saved.rev == 2
        assert saved.shots[0].lens_mm == pytest.approx(28.0)
        assert saved.shots[1].lens_mm == pytest.approx(50.0)

        sc_off, err_sc = _parse_mcp_tool_payload(
            await offline.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "search_clips", "arguments": {"query": "parry", "limit": 3}},
                }
            )
        )
        assert not err_sc and len(sc_off["items"]) >= 1

        val_off, err_val = _parse_mcp_tool_payload(
            await offline.handle_request(
                {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "validate", "arguments": {}}}
            )
        )
        assert not err_val and val_off["rev"] == 2

        st_qa, err_qa = _parse_mcp_tool_payload(
            await offline.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {"name": "get_state", "arguments": {"scope": "qa"}},
                }
            )
        )
        assert not err_qa and "summary" in st_qa

        exp_off, err_exp = _parse_mcp_tool_payload(
            await offline.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "tools/call",
                    "params": {"name": "trigger_export", "arguments": {"passes": ["color_clay"]}},
                }
            )
        )
        assert not err_exp
        assert exp_off["status"] == "offline_mode"
        assert "serve" in exp_off["message"]

    # Stdio framing test (with notification + malformed line + tools/list)
    stdio_in = io.StringIO(
        "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                "{not-valid-json",
                json.dumps({"jsonrpc": "2.0", "id": 99, "method": "tools/list"}),
            ]
        )
        + "\n"
    )
    stdio_out = io.StringIO()
    srv_stdio = VideoRefMCPServer(offline_path=offline_file, lib_dir=ws / "motion_lib")
    await srv_stdio.run_stdio(stdin=stdio_in, stdout=stdio_out)
    lines = [json.loads(line) for line in stdio_out.getvalue().splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["error"]["code"] == -32700
    assert lines[1]["id"] == 99 and len(lines[1]["result"]["tools"]) == 6


def test_cli_help_and_init_starters(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verifies CLI subcommand parsing, --help, native --check, init-starters, and rule captioning."""
    parser = build_parser()
    assert parser.parse_args(["serve", "--port", "9000", "--workspace", str(tmp_path)]).port == 9000
    parsed_ingest = parser.parse_args(
        [
            "ingest",
            str(tmp_path),
            "--precision",
            "fp32",
            "--pair-rules",
            "none",
            "--workers",
            "2",
            "--include-poses",
            "--force",
            "--check",
        ]
    )
    assert parsed_ingest.precision == "fp32"
    assert parsed_ingest.workers == 2
    assert parsed_ingest.include_poses is True
    assert parsed_ingest.force is True
    assert parsed_ingest.check is True
    assert parser.parse_args(["caption", "--mode", "rule", "--batch-size", "25"]).batch_size == 25
    assert parser.parse_args(["mcp", "--offline", "scene.vref.json"]).offline == Path("scene.vref.json")
    assert parser.parse_args(["pack-mannequin", "--out", "m.glb"]).out == Path("m.glb")

    with pytest.raises(SystemExit) as exc_help:
        cli_main(["--help"])
    assert exc_help.value.code == 0
    help_text = capsys.readouterr().out
    for cmd_name in ("serve", "ingest", "caption", "mcp", "pack-mannequin", "init-starters"):
        assert cmd_name in help_text

    # Safe local native --check (zero external DCC)
    rc_chk = cli_main(["ingest", "--check"])
    assert rc_chk == 0
    chk_payload = json.loads(capsys.readouterr().out)
    assert chk_payload["ok"] is True
    assert chk_payload["mode"] == "native"
    for ext in (".npz", ".bvh", ".glb", ".gltf"):
        assert ext in chk_payload["formats"]
    assert chk_payload["rig_profiles"] >= 1

    # init-starters into tmp_path
    lib_dir = tmp_path / "starter_lib"
    rc_init = cli_main(["init-starters", "--lib", str(lib_dir), "--assets", str(REPO_ROOT / "assets")])
    assert rc_init == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["clips_total"] >= 17
    assert (lib_dir / "index.sqlite").is_file()

    # rule caption pass over populated starter library (zero LLM calls)
    rc_cap = cli_main(["caption", "--lib", str(lib_dir), "--mode", "rule"])
    assert rc_cap == 0
    cap_out = json.loads(capsys.readouterr().out)
    assert cap_out["updated"] == summary["clips_total"]
    assert cap_out["mode"] == "rule"

    # Idempotency check
    again = populate_starter_library(lib_dir, REPO_ROOT / "assets")
    assert again["clips_total"] == summary["clips_total"]
