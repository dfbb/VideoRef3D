"""End-to-end offline mock hero-slice test verifying Gates A & B, dirty cache, overrides, and locks."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from videoref3d.api.app import create_app
from videoref3d.engine.exporters import project_points_2d
from videoref3d.engine.session import ProjectSession
from videoref3d.motions.quat import q_from_axis_angle
from videoref3d.motions.store import MotionStore
from videoref3d.protocol.vrf1 import FLAG_CAMERA_DIRTY, decode_vrf1, encode_vrf1
from videoref3d.schema.constants import VREF22_INDEX
from videoref3d.schema.models import ProjectState

SENTINEL_TOKEN = "sk-MOCK-E2E-TOKEN-000"


def _hero_shot_dsl_payload() -> dict[str, Any]:
    """Deterministic 10s (240f) 2-fighter + 2 static crates + 1 kicked dynamic crate + 4-shot DSL."""
    return {
        "title": "仓库双人木箱近身格斗",
        "duration_frames": 240,
        "fps": 24,
        "props": [
            {
                "id": "crate_left",
                "label": "左侧木箱",
                "kind": "crate",
                "size": [1.0, 0.85, 1.0],
                "position": [-3.4, 0.425, -2.4],
                "yaw_deg": 0.0,
                "mode": "static",
                "walkable_top": True,
                "prop_events": [],
            },
            {
                "id": "crate_right",
                "label": "右侧木箱",
                "kind": "crate",
                "size": [1.0, 0.85, 1.0],
                "position": [3.4, 0.425, -2.4],
                "yaw_deg": 0.0,
                "mode": "static",
                "walkable_top": True,
                "prop_events": [],
            },
            {
                "id": "crate_kick",
                "label": "动态被踢木箱",
                "kind": "crate",
                "size": [0.6, 0.6, 0.6],
                "position": [0.0, 0.3, -2.2],
                "yaw_deg": 0.0,
                "mode": "dynamic",
                "walkable_top": False,
                "prop_events": [
                    {
                        "id": "ev_kick_impulse",
                        "kind": "impulse",
                        "frame": 144,
                        "velocity_xyz": [2.8, 1.4, -1.8],
                    }
                ],
            },
        ],
        "actors": [
            {
                "id": "A",
                "name": "红方格斗手",
                "color": "#D94E4E",
                "mannequin_id": "kimodo-soma77",
                "height_m": 1.760515,
                "hand_pose": "fist",
                "spawn": {
                    "position": [-0.95, 0.0, 0.0],
                    "yaw_deg": 90.0,
                    "facing_actor_id": "B",
                },
            },
            {
                "id": "B",
                "name": "蓝方格斗手",
                "color": "#3A78C9",
                "mannequin_id": "kimodo-soma77",
                "height_m": 1.760515,
                "hand_pose": "fist",
                "spawn": {
                    "position": [0.95, 0.0, 0.0],
                    "yaw_deg": -90.0,
                    "facing_actor_id": "A",
                },
            },
        ],
        "beats": [
            {
                "id": "b_guard_a",
                "frames": {"start": 0, "end": 48},
                "mode": "single",
                "actor_id": "A",
                "category": "combat_block",
                "query": "combat guard stance 格斗架势",
                "tags": ["guard", "idle"],
                "blend_in_frames": 0,
            },
            {
                "id": "b_guard_b",
                "frames": {"start": 0, "end": 48},
                "mode": "single",
                "actor_id": "B",
                "category": "combat_block",
                "query": "combat guard stance 格斗架势",
                "tags": ["guard", "idle"],
                "blend_in_frames": 0,
            },
            {
                "id": "b_strike_1",
                "frames": {"start": 48, "end": 120},
                "mode": "paired",
                "attacker": "A",
                "defender": "B",
                "category": "paired_strike",
                "query": "jab parry punch block 刺拳 招架",
                "tags": ["jab", "parry", "paired"],
                "blend_in_frames": 6,
                "contact": {
                    "hit_frame": 76,
                    "bone_a": "LeftHand",
                    "bone_b": "RightForeArm",
                    "hitstop_frames": 3,
                    "impulse_shake": 0.25,
                    "target_dist_m": 0.08,
                },
            },
            {
                "id": "b_kick_2",
                "frames": {"start": 120, "end": 192},
                "mode": "paired",
                "attacker": "A",
                "defender": "B",
                "category": "paired_strike",
                "query": "roundhouse kick block 鞭腿 格挡",
                "tags": ["roundhouse", "kick", "block", "paired"],
                "blend_in_frames": 6,
                "contact": {
                    "hit_frame": 144,
                    "bone_a": "RightFoot",
                    "bone_b": "LeftForeArm",
                    "hitstop_frames": 3,
                    "impulse_shake": 0.3,
                    "target_dist_m": 0.08,
                },
            },
            {
                "id": "b_end_a",
                "frames": {"start": 192, "end": 240},
                "mode": "single",
                "actor_id": "A",
                "category": "combat_block",
                "query": "combat guard stance 格斗架势",
                "tags": ["guard"],
                "blend_in_frames": 6,
            },
            {
                "id": "b_end_b",
                "frames": {"start": 192, "end": 240},
                "mode": "single",
                "actor_id": "B",
                "category": "combat_block",
                "query": "combat guard stance 格斗架势",
                "tags": ["guard"],
                "blend_in_frames": 6,
            },
        ],
        "camera_rules": {
            "enforce_180_axis": True,
            "axis_side": 1,
            "avoid_occlusion": True,
            "max_angular_vel_deg_per_frame": 12.0,
            "default_lens_mm": 35.0,
            "sensor_height_mm": 24.0,
        },
        "shots": [
            {
                "id": "s1",
                "frames": {"start": 0, "end": 60},
                "preset": "two_shot",
                "subject_ids": ["A", "B"],
                "lens_mm": 35.0,
                "distance_m": 4.8,
                "height_m": 1.6,
                "azimuth_deg": 0.0,
            },
            {
                "id": "s2",
                "frames": {"start": 60, "end": 120},
                "preset": "close_up_impact",
                "subject_ids": ["A", "B"],
                "lens_mm": 50.0,
                "distance_m": 3.4,
                "height_m": 1.5,
                "azimuth_deg": 18.0,
            },
            {
                "id": "s3",
                "frames": {"start": 120, "end": 180},
                "preset": "over_the_shoulder",
                "subject_ids": ["A", "B"],
                "lens_mm": 42.0,
                "distance_m": 4.0,
                "height_m": 1.6,
                "azimuth_deg": -22.0,
            },
            {
                "id": "s4",
                "frames": {"start": 180, "end": 240},
                "preset": "orbit",
                "subject_ids": ["A", "B"],
                "lens_mm": 35.0,
                "distance_m": 5.0,
                "height_m": 1.8,
                "azimuth_deg": 10.0,
            },
        ],
    }


def _build_mock_transport() -> tuple[httpx.MockTransport, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == f"Bearer {SENTINEL_TOKEN}"
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        assert body["model"] == "deepseek-flash"

        sys_text = body["messages"][0]["content"] if body.get("messages") else ""
        if "patch" in sys_text.lower() or "PatchOp" in sys_text:
            content = json.dumps(
                {
                    "ops": [
                        {"op": "replace", "path": "shot.s2.lens_mm", "value": 85.0},
                        {"op": "replace", "path": "shot.s3.lens_mm", "value": 55.0},
                    ]
                },
                ensure_ascii=False,
            )
        else:
            content = json.dumps(_hero_shot_dsl_payload(), ensure_ascii=False)

        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-mock-{len(calls)}",
                "object": "chat.completion",
                "model": "deepseek-flash",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 320, "completion_tokens": 410, "total_tokens": 730},
            },
        )

    return httpx.MockTransport(_handler), calls


def test_e2e_hero_slice_mock_10s_fight(tmp_path: Path) -> None:
    """Full 10s 240f Chinese 2-fighter hero slice through mocked deepseek-flash -> REST/WS -> Gates A & B."""
    ws = tmp_path / "workspace"
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"""- llm_model: "deepseek-flash"
  llm_base_url: "https://mock-deepseek.local/v1"
  llm_auth_token: "{SENTINEL_TOKEN}"
  llm_type: "openai_completion"
  max_output_tokens: 4096
  thinking: "none"
""",
        encoding="utf-8",
    )
    mock_transport, llm_calls = _build_mock_transport()
    app = create_app(ws, config_path=cfg_path, transport=mock_transport, auto_init_starters=True)

    with TestClient(app) as client:
        # Settings redaction check
        settings_resp = client.get("/api/settings")
        assert settings_resp.status_code == 200
        assert SENTINEL_TOKEN not in settings_resp.text

        # Create project & attach WS client before triggering LLM plan
        r_proj = client.post(
            "/api/projects",
            json={"id": "hero_10s", "name": "Hero 10s", "duration_frames": 240, "seed": 42},
        )
        assert r_proj.status_code == 200

        with client.websocket_connect("/ws/session/hero_10s") as sock:
            _ = sock.receive_json()
            _ = sock.receive_bytes()

            prompt_zh = (
                "两个人在仓库两个木箱之间近身格斗10秒，先对峙试探，"
                "然后刺拳招架带3帧顿帧，随后鞭腿格挡并踢飞动态木箱，四机位切换。"
            )
            r_plan = client.post(
                "/api/projects/hero_10s/llm/plan",
                json={"prompt": prompt_zh, "duration_frames": 240, "seed": 42, "thinking": "none"},
            )
            assert r_plan.status_code == 200
            plan_data = r_plan.json()
            assert plan_data["repairs_used"] == 0
            assert plan_data["fallback_used"] is False
            assert plan_data["rev"] == 1
            assert len(plan_data["project"]["cast"]) == 2
            assert len(plan_data["project"]["stage"]["props"]) == 3
            assert len(plan_data["project"]["shots"]) == 4

            # WS receives live state_sync + full 331,732-byte VRF1 packet
            ws_sync = sock.receive_json()
            vrf_bytes = sock.receive_bytes()
            assert ws_sync["event"] == "state_sync"
            assert ws_sync["rev"] == 1
            assert len(vrf_bytes) == 331_732
            pkt = decode_vrf1(vrf_bytes)
            assert pkt["num_frames"] == 240
            assert pkt["num_actors"] == 2
            assert pkt["num_props"] == 3
            assert pkt["num_joints"] == 22
            assert pkt["actor_ids"].tolist() == [0, 1]
            assert pkt["prop_ids"].tolist() == [0, 1, 2]

            # Dynamic kicked crate moves after frame 144 impulse
            crate_pos_before = pkt["prop_pose"][2, 140, :3]
            crate_pos_after = pkt["prop_pose"][2, 180, :3]
            assert float(np.linalg.norm(crate_pos_after - crate_pos_before)) > 0.3

            # Hitstop check: non-IK-chain body joints remain strictly frozen across 3-frame hitstop [76, 79)
            l_hand_world = pkt["world_joint_pos"][0, :, VREF22_INDEX["LeftHand"], :]
            assert np.all(np.isfinite(l_hand_world))
            ik_chain = {VREF22_INDEX["LeftArm"], VREF22_INDEX["LeftForeArm"]}
            frozen_joints = [j for j in range(22) if j not in ik_chain]
            frozen_rot = pkt["delta_rot_xyzw"][0, 76:79][:, frozen_joints, :]
            hs_diffs = np.linalg.norm(np.diff(frozen_rot, axis=0), axis=-1)
            assert float(np.max(hs_diffs)) < 1e-3
            root_hs_diffs = np.linalg.norm(np.diff(pkt["root_pos"][0, 76:79, :], axis=0), axis=-1)
            assert float(np.max(root_hs_diffs)) < 0.01

            # ---- GATE A: Projection < 0.5 px, exact 240 frames, deterministic VRF1 sha256 ----
            r_meta = client.get("/api/projects/hero_10s/export-meta", params={"width": 1280, "height": 720})
            assert r_meta.status_code == 200
            meta = r_meta.json()
            cam_json = meta["camera_json"]
            pose_json = meta["pose_2d_json"]
            otio_json = meta["cuts_otio"]

            assert cam_json["fps"] == 24
            assert cam_json["duration_frames"] == 240
            assert len(cam_json["frames"]) == 240
            assert len(pose_json["frames"]) == 240

            video_track = otio_json["tracks"]["children"][0]
            otio_sum = sum(c["source_range"]["duration"]["value"] for c in video_track["children"])
            assert otio_sum == pytest.approx(240.0)
            assert len(video_track["children"]) == 4

            max_px_err = 0.0
            actor_ids = [a["id"] for a in plan_data["project"]["cast"]]
            for f in (0, 24, 76, 120, 144, 199, 239):
                K = np.asarray(cam_json["frames"][f]["K"], dtype=np.float64)
                w2c = np.asarray(cam_json["frames"][f]["w2c"], dtype=np.float64)
                for a_idx, aid in enumerate(actor_ids):
                    uvz = project_points_2d(pkt["world_joint_pos"][a_idx, f], K, w2c)
                    kps = np.asarray(pose_json["frames"][f]["actors"][aid]["keypoints_2d"], dtype=np.float64)
                    err = float(np.max(np.hypot(uvz[:, 0] - kps[:, 0], uvz[:, 1] - kps[:, 1])))
                    max_px_err = max(max_px_err, err)
            assert max_px_err < 0.5, f"Gate A projection mismatch: {max_px_err:.4f} px"

            # Deterministic VRF1 sha256 across fresh reload from disk
            saved_file = ws / "projects" / "hero_10s.vref.json"
            saved_text = saved_file.read_text(encoding="utf-8")
            assert SENTINEL_TOKEN not in saved_text
            reloaded_proj = ProjectState.model_validate_json(saved_text)
            with MotionStore(ws / "motion_lib" / "index.sqlite", ws / "motion_lib" / "embeddings.npy") as st2:
                sess2 = ProjectSession(reloaded_proj, store=st2)
                raw2 = encode_vrf1(sess2.get_compiled_frame_bundle(), rev=reloaded_proj.rev)
            assert hashlib.sha256(vrf_bytes).hexdigest() == hashlib.sha256(raw2).hexdigest()

            # ---- GATE B: penetration < 0.03 m, foot skate < 0.02 m, 0 180° axis violations, 100% hit visibility ----
            qa_issues = plan_data["qa_issues"]
            unfixed_errors = [iss for iss in qa_issues if iss["severity"] == "error" and not iss["auto_fixed"]]
            assert not unfixed_errors, f"Unexpected unfixed QA errors: {unfixed_errors}"

            for iss in qa_issues:
                if iss["auto_fixed"]:
                    continue
                code = iss["code"].lower()
                if "penetration" in code or "collision" in code:
                    assert iss["value"] < 0.03, f"Gate B penetration violation: {iss}"
                if "skate" in code:
                    assert iss["value"] < 0.02, f"Gate B foot skate violation: {iss}"
                if "sink" in code:
                    assert iss["value"] < 0.01, f"Gate B ground sink violation: {iss}"
                assert "180" not in code and "axis" not in code, f"Gate B 180° axis violation: {iss}"
                if "occlu" in code and iss["frame"] in (76, 144):
                    pytest.fail(f"Gate B hit-frame occlusion violation: {iss}")

            # ---- Incremental camera edit: ZERO motion/prop/QA recomputation ----
            live_sess = app.state.server_state.sessions["hero_10s"]
            before_counts = dict(live_sess.compile_counts)

            r_cam = client.post(
                "/api/projects/hero_10s/command",
                json={
                    "base_rev": 1,
                    "reason": "widen establishing lens",
                    "ops": [{"op": "replace", "path": "shot.s1.lens_mm", "value": 24.0}],
                },
            )
            assert r_cam.status_code == 200
            assert r_cam.json()["dirty"]["camera_only"] is True
            assert live_sess.compile_counts["motion_runs"] == before_counts["motion_runs"]
            assert live_sess.compile_counts["prop_runs"] == before_counts["prop_runs"]
            assert live_sess.compile_counts["qa_runs"] == before_counts["qa_runs"]
            assert live_sess.compile_counts["camera_runs"] == before_counts["camera_runs"] + 1

            cam_sync = sock.receive_json()
            cam_pkt = decode_vrf1(sock.receive_bytes())
            assert cam_sync["rev"] == 2
            assert cam_pkt["num_actors"] == 0
            assert cam_pkt["flags"] == FLAG_CAMERA_DIRTY

            # ---- Manual post-QA pose override retention ----
            target_q = q_from_axis_angle(np.array([1.0, 0.0, 0.0]), math.radians(65.0)).astype(float).tolist()
            r_ov = client.post(
                "/api/projects/hero_10s/command",
                json={
                    "base_rev": 2,
                    "reason": "manual RightArm tweak",
                    "ops": [
                        {
                            "op": "add",
                            "path": "manual_pose_overrides",
                            "value": {
                                "id": "ov_arm_100",
                                "actor_id": "A",
                                "frame": 100,
                                "joint": "RightArm",
                                "mode": "replace",
                                "quat_xyzw": target_q,
                                "ease_in_frames": 4,
                                "ease_out_frames": 4,
                            },
                        }
                    ],
                },
            )
            assert r_ov.status_code == 200
            _ = sock.receive_json()
            ov_pkt = decode_vrf1(sock.receive_bytes())
            j_idx = VREF22_INDEX["RightArm"]
            got_q = ov_pkt["delta_rot_xyzw"][0, 100, j_idx, :]
            assert abs(float(np.dot(got_q, np.asarray(target_q, dtype=np.float32)))) > 0.999

            # Trigger prop move recompile -> auto-QA runs, manual pose override MUST still be retained!
            r_prop = client.post(
                "/api/projects/hero_10s/command",
                json={
                    "base_rev": 3,
                    "reason": "nudge left crate",
                    "ops": [{"op": "replace", "path": "stage.prop.crate_left.position", "value": [-3.8, 0.425, -2.5]}],
                },
            )
            assert r_prop.status_code == 200
            _ = sock.receive_json()
            after_prop_pkt = decode_vrf1(sock.receive_bytes())
            got_q_after = after_prop_pkt["delta_rot_xyzw"][0, 100, j_idx, :]
            assert abs(float(np.dot(got_q_after, np.asarray(target_q, dtype=np.float32)))) > 0.999

            # ---- Lock protection during mocked LLM patch ----
            r_lk = client.post(
                "/api/projects/hero_10s/locks",
                json={"paths": ["shot.s2"], "locked": True, "reason": "lock close-up", "base_rev": 4},
            )
            assert r_lk.status_code == 200
            _ = sock.receive_json()  # state_sync (no VRF1 for lock-only change)

            r_lpatch = client.post(
                "/api/projects/hero_10s/llm/patch",
                json={"instruction": "把 s2 和 s3 镜头都推近", "base_rev": 5},
            )
            assert r_lpatch.status_code == 200
            lp = r_lpatch.json()
            assert "shot.s2.lens_mm" in lp["skipped_locked"]
            shots_by_id = {s["id"]: s for s in lp["project"]["shots"]}
            assert shots_by_id["s2"]["lens_mm"] == pytest.approx(50.0)
            assert shots_by_id["s3"]["lens_mm"] == pytest.approx(55.0)
            assert len(llm_calls) == 2
