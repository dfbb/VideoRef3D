# VideoRef3D Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `/swarm` parallel wave execution (explicitly requested by user) or `superpowers:subagent-driven-development` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. **All verification in this phase uses offline mocks and unit tests — ZERO real LLM API calls and ZERO live `mac-host` SSH calls.**

**Goal:** Build VideoRef3D, a text-driven 3D white-box animation previsualization workbench (M1–M4 complete) that compiles natural-language text-to-video prompts via a Python single-source-of-truth engine into interactive Three.js 24 FPS multi-camera clay animations (with dynamic cuboid props, thousands-scale offline FBX motion library ingestion/retrieval, manual Studio editing, transactional MCP, and WebCodecs multi-pass MP4 export).

**Architecture:** Approach A — Python 3.12 backend (`FastAPI` + `WebSocket` + `Pydantic v2` + `NumPy`/`SciPy` + `SQLite FTS5`) owns 100% of state, `config.yaml` LLM planning, canonical `vref22` motion storage/retrieval/blending, dynamic cuboid simulation, deterministic kinematic QA (foot-locking IK, contact alignment, 3D capsule-OBB collision), post-QA manual pose overrides, constrained camera solver, Undo/Redo + `Locks` transaction stack, dirty-track cache, and 6-tool stdio MCP proxy. Thin Vite + React + TypeScript + imperative Three.js frontend receives 4-byte-aligned `VRF1` binary `Float32Array` frames for 60fps playback, Stage/Move/Shoot/Export editing, and client-side WebCodecs (`mediabunny`) MP4/multi-pass export.

**Tech Stack:** Python `3.12` (managed by `uv`), `fastapi`, `uvicorn[standard]`, `pydantic>=2.7`, `numpy`, `scipy`, `pyyaml`, `httpx`, `python-multipart`, `pytest`, `ruff`; TypeScript, `vite`, `react`, `three`, `zustand`, `tailwindcss`, `lucide-react`, `mediabunny` (or fallback WebCodecs MP4 muxer if unavailable), `vitest`.

**Spec:** `docs/superpowers/specs/2026-12-06-videoref3d-design.md`

## Global Constraints

- **Language & Coordinate System:** Right-handed `Y-up`, `+Z` forward, `1.0 = 1 meter`, floor `Y = 0`.
- **Time & Frame Ranges:** Strict integer `24 FPS`, half-open `[start, end)` (`duration = end - start`); V1 hero slice is `10s = [0, 240)`.
- **Quaternions:** Strictly unit `(x, y, z, w)` order everywhere (matching `scipy.spatial.transform.Rotation` and `THREE.Quaternion`). Angles are `deg` in JSON DSL, `rad` internally.
- **Python Version:** Pin Python `3.12` via `uv` (`requires-python = ">=3.12,<3.13"`).
- **Security & `config.yaml`:** Root `config.yaml` MUST be in `.gitignore` and NEVER committed, logged, or returned in REST/WS responses (`llm_auth_token` wrapped in `SecretStr`). Match exact schema: top-level YAML list with `llm_model` (comma-separated allowed), `llm_base_url`, `llm_auth_token`, `llm_type` (`openai_completion` | `openai_response` | `anthropic_message`), optional `max_output_tokens`, `thinking` (`max` | `none`, default override `"none"` for fast shot planning).
- **Testing Boundary:** ZERO real LLM HTTP calls and ZERO real `ssh dfbb@mac-host` calls in tests; use `httpx.MockTransport`, injected subprocess runners, mock WebCodecs encoders, and offline assets in `assets/mannequins/`.
- **Canonical Skeleton:** `vref22` (22 core SOMA joints); strict Gate A/B reference mannequin is `kimodo-soma77.glb` (packed from `assets/mannequins/kimodo_soma77/skin_standard.npz`).
- **Execution Order:** `blend/warping/hitstop -> dynamic props -> auto-QA -> manual_pose_overrides -> read-only QA re-check`. Manual edits are NEVER silently overwritten by auto-QA.
- **Clean-Room Rule:** All code written fresh; do not copy `CozyClay` (`AGPL-3.0`) or `Forma` (`GPL-3.0`) source code.
- **`VRF1` Alignment:** 32-byte little-endian header; all typed array segments (`actor_ids u32`, `prop_ids u32`, `Float32Array` payload blocks) strictly 4-byte aligned.

## Review Focus

1. **Invalid/degenerate frame ranges & non-unit quaternions** (`end <= start`, negative/out-of-bounds frames, zero-norm quaternion) in LLM output or patch commands must fail Pydantic validation deterministically without NaN or crashes — pinned in **Task 2 (`test_invalid_ranges_and_quaternions`)**.
2. **Severe underspecified prompts** (e.g. `"两个人打架"`) and proxies lacking native `json_schema` (returning markdown-fenced JSON or malformed first draft) must cleanly fall back, run at most 1 repair call, and apply deterministic seeded defaults logged in `defaults_applied` — pinned in **Task 3 (`test_underspecified_prompt_and_fenced_fallback`, `test_max_one_repair_call`)**.
3. **FTS5 syntax-breaking user queries** (quotes `"`, hyphens `-`, colons `:`, slashes `/`, empty strings, CJK/English mixed queries) must be safely sanitized so SQLite FTS5 never raises `OperationalError` — pinned in **Task 5 (`test_fts5_special_chars_sanitized`)**.
4. **Extreme `paired` beat anchor gap (`> 0.80 m` or `> 45°`) & standing-on-crate vertical vs side collision** must never teleport fighters, produce NaNs, or push a standing fighter horizontally off a crate top — pinned in **Task 7 (`test_paired_gap_warns_without_teleport`, `test_standing_on_crate_not_pushed_off`)**.
5. **Upload path traversal, concurrent `rev` conflict & lock survival across Undo/Redo** (`POST /api/exports/{job_id}/upload` with `../evil.mp4`, stale `base_rev`, locked beat/pose during LLM patch) must be strictly rejected/preserved — pinned in **Task 8 (`test_locks_survive_patch_and_undo`)** and **Task 9 (`test_upload_rejects_path_traversal`, `test_settings_redacts_tokens`)**.

---

## File Structure Map & Swarm Wave Ownership

| Wave | Worker | Tasks | Owned Paths (Disjoint) |
| :---: | :--- | :--- | :--- |
| Prep | Coordinator | Setup | `.gitignore`, `config.example.yaml`, `backend/pyproject.toml`, `frontend/package.json`, `frontend/vite.config.ts`, `frontend/tsconfig.json`, `frontend/index.html` |
| 1 | `worker-foundation` | Task 1, Task 2 | `assets/rig_profiles/*.json`, `scripts/pack_soma77_glb.py`, `assets/mannequins/kimodo-soma77.glb`, `backend/src/videoref3d/__init__.py`, `backend/src/videoref3d/schema/*`, `backend/tests/test_pack_mannequin.py`, `backend/tests/test_schema.py` |
| 1 | `worker-fe-base` | Task 10 | `frontend/src/types/*`, `frontend/src/net/*`, `frontend/src/store/*`, `frontend/src/index.css` |
| 2 | `worker-llm` | Task 3 | `backend/src/videoref3d/llm/*`, `backend/tests/test_llm.py` |
| 2 | `worker-motions` | Task 4, Task 5 | `backend/src/videoref3d/motions/*`, `backend/tests/test_motions_core.py`, `backend/tests/test_retriever.py` |
| 2 | `worker-viewport` | Task 11 | `frontend/src/viewport/*` |
| 3 | `worker-ingest` | Task 6 | `backend/src/videoref3d/ingest/*`, `scripts/extract_fbx_blender.py`, `backend/tests/test_ingest.py` |
| 3 | `worker-engine` | Task 7, Task 8 | `backend/src/videoref3d/engine/*`, `backend/tests/test_engine_motion.py`, `backend/tests/test_camera_session.py` |
| 3 | `worker-ui` | Task 12 | `frontend/src/ui/*`, `frontend/src/export/*`, `frontend/src/App.tsx`, `frontend/src/main.tsx` |
| 4 | `worker-server` | Task 9 | `backend/src/videoref3d/protocol/*`, `backend/src/videoref3d/api/*`, `backend/src/videoref3d/mcp/*`, `backend/src/videoref3d/cli.py`, `backend/tests/test_api_mcp.py`, `backend/tests/test_e2e_mock.py`, `frontend/src/net/__tests__/vrf1_fixture.bin` |
| 4 | `worker-qa` | Verify | Read-only audit: `pytest`, `ruff`, `vitest`, `pnpm build`, git secret check, Gate A/B/C mock verification |

---

### Task 1: Mannequin Packer (`kimodo-soma77.glb`) & Rig Profiles

**Files:**
- Create: `scripts/pack_soma77_glb.py`
- Create: `assets/mannequins/kimodo-soma77.glb` (generated by running the packer)
- Create: `assets/rig_profiles/soma77.json`
- Create: `assets/rig_profiles/soma22.json`
- Create: `assets/rig_profiles/mixamo.json`
- Create: `assets/rig_profiles/ue5.json`
- Create: `assets/rig_profiles/biped.json`
- Create: `assets/rig_profiles/smplx.json`
- Create: `assets/rig_profiles/unity_humanoid.json`
- Test: `backend/tests/test_pack_mannequin.py`

**Interfaces:**
- Consumes: `assets/mannequins/kimodo_soma77/skin_standard.npz` (`bind_vertices (18056,3)`, `faces (36108,3)`, `bind_rig_transform (77,4,4)`, `rig_joint_names (77,)`, `lbs_indices (18056,8)`, `lbs_weights (18056,8)`, `rig_joint_connections (76,2)`).
- Produces:
  - `pack_soma77_to_glb(npz_path: Path, out_glb_path: Path) -> dict` returning `{"vertices": 18056, "triangles": 36108, "joints": 77, "height_m": float}`.
  - Rig profile JSON schema: `{"name": str, "detect_patterns": list[str], "strip_suffix_regex": str | None, "source_up_axis": "Y"|"Z", "default_scale": float, "joint_map": dict[str, list[str]], "spine_split": dict[str, dict[str, float]], "twist_bones": dict[str, tuple[str, float]], "is_rigid_flat": bool}`.

- [ ] **Step 1: Write failing test `backend/tests/test_pack_mannequin.py`**
  - `test_pack_soma77_glb_valid`: runs `pack_soma77_to_glb` into `tmp_path / "kimodo-soma77.glb"`, checks `glTF` v2 header magic, 18,056 positions, 36,108 triangle indices, 77 skin joints matching `rig_joint_names`, inverse bind matrices `(77,16)` finite, vertex normals present & unit-length, `JOINTS_0`/`WEIGHTS_0` top-4 renormalized weights summing to `1.0 ± 1e-4`, height `1.7605 ± 0.01`.
  - `test_all_rig_profiles_cover_vref22`: loads all 7 `assets/rig_profiles/*.json`, verifies required schema keys and that each `joint_map` covers all 22 core joints (`Hips`, `Spine1`, `Spine2`, `Chest`, `Neck1`, `Head`, `Left/RightShoulder`, `Arm`, `ForeArm`, `Hand`, `Left/RightLeg`, `Shin`, `Foot`, `ToeBase`).
- [ ] **Step 2: Run test to verify failure** — `pytest backend/tests/test_pack_mannequin.py -v` (FAIL: module/files missing).
- [ ] **Step 3: Implement `scripts/pack_soma77_glb.py` and the 7 `assets/rig_profiles/*.json` files**
  - Compute smooth area-weighted vertex normals (`float32`), compute `inverseBindMatrices = np.linalg.inv(bind_rig_transform)` transposed to glTF column-major `float32`, derive local node `translation`/`rotation`/`scale` from `parent_inv @ child` bind transforms using `rig_joint_connections`, select top-4 `lbs_weights` per vertex renormalized to sum `1.0` (`UNSIGNED_BYTE` `JOINTS_0` + `FLOAT` `WEIGHTS_0`), pack valid 4-byte-padded JSON + BIN glTF 2.0 `.glb`.
  - Include `ue5.json` regex `strip_suffix_regex: "_\\d+$"`, 5-spine split across `spine_01..05`, and forearm/upperarm 0.5 twist ratios; `mixamo.json` `default_scale: 0.01`; `soma22.json` `is_rigid_flat: true`.
  - Generate `assets/mannequins/kimodo-soma77.glb` with the script.
- [ ] **Step 4: Verify pass** — `pytest backend/tests/test_pack_mannequin.py -v` (PASS).
- [ ] **Step 5: Commit** — `feat: add SOMA-77 GLB packer and 7 canonical rig profiles`.

---

### Task 2: Canonical Schemas, Constants & Lock Semantics

**Files:**
- Create: `backend/src/videoref3d/__init__.py`
- Create: `backend/src/videoref3d/schema/__init__.py`
- Create: `backend/src/videoref3d/schema/constants.py`
- Create: `backend/src/videoref3d/schema/models.py`
- Create: `backend/src/videoref3d/schema/locks.py`
- Test: `backend/tests/test_schema.py`

**Interfaces:**
- Produces:
  - Constants: `FPS = 24`, `DEFAULT_DURATION_FRAMES = 240`, `VREF22_JOINTS: tuple[str, ...]`, `VREF22_INDEX: dict[str, int]`, `VREF22_PARENTS: tuple[int, ...]`, `VREF22_REST_OFFSETS: tuple[tuple[float, float, float], ...]` (meters, matching SOMA-77 canonical T-pose), `VREF22_HIP_HEIGHT_M: float`, `ACTION_CATEGORIES: tuple[str, ...]` (16 items), `CAMERA_PRESETS: tuple[str, ...]` (32 items), `ERGONOMIC_PROPS: dict[str, tuple[float, float, float]]`, `ACTOR_DEFAULT_COLORS: tuple[str, ...]`.
  - Models (`models.py`): `Vec3`, `QuatXYZW`, `FrameRange` (`start: int >= 0`, `end: int > start`), `PropEvent` (`attach_socket` | `impulse` | `keyframe`), `PropSpec`, `ActorSpec`, `ContactSpec`, `BeatResolution`, `ClipCandidate`, `BeatSpec`, `ManualPoseOverride`, `CameraRules`, `BezierKeyframe`, `CameraCurve`, `ShotSpec`, `LockEntry`, `QAIssue`, `DefaultApplied`, `ShotDSL`, `ProjectState`, `PatchOp`, `Command`, `DirtySet`.
  - Locks (`locks.py`): `is_path_locked(path: str, locks: list[LockEntry]) -> bool`, `filter_locked_ops(ops: list[PatchOp], locks: list[LockEntry]) -> tuple[list[PatchOp], list[str]]`.

- [ ] **Step 1: Write failing test `backend/tests/test_schema.py`**
  - `test_constants_sizes`: `len(VREF22_JOINTS) == 22`, `len(VREF22_PARENTS) == 22`, `len(ACTION_CATEGORIES) == 16`, `len(CAMERA_PRESETS) == 32`.
  - `test_invalid_ranges_and_quaternions` *(Review Focus #1)*: rejects `FrameRange(start=50, end=50)`, `FrameRange(start=60, end=40)`, `FrameRange(start=-1, end=10)`, `BeatSpec` with `end > project.duration_frames`, zero-norm quaternion `(0,0,0,0)`, and normalizes slightly unnormalized valid quaternions `(0,0,0,1.001)` within tolerance while rejecting `norm < 1e-4`.
  - `test_project_state_roundtrip_and_dynamic_props`: round-trips `ProjectState` with `static` + `dynamic` props (`attach_socket`, `impulse`, `keyframe`), `ManualPoseOverride` (FK quat + `root_delta_xyz`), `ShotSpec`, `CameraCurve`.
  - `test_lock_hierarchy_matching`: locking `beat.b1` blocks `beat.b1.clip` and `beat.b1.frames`; locking `beat.b1.clip` allows modifying `beat.b1.frames`; `filter_locked_ops` returns allowed ops and exact `skipped_locked` paths.
- [ ] **Step 2: Run test to verify failure** — `pytest backend/tests/test_schema.py -v`.
- [ ] **Step 3: Implement `constants.py`, `models.py`, `locks.py`, `__init__.py`**
  - Parse exact T-pose rest offsets from `somaskel77_standard_tpose.bvh` once to freeze `VREF22_REST_OFFSETS` constants in meters (matching `skin_standard.npz` ~`1.76 m` height).
- [ ] **Step 4: Verify pass** — `pytest backend/tests/test_schema.py -v`.
- [ ] **Step 5: Commit** — `feat: add canonical vref22 constants, Pydantic schemas, and lock matcher`.

---

### Task 3: `config.yaml` Loader & Model-Agnostic LLM Planner

**Files:**
- Create: `backend/src/videoref3d/llm/__init__.py`
- Create: `backend/src/videoref3d/llm/config.py`
- Create: `backend/src/videoref3d/llm/providers.py`
- Create: `backend/src/videoref3d/llm/prompts.py`
- Create: `backend/src/videoref3d/llm/planner.py`
- Test: `backend/tests/test_llm.py`

**Interfaces:**
- Consumes: `videoref3d.schema` (`ShotDSL`, `ProjectState`, `PatchOp`, `LockEntry`, `ACTION_CATEGORIES`, `CAMERA_PRESETS`, `ERGONOMIC_PROPS`).
- Produces:
  - `LLMModelConfig(model, base_url, auth_token: SecretStr, llm_type, max_output_tokens, thinking)`
  - `LLMRegistry.from_yaml(path: Path) -> LLMRegistry`, `.list_public() -> list[dict]` (NO token field!), `.get(model_name: str | None = None) -> LLMModelConfig` (prefers `deepseek-flash` if present, else first entry).
  - `LLMClient(config: LLMModelConfig, transport: httpx.AsyncBaseTransport | None = None)` with `async complete_json(system: str, user: str, json_schema: dict | None, thinking: Literal["none","max"] = "none") -> LLMResponse`.
  - `DirectorPlanner(registry: LLMRegistry, transport=None)` with `async plan_from_prompt(prompt: str, duration_frames: int = 240, seed: int = 42, model: str | None = None, thinking: Literal["none","max"] = "none") -> PlanResult(dsl: ShotDSL, repairs_used: int, fallback_used: bool, defaults_applied: list[DefaultApplied], usage: dict)` and `async patch_from_instruction(project: ProjectState, instruction: str, target_ids: list[str] | None = None, model: str | None = None, thinking: Literal["none","max"] = "none") -> PatchResult(ops: list[PatchOp], skipped_locked: list[str], repairs_used: int)`.

- [ ] **Step 1: Write failing test `backend/tests/test_llm.py`**
  - `test_config_yaml_expansion_and_secret_redaction`: loads synthetic YAML matching real root `config.yaml` format (single + comma-separated models, 3 `llm_type` values), checks `list_public()`, `repr(cfg)`, `str(cfg)`, and `json.dumps(registry.list_public())` contain ZERO occurrences of secret token string.
  - `test_three_wire_protocols_mock_transport`: uses `httpx.MockTransport` to verify exact URL paths, auth headers (`Authorization: Bearer` vs `x-api-key` + `anthropic-version`), and request bodies for `openai_completion` (`/v1/chat/completions`), `openai_response` (`/v1/responses`), and `anthropic_message` (`/v1/messages`), plus `thinking="none"` handling.
  - `test_underspecified_prompt_and_fenced_fallback` *(Review Focus #2)*: mocks HTTP 400 on strict `json_schema` triggering fallback to markdown-fenced JSON response for `"两个人打架"`, verifies valid `ShotDSL` with 2 fighters, defaults logged in `defaults_applied`.
  - `test_max_one_repair_call` *(Review Focus #2)*: mocks invalid JSON on attempt 1 + valid on attempt 2 (`repairs_used == 1`); mocks invalid on both attempt 1 and 2 → asserts **exactly 2 HTTP requests total**, `fallback_used == True`, returns deterministic fallback fight `ShotDSL`.
  - `test_patch_respects_locks`: verifies locked paths returned by mock LLM are filtered into `skipped_locked`.
- [ ] **Step 2: Run test to verify failure** — `pytest backend/tests/test_llm.py -v`.
- [ ] **Step 3: Implement `config.py`, `providers.py`, `prompts.py`, `planner.py`**.
  - Normalize `base_url` cleanly so both `https://api.deepseek.com/` and `https://sudocode.run` resolve without double slashes or duplicate `/v1`.
  - System prompt stays static (only schema summary + 16 categories + 32 camera presets + spatial relations — ZERO clip catalog).
- [ ] **Step 4: Verify pass** — `pytest backend/tests/test_llm.py -v`.
- [ ] **Step 5: Commit** — `feat: add config.yaml registry, 3-protocol LLM client, and bounded Shot DSL planner`.

---

### Task 4: Canonical Skeleton Math, `.vrefclip.npz` IO, Retargeting & Day-1 Starters

**Files:**
- Create: `backend/src/videoref3d/motions/__init__.py`
- Create: `backend/src/videoref3d/motions/quat.py`
- Create: `backend/src/videoref3d/motions/skeleton.py`
- Create: `backend/src/videoref3d/motions/clip_io.py`
- Create: `backend/src/videoref3d/motions/retarget.py`
- Create: `backend/src/videoref3d/motions/starters.py`
- Test: `backend/tests/test_motions_core.py`

**Interfaces:**
- Consumes: `videoref3d.schema.constants`, `assets/rig_profiles/*.json`, `assets/mannequins/Xbot.glb`.
- Produces:
  - `quat.py`: `q_identity`, `q_normalize`, `q_mul`, `q_conj`, `q_rotate`, `q_slerp`, `q_from_axis_angle`, `q_from_euler_xyz`, `q_from_matrix`, `q_to_matrix`, `q_swing_twist_roll` (all vectorized NumPy `(..., 4)` `xyzw`).
  - `skeleton.py`: `forward_kinematics(root_pos: np.ndarray, delta_rot_xyzw: np.ndarray, height_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]` (`world_pos (T,22,3)`, `world_rot (T,22,4)`), `compute_pose_feature(root_pos, delta_rot_xyzw, frame_idx) -> np.ndarray` (`(132,)` `float16`).
  - `clip_io.py`: `MotionClip` dataclass + `save_clip(clip, path, precision="fp16")` + `load_clip(path) -> MotionClip` + `ClipCache(max_items=256)`.
  - `retarget.py`: `RigProfile`, `load_rig_profiles(dir: Path)`, `detect_rig_profile(bone_names, profiles) -> RigProfile`, `retarget_raw_motion(raw: RawSkeletonMotion, profile: RigProfile, target_fps: int = 24) -> MotionClip`, `HAND_POSE_PRESETS` (`fist`, `open`, `relaxed`).
  - `starters.py`: `extract_xbot_starter_clips(xbot_glb: Path) -> list[MotionClip]`, `build_builtin_combat_primitives() -> tuple[list[MotionClip], list[dict]]` (12 clips + paired definitions).

- [ ] **Step 1: Write failing test `backend/tests/test_motions_core.py`**
  - `test_quat_xyzw_math_matches_scipy`: checks `q_mul`, `q_slerp`, `q_rotate`, `q_from_axis_angle` against `scipy.spatial.transform.Rotation` within `1e-5`.
  - `test_fk_tpose_ground_and_height`: identity delta rotations produce `Head` near `1.65–1.76 m` and `LeftFoot`/`RightFoot` near `0.0–0.12 m`; `height_scale=1.2` scales offsets cleanly.
  - `test_clip_io_fp16_roundtrip_and_lru`: writes `.vrefclip.npz`, reloads with unit quats preserved (`norm ≈ 1.0 ± 1e-3`), cache hit verified.
  - `test_detect_rig_profile_ue5_suffixes_and_mixamo`: strips `_78` numeric suffixes on UE5 bones; recognizes `mixamorig:*` and `Bip001*`.
  - `test_extract_xbot_7_clips_real_asset`: runs on real `assets/mannequins/Xbot.glb`, confirms 7 clips extracted (`idle`, `walk`, `run`, `sneak_pose`, `sad_pose`, `agree`, `headShake`), unit-normalized (`root_pos` heights ~`0.5–1.2 m`, NOT `90 m`!).
  - `test_builtin_12_primitives_and_pairs`: builds all 12 starter combat primitives + 5 paired combat records, asserts finite values, 24 FPS, valid `foot_contact` binary array.
- [ ] **Step 2: Run test to verify failure** — `pytest backend/tests/test_motions_core.py -v`.
- [ ] **Step 3: Implement `quat.py`, `skeleton.py`, `clip_io.py`, `retarget.py`, `starters.py`**.
- [ ] **Step 4: Verify pass** — `pytest backend/tests/test_motions_core.py -v`.
- [ ] **Step 5: Commit** — `feat: add vref22 FK/quaternion math, .vrefclip.npz IO, retargeting, and starter clips`.

---

### Task 5: SQLite FTS5 + NumPy Vector Hybrid Retriever & `missing_clips` Queue

**Files:**
- Create: `backend/src/videoref3d/motions/store.py`
- Create: `backend/src/videoref3d/motions/retriever.py`
- Test: `backend/tests/test_retriever.py`

**Interfaces:**
- Consumes: `videoref3d.motions.clip_io.MotionClip`, `videoref3d.schema.models.ClipCandidate`.
- Produces:
  - `ClipRecord`, `ClipPairRecord`, `MissingClipRecord`.
  - `MotionStore(db_path: Path, embeddings_path: Path | None = None)`: `upsert_clip()`, `upsert_pair()`, `get_clip()`, `get_pair()`, `search_fts()`, `record_ingest_run(sha256, action_name, armature_index, clip_id)`, `has_ingest_run(...) -> bool`, `record_ingest_error(...)`, `record_missing_clip(query, category, pair_mode, suggested_prompt, source_prompt)`, `list_missing_clips()`, `delete_missing_clip(id)`, `save_embeddings(ids, matrix_fp16)`, `load_embeddings()`.
  - `EmbeddingProvider` Protocol (`embed(texts: list[str]) -> np.ndarray`).
  - `HybridRetriever(store: MotionStore, embedder: EmbeddingProvider | None = None, min_score: float = 0.35)`: `search(query, category=None, paired=False, target_duration_frames=None, target_displacement_m=None, prev_exit_feat=None, limit=5) -> RetrievalResult(candidates: list[ClipCandidate], is_placeholder: bool, best_pair_id: str | None)`.

- [ ] **Step 1: Write failing test `backend/tests/test_retriever.py`**
  - `test_fts5_bilingual_and_pair_retrieval`: inserts starter + paired combat clips, queries `"flying kick block"` and `"飞踢 格挡"`, asserts paired clip ranks #1 when `paired=True`.
  - `test_fts5_special_chars_sanitized` *(Review Focus #3)*: queries `'"high-kick" (R): fast/spin* ^OR AND ""'` and `""` without raising `sqlite3.OperationalError`.
  - `test_missing_clip_logged_and_incremented`: low-score query logs `missing_clips` row with `count=1`; repeating increments `count=2` and still returns nearest fallback candidate with `is_placeholder=True`.
  - `test_5000_clip_local_index_under_20ms`: inserts 5,000 synthetic clips + `(5000, 384)` normalized `float16` embeddings + mock embedder returning precomputed vector, times 10 hybrid queries (local index only, excluding mock overhead), asserts median & p95 **`< 20 ms`** (Gate C!).
  - `test_ingest_dedup_key_multi_take`: `(sha, "Idle", 0)` and `(sha, "Kick", 0)` coexist independently without collision.
- [ ] **Step 2: Run test to verify failure** — `pytest backend/tests/test_retriever.py -v`.
- [ ] **Step 3: Implement `store.py` and `retriever.py`**.
  - Support CJK bigram tokenization fallback alongside SQLite FTS5 `unicode61` so Chinese queries match reliably without external ICU extensions.
  - Sanitize FTS5 query tokens by stripping operator punctuation and quoting literal tokens.
- [ ] **Step 4: Verify pass** — `pytest backend/tests/test_retriever.py -v`.
- [ ] **Step 5: Commit** — `feat: add SQLite FTS5 + NumPy vector hybrid retriever and missing_clips queue`.

---

### Task 6: Offline Large-Scale FBX / BVH / GLB / Kimodo / SMPL-X Ingestion Pipeline

**Files:**
- Create: `scripts/extract_fbx_blender.py`
- Create: `backend/src/videoref3d/ingest/__init__.py`
- Create: `backend/src/videoref3d/ingest/extractors.py`
- Create: `backend/src/videoref3d/ingest/features.py`
- Create: `backend/src/videoref3d/ingest/pairing.py`
- Create: `backend/src/videoref3d/ingest/captioner.py`
- Create: `backend/src/videoref3d/ingest/pipeline.py`
- Test: `backend/tests/test_ingest.py`

**Interfaces:**
- Consumes: `videoref3d.motions.retarget` (`RawSkeletonMotion`, `retarget_raw_motion`, `load_rig_profiles`, `detect_rig_profile`), `videoref3d.motions.store.MotionStore`, `videoref3d.motions.clip_io.save_clip`, `videoref3d.llm.planner` (optional batch captioner).
- Produces:
  - `map_vm_to_host_path(path: Path, vm_root: Path, host_root: Path) -> str`.
  - `BlenderExtractor(mode="blender"|"blender-ssh", ssh_host="dfbb@mac-host", vm_root=..., host_root=..., runner=None)`: `check_environment() -> dict`, `extract_batch(fbx_paths: list[Path], out_dir: Path) -> list[RawSkeletonMotion]`.
  - `NativeBvhExtractor`, `NativeGltfExtractor`, `KimodoNpzExtractor`, `SmplxNpzExtractor`, `Fbx2GltfExtractor`.
  - `extract_kinematic_features(clip: MotionClip) -> dict` (`motion_type`, `displacement_xz`, `delta_yaw_deg`, `is_loopable`, `has_airtime`, `strike_candidates`, `quality_flags`).
  - `detect_pairs(records: list[ClipRecord], clips_by_id: dict, pairs_yaml: Path | None = None) -> list[ClipPairRecord]`.
  - `rule_caption_clip(filename: str, rel_dir: str, features: dict) -> dict` & `async batch_llm_caption(...)`.
  - `ingest_directory(source_dir: Path, lib_dir: Path, extractor: str = "native", ...) -> IngestSummary`.

- [ ] **Step 1: Write failing test `backend/tests/test_ingest.py`**
  - `test_path_mapping_vm_to_mac_host`: maps `/Sites/tmp/VideoRef3D/motion_lib/raw_fbx/a.fbx` → `/Users/dfbb/Sites/tmp/VideoRef3D/motion_lib/raw_fbx/a.fbx`; rejects paths outside `vm_root` with clear `ValueError`.
  - `test_mock_blender_ssh_multi_take_and_dual_armature`: injects mock subprocess runner verifying exact `ssh dfbb@mac-host blender --background --python ...` command, emits 2 takes + 1 dual-armature combat FBX JSON → ingests 4 clips, auto-creates 1 `clip_pairs` record, skips all 4 on 2nd incremental run.
  - `test_corrupted_file_isolated_to_ingest_errors`: bad file records error without aborting sibling valid files.
  - `test_native_bvh_parses_real_somaskel77`: parses real `assets/mannequins/kimodo_soma77/somaskel77_standard_tpose.bvh` cleanly into 77/78 bones → `vref22`.
  - `test_kimodo_npz_and_smplx_npz_extractors`: ingests synthetic 30 FPS Kimodo `.npz` and SMPL-X `.npz` resampled to 24 FPS.
  - `test_features_and_filename_pairing`: detects `root_motion` vs `in_place`, finds synthetic wrist velocity spike as `strike_candidates`, pairs `Karate_Kick_atk.fbx` with `Karate_Kick_def.fbx`, parses `ATK_Karate_HighKick_R_RM_v2.fbx` into structured bilingual tags.
  - `test_blender_script_syntax_valid`: compiles `scripts/extract_fbx_blender.py` via `py_compile` and asserts presence of both `channelbags` (Blender 4.4+/5.x) and legacy `fcurves` branches.
- [ ] **Step 2: Run test to verify failure** — `pytest backend/tests/test_ingest.py -v`.
- [ ] **Step 3: Implement `scripts/extract_fbx_blender.py` and `backend/src/videoref3d/ingest/*`**.
- [ ] **Step 4: Verify pass** — `pytest backend/tests/test_ingest.py -v`.
- [ ] **Step 5: Commit** — `feat: add offline FBX/BVH/GLB/Kimodo/SMPL-X ingestion pipeline with multi-take and pairing`.

---

### Task 7: Layout Solver, Motion Compiler, Dynamic Props & Deterministic QA

**Files:**
- Create: `backend/src/videoref3d/engine/__init__.py`
- Create: `backend/src/videoref3d/engine/layout.py`
- Create: `backend/src/videoref3d/engine/props.py`
- Create: `backend/src/videoref3d/engine/compiler.py`
- Create: `backend/src/videoref3d/engine/qa.py`
- Create: `backend/src/videoref3d/engine/overrides.py`
- Test: `backend/tests/test_engine_motion.py`

**Interfaces:**
- Consumes: `videoref3d.schema`, `videoref3d.motions.quat`, `videoref3d.motions.skeleton`, `videoref3d.motions.clip_io`, `videoref3d.motions.retriever`.
- Produces:
  - `resolve_stage_layout(project: ProjectState) -> tuple[ProjectState, list[DefaultApplied]]`.
  - `solve_dynamic_props(props: list[PropSpec], actor_world_pos: dict[str, np.ndarray], actor_world_rot: dict[str, np.ndarray], num_frames: int) -> np.ndarray` (`(P, T, 7)` `[px,py,pz, qx,qy,qz,qw]`).
  - `compile_actor_tracks(project: ProjectState, clips: dict[str, MotionClip], pairs: dict[str, ClipPairRecord], actor_ids: list[str] | None = None) -> CompiledActors(root_pos, delta_rot, foot_contact, hit_impulses, issues)`.
  - `run_kinematic_qa(project: ProjectState, compiled: CompiledActors, prop_poses: np.ndarray, mutate: bool = True) -> list[QAIssue]` (handles floor & top-surface Two-Bone leg IK foot-locking, strike contact alignment, 3D capsule-capsule & capsule-OBB collision distinguishing top vs side, CoM airtime check).
  - `apply_manual_pose_overrides(compiled: CompiledActors, overrides: list[ManualPoseOverride], num_frames: int) -> None`.
  - `build_hitstop_time_map(beat_len: int, hit_offset: int, hitstop_frames: int) -> np.ndarray` (`(beat_len,)` monotonic float source-frame indices).

- [ ] **Step 1: Write failing test `backend/tests/test_engine_motion.py`**
  - `test_layout_ergonomic_defaults_and_aabb_clearance`: resolves `"behind crate_1"` & `"facing B"` with `>= 0.40 m` clearance and no AABB overlap; skips locked props/spawns.
  - `test_hitstop_keeps_exact_beat_duration_240`: `build_hitstop_time_map(60, 20, 3)` has length `60`, starts at `0`, ends at `59`, monotonic non-decreasing, holds within `0.15` frames across `[20..22]`; total compiled scene frames == `240`.
  - `test_in_place_clip_synthesizes_waypoint_displacement`: `in_place` clip moved along `waypoints_2d` reaches target within `0.05 m`.
  - `test_proportional_root_scaling_prevents_skate`: scaling actor from `1.76 m` to `2.112 m` (`1.2×`) scales root displacement by `1.2×`.
  - `test_paired_local_warping_within_threshold`: gap `0.45 m` & `20°` smoothly warped in tail `<= 24` frames with foot-lock `< 0.02 m`.
  - `test_paired_gap_warns_without_teleport` *(Review Focus #4)*: gap `2.5 m` emits `PAIR_ANCHOR_GAP` warning, zero NaNs, no sudden single-frame teleport outside 6-frame blend.
  - `test_dynamic_prop_attach_impulse_and_keyframe`: verifies `attach_socket` tracks hand joint, `impulse` launches crate along gravity arc & settles at `y == size.y/2` with zero floor penetration, `keyframe` interpolates smoothly.
  - `test_standing_on_crate_not_pushed_off` *(Review Focus #4)*: actor placed on top of `[1.2, 1.0, 1.2]` crate (`foot y = 0.96 m`) is lifted vertically to `y = 1.0 m`, NOT pushed horizontally off XZ footprint; actor colliding with crate side IS pushed out horizontally (`penetration < 0.03 m`).
  - `test_manual_pose_override_applied_after_auto_qa`: sets a deliberate manual arm/hip pose override at frame 100 that triggers warning; verifies final compiled quaternion at frame 100 matches manual override exactly (`dot > 0.9999`), NOT overwritten by auto-QA, while read-only re-check still emits diagnostic!
- [ ] **Step 2: Run test to verify failure** — `pytest backend/tests/test_engine_motion.py -v`.
- [ ] **Step 3: Implement `layout.py`, `props.py`, `compiler.py`, `qa.py`, `overrides.py`**.
- [ ] **Step 4: Verify pass** — `pytest backend/tests/test_engine_motion.py -v`.
- [ ] **Step 5: Commit** — `feat: add layout solver, motion compiler with hitstop/warping, dynamic props, and post-QA overrides`.

---

### Task 8: Constrained Camera Solver, Transaction Session & Dirty-Track Cache

**Files:**
- Create: `backend/src/videoref3d/engine/camera.py`
- Create: `backend/src/videoref3d/engine/exporters.py` (`camera.json`, `pose_2d.json`, `cuts.otio`)
- Create: `backend/src/videoref3d/engine/session.py`
- Test: `backend/tests/test_camera_session.py`

**Interfaces:**
- Consumes: `videoref3d.schema`, `videoref3d.engine.{layout,props,compiler,qa,overrides}`, `videoref3d.motions.{skeleton,store,retriever,clip_io}`.
- Produces:
  - `solve_camera_tracks(project: ProjectState, actor_world_pos: dict[str, np.ndarray], prop_poses: np.ndarray, hit_impulses: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[QAIssue]]` (`camera (T,10)` `[px,py,pz, tx,ty,tz, fov_deg, roll_deg, shake_x, shake_y]`, `shot_idx (T,) u16`).
  - `compute_camera_matrices(cam_row: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]` (`K (3,3)`, `w2c (4,4)`).
  - `project_points_2d(points_3d: np.ndarray, K: np.ndarray, w2c: np.ndarray) -> np.ndarray` (`(N, 3)` `[u, v, z_cam]`).
  - `build_camera_json(...) -> dict`, `build_pose_2d_json(...) -> dict`, `build_cuts_otio(project: ProjectState) -> dict`.
  - `RevConflictError(Exception)`.
  - `ProjectSession(project: ProjectState, store: MotionStore, cache: ClipCache)`: `.apply_command(cmd: Command) -> ApplyResult(rev, dirty, skipped_locked, qa_issues, diff_summary)`, `.undo()`, `.redo()`, `.get_compiled_frame_bundle(dirty: DirtySet | None = None) -> CompiledBundle`, `.compile_counts: dict[str, int]` (tracks `motion_runs` vs `camera_runs`).

- [ ] **Step 1: Write failing test `backend/tests/test_camera_session.py`**
  - `test_all_32_camera_presets_finite_and_seeded`: evaluates all 32 presets on 2-actor 240-frame scene, checks finite matrices and byte-identical output for same `seed`.
  - `test_bezier_camera_curve_interpolation`: verifies start/end endpoints and tangent curve bending.
  - `test_180_axis_clamped_and_occlusion_dodged`: places camera across line-of-action → clamped to allowed side; places tall cuboid between camera & `hit_frame` impact → raycast detects occlusion and auto-elevates/rotates (`0%` occlusion at `hit_frame`).
  - `test_projection_roundtrip_under_half_pixel`: Gate A check — projects 3D joints through `build_camera_json` `K` & `w2c` (OpenCV screen pixel origin top-left), compares against `build_pose_2d_json`, error `< 1e-4 px` (`< 0.5 px`).
  - `test_camera_edit_skips_motion_recompute`: modifying shot preset increments `camera_runs` by 1 and `motion_runs` by **0**; modifying a beat recomputes only affected actor + paired partner.
  - `test_rev_conflict_and_undo_redo_coalesce`: stale `base_rev` raises `RevConflictError`; two drag ops sharing `coalesce_key` collapse into 1 Undo step.
  - `test_locks_survive_patch_and_undo` *(Review Focus #5)*: locked `beat.b1` and `pose.A.RightHand@50` survive patch attempts, report `skipped_locked`, and stay deterministic across Undo/Redo.
  - `test_cuts_otio_valid_schema`: `OTIO_SCHEMA == "Timeline.1"`, rate `24.0`, clip durations sum to `240`.
- [ ] **Step 2: Run test to verify failure** — `pytest backend/tests/test_camera_session.py -v`.
- [ ] **Step 3: Implement `camera.py`, `exporters.py`, `session.py`**.
- [ ] **Step 4: Verify pass** — `pytest backend/tests/test_camera_session.py -v`.
- [ ] **Step 5: Commit** — `feat: add 32-preset constrained camera solver, OTIO/projection exporters, and ProjectSession`.

---

### Task 9: `VRF1` Binary Protocol, FastAPI REST/WS Server, 6-Tool MCP Server & CLI

**Files:**
- Create: `backend/src/videoref3d/protocol/__init__.py`
- Create: `backend/src/videoref3d/protocol/vrf1.py`
- Create: `backend/src/videoref3d/api/__init__.py`
- Create: `backend/src/videoref3d/api/app.py`
- Create: `backend/src/videoref3d/mcp/__init__.py`
- Create: `backend/src/videoref3d/mcp/server.py`
- Create: `backend/src/videoref3d/cli.py`
- Create: `frontend/src/net/__tests__/vrf1_fixture.bin` (generated golden cross-language binary fixture)
- Test: `backend/tests/test_api_mcp.py`
- Test: `backend/tests/test_e2e_mock.py`

**Interfaces:**
- Consumes: all prior backend packages (`schema`, `llm`, `motions`, `ingest`, `engine`).
- Produces:
  - `vrf1.py`: `encode_vrf1(bundle: CompiledBundle, rev: int, start_frame: int = 0, include_world_pos: bool = True, include_camera: bool = True, include_props: bool = True, include_fingers: bool = False) -> bytes`, `decode_vrf1(data: bytes) -> dict`. Header format `"<4sHHIIIHHHH I"` (32 bytes exact!). `actor_ids` & `prop_ids` packed as `u32` (4-byte aligned!).
  - `create_app(workspace_root: Path, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI`:
    - `GET/POST /api/projects`, `GET/PUT/DELETE /api/projects/{id}`
    - `GET /api/assets/mannequins/{file_path:path}`, `GET /api/assets/rig-profiles`
    - `GET /api/motions/search`, `GET /api/motions/missing`, `DELETE /api/motions/missing/{id}`
    - `POST /api/projects/{id}/llm/plan`, `POST /api/projects/{id}/llm/patch`
    - `POST /api/projects/{id}/command`, `POST /api/projects/{id}/undo`, `POST /api/projects/{id}/redo`
    - `GET /api/projects/{id}/export-meta` (`camera.json`, `pose_2d.json`, `cuts.otio`)
    - `POST /api/exports/{job_id}/upload` (safe filename validation, streams to `exports/{job_id}/`)
    - `GET/PUT /api/settings` (redacted models list from `config.yaml`, NO tokens!)
    - `WS /ws/session/{project_id}`
  - `mcp/server.py`: JSON-RPC 2.0 stdio loop exposing **exactly 6 tools**: `get_state`, `apply_patch`, `search_clips`, `validate`, `set_lock`, `trigger_export` (thin HTTP proxy to `--server`, plus `--offline <project.vref.json>`).
  - `cli.py`: entry point `videoref3d = videoref3d.cli:main` with subcommands `serve`, `ingest`, `caption`, `mcp`, `pack-mannequin`, `init-starters`.

- [ ] **Step 1: Write failing tests `backend/tests/test_api_mcp.py` & `backend/tests/test_e2e_mock.py`**
  - `test_vrf1_header_32_bytes_and_odd_counts_aligned`: encodes `N=1, P=3, T=12` and `N=2, P=3, T=240`, checks `len(header) == 32`, every float array offset `% 4 == 0`, exact decode round-trip, full 240-frame payload `≈ 324 KiB`.
  - `test_settings_redacts_tokens` *(Review Focus #5)*: loads temp `config.yaml` with sentinel token `"sk-SUPER-SECRET-999"`, asserts token absent in `GET /api/settings` and `PUT /api/settings`.
  - `test_upload_rejects_path_traversal` *(Review Focus #5)*: rejects `../escape.mp4`, `/etc/passwd`, invalid `job_id` with HTTP 400; accepts valid `color_clay.mp4` upload and writes exact bytes under `exports/`.
  - `test_ws_command_broadcast_and_binary_vrf1`: connects 2 WS clients, sends `apply_patch` from client 1, asserts both receive JSON `state_sync` + binary `VRF1` magic bytes; stale `base_rev` yields `rev_conflict`.
  - `test_mcp_6_tools_proxy_and_offline`: verifies `tools/list` returns exactly the 6 named tools; exercises all 6 in both proxy mode (against TestClient/ASGI transport) and `--offline` mode; verifies `trigger_export` with no connected browser returns clear `no_browser_connected` status + URL.
  - `test_e2e_hero_slice_mock_10s_fight`: feeds Chinese 2-fighter + 2-crate + 10s multi-camera prompt through mocked `deepseek-flash` LLM → compiles 240 frames with paired strike + dynamic kicked crate + hitstop + 4 shots → verifies Gate A (projection `< 0.5 px`, exact 240 frames, deterministic `VRF1` sha256 hash) & Gate B (penetration `< 0.03 m`, foot skate `< 0.02 m`, 0 axis violations, 100% hit-frame visibility).
- [ ] **Step 2: Run tests to verify failure** — `pytest backend/tests/test_api_mcp.py backend/tests/test_e2e_mock.py -v`.
- [ ] **Step 3: Implement `vrf1.py`, `app.py`, `mcp/server.py`, `cli.py` and generate `frontend/src/net/__tests__/vrf1_fixture.bin`**.
- [ ] **Step 4: Verify pass** — `pytest backend/tests/test_api_mcp.py backend/tests/test_e2e_mock.py -v`.
- [ ] **Step 5: Commit** — `feat: add VRF1 binary protocol, FastAPI REST/WS server, 6-tool MCP server, and CLI`.

---

### Task 10: Frontend Core — TypeScript Contracts, `VRF1` Decoder, WS Client & Store

**Files:**
- Create: `frontend/src/types/project.ts`
- Create: `frontend/src/net/vrf1.ts`
- Create: `frontend/src/net/apiClient.ts`
- Create: `frontend/src/net/wsClient.ts`
- Create: `frontend/src/store/studioStore.ts`
- Create: `frontend/src/index.css`
- Test: `frontend/src/net/__tests__/vrf1.test.ts`

**Interfaces:**
- Produces:
  - TS interfaces matching Pydantic `ProjectState`, `ShotSpec`, `BeatSpec`, `PropSpec`, `PropEvent`, `ActorSpec`, `ManualPoseOverride`, `QAIssue`, `LockEntry`, `ClipCandidate`, `RigProfile`, `PublicLLMModel`, `ExportPassName`.
  - `decodeVrf1(buffer: ArrayBuffer): Vrf1Packet` + `FrameBuffer` class supporting `.mergePacket(pkt: Vrf1Packet)` for partial dirty-range updates without reallocating untouched frames.
  - `StudioWsClient` (`connect`, `sendCommand(op, payload, coalesceKey?)`, `disconnect`, throttled drag dispatch, `onExportRequest` callback).
  - `useStudioStore` Zustand hook (project, `mode: 'stage'|'move'|'shoot'|'export'`, selection, `frame`, `playing`, `loop`, `qaIssues`, `models`, `selectedModel`, `thinking`, display options, `frameBuffer`, `frameVersion`).

- [ ] **Step 1: Write failing test `frontend/src/net/__tests__/vrf1.test.ts`**
  - `decodes 32-byte header and odd actor/prop counts without alignment errors` (`N=1, P=3, T=4` constructed in `ArrayBuffer` matching `"<4sHHIIIHHHHI"` + `Uint32Array` IDs).
  - `merges partial dirty-track packet into existing 240-frame buffer without mutating untouched actors or frames`.
  - `rejects wrong magic header or truncated payload with clear Error`.
  - *(Cross-language check wired in Wave 4: if `vrf1_fixture.bin` exists, decodes exact Python-generated bytes and verifies `magic`, `rev`, `numFrames === 240`, finite quats.)*
- [ ] **Step 2: Run test to verify failure** — `pnpm --dir frontend test`.
- [ ] **Step 3: Implement `project.ts`, `vrf1.ts`, `apiClient.ts`, `wsClient.ts`, `studioStore.ts`, `index.css`**.
- [ ] **Step 4: Verify pass** — `pnpm --dir frontend test`.
- [ ] **Step 5: Commit** — `feat(frontend): add TypeScript contracts, aligned VRF1 binary decoder, WS client, and Zustand store`.

---

### Task 11: Three.js Imperative Viewport, Shaders, Multi-Mannequin Loader & Gizmos

**Files:**
- Create: `frontend/src/viewport/shaders.ts`
- Create: `frontend/src/viewport/mannequinMath.ts`
- Create: `frontend/src/viewport/mannequinRig.ts`
- Create: `frontend/src/viewport/sceneController.ts`
- Test: `frontend/src/viewport/__tests__/mannequinRig.test.ts`

**Interfaces:**
- Consumes: `frontend/src/types/project.ts`, `frontend/src/net/vrf1.ts`.
- Produces:
  - `RenderPassMode = 'color_clay' | 'true_grey' | 'depth' | 'normal' | 'id_mask'`.
  - `createClayMaterial(colorHex, options)`, `createDepthMaterial(near, far)`, `createNormalMaterial()`, `createIdMaskMaterial(idHex)`, `encodeEntityIdColor(index: number): string`.
  - `mannequinMath.ts` (pure TS, DOM/WebGL-free): `stripBoneSuffix(name, regex)`, `distributeSpineDelta(spine1, spine2, chest, weights)`, `splitTwistRoll(q, axis, ratio)`, `applyDeltaConjugation(restLocal, deltaCanon, basis)`, `normalizeRootScale(pos, defaultScale)`.
  - `MannequinInstance` supporting all 4 downloaded rigs (`kimodo-soma77.glb`, `Xbot.glb` w/ `scale=0.01`, `ue5-manny.glb` w/ 5-spine + twist bones, `soma-robot.glb` flat rigid nodes driven by `worldJointPos`) + procedural high-contrast **`+Z` head orientation visor strip** + optional `±6%` L/R limb luminance delta.
  - `SceneController(canvas: HTMLCanvasElement, callbacks)`: imperative single-loop Three.js renderer with ground grid, dynamic cuboid props (`solid | wireframe | ghost`), `spike-tape` floor marks & motion path ribbons, 180° Line-of-Action overlay, occlusion ray indicator, PiP active-camera preview, `TransformControls` (prop move/rot/scale, actor spawn, `Hips` translation, FK joint rotation ring), joint raycast picking, and `renderFrameForExport(frame, passMode, width, height)`!

- [ ] **Step 1: Write failing test `frontend/src/viewport/__tests__/mannequinRig.test.ts`**
  - `strips UE5 Sketchfab numeric suffixes (pelvis_78 -> pelvis, spine_01_61 -> spine_01)`.
  - `distributes canonical 3-spine delta across UE5 5-spine joints preserving total composed rotation within 1e-4`.
  - `splits forearm roll 50% into twist bone without altering swing axis`.
  - `encodes distinct unlit ID mask RGB colors per entity index with zero collisions up to 64 entities`.
  - `normalizes Xbot cm scale (0.01) accurately`.
- [ ] **Step 2: Run test to verify failure** — `pnpm --dir frontend test`.
- [ ] **Step 3: Implement `shaders.ts`, `mannequinMath.ts`, `mannequinRig.ts`, `sceneController.ts`**.
- [ ] **Step 4: Verify pass** — `pnpm --dir frontend test`.
- [ ] **Step 5: Commit** — `feat(frontend): add imperative Three.js viewport, multi-pass shaders, 4-rig adapter, and Gizmos`.

---

### Task 12: Four-Stage CozyClay UI, Timeline, Bezier Editor & Multi-Pass WebCodecs Exporter

**Files:**
- Create: `frontend/src/export/projection.ts`
- Create: `frontend/src/export/exporter.ts`
- Create: `frontend/src/ui/TopBar.tsx`
- Create: `frontend/src/ui/LeftDrawer.tsx`
- Create: `frontend/src/ui/Inspector.tsx`
- Create: `frontend/src/ui/Timeline.tsx`
- Create: `frontend/src/ui/BezierEditor.tsx`
- Create: `frontend/src/ui/MotionLibraryModal.tsx`
- Create: `frontend/src/ui/ExportPanel.tsx`
- Create: `frontend/src/App.tsx`
- Create: `frontend/src/main.tsx`
- Test: `frontend/src/export/__tests__/exporter.test.ts`

**Interfaces:**
- Consumes: `studioStore`, `apiClient`, `wsClient`, `sceneController`, `vrf1`.
- Produces:
  - Full CozyClay-style 4-stage workspace (`Stage | Move | Shoot | Export`), dark studio layout matching spec §11.1 ASCII sketch, interactive 24 FPS integer-frame multi-track timeline (`Actors`, `Props`, `Pose Keys`, `Camera Shots`, `QA Markers`), collapsible SVG Cubic Bezier curve editor, FBX library search modal & Top-5 candidate quick-swapper, `missing_clips` backlog viewer, lock toggles on every lockable path.
  - `runMultiPassExport(options: ExportOptions, renderer: ExportFrameSource, encoderFactory?: VideoEncoderFactory, uploader?: ExportUploader) -> Promise<ExportResult>` supporting: `color_clay.mp4` (default ON), `true_grey.mp4`, `depth.mp4` + `depth_meta.json`, `normal.mp4`, `id_mask.mp4`, `pose_2d.mp4` + `pose_2d.json`, `camera.json`, `storyboard.png`, `cuts.otio`, `project.vref.json`. Integrates WebCodecs + `mediabunny` with injectable factory for mock testing and graceful browser capability diagnostics.

- [ ] **Step 1: Write failing test `frontend/src/export/__tests__/exporter.test.ts`**
  - `steps exactly 240 frames (0..239) at 24fps through mock WebCodecs encoder and produces color_clay.mp4 blob`.
  - `computes normalized inverse depth 1/z quantiles (p01, p99, near, far) in depth_meta.json`.
  - `projects 3D worldJointPos to 2D keypoints matching camera.json K and w2c within 0.001 px (Gate A < 0.5 px)`.
  - `uploads exported artifacts to POST /api/exports/{jobId}/upload when uploadToServer is enabled`.
  - `reports clear error message when WebCodecs VideoEncoder is unavailable instead of throwing unhandled rejection`.
- [ ] **Step 2: Run test to verify failure** — `pnpm --dir frontend test`.
- [ ] **Step 3: Implement `projection.ts`, `exporter.ts`, all `ui/*.tsx`, `App.tsx`, `main.tsx`**.
- [ ] **Step 4: Verify pass & build** — `pnpm --dir frontend test && pnpm --dir frontend build`.
- [ ] **Step 5: Commit** — `feat(frontend): add 4-stage Studio UI, Bezier timeline, FBX library modal, and WebCodecs exporter`.

---

## Self-Review Checklist

1. **Spec coverage:** Every spec section (§1–§15) maps cleanly to Tasks 1–12: 4 downloaded mannequins + `kimodo-soma77.glb` packer (Task 1), canonical `vref22`/dynamic props/locks/rev (Task 2), root `config.yaml` 3-protocol LLM planner (Task 3), FK/quat/retarget/`.vrefclip.npz`/starters (Task 4), SQLite FTS5 + NumPy 5,000-clip retriever & `missing_clips` (Task 5), `blender-ssh` multi-Take cross-version FBX/BVH/GLB/Kimodo/SMPL-X ingest + pairing + captioning (Task 6), layout/warping/`in_place`/in-beat `hitstop`/dynamic props/3D QA/post-QA manual overrides (Task 7), 32 camera presets/Bezier/180° axis/occlusion/`ProjectSession` dirty cache/OTIO (Task 8), 32B aligned `VRF1`/FastAPI/WS/upload/6-tool MCP proxy+offline/CLI (Task 9), TS contracts/`VRF1` decoder/WS/store (Task 10), imperative Three.js multi-pass shaders/4-rig adapter/visor/Gizmos (Task 11), 4-stage UI/timeline/Bezier/WebCodecs exporter (Task 12).
2. **Type consistency:** `VRF1` uses identical 32-byte header (`"<4sHHIIIHHHHI"`), `u32` `actor_ids`/`prop_ids`, `xyzw` unit quaternions, `[start, end)` integer 24 FPS frames across Tasks 2, 4, 7, 8, 9, 10, 11, 12.
3. **Review Focus:** All 5 failure classes have explicit pinned tests in Tasks 2, 3, 5, 7, 8, and 9.
4. **Mock-only constraint:** Zero real LLM HTTP calls or live `ssh dfbb@mac-host` calls in any test task.
