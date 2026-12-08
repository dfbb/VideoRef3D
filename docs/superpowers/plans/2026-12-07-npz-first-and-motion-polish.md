# VideoRef3D NPZ-First Ingest & Motion Polish Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Drop the Blender/FBX ingest path in favor of high-throughput `soma77_v1 .npz` streaming ingestion for all 7,169 clips in `assets/motion_data/`, integrate pure-NumPy Bollo quintic inertialization and `QUAT_FLIP` / `JERK_SPIKE` QA checks inspired by `bonedry`, and finalize real-environment polish fixes (LLM alignment, viewport mount, single-directory batch export `job_id`).

**Architecture:** Python 3.12 remains the single source of truth (`backend/src/videoref3d/`), with a streaming multi-process `ingest` pipeline writing canonical 24 FPS `vref22` `.vrefclip.npz` clips + batched SQLite FTS5 transactions, and pure-NumPy kinematic blending/QA inside `engine/`. The thin React/Three.js studio (`frontend/`) keeps zero DCC runtime coupling and groups multi-pass WebCodecs H.264 exports under one resolved `job_id`.

**Tech Stack:** Python 3.12 (`uv`, Pydantic v2, NumPy, SciPy, SQLite FTS5, pytest, ruff), TypeScript / React 19 / Three.js 0.174 / Mediabunny / Vitest / Vite.

**Spec:** [2026-12-07-npz-first-and-motion-polish-design.md](../specs/2026-12-07-npz-first-and-motion-polish-design.md)

## Global Constraints

- Zero external DCC (Blender / FBX2glTF) or `bonedry` runtime dependencies; all motion math and QA stay in pure Python + NumPy/SciPy.
- All `.npz` reads MUST use `allow_pickle=False`; never commit `config.yaml`, `assets/motion_data/`, or `motion_lib/` binaries to Git.
- `manual_pose_overrides` and `locks` MUST remain strictly post-QA and never be overwritten silently by inertialization or QA passes.
- `VRF1` binary wire format, Three.js shader passes, and the 6-tool MCP interface remain backward-compatible.
- All verification claims must come from fresh command outputs (`pytest`, `ruff`, `vitest`, `tsc && vite build`, real ingest, real DeepSeek + `mac-host` Chrome export).

## Review Focus

1. **Malformed or non-dict `metadata_json` inside `.npz`**: If a custom `.npz` has invalid JSON or unexpected scalar types in `metadata_json`, `KimodoNpzExtractor` must ignore the malformed metadata gracefully and fall back to filename-based captioning instead of crashing the batch. (Pinned in Task 3)
2. **Legacy `.fbx` files present in an ingest directory**: Passing a directory containing `.fbx` files alongside `.npz`/`.bvh`/`.glb` must silently skip `.fbx` files, increment `IngestSummary.skipped_unsupported`, and ingest the supported siblings cleanly. (Pinned in Task 2)
3. **1-frame static pose `.npz` (`is_pose=true` or `num_frames < 2`)**: Default ingest (`include_poses=False`) must skip poses and increment `IngestSummary.skipped_poses`; setting `include_poses=True` must allow them without crashing `extract_kinematic_features` or `retarget_raw_motion`. (Pinned in Task 3)
4. **Zero-frame or 1-frame prior beat / `blend_in_frames == 0` in Bollo inertialization**: When a beat starts at frame `0`, `1`, or has `blend_in_frames == 0`, `_write_with_blend` must not divide by zero, index negatively, or produce `NaN`, and must never overshoot on opposing initial velocity. (Pinned in Task 4)
5. **`JERK_SPIKE` false positives on intentional `hitstop` or `manual_pose_overrides` frames**: Sharp stops during hitstop frames or manual pose keys must be excluded from `JERK_SPIKE` warnings, while an injected single-frame limb glitch on a normal motion frame must emit `JERK_SPIKE`. (Pinned in Task 4)

---

### Task 1: Finalize Real-Env Fixes, Batch Export `job_id`, `.gitignore` & Pytest Config

**Files:**
- Modify: `.gitignore`
- Modify: `backend/pyproject.toml:34-37`
- Modify: `backend/src/videoref3d/llm/config.py` (already edited; verify & commit)
- Modify: `backend/src/videoref3d/llm/providers.py` (already edited; verify & commit)
- Modify: `backend/tests/test_llm.py` (already edited; verify & commit)
- Modify: `frontend/src/App.tsx:468-558` (already edited; verify & commit)
- Modify: `frontend/src/export/exporter.ts:465-525`
- Test: `frontend/src/export/__tests__/exporter.test.ts`

**Interfaces:**
- Consumes: `runMultiPassExport` in `frontend/src/export/exporter.ts`
- Produces: Stable single `resolvedJobId` shared across every `uploader(resolvedJobId, filename, blob, contentType)` call within one `runMultiPassExport` invocation; clean `pytest` with 0 `pytest_asyncio` deprecation warnings; `assets/motion_data/` gitignored.

- [ ] **Step 1: Add failing test for shared `jobId` across multi-pass uploads**

In `frontend/src/export/__tests__/exporter.test.ts`, add `test('uses a single resolved jobId across all uploaded artifacts when options.jobId is omitted')` that runs `runMultiPassExport` with `passes: ['color_clay', 'camera_json', 'cuts_otio']`, `uploadToServer: true`, `jobId: undefined`, a fake `Date.now` advancing by `10` ms per call, and asserts `new Set(uploadedJobIds).size === 1` and `uploadedJobIds.length === 3`.

- [ ] **Step 2: Run frontend test to verify the new test fails**

Run: `pnpm --dir frontend test -- exporter.test.ts`
Expected: FAIL (`Set.size` is `3`, not `1`, because `exporter.ts:518` recomputes `Date.now()` per file).

- [ ] **Step 3: Fix `exporter.ts`, `.gitignore`, and `backend/pyproject.toml`**

1. In `frontend/src/export/exporter.ts`, hoist `const resolvedJobId = options.jobId?.trim() || \`local_${project.id}_${Date.now()}\`;` once at the top of `runMultiPassExport` before any pass executes, and pass `resolvedJobId` to `uploader(...)`.
2. In `.gitignore`, append `assets/motion_data/` under `# Local runtime & large media`.
3. In `backend/pyproject.toml` under `[tool.pytest.ini_options]`, add `asyncio_default_fixture_loop_scope = "function"`.

- [ ] **Step 4: Run verification suite**

Run: `PYTHONPATH=backend/src:scripts /Sites/tmp/VideoRef3D/backend/.venv/bin/pytest backend/tests/test_llm.py -v && /Sites/tmp/VideoRef3D/backend/.venv/bin/ruff check backend/src/videoref3d/llm backend/tests/test_llm.py && pnpm --dir frontend test && pnpm --dir frontend build && git status --short`
Expected: `7 passed` (no `pytest_asyncio` deprecation warning), `ruff` clean, `23 passed` in Vitest, `vite build` clean, `assets/motion_data/` absent from `git status --short`.

- [ ] **Step 5: Commit Task 1**

```bash
git add .gitignore backend/pyproject.toml backend/src/videoref3d/llm/config.py backend/src/videoref3d/llm/providers.py backend/tests/test_llm.py frontend/src/App.tsx frontend/src/export/exporter.ts frontend/src/export/__tests__/exporter.test.ts docs/superpowers/specs/2026-12-07-npz-first-and-motion-polish-design.md docs/superpowers/plans/2026-12-07-npz-first-and-motion-polish.md
git commit -m "fix(llm,frontend): align DeepSeek client, fix viewport mount, unify export jobId, and ignore motion_data"
```

---

### Task 2: Remove Blender / FBX Extraction Pipeline & Update CLI/UI Copy

**Files:**
- Delete: `scripts/extract_fbx_blender.py`
- Modify: `backend/src/videoref3d/ingest/extractors.py` (remove Blender/FBX2glTF classes & helpers)
- Modify: `backend/src/videoref3d/ingest/__init__.py`
- Modify: `backend/src/videoref3d/ingest/pipeline.py` (drop FBX extractor branches, add `skipped_unsupported`)
- Modify: `backend/src/videoref3d/cli.py` (update `ingest` subcommand args and `--check`)
- Modify: `frontend/src/ui/LeftDrawer.tsx:345-355`
- Modify: `frontend/src/ui/Inspector.tsx:1068-1078`
- Modify: `frontend/src/ui/MotionLibraryModal.tsx:110-120`
- Test: `backend/tests/test_ingest.py`, `backend/tests/test_api_mcp.py:880-920`

**Interfaces:**
- Consumes: `NativeBvhExtractor`, `NativeGltfExtractor`, `KimodoNpzExtractor`, `SmplxNpzExtractor`, `extract_npz_auto`
- Produces:
  - `IngestSummary` with `skipped_unsupported: int = 0` and `skipped_poses: int = 0`
  - `ingest_directory(source_dir: Path, lib_dir: Path, *, precision: str = "fp16", pair_rules: str = "auto", pairs_yaml: Path | None = None, profiles_dir: Path | None = None, force: bool = False, workers: int = 1, include_poses: bool = False) -> IngestSummary`
  - CLI `videoref3d ingest [source_dir] [--lib ...] [--precision fp16|fp32] [--pair-rules auto|manifest|none] [--pairs-yaml ...] [--workers N] [--include-poses] [--force] [--check]`

- [ ] **Step 1: Write failing tests for FBX skip behavior and Blender-free CLI**

1. In `backend/tests/test_ingest.py`, remove mock-Blender tests and add `test_ingest_skips_unsupported_fbx_and_processes_native_siblings(tmp_path)` asserting that a directory with `dummy.fbx` + a valid `.npz` completes with `summary.skipped_unsupported == 1`, `summary.ingested_clips == 1`, and `summary.errors == []`.
2. In `backend/tests/test_api_mcp.py`, update the CLI `ingest --check` test to verify `videoref3d ingest --check` returns JSON with `ok: True`, `mode: "native"`, and `".npz"` in `formats` (no `--extractor blender-ssh` flag).

- [ ] **Step 2: Run targeted tests to confirm failure before refactor**

Run: `PYTHONPATH=backend/src /Sites/tmp/VideoRef3D/backend/.venv/bin/pytest backend/tests/test_ingest.py backend/tests/test_api_mcp.py -k "ingest or check" -v`
Expected: FAIL (`skipped_unsupported` missing / CLI `--check` mode mismatch).

- [ ] **Step 3: Delete `scripts/extract_fbx_blender.py` and prune Blender/FBX code**

1. `git rm scripts/extract_fbx_blender.py`.
2. In `backend/src/videoref3d/ingest/extractors.py`, delete `_DEFAULT_VM_ROOT`, `_DEFAULT_HOST_ROOT`, `_default_blender_script`, `SubprocessRunner`, `map_vm_to_host_path`, `_dict_to_raw_motion`, `_load_blender_payload`, `BlenderExtractor`, and `Fbx2GltfExtractor`; update module docstring and remove unused imports (`base64`, `shutil`, `subprocess`, `PurePosixPath`, `Protocol`).
3. In `backend/src/videoref3d/ingest/__init__.py`, remove `BlenderExtractor`, `Fbx2GltfExtractor`, `map_vm_to_host_path` from imports and `__all__`.
4. In `backend/src/videoref3d/ingest/pipeline.py`, remove Blender/FBX2glTF parameters and branches; count `.fbx` files under `summary.skipped_unsupported`.
5. In `backend/src/videoref3d/cli.py`, remove `--extractor`, `--ssh-host`, `--vm-root`, `--host-root`, `--blender-bin` from `ingest`; add `--workers` (default `4`) and `--include-poses` (`action="store_true"`). Make `--check` verify native formats plus `load_rig_profiles()` count.
6. Update UI labels in `LeftDrawer.tsx` (`Motion Library`), `Inspector.tsx` (`Browse Motion Library...`), and `MotionLibraryModal.tsx` (`Motion Library Search (.npz / .bvh / .glb)`).

- [ ] **Step 4: Verify zero lingering Blender references and run tests**

Run: `PYTHONPATH=backend/src /Sites/tmp/VideoRef3D/backend/.venv/bin/pytest backend/tests/test_ingest.py backend/tests/test_api_mcp.py -v && /Sites/tmp/VideoRef3D/backend/.venv/bin/ruff check backend/src backend/tests && pnpm --dir frontend test && pnpm --dir frontend build`
Expected: All PASS; grep for `BlenderExtractor|blender-ssh|extract_fbx_blender` in `backend/` and `scripts/` returns 0 matches.

- [ ] **Step 5: Commit Task 2**

```bash
git add -A backend/ scripts/ frontend/src/ui/
git commit -m "refactor(ingest): remove Blender/FBX extraction pipeline in favor of native NPZ/BVH/GLB"
```

---

### Task 3: `soma77_v1 .npz` Metadata Direct-Read & Streaming Parallel Ingest

**Files:**
- Modify: `backend/src/videoref3d/ingest/extractors.py` (`KimodoNpzExtractor`)
- Modify: `backend/src/videoref3d/ingest/captioner.py` (`rule_caption_clip`)
- Modify: `backend/src/videoref3d/motions/store.py` (add `record_ingest_runs` & `existing_ingest_keys`)
- Modify: `backend/src/videoref3d/ingest/pipeline.py` (streaming dedup, `is_pose` filter, `ProcessPoolExecutor`, batched SQLite commit, lazy candidate loading for `detect_pairs`)
- Test: `backend/tests/test_ingest.py`

**Interfaces:**
- Consumes: `KimodoNpzExtractor`, `MotionStore.upsert_clips`, `detect_pairs`
- Produces:
  - `RawSkeletonMotion.metadata["soma77_meta"]: dict[str, Any]` (optional, parsed safely from `metadata_json` scalar with `allow_pickle=False`)
  - `RawSkeletonMotion.metadata["source_foot_contacts"]: np.ndarray | None` (optional `(T, 2)` float32 reduced from `(T, 4)` when present)
  - `rule_caption_clip(filename: str, rel_dir: str, features: Mapping[str, Any], *, extra_meta: Mapping[str, Any] | None = None) -> dict[str, Any]`
  - `MotionStore.record_ingest_runs(runs: Sequence[tuple[str, str, int, str, str]]) -> None`
  - `MotionStore.list_ingest_keys() -> set[tuple[str, str, int]]`
  - Streaming batched `ingest_directory(..., workers: int = 4, include_poses: bool = False)`

- [ ] **Step 1: Write failing unit tests for `soma77_v1` metadata, malformed JSON, `is_pose` filtering, and parallel streaming ingest**

In `backend/tests/test_ingest.py`, add tests covering:
1. `test_kimodo_npz_reads_soma77_metadata_and_prefers_local_rot_xyzw`: synthetic `soma77_v1 .npz` containing both `local_rot_mats` and `local_rot_xyzw`, `foot_contacts` `(T, 4)`, and `metadata_json` with `videoref3d_category="combat_kick"`, `tags=["roundhouse", "kick"]`, `source_path_decoded="Motion/武术/高鞭腿.iMotion"`, `is_in_place=False`; verify `category == "combat_kick"`, `"高鞭腿"` appears in `summary_zh`/`tags`, and FTS5 Chinese search `"高鞭腿"` returns the clip.
2. `test_kimodo_npz_handles_malformed_metadata_json`: synthetic `.npz` with `metadata_json="{bad json"` still extracts and captions without error.
3. `test_ingest_skips_static_poses_by_default_and_supports_include_poses`: synthetic 1-frame `.npz` with `is_pose=True` is skipped when `include_poses=False` (`summary.skipped_poses == 1`) and ingested cleanly when `include_poses=True`.
4. `test_ingest_streaming_workers_and_incremental_skip`: ingests 8 synthetic `.npz` files (including an `atk`/`def` pair) with `workers=2`, verifies `ingested_clips == 8` and `pairs_created >= 1`, then re-runs without `force` and verifies `skipped_existing == 8`, `ingested_clips == 0`.

- [ ] **Step 2: Run new tests to confirm failure**

Run: `PYTHONPATH=backend/src /Sites/tmp/VideoRef3D/backend/.venv/bin/pytest backend/tests/test_ingest.py -k "soma77 or malformed or static_poses or streaming_workers" -v`
Expected: FAIL.

- [ ] **Step 3: Implement `soma77_v1` direct-read and streaming batched pipeline**

1. In `KimodoNpzExtractor.extract_file()`:
   - Reorder rotation key lookup to prefer `("local_rot_xyzw", "local_rotations", "local_rot_wxyz", "local_rot_mats", "global_rot_mats", "global_rot_xyzw")` so `soma77_v1` skips 77-bone matrix→quat conversion.
   - If `"metadata_json"` is in `keys`, parse `str(z["metadata_json"].item())` inside `try/except (ValueError, TypeError)` and keep only `dict` results under `metadata["soma77_meta"]`.
   - If `"foot_contacts"` is in `keys` with shape `(t_len, 4)`, reduce to `(t_len, 2)` (`max(cols 0..1)` left, `max(cols 2..3)` right) as `metadata["source_foot_contacts"]`.
2. In `rule_caption_clip(..., extra_meta: Mapping[str, Any] | None = None)`:
   - When `extra_meta` carries a `soma77_meta` dict:
     - If `videoref3d_category` is in `_VALID_CATEGORIES`, use it as `category` (overriding heuristic guess when `videoref3d_category_exact` or when filename heuristic fell back to `idle`/`gesture`).
     - Merge `soma77_meta.get("tags")` and Chinese stem/parent tokens extracted from `source_path_decoded` (splitting on `/`, `\`, `_`, `-`, spaces and stripping file extension) into `tags` and `summary_zh`.
     - Respect `soma77_meta.get("is_in_place")` when `motion_type` is ambiguous.
3. In `MotionStore`:
   - Add `list_ingest_keys(self) -> set[tuple[str, str, int]]` returning all `(file_sha256, action_name, armature_index)` rows in one query.
   - Add `record_ingest_runs(self, runs: Sequence[tuple[str, str, int, str, str]]) -> None` inserting rows inside a single `with self._conn:` transaction.
4. In `ingest_directory(...)`:
   - Pre-load `existing_keys = set() if force else store.list_ingest_keys()`.
   - Process files in batches of 64. For each file, compute SHA-256 and check fast-path skip `(file_sha, fp.stem, 0) in existing_keys` for `.npz` before loading arrays.
   - Execute per-file extract → pose filter (`is_pose` or `T < 2` when `not include_poses` → `skipped_poses += 1`) → `retarget_raw_motion` → `extract_kinematic_features` → `rule_caption_clip(..., extra_meta=rm.metadata)` → `save_clip(...)` via a module-level picklable worker function `_process_single_file(...)` (in-process when `workers <= 1`, `ProcessPoolExecutor(max_workers=workers)` when `workers > 1`).
   - Collect only lightweight `ClipRecord` + ingest-run tuples in memory (never keep all 7,169 `MotionClip` objects in RAM); commit each batch with `store.upsert_clips(batch_records)` + `store.record_ingest_runs(batch_runs)`.
   - For Step 4 pairing, inspect `all_records` first to identify candidate pair `clip_id`s (matching `pairs.yaml`, multi-armature `source_file`, or `_SUFFIX_PAIR_PATTERNS` on stem) and load only those candidate clips from disk via `load_clip` before calling `detect_pairs(...)`.

- [ ] **Step 4: Run ingest tests and ruff**

Run: `PYTHONPATH=backend/src /Sites/tmp/VideoRef3D/backend/.venv/bin/pytest backend/tests/test_ingest.py -v && /Sites/tmp/VideoRef3D/backend/.venv/bin/ruff check backend/src/videoref3d/ingest backend/src/videoref3d/motions/store.py backend/tests/test_ingest.py`
Expected: All PASS, ruff clean.

- [ ] **Step 5: Commit Task 3**

```bash
git add backend/src/videoref3d/ingest/ backend/src/videoref3d/motions/store.py backend/tests/test_ingest.py
git commit -m "feat(ingest): add soma77_v1 metadata direct-read, pose filtering, and streaming parallel ingest"
```

---

### Task 4: Pure-NumPy Bollo Quintic Inertialization & `QUAT_FLIP` / `JERK_SPIKE` QA

**Files:**
- Create: `backend/src/videoref3d/engine/inertialize.py`
- Modify: `backend/src/videoref3d/engine/compiler.py:462-506`
- Modify: `backend/src/videoref3d/engine/qa.py:950-1038`
- Test: `backend/tests/test_engine_motion.py`

**Interfaces:**
- Consumes: `videoref3d.motions.quat` (`q_conj`, `q_mul`, `q_normalize`, `q_from_axis_angle`), `CompiledActors`, `QAIssue`
- Produces:
  - `quat_to_axis_angle(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]` (shortest-arc `w >= 0` unit axis + angle in `[0, pi]`)
  - `inertialize_scalar_offset(x0: np.ndarray, v0: np.ndarray, duration_sec: float, t_sec: np.ndarray) -> np.ndarray` (David Bollo GDC 2018 non-overshooting quintic decay on arbitrary trailing shape)
  - `inertialize_vec3_track(prev_p1: np.ndarray, prev_p0: np.ndarray | None, src_track: np.ndarray, blend_frames: int, fps: float = 24.0) -> np.ndarray`
  - `inertialize_quat_track(prev_q1: np.ndarray, prev_q0: np.ndarray | None, src_track: np.ndarray, blend_frames: int, fps: float = 24.0) -> np.ndarray`
  - `enforce_quat_hemisphere(quats: np.ndarray) -> tuple[np.ndarray, int]` (returns hemisphere-continuous `(T, J, 4)` array and count of corrected sign flips)
  - `QAIssue(code="JERK_SPIKE", severity="warning", ...)` in `run_kinematic_qa` (excludes hitstop, beat transition seams, and manual pose override frames)

- [ ] **Step 1: Write failing tests for Bollo inertialization, hemisphere continuity, and `JERK_SPIKE`**

In `backend/tests/test_engine_motion.py`, add tests:
1. `test_bollo_quintic_inertialize_zero_overshoot_and_c1_continuity`: across 50 random `(x0, v0)` pairs (including opposing velocity `x0 * v0 < 0` and same-sign velocity), verify `inertialize_scalar_offset` starts at `x0`, decays to `0` at `t >= duration`, never crosses `0` (zero overshoot), and never returns `NaN`. Verify `inertialize_quat_track` matches `prev_q1` continuity and handles `prev_q0=None` and `blend_frames=0`.
2. `test_enforce_quat_hemisphere_eliminates_sign_flips`: inject negated frames `q[10:20] = -q[10:20]`, run `enforce_quat_hemisphere`, assert all adjacent frame dots `>= 0` and visual rotation matrices are identical (`atol=1e-6`).
3. `test_qa_jerk_spike_detects_glitch_and_exempts_hitstop`: verify normal compiled fight clip has clean hemisphere continuity, injecting a 1-frame `0.45 m` `RightHand` teleport glitch triggers `QAIssue(code="JERK_SPIKE", severity="warning")`, while a beat's hitstop frames and `manual_pose_overrides` frames do not trigger false `JERK_SPIKE` warnings.

- [ ] **Step 2: Run new tests to verify failure**

Run: `PYTHONPATH=backend/src /Sites/tmp/VideoRef3D/backend/.venv/bin/pytest backend/tests/test_engine_motion.py -k "bollo or hemisphere or jerk_spike" -v`
Expected: FAIL (`ModuleNotFoundError: videoref3d.engine.inertialize`).

- [ ] **Step 3: Implement `inertialize.py`, wire `_write_with_blend`, and extend `qa.py`**

1. Create `backend/src/videoref3d/engine/inertialize.py`:
   - Implement Bollo non-overshooting quintic polynomial: for scalar offset $x_0$, initial velocity $v_0$ (clamped so same-sign $x_0 v_0 > 0$ sets $v_0 = 0$ per Bollo to avoid moving away before returning), compute effective duration $t_1 = \min(T, -5 x_0 / v_0)$ when $x_0 v_0 < 0$ (else $t_1 = T$), initial acceleration $a_0 = (-8 v_0 t_1 - 20 x_0) / t_1^2$ (clamped so $a_0$ has opposite sign to $x_0$, else $0$), and coefficients $A, B, C$ satisfying $x(t_1)=x'(t_1)=x''(t_1)=0$.
   - For `inertialize_quat_track`, compute shortest-arc delta $q_0 = q_{\text{prev}} \otimes q_{\text{src}}[0]^{-1}$ (`w >= 0`), convert to axis-angle vector $\theta_0 \hat{u}$, estimate scalar angular velocity along $\hat{u}$ from `prev_q0 -> prev_q1` minus `src[0] -> src[1]`, decay $\theta(t)$ via `inertialize_scalar_offset`, and compose `q_mul(q_from_axis_angle(u, theta(t)), src_track[i])`.
   - Implement `enforce_quat_hemisphere(quats: np.ndarray) -> tuple[np.ndarray, int]`.
2. Update `compiler.py` `_write_with_blend` to pass `dst_rp[start - 1]` and `dst_rp[start - 2]` (when `start >= 2`, else `None`) into `inertialize_vec3_track` / `inertialize_quat_track` for `root_pos`, `local_rot`, and optional `finger_rot`.
3. Update `qa.py` `run_kinematic_qa`:
   - Enforce quaternion hemisphere continuity on `compiled.local_rot[aid]` (and `finger_rot` if present) for non-locked frames before returning.
   - Compute 3rd finite difference (jerk) on hips & hands/feet world positions normalized by `height_scale` at `fps`; build exempt mask covering `hitstop` windows, beat seam frames `[start-2, start+2]`, and manual-override frames; emit a warning `QAIssue(code="JERK_SPIKE", ...)` (capped to worst frame per actor per beat window) when peak jerk exceeds `1800.0 m/s^3` (normalized).

- [ ] **Step 4: Run full backend test suite and ruff**

Run: `PYTHONPATH=backend/src:scripts /Sites/tmp/VideoRef3D/backend/.venv/bin/pytest backend/tests -v --tb=short && /Sites/tmp/VideoRef3D/backend/.venv/bin/ruff check backend/src backend/tests scripts`
Expected: All tests PASS with 0 warnings, ruff clean.

- [ ] **Step 5: Commit Task 4**

```bash
git add backend/src/videoref3d/engine/inertialize.py backend/src/videoref3d/engine/compiler.py backend/src/videoref3d/engine/qa.py backend/tests/test_engine_motion.py
git commit -m "feat(engine): add Bollo quintic inertialization, quat hemisphere continuity, and JERK_SPIKE QA"
```

---

### Task 5: Full 7,169-Clip Real Ingest & End-to-End Real-Environment Acceptance

**Files:**
- Runtime outputs (gitignored): `motion_lib/` (populated with starters + ~6,892 clips from `assets/motion_data/`)

**Interfaces:**
- Consumes: `videoref3d init-starters`, `videoref3d ingest`, `DirectorPlanner`, `ProjectSession`, `videoref3d serve`, Vite dev server, `mac-host` Chrome 158 + `ffprobe`.
- Produces: Populated `motion_lib/index.sqlite` + `.vrefclip.npz` catalog; verified real-world metrics across ingest, Chinese FTS5 retrieval, DeepSeek planning, and `mac-host` GPU Chrome multi-pass MP4 export.

- [ ] **Step 1: Populate starters and ingest full `assets/motion_data/`**

Run:
```bash
/Sites/tmp/VideoRef3D/backend/.venv/bin/videoref3d init-starters --lib motion_lib --assets assets
/Sites/tmp/VideoRef3D/backend/.venv/bin/videoref3d ingest assets/motion_data --lib motion_lib --workers 4
```
Expected: Completes in `< 60s`, `0` errors, `~6,892` real clips ingested + `24` starters, `277` static poses skipped.

- [ ] **Step 2: Verify Chinese/English combat retrieval latency and quality on full `motion_lib/`**

Run Python benchmark script querying `"高鞭腿"`, `"格挡反击"`, `"近身挥拳"`, `"闪避翻滚"`, `"kick crate"` against `HybridRetriever(MotionStore("motion_lib/index.sqlite"))`.
Expected: Top hits return real `assets/motion_data` combat clips (not only starter primitives) with `p95 < 25 ms`.

- [ ] **Step 3: End-to-end real DeepSeek + full `motion_lib/` + `mac-host` GPU Chrome export**

1. Start temporary `videoref3d serve --workspace /Sites/tmp/VideoRef3D --host 0.0.0.0 --port 8765` (with `config.yaml` and the full `motion_lib/`) and Vite dev server.
2. Trigger real `deepseek-flash` `POST /api/projects/{id}/plan` with a Chinese 10s two-fighter combat + wooden crate prompt; verify `repairs_used == 0`, compilation uses real clips from the 6,892-clip library, and Bollo inertialization + `JERK_SPIKE` QA execute cleanly.
3. Open in `mac-host` GPU Chrome 158, export multi-pass (`color_clay`, `depth`, `true_grey`, `id_mask`, `camera_json`, `cuts_otio`), verify all artifacts upload into **one single** `exports/<job_id>/` directory and pass `mac-host` `ffprobe` validation (`h264 High 1280x720 24fps 240f 10.0s`).
4. Stop temporary servers and clean up temporary test project/exports in `projects/` & `exports/` so `git status` stays clean.

- [ ] **Step 4: Final full verification & memory update**

Run: `PYTHONPATH=backend/src:scripts /Sites/tmp/VideoRef3D/backend/.venv/bin/pytest backend/tests -q && /Sites/tmp/VideoRef3D/backend/.venv/bin/ruff check backend/src backend/tests scripts && pnpm --dir frontend test && pnpm --dir frontend build && git status --short`
Expected: 100% PASS, 0 warnings, `git status --short` clean, `config.yaml` and `assets/motion_data/` untracked and ignored. Record milestone in `.agy-memory`.
