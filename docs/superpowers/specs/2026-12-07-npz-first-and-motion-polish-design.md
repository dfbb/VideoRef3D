# VideoRef3D 增量设计：NPZ 优先动作库入库与运动过渡质检升级

- **日期**：2026-12-07
- **状态**：待批准（Small/Medium 增量重构）
- **前置基线**：`main@72cd60a` + 本轮真机联调已验证修复（`PureGameBenchmark` 对齐的 LLM 客户端 + `App.tsx` `SceneController` 挂载依赖修复）

---

## 1. 背景与目标

真实环境联调（`deepseek-flash`、`mac-host` Apple M5 Max Chrome 158 WebCodecs、`mac-host` Blender 5.3.0）及新资产摸底揭示了三项明确事实：

1. `assets/motion_data/` 已由 `3rd/mixamo` 的 C99 `ufbx v0.24.0` 离线管线（零 Blender、141.4s、0 报错）产出 **7,169 条 `soma77_v1` 标准 `.npz`**（4.1 GB，Y-up 米制 30 FPS，覆盖 12 语义类别、含 611 条 `combat/unarmed`），抽测 24 条 100% 兼容现有 `KimodoNpzExtractor` + `soma77` profile，且内嵌 `metadata_json`（含 `videoref3d_category`、`tags`、解码中文名、`is_in_place`、`is_pose`、`foot_contacts`）。
2. `mac-host` 的 Blender 5.3.0 实测暴露了非交互 SSH 缺 `PATH`、无 `mixamorig:` 前缀 Mixamo 骨名误判 `soma22`、以及 Blender Armature 导入后二次 Z→Y 轴翻转导致 `rootY` 错位等维护负担。
3. `wrong-nebula/bonedry`（MIT/Apache-2.0，Pure-Rust/WASM）的强项是无头绑定、XPBD 物理与动捕清洗/质检，但采用 Z-up 坐标系且不含大规模动作检索、多机位运镜与视频导出，不适合强耦合进实时编排主链路。

**核心目标**：

- 彻底移除 Blender / `fbx2gltf` FBX 在线/SSH 提取链路，聚焦 **`soma77_v1 .npz` 优先 + 原生 `.bvh`/`.glb`/`.gltf`/`.npz`** 的零 DCC 依赖流式入库管线，并将 `assets/motion_data/` 7,169 条动作全量零 LLM 成本导入 `motion_lib/`。
- 将 `bonedry` 最契合 VideoRef3D 痛点的运动学算法——**Bollo 非过冲五次惯性化过渡**、**四元数半球连续性保障**与**角加加速度 `JERK_SPIKE` 质检**——以纯 Python/NumPy 融入 `engine/compiler.py` 与 `engine/qa.py`。
- 收尾真机实测发现的小瑕疵：同批次多 pass 导出共享同一 `job_id` 目录、`.gitignore` 忽略 `assets/motion_data/`、消除 `pytest_asyncio` 唯一配置告警，并提交本轮已验证的 LLM 与视口修复。

**明确非目标**：

- 不在运行时引入 `bonedry` 二进制/WASM/MCP 依赖（`bonedry` 仅作为未来离线制作新白模或武器 `.glb` 的可选外部工具）。
- 不把 `3rd/mixamo` 源码或 4.1 GB `assets/motion_data/` 纳入 Git 仓库跟踪。
- 不修改 `VRF1` 二进制协议、Three.js 渲染通道或 6 工具 MCP 协议签名。

---

## 2. 方案对比与已拍板决策

### 决策 1：FBX 入库链路去留（已选 **方案 A**）

- **方案 A（已选）**：放弃 Blender-SSH 与 `fbx2gltf` FBX 提取逻辑，统一走 `soma77_v1 .npz` + 原生 `.bvh`/`.glb`/`.gltf`/`.npz`。零外部 DCC 依赖，消除 macOS Blender 路径与坐标系维护面；未来若有新 FBX/iMotion 统一离线转 `soma77_v1 .npz` 后入库。
- **方案 B（弃用）**：保留 Blender-SSH 作为兜底插件。需长期维护 Blender 3.6–5.x 路径与坐标系特例，投入产出比低。

### 决策 2：`wrong-nebula/bonedry` 定位（已选 **方案 1**）

- **方案 1（已选）**：不耦合 `bonedry` 运行时，只以纯 NumPy 吸收其 Bollo 五次惯性化平滑与动捕质检算法（`QUAT_FLIP` 连续化 + `JERK_SPIKE`），`bonedry` 仅留作未来离线白模/冷兵器绑定参考工具。零跨进程与 Y-up/Z-up 往返损耗。
- **方案 2（弃用）**：作为 CLI/MCP 外挂做 `swept CCD` / `ragdoll_death`。需做 `vref22 ↔ Z-up glTF` 往返转换，复杂度与延迟过高。
- **方案 3（弃用）**：完全不借鉴，保留现有一帧静态 smoothstep 切拍与无抖动质检。

---

## 3. 详细设计

### 3.1 移除 Blender / FBX 提取逻辑

- **删除文件**：`scripts/extract_fbx_blender.py`。
- **精简 `backend/src/videoref3d/ingest/extractors.py`**：
  - 移除 `BlenderExtractor`、`Fbx2GltfExtractor`、`SubprocessRunner`、`map_vm_to_host_path`、`_load_blender_payload`、`_default_blender_script` 等仅服务 FBX/Blender 的代码。
  - 保留并加固 `NativeBvhExtractor`、`NativeGltfExtractor`、`KimodoNpzExtractor`、`SmplxNpzExtractor`、`extract_npz_auto`。
- **精简 `backend/src/videoref3d/ingest/pipeline.py` 与 `cli.py`**：
  - `ingest_directory` 去除 `extractor` / `ssh_host` / `vm_root` / `host_root` / `blender_bin` / `blender_runner` / `batch_size` 参数；新增 `workers: int = 4`、`include_poses: bool = False`。
  - `videoref3d ingest` 移除 `--extractor` / `--ssh-host` / `--vm-root` / `--host-root` / `--blender-bin`；保留 `--check`（验证原生格式与 `rig_profiles` 可用性）、`--lib`、`--precision`、`--pair-rules`、`--pairs-yaml`、`--force`，新增 `--workers` 与 `--include-poses`。
  - 发现 `.fbx` 文件时直接静默跳过并在 `IngestSummary` 计数 `skipped_unsupported`（提示先离线转为 `soma77_v1 .npz` / `.glb` / `.bvh`）。
- **清理前端文案**：将 `LeftDrawer.tsx`、`Inspector.tsx`、`MotionLibraryModal.tsx` 中的 `FBX` 字样更新为 `Motion Library` / `NPZ / BVH / GLB`。
- **更新 `.gitignore`**：新增 `assets/motion_data/`，严防 4.1 GB 资产误入 Git。

### 3.2 `soma77_v1 .npz` 高吞吐直读与全量 7,169 条入库

针对 `assets/motion_data/`（7,169 条 `soma77_v1`）修复现有 `ingest` 的 4 个瓶颈：

1. **解析并消费 `metadata_json`**：
   - `KimodoNpzExtractor.extract_file()` 遇到 `metadata_json` 键时安全解析 JSON 写入 `RawSkeletonMotion.metadata["soma77_meta"]`（严格 `allow_pickle=False`）。
   - 同时保留 `foot_contacts`（`shape=(T, 4)` 时按左脚 `[0:2].max` / 右脚 `[2:4].max` 透传或由特征提取兜底），优先使用 `local_rot_xyzw` 省去 77 骨旋转矩阵转四元数开销。
2. **零 LLM 成本复用已有标签与中文语义**：
   - 当 `soma77_meta` 存在时，`rule_caption_clip` 优先采纳：
     - `videoref3d_category`（当其属于合法 `ACTION_CATEGORIES` 时直接使用，保留回退推理），
     - `tags` 与 `source_path_decoded` 中提取的中文动作词作为 `summary_zh` / `tags` 补充（确保中文提示词如「高鞭腿」「格挡」「闪避」「挥拳」直接命中 SQLite FTS5 + CJK bigram！），
     - `is_in_place` 透传至 `motion_type` 判定参考。
3. **默认过滤 1 帧静态 Pose**：
   - 当 `soma77_meta.get("is_pose")` 为真或重采样前帧数 `< 2` 且 `include_poses=False` 时跳过入库（计入 `summary.skipped_poses`），避免动作检索返回 1 帧冻结姿势（`assets/motion_data` 中共 277 条）。
4. **流式低内存 + 多进程批处理 + 轻量配对**：
   - 改为逐文件先校验增量去重键 `(file_sha256, default_action, 0)`，已入库直接跳过不读 `.npz`；未入库文件按 batch（如 64 个/批）经 `ProcessPoolExecutor(max_workers=workers)`（`workers=1` 时走进程内方便单测）完成解析、retarget、特征提取与 `.vrefclip.npz` 落盘，主进程统一分批事务提交 `MotionStore.upsert_clip`（单批 1 次 SQLite commit，避免 7,169 次独立 fsync）。
   - `detect_pairs` 不再把全部 7,169 个 `MotionClip` 常驻内存：先基于 `ClipRecord` 名称/目录筛选候选对，仅按需从磁盘加载候选 clip 做接触帧/相对位姿校验。
   - **目标性能**：7,169 条全量入库耗时 `< 60s`，峰值常驻内存 `< 500 MB`。

### 3.3 纯 NumPy 吸收 `bonedry` 运动过渡与质检算法

1. **Bollo 五次非过冲惯性化过渡（`engine/compiler.py`）**：
   - 新增纯 NumPy 模块 `backend/src/videoref3d/engine/inertialize.py`（实现 $\mathbb{R}^3$ 根位置与 $\mathbb{SO}(3)$ 旋转轴角五次惯性化公式），在 `compiler.py` 的 `_write_with_blend` 中替代原先的静态前一帧 `smoothstep`。
   - 切拍边界 `start` 处从上一拍末两帧估算出口速度 `(v_rp, omega_dr)`，与新拍前两帧入口速度差分后按 Bollo 判据截断有效过渡时长 $T_{\text{eff}}$ 保证零过冲，并在 `blend_in_frames` 内将偏移光滑衰减至 0（`start == 1` 无速度历史时自动退化为平滑位置/旋转过渡）。
   - **约束兼容**：受 `manual_pose_overrides` 或 `Lock` 保护的帧不被篡改，仅作用于编译器生成的原始轨道。
2. **四元数半球连续化与 `JERK_SPIKE` 质检（`engine/qa.py`）**：
   - 在 `run_kinematic_qa` 末端对每条角色轨道执行一次向量化四元数半球连续化（`dot(q[t-1], q[t]) < 0` 时翻转 `q[t] = -q[t]`，零视觉改变但消除潜在插值/导出 360° 翻转）。
   - 新增只读质检项 **`JERK_SPIKE`**（`severity="warning"`）：计算非 `hitstop`、非切拍边界帧的髋部与四肢末端（手/脚）归一化三阶差分加加速度尖峰（阈值按身高归一化），命中时输出 `QAIssue(code="JERK_SPIKE", ...)` 提示换片或加大 `blend_in_frames`；严格不静默覆盖用户 `manual_pose_overrides`。

### 3.4 顺带收尾的真机小瑕疵

- **统一导出批次 `job_id`**（`frontend/src/export/exporter.ts`）：在 `runMultiPassExport` 入口计算一次 `const resolvedJobId = options.jobId?.trim() || \`local_${project.id}_${Date.now()}\``，同一次多 pass 导出的全部文件复用该 `resolvedJobId` 上传到同一个 `exports/<job_id>/` 目录。
- **消除 `pytest_asyncio` 告警**（`backend/pyproject.toml`）：补齐 `asyncio_default_fixture_loop_scope = "function"`。
- **纳入本轮已修验证项**：已完成的 `PureGameBenchmark` LLM 对齐修复（`config.py` / `providers.py` / `test_llm.py`）与 `App.tsx` `SceneController` 挂载依赖修复一并整理提交。

---

## 4. 验收标准

1. **单元测试与静态检查全绿**：`pytest`（0 warning）、`ruff check`、`vitest`、`tsc && vite build` 全量通过；仓库内无任何残余 `BlenderExtractor` / `blender-ssh` / `extract_fbx_blender.py` 活跃引用。
2. **7,169 条真实 `.npz` 全量入库实测**：执行 `videoref3d ingest assets/motion_data --lib motion_lib --workers 4`，验证跳过 277 条静态 pose 后约 ~6,892 条动作成功入库 `motion_lib/index.sqlite`（0 报错、耗时 `< 60s`），中文查询（如「高鞭腿」「格挡」「闪避踢箱」）直接命中高质量真实动捕片段且 `p95 < 25ms`。
3. **惯性化与质检数学回归**：单测验证 Bollo 五次惯性化在任意随机初值/初速下零过冲、边界 $C^1$ 连续；`QUAT_FLIP` 后相邻帧点积全 `>= 0`；注入人工单帧尖峰能精确触发 `JERK_SPIKE` 告警且不误报正常 `hitstop` 帧。
4. **端到端真机闭环复验**：使用全量入库后的真实 `motion_lib/` + 真实 `deepseek-flash` 生成 10 秒双人近身格斗+木箱场景，并在 `mac-host` GPU Chrome 158 导出多 pass MP4，确认同批次全部产物落入单一 `exports/<job_id>/` 目录且 `ffprobe` 校验通过。
