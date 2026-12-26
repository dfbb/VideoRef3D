# VideoRef3D

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)

**VideoRef3D** 是一个面向文生视频与视频重绘（V2V）工作流的**文本驱动 3D 白模动画预演工作台**。它将自然语言分镜提示词经由低成本 LLM 编译为结构化导演 DSL，驱动预制分色人物白模、简化立方体道具与多机位运镜，在浏览器内通过 WebCodecs 硬件编码直接导出 H.264 MP4 及深度、灰模、法线、ID Mask、2D 骨架、相机参数与剪辑时间线（OTIO）等参考资产。

项目专注解决下游视频模型最难控制的三类几何问题——**多角色空间站位、近身激烈打斗交互、复杂多机位运镜一致性**——不绑定特定下游视频模型，所有输出均为通用参考视频与标准元数据。

---

## 核心特性

- **文本驱动导演规划与自然语言微调**：通过低成本快速 LLM（默认推荐 `deepseek-flash`，兼容 OpenAI / Anthropic 接口）从提示词生成 24 FPS 结构化镜头方案，支持局部自然语言 Patch 修改与高命中率 Prompt Cache，内置 Schema 校验与自动修复。
- **零外部 DCC 的 NPZ-First 高吞吐动作库**：放弃 Blender / FBX 在线或离线重型链路，原生支持 `soma77_v1 .npz`（直读 `local_rot_xyzw`、`metadata_json` 与 `foot_contacts`）及 `.bvh` / `.glb` / `.gltf`；多进程 64 文件分批流式入库，自动按 `rig_profiles` 重定向到统一 22 关节 `vref22` 标准骨架并写入 SQLite FTS5 + 向量混合检索库与双人格斗配对表。
- **确定性 3D 运动编排与质检引擎**：
  - 采用 David Bollo（GDC 2018）纯 NumPy 非过冲五次惯性化（Quintic Inertialization）衔接节拍切换。
  - 支持立方体道具静态障碍、可站立高台与动态交互（`attach_socket` / `impulse` / `keyframe`）。
  - 内置运动学与运镜 QA（四元数半球连续化消除翻转、肢体 `JERK_SPIKE` 抖动告警、穿模与 180° 轴线检查），且**手动摆骨覆盖（`manual_pose_overrides`）与路径锁（`locks`）严格在自动 QA 之后生效**，绝不被自动流程静默改写。
- **极薄状态同步型 Three.js 工作室**：Python 后端作为唯一真相源，通过自研二进制 `VRF1` WebSocket 协议实时推送逐帧姿态、道具与相机缓冲；前端聚焦 Stage / Move / Shoot / Export 四阶段交互、Gizmo 拖放与局部摆骨、Bezier 相机曲线及 Undo/Redo。
- **浏览器端 WebCodecs 多通道 H.264 导出**：基于 Mediabunny + WebCodecs 硬件加速，在单次任务中导出最多 10 种参考通道，全部产物自动归集到同一个 `exports/<job_id>/` 目录。
- **6 工具事务型 MCP Server**：提供标准 JSON-RPC 2.0 `stdio` MCP 服务，支持在线代理（与浏览器实时同步）与离线直编两种模式，方便外部 AI Agent 协同编排镜头。

---

## 系统架构

```mermaid
flowchart LR
    Prompt["文本提示词 / 自然语言指令"] --> LLM["LLM Director Planner\n(config.yaml)"]
    MotionSrc["离线动作库\n.npz / .bvh / .glb / .gltf"] --> Ingest["流式并行入库管线\nvref22 + SQLite FTS5"]
    LLM --> Engine["Python 核心引擎 (单一真相源)\nBollo 惯性化 · 道具物理 · 运动学/运镜 QA"]
    Ingest --> Engine
    MCP["外部 AI Agent\n(6-Tool MCP stdio)"] <--> Engine
    Engine <-->|"REST API + VRF1 二进制 WS"| Studio["Three.js Studio\nStage · Move · Shoot · Export"]
    Studio -->|"WebCodecs H.264"| Outputs["参考导出包\nMP4 · Depth · Normal · Mask · Pose2D · Camera · OTIO"]
```

### 目录结构

```text
VideoRef3D/
├── assets/
│   ├── mannequins/          # 4 套预制白模：kimodo-soma77.glb, Xbot.glb, ue5-manny.glb, soma-robot.glb
│   ├── rig_profiles/        # 7 套骨架映射：soma77, soma22, mixamo, ue5, biped, smplx, unity_humanoid
│   └── motion_data/         # (已 gitignore) 用户本地离线动作源目录（如 soma77_v1 .npz 集合）
├── backend/
│   ├── pyproject.toml       # Python 3.12 包配置与 videoref3d CLI 入口
│   ├── src/videoref3d/
│   │   ├── schema/          # ProjectState / PatchOp / Locks Pydantic 模型
│   │   ├── llm/             # config.yaml 加载、多厂商 Provider、导演规划与补丁
│   │   ├── motions/         # vref22 骨架、四元数运算、SQLite FTS5 + 向量检索
│   │   ├── ingest/          # 原生提取器、中文/规则标注、多进程流式入库与格斗配对
│   │   ├── engine/          # 编排编译器、Bollo 惯性化、道具轨迹、QA 与项目会话
│   │   ├── protocol/        # VRF1 二进制逐帧序列化协议
│   │   ├── api/             # FastAPI REST + WebSocket 服务
│   │   ├── mcp/             # 6 工具 JSON-RPC 2.0 stdio MCP 服务
│   │   └── cli.py           # videoref3d 命令行入口
│   └── tests/               # pytest 单元与端到端测试套件
├── frontend/                # React 19 + TypeScript + Three.js 0.174 + Mediabunny Studio
├── scripts/
│   └── pack_soma77_glb.py   # 将 Kimodo SOMA-77 skin_standard.npz 打包为 glTF 2.0 GLB
├── docs/superpowers/        # 架构设计文档与实施计划
├── config.example.yaml      # LLM 配置模板（复制为 config.yaml 使用）
├── motion_lib/              # (运行时生成，已 gitignore) 规范化动作库与 index.sqlite
├── projects/                # (运行时生成，已 gitignore) 项目工程文件 (*.vref.json)
└── exports/                 # (运行时生成，已 gitignore) 导出的 MP4 与元数据目录
```

---

## 环境要求

- **Python**：`3.12`（`>=3.12, <3.13`），推荐使用 `uv` 管理虚拟环境。
- **Node.js & 包管理器**：Node.js 20+ 与 `pnpm`。
- **浏览器**：支持 WebCodecs `VideoEncoder` 与 WebGL2 的现代浏览器（Chrome / Edge，推荐开启硬件 GPU 加速）。
- **无外部 3D 软件依赖**：无需安装 Blender、Maya 或 FBX2glTF。

---

## 快速开始

### 1. 安装后端与前端依赖

```bash
# 安装 Python 后端（包含开发与测试依赖）
cd backend
uv sync --extra dev
cd ..

# 安装前端工作室依赖
pnpm --dir frontend install
```

> 后续命令中可使用 `backend/.venv/bin/videoref3d`（或激活 `source backend/.venv/bin/activate` 后直接运行 `videoref3d`）。

### 2. 配置 LLM（`config.yaml`）

复制根目录模板文件为 `config.yaml`（该文件已加入 `.gitignore`，切勿提交到仓库）：

```bash
cp config.example.yaml config.yaml
chmod 600 config.yaml
```

`config.yaml` 支持多模型配置列表，并支持 **`${ENV_VAR}` 占位符**或**裸环境变量名**解析密钥，未设置环境变量的条目仅输出 warning，不会阻断同文件中其他已配置模型：

```yaml
- llm_model: deepseek-flash
  llm_base_url: https://api.deepseek.com/
  llm_auth_token: ${DEEPSEEK_TOKEN}
  llm_type: openai_completion      # 支持 openai_completion / openai_response / anthropic_message
  max_output_tokens: 4096
  thinking: none                   # 可选 none / minimal / low / medium / high / xhigh / max

- llm_model: claude-sonnet-5-5,claude-opus-5-5
  llm_base_url: https://api.anthropic.com
  llm_auth_token: ${CLAUDE_TOKEN}
  llm_type: anthropic_message

- llm_model: gpt-5-mini,gpt-5-nano
  llm_base_url: https://api.openai.com
  llm_auth_token: ${GPT_TOKEN}
  llm_type: openai_response
```

### 3. 初始化动作库

先写入内置的 24 条起步动作（Xbot 动作 + 近身格斗关键姿态原语及 5 组格斗配对，幂等可重复执行）：

```bash
backend/.venv/bin/videoref3d init-starters --lib motion_lib --assets assets
```

如果你本地已有离线动作目录（例如 `assets/motion_data/` 下的 `soma77_v1 .npz`、`.bvh` 或 `.glb`/`.gltf`），可执行并行流式入库：

```bash
# 先检查原生格式与 7 套 rig_profiles 是否就绪
backend/.venv/bin/videoref3d ingest --check

# 4 进程并行流式入库（默认跳过 1 帧静态 pose，支持基于 SHA-256 增量去重）
backend/.venv/bin/videoref3d ingest assets/motion_data --lib motion_lib --workers 4
```

### 4. 启动服务并打开工作室

**开发模式（前后端热更新，推荐）：**

```bash
# 终端 1：启动 FastAPI + WebSocket 后端（默认监听 0.0.0.0:8765）
backend/.venv/bin/videoref3d serve --workspace . --host 0.0.0.0 --port 8765

# 终端 2：启动 Vite 前端（默认监听 0.0.0.0:5173，自动将 /api 与 /ws 代理至 127.0.0.1:8765）
pnpm --dir frontend dev
```

打开浏览器访问 `http://127.0.0.1:5173` 即可进入 VideoRef3D Studio。

**生产单端口模式（构建前端静态资源后由后端直接托管）：**

```bash
pnpm --dir frontend build
backend/.venv/bin/videoref3d serve --workspace . --host 0.0.0.0 --port 8765
```

> **远程开发机 / VM 提示**：若后端运行在无 GPU 的 Linux VM（如 Lima）中，可保持 `--host 0.0.0.0` 监听并通过宿主机转发端口在本地 GPU Chrome 中访问 `http://127.0.0.1:5173`，即可直接调用宿主机 GPU 完成 WebGL 渲染与 WebCodecs H.264 硬件编码导出。

---

## 使用指南

### Web 工作室四阶段工作流

界面顶部提供 **Stage / Move / Shoot / Export** 四个工作阶段（支持数字键 `1`–`4` 快速切换）：

1. **Stage（布景与选模）**：选择或新建项目，配置角色分色白模（`kimodo-soma77`、`Xbot`、`ue5-manny`、`soma-robot`）、体型缩放与初始站位；添加立方体道具并设定其属性（静态障碍、可站立高台或动态交互物体）。
2. **Move（动作编排与摆姿）**：
   - 在导演提示词栏输入中文或英文分镜描述（如“10 秒双人近身拳脚格斗，红方高鞭腿击飞木箱，蓝方格挡反击，三机位切换”），一键调用 LLM 生成完整动作与运镜计划。
   - 使用自然语言微调框对局部节拍、角色位置或镜头进行增量 Patch 修改，或打开 **Motion Library**（支持中英文关键词检索 `.npz / .bvh / .glb` 片段与双人配对格斗动作）直接替换节拍动作。
   - 选中角色关节可通过 Gizmo 手动摆姿（写入 `manual_pose_overrides`，严格保留在自动 QA 之后），并对满意的节拍、道具或机位加锁（`Locks`）防止后续 LLM 修改覆盖。
3. **Shoot（运镜与时间轴）**：编排多镜头切换（Cut）、推拉摇移与环绕轨迹（Bezier 相机路径）、调整焦段与景别；在底部时间轴逐帧预览并查看 QA 面板中的穿模、`JERK_SPIKE` 抖动及 180° 轴线告警。
4. **Export（多通道渲染导出）**：勾选所需导出通道、分辨率（默认 `1280x720` @ `24fps`）与码率，点击导出后浏览器通过 WebCodecs 逐通道硬件编码并自动上传至服务器 `exports/<job_id>/` 目录。

#### 常用快捷键

| 快捷键 | 功能 |
| :--- | :--- |
| `Space` | 播放 / 暂停时间轴 |
| `←` / `→` | 上一帧 / 下一帧（按住 `Shift` 步进 `±10` 帧） |
| `W` / `E` / `R` | 切换 Gizmo 模式：平移 / 旋转 / 缩放 |
| `F` | 视角聚焦当前场景 |
| `1` / `2` / `3` / `4` | 切换工作阶段：Stage / Move / Shoot / Export |
| `Ctrl/Cmd + Z` | 撤销（`Shift` 或 `Ctrl/Cmd + Y` 重做） |

---

### CLI 命令行参考

所有子命令均通过 `videoref3d <subcommand>` 调用（位于 `backend/.venv/bin/videoref3d`）：

| 子命令 | 用途 | 常用参数 |
| :--- | :--- | :--- |
| `serve` | 启动 FastAPI REST + WebSocket 服务 | `--host 0.0.0.0` `--port 8765` `--workspace .` `--config config.yaml` `--no-init-starters` |
| `init-starters` | 幂等写入 24 条起步动作与 5 组配对 | `--lib motion_lib` `--assets assets` |
| `ingest` | 离线批量入库 `.npz`/`.bvh`/`.glb`/`.gltf` | `<source_dir>` `--lib motion_lib` `--workers 4` `--precision fp16\|fp32` `--pair-rules auto\|manual\|none` `--pairs-yaml <file>` `--include-poses` `--force` `--check` |
| `caption` | 为动作库生成规则或 LLM 批量双语描述 | `--lib motion_lib` `--mode rule\|llm` `--model <name>` `--config config.yaml` `--batch-size 50` |
| `mcp` | 启动 6 工具 JSON-RPC 2.0 `stdio` MCP 服务 | `--server http://127.0.0.1:8765` `--project <id>` `--offline <project.vref.json>` `--lib motion_lib` |
| `pack-mannequin` | 将 SOMA-77 `skin_standard.npz` 打包为 GLB | `--npz assets/mannequins/kimodo_soma77/skin_standard.npz` `--out assets/mannequins/kimodo-soma77.glb` |

#### 离线动作库入库说明

- **支持格式**：`.npz`（优先兼容含 `local_rot_xyzw`、`metadata_json`、`foot_contacts` 的 `soma77_v1`，以及标准 Kimodo / SMPL-X `.npz`）、`.bvh`、`.glb`、`.gltf`。目录中混入的 `.fbx` 文件会被静默跳过并统计在 `skipped_unsupported` 中，不影响同目录其他文件入库。
- **静态 Pose 过滤**：默认跳过 `is_pose=true` 或帧数 `< 2` 的静态姿态文件（计入 `skipped_poses`）；如需全部导入，传入 `--include-poses`。
- **内置骨架配置（`assets/rig_profiles/`）**：自动识别并重定向 `soma77`、`soma22`、`mixamo`、`ue5`、`biped`、`smplx`、`unity_humanoid` 七类骨架至统一 `vref22`。
- **增量去重**：基于文件 SHA-256 预检跳过已入库文件；如需全量覆盖重算，传入 `--force`。

---

### 导出通道一览

在工作室 Export 面板或 MCP `trigger_export` 中可按需组合以下 10 种导出通道：

| 通道名 | 输出文件 | 说明与下游用途 |
| :--- | :--- | :--- |
| `color_clay` | `color_clay.mp4` | 默认主参考视频：分色人物白模 + 立方体道具（H.264 High MP4） |
| `true_grey` | `true_grey.mp4` | 统一中性灰模通道，去除分色干扰（H.264 MP4） |
| `depth` | `depth.mp4` + `depth_meta.json` | 归一化反深度图与量化范围元数据，适合 Depth ControlNet / V2V |
| `normal` | `normal.mp4` | 视图空间法线通道，适合 Normal ControlNet |
| `id_mask` | `id_mask.mp4` + `id_mask_meta.json` | 角色与道具实例分割色块及 ID 颜色映射表 |
| `pose_2d` | `pose_2d.mp4` + `pose_2d.json` | 屏幕空间 2D 骨骼渲染视频与逐帧关键点 JSON |
| `camera_json` | `camera.json` | 逐帧相机外参、FOV、位置与目标点，用于相机控制视频模型 |
| `storyboard` | `storyboard.png` | 关键帧网格故事板预览图 |
| `cuts_otio` | `cuts.otio` | OpenTimelineIO 剪辑时间线，可导入剪辑软件核对镜头切点 |
| `project_json` | `project.vref.json` | 当前项目的完整可复现状态快照 |

---

### MCP Server 集成（外部 AI Agent 协同）

VideoRef3D 内置严格事务型的 6 工具 MCP Server，支持两种运行模式：

1. **在线代理模式（默认）**：连接到正在运行的 `videoref3d serve`，与浏览器实时共享项目会话、Undo/Redo 栈、乐观锁 `rev` 及 WebSocket 画面广播。
2. **离线直编模式（`--offline`）**：不启动 HTTP 服务，直接对本地 `.vref.json` 工程文件执行读写、锁检查与 QA 验证。

MCP 客户端配置示例（以在线代理模式为例，请将 `/path/to/VideoRef3D` 替换为本地仓库绝对路径）：

```json
{
  "mcpServers": {
    "videoref3d": {
      "command": "/path/to/VideoRef3D/backend/.venv/bin/videoref3d",
      "args": ["mcp", "--server", "http://127.0.0.1:8765"]
    }
  }
}
```

#### 暴露的 6 个 MCP 工具

| 工具名 | 作用 |
| :--- | :--- |
| `get_state` | 读取项目状态（支持 `scope`: `summary` / `full` / `qa` 及按实体 `ids` 过滤） |
| `apply_patch` | 原子化应用 `PatchOp` 变更，遵守 `base_rev` 乐观锁与路径锁，返回空间 Diff 与 QA 摘要 |
| `search_clips` | 中英文检索本地 `vref22` 动作库（支持类别过滤与双人 `paired` 格斗优先） |
| `validate` | 对全片或指定帧区间执行只读运动学与运镜 QA 验证 |
| `set_lock` | 按点分路径（如 `beat.b1`、`stage.prop.crate_1`）锁定或解锁实体，防止 LLM 误改 |
| `trigger_export` | 向已连接的浏览器视口派发多通道 WebCodecs 导出任务（离线或无浏览器连接时明确返回状态提示） |

---

### 核心 REST API 与 WebSocket

后端服务默认监听 `http://127.0.0.1:8765`，主要端点如下：

- **健康检查与配置**：`GET /api/health`、`GET/PUT /api/settings`、`GET /api/assets/rig-profiles`
- **项目管理**：`GET/POST /api/projects`、`GET/PUT/DELETE /api/projects/{project_id}`
- **LLM 规划与编排**：`POST /api/projects/{project_id}/llm/plan`、`POST /api/projects/{project_id}/llm/patch`
- **编辑、锁与验证**：`POST /api/projects/{project_id}/command`、`POST .../undo`、`POST .../redo`、`POST .../locks`、`POST .../validate`
- **动作检索**：`GET /api/motions/search`、`GET /api/motions/missing`
- **导出协作**：`GET /api/projects/{project_id}/export-meta`、`POST /api/projects/{project_id}/export-request`、`GET /api/exports/{job_id}`、`POST /api/exports/{job_id}/upload`
- **实时二进制帧流**：`WS /ws/session/{project_id}`（推送 `VRF1` 二进制逐帧姿态与相机数据）

---

## 开发测试与实测参考指标

### 运行本地测试与静态检查

```bash
# 后端单元测试（67 个用例）
PYTHONPATH=backend/src:scripts backend/.venv/bin/pytest backend/tests -q

# 后端代码风格检查
backend/.venv/bin/ruff check backend/src backend/tests scripts

# 前端单元测试（23 个用例）与 TypeScript / Vite 构建
pnpm --dir frontend test
pnpm --dir frontend build
```

### 真实环境实测基线（参考）

以下数据来自本机真实环境验证（Linux aarch64 VM 后端 + Apple M5 Max Chrome 158 宿主机 GPU 导出 + `deepseek-flash`）：

- **全量 `.npz` 流式并行入库**：7,169 个 `soma77_v1` 文件（`--workers 4`）耗时 **42.76s**，子进程峰值内存 **189.0 MB**，入库 **6,892** 条动作（跳过 277 条静态 pose，0 报错），SQLite + 压缩动作库共约 **266 MB**。
- **混合语义检索（6,916 条动作库）**：中英文格斗查询中位耗时 **1.34 ms**，**p95 = 2.01 ms**。
- **真实 LLM 镜头规划（`deepseek-flash`，10 秒 240 帧双人格斗 + 动态木箱）**：Prompt Cache 命中率 **88.9%–96%**，单次规划约 **10.5s–23.7s**，局部微调 Patch 约 **4.0s**。
- **GPU WebCodecs H.264 MP4 导出（1280×720 @ 24fps, 240 帧）**：单路 `color_clay.mp4` 约 **2.07s**；6 路联合导出（`color_clay` / `true_grey` / `depth` / `id_mask` / `camera_json` / `cuts_otio`，共 8 文件）总耗时 **8.8s**，导出 MP4 经 `ffprobe` 校验为标准 `H.264 High / yuv420p / 24fps / 10.0s`。

---

## 安全与排错注意事项

- **密钥隔离**：所有 API Key 仅存放于根目录 `config.yaml` 或环境变量中，API 返回的配置信息会自动脱敏，严禁将 `config.yaml`、`assets/motion_data/` 或 `motion_lib/` 提交至版本库。
- **安全反序列化**：后端全部 `.npz` 读取均强制启用 `allow_pickle=False`，并会对异常或非字典结构的 `metadata_json` 自动降级回退至文件名规则标注。
- **导出编码器不可用**：若浏览器提示 WebCodecs 不可用，请确认使用桌面版 Chrome / Edge 并通过 `http://127.0.0.1` 或 HTTPS 访问（非安全源上下文下浏览器会禁用 `VideoEncoder`）。
- **设计文档**：更多底层协议与算法设计详见 [主架构设计文档](docs/superpowers/specs/2026-12-06-videoref3d-design.md) 与 [NPZ-First 与运动平滑增量设计](docs/superpowers/specs/2026-12-07-npz-first-and-motion-polish-design.md)。
