# VideoRef3D 技术设计文档（方案 A：Python 单一真相源 + Three.js 交互工作室）

- **日期**：`2026-12-06`
- **状态**：待你审阅批准（Builder Check 已完成并合入修订）
- **项目性质**：个人项目（本地部署，暂不做商业闭源/多租户 SaaS）
- **参考调研报告**：会话产物 `video_previs_3d_research_report.md`

---

## 1. 意图与背景（Intent & Why）

VideoRef3D 是一个 **纯文本驱动的 3D 白模动画预演工作台**：用户仅输入一句文生视频提示词，由低成本、快速的文本大模型编译为结构化导演 DSL，驱动本地 3D 引擎快速生成 **预制分色人物白模 + 立方体简化道具 + 多运镜** 的动画视频（MP4 及可选深度/灰模/ID Mask 等辅助通道），用于解决当前文生视频模型在 **人物站位编排、激烈近身打斗、复杂运镜** 上失控的问题。

系统蓝本参考 **CozyClay** 的四阶段浏览器预演工作流（Stage / Move / Shoot / Export）、动作质检与客户端 WebCodecs 导出体验，同时吸收 **Blockout**（Scene/Shot 解耦、确定性 `state(t)`、多运镜预设）、**Kunpeng Director**（24fps 整数帧、稳定 ID/身份色、显式人工 `Locks`）与 **Forma**（极简事务型 MCP、紧凑声明式指令）的工程设计。

**为什么用 Python 重写全部核心代码**：后续需要持续扩充的动作生成与物理生态——`Kimodo`、`Interact2Ar`、`Text2Interact`、`SMPL-X`、`ProtoMotions`、语义检索及数千个 `.fbx` 动作库的离线批量入库与清洗——几乎全部位于 Python 生态。将核心引擎统一用 Python 重写，可以避免跨语言重复建模，让未来接入任意 AI 动作模型或物理仿真器都只是增加一个 Python 插件模块。

---

## 2. 目标、非目标与反目标

### 2.1 目标（Goals）

1. **V1 黄金切片（Hero Slice）**：稳定打穿 **「2 个近身拳脚格斗人物 + 1–3 个立方体箱子 + 10 秒（240 帧 @ 24 FPS）多运镜」**，从纯文本提示词到导出白模 MP4 全流程跑通。
2. **低成本、快响应与在线零 GPU**：在线链路仅运行「快速 LLM（DeepSeek / Gemini / GPT / Claude 可切换）→ 本地动作检索与混合 → 确定性运动学 QA → Three.js 渲染」，不依赖在线 GPU 扩散推理。
3. **混合起步 + 面向数千 FBX 动作库的可扩展底座**：Day 1 无外部 FBX 也能用内置基础动画与 Python 关键姿态原语跑通测试；同时首版即落地支持 **3,000–10,000+ `.fbx` 动作文件**（含单人及双人成对同步片段）的离线批量入库、重定向、二进制压缩存储与本地混合检索管线。
4. **完整人机协同 3D 工作室（对齐 CozyClay 交互）**：既能纯文本一键生成，也能在宿主机 GPU 浏览器里手动拖放立方体/站位（Gizmo）、逐关节摆姿关键帧、编辑 Bezier 相机曲线、锁定局部决策（`Locks`）、单步 Undo/Redo，并支持按 `beat_id` 局部重算脏轨道与外部 Agent MCP 控制。
5. **终点收口到通用参考视频**：不绑定任何固定下游视频生成模型 API，稳定输出色标白模 MP4，并按需勾选导出中性 50% 灰模、归一化逆深度、法线、平色 ID Mask、3D 直投 2D 骨架及 `camera.json`。

### 2.2 非目标（Non-Goals）

- 不做面部表情、口型、眼动与 Blendshape。
- 不做复杂光线色彩、阴影烘焙、PBR 贴图与人物服饰/毛发细节。
- 不做高精度场景美术资产（所有场景物件均简化为带语义标签与尺寸的立方体 OBB）。
- 不对接特定闭源/开源视频生成平台的在线生视频 API。
- 不在 V1 做兵器/布料/破碎仿真、复杂非平地地形、多人群戏（`>4` 人）或多用户 SaaS 鉴权。

### 2.3 反目标（Anti-Goals / 硬性禁令）

- **禁止让低成本 LLM 自由编写 3D 脚本或输出逐帧骨骼旋转角**（只输出紧凑强类型 Shot DSL）。
- **禁止将数千个动作库名称塞入 LLM System Prompt**（严防上下文膨胀与费用飙升）。
- **禁止在线运行时直接解析 `.fbx` 文件**（`.fbx` 必须在离线入库阶段转为规范二进制 `.vrefclip.npz`）。
- **禁止在 Python 与前端 JS 维护两套动画混合 / IK / 相机数学求值器**（防视口与 QA 漂移）。
- **禁止缩放白模身高时不按比例缩放 root translation**（严防滑步）。
- **禁止渲染纯平无轮廓色块（flat unlit）作为主白模视频**（无朝向/自遮挡线索会导致快动作前后翻转）。
- **禁止硬搬 `CozyClay`（`AGPL-3.0`）或 `Forma`（`GPL-3.0`）源码**（所有代码以洁净室思路用 Python/TS 独立编写）。

---

## 3. 环境拓扑与已核验白模资产

### 3.1 硬件与运行拓扑

- **开发与后端运行机（`lima-ai-vm`）**：Ubuntu Linux `aarch64`，已安装 `node v24.22.3`、`pnpm 11.28.13`、`uv`（`/home/dfbb.guest/.local/bin/uv`）、系统 `python3 3.14.4`、`/usr/bin/google-chrome`。**无 `/dev/dri` GPU 透传、未安装 `ffmpeg`/`ffprobe`、未安装 `blender`**。
  - *【默认拍板】*：Python 后端使用 `uv` 锁定 **Python `3.12`** 虚拟环境（避开 Python 3.14 下部分科学计算与未来 PyTorch/Kimodo wheel 缺失风险）。
- **宿主机 Mac（`ssh dfbb@mac-host`）**：运行 GPU 加速浏览器，直接访问 VM 暴露的 HTTP/WebSocket 端口（`127.0.0.1` Lima 自动端口转发或局域网端口），承载 Three.js 实时 60fps 渲染与 **浏览器端 WebCodecs（`Mediabunny`）MP4 硬编导出**。
- **离线 FBX 解码位置**：`/Sites/tmp/VideoRef3D` 为 VM 与宿主机共享目录（Mac 侧对应 `/Users/dfbb/Sites/tmp/VideoRef3D`，支持通过参数配置路径映射）。`mac-host` **已安装 Blender**；离线批量解析 `.fbx` 默认通过 `--extractor blender-ssh` 经 `ssh dfbb@mac-host` 调用 `blender --background --python` 执行（兼容 FBX 6.1–7.7 全部二进制版本），并兼容 `FBX2glTF` 备选。

### 3.2 已下载并核验的参考白模资产（`assets/mannequins/`）

| 文件路径（相对项目根） | 大小 | 格式 / 许可 | 骨架与网格实测规格 | 关键注意事项 | 在系统中的角色 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `assets/mannequins/kimodo_soma77/skin_standard.npz` + `somaskel77_standard_tpose.bvh` | `519 KB` + `16 KB` | NVIDIA 官方 Kimodo (`Apache-2.0`) | `18,056` 顶点、`36,108` 三角面、**77 关节** LBS 蒙皮（8 权重/顶点）、`Y ∈ [-0.0026, 1.7579]`（身高 **`1.7605 m`**） | 原始为 `.npz`，M1 需经打包脚本转成 `kimodo-soma77.glb`（取 top-4 归一化权重或 8 权重双属性）供 Three.js 加载 | **默认主白模（与 Kimodo 零重定向）** |
| `assets/mannequins/Xbot.glb` | `2.79 MiB` | Three.js 官方 Mixamo 示例 | 单蒙皮 **67 关节**（`mixamorig:*`，含手指）、2 材质（`Beta_Joints_MAT` + 躯干）、自带 **7 条基础动画**（`idle/walk/run/sneak_pose/sad_pose/agree/headShake`） | 原始网格 `Y` 跨度 `1.809`，但根 `Armature` 节点带 **`scale = [0.01, 0.01, 0.01]`**（cm→m），提取与驱动 root 位移必须归一化 | **Mixamo 生态主力白模 + Day 1 动画来源** |
| `assets/mannequins/ue5-manny.glb` | `4.97 MiB` | `MazenVR/kimodo-rigs` (`CC-BY-4.0`) | 单蒙皮 **80 关节**（UE5 Mannequin）、1 材质、身高 **`1.805 m`** | 关节名带 Sketchfab 导出数字后缀（如 `pelvis_78`、`spine_01_61`），映射表需支持正则去后缀 | **UE5 体型白模（适合壮硕/写实比例对照）** |
| `assets/mannequins/soma-robot.glb` | `1.14 MiB` | `MazenVR/kimodo-rigs` (`CC-BY-4.0`) | **22 刚体节点**、无蒙皮权重、节点名直对 SOMA 核心 22 骨 | 无变形开销，刚体局部原点各自独立，驱动时直接写节点世界/局部变换 | **超轻量调试白模 / SOMA-22 基准对照** |

---

## 4. 候选架构方案与选型结论

*（已排除两项与硬约束冲突的方案：纯无头 `Blender/PyRender` 无法提供 Three.js 浏览器交互；纯 JS/TS 重写违背 Python 生态扩充目标。）*

| 方案 | 核心思路 | 主要权衡 | 结论 |
| :--- | :--- | :--- | :---: |
| **方案 A：Python 单一真相源 + 薄同步型 Three.js Studio** | 全部领域状态、LLM 规划、动作库检索与混合、IK/碰撞 QA、相机样条、脏轨道缓存、Undo/Locks 事务与 MCP 全在 **Python**；宿主机浏览器跑 **Vite + TS + Three.js**，经 WebSocket 二进制 `Float32Array` 接收预求值帧并承载 Gizmo / 摆骨 / Bezier UI 与 WebCodecs 导出；拖拽结束或节流发轻量 patch 回 Python 重算脏轨道。 | **守住“~90% 核心在 Python、唯一真相源零漂移”**，未来接入 `Kimodo` / `Interact2Ar` / `ProtoMotions` 只改 Python；代价是需维护聚焦 UI/渲染的 TS 前端壳，拖拽后增量重算经本机 loopback WS 往返（约 5–20 ms）。 | **已选定** |
| **方案 B：Python 权威 + 前后端双端求值** | Python 负责 LLM/入库/离线 QA；前端额外实现一份 JS 版 `state(t)` 动作混合、Two-Bone IK 与 Bezier 求值器，拖拽 0ms 本地算。 | 极端重度手调零延迟；但 **Python 与 TS 维护两套动画数学**，极易出现视口落脚点与 QA 判定漂移，开发与调试成本近乎翻倍。 | 否决 |
| **方案 C：纯 Python Web UI 包壳（`NiceGUI` / `Viser`）** | 不建独立前端，用 Python UI 框架封装 Three.js 组件。 | 起步文件最少；但面对 24fps 多轨时间轴、Bezier 相机手柄、逐关节 Gizmo、MRT 多通道与 WebCodecs 客户端导出时迅速撞上封装天花板，被迫写大量难维护内联 JS 补丁。 | 否决 |

---

## 5. 系统总体架构与全局约定

### 5.1 架构图（离线资产面 + 在线工作室面）

```mermaid
flowchart TD
    subgraph OFF["离线资产入库面 (Python CLI)"]
        FBX["数千 FBX 动作库"] --> EXT["可插拔提取器 (Blender headless / SSH mac-host / FBX2glTF)"]
        OTH["BVH / GLB / Kimodo NPZ / Interact2Ar SMPL-X"] --> NAT["原生 Python 读取器"]
        EXT --> NORM["规范化管线: 骨架识别 -> cm/m归一化 -> 24fps SLERP -> T-Pose delta重定向"]
        NAT --> NORM
        NORM --> FEAT["自动特征提取: 脚触地 / 打击帧候选 / 位移 / 循环 / 成对打斗分组"]
        FEAT --> CLIP[("motion_lib/clips/*.vrefclip.npz")]
        FEAT --> CAP["自动标注入库 (命名规则 + 可选廉价批处理 LLM 中英双语标签)"]
        CAP --> DB[("motion_lib/index.sqlite (FTS5 + 元数据 + missing_clips)")]
        CAP --> VEC[("motion_lib/embeddings.npy (float16 归一化向量)")]
    end

    subgraph ON["在线 Python 核心服务 (FastAPI + WS + MCP, lima-ai-vm)"]
        PROMPT["纯文本 Prompt / 局部修改指令"] --> LLM["模型无关 LLM 规划器 (Structured Output, 最多1次自动修复)"]
        LLM --> TX["事务命令栈 (Command / Undo-Redo / Locks / 脏轨道判定)"]
        MCP["6工具事务型 MCP Server (stdio/SSE)"] --> TX
        TX --> RET["两阶段本地混合检索器 (FTS5 + NumPy余弦 + 姿态衔接分, <20ms)"]
        DB --> RET
        VEC --> RET
        RET -->|"低置信度兜底"| MISS["写入 missing_clips 队列 + 占位动作"]
        RET --> COMP["运动学编译器: 布局求解 / 混合 / 成对锚定 / Hitstop顿帧"]
        CLIP --> COMP
        COMP --> QA["确定性 QA: 接地&脚锁IK / 比例Root缩放 / 接触对齐 / 胶囊-OBB碰撞 / 平衡"]
        QA --> CAM["受约束相机求解器: 30+预设 / Bezier曲线 / 180度轴线 / 遮挡射线"]
        CAM --> CACHE["脏轨道帧缓存 (Float32Array 打包)"]
    end

    subgraph WEB["宿主机 GPU 浏览器 (Vite + TS + Three.js, mac-host)"]
        VIEW["3D 视口 (Matcap粘土 + 朝向条 + Gizmo + 关节环 + PiP机位)"]
        TL["24fps 多轨时间轴 + Bezier曲线 + 锁帧 + Top-5候选用替换 + QA跳转"]
        EXP["WebCodecs (Mediabunny) 导出: color_clay / true_grey / depth / normal / id_mask / pose_2d / camera.json / otio"]
    end

    CACHE -->|"WS 二进制帧流 (~175KB全量 / ~22KB增量)"| VIEW
    VIEW -->|"WS JSON Command (Gizmo拖拽/摆骨/锁帧/换clip)"| TX
    TL -->|"WS JSON Command"| TX
    VIEW --> EXP
```

### 5.2 全局数学与坐标系约定（全链路唯一标准）

| 项 | 统一标准 | 说明 |
| :--- | :--- | :--- |
| **坐标系** | **右手系、Y-up、`+Z` 为角色默认正前方** | 与 Three.js / glTF 2.0 / SOMA 保持一致；Z-up 源资产（如 UE/Blender 导出）在入库期一次性旋转修正 |
| **长度单位** | **`1.0 = 1 米（m）`**，地面恒为 **`Y = 0`** | 厘米源（如 Mixamo `scale=0.01`）在入库与模型加载期归一化 |
| **时间与帧区间** | **`24 FPS` 整数帧**，区间统一为 **左闭右开 `[start, end)`** | `duration = end - start`；10 秒切片为 `[0, 240)`（帧索引 `0..239`）；杜绝浮点时间漂移与 off-by-one 误差 |
| **四元数存储顺序** | **单位四元数 `(x, y, z, w)`** | 与 Three.js `Quaternion` 及 `scipy.spatial.transform.Rotation` 完全一致，严禁混用 `wxyz` |
| **角度单位** | JSON DSL 对外用 **角度（`deg`）**，内部计算用 **弧度（`rad`）** | 降低 LLM 与人工阅读心智负担 |
| **默认确定性** | 显式 `seed: int` 驱动所有默认补全与 handheld Perlin 噪声 | 同份 `project.vref.json` 任意时刻重算结果字节级一致 |

---

## 6. 核心数据契约：Project Model、Shot DSL 与锁机制

### 6.1 两层分离：LLM Shot DSL vs Resolved Project State

1. **LLM Shot DSL（紧凑输入/生成契约，单镜约 600–1,200 tokens）**：
   - LLM **只输出相对空间关系、语义动作意图、接触配对与运镜预设**，不填具体 `clip_id`（除非用户显式指定）与绝对骨骼角。
   - 示例片段（单人 / 双人成对动作意图）：
     ```json
     {
       "id": "b2_clash",
       "frames": [48, 108],
       "mode": "paired",
       "attacker": "A",
       "defender": "B",
       "category": "combat_kick_block",
       "query": "flying side kick blocked by raised forearm with step back",
       "tags": ["kick", "block", "high", "intense"],
       "contact": { "hit_frame": 66, "bone_a": "RightFoot", "bone_b": "LeftForeArm", "hitstop_frames": 3, "impulse_shake": 0.35 }
     }
     ```
2. **Resolved Project State（`project.vref.json`，本地唯一持久化文件）**：
   - 顶层字段：`schema_version`、`rev`（单调递增乐观锁版本号）、`seed`、`fps`（默认 `24`）、`duration_frames`、`source_prompt`、`stage`（立方体 `props[]`，支持 `static` 静态障碍/可站立高台 与 `dynamic` 动态可移动模式：`prop_events[]` 覆盖 `attach_socket` 搬起/手持、`impulse` 踢飞/推倒滑行翻滚、与 `keyframe` 手动位姿关键帧）、`cast`（`actors[]`：稳定 `id`、`name`、`color`、`mannequin_id`、`height_m`、`spawn`）、`beats[]`（含 `resolution`: `{clip_id, pair_id, score, status: "matched"|"placeholder"|"manual", candidates_top5[], trim, speed}`）、`manual_pose_overrides[]`、`camera_rules`、`shots[]`、`camera_curves`、`locks[]`、`defaults_applied[]`（记录所有引擎自动补全的欠定字段，便于审阅与复现）。

### 6.2 显式人工锁（`Locks`）与手动摆姿覆盖层

借鉴 `kunpeng-director`，支持按路径粒度加锁：
- `stage.prop.<prop_id>`（锁死箱子位姿/尺寸）
- `cast.<actor_id>.spawn`（锁死出生点与朝向）
- `beat.<beat_id>` / `beat.<beat_id>.clip` / `beat.<beat_id>.frames`（锁死整条拍点、选中的动作或起止帧）
- `pose.<actor_id>.<joint>@<frame>`（锁死手动摆姿关键帧）
- `shot.<shot_id>`（锁死镜头预设/起止帧/Bezier 曲线）

**硬规则**：任何 LLM 局部重规划、动作重匹配或自动布局求解，若触及已锁路径，事务校验器直接**保留原值并在响应 `skipped_locked[]` 中显式汇报**。

**手动摆姿覆盖层（`manual_pose_overrides`）与优先级【已确认】**：M2 提供 **单关节 FK 旋转环 + `Hips` 根位移覆盖**（`{id, actor_id, frame, joint, mode: "additive"|"replace", quat_xyzw?, root_delta_xyz?, ease_in_frames: 4, ease_out_frames: 4}`；手/脚末端世界空间 IK pin 留作后续扩展）。**执行顺序明确为「手动覆盖在自动 QA 之后生效」**：编译器先完成动作混合与全部自动 QA（脚锁、接触对齐、碰撞推离），最后再按平滑窗（cubic ease）SLERP / 线性叠加手动关键帧——**绝对保留人工手调姿态不被静默改写**；随后再跑一遍**只读 QA 复检**，若手动姿态导致穿模或离地仅发出告警，绝不覆盖手调值。

### 6.3 事务命令栈与脏轨道增量重算

所有来源的修改（UI 拖拽松手、时间轴拖动、换 Top-5 候选、LLM 规划/局部 patch、MCP 调用）统一封装为原子 `Command`，进入 Python 事务管理器：
- **单步 Undo / Redo**：每次提交记录前后 JSON patch（上限 200 步，支持 Gizmo 连续拖动合并为单步 `coalesce_key`）。
- **脏轨道判定（Dirty-Track Invalidation）**：
  - 仅改 `shots` / `camera_curves` / `camera_rules` → **`dirty = {camera_only: True}`**，**零动作重算、零 QA 重跑**，`<10 ms` 返回新相机轨。
  - 仅改 `beat_id`（如换候选 clip、微调 `hitstop`）→ 仅重算 **该角色 + 其成对交互搭档 + 碰撞相交角色** 在 `[beat.start - blend_pad, next_beat_tail)` 内的帧区间，若涉及 root-motion 累计位移则向下游延续到下一个锁定出生点或序列尾。
  - 仅改 `prop`（静态位姿/尺寸或 `prop_events` 动态事件）→ 重算 **受影响道具的逐帧位姿轨 + 碰撞/高台支撑 QA + 相机遮挡射线**。

---

## 7. 大规模预制 FBX 动作库与离线入库管线

针对后期 **3,000–10,000+ `.fbx` 动作文件** 的核心约束，动作库从第一版起按**“离线编译 + 规范二进制 + 本地双路检索”**设计。

### 7.1 规范骨架（`vref22` + 可选 `fingers48`）与 Rig Profile

核心 22 关节直接对齐 **NVIDIA Kimodo `somaskel77` 非手指主干**（与 `soma-robot.glb` 1:1 同名）：

`Hips`, `Spine1`, `Spine2`, `Chest`, `Neck1`, `Head`, `LeftShoulder`, `LeftArm`, `LeftForeArm`, `LeftHand`, `RightShoulder`, `RightArm`, `RightForeArm`, `RightHand`, `LeftLeg`, `LeftShin`, `LeftFoot`, `LeftToeBase`, `RightLeg`, `RightShin`, `RightFoot`, `RightToeBase`

- **可选手指通道块（`fingers48`）**：当源 FBX / `Kimodo somaskel77` / `Interact2Ar SMPL-X` 含手指动画时，额外保存 48 关节（或标准 30 指节）四元数块；无手指动画的源自动回退到 **预设手势 pose（如 `fist` 握拳、`open` 摊掌、`relaxed` 自然放松）**——打斗场景默认拳脚拍点自动切 `fist`，零成本显著提升白模格斗观感！
- **Rig Profile 映射表（`assets/rig_profiles/*.json`）**：每套骨架声明正则/别名规则 + 源 Rest Pose 局部轴向校正。内置 `soma77`、`soma22`、`mixamo`、`ue5`（正则剥离 `_78` 等数字后缀）、`biped`（`Bip001*`）、`unity_humanoid`、`smplx`；未知骨架支持自动启发式匹配 + 导出待人工确认的映射模板 JSON。

### 7.2 离线批量入库 CLI（`videoref3d ingest`）

```text
videoref3d ingest <raw_fbx_dir> \
  --extractor blender-ssh|blender|fbx2gltf|native \
  --ssh-host dfbb@mac-host \
  --vm-root /Sites/tmp/VideoRef3D \
  --host-root /Users/dfbb/Sites/tmp/VideoRef3D \
  --workers 4 \
  --pair-rules auto
```
*(提供 `videoref3d ingest --check` 子命令，启动前自动探测 `mac-host` Blender 版本与共享目录路径映射是否一致。)*

1. **通用多 Take 支持与增量去重【已确认：按通用兼容】**：支持 **1 个 FBX 文件导出 N 个动作（多 Take / 多 Action 合包）**；增量去重主键为 **`(file_sha256, action_name, armature_index)`** 写入 `ingest_runs`，重复执行跳过未变更动作；单文件/单 Action 损坏隔离记录到 `ingest_errors` 不中断整批（支持断点续跑）。
2. **可插拔 FBX 提取与 Blender 跨版本兼容**：
   - `blender-ssh` / `blender`（首选）：调用 `scripts/extract_fbx_blender.py` 无头批处理，单次启动 Blender 进程连续导入 N 个 FBX（避免几千次冷启动！），自动映射 `--vm-root` ↔ `--host-root` 路径。脚本内置版本适配层，**同时兼容 Blender 3.6–4.3 旧版 `action.fcurves` 与 Blender 4.4+/5.x 分层 `Action / channelbags` API**。
   - `fbx2gltf`：轻量备选提取器。
   - `native`：纯 Python 直接解析 `.bvh`、`.glb`/`.gltf`、`Kimodo .npz`、`SMPL-X .npz`，无需 Blender。
3. **规范化、Root/In-Place 识别与 Rest-Pose Delta 重定向**：
   - 自动识别 `cm`/`m` 单位（核查根缩放如 `0.01` 及 Rest Pose 身高是否在 `[1.0, 2.3] m`）。
   - 轴向旋转至 `Y-up, +Z forward`；将原始任意 FPS（30/60/120）以四元数 SLERP + 线性位移重采样至 **24 FPS**。
   - 统一提取 **独立 `Root` 骨位移与 `Hips` 骨位移**（合并为规范水平+垂直 `root_pos`），并显式标注 `motion_type: "root_motion" | "in_place"`（水平净位移 `> 0.25 m` 判为 `root_motion`，否则为 `in_place` 原地/循环动作，供编译器按需合成位移曲线）。
   - 基于 **Rest-Pose 局部差值共轭变换** 将源关节旋转映射到规范 T-Pose 空间（针对多节脊柱如 UE5 `spine_01..05` 合并至 `Spine1/Spine2/Chest`，twist 辅助骨自动吸收至主骨 roll；输出端再反向按权重分配），并记录 `source_hip_height_m` 供在线 **按身高比例缩放 root 位移**。
4. **规范二进制存储（`motion_lib/clips/<prefix>/<clip_id>.vrefclip.npz`）**：
   - `local_rot_xyzw`: `(T, 22, 4)` `float16`（可选 `--precision fp32`）
   - `finger_rot_xyzw`: `(T, 30|48, 4)` `float16`（可选，无则省略）
   - `root_pos`: `(T, 3)` `float32`（第 0 帧 `XZ` 归零、朝向归零至 `+Z`）
   - `foot_contact`: `(T, 2)` `uint8`（左/右脚触地标记，由入库期脚踝高度 `< 0.12 m` 且速度 `< 0.15 m/s` 预计算）
   - `entry_feat` / `exit_feat`: `(22*3*2,)` `float16`（首/尾窗口规范化关节相对位置+速度，供 Motion Matching 连续性打分）
   - **存储体积实算**：`5,000` 个动作 × 平均 `4 秒`（`96` 帧）× 22 关节，仅占 **`~88 MB`（`float16`）** 或 **`~175 MB`（`float32`）**，单 clip 在线读取 `<1 ms`（热 clip 驻留 LRU 内存缓存）。
5. **自动运动学特征提取**：`duration_frames`、`is_root_motion`（水平净位移 `> 0.25 m`）、`displacement_xz`、`delta_yaw_deg`、`is_loopable`（首尾 `entry/exit` 距离低于阈值）、`has_airtime`（双脚同时离地 `>= 4` 帧）、**`strike_candidates[]`**（手腕/脚踝/小腿合速度峰值 + 急减速帧，用于格斗动作默认 `hit_frame`）、`quality_flags[]`（异常跳帧/严重穿地标记）。
6. **双人成对格斗自动分组（`clip_pairs`）**：
   - **单文件双骨架 FBX**：自动识别 2 个 Armature，直接保留两者相对出生变换 `(dx, dz, dyaw)` 并配对。
   - **双文件命名配对**：支持规则如 `*_atk/*_def`、`*_attacker/*_defender`、`*_hit/*_victim`、`*_p1/*_p2`、`*_A/*_B`，同时支持人工 `pairs.yaml` 覆盖清单。
   - **自动求接触点**：扫描双人最近末端骨距帧，写入建议 `hit_frame`、`bone_a`、`bone_b`、`min_dist_m`。
7. **离线双语自动标注（`videoref3d caption`）**：
   - 第一层（0 成本规则）：拆分目录名与文件名 token（如 `Combat/ATK_Karate_HighKick_R_RM_v2.fbx` → `category=combat_kick`, `limb=right_leg`, `height=high`, `root_motion=true`）。
   - 第二层（可选低价批处理 LLM）：按每批 50–100 条文件名+运动学特征调用 Flash 模型生成规范 `category`（映射至 ~16 个固定主类）、`tags[]`、`summary_zh`、`summary_en`（5,000 条全量标注估算仅 **~$0.10–$0.30**）。

### 7.3 SQLite 元数据与两阶段本地混合检索

- **索引存储**：
  - `motion_lib/index.sqlite`：含 `clips`、`clip_pairs`、`clips_fts`（**SQLite FTS5** 全文索引）、`missing_clips`（长尾缺失队列）、`ingest_runs`、`ingest_errors`。
  - `motion_lib/embeddings.npy`（可选）：`(N, D)` L2 归一化 `float16` 矩阵 + `embedding_ids.json`。对于 **`10,000 × 768`**，`embeddings @ query_vec` 在纯 NumPy CPU 上耗时 **`<2 ms`**，**无需引入 FAISS / Milvus / Qdrant**。
- **零外部模型退化与 Embedding 部署【默认拍板】**：
  - 默认模式为 **纯 FTS5 + 标签交集 + 运动学/姿态连续性打分**（零外部权重、零网络依赖，V1 开箱即用）。
  - 可选开启向量语义检索：`embedding_backend` 支持 **本地量化 ONNX 轻量多语模型**（CPU `aarch64` 跑，配 LRU query 缓存）或 **远程 Embedding API**（异步缓存）。Gate C 的 **`< 20 ms`** 明确统计 **本地索引查询耗时（FTS5 + NumPy 点积 + 重排）**，不含远程 API 公网 RTT 或首次冷加载模型耗时。
- **综合排序公式**（返回 **Top-5** 候选）：
  $$\text{score} = 0.45\,s_{\text{sem}} + 0.25\,s_{\text{fts/tag}} + 0.12\,s_{\text{dur}} + 0.08\,s_{\text{disp}} + 0.10\,s_{\text{pose\_cont}}$$
  （其中 $s_{\text{pose\_cont}}$ 计算上一拍 `exit_feat` 与当前候选 `entry_feat` 的相似度，自动优先衔接顺滑的招式；`mode == "paired"` 优先查 `clip_pairs`。）
- **长尾缺失 `missing_clip` 飞轮**：若 `top1.score < 0.35`（可配置），仍用最接近的占位动作（或内置 Python 关键姿态原语）渲染出片，不中断工作流；时间轴将该拍点标为 **琥珀色 `placeholder` 徽章**，并在 `missing_clips` 表累加 `count` 与建议的 `Kimodo` / `Interact2Ar` 离线生成提示词，闲时一键批处理回填。

### 7.4 混合起步内置资产（Day 1 零 FBX 可跑）

1. 自动从已下载的 `assets/mannequins/Xbot.glb` 提取 **7 条原生动画**（`idle / walk / run / sneak_pose / sad_pose / agree / headShake`）。
2. 内置 **~12 条纯 Python 关键姿态程序化原语**（`combat_guard`、`step_in`、`step_back`、`pair_jab_vs_parry`、`pair_cross_vs_stagger`、`pair_roundhouse_vs_block`、`pair_flying_kick_vs_block`、`pair_low_sweep_vs_hop`、`knockback_fall`、`getup`、`dodge_weave`、`sprint_stop`），专门覆盖自动化回归单测与占位兜底。

---

## 8. LLM 导演规划层与 `config.yaml` 契约

- **直接复用根目录 `config.yaml`【已确认】**：
  - 后端启动时读取项目根目录 `config.yaml`（**必须加入 `.gitignore`**，仓库内仅提交脱敏模板 `config.example.yaml`；任何 REST/WS 接口与日志**严禁回显或打印 `llm_auth_token`**）。
  - 严格兼容现有顶层 YAML 列表结构与字段名：
    - `llm_model`：单个模型名（如 `deepseek-flash`）或 **逗号分隔多模型列表**（如 `claude-opus-5-5,claude-fable-5-2,claude-sonnet-5-5`），加载器自动展开为可选模型注册表。
    - `llm_base_url`：接口根地址（自动规范化尾斜杠）。
    - `llm_auth_token`：鉴权密钥（仅驻留后端内存）。
    - `llm_type`：三种原生协议适配器——**`openai_completion`**（`/v1/chat/completions`）、**`openai_response`**（`/v1/responses`）、**`anthropic_message`**（`/v1/messages`）。
    - `max_output_tokens`（可选）：最大输出 token 上限。
    - `thinking`（可选）：`max` 或 `none`；**视频预演规划默认覆盖请求级 `thinking = "none"`** 以压低延迟与 84%–93% 的输出/思考费用（可在 Studio 设置中按需切回 `max`）。
  - **默认模型与基准**：优先选取 `config.yaml` 中的 **`deepseek-flash`** 作为默认快模型（亦为 Gate C 成本/通过率基准），用户可在 UI 下拉栏随时切换配置表内任意已展开模型。
- **单次 Structured Output + 降级解析 + Prompt Caching**：
  - 优先使用目标协议的原生 `json_schema` 严格结构化输出；若部分中转站或模型不支持，自动降级为 **JSON mode / tool-calling / fenced JSON 提取 + Pydantic v2 严格校验**。
  - System Prompt 保持静态稳定（最大化缓存命中），仅包含：Shot DSL JSON Schema、**~16 个固定动作主类**（`idle/locomotion/turn/dodge/combat_punch/combat_kick/combat_block/combat_hit/combat_grapple/combat_fall/getup/acrobatic/prop_interact/gesture/paired_strike/paired_grapple`）、**相机预设名表**、相对方位词枚举与 180° 轴线规则。
- **两个核心入口**：
  - `plan_from_prompt(prompt, duration_sec=10)`：从零生成完整 Shot DSL。
  - `patch_from_instruction(compact_state, instruction, lock_paths, target_ids)`：针对选中 `beat_id`/`shot_id` 做局部增量 JSON patch，严格避开 `lock_paths`。
- **确定性修复上限 = 1 次**：Schema 校验或语义校验失败时，最多把压缩后的错误列表回传 LLM 修复 **1 次**；仍失败则退回确定性默认补全并向 UI 暴露清晰警告（绝不做开放式多轮重试循环）。
- **欠定输入确定性补全**：内置极简 **人体工学道具尺度表**（`crate: [1.0, 0.9, 1.0]`, `table: [1.6, 0.75, 0.8]`, `bar: [2.4, 1.05, 0.6]`, `chair: [0.5, 0.85, 0.5]`, `pillar: [0.6, 3.0, 0.6]`, `wall: [4.0, 2.8, 0.25]`, `car: [4.4, 1.45, 1.85]`），所有自动补全值记入 `defaults_applied[]`。

---

## 9. 确定性编译、运动学 QA 与受约束相机求解

### 9.1 空间布局与动作编译

1. **Stage Layout Solver**：把相对方位词（`facing`、`behind <prop>`、`left_of <prop>`、`flanking`）解算为米制 `(x, z, yaw)`，满足最小通行间隙 `0.40 m` 与 AABB 零重叠；默认双人近身格斗初始距离 `1.8–2.5 m`。
2. **动作时间轴编译与空间衔接**：
   - 将每个 beat 映射到 `[start, end)`，按速度系数或裁剪适配时长（速度限幅 `[0.75, 1.35]` 防止鬼畜）。
   - **`In-Place` 原地动作位移合成【已确认：通用兼容】**：当 `clip.motion_type == "in_place"` 且拍点声明了 `waypoints_2d` / 目标站位时，按平缓梯形速度曲线合成 `root_pos` XZ 与朝向 Yaw，并按步频自动循环（`is_loopable == True` 时）。
   - **相邻混合与 `paired` 成对拍点局部轨迹扭曲【默认拍板】**：相邻 beat 之间执行 **Inertialization / SLERP 过渡混合**（默认 `6` 帧）。进入 `paired` 成对拍点前，若双人前序结束位姿与成对所需相对锚点 `(dx, dz, dyaw)` 的偏差 **`<= 0.80 m` 且 `<= 45°`**，在前序未锁定移动拍点的末尾 `min(24 帧, beat_len)` 内平滑分摊 **局部 Motion Warping**（随后由脚锁 IK 消滑步）；若超出阈值或前序被 `Locks` 锁死，则不强行瞬移，保持 6 帧混合窗并在 QA 报 **`PAIR_ANCHOR_GAP`** 告警（附一键“插入过渡走位”建议）。
   - **root-motion 比例缩放**：按 `actor.height_m / clip.source_height_m` 同步缩放水平与垂直 root 位移。
   - **`Hitstop`（顿帧）拍点内时间重映射【默认拍板】**：**严格在当前拍点固定 `[start, end)` 内消化，绝不顺延全局时间轴**。通过单调分段非均匀时间函数 $\tau(f)$ 在 `hit_frame` 附近定格/极慢速 `hitstop_frames`（2–4 帧，附 `±2 mm` 高频微颤防画面像卡死），并将这 2–4 帧时差均匀压缩到该拍点 `follow-through` 后半段（或裁掉尾部冗余帧），从而保证总帧数恒为 `240`、后续 `beat/shot/pose@frame` 锁零漂移、局部脏轨道重算 100% 成立；同时向相机轨注入 `impulse_shake` 冲击脉冲。
3. **动态立方体道具位姿求解【已确认：选项 C】**：
   - 每个道具输出逐帧世界位姿 `[px, py, pz, qx, qy, qz, qw]`：
     - `static`：恒定变换，同时作为侧面阻挡与**可站立顶面支撑**（`Y = pos.y + size.y / 2`）。
     - `attach_socket`（搬起/手持/扔出前）：在 `[start, end)` 内刚性绑定至角色指定骨骼 socket（如 `RightHand` / `LeftHand` + 局部偏移），松手瞬间继承末端线速度。
     - `impulse`（踢飞/撞倒/抛出）：从触发帧 `trigger_frame` 起运行确定性轻量刚体弹道（重力 `g=9.81 m/s²`、地面弹性恢复系数 `e`、滑动摩擦阻尼、绕接触轴翻滚角速度 + 简单箱-箱/箱-地静止收敛），无需引入重型物理引擎。
     - `keyframe`：人工拖 Gizmo 或 JSON 关键帧做线性/Cubic Bezier 位置插值 + SLERP 旋转插值。

### 9.2 确定性运动学 QA 编译器（先于 `manual_pose_overrides` 执行）

**编译管线严格次序**：`1. 动作采样/混合/局部Warping/Hitstop` → `2. 动态道具轨迹求解` → **`3. 自动 QA 修复（下表）`** → **`4. 叠加 manual_pose_overrides（绝对保留手调姿态）`** → `5. 只读 QA 复检（输出最终诊断）`。

每次编译自动输出结构化诊断列表 `QAIssue(code, severity, frame, actor_id, value, threshold, auto_fixed, message)`：

| 检查项 | 判定阈值 | 自动修复策略 |
| :--- | :--- | :--- |
| **接地、高台支撑与脚底滑步** | 触地相位脚踝水平滑移 `> 0.02 m` 或穿地/穿箱顶 `> 0.01 m` | `foot_contact == 1` 区间锁定脚踝世界 XZ + 投影 `Y` 到当前支撑面（地面 `Y=0` 或脚下 OBB 顶面，仅当脚踝距顶面 `∈ [-0.10, +0.15] m` 时吸附高台），用 **解析 Two-Bone Leg IK** 反解髋/膝旋转并在起落脚 `±3` 帧平滑释放 |
| **击打接触对齐** | 指定 `hit_frame` 上 `dist(bone_a, bone_b)` 不在 `[0.02, 0.15] m` | 对守方/攻方施加微小水平锚点偏移或 `±2` 帧局部 time-warp + 手臂/腿部末端 IK 微吸附（限幅 `0.18 m`，超限则仅告警不拉断骨骼） |
| **人-人 / 人-箱 3D 碰撞** | 多胶囊体（躯干/头/四肢）穿透 `> 0.03 m`（击打帧 `±2` 帧接触肢体放宽至 `0.06 m`） | **区分顶面与侧面**：若胶囊体底部位于箱子顶面支撑带内则仅做垂直 `Y` 抬升（不把站在箱顶的角色横向推落）；侧面撞箱及人-人穿透沿水平最小分离向量（MTV）经高斯时间窗平滑推离 root XZ；对已加 `impulse` 触发帧的动态箱跳过反向推人；被 `Locks` 锁死则仅告警 |
| **重心/悬空自检** | 非跳跃/腾空/倒地标签下双脚连续离地 `>= 6` 帧 | 标记 `warning`，引导切换 clip 或手动微调 root Y |

### 9.3 受约束摄影机求解器（Scene / Shot 解耦）

- **运镜预设库**：M1 交付 12 个格斗高频预设（`static`、`dolly_in`、`dolly_out`、`low_angle_dolly_in`、`truck_follow`、`tracking_spring`、`orbit`、`fast_orbit`、`crane_up`、`whip_pan`、`over_the_shoulder`、`handheld_shake`）；M2 扩充至 **30+ 预设**（补齐 `crash_zoom`、`dolly_zoom`、`shot_reverse_shot`、`dutch_angle`、`drone_chase`、`spiral`、`birdseye`、`wormseye`、`arc_push` 等）。
- **Bezier 手动曲线**：每个 `Shot` 均可一键“转关键帧曲线”，用 **Cubic Bezier** 精细编辑 `position`、`target`、`lens_mm`（焦距转垂直 FOV）与 `roll_deg`。
- **三项自动约束**：
  1. **180° 关系轴线**：未设 `cross_axis_allowed: true` 时校验镜头是否跨越双人连线另一侧，越轴自动钳制并告警。
  2. **击打点无遮挡射线**：在关键 `hit_frame` 从相机向击打点与双人胸口发射射线，检测是否被立方体 OBB 或第三方胶囊体遮挡；命中时尝试微抬机位/微调弧角（`±15°`），失败则报 `error`。
  3. **最大角速度告警**：除显式 `whip_pan` 外，单帧视线角速度超过 `12°/frame` 时发出 `warning`（提示下游视频模型 temporal consistency 风险）。

---

## 10. 前后端通信协议与二进制帧流

- **HTTP REST（FastAPI）**：
  - `GET/POST/PUT /api/projects...`（工程新建、打开、保存 `project.vref.json`）
  - `GET /api/assets/mannequins/...`（静态 GLB 资产与 rig profile）
  - `GET /api/motions/search?q=&category=&paired=&limit=20`（动作库分页检索与详情）
  - `GET/DELETE /api/motions/missing`（`missing_clips` 离线待生成队列）
  - `POST /api/llm/plan`、`POST /api/llm/patch`（或通过 WS 推送进度）
  - `POST /api/exports/{job_id}/upload`（宿主机浏览器 WebCodecs 导出完成后流式/分片回传 `.mp4` / `depth_meta.json` / `camera.json` 落盘至 `exports/`，供 UI 与 MCP `trigger_export` 复用）
  - `GET/PUT /api/settings`（非密钥配置：从 `config.yaml` 展开的脱敏模型清单、当前默认模型、`thinking` 开关、默认导出参数；**绝不返回 `llm_auth_token`**）
- **WebSocket（`/ws/session/{project_id}`）**：
  - **Text 帧（JSON）**：客户端发 `{op, cmd_id, base_rev, coalesce_key?, payload}`（携带 `base_rev` 乐观锁，与 MCP 并发编辑冲突时返回 `409/rev_conflict` + 最新状态）；服务端向该工程所有已连接客户端广播 `{event: "state_sync"|"qa_report"|"export_request"|"error", rev, dirty, patch, qa_issues}`。
  - **多白模求值归属与 `VRF1` 旋转空间契约【默认拍板】**：
    - Python FK/IK/QA/碰撞 **统一在按 `actor.height_m` 缩放后的规范 `vref22` 骨架（与 `kimodo-soma77` 严格同构）上求解**；因此 **`kimodo-soma77` 为 Gate A/B 严格达标基准白模**，同场可任意混用 4 套白模。
    - `VRF1` 传输的是 **规范 `vref22` T-Pose 相对增量四元数 `delta_rot_xyzw`（右手 Y-up、`+Z` 前向）+ 规范 `root_pos`（米）+ `world_joint_pos(N, T, 22, 3)`（可选 flag 默认开启）** + **动态道具世界位姿 `prop_pose(P, T, 7)`**。
    - 前端根据每个角色的 `rig_profile` 将 `delta_rot_xyzw` 轻量共轭应用到目标骨骼（`Xbot` 自动处理 `Armature.scale=0.01`；`ue5-manny` 将 3 节脊柱按权重分摊至 `spine_01..05` 并将前臂/上臂 roll 50% 分摊至 twist 骨）；**无父子层级的 `soma-robot.glb` 直接用 `world_joint_pos` + 累积世界旋转驱动 22 刚体节点**；`pose_2d.json` 亦直接投影 `world_joint_pos`，从根源杜绝前后端 FK 误差。
  - **Binary 帧（`ArrayBuffer`，小端序）**：
    - 固定 32-byte Header（4 字节对齐）：`magic("VRF1", 4B)`、`version(u16)`、`flags(u16)`（bit0=`has_fingers`, bit1=`has_world_pos`, bit2=`camera_dirty`, bit3=`props_dirty`）、`rev(u32)`、`start_frame(u32)`、`num_frames(u32)`、`num_actors(u16)`、`num_joints(u16, 恒为22)`、`num_props(u16)`、`pad(u16)`、`payload_bytes(u32)`。
    - 紧随连续 4 字节对齐 typed arrays：`actor_ids(u32[N])` → `root_pos(N, T, 3)` → `delta_rot_xyzw(N, T, 22, 4)` → 可选 `world_joint_pos(N, T, 22, 3)` → 可选 `finger_rot_xyzw(N, T, F, 4)` → 可选 `prop_ids(u32[P])` + `prop_pose(P, T, 7)` `[px,py,pz, qx,qy,qz,qw]` → 可选 `camera(T, 10)` `[px,py,pz, tx,ty,tz, fov_deg, roll_deg, shake_x, shake_y]` + `shot_idx(T, u16)`。
    - **带宽测算**：10 秒（`240` 帧）、2 人、22 关节、3 个动态箱子全量帧包（含 `world_joint_pos`）约 **`~324 KiB`**；单人局部 60 帧脏轨道更新约 **`~37 KiB`**，本机 loopback 传输 `<1 ms`。

---

## 11. Three.js 交互工作室 UI 与多通道导出

### 11.1 工作室界面布局草图（CozyClay 四阶段风格）

```text
+----------------------------------------------------------------------------------+
| [VideoRef3D]  Stage | Move | Shoot | Export   [Prompt 生成/改词]  [Undo][Redo]   |
+-------------------+------------------------------------------+-------------------+
| 左侧抽屉          |                                          | 右侧 Inspector    |
| - 提示词输入框    |            主 3D Three.js 视口           | - 选中对象属性    |
| - 场景对象/角色   |     (Matcap 分色白模 + 立方体箱子        | - 颜色/白模切换   |
| - 拍点列表        |      + 地面 spike-tape 站位/路径丝带     | - 身高(m) & Lock  |
| - 动作库搜索      |      + TransformControls / 关节环        | - Top-5 候选替换  |
|   (数千FBX筛选)   |      + 180°轴线指示)        [PiP 实拍窗] | - Hitstop/接触帧  |
| - QA 问题清单     |                                          | - 相机预设/焦段   |
+-------------------+------------------------------------------+-------------------+
| 底部 24fps 时间轴 [|<< < > >>| 00:04:12 / 240f] [Curve 开关] [Lock 图标]        |
|  Actor A (红)  | [b1_rush          ][=== b2_clash (paired) ===][b3_counter    ] |
|  Actor B (蓝)  | [b1_guard  ][======][=== b2_clash (paired) ===][b3_counter    ] |
|  Pose Keys     |       ◇                  ◇ (locked)                            |
|  Camera Shots  | [s1: low_dolly][s2: fast_orbit    ][s3:whip][s4: OTS         ] |
|  QA Markers    |                      ▲ (hit)         ! (warn)                  |
+----------------------------------------------------------------------------------+
```

### 11.2 零打光可读白模着色规范

- **Matcap + 轻 Fresnel 轮廓**：无需任何灯光设置即可看清四肢前后自遮挡与躯干扭转。
- **头部朝向标记条（必配）**：在 `Head` 关节前向 `+Z` 挂载一条细长高对比 **护目镜横条**，高速转身飞踢时绝不混淆正背面。
- **左右肢体微明度差（可选开关，默认 `±6%`）**：轻微区分左右臂/腿，防止缠斗交叉时错判左右。
- **立方体道具显示模式**：可在「哑光浅灰实心 / 线框描边灰盒 / 半透占位」间一键切换。

### 11.3 四阶段交互能力

- **Stage**：增删/拖拽/旋转/缩放立方体道具（`TransformControls`）、设置角色身份色/白模型号（`kimodo-soma77` / `Xbot` / `ue5-manny` / `soma-robot`）/身高、显示地面网格与 `spike-tape` 走位标记及路径丝带。
- **Move**：提示词一键生成与局部改词；拖动拍点整数起止帧；点击任意拍点展示 **Top-5 动作库候选一键试播替换**，或打开全库检索弹窗；点击白模关节呼出 **FK 旋转环** 或选中 `Hips` 拖 **根位移 Gizmo**（写入后置于自动 QA 的 `manual_pose_overrides`）；在时间轴 **Props 轨** 可为动态立方体配置 `attach_socket`（搬起/手持）、`impulse`（踢飞/推倒）或位姿关键帧；调整 `hit_frame`/`hitstop_frames`；点击 QA 警告直接跳转对应帧。
- **Shoot**：多镜头切分轨；30+ 运镜预设下拉切换；右上角 **PiP 实拍机位预览窗** + 主视口导演自由视角；**Cubic Bezier 相机曲线编辑器**；地面 180° 轴线可视线与击打帧遮挡射线提示。
- **Export（宿主机 GPU 浏览器 WebCodecs）**：
  - 确定性逐帧步进渲染 `frame = 0..duration_frames-1`，将 `OffscreenCanvas`/`WebGLRenderTarget` 送入 **WebCodecs `VideoEncoder`（H.264 `avc1`）+ `Mediabunny`** 直接封装为标准 `.mp4` 下载或回传写入本地 `exports/` 目录（零 FFmpeg 依赖）。
  - **可勾选导出项**：
    - `color_clay.mp4`（**默认开启** — 分色 Matcap 白模 + 朝向条）
    - `depth.mp4` + `depth_meta.json`（可选 — 归一化 **逆深度 `1/z`**，记录 near/far 与 1%/99% 分位数，避免线性 Z 压缩前景人物）
    - `true_grey.mp4`（可选 — 中性 50% 灰 `RGB(128,128,128)`，零高光/AO，防下游 V2V 串色）
    - `normal.mp4`（可选 — 相机空间 RGB 法线）
    - `id_mask.mp4`（可选 — 无光照、关闭抗锯齿的纯色实例 ID Mask，防打斗串号）
    - `pose_2d.mp4` + `pose_2d.json`（可选 — 3D 关节经精确相机矩阵直投 2D OpenPose/DWPose 骨架，零遮挡错连）
    - `camera.json`（逐帧 `K` 内参与 `w2c` 4×4 外参）、`storyboard.png`（关键帧拼图）、`cuts.otio`（OpenTimelineIO JSON）、`project.vref.json`。

---

## 12. 极简事务型 MCP Server（借鉴 Forma，6 工具）

**进程协同拓扑【默认拍板】**：`videoref3d mcp`（`stdio`）默认作为 **轻量代理客户端连接运行中的 `videoref3d serve` 本地 HTTP/WS 服务**（`--server http://127.0.0.1:8765`），与宿主机浏览器 **共享同一活跃工程内存状态、同一 Undo/Redo 栈与 `rev` 乐观锁**，Agent 修改会实时广播刷新浏览器视口。当 `serve` 未启动时，显式传入 `--offline <project.vref.json>` 可离线直改工程文件（此时 `trigger_export` 返回提示需启动 `serve` 并连接浏览器）。

以 6 个事务型工具避免 30+ 碎片工具撑爆外部 Agent 上下文：

1. `get_state(scope="summary"|"full"|"qa", ids?)`：读取稳定 ID、当前 `rev`、拍点、锁状态或 QA 摘要。
2. `apply_patch(ops[], base_rev?, reason)`：事务性增删改 prop（含 `prop_events`）/ actor / beat / shot / pose override，自动遵守 `Locks` 并返回紧凑 **空间 diff + 受影响轨道 + 新 `rev` 与 QA 摘要**。
3. `search_clips(query, category?, paired?, limit=10)`：检索本地数千动作库（含 `clip_pairs`）。
4. `validate(frames?)`：执行全量或区间确定性 QA 并返回结构化指标。
5. `set_lock(paths[], locked: bool)`：加锁/解锁指定路径。
6. `trigger_export(passes[], output_dir?)`：经 `serve` 向已连接的宿主机浏览器推送导出任务，浏览器渲染后通过 `POST /api/exports/{job_id}/upload` 回传落盘；无浏览器连接时返回明确状态与待打开 URL。

---

## 13. 仓库目录规划

```text
VideoRef3D/
├── config.yaml                # 已有: LLM 配置 (必须 .gitignore，严禁提交密钥)
├── config.example.yaml        # 脱敏配置模板
├── assets/
│   ├── mannequins/            # 已下载: kimodo_soma77/, Xbot.glb, ue5-manny.glb, soma-robot.glb
│   └── rig_profiles/          # soma77.json, soma22.json, mixamo.json, ue5.json, biped.json, smplx.json
├── backend/
│   ├── pyproject.toml         # uv 管理，锁定 Python 3.12
│   ├── src/videoref3d/
│   │   ├── schema/            # Pydantic Project / Shot DSL / Command / Lock / QA 模型
│   │   ├── llm/               # 模型无关 Provider 适配、Prompt 模板、单次修复循环
│   │   ├── motions/           # 规范骨架、重定向、.vrefclip.npz IO、内置原语、SQLite+NumPy 检索
│   │   ├── ingest/            # 离线 FBX/BVH/GLB/Kimodo/SMPL-X 入库、特征提取、配对、自动标注
│   │   ├── engine/            # 布局求解、动作混合/Hitstop、IK/脚滑/碰撞 QA、相机预设/Bezier、脏轨道缓存
│   │   ├── protocol/          # WS 二进制帧编码器 (VRF1) 与 JSON 命令路由
│   │   ├── api/               # FastAPI REST + WebSocket 服务
│   │   ├── mcp/               # 6 工具事务型 MCP Server
│   │   └── cli.py             # videoref3d serve / ingest / caption / mcp / pack-mannequin
│   └── tests/                 # pytest 单元测试、确定性校验、Gate A/B/C 门禁脚本
├── frontend/                  # Vite + TypeScript + Three.js (pnpm 管理)
│   ├── src/
│   │   ├── net/               # WS 客户端 + VRF1 二进制解包
│   │   ├── viewport/          # Three.js 场景、Matcap/MRT Shader、白模加载、朝向条、Gizmo/关节环
│   │   ├── ui/                # Stage/Move/Shoot/Export 面板、时间轴、Bezier 曲线编辑器、动作库弹窗
│   │   └── export/            # 逐帧步进渲染 + WebCodecs (Mediabunny) MP4 / 多通道导出
├── scripts/
│   ├── pack_soma77_glb.py     # 将 skin_standard.npz 打包为 kimodo-soma77.glb
│   └── extract_fbx_blender.py # Blender headless 批量提取 FBX 骨骼与动作
├── motion_lib/                # 运行期数据目录 (建议 .gitignore 大体积 raw_fbx & clips)
│   ├── raw_fbx/
│   ├── clips/
│   ├── index.sqlite
│   └── embeddings.npy
├── exports/                   # 导出视频与参考包
└── docs/superpowers/specs/    # 本设计文档
```

---

## 14. 垂直里程碑与客观验收门禁

### 14.1 分期交付（按顺序垂直打穿）

- **M1 — 黄金切片最小闭环**：打包 `kimodo-soma77.glb` + Pydantic Shot DSL + 读取根目录 `config.yaml`（支持 `openai_completion` / `openai_response` / `anthropic_message` 三协议，默认 `deepseek-flash`、`thinking: none`）+ `Xbot` 7 条动画与 ~12 条 Python 格斗原语 + 基础混合/接地/高台与动态箱基础轨迹/拍点内 Hitstop/12 运镜预设 + FastAPI/WS `VRF1`（含 `world_joint_pos` 与 `prop_pose`）+ Three.js 视口（Matcap + 朝向条 + 分色 + 立方体）+ 基础播放时间轴 + WebCodecs `color_clay.mp4` 导出。**里程碑标志：输入一条中文双人打斗提示词，导出 10 秒 240 帧 720p 白模 MP4。**
- **M2 — 完整 CozyClay 交互工作室**：补齐 `Stage / Move / Shoot / Export` 四阶段 UI、`TransformControls` 道具/站位拖拽、动态道具 `Props` 轨（`attach_socket` / `impulse` / 关键帧）、手动 **FK 关节旋转环 + `Hips` 根位移**（后置于自动 QA 的 `manual_pose_overrides`）、Cubic Bezier 相机曲线编辑器、PiP 双视口、30+ 运镜预设、`Locks` 锁帧与单步 Undo/Redo、QA 问题点击跳帧。
- **M3 — 数千 FBX 动作库管线**：`videoref3d ingest`（含 `blender-ssh` 调 `mac-host` Blender、路径映射 `--vm-root`/`--host-root`、3.6/4.x/5.x 跨版本兼容、单文件多 Take `1->N` 去重、`in_place` 与 `root_motion` 通用兼容、BVH/GLB 原生提取、6 套 Rig Profile 自动识别与 delta 重定向、特征/打击帧/成对分组）+ SQLite FTS5 & 可选 NumPy 向量混合检索 + `videoref3d caption` 离线双语批注 + UI 动作库搜索弹窗与 Top-5 候选一键替换 + `missing_clips` 队列管理。
- **M4 — 多通道导出、MCP 与离线 AI 扩库**：补齐 `true_grey` / 逆 `depth` / `normal` / `id_mask` / `pose_2d` / `camera.json` / `storyboard.png` / `cuts.otio` 导出与 `POST /api/exports/{job_id}/upload` + 6 工具事务型 MCP 代理（含 `rev` 乐观锁与 `--offline` 模式）+ `Kimodo .npz` 与 `Interact2Ar SMPL-X` 离线转 `.vrefclip.npz` 入库脚本。

### 14.2 客观验收门禁（Automated Gates）

*执行边界【默认拍板】：纯 Python 数学、QA、检索、`VRF1` 哈希确定性与 MP4 封装解析（通过 `uv` 安装 `av`/PyAV）在 **`lima-ai-vm`** 内无头自动运行；涉及 WebGL 渲染像素对齐与 WebCodecs `< 10 s` 导出耗时的测试，通过 **`ssh dfbb@mac-host` 驱动宿主机 GPU Chrome**（或宿主机浏览器触发回传）执行，不在 VM CPU SwiftShader 下硬测 H.264 编码性能。*

| 门禁 | 核心量化指标与通过线 |
| :--- | :--- |
| **Gate A（契约与投影自洽）** | 在基准白模 **`kimodo-soma77`** 上，3D 关节（`world_joint_pos`）经 `camera.json`（`K + w2c`）投影与 `pose_2d.json` / `id_mask` 误差 **`< 0.5 px`**；所有导出通道帧数严格等于 `duration_frames`（`240`）、`24 FPS`、分辨率一致；相同 `project.vref.json` 重算 `VRF1` 帧包哈希 100% 相同。 |
| **Gate B（3D 物理与可读性）** | 在基准白模 `kimodo-soma77` 的自动编译输出（未叠加故意穿模的手调覆盖前）上：非接触帧双人/人-箱胶囊体最大穿透 **`< 0.03 m`**；指定 `hit_frame` 接触距落入 **`[0.02, 0.15] m`**；触地相位 foot skating 滑移 **`< 0.02 m`**、穿地/穿箱顶 **`< 0.01 m`**；关键 `hit_frame` 相机射线无遮挡率 **`100%`**；未放行 `cross_axis_allowed` 时 180° 轴线越界 **`0`** 次；任意角度清晰分辨头部朝向条。 |
| **Gate C（性能、检索与成本）** | 以 `config.yaml` 中 **`deepseek-flash`（`thinking: none`）** 为基准跑 20 条真实打斗提示词：Schema + 1 次修复后通过率 **`>= 95%`**；单镜 LLM 成本 **`< $0.005`**；`5,000` 条动作库 **本地索引检索（FTS5 + NumPy 点积 + 重排）`< 20 ms`**；改机位脏轨道重算 **`< 10 ms`**、改单拍点重算 **`< 100 ms`**；宿主机 `mac-host` GPU 浏览器导出 10 秒 720p `color_clay.mp4` **`< 10 s`**。 |

---

## 15. 关键默认拍板与留给实施者的边界

### 15.1 本设计中我方已替你拍板的默认值（审阅时可随时改）

1. **Python 版本锁定 `3.12`**（通过 `uv` 隔离，不直接用系统 Python `3.14.4`）。
2. **默认主白模与严格门禁基准为 `kimodo-soma77.glb`**（由官方 `Apache-2.0` `skin_standard.npz` 打包）；Python 统一在规范 `vref22` 上求解，`VRF1` 传输 T-Pose 相对增量 `delta_rot_xyzw` + `world_joint_pos` + `prop_pose`，同场支持切换 `Xbot.glb`、`ue5-manny.glb`、`soma-robot.glb`。
3. **帧率锁定 `24 FPS`、左闭右开整数帧 `[start, end)`**；四元数统一 **`(x, y, z, w)`**。
4. **`paired` 成对拍点衔接采用前序尾段局部 Motion Warping**（偏差 `<= 0.80 m` 且 `<= 45°` 在最后 `<=24` 帧平滑分摊，超限仅报 `PAIR_ANCHOR_GAP` 警告）。
5. **`Hitstop` 顿帧在拍点固定 `[start, end)` 内消化**（非均匀时间映射 $\tau(f)$，绝不顺延全局帧数与锁帧）。
6. **M2 手动摆姿先做单关节 FK 旋转环 + `Hips` 根位移**（手/脚末端世界空间 IK pin 留待后续按需扩展）；手动覆盖**后置于自动 QA**（已由你确认）。
7. **向量检索默认关闭（纯 FTS5 开箱即用）**；开启时用 `embeddings.npy` + NumPy 点积（可选本地 ONNX 或远程 API），Gate C `< 20 ms` 仅计本地索引查询耗时。
8. **MP4 导出走 `mac-host` 浏览器 WebCodecs（`Mediabunny`）**，通过 `POST /api/exports/{job_id}/upload` 回传落盘；纯 Python 单测跑在 VM（含 `av`/PyAV 检验封装），GPU 导出与像素对齐测试跑在 `mac-host` 浏览器。
9. **`videoref3d mcp`（`stdio`）默认作为瘦代理连运行中的 `videoref3d serve`**（共享 Undo 栈与 `rev` 乐观锁），另提供 `--offline <project.vref.json>` 离线改文件模式。
10. **默认 LLM 与 Gate C 基准为 `config.yaml` 中的 `deepseek-flash`（规划默认 `thinking: none`）**；支持 `json_schema` 到 JSON mode / fenced JSON 的自动降级。
11. **前端 UI 框架选型**：`React + TypeScript + Tailwind + Zustand`（或极简 vanilla TS store）配原生命令式 Three.js（避免 React Three Fiber 重渲染干扰 60fps 时间轴/WebCodecs 导出循环）。

### 15.2 明确留给实施者（Builder）决定的细节

- FastAPI 内部依赖注入与日志格式、Pydantic 字段级校验错误信息措辞。
- `skin_standard.npz` 打包 `kimodo-soma77.glb` 时采用 top-4 归一化权重还是 `JOINTS_0/1` 8 权重（视 Three.js 渲染实测变形质量而定）。
- 宿主机 `Mediabunny` 或同类 WebCodecs muxer 库的具体版本与 H.264 bitrate 预设（默认建议 720p `6–8 Mbps`）。
- 底部时间轴与 Bezier 曲线编辑器的具体 Canvas/SVG 实现细节与配色主题（默认深色导演台风格）。
- `pose_feat` 特征向量的具体关节权重与惯性化混合阻尼系数微调。
- 宿主机与 VM 之间默认监听地址/端口（建议后端 `0.0.0.0:8765`、前端 Vite `--host` `5173`，配合 `.env` 配置）。

---

### 参考来源
- [1] https://github.com/HaD0Yun/CozyClay
- [2] https://github.com/wassermanproductions/blockout
- [3] https://github.com/pengfeiqiao/kunpeng-director
- [4] https://github.com/wrong-nebula/forma
- [5] https://github.com/nv-tlabs/kimodo
- [6] https://huggingface.co/datasets/MazenVR/kimodo-rigs
- [7] https://huggingface.co/nvidia/SOMA-X
- [8] https://github.com/mrdoob/three.js
- [9] https://github.com/Qingxuan-Wu/Text2Interact
- [10] https://github.com/pabloruizponce/Interact2Ar
- [11] https://github.com/NVlabs/ProtoMotions
