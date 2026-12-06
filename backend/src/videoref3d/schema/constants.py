"""Canonical constants for VideoRef3D (`vref22` skeleton, categories, camera presets, props).

Coordinate system: right-handed Y-up, +Z forward, 1.0 = 1 meter, floor Y = 0.
Quaternions: strictly unit (x, y, z, w).
Time: strict integer 24 FPS, half-open [start, end).
"""

from __future__ import annotations

SCHEMA_VERSION: str = "1.0.0"

FPS: int = 24
DEFAULT_DURATION_FRAMES: int = 240

QUAT_MIN_NORM: float = 1e-4

VREF22_JOINTS: tuple[str, ...] = (
    "Hips",
    "Spine1",
    "Spine2",
    "Chest",
    "Neck1",
    "Head",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "LeftLeg",
    "LeftShin",
    "LeftFoot",
    "LeftToeBase",
    "RightLeg",
    "RightShin",
    "RightFoot",
    "RightToeBase",
)

VREF22_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(VREF22_JOINTS)}

VREF22_PARENTS: tuple[int, ...] = (
    -1,  # 0: Hips
    0,  # 1: Spine1
    1,  # 2: Spine2
    2,  # 3: Chest
    3,  # 4: Neck1
    4,  # 5: Head (Neck2 folded into Neck1 -> Head offset)
    3,  # 6: LeftShoulder
    6,  # 7: LeftArm
    7,  # 8: LeftForeArm
    8,  # 9: LeftHand
    3,  # 10: RightShoulder
    10,  # 11: RightArm
    11,  # 12: RightForeArm
    12,  # 13: RightHand
    0,  # 14: LeftLeg
    14,  # 15: LeftShin
    15,  # 16: LeftFoot
    16,  # 17: LeftToeBase
    0,  # 18: RightLeg
    18,  # 19: RightShin
    19,  # 20: RightFoot
    20,  # 21: RightToeBase
)

# Canonical T-pose parent-to-child offsets in meters, frozen from
# assets/mannequins/kimodo_soma77/somaskel77_standard_tpose.bvh (cm / 100.0).
# Bone lengths match skin_standard.npz bind_rig_transform to < 0.03 mm.
# Hips offset is (0, 0, 0) because root_pos gives world Hips position (~(0, VREF22_HIP_HEIGHT_M, 0)).
VREF22_REST_OFFSETS: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.0, 0.0),  # 0: Hips
    (-0.000137, 0.050038, -0.000537),  # 1: Spine1
    (0.0, 0.071253, -0.000298),  # 2: Spine2
    (0.0, 0.075501, -0.00816),  # 3: Chest
    (-0.001817, 0.263113, -0.005533),  # 4: Neck1
    (0.0, 0.138383, 0.042563),  # 5: Head
    (0.016217, 0.232372, 0.051134),  # 6: LeftShoulder
    (0.149198, 0.0, -0.055023),  # 7: LeftArm
    (0.287393, 0.0, -2.6e-05),  # 8: LeftForeArm
    (0.27094, 0.0, 2.6e-05),  # 9: LeftHand
    (-0.013801, 0.231803, 0.052142),  # 10: RightShoulder
    (-0.150372, 0.0, -0.055456),  # 11: RightArm
    (-0.287366, 0.0, -2.6e-05),  # 12: RightForeArm
    (-0.271336, 0.0, 2.6e-05),  # 13: RightHand
    (0.100432, -0.084345, 0.025957),  # 14: LeftLeg
    (0.0, -0.432218, -0.008029),  # 15: LeftShin
    (0.0, -0.421551, -0.034815),  # 16: LeftFoot
    (0.0, -0.050595, 0.132315),  # 17: LeftToeBase
    (-0.100473, -0.082953, 0.026203),  # 18: RightLeg
    (0.0, -0.433622, -0.008056),  # 19: RightShin
    (0.0, -0.421174, -0.034784),  # 20: RightFoot
    (0.0, -0.050796, 0.132842),  # 21: RightToeBase
)

# Standing T-pose Hips Y height in meters (somaskel77_standard_tpose.bvh: 100.0 cm = 1.0 m;
# skin_standard.npz A-pose Hips Y = 0.999043 m).
VREF22_HIP_HEIGHT_M: float = 1.0

# Canonical SOMA-77 mesh stature in meters (skin_standard.npz: max_y - min_y = 1.760515 m;
# Head joint center is ~1.5983 m, HeadEnd skull top is ~1.7589 m).
VREF22_CANONICAL_HEIGHT_M: float = 1.760515

# Exact 16 action categories from design spec §8.
ACTION_CATEGORIES: tuple[str, ...] = (
    "idle",
    "locomotion",
    "turn",
    "dodge",
    "combat_punch",
    "combat_kick",
    "combat_block",
    "combat_hit",
    "combat_grapple",
    "combat_fall",
    "getup",
    "acrobatic",
    "prop_interact",
    "gesture",
    "paired_strike",
    "paired_grapple",
)

# Exact 32 camera presets (12 M1 core + 9 M2 named in spec §9.3 + 11 standard previs presets).
CAMERA_PRESETS: tuple[str, ...] = (
    # M1 core 12
    "static",
    "dolly_in",
    "dolly_out",
    "low_angle_dolly_in",
    "truck_follow",
    "tracking_spring",
    "orbit",
    "fast_orbit",
    "crane_up",
    "whip_pan",
    "over_the_shoulder",
    "handheld_shake",
    # M2 named in spec §9.3
    "crash_zoom",
    "dolly_zoom",
    "shot_reverse_shot",
    "dutch_angle",
    "drone_chase",
    "spiral",
    "birdseye",
    "wormseye",
    "arc_push",
    # Additional previs presets (total = 32; synced with frontend/src/types/project.ts)
    "arc_pull",
    "crane_down",
    "low_angle_static",
    "high_angle_static",
    "pan_left",
    "pan_right",
    "tilt_up",
    "tilt_down",
    "two_shot",
    "close_up_impact",
    "side_scroller",
)

# Ergonomic default cuboid dimensions (width_x, height_y, depth_z) in meters (spec §8).
ERGONOMIC_PROPS: dict[str, tuple[float, float, float]] = {
    "crate": (1.0, 0.9, 1.0),
    "table": (1.6, 0.75, 0.8),
    "bar": (2.4, 1.05, 0.6),
    "chair": (0.5, 0.85, 0.5),
    "pillar": (0.6, 3.0, 0.6),
    "wall": (4.0, 2.8, 0.25),
    "car": (4.4, 1.45, 1.85),
}

ACTOR_DEFAULT_COLORS: tuple[str, ...] = (
    "#D94E4E",  # Red (Actor A default)
    "#3B82C4",  # Blue (Actor B default)
    "#2E9E6B",  # Green
    "#D99B26",  # Amber
    "#8B5CF6",  # Violet
    "#E06C9F",  # Rose
)

MANNEQUIN_IDS: tuple[str, ...] = (
    "kimodo-soma77",
    "Xbot",
    "ue5-manny",
    "soma-robot",
)

SPATIAL_RELATIONS: tuple[str, ...] = (
    "facing",
    "behind",
    "in_front_of",
    "left_of",
    "right_of",
    "near",
    "flanking",
    "on_top_of",
)
