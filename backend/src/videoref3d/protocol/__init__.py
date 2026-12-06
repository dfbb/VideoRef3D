"""Binary frame streaming protocol (VRF1) for VideoRef3D."""

from videoref3d.protocol.vrf1 import (
    FLAG_CAMERA_DIRTY,
    FLAG_HAS_FINGERS,
    FLAG_HAS_WORLD_POS,
    FLAG_PROPS_DIRTY,
    VRF1_CAMERA_STRIDE,
    VRF1_HEADER_BYTES,
    VRF1_HEADER_STRUCT,
    VRF1_MAGIC,
    VRF1_PROP_POSE_STRIDE,
    VRF1_VERSION,
    decode_vrf1,
    encode_dirty_vrf1,
    encode_vrf1,
)

__all__ = [
    "FLAG_CAMERA_DIRTY",
    "FLAG_HAS_FINGERS",
    "FLAG_HAS_WORLD_POS",
    "FLAG_PROPS_DIRTY",
    "VRF1_CAMERA_STRIDE",
    "VRF1_HEADER_BYTES",
    "VRF1_HEADER_STRUCT",
    "VRF1_MAGIC",
    "VRF1_PROP_POSE_STRIDE",
    "VRF1_VERSION",
    "decode_vrf1",
    "encode_dirty_vrf1",
    "encode_vrf1",
]
