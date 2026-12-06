"""Offline large-scale FBX / BVH / GLB / Kimodo / SMPL-X motion ingestion pipeline."""

from videoref3d.ingest.captioner import batch_llm_caption, rule_caption_clip
from videoref3d.ingest.extractors import (
    SOMA30_JOINT_NAMES,
    SOMA30_PARENTS,
    SOMA77_JOINT_NAMES,
    SOMA77_PARENTS,
    BlenderExtractor,
    Fbx2GltfExtractor,
    KimodoNpzExtractor,
    NativeBvhExtractor,
    NativeGltfExtractor,
    SmplxNpzExtractor,
    SubprocessRunner,
    extract_npz_auto,
    map_vm_to_host_path,
)
from videoref3d.ingest.features import extract_kinematic_features
from videoref3d.ingest.pairing import detect_pairs
from videoref3d.ingest.pipeline import IngestSummary, ingest_directory

__all__ = [
    "SOMA30_JOINT_NAMES",
    "SOMA30_PARENTS",
    "SOMA77_JOINT_NAMES",
    "SOMA77_PARENTS",
    "BlenderExtractor",
    "Fbx2GltfExtractor",
    "IngestSummary",
    "KimodoNpzExtractor",
    "NativeBvhExtractor",
    "NativeGltfExtractor",
    "SmplxNpzExtractor",
    "SubprocessRunner",
    "batch_llm_caption",
    "detect_pairs",
    "extract_kinematic_features",
    "extract_npz_auto",
    "ingest_directory",
    "map_vm_to_host_path",
    "rule_caption_clip",
]
