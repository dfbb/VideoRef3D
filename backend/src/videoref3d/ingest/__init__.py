"""Offline large-scale NPZ / BVH / GLB / glTF motion ingestion pipeline."""

from videoref3d.ingest.captioner import batch_llm_caption, rule_caption_clip
from videoref3d.ingest.extractors import (
    SOMA30_JOINT_NAMES,
    SOMA30_PARENTS,
    SOMA77_JOINT_NAMES,
    SOMA77_PARENTS,
    KimodoNpzExtractor,
    NativeBvhExtractor,
    NativeGltfExtractor,
    SmplxNpzExtractor,
    extract_npz_auto,
)
from videoref3d.ingest.features import extract_kinematic_features
from videoref3d.ingest.pairing import detect_pairs
from videoref3d.ingest.pipeline import IngestSummary, ingest_directory

__all__ = [
    "SOMA30_JOINT_NAMES",
    "SOMA30_PARENTS",
    "SOMA77_JOINT_NAMES",
    "SOMA77_PARENTS",
    "IngestSummary",
    "KimodoNpzExtractor",
    "NativeBvhExtractor",
    "NativeGltfExtractor",
    "SmplxNpzExtractor",
    "batch_llm_caption",
    "detect_pairs",
    "extract_kinematic_features",
    "extract_npz_auto",
    "ingest_directory",
    "rule_caption_clip",
]
