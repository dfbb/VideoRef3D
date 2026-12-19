"""Dual-engine neural 3D motion generation (HY-Motion-1.0 + Kimodo-SOMA-RP) with caching."""

from videoref3d.generators.cache import compute_generation_clip_id, ingest_generated_npz
from videoref3d.generators.clients import GeneratedSample, GeneratorConfig, HyMotionClient, KimodoClient
from videoref3d.generators.router import GenerationTraceEntry, GenerativeMotionRouter

__all__ = [
    "GeneratedSample",
    "GenerationTraceEntry",
    "GenerativeMotionRouter",
    "GeneratorConfig",
    "HyMotionClient",
    "KimodoClient",
    "compute_generation_clip_id",
    "ingest_generated_npz",
]
