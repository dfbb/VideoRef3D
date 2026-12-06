"""Minimal 6-tool transactional MCP server (JSON-RPC 2.0 stdio) for VideoRef3D."""

from videoref3d.mcp.server import (
    MCP_PROTOCOL_VERSION,
    TOOL_DEFINITIONS,
    TOOL_NAMES,
    VideoRefMCPServer,
    build_spatial_diff,
    build_state_summary,
)

__all__ = [
    "MCP_PROTOCOL_VERSION",
    "TOOL_DEFINITIONS",
    "TOOL_NAMES",
    "VideoRefMCPServer",
    "build_spatial_diff",
    "build_state_summary",
]
