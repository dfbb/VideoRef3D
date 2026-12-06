"""Command-line interface entry point (``videoref3d``)."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import importlib.util
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from videoref3d.ingest.captioner import batch_llm_caption, rule_caption_clip
from videoref3d.ingest.extractors import BlenderExtractor
from videoref3d.ingest.pipeline import ingest_directory
from videoref3d.llm.config import LLMRegistry
from videoref3d.llm.providers import LLMClient
from videoref3d.mcp.server import VideoRefMCPServer
from videoref3d.motions.starters import populate_starter_library
from videoref3d.motions.store import MotionStore


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _load_pack_mannequin_fn() -> Any:
    script_path = _repo_root() / "scripts" / "pack_soma77_glb.py"
    if not script_path.is_file():
        raise FileNotFoundError(f"Mannequin packer script not found: {script_path}")
    spec = importlib.util.spec_from_file_location("videoref3d_pack_soma77_glb", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec from {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.pack_soma77_to_glb


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``videoref3d`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="videoref3d",
        description="VideoRef3D — text-driven 3D white-box animation previsualization workbench.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # serve
    p_serve = sub.add_parser("serve", help="Start the FastAPI REST + WebSocket server.")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    p_serve.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    p_serve.add_argument(
        "--workspace",
        type=Path,
        default=Path("."),
        help="Workspace directory containing projects/, motion_lib/, exports/, and config.yaml",
    )
    p_serve.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional explicit path to LLM config YAML (defaults to <workspace>/config.yaml)",
    )
    p_serve.add_argument(
        "--no-init-starters",
        action="store_true",
        help="Skip automatic Day-1 starter clip initialization on empty motion_lib",
    )

    # ingest
    p_ingest = sub.add_parser("ingest", help="Ingest offline FBX/BVH/GLB/NPZ motion directories.")
    p_ingest.add_argument(
        "source_dir",
        type=Path,
        nargs="?",
        default=None,
        help="Directory containing source animation files (optional when --check is set)",
    )
    p_ingest.add_argument("--lib", type=Path, default=Path("motion_lib"), help="Motion library root")
    p_ingest.add_argument(
        "--extractor",
        choices=["native", "blender", "blender-ssh", "fbx2gltf"],
        default="native",
        help="Extraction backend (default: native)",
    )
    p_ingest.add_argument("--ssh-host", default="dfbb@mac-host", help="SSH host for blender-ssh")
    p_ingest.add_argument(
        "--vm-root",
        type=Path,
        default=Path("/Sites/tmp/VideoRef3D"),
        help="Shared mount root inside VM for blender-ssh path translation",
    )
    p_ingest.add_argument(
        "--host-root",
        type=Path,
        default=Path("/Users/dfbb/Sites/tmp/VideoRef3D"),
        help="Shared mount root on host for blender-ssh path translation",
    )
    p_ingest.add_argument("--blender-bin", default="blender", help="Blender executable name or path")
    p_ingest.add_argument(
        "--precision",
        choices=["fp16", "fp32"],
        default="fp16",
        help="Storage precision for .vrefclip.npz files",
    )
    p_ingest.add_argument(
        "--pair-rules",
        choices=["auto", "manual", "none"],
        default="auto",
        help="Two-actor combat clip pairing mode",
    )
    p_ingest.add_argument("--pairs-yaml", type=Path, default=None, help="Optional manual pairs YAML")
    p_ingest.add_argument("--force", action="store_true", help="Re-ingest files ignoring dedup table")
    p_ingest.add_argument(
        "--check",
        action="store_true",
        help="Probe extractor availability and shared mount without ingesting files",
    )

    # caption
    p_caption = sub.add_parser("caption", help="Generate bilingual rule or batched LLM captions.")
    p_caption.add_argument("--lib", type=Path, default=Path("motion_lib"), help="Motion library root")
    p_caption.add_argument(
        "--mode",
        choices=["rule", "llm"],
        default="rule",
        help="Captioning mode (default: rule)",
    )
    p_caption.add_argument("--model", default=None, help="LLM model name when --mode llm")
    p_caption.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="LLM config YAML path used only when --mode llm",
    )
    p_caption.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Clips per LLM batch request when --mode llm",
    )

    # mcp
    p_mcp = sub.add_parser("mcp", help="Run the 6-tool JSON-RPC 2.0 stdio MCP server.")
    p_mcp.add_argument(
        "--server",
        default="http://127.0.0.1:8765",
        help="Running videoref3d serve base URL (proxy mode)",
    )
    p_mcp.add_argument("--project", default=None, help="Default project ID")
    p_mcp.add_argument(
        "--offline",
        type=Path,
        default=None,
        help="Directly edit a local project.vref.json file without running 'serve'",
    )
    p_mcp.add_argument(
        "--lib",
        type=Path,
        default=Path("motion_lib"),
        help="Motion library root used by --offline search_clips",
    )

    # pack-mannequin
    p_pack = sub.add_parser(
        "pack-mannequin", help="Pack NVIDIA Kimodo SOMA-77 skin_standard.npz into glTF 2.0 GLB."
    )
    p_pack.add_argument(
        "--npz",
        type=Path,
        default=Path("assets/mannequins/kimodo_soma77/skin_standard.npz"),
        help="Input skin_standard.npz path",
    )
    p_pack.add_argument(
        "--out",
        type=Path,
        default=Path("assets/mannequins/kimodo-soma77.glb"),
        help="Output .glb path",
    )

    # init-starters
    p_starters = sub.add_parser(
        "init-starters", help="Populate Day-1 starter clips (Xbot + combat primitives) idempotently."
    )
    p_starters.add_argument("--lib", type=Path, default=Path("motion_lib"), help="Motion library root")
    p_starters.add_argument("--assets", type=Path, default=Path("assets"), help="Assets root directory")

    return parser


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from videoref3d.api.app import create_app

    app = create_app(
        args.workspace,
        config_path=args.config,
        auto_init_starters=not args.no_init_starters,
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    if args.check:
        if args.extractor in ("blender", "blender-ssh"):
            ext = BlenderExtractor(
                mode=args.extractor,
                ssh_host=args.ssh_host,
                blender_bin=args.blender_bin,
                vm_root=args.vm_root,
                host_root=args.host_root,
            )
            report = ext.check_environment()
        elif args.extractor == "fbx2gltf":
            binary = shutil.which("FBX2glTF")
            report = {"ok": binary is not None, "mode": "fbx2gltf", "binary": binary}
        else:
            report = {"ok": True, "mode": "native", "formats": [".bvh", ".glb", ".gltf", ".npz"]}
        print(json.dumps(report, ensure_ascii=False))
        return 0 if report.get("ok") else 1

    if args.source_dir is None:
        print("error: source_dir is required unless --check is set", file=sys.stderr)
        return 2

    summary = ingest_directory(
        args.source_dir,
        args.lib,
        extractor=args.extractor,
        ssh_host=args.ssh_host,
        vm_root=args.vm_root,
        host_root=args.host_root,
        precision=args.precision,
        pair_rules=args.pair_rules,
        pairs_yaml=args.pairs_yaml,
        force=args.force,
        blender_bin=args.blender_bin,
    )
    print(json.dumps(dataclasses.asdict(summary), ensure_ascii=False))
    return 0


def _cmd_caption(args: argparse.Namespace) -> int:
    db_path = Path(args.lib) / "index.sqlite"
    emb_path = Path(args.lib) / "embeddings.npy"
    with MotionStore(db_path, emb_path) as store:
        total = store.count_clips()
        records = store.list_clips(limit=max(total, 1)) if total > 0 else []
        if not records:
            print(json.dumps({"updated": 0, "mode": args.mode, "model": args.model, "lib": str(args.lib)}))
            return 0

        rule_by_id: dict[str, dict[str, Any]] = {}
        items_for_llm: list[dict[str, Any]] = []
        for rec in records:
            src = rec.source_file or rec.clip_id
            src_path = Path(src)
            rel_dir = "" if str(src_path.parent) == "." else str(src_path.parent)
            feats = {
                "duration_frames": rec.duration_frames,
                "motion_type": rec.motion_type,
                "displacement_m": rec.displacement_xz,
                "delta_yaw_deg": rec.delta_yaw_deg,
                "is_loopable": rec.is_loopable,
                "has_airtime": rec.has_airtime,
                "strike_candidates": [{"frame": f} for f in rec.strike_candidates],
            }
            rcap = rule_caption_clip(src_path.name, rel_dir, feats)
            rule_by_id[rec.clip_id] = rcap
            items_for_llm.append(
                {
                    "clip_id": rec.clip_id,
                    "filename": src_path.name,
                    "rel_dir": rel_dir,
                    "features": feats,
                    "rule_caption": rcap,
                }
            )

        used_model: str | None = None
        if args.mode == "llm":
            registry = LLMRegistry.from_yaml(args.config)
            cfg = registry.get(args.model)
            used_model = cfg.model
            client = LLMClient(cfg)
            captions = asyncio.run(
                batch_llm_caption(items_for_llm, client, batch_size=args.batch_size)
            )
        else:
            captions = rule_by_id

        updated = []
        for rec in records:
            cap = captions.get(rec.clip_id)
            if cap is None:
                continue
            rec.title = str(cap.get("title") or rec.title)
            rec.category = str(cap.get("category") or rec.category)
            rec.tags = [str(t) for t in cap.get("tags", rec.tags)]
            rec.summary_en = str(cap.get("summary_en") or rec.summary_en)
            rec.summary_zh = str(cap.get("summary_zh") or rec.summary_zh)
            rec.hand_pose = str(cap.get("hand_pose") or rec.hand_pose)
            updated.append(rec)
        if updated:
            store.upsert_clips(updated)

    print(
        json.dumps(
            {
                "updated": len(updated),
                "mode": args.mode,
                "model": used_model,
                "lib": str(args.lib),
            },
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    server = VideoRefMCPServer(
        server_url=args.server,
        default_project_id=args.project,
        offline_path=args.offline,
        lib_dir=args.lib,
    )
    asyncio.run(server.run_stdio())
    return 0


def _cmd_pack_mannequin(args: argparse.Namespace) -> int:
    pack_fn = _load_pack_mannequin_fn()
    summary = pack_fn(args.npz, args.out)
    print(json.dumps({"output": str(args.out), **summary}, ensure_ascii=False))
    return 0


def _cmd_init_starters(args: argparse.Namespace) -> int:
    summary = populate_starter_library(args.lib, args.assets)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point registered as ``videoref3d``."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handlers = {
        "serve": _cmd_serve,
        "ingest": _cmd_ingest,
        "caption": _cmd_caption,
        "mcp": _cmd_mcp,
        "pack-mannequin": _cmd_pack_mannequin,
        "init-starters": _cmd_init_starters,
    }
    return int(handlers[args.command](args))


if __name__ == "__main__":
    raise SystemExit(main())
