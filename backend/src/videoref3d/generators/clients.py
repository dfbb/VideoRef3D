"""HTTP / CLI clients for mac-host HY-Motion-1.0 (:9560) and Kimodo-SOMA-RP (:9555)."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

DEFAULT_HYMOTION_URL = "http://host.lima.internal:9560"
DEFAULT_KIMODO_URL = "http://host.lima.internal:9555"
DEFAULT_KIMODO_SSH_HOST = "dfbb@mac-host"
DEFAULT_KIMODO_GEN_BIN = "/Users/dfbb/Sites/media/VideoRef3D/kimodo-local/kimodo/.venv/bin/kimodo_gen"


@dataclass(frozen=True)
class GeneratorConfig:
    """Runtime endpoints and defaults for local/mac-host motion generation backends."""

    hymotion_url: str = DEFAULT_HYMOTION_URL
    kimodo_url: str = DEFAULT_KIMODO_URL
    kimodo_ssh_host: str = DEFAULT_KIMODO_SSH_HOST
    kimodo_gen_bin: str = DEFAULT_KIMODO_GEN_BIN
    kimodo_cli_fallback: bool = True
    kimodo_diffusion_steps: int = 40
    hymotion_cfg_scale: float = 5.0
    timeout_sec: float = 180.0
    health_timeout_sec: float = 2.5

    @classmethod
    def from_env(cls) -> GeneratorConfig:
        return cls(
            hymotion_url=os.environ.get("VIDEOREF3D_HYMOTION_URL", DEFAULT_HYMOTION_URL).rstrip("/"),
            kimodo_url=os.environ.get("VIDEOREF3D_KIMODO_URL", DEFAULT_KIMODO_URL).rstrip("/"),
            kimodo_ssh_host=os.environ.get("VIDEOREF3D_KIMODO_SSH_HOST", DEFAULT_KIMODO_SSH_HOST),
            kimodo_gen_bin=os.environ.get("VIDEOREF3D_KIMODO_GEN_BIN", DEFAULT_KIMODO_GEN_BIN),
            kimodo_cli_fallback=os.environ.get("VIDEOREF3D_KIMODO_CLI_FALLBACK", "1") != "0",
            kimodo_diffusion_steps=int(os.environ.get("VIDEOREF3D_KIMODO_STEPS", "40")),
            hymotion_cfg_scale=float(os.environ.get("VIDEOREF3D_HYMOTION_CFG", "5.0")),
            timeout_sec=float(os.environ.get("VIDEOREF3D_GEN_TIMEOUT", "180.0")),
        )


@dataclass
class GeneratedSample:
    """Single generated raw `.npz` payload returned by HY-Motion or Kimodo."""

    engine: str
    npz_bytes: bytes
    duration_sec: float
    elapsed_sec: float
    seed: int
    prompts: list[str]
    meta: dict[str, Any] = field(default_factory=dict)


class HyMotionClient:
    """Async HTTP client for mac-host HY-Motion-1.0 FastAPI service (:9560, 1 candidate/call)."""

    MAX_SECONDS: float = 12.0

    def __init__(
        self,
        config: GeneratorConfig | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config or GeneratorConfig.from_env()
        self._transport = transport

    async def health(self) -> bool:
        try:
            async with httpx.AsyncClient(
                transport=self._transport,
                timeout=self.config.health_timeout_sec,
            ) as client:
                r = await client.get(f"{self.config.hymotion_url}/health")
                return r.status_code == 200 and r.json().get("status") == "ok"
        except Exception:  # noqa: BLE001
            return False

    async def generate(
        self,
        text: str,
        duration_sec: float,
        *,
        seed: int = 0,
        cfg_scale: float | None = None,
    ) -> GeneratedSample:
        dur = max(0.5, min(float(duration_sec), self.MAX_SECONDS))
        payload = {
            "text": text.strip()[:950],
            "duration": round(dur, 3),
            "seeds": [int(seed)],  # Strictly 1 candidate per call
            "cfg_scale": float(cfg_scale if cfg_scale is not None else self.config.hymotion_cfg_scale),
        }
        t0 = time.perf_counter()
        async with httpx.AsyncClient(
            transport=self._transport,
            timeout=self.config.timeout_sec,
        ) as client:
            resp = await client.post(f"{self.config.hymotion_url}/generate", json=payload)
            resp.raise_for_status()
            data = resp.json()
            samples = data.get("samples") or []
            if not samples:
                raise RuntimeError("HY-Motion /generate returned empty samples list")
            file_url = str(samples[0]["url"])
            if not file_url.startswith("http"):
                file_url = f"{self.config.hymotion_url}{file_url}"
            dl = await client.get(file_url)
            dl.raise_for_status()
            return GeneratedSample(
                engine="hymotion",
                npz_bytes=dl.content,
                duration_sec=float(data.get("duration", dur)),
                elapsed_sec=round(time.perf_counter() - t0, 2),
                seed=int(seed),
                prompts=[payload["text"]],
                meta={
                    "job_id": data.get("id"),
                    "fps": data.get("fps", 30),
                    "num_frames": data.get("num_frames"),
                    "server_elapsed_sec": data.get("elapsed_seconds"),
                },
            )


class KimodoClient:
    """Async HTTP client for kimodo_api.py (:9555) with optional SSH kimodo_gen CLI fallback."""

    MAX_SECONDS: float = 35.0

    def __init__(
        self,
        config: GeneratorConfig | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config or GeneratorConfig.from_env()
        self._transport = transport

    async def health(self) -> bool:
        try:
            async with httpx.AsyncClient(
                transport=self._transport,
                timeout=self.config.health_timeout_sec,
            ) as client:
                r = await client.get(f"{self.config.kimodo_url}/health")
                return r.status_code == 200 and r.json().get("status") == "ok"
        except Exception:  # noqa: BLE001
            return False

    async def generate(
        self,
        prompts: list[str],
        durations: list[float],
        *,
        seed: int = 42,
        diffusion_steps: int | None = None,
        num_transition_frames: int = 5,
        constraints: list[dict[str, Any]] | None = None,
    ) -> GeneratedSample:
        clean_prompts = [p.strip() for p in prompts if p and p.strip()]
        if not clean_prompts:
            raise ValueError("Kimodo prompts cannot be empty")
        clean_durs = [max(0.5, float(d)) for d in durations]
        if len(clean_durs) != len(clean_prompts):
            total = sum(clean_durs) if clean_durs else 4.0
            clean_durs = [total / len(clean_prompts)] * len(clean_prompts)
        steps = int(diffusion_steps if diffusion_steps is not None else self.config.kimodo_diffusion_steps)
        constraints_list = list(constraints or [])

        try:
            return await self._generate_http(
                clean_prompts,
                clean_durs,
                seed=seed,
                diffusion_steps=steps,
                num_transition_frames=num_transition_frames,
                constraints=constraints_list,
            )
        except Exception:
            if not self.config.kimodo_cli_fallback or self._transport is not None:
                raise
            return await asyncio.to_thread(
                self._generate_cli_sync,
                clean_prompts,
                clean_durs,
                seed,
                steps,
                num_transition_frames,
                constraints_list,
            )

    async def _generate_http(
        self,
        prompts: list[str],
        durations: list[float],
        *,
        seed: int,
        diffusion_steps: int,
        num_transition_frames: int,
        constraints: list[dict[str, Any]],
    ) -> GeneratedSample:
        payload: dict[str, Any] = {
            "prompts": prompts,
            "durations": [round(d, 3) for d in durations],
            "seed": int(seed),
            "num_samples": 1,
            "diffusion_steps": int(diffusion_steps),
            "num_transition_frames": int(num_transition_frames),
            "constraints": constraints,
        }
        t0 = time.perf_counter()
        async with httpx.AsyncClient(
            transport=self._transport,
            timeout=self.config.timeout_sec,
        ) as client:
            resp = await client.post(f"{self.config.kimodo_url}/generate", json=payload)
            resp.raise_for_status()
            data = resp.json()
            samples = data.get("samples") or []
            if not samples:
                raise RuntimeError("Kimodo /generate returned empty samples list")
            file_url = str(samples[0]["url"])
            if not file_url.startswith("http"):
                file_url = f"{self.config.kimodo_url}{file_url}"
            dl = await client.get(file_url)
            dl.raise_for_status()
            return GeneratedSample(
                engine="kimodo",
                npz_bytes=dl.content,
                duration_sec=float(data.get("duration", sum(durations))),
                elapsed_sec=round(time.perf_counter() - t0, 2),
                seed=int(seed),
                prompts=prompts,
                meta={
                    "job_id": data.get("id"),
                    "fps": data.get("fps", 30),
                    "num_frames": data.get("num_frames"),
                    "constraints_count": len(constraints),
                    "diffusion_steps": diffusion_steps,
                    "via": "http",
                },
            )

    def _generate_cli_sync(
        self,
        prompts: list[str],
        durations: list[float],
        seed: int,
        diffusion_steps: int,
        num_transition_frames: int,
        constraints: list[dict[str, Any]],
    ) -> GeneratedSample:
        """Fallback to mac-host kimodo_gen CLI over SSH when kimodo_api.py is offline."""
        t0 = time.perf_counter()
        joined_prompt = ". ".join(p.rstrip(".") for p in prompts) + "."
        dur_str = " ".join(f"{d:.2f}" for d in durations)
        tag = f"vref_kcli_{int(time.time() * 1000)}_{os.getpid()}"
        remote_stem = f"/tmp/{tag}"
        remote_npz = f"{remote_stem}.npz"
        remote_cjson = f"{remote_stem}_constraints.json"

        cmd_parts = [
            self.config.kimodo_gen_bin,
            joined_prompt,
            "--duration",
            dur_str,
            "--no-postprocess",
            "--seed",
            str(int(seed)),
            "--diffusion_steps",
            str(int(diffusion_steps)),
            "--num_transition_frames",
            str(int(num_transition_frames)),
            "--output",
            remote_stem,
        ]
        if constraints:
            subprocess.run(
                ["ssh", self.config.kimodo_ssh_host, f"cat > {shlex.quote(remote_cjson)}"],
                input=json.dumps(constraints),
                text=True,
                check=True,
                timeout=30,
            )
            cmd_parts.extend(["--constraints", remote_cjson])

        remote_cmd = "cd /tmp && " + " ".join(shlex.quote(p) for p in cmd_parts)
        try:
            subprocess.run(
                ["ssh", self.config.kimodo_ssh_host, remote_cmd],
                capture_output=True,
                text=True,
                check=True,
                timeout=self.config.timeout_sec,
            )
            with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
                local_tmp = Path(tmp.name)
            try:
                dl = subprocess.run(
                    ["ssh", self.config.kimodo_ssh_host, f"cat {shlex.quote(remote_npz)}"],
                    capture_output=True,
                    check=True,
                    timeout=30,
                )
                npz_bytes = dl.stdout
            finally:
                local_tmp.unlink(missing_ok=True)
        finally:
            subprocess.run(
                [
                    "ssh",
                    self.config.kimodo_ssh_host,
                    f"rm -f {shlex.quote(remote_npz)} {shlex.quote(remote_cjson)}",
                ],
                check=False,
                capture_output=True,
                timeout=15,
            )

        return GeneratedSample(
            engine="kimodo",
            npz_bytes=npz_bytes,
            duration_sec=sum(durations),
            elapsed_sec=round(time.perf_counter() - t0, 2),
            seed=int(seed),
            prompts=prompts,
            meta={
                "constraints_count": len(constraints),
                "diffusion_steps": diffusion_steps,
                "via": "ssh_cli",
            },
        )
