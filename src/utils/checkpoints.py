"""
Checkpoint helpers for consistent naming and metadata.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch


def backbone_slug(name: str) -> str:
    """Convert a model name like 'microsoft/wavlm-large' into a safe slug."""
    slug = name.replace("/", "_").replace("\\", "_")
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", slug)
    return slug.strip("._-").lower()


def build_checkpoint_name(prefix: str, backbone: str | None = None, version: str = "v1") -> str:
    """Build a consistent checkpoint filename."""
    parts = [prefix]
    if backbone:
        parts.append(backbone_slug(backbone))
    parts.append(version)
    return "__".join(parts) + ".pt"


def save_checkpoint(
    path: Path,
    payload: dict[str, Any],
    stage: str,
    backbone: str | None = None,
    version: str = "v1",
) -> Path:
    """Attach metadata and save a checkpoint."""
    enriched = dict(payload)
    enriched.setdefault("metadata", {})
    enriched["metadata"].update({
        "stage": stage,
        "backbone": backbone,
        "version": version,
        "checkpoint_name": path.name,
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(enriched, path)
    return path

