"""Load and validate a replay recording directory: manifest.json plus the per-environment files it names.

Only files the manifest lists are served, each under its own /replay/<recording>/<file> URL, so a page
holding an older manifest can never fetch another recording's clip.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path


MANIFEST_NAME = "manifest.json"
MANIFEST_FORMAT = "sim-city-replay-v3"
RECORDING_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
VIDEO_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.mp4\Z")
MAP_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.encoder\Z")
SALIENCY_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.saliency\Z")
MEMORY_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.memory\Z")
GOAL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*-goal\.png\Z")
VIDEO_TYPE = "video/mp4"
IMAGE_TYPE = "image/png"
BINARY_TYPE = "application/octet-stream"


@dataclass(frozen=True)
class ServedFile:
    """A file the server may send: its path, MIME type, and the directory it must resolve inside."""

    path: Path
    content_type: str
    root: Path


@dataclass(frozen=True)
class Recording:
    name: str
    manifest: bytes  # Body of /replay/manifest.json: the manifest with "recording" set to name.
    episode_count: int
    files: dict  # URL path -> ServedFile


def replay_url(recording, file_name):
    return f"/replay/{recording}/{file_name}"


def load_recording(data):
    """Validate the recording directory at data and list every file its environments need."""
    root = data.resolve(strict=True)
    name = root.name
    if not RECORDING_NAME.fullmatch(name):
        raise ValueError(f"recording directory name must match {RECORDING_NAME.pattern}: {name}")
    manifest = _read_manifest(root)
    environments = manifest.get("environments")
    if not isinstance(environments, list) or not environments:
        raise ValueError("manifest contains no recorded environments")
    kinds = _file_kinds(manifest)
    files = {}
    for environment in environments:
        for key, pattern, content_type in kinds:
            file_name = _recorded_file_name(root, environment, key, pattern)
            files[replay_url(name, file_name)] = ServedFile(root / file_name, content_type, root)
    manifest["recording"] = name
    return Recording(name, json.dumps(manifest).encode("utf-8"), len(environments), files)


def _read_manifest(root):
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.resolve(strict=True).is_relative_to(root):
        raise ValueError("manifest.json must stay inside the selected data directory")
    manifest = json.loads(manifest_path.read_bytes())
    if manifest.get("format") != MANIFEST_FORMAT:
        raise ValueError(f"expected a {MANIFEST_FORMAT} manifest")
    return manifest


def _file_kinds(manifest):
    """(manifest key, filename pattern, MIME type) for every per-environment file this manifest lists."""
    kinds = [("video", VIDEO_NAME, VIDEO_TYPE), ("goal", GOAL_NAME, IMAGE_TYPE)]
    # Non-visual policies (privileged state, hint-only) have no encoder output.
    if manifest.get("encoder_map") is not None:
        kinds.append(("encoder_map", MAP_NAME, BINARY_TYPE))
    if manifest.get("saliency") is not None:
        kinds.append(("saliency", SALIENCY_NAME, BINARY_TYPE))
    if manifest.get("memory_map") is not None:
        kinds.append(("memory_map", MEMORY_NAME, BINARY_TYPE))
    return kinds


def _recorded_file_name(root, environment, key, pattern):
    """Check that environment[key] names a non-empty regular file inside root, and return that name."""
    file_name = environment.get(key)
    if not isinstance(file_name, str) or not pattern.fullmatch(file_name):
        raise ValueError(f"invalid replay {key} filename: {file_name!r}")
    path = (root / file_name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"{key} must be a file inside the selected data directory: {file_name}")
    if path.stat().st_size == 0:
        raise ValueError(f"{key} is empty: {file_name}")
    return file_name
