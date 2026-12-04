"""Repository paths and the hashing and JSON-output helpers every run writes its artifacts with."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LIBRARY = ROOT / ".sim-target/training/libsim_env.so"
HASH_BLOCK_BYTES = 1 << 20


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(HASH_BLOCK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def emit(payload, path=None):
    """Write ``payload`` as sorted, indented JSON to ``path`` (creating its directory), or print it."""
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if path is None:
        print(text, end="")
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text)
