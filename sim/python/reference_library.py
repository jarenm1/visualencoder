"""Reference library: one goal image per object type, for category goals (sim_rl/category.py).

Built by references.py. The commander names objects the drone has not seen ("go to the truck"); with
no box to crop, the agent sets the named type's library reference as the goal. Phrases come from
grounding.object_phrase, so the names Gemma plans with match the library keys.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image


class ReferenceLibrary:
    """Label -> reference image (float32 [1, 3, H, W] in [0, 1]) by phrase match."""

    def __init__(self, folder, device):
        self.folder, self.device = Path(folder), device
        self.index = json.loads((self.folder / "index.json").read_text())

    def match(self, label):
        """The phrase sharing the most words with ``label`` (exact phrases first), or None."""
        words = set(re.findall(r"[a-z]+", label.lower()))
        best, score = None, 0.0
        for phrase in self.index:
            terms = set(phrase.split())
            overlap = len(words & terms) / len(words | terms) if words else 0.0
            if phrase == label.lower().strip():
                overlap = 2.0
            if overlap > score:
                best, score = phrase, overlap
        return best

    def image(self, phrase):
        path = self.folder / self.index[phrase][0]["file"]
        array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255
        return torch.as_tensor(array, device=self.device).permute(2, 0, 1)[None]
