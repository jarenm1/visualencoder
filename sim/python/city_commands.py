"""Ground simple move commands against the simulator's current camera and known city map."""
from __future__ import annotations

import re

import numpy as np

_NOUNS = re.compile(r"\b(?:building|car|vehicle)\b", re.IGNORECASE)
_NON_CAR_ASSETS = ("cars:delivery", "cars:truck", "cars:van")
_MOVE = re.compile(
    r"(?:move|go|fly) to (?:(?:the|a) )?(?:(?:nearest|closest) )?"
    + r"(building|car|vehicle)(?: (?:on|to) the (left|right))?",
    re.IGNORECASE,
)


def parse_move(text: str) -> tuple[str, str | None] | None:
    match = _MOVE.fullmatch(" ".join(text.strip().rstrip(".!?").split()))
    if match is None:
        return None
    noun, side = match.groups()
    return noun.lower(), side.lower() if side else None


def mentioned_class(text: str) -> str | None:
    """Constrain richer grounding only when the instruction names one target type."""
    nouns = {match[0].lower() for match in _NOUNS.finditer(text)}
    return next(iter(nouns)) if len(nouns) == 1 else None


def target_mask(objects, noun):
    if noun == "car":
        return (objects["class"] == "vehicle") & ~np.isin(objects["asset"], _NON_CAR_ASSETS)
    return objects["class"] == noun


def select_visible(objects, patches, position, noun, side):
    """Nearest visible object surface of the requested type; sides are relative to the camera."""
    rows = np.flatnonzero(target_mask(objects, noun) & np.isin(objects["index"], patches))
    if side is not None:
        mid = (patches.shape[1] - 1) / 2
        visible_x = np.array([np.where(patches == objects["index"][row])[1].mean() for row in rows])
        rows = rows[visible_x < mid if side == "left" else visible_x > mid]
    if not rows.size:
        return None
    offset = np.maximum(np.abs(objects["center"][rows] - position) - objects["half"][rows], 0)
    return int(rows[np.argmin(np.sum(offset**2, axis=1))])
