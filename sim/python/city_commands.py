"""Text intents, camera-observed landmark memory and bounded waypoint discovery."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re

import numpy as np
import torch

_TYPES = ("building", "car", "vehicle", "truck", "van", "taxi", "house")
_NON_CAR_ASSETS = ("cars:delivery", "cars:truck", "cars:van")
_MOVE = re.compile(
    r"(?:(?:move|go|fly|return) to|find|look for) (?:(?:the|a) )?(?:(?:nearest|closest) )?"
    + rf"({'|'.join(_TYPES)})(?: (?:on|to) the (left|right))?",
)
_OBJECT = re.compile(r"(?:move|go|fly|return) to (?:object|landmark) #?(\d{1,8})")
_COLOR = re.compile(r"\b(red|blue|green|yellow|black|white|orange|purple|brown|gr[ae]y|silver|pink|beige)\b",
                    re.IGNORECASE)
SCAN_SECONDS = 12

# Waypoint actor command contract: sensors 14-16 hold the target in the drone frame, 17-19 the clock and radius.
COMMAND_SCALE_M = 32
RIGHT_SENSOR, UP_SENSOR, FORWARD_SENSOR = 14, 15, 16
REMAINING_SENSOR, ACTIVE_SENSOR, RADIUS_SENSOR = 17, 18, 19


@dataclass(frozen=True)
class Intent:
    noun: str | None = None
    side: str | None = None
    object_index: int | None = None

    @property
    def exploratory(self):
        return self.noun is None and self.object_index is None


def parse_move(text: str) -> Intent | None:
    text = " ".join(text.strip().rstrip(".!?").lower().split())
    if text in ("explore", "look around", "scan"):
        return Intent()
    match = _MOVE.fullmatch(text)
    if match is not None:
        return Intent(*match.groups())
    match = _OBJECT.fullmatch(text)
    return Intent(object_index=int(match[1])) if match is not None else None


def planner_prompt(text, landmarks):
    return (
        "Translate the instruction into exactly one JSON object for a drone simulator. "
        'Use {"action":"move","target":"car"} for a target type. Include "side":"left" or "side":"right" '
        f"only when requested, relative to the starting camera. Supported types: {', '.join(_TYPES)}. "
        'For "take me to the nearest house" return {"action":"move","target":"house"}. '
        'Use {"action":"recall","object_index":123} only for an identifiable remembered landmark, '
        'or {"action":"scan"} to look around. Otherwise return {"action":"unsupported"}. '
        "Do not guess colors, identities, routes, coordinates, or boxes. Do not drop unsupported constraints. "
        f"Remembered landmarks (object index and asset): {json.dumps(landmarks)}. "
        f"Instruction: {json.dumps(text)}"
    )


def parse_plan(text: str, instruction: str) -> Intent | None:
    if _COLOR.search(instruction):
        return None  # The city landmark table has no verified color evidence.
    match = re.search(r"\{[^{}]*\}", text)
    if match is None:
        return None
    try:
        plan = json.loads(match[0])
    except ValueError:
        return None
    match plan:
        case {"action": "move", "target": noun, **options} if noun in _TYPES and options.keys() <= {"side"}:
            side = options.get("side")
            if side in (None, "left", "right"):
                return Intent(noun, side)
        case {"action": "recall", "object_index": index} if (
            len(plan) == 2 and type(index) is int and index >= 0
        ):
            return Intent(object_index=index)
        case {"action": "scan"} if len(plan) == 1:
            return Intent()
    return None


def actor_command(proprio, poses, target, remaining, radius):
    """Replace *all* native target/clock lanes with the external command contract."""
    x, y, z, w = poses[:, 3:].unbind(-1)
    forward = torch.nn.functional.normalize(torch.stack((-2 * (x*z+w*y), 2*(x*x+y*y)-1), -1), dim=-1)
    relative = target - poses[:, :3]
    fx, fz = forward.unbind(-1)
    rx, ry, rz = relative.unbind(-1)
    sensors = proprio.clone()
    sensors[:, RIGHT_SENSOR] = (-fz * rx + fx * rz) / COMMAND_SCALE_M
    sensors[:, UP_SENSOR] = ry / COMMAND_SCALE_M
    sensors[:, FORWARD_SENSOR] = -(fx * rx + fz * rz) / COMMAND_SCALE_M
    sensors[:, REMAINING_SENSOR] = remaining
    sensors[:, ACTIVE_SENSOR] = 1
    sensors[:, RADIUS_SENSOR] = radius / COMMAND_SCALE_M
    return sensors


class Landmarks:
    def __init__(self, objects):
        self.objects = objects
        self.rows = {object_index: row for row, object_index in enumerate(objects["index"])}
        self.seen = {}

    def observe(self, patches, step):
        visible = np.array([self.rows[index] for index in np.unique(patches) if index in self.rows], dtype=np.intp)
        self.seen.update(dict.fromkeys(visible.tolist(), step))
        return visible

    def select(self, intent, candidates, position, forward):
        rows = np.asarray(list(candidates), dtype=np.intp)
        objects = self.objects
        if intent.object_index is not None:
            row = self.rows.get(intent.object_index)
            return row if row in rows else None
        noun = intent.noun
        classes = objects["class"][rows]
        assets = objects["asset"][rows]
        if noun == "car":
            matches = (classes == "vehicle") & ~np.isin(assets, _NON_CAR_ASSETS)
        elif noun in ("truck", "van", "taxi"):
            matches = assets == f"cars:{noun}"
        elif noun == "house":
            matches = np.char.startswith(assets, "suburban:building")
        else:
            matches = classes == noun
        if intent.side is not None:
            right = np.array([-forward[2], 0.0, forward[0]])
            side = (objects["center"][rows] - position) @ right
            matches &= side < 0 if intent.side == "left" else side > 0
        rows = rows[matches]
        if not rows.size:
            return None
        offset = np.maximum(np.abs(objects["center"][rows] - position) - objects["half"][rows], 0)
        return int(rows[np.argmin(np.sum(offset**2, axis=1))])

    def recent(self, limit=12):
        rows = sorted(self.seen, key=self.seen.__getitem__, reverse=True)[:limit]
        return [{"object_index": int(self.objects["index"][row]), "asset": self.objects["asset"][row]}
                for row in rows]


class Scan:
    """One measured turn in place; target sides stay relative to the initial heading."""
    def __init__(self, intent, source, position, forward):
        self.intent, self.source = intent, source
        self.position, self.forward = position, forward
        self.previous_yaw = self._yaw(forward)
        self.direction = -1 if intent.side == "right" else 1
        self.swept = 0.0
        self.steps = 0

    @staticmethod
    def _yaw(forward):
        return math.atan2(-forward[0], -forward[2])

    def observe_heading(self, forward):
        yaw = self._yaw(forward)
        self.swept += self.direction * math.remainder(yaw - self.previous_yaw, math.tau)
        self.previous_yaw = yaw
        return self.swept >= math.tau
