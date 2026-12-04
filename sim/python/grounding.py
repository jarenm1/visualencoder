"""Language-goal grounding: the prompt, Gemma's box format, and camera geometry that matches boxes to
city objects. Pure numpy; no model or simulator is touched here (gemma_model.py does that)."""
from __future__ import annotations

import re

import numpy as np

# A box counts as a city object when their image boxes overlap at least this much.
MATCH_IOU = 0.3
INSTRUCTION_LIMIT = 300
# Layout classes a language goal can name (the live pilot's targets and the grounding data).
GROUNDABLE_CLASSES = ("building", "vehicle", "vegetation", "prop")
MIN_BOX_SIDE = 0.01   # normalized; thinner boxes are treated as "no box"
BOX_SCALE = 1000      # Gemma writes boxes on a 0-1000 grid


def grounding_prompt(instruction):
    """The grounding prompt Gemma answers for an instruction (training and deployment must match)."""
    return (f"A drone receives the instruction: \"{instruction}\". Find the object it should fly to in this "
            "drone camera image. Output a JSON list with that one object as {\"box_2d\": [ymin, xmin, ymax, xmax] "
            "normalized to 0-1000, \"label\": name}. Output [] if it is not visible.")


def parse_box(text):
    """First [ymin, xmin, ymax, xmax] (0-1000) in ``text`` -> normalized [x0, y0, x1, y1], or None."""
    match = re.search(r"\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]", text)
    if not match:
        return None
    y0, x0, y1, x1 = (min(max(int(v) / BOX_SCALE, 0.0), 1.0) for v in match.groups())
    box = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
    return box if box[2] - box[0] > MIN_BOX_SIDE and box[3] - box[1] > MIN_BOX_SIDE else None


def object_phrase(asset):
    """Plain noun phrase for a layout asset: 'cars:sedan-sports' -> 'sports sedan',
    'suburban:building-type-c' -> 'building', 'nature:stone_largeB' -> 'large stone'."""
    words = [re.sub(r"[A-Z]$", "", word) for word in re.split(r"[-_]", asset.split(":")[-1])]
    words = [word for word in words if len(word) > 1 and word != "type"]
    return " ".join(reversed(words)) if len(words) > 1 else words[0]


def groundable_indices(layout_objects):
    """Layout indices of the objects a language goal can name."""
    return [i for i, record in enumerate(layout_objects) if record["class"] in GROUNDABLE_CLASSES]


def object_boxes(layout_objects, indices):
    """Centres and half-sizes [k, 3] of the layout objects at ``indices`` (their min/max AABBs)."""
    lo = np.array([layout_objects[i]["min"] for i in indices], dtype=float)
    hi = np.array([layout_objects[i]["max"] for i in indices], dtype=float)
    return (lo + hi) / 2, (hi - lo) / 2


def rotate(q, v):
    """Rotate vectors v [..., 3] by unit quaternions q [..., 4] (xyzw)."""
    u, w = q[..., :3], q[..., 3:]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def start_camera(diagnostics, metadata):
    """Eye, forward, up of each env's body camera from diagnostics (position 0-2, quaternion 6-9)."""
    camera = metadata["camera"]
    tilt = camera["uptilt_rad"]
    q = diagnostics[:, 6:10]
    forward = rotate(q, np.array([0.0, np.sin(tilt), -np.cos(tilt)]))
    up = rotate(q, np.array([0.0, np.cos(tilt), np.sin(tilt)]))
    eye = diagnostics[:, 0:3] + rotate(q, np.array(camera["offset_body_m"]))
    return eye, forward, up


def project_boxes(eye, forward, up, centers, halves, camera):
    """Normalized image boxes [k, 4] (x0, y0, x1, y1, top-left origin) of world AABBs seen from one
    camera; NaN rows for boxes with a corner behind the near plane or wholly outside the frame."""
    right = np.cross(forward, up)
    half_tan = np.tan(camera["vertical_fov_rad"] / 2)
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
    corners = centers[:, None] + signs[None] * halves[:, None]
    d = corners - eye
    depth = d @ forward
    x = (d @ right) / (depth * half_tan * camera["aspect"])
    y = (d @ up) / (depth * half_tan)
    u, v = 0.5 * (x + 1), 0.5 * (1 - y)
    boxes = np.stack((u.min(1), v.min(1), u.max(1), v.max(1)), -1)
    valid = (depth > camera["near_m"]).all(1) & (boxes[:, 2] > 0) & (boxes[:, 0] < 1) & (boxes[:, 3] > 0) & (boxes[:, 1] < 1)
    boxes = boxes.clip(0, 1)
    boxes[~valid] = np.nan
    return boxes


def box_areas(boxes):
    return (boxes[..., 2] - boxes[..., 0]) * (boxes[..., 3] - boxes[..., 1])


def iou(box, boxes):
    """Intersection over union of one box [4] with each of ``boxes`` [k, 4]; NaN boxes score 0."""
    x0, y0 = np.maximum(box[0], boxes[:, 0]), np.maximum(box[1], boxes[:, 1])
    x1, y1 = np.minimum(box[2], boxes[:, 2]), np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    return np.nan_to_num(inter / (box_areas(box) + box_areas(boxes) - inter + 1e-9), nan=0.0)


def box_distance(point, center, half):
    """Metres from ``point`` to the axis-aligned box (centre, half-size); 0 inside it."""
    return np.linalg.norm(np.maximum(np.abs(point - center) - half, 0))
