"""Live drone: the trained policy flies in real time in free flight; steer it from a browser.

Waypoint commands use observed city landmarks and can scan for unseen targets. Gemma
optionally translates language into text-only intents; PPO flies numeric waypoints.
Dragging a box selects a visible city object directly. Only the separate image-goal
checkpoint path uses goal crops.
In free flight the city edge and a 100 m ceiling bound the scene, and crashes restart it.

    nix develop path:sim --command .venv/bin/python sim/python/live.py \
        --checkpoint runs/drone5-mean-seed0/best.pt [--gemma]
    open http://127.0.0.1:8790/
"""
from __future__ import annotations

import argparse
import io
import json
import os
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "sim/python"), str(ROOT / "src")]

from agent import Agent, summarize  # noqa: E402
from city_commands import Landmarks, SCAN_SECONDS, Scan, parse_move, parse_plan, planner_prompt  # noqa: E402
from references import ReferenceLibrary  # noqa: E402
from gemma_goal import MATCH_IOU, ask, detect, iou, project_boxes, rotate, start_camera  # noqa: E402
from sim_rl.artifacts import DEFAULT_LIBRARY
from sim_rl.protocol import TEST_STYLE
from sim_rl.policies import build_policy
from sim_rl.checkpoints import load_checkpoint, validate_checkpoint
from sim_rl.curriculum import fixed_lanes  # noqa: E402
from sim_rl.features import checkpoint_features, crop_goals, square_goal_box  # noqa: E402
from sim_rl.memory import CELL, GRID, SpatialMemory, observe as observe_memory  # noqa: E402
from sim_rl.model import EXPLORE_COMMAND, GOAL_COMMAND, deterministic_action  # noqa: E402
from sim_rl.native import CudaEnv  # noqa: E402
from sim_rl.perception import CLASSES, patch_rays  # noqa: E402
from sim_rl.tracks import CLASS_THRESHOLD, ObjectTracks  # noqa: E402

PAGE = ROOT / "sim/live"
PAGES = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"),
         "/style.css": ("style.css", "text/css; charset=utf-8")}
TARGET_CLASSES = ("building", "vehicle", "vegetation", "prop")
MEMORY_IMAGE_EVERY = 6           # control ticks between spatial-memory map images (5 Hz at 30 Hz)
VEHICLE = CLASSES.index("vehicle")


def jpeg(image):
    """float [3,H,W] in [0,1] on GPU -> JPEG bytes."""
    array = (image.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


class Pilot:
    """Owns the simulator, encoder and policy; runs on the main thread."""

    def __init__(self, args):
        saved = load_checkpoint(args.checkpoint)
        meta = saved["metadata"]
        self.waypoint = meta["policy_mode"] == "waypoint"
        if self.waypoint and args.gemma and args.adapter is not None:
            raise RuntimeError("Waypoint Gemma uses text intents; omit the image-grounding --adapter.")
        self.checkpoint = {"path": str(args.checkpoint), "steps": meta["steps"], "live_goal_refresh": False,
                           "waypoint": self.waypoint}
        self.device = torch.device("cuda:0")
        self.features = checkpoint_features(meta, self.device)
        start = tuple(meta["start_distance"]) if self.waypoint else None
        self.env = CudaEnv(DEFAULT_LIBRARY, 1, args.seed, meta["width"], meta["height"], TEST_STYLE,
                           meta["control_mode"], start_distance=start)
        self.hz, self.appearance = args.hz, args.appearance
        layout = json.loads((self.env.city_path / "layout.json").read_text())
        targets = [i for i, o in enumerate(layout["objects"]) if o["class"] in TARGET_CLASSES]
        lo = np.array([layout["objects"][i]["min"] for i in targets], dtype=float)
        hi = np.array([layout["objects"][i]["max"] for i in targets], dtype=float)
        self.objects = {"index": np.array(targets), "center": (lo + hi) / 2, "half": (hi - lo) / 2,
                        "class": np.array([layout["objects"][i]["class"] for i in targets]),
                        "asset": np.array([layout["objects"][i]["asset"] for i in targets])}
        self.object_info = {i: {"asset": layout["objects"][i]["asset"],
                                "object_index": i} for i in targets}
        district = self.env.metadata["district"]
        # Free flight spans the whole city; the held-out district (where episodes start) is outlined.
        self.map = {"district": [*district["min"], *district["max"]],
                    "city_half_extent": self.env.metadata["city"]["half_extent_m"],
                    "objects": [[round(c[0], 2), round(c[2], 2), round(h[0], 2), round(h[2], 2), cls]
                                for c, h, cls in zip(self.objects["center"], self.objects["half"], self.objects["class"])]}
        self.gemma = None
        if args.gemma:
            from transformers import AutoProcessor
            from gemma_goal import load_gemma
            model = load_gemma(args.model, args.gemma_4bit)
            if args.adapter is not None:   # grounding LoRA (gemma_tune.py); planning runs without it
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, args.adapter).eval()
            self.gemma = (model, AutoProcessor.from_pretrained(args.model))
        # Type references for objects Gemma names but cannot box yet (category goals, references.py).
        self.references = (ReferenceLibrary(args.references, self.device)
                           if args.references and (args.references / "index.json").exists() else None)
        self.requests = queue.Queue()
        self.lock = threading.Lock()
        self.frame, self.goal_image, self.frame_id = b"", b"", 0
        self.status = {"message": "starting"}
        self.paused, self.error, self.last_outcome = False, None, None
        self.goal_revision = 0
        # Kept alive while native reads it on the stream (retarget is asynchronous).
        self.retarget = None
        with self.env.execution():
            validate_checkpoint(saved, self.env, self.features)
            self.policy = build_policy(self.env, self.features, saved)
            if self.waypoint:
                self.grid = (self.env.height // 16, self.env.width // 16)
                self.rays = patch_rays(*self.grid, self.env.metadata["camera"], self.device)
                self.landmarks = Landmarks(self.objects)
                self.scan_action = torch.zeros((1, 4), device=self.device)
            self.policy.eval()
            self.hidden = torch.zeros((1, self.policy.hidden_size), device=self.device)
            self.starts = torch.ones(1, device=self.device)
            self.command = torch.full((1,), GOAL_COMMAND, dtype=torch.long, device=self.device)
            self.spatial = (SpatialMemory(1, self.env.height // 16, self.env.width // 16, self.env.metadata["camera"],
                                          self.device) if self.policy.spatial else None)
            self.tracks = ObjectTracks(1, self.device) if self.spatial is not None else None
            self.memory_image, self.memory_info = b"", None
            self.agent, self.agent_info, self.steps = None, None, 0
            self.lanes = fixed_lanes(self.device, appearance=args.appearance)
            self.env.write_curriculum(self.lanes)
            self.env.set_free_flight(True)
            self.new_episode(args.seed if self.waypoint else int.from_bytes(os.urandom(7), "little"))

    # --- episode and goal management (simulator thread only) -------------------------------
    def new_episode(self, seed):
        self.env.reset(seed)
        self.starts.fill_(1)   # fresh recurrent state, memory map and car tracks
        self.agent = None
        if self.waypoint:
            self.landmarks.seen.clear()
            self._observe_landmarks()
            self.clear_waypoint()
            self.last_outcome = None
            return
        self.command.fill_(GOAL_COMMAND)
        self.catalog_goal()

    def clear_waypoint(self):
        self.scan = None
        self.hidden.zero_()
        self.goal_revision += 1
        self.goal_started = time.monotonic()
        self.goal_info = {"source": "waiting for an instruction", "object_index": None,
                          "revision": self.goal_revision, "distance_at_selection_m": None}

    def catalog_goal(self):
        """Goal = the current episode's catalog goal crop (what the drone was asked to find)."""
        if self.waypoint:
            self.clear_waypoint()
            self.last_outcome = None
            return
        self.env.render_goals(int(self.env.catalog_index[0]))
        crop = crop_goals(self.env.goal_views[:1], self.env.goal_crops[:1])
        self.set_goal(crop, "catalog goal")

    def set_goal(self, crop, source, box=None, match_iou=None, fresh=True):
        """A new goal resets the recurrent state and the old goal's map evidence; what the drone has
        looked at and the car tracks stay. ``fresh=False`` (the same target re-boxed) only updates
        the goal image, as the training-time goal refresh does."""
        self.goal = self.features.goal_embedding(crop)
        if fresh:
            self.hidden.zero_()
            if self.spatial is not None:
                self.spatial.map[:, 0].zero_()
        self.goal_revision += 1
        self.goal_started = time.monotonic()
        d = self.env.diagnostics[0].cpu().numpy()
        distance = float(np.linalg.norm(np.maximum(np.abs(d[:3] - d[3:6]) - d[24:27], 0)))
        with self.lock:
            self.goal_image = jpeg(crop[0])
            self.goal_info = {"source": source, "box": box, "revision": self.goal_revision,
                              "match_iou": match_iou, "distance_at_selection_m": round(distance, 2)}

    def _patch_objects(self):
        return self.env.patch_object[0].cpu().numpy().reshape(self.grid)

    def box_goal(self, box, source):
        """Retarget to the city object framed by a normalized image box."""
        diagnostics = self.env.diagnostics.cpu().numpy().astype(float)
        eye, forward, up = start_camera(diagnostics, self.env.metadata)
        camera = self.env.metadata["camera"]
        overlap = iou(np.array(box), project_boxes(eye[0], forward[0], up[0], self.objects["center"],
                                                   self.objects["half"], camera))
        if self.waypoint:
            visible = self._observe_landmarks()
            eligible = np.zeros_like(overlap, dtype=bool)
            eligible[visible] = True
            overlap[~eligible] = 0
        best = int(overlap.argmax())
        if overlap[best] < MATCH_IOU:
            raise RuntimeError(f"{source}: box does not match a visible city object (IoU {overlap[best]:.2f})")
        if self.waypoint:
            self._move_to_object(best, source)
            return
        same = (int(self.command[0]) == GOAL_COMMAND and self.goal_info.get("source") != "explore"
                and int(diagnostics[0, 27]) == int(self.objects["index"][best]))
        square = square_goal_box(torch.tensor([box], device=self.device))
        crop = crop_goals(self.env.obs, square)
        self._retarget_object(best)
        self.set_goal(crop, f"{source}: {self.objects['asset'][best]}", box=box, match_iou=round(float(overlap[best]), 3),
                      fresh=not same)

    def _retarget_object(self, row):
        center, half = self.objects["center"][row], self.objects["half"][row]
        object_index = int(self.objects["index"][row])
        layout_class = self.env.layout_classes.index(self.objects["class"][row])
        self.retarget = torch.tensor([[*center, object_index, *half, layout_class]],
                                     device=self.device, dtype=torch.float32)
        self.env.retarget(self.retarget)

    def _move_to_object(self, row, source):
        self.scan = None
        self._retarget_object(row)
        self.hidden.zero_()
        self.starts.fill_(1)
        self.last_outcome = None
        self.goal_revision += 1
        self.waypoint_steps = 0
        self.goal_started = time.monotonic()
        d = self.env.diagnostics[0].cpu().numpy()
        distance = float(np.linalg.norm(np.maximum(np.abs(d[:3] - d[3:6]) - d[24:27], 0)))
        self.goal_info = {"source": f"{source}: {self.objects['asset'][row]}",
                          "object_index": int(self.objects["index"][row]),
                          "revision": self.goal_revision,
                          "distance_at_selection_m": round(distance, 2)}

    def instruct(self, text):
        """Route waypoint missions to the city planner, separate from legacy image goals."""
        if self.waypoint:
            self._instruct_waypoint(text)
            return
        if self.gemma is None:
            raise RuntimeError("start live.py with --gemma to use text instructions")
        if self.spatial is not None:
            self.agent = Agent(text, self.gemma, self.policy.commands > 1)
            return
        model, processor = self.gemma
        box, _, latency = detect(model, processor, Image.fromarray(self.camera_frame()), text)
        if box is None:
            raise RuntimeError(f'Gemma could not ground "{text}" ({latency:.1f} s). Goal unchanged.')
        self.box_goal(box, f'Gemma: "{text}" ({latency:.1f} s)')

    def _observe_landmarks(self):
        return self.landmarks.observe(self._patch_objects(), self.steps)

    @staticmethod
    def _waypoint_heading(diagnostics):
        return rotate(diagnostics[6:10], np.array([0.0, 0.0, -1.0]))

    def _instruct_waypoint(self, text):
        visible = self._observe_landmarks()
        intent = parse_move(text)
        source = f'"{text}"'
        if intent is None and self.gemma is not None:
            model, processor = self.gemma
            plan, latency = ask(model, processor, None, planner_prompt(text, self.landmarks.recent()), 96)
            intent = parse_plan(plan, text)
            source = f'Gemma ({latency:.1f} s): "{text}"'
        if intent is None:
            raise RuntimeError('Unsupported command. Try "Move to a building", "Look around", '
                               'or "Return to object #123" using a remembered ID.')
        diagnostics = self.env.diagnostics[0].cpu().numpy()
        position, forward = diagnostics[:3], self._waypoint_heading(diagnostics)
        if not intent.exploratory:
            for candidates, context in ((visible, "Visible"), (self.landmarks.seen, "Memory")):
                row = self.landmarks.select(intent, candidates, position, forward)
                if row is not None:
                    self._move_to_object(row, f"{context} · {source}")
                    return
            if intent.object_index is not None:
                raise RuntimeError(f"Object #{intent.object_index} has not been observed. Waypoint unchanged.")
        self.clear_waypoint()
        self.last_outcome = None
        self.scan = Scan(intent, source, position, forward)
        self.goal_info["source"] = f"Searching · {source}"

    def _tick_scan(self, diagnostics):
        scan = self.scan
        complete = scan.observe_heading(self._waypoint_heading(diagnostics))
        exhausted = scan.steps >= SCAN_SECONDS * self.env.control_hz
        if self.steps % 5 == 0 or complete or exhausted:
            visible = self._observe_landmarks()
            if not scan.intent.exploratory:
                row = self.landmarks.select(scan.intent, visible, scan.position, scan.forward)
                if row is not None:
                    self._move_to_object(row, f"Discovered · {scan.source}")
                    return None, None, True
        if complete or exhausted:
            self.clear_waypoint()
            outcome = "scan incomplete" if not complete else "scan complete" if scan.intent.exploratory else "not found"
            return None, outcome, False
        # The native velocity controller does not yaw on the ground without positive climb.
        self.scan_action[0, 2] = min(0.30, max(0.0, 1.4 - float(diagnostics[1])))
        self.scan_action[0, 3] = 0.55 * scan.direction
        self.env.step(self.scan_action)
        self.steps += 1
        scan.steps += 1
        outcome = None
        if bool(self.env.done[0]):
            outcome = "collision" if bool(self.env.collision[0]) else "left the city"
        return self.scan_action[0].tolist(), outcome, False

    def camera_frame(self):
        return (self.env.obs[0].clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()

    def explore(self):
        """Explore command: no goal and no goal evidence; the memory keeps what was seen. Continuing
        an explore skill keeps the policy's recurrent state."""
        if int(self.command[0]) == EXPLORE_COMMAND:
            return
        self.command.fill_(EXPLORE_COMMAND)
        self.goal = torch.zeros_like(self.goal)
        self.hidden.zero_()
        if self.spatial is not None:
            self.spatial.map[:, 0].zero_()
        with self.lock:
            self.goal_info = {**self.goal_info, "source": "explore", "revision": self.goal_revision}

    def think(self, skill_ended):
        """Agent planning step (simulated time waits while Gemma answers)."""
        agent = self.agent
        summary = summarize(self.spatial, self.tracks, agent.elapsed(self.steps), agent.skill)
        action, text, latency = agent.plan(self.steps, Image.fromarray(self.camera_frame()), summary)
        note = f"{latency:.1f} s"
        if action is None:
            note += f", unparsed: {text[:120]}"
        elif action["action"] == "explore":
            self.explore()
        elif action["action"] == "go" and action["box"] is None:
            phrase = self.references.match(action["label"]) if self.references is not None else None
            if phrase is None:
                note += f", {action['label']} not visible"
            else:
                # Search by type: the pilot looks for anything like the reference until Gemma can box
                # the instance, whose crop then replaces it (success is only the instance).
                source = f"type reference: {phrase}"
                self.command.fill_(GOAL_COMMAND)
                self.set_goal(self.references.image(phrase), source, fresh=self.goal_info.get("source") != source)
                note += f", {action['label']} not visible: searching by the {phrase} reference"
        elif action["action"] == "go":
            try:
                self.box_goal(action["box"], f"agent: {action['label']}")
                self.command.fill_(GOAL_COMMAND)
            except RuntimeError as error:
                note += f", {error}"
        with self.lock:
            self.agent_info = {"instruction": agent.instruction, "action": action, "note": note,
                               "answer": agent.answer, "summary": summary,
                               "history": [h["action"] for h in agent.history][-8:]}

    def handle(self, request):
        kind, payload = request
        try:
            if kind == "box":
                self.box_goal(payload, "your box")
            elif kind == "instruct":
                self.instruct(payload)
            elif kind == "new":
                self.new_episode(int.from_bytes(os.urandom(7), "little"))
            elif kind == "pause":
                self.paused = not self.paused
            elif kind == "catalog":
                self.catalog_goal()
            self.error = None
        except RuntimeError as error:
            self.error = str(error)

    # --- control loop -------------------------------------------------------------------------
    @torch.no_grad()
    def tick(self):
        if self.waypoint:
            self.tick_waypoint()
            return
        cls, tokens = self.features.observe(self.env)
        if self.paused:
            # The memory integrates motion, so it only advances while flying.
            _, logits = self.policy.attention(self.goal, cls, tokens)
        else:
            memory = self.remember(cls, tokens) if self.spatial is not None else None
            inputs, logits = self.policy.actor_inputs_and_features(cls, tokens, self.goal, self.env.proprio,
                                                                   self.env.privileged, memory, self.command)
        probs = logits.softmax(-1)[0]
        frame = jpeg(self.env.obs[0])
        privileged = self.env.privileged[0].cpu().numpy()
        diagnostics = self.env.diagnostics[0].cpu().numpy()
        peak = int(probs[:-1].argmax())
        in_view = float(1 - probs[-1])
        if self.paused:
            self.publish(frame, privileged, diagnostics, peak, in_view, None)
            return
        mean, self.hidden = self.policy.step(inputs, self.hidden, self.starts)
        action = deterministic_action(mean).contiguous()
        self.env.step(action)
        self.steps += 1
        self.starts.copy_(self.env.done)
        outcome = None
        if bool(self.env.success[0] > 0.5):
            outcome = "success"   # free flight: reported once, the drone keeps holding there
        if bool(self.env.done[0] > 0.5):
            outcome = "collision" if bool(self.env.collision[0] > 0.5) else "left the city"
        self.publish(frame, privileged, diagnostics, peak, in_view, outcome, action[0].tolist())
        if bool(self.env.done[0] > 0.5):
            # Publish the pre-action frame with its own goal before adopting the reset episode.
            self.agent = None
            self.command.fill_(GOAL_COMMAND)
            self.catalog_goal()
        elif self.agent is not None and self.agent.due(self.steps, outcome == "success"):
            self.think(outcome == "success")

    @torch.no_grad()
    def tick_waypoint(self):
        frame = jpeg(self.env.obs[0])
        privileged = self.env.privileged[0].cpu().numpy()
        diagnostics = self.env.diagnostics[0].cpu().numpy()
        action, outcome = None, None
        active = self.goal_info["object_index"] is not None and self.last_outcome is None
        if not self.paused and self.scan is not None:
            action, outcome, retargeted = self._tick_scan(diagnostics)
            if retargeted:
                return  # Publish the next camera frame with the new target diagnostics.
        elif active and not self.paused:
            if self.steps % 5 == 0:
                self._observe_landmarks()
            _, tokens = self.features.observe(self.env)
            obstacles = self.policy.waypoint_obstacles(tokens, self.env.proprio, self.rays, self.grid)
            inputs = self.policy.actor_inputs(None, None, None, self.env.proprio, None, obstacles=obstacles)
            mean, self.hidden = self.policy.step(inputs, self.hidden, self.starts)
            command = deterministic_action(mean).contiguous()
            self.env.step(command)
            self.steps += 1
            self.waypoint_steps += 1
            self.starts.copy_(self.env.done)
            action = command[0].tolist()
            if bool(self.env.success[0]):
                outcome = "success"
            elif bool(self.env.done[0]):
                outcome = "collision" if bool(self.env.collision[0]) else "left the city"
            elif self.waypoint_steps >= self.env.horizon:
                outcome = "timeout"
        self.publish(frame, privileged, diagnostics, None, None, outcome, action)
        if outcome in ("collision", "left the city"):
            self.clear_waypoint()
            self.landmarks.seen.clear()
            self._observe_landmarks()

    def remember(self, cls, tokens):
        """Spatial-memory tick; the map image for the viewer is refreshed every MEMORY_IMAGE_EVERY ticks.
        Its placement on the overhead map uses the simulator pose at the memory's reset (display only)."""
        if bool(self.starts[0] > 0.5):
            d = self.env.diagnostics[0].cpu().numpy()
            q = d[6:10]
            forward = -np.array([2 * (q[0] * q[2] + q[3] * q[1]), 1 - 2 * (q[0] ** 2 + q[1] ** 2)])
            self.memory_info = {"origin": [float(d[0]), float(d[2])],
                                "forward": (forward / max(np.linalg.norm(forward), 1e-6)).round(5).tolist(),
                                "cell_m": CELL, "grid": GRID, "revision": 0}
        memory = observe_memory(self.policy, self.spatial, cls, tokens, self.goal, self.env.proprio, self.starts,
                                (self.command == GOAL_COMMAND).float())
        self.tracks.reset(self.starts)
        ranges = (self.spatial.points - self.spatial.position[:, None]).norm(dim=-1)
        cars = (self.spatial.classes[..., VEHICLE] >= CLASS_THRESHOLD) & (self.spatial.depth > 0)
        self.tracks.update(self.spatial.points, ranges, cars)
        if self.frame_id % MEMORY_IMAGE_EVERY == 0:
            evidence, seen = self.spatial.map[0].clamp(0, 1).cpu().numpy()
            rgba = np.zeros((GRID, GRID, 4), dtype=np.uint8)
            rgba[..., :3] = np.where(evidence[..., None] > 0.05, [255, 190, 40], [70, 120, 190])
            rgba[..., 3] = np.round(np.maximum(evidence * 230, seen * 70)).astype(np.uint8)
            buffer = io.BytesIO()
            Image.fromarray(rgba, "RGBA").save(buffer, "PNG")
            with self.lock:
                self.memory_image = buffer.getvalue()
                self.memory_info = {**self.memory_info, "revision": self.frame_id}
        return memory

    def publish(self, frame, privileged, diagnostics, peak, in_view, outcome, action=None):
        p, c, h = diagnostics[0:3], diagnostics[3:6], diagnostics[24:27]
        distance = float(np.linalg.norm(np.maximum(np.abs(p - c) - h, 0)))
        q = diagnostics[6:10]
        forward = np.array([2 * (q[0] * q[2] + q[3] * q[1]), 0.0, 1 - 2 * (q[0] ** 2 + q[1] ** 2)]) * -1
        visible = bool(privileged[14] > 0.5)
        rows, columns = self.env.height // 16, self.env.width // 16
        px = 2 * (peak % columns + 0.5) / columns - 1 if peak is not None else 0
        py = 1 - 2 * (peak // columns + 0.5) / rows if peak is not None else 0
        x0, y0, x1, y1 = privileged[25:29]
        on_target = bool(x0 <= px <= x1 and y0 <= py <= y1) if visible and in_view is not None and in_view > 0.5 else None
        with self.lock:
            self.frame, self.frame_id = frame, self.frame_id + 1
            if outcome is not None:
                self.last_outcome = outcome
            self.status = {
                "frame": self.frame_id, "paused": self.paused, "error": self.error,
                "position": p.round(2).tolist(), "heading": [float(forward[0]), float(forward[2])],
                "target": {"center": c.round(2).tolist(), "half": h.round(2).tolist(),
                           **self.object_info[int(diagnostics[27])],
                           "class": self.env.layout_classes[int(diagnostics[14])], "visible": visible,
                           "in_frustum": bool(privileged[20] > 0.5),
                           "box": privileged[25:29].round(3).tolist()},
                "distance_m": round(distance, 2), "speed_mps": round(float(np.linalg.norm(diagnostics[10:13])), 2),
                "altitude_m": round(float(p[1]), 2), "hold": round(float(privileged[24]), 2),
                "clock_s": round(float(diagnostics[17]) / self.env.control_hz, 1),
                "saliency": None if peak is None else {"peak": peak, "in_view": round(in_view, 3),
                                                        "grid": [rows, columns], "on_target": on_target},
                "action": None if action is None else [round(a, 2) for a in action],
                "goal": {**self.goal_info, "age_s": round(time.monotonic() - self.goal_started, 1)},
                "checkpoint": self.checkpoint, "last_outcome": self.last_outcome,
                "gemma": self.gemma is not None, "memory": self.memory_info, "agent": self.agent_info,
                "city_memory": ({"seen": len(self.landmarks.seen), "recent": self.landmarks.recent(),
                                 "scan_degrees": None if self.scan is None else round(
                                     max(0.0, self.scan.swept) * 180 / np.pi)}
                                if self.waypoint else None),
            }

    def run(self):
        period = 1.0 / self.hz
        with self.env.execution():
            while True:
                started = time.monotonic()
                while not self.requests.empty():
                    self.handle(self.requests.get())
                self.tick()
                time.sleep(max(0.0, period - (time.monotonic() - started)))


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "LiveDrone/1.0"

    def log_message(self, *_):
        pass

    def send(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        pilot = self.server.pilot
        path = urlsplit(self.path).path
        if path in PAGES:
            name, content_type = PAGES[path]
            return self.send(200, (PAGE / name).read_bytes(), content_type)
        if path == "/state":
            with pilot.lock:
                body = json.dumps(pilot.status).encode()
            return self.send(200, body, "application/json")
        if path == "/map":
            return self.send(200, json.dumps(pilot.map).encode(), "application/json")
        if path == "/goal.jpg":
            with pilot.lock:
                body = pilot.goal_image
            return self.send(200, body, "image/jpeg")
        if path == "/memory.png":
            with pilot.lock:
                body = pilot.memory_image
            return self.send(200 if body else 404, body or b"no spatial memory\n", "image/png" if body else "text/plain")
        if path == "/stream":
            return self.stream(pilot)
        self.send(404, b"not found\n", "text/plain")

    def stream(self, pilot):
        """MJPEG: one part per published frame."""
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        last = -1
        try:
            while True:
                with pilot.lock:
                    frame, frame_id = pilot.frame, pilot.frame_id
                if frame_id != last and frame:
                    last = frame_id
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n")
                    self.wfile.flush()
                time.sleep(0.01)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        pilot = self.server.pilot
        path = urlsplit(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(length) or b"{}") if 0 <= length <= 4096 else None
            if path == "/box":
                box = [float(v) for v in body["box"]]
                if len(box) != 4 or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
                    raise ValueError
                pilot.requests.put(("box", box))
            elif path == "/instruct":
                instruction = body["instruction"]
                text = instruction.strip() if isinstance(instruction, str) else ""
                if not 0 < len(text) <= 300:
                    raise ValueError
                pilot.requests.put(("instruct", text))
            elif path in ("/new", "/pause", "/catalog"):
                pilot.requests.put((path[1:], None))
            else:
                return self.send(404, b"not found\n", "text/plain")
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            return self.send(400, b"bad request\n", "text/plain")
        self.send(202, b"{}", "application/json")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/drone11-v4-memory-explore-seed0/best.pt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--hz", type=float, default=30.0, help="control rate of the live loop (30 = real time)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--appearance", type=float, default=1.0)
    parser.add_argument("--gemma", action="store_true", help="load Gemma 4 for visual descriptions or mission planning")
    parser.add_argument("--model", default="google/gemma-4-E4B-it")
    parser.add_argument("--gemma-4bit", action="store_true", help="4-bit NF4 Gemma language model (fits 8 GB)")
    parser.add_argument("--adapter", type=Path, help="grounding LoRA for the agent's boxes (runs/gemma-tune/lora-sum)")
    parser.add_argument("--references", type=Path, default=ROOT / "runs/reference-library",
                        help="type reference library (references.py) for objects not yet boxable")
    args = parser.parse_args()
    pilot = Pilot(args)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    server.pilot = pilot
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Live drone: http://{args.host}:{args.port}/", flush=True)
    pilot.run()


if __name__ == "__main__":
    main()
