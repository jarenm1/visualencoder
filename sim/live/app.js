"use strict";

// Live drone viewer: polls the simulator's /state, draws the policy and target overlays on the
// camera view and a top-down map, and sends operator commands (goal box, pause, new episode,
// instruction).

// ---- Constants ----
const POLL_INTERVAL_MS = 100;
const MAP_SPAN_M = 160;                   // metres shown around the drone
const MAP_REACH_M = MAP_SPAN_M / 2 + 15;  // objects farther than this from the drone are skipped
const TRAIL_MAX_POINTS = 900;             // the trail covers only the flight since the last teleport
const TELEPORT_JUMP_M = 10;               // a larger position jump between polls is a crash restart
const HEADING_LENGTH_M = 8;
const DRONE_RADIUS_PX = 4;
const TARGET_OUTLINE_MARGIN_M = 6;
const MIN_BOX_SIDE = 0.01;                // normalized; smaller drags are ignored
const LABEL_FONT = "12px system-ui";
const CLASS_COLOURS = { building: "#4a4a4a", vehicle: "#6a5a3a", vegetation: "#2f4a35", prop: "#3a3a52" };
const POLICY_COLOUR = "rgba(255,70,70,0.95)";
const POLICY_LABEL_COLOUR = "rgba(255,100,100,0.95)";
const TARGET_COLOUR = "rgba(255,255,255,0.9)";
const TARGET_LABEL_COLOUR = "#fff";
const DRAG_COLOUR = "rgba(120,200,255,0.95)";
const DRONE_COLOUR = "#78c8ff";
const TRAIL_COLOUR = "rgba(120,200,255,0.5)";
const PLAY_PATH = "M4 2.5v11L13 8z";
const PAUSE_PATH = "M4 2.5h3v11H4zM9 2.5h3v11H9z";
const GOAL_PLACEHOLDER = "Fly to the red car";
const WAYPOINT_PLACEHOLDER = "Move to a car, look around, or return to an object";

// ---- DOM and shared state ----
const $ = (id) => document.getElementById(id);
const overlay = $("overlay");
const ctx = overlay.getContext("2d");
const map = $("map");
const mapCtx = map.getContext("2d");
const memoryImage = new Image();

let state = null;
let layout = null;
let drag = null;
let trail = [];
let goalRevision = null;
let memoryRevision = null;

const post = (path, body = {}) => fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

// ---- Operator input ----
// Drag a box on the camera view: its normalized corners become the goal.
function normalizedPointer(event) {
  const rect = overlay.getBoundingClientRect();
  return [Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width)),
          Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height))];
}

function dragBox({ from, to }) {
  return [Math.min(from[0], to[0]), Math.min(from[1], to[1]), Math.max(from[0], to[0]), Math.max(from[1], to[1])];
}

function bindBoxSelection() {
  overlay.addEventListener("pointerdown", (event) => {
    const start = normalizedPointer(event);
    drag = { from: start, to: start };
    overlay.setPointerCapture(event.pointerId);
  });
  overlay.addEventListener("pointermove", (event) => {
    if (drag) drag.to = normalizedPointer(event);
  });
  overlay.addEventListener("pointerup", () => {
    if (!drag) return;
    const [x0, y0, x1, y1] = dragBox(drag);
    drag = null;
    if (x1 - x0 > MIN_BOX_SIDE && y1 - y0 > MIN_BOX_SIDE) post("/box", { box: [x0, y0, x1, y1] });
  });
}

function bindControls() {
  $("pause").addEventListener("click", () => post("/pause"));
  $("new").addEventListener("click", () => { trail = []; post("/new"); });
  $("catalog").addEventListener("click", () => post("/catalog"));
  $("instruct").addEventListener("submit", (event) => {
    event.preventDefault();
    const text = $("instruction").value.trim();
    if (text) { post("/instruct", { instruction: text }); $("instruction").value = ""; }
  });
}

// ---- Camera overlay ----
// The target box is drawn only when it is meaningful: always for goal crops, and for waypoint
// flight only when the goal is tied to a simulator object.
function targetAnnotated(state) {
  return !state.checkpoint.waypoint || state.goal.object_index != null;
}

function drawPolicyPeak(state, width, height) {
  const [rows, columns] = state.saliency.grid;
  const peak = state.saliency.peak;
  const cellLeft = (peak % columns) * width / columns;
  const cellTop = Math.floor(peak / columns) * height / rows;
  ctx.strokeStyle = POLICY_COLOUR;
  ctx.lineWidth = 2;
  ctx.strokeRect(cellLeft, cellTop, width / columns, height / rows);
  ctx.fillStyle = POLICY_LABEL_COLOUR;
  ctx.font = LABEL_FONT;
  ctx.fillText("policy", Math.min(width - 42, cellLeft), Math.max(12, cellTop - 4));
}

function drawTargetBox(state, width, height) {
  const [bx0, by0, bx1, by1] = state.target.box;
  const left = (bx0 + 1) / 2 * width;
  const top = (1 - by1) / 2 * height;
  ctx.strokeStyle = TARGET_COLOUR;
  ctx.lineWidth = 1.5;
  ctx.strokeRect(left, top, (bx1 - bx0) / 2 * width, (by1 - by0) / 2 * height);
  ctx.fillStyle = TARGET_LABEL_COLOUR;
  ctx.font = LABEL_FONT;
  ctx.fillText(`GT #${state.target.object_index}`, Math.max(0, left), Math.max(12, top - 4));
}

function drawDragBox(width, height) {
  ctx.strokeStyle = DRAG_COLOUR;
  ctx.setLineDash([6, 4]);
  ctx.strokeRect(drag.from[0] * width, drag.from[1] * height,
                 (drag.to[0] - drag.from[0]) * width, (drag.to[1] - drag.from[1]) * height);
  ctx.setLineDash([]);
}

function drawOverlay() {
  const width = overlay.width, height = overlay.height;
  ctx.clearRect(0, 0, width, height);
  if (state) {
    if (state.saliency?.in_view > 0.5) drawPolicyPeak(state, width, height);
    if (state.target.visible && targetAnnotated(state)) drawTargetBox(state, width, height);
  }
  if (drag) drawDragBox(width, height);
  requestAnimationFrame(drawOverlay);
}

// ---- Top-down map ----
// Maps world x/z to canvas pixels, centred on the drone.
function mapProjection([x, , z]) {
  const scale = map.width / MAP_SPAN_M;
  return {
    scale,
    px: (wx) => (wx - x) * scale + map.width / 2,
    pz: (wz) => (wz - z) * scale + map.height / 2,
  };
}

// The policy's spatial memory (top-down, in the frame where it last reset): amber = goal evidence,
// blue = looked at. Placed with the simulator pose at that reset, so drift in the drone's own
// dead reckoning shows as misalignment with the city.
function drawMemory(px, pz, scale) {
  const memory = state.memory;
  if (!memory || !memoryImage.complete || memoryImage.naturalWidth === 0) return;
  const [fx, fz] = memory.forward;
  const [ox, oz] = memory.origin;
  const cellPx = scale * memory.cell_m;
  const halfCells = memory.grid / 2;
  // Image column = memory forward axis, row = memory left axis; world left of forward is (fz, -fx).
  mapCtx.save();
  mapCtx.setTransform(cellPx * fx, cellPx * fz, cellPx * fz, -cellPx * fx,
                      px(ox) - cellPx * halfCells * (fx + fz), pz(oz) - cellPx * halfCells * (fz - fx));
  mapCtx.imageSmoothingEnabled = false;
  mapCtx.drawImage(memoryImage, 0, 0);
  mapCtx.restore();
}

function drawCityBounds(px, pz, scale) {
  const edge = layout.city_half_extent;
  mapCtx.strokeStyle = "#5a3a3a";
  mapCtx.strokeRect(px(-edge), pz(-edge), 2 * edge * scale, 2 * edge * scale);
  const [minX, minZ, maxX, maxZ] = layout.district;
  mapCtx.strokeStyle = "#333";
  mapCtx.strokeRect(px(minX), pz(minZ), (maxX - minX) * scale, (maxZ - minZ) * scale);
}

function drawObjects(px, pz, scale, x, z) {
  for (const [ox, oz, hx, hz, cls] of layout.objects) {
    if (Math.abs(ox - x) > MAP_REACH_M || Math.abs(oz - z) > MAP_REACH_M) continue;
    mapCtx.fillStyle = CLASS_COLOURS[cls] ?? "#444";
    mapCtx.fillRect(px(ox - hx), pz(oz - hz), 2 * hx * scale, 2 * hz * scale);
  }
}

function drawTargetOutline(px, pz, scale) {
  const t = state.target;
  mapCtx.strokeStyle = "#e6e6e6";
  mapCtx.lineWidth = 1.5;
  mapCtx.strokeRect(px(t.center[0] - t.half[0]), pz(t.center[2] - t.half[2]),
                    2 * t.half[0] * scale, 2 * t.half[2] * scale);
  mapCtx.strokeStyle = "rgba(230,230,230,0.25)";
  mapCtx.beginPath();
  mapCtx.arc(px(t.center[0]), pz(t.center[2]),
             (Math.max(t.half[0], t.half[2]) + TARGET_OUTLINE_MARGIN_M) * scale, 0, 2 * Math.PI);
  mapCtx.stroke();
}

function recordTrail(x, z) {
  trail.push([x, z]);
  if (trail.length > TRAIL_MAX_POINTS) trail.shift();
}

function drawTrail(px, pz) {
  mapCtx.strokeStyle = TRAIL_COLOUR;
  mapCtx.beginPath();
  trail.forEach(([tx, tz], i) => (i ? mapCtx.lineTo(px(tx), pz(tz)) : mapCtx.moveTo(px(tx), pz(tz))));
  mapCtx.stroke();
}

function drawDrone(px, pz, x, z) {
  const [hx, hz] = state.heading;
  mapCtx.fillStyle = DRONE_COLOUR;
  mapCtx.beginPath();
  mapCtx.arc(px(x), pz(z), DRONE_RADIUS_PX, 0, 2 * Math.PI);
  mapCtx.fill();
  mapCtx.strokeStyle = DRONE_COLOUR;
  mapCtx.beginPath();
  mapCtx.moveTo(px(x), pz(z));
  mapCtx.lineTo(px(x + hx * HEADING_LENGTH_M), pz(z + hz * HEADING_LENGTH_M));
  mapCtx.stroke();
}

function drawMap() {
  if (!layout || !state) return;
  const [x, , z] = state.position;
  const { px, pz, scale } = mapProjection(state.position);
  mapCtx.clearRect(0, 0, map.width, map.height);
  drawCityBounds(px, pz, scale);
  drawObjects(px, pz, scale, x, z);
  drawMemory(px, pz, scale);
  if (targetAnnotated(state)) drawTargetOutline(px, pz, scale);
  recordTrail(x, z);
  drawTrail(px, pz);
  drawDrone(px, pz, x, z);
}

// ---- Panels ----
function resetTrailOnTeleport(previous, next) {
  if (!previous) return;
  const [ax, , az] = previous.position, [bx, , bz] = next.position;
  if (Math.hypot(bx - ax, bz - az) > TELEPORT_JUMP_M) trail = [];
}

function renderControls(state, waypoint) {
  $("pause-icon").setAttribute("d", state.paused ? PLAY_PATH : PAUSE_PATH);
  $("instruct").hidden = !(state.gemma || waypoint);
  $("instruction").placeholder = waypoint ? WAYPOINT_PLACEHOLDER : GOAL_PLACEHOLDER;
  $("catalog").setAttribute("aria-label", waypoint ? "Clear waypoint" : "Back to the episode's own goal");
  $("goal").hidden = waypoint;
  $("legend-crop").hidden = waypoint;
  $("legend-patch").hidden = waypoint;
  $("legend-waypoint").hidden = !waypoint;
}

function renderGoalImages(state, goal, waypoint) {
  if (!waypoint && goal.revision !== goalRevision) {
    goalRevision = goal.revision;
    $("goal").src = `/goal.jpg?${goalRevision}`;
  }
  if (state.memory && state.memory.revision !== memoryRevision) {
    memoryRevision = state.memory.revision;
    memoryImage.src = `/memory.png?${memoryRevision}`;
  }
  $("goal").title = goal.source || "";
}

function renderGoalDetail(goal, waypoint) {
  const match = goal.match_iou == null ? "catalog reference" : `box match IoU ${goal.match_iou.toFixed(2)}`;
  $("goal-detail").textContent = waypoint ? `Waypoint: ${goal.source}` :
    `Goal: ${goal.source} · ${match} · crop age ${goal.age_s.toFixed(1)} s`;
}

function renderTargetDetail(target, waypoint, selected) {
  const dimensions = target.half.map((v) => (2 * v).toFixed(1)).join(" × ");
  const visibility = target.visible ? "anchor visible" : target.in_frustum ? "anchor occluded" : "anchor outside view";
  $("target-detail").textContent = `Simulator GT: ` +
    `${target.asset} #${target.object_index} · ${target.class} · ${dimensions} m · ${visibility}`;
  $("target-detail").hidden = waypoint && !selected;
}

function renderPerception(state, waypoint) {
  const prediction = state.saliency;
  if (prediction) {
    const agreement = prediction.on_target == null ? "not comparable" : prediction.on_target ? "on GT box" : "OFF GT box";
    $("perception-detail").textContent = `Policy: P(target in view) ${Math.round(prediction.in_view * 100)}% · ` +
      `predicted patch ${agreement} (patch-in-box check, not object identity)`;
  } else {
    $("perception-detail").textContent = waypoint
      ? `${state.gemma ? "Gemma translates text; " : ""}city memory resolves landmarks; PPO flies numeric waypoints.`
      : "";
  }
}

function renderLandmarks(cityMemory) {
  $("landmarks").hidden = !cityMemory;
  if (cityMemory) {
    const recent = cityMemory.recent.map(({ object_index, asset }) => `#${object_index} ${asset}`);
    $("landmarks").textContent = `${cityMemory.seen} landmarks seen` +
      (recent.length ? ` · recent: ${recent.join(", ")}` : "");
  }
}

function renderStatus(state, goal, selected) {
  const cityMemory = state.city_memory;
  const distance = selected ?
    `distance to target ${state.distance_m.toFixed(1)} m (selected at ${goal.distance_at_selection_m.toFixed(1)} m)` :
    cityMemory?.scan_degrees != null ? `Scanning · ${cityMemory.scan_degrees}° swept` : "No active waypoint";
  $("status").textContent = (state.error ? `${state.error} · ` : "") +
    `${distance} · ${state.speed_mps.toFixed(1)} m/s · alt ${state.altitude_m.toFixed(1)} m` +
    ` · hold ${state.hold >= 1 ? "complete" : `${Math.round(state.hold * 100)}%`}` +
    (state.last_outcome ? ` · last outcome: ${state.last_outcome}` : "");
}

function renderCheckpoint(state, waypoint) {
  const checkpoint = state.checkpoint;
  $("checkpoint-detail").textContent = `${(checkpoint.steps / 1e6).toFixed(2)}M checkpoint · ` +
    `${waypoint ? "waypoint PPO · no goal crop" : "fixed live goal (no automatic refresh)"} · ${checkpoint.path}`;
  $("checkpoint-detail").textContent += " · training success = first 3 s hold within 6 m, ≤1 m/s, facing" +
    (state.memory ? " · map: amber = goal evidence, blue = looked at (spatial memory)" : "");
}

// Appends the live agent's progress to the goal line.
function renderAgent(agent) {
  $("goal-detail").textContent += agent
    ? ` · Agent "${agent.instruction}": ${agent.answer ? `answer: ${agent.answer}` : agent.action ? agent.action.action : "thinking"}` +
      ` (${agent.note}; ${agent.history.join(" → ")})`
    : "";
}

function renderState(state) {
  const goal = state.goal || {};
  const waypoint = state.checkpoint.waypoint;
  const selected = goal.distance_at_selection_m != null;
  renderControls(state, waypoint);
  renderGoalImages(state, goal, waypoint);
  renderGoalDetail(goal, waypoint);
  renderTargetDetail(state.target, waypoint, selected);
  renderPerception(state, waypoint);
  renderLandmarks(state.city_memory);
  renderStatus(state, goal, selected);
  renderCheckpoint(state, waypoint);
  renderAgent(state.agent);
}

// ---- Polling and boot ----
async function poll() {
  try {
    const previous = state;
    state = await (await fetch("/state", { cache: "no-store" })).json();
    resetTrailOnTeleport(previous, state);
    renderState(state);
    drawMap();
  } catch (_) { /* server restarting */ }
  setTimeout(poll, POLL_INTERVAL_MS);
}

async function boot() {
  layout = await (await fetch("/map")).json();
  poll();
  requestAnimationFrame(drawOverlay);
}

bindBoxSelection();
bindControls();
boot();
