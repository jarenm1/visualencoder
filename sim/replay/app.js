"use strict";

// Replay viewer: plays one recorded environment and overlays what the policy saw and believed.
// Sections: constants and state, recording accessors, layout, map drawing, outcome and status text,
// playback lifecycle, controls, manifest validation, live instructions, boot.

// ---- Constants ----

const byId = (id) => document.getElementById(id);
const screenCanvas = byId("screen");
const screenContext = screenCanvas.getContext("2d");
const timeline = byId("timeline");
const playButton = byId("play-pause");
const playbackControlIds = ["play-pause", "rewind", "step-back", "step-forward", "timeline"];
const WORKING_STATES = ["framing", "grounding", "flying"];
const ALL_VIEW_MODES = ["split", "first", "encoder", "third"];
const PLAY_ICON = "M4 2.5v11L13 8z";
const PAUSE_ICON = "M4 2.5h3v11H4zM9 2.5h3v11H9z";
const VIEW_ICONS = {
  split: "M5.8 4v8M10.2 4v8", first: "M3 6h2.5v4H3z", encoder: "M6.75 6h2.5v4h-2.5z", third: "M10.5 6H13v4h-2.5z",
};
const VISIBILITY_LABELS = ["visible", "partly hidden", "hidden"];
// How each episode ended, in plain words. "out_of_bounds" is leaving the training district
// (an invisible boundary) or the ceiling; "collision" is touching geometry or a hard landing.
const OUTCOME_LABELS = {
  success: "SUCCESS", collision: "CRASH", out_of_bounds: "LEFT AREA", timeout: "TIMEOUT",
};
const OUTCOME_COLOURS = {
  success: "#4f9d4f", collision: "#c04848", out_of_bounds: "#c04848", timeout: "#b8932f",
};
const BANNER_SECONDS = 1.0;
const BYTE_MAX = 255;
// Flags are stored as 0/1 values in the state rows; a value above this reads as on.
const FLAG_ON = 0.5;
// Saliency: the policy believes the target is in view when P(in view) exceeds this.
const IN_VIEW_PROBABILITY = 0.5;
const SALIENCY_ALPHA_SCALE = 0.7;
// Half a frame: rounding slack when converting a time to a frame index.
const FRAME_EPSILON_SECONDS = 0.00001;
const SEEK_MATCH_SECONDS = 0.000001;
const SEEK_SETTLE_SECONDS = 0.001;
const DURATION_TOLERANCE_SECONDS = 0.1;
const STATUS_POLL_MS = 1500;
const RECORDING_ID = /^[A-Za-z0-9][A-Za-z0-9_.-]*$/;

// ---- State ----

const mapCanvas = document.createElement("canvas");
const mapContext = mapCanvas.getContext("2d");
let encoderMap = null;
let saliencyMap = null;
let memoryMap = null;
let manifest = null;
let selected = -1;
let availableViewModes = ALL_VIEW_MODES;
let viewMode = "split";
let activeVideo = null;
let generation = 0;
let pendingTarget = null;
let displayedTime = 0;
let sourceReady = false;
let failed = false;

// ---- Recording accessors ----

function environment() { return manifest.environments[selected]; }
function replayUrl(name) { return `/replay/${encodeURIComponent(manifest.recording)}/${encodeURIComponent(name)}`; }
function frameAt(time) {
  return Math.min(environment().frame_count - 1, Math.max(0, Math.floor(time * manifest.control_hz + FRAME_EPSILON_SECONDS)));
}
function clampFrame(frame) { return Math.max(0, Math.min(environment().frame_count - 1, frame)); }
function stateFieldIndex(name) { return manifest.state_fields?.indexOf(name) ?? -1; }
function stateValue(state, name) { return state[stateFieldIndex(name)]; }
function visibilityLabel(bucket, fallback) { return VISIBILITY_LABELS[bucket] ?? fallback; }
function mapsLoaded() {
  return (!manifest.encoder_map || encoderMap !== null)
    && (!manifest.saliency || saliencyMap !== null)
    && (!manifest.memory_map || memoryMap !== null);
}
function setControls(enabled) { playbackControlIds.forEach((id) => { byId(id).disabled = !enabled; }); }
function busy(value) { document.querySelector("main").setAttribute("aria-busy", String(value)); }

// ---- Layout ----

// Panels drawn left to right for the current view mode.
function panels() {
  const firstPerson = manifest.views.first_person;
  const thirdPerson = manifest.views.third_person;
  const encoder = { encoder: true, width: firstPerson[2], height: firstPerson[3] };
  const memory = { memory: true, width: firstPerson[3], height: firstPerson[3] };
  const videoPanel = (rect, overlay = false) => ({ rect, overlay, width: rect[2], height: rect[3] });
  if (viewMode === "first") return [videoPanel(firstPerson)];
  if (viewMode === "third") return [videoPanel(thirdPerson)];
  if (viewMode === "encoder") return [encoder];
  const overlay = Boolean(manifest.saliency);
  return [videoPanel(firstPerson, overlay), ...(manifest.encoder_map ? [encoder] : []),
    ...(manifest.memory_map ? [memory] : []), videoPanel(thirdPerson)];
}

function resize() {
  const views = panels();
  screenCanvas.width = views.reduce((sum, view) => sum + view.width, 0);
  screenCanvas.height = Math.max(...views.map((view) => view.height));
}

function playIcon() {
  const paused = !activeVideo || activeVideo.paused;
  byId("play-icon").setAttribute("d", paused ? PLAY_ICON : PAUSE_ICON);
  playButton.setAttribute("aria-label", paused ? "Play" : "Pause");
}

// ---- Map drawing ----

// Paint RGBA pixels of a columns x rows map into the strip at x, scaled to width x height.
// The scratch canvas is resized only when its size changes; putImageData overwrites all of it.
function drawMapPixels(pixels, columns, rows, x, width, height) {
  if (mapCanvas.width !== columns || mapCanvas.height !== rows) {
    mapCanvas.width = columns;
    mapCanvas.height = rows;
  }
  mapContext.putImageData(pixels, 0, 0);
  screenContext.imageSmoothingEnabled = false;
  screenContext.drawImage(mapCanvas, 0, 0, columns, rows, x, 0, width, height);
  screenContext.imageSmoothingEnabled = true;
}

function drawEncoder(frame, x, width, height) {
  const { width: columns, height: rows } = manifest.encoder_map;
  const bytesPerFrame = columns * rows * 3;
  const pixels = mapContext.createImageData(columns, rows);
  for (let source = frame * bytesPerFrame, target = 0; target < pixels.data.length; source += 3, target += 4) {
    pixels.data[target] = encoderMap[source];
    pixels.data[target + 1] = encoderMap[source + 1];
    pixels.data[target + 2] = encoderMap[source + 2];
    pixels.data[target + 3] = 255;
  }
  drawMapPixels(pixels, columns, rows, x, width, height);
}

// Policy saliency as a red heat layer (alpha = patch probability x P(in view)). When the
// policy believes the target is in view its most likely patch gets a solid red square outline.
// A white outline marks the TRUE target box whenever it is visible (replay-only ground truth,
// never a policy input).
function drawSaliency(frame, x, width, height) {
  const { width: columns, height: rows } = manifest.saliency;
  const cells = columns * rows;
  const base = frame * (cells + 1);
  const inView = saliencyMap[base + cells] / BYTE_MAX;
  const pixels = mapContext.createImageData(columns, rows);
  for (let patch = 0; patch < cells; patch += 1) {
    pixels.data[patch * 4] = 255;
    pixels.data[patch * 4 + 1] = 40;
    pixels.data[patch * 4 + 2] = 40;
    pixels.data[patch * 4 + 3] = Math.round(saliencyMap[base + patch] * inView * SALIENCY_ALPHA_SCALE);
  }
  drawMapPixels(pixels, columns, rows, x, width, height);
  if (inView > IN_VIEW_PROBABILITY) outlineMostLikelyPatch(base, columns, rows, x, width, height);
  if (stateValue(environment().states[frame], "target_visible") > FLAG_ON) outlineTargetBox(frame, x, width, height);
}

function outlineMostLikelyPatch(base, columns, rows, x, width, height) {
  let best = 0;
  for (let patch = 1; patch < columns * rows; patch += 1) {
    if (saliencyMap[base + patch] > saliencyMap[base + best]) best = patch;
  }
  const cellWidth = width / columns;
  const cellHeight = height / rows;
  screenContext.strokeStyle = "rgba(255,60,60,1)";
  screenContext.lineWidth = 2;
  screenContext.strokeRect(x + (best % columns) * cellWidth, Math.floor(best / columns) * cellHeight,
    cellWidth, cellHeight);
}

// The target box's projection, the region the saliency label rewards.
function outlineTargetBox(frame, x, width, height) {
  const state = environment().states[frame];
  const left = x + (stateValue(state, "target_box_x0") + 1) / 2 * width;
  const right = x + (stateValue(state, "target_box_x1") + 1) / 2 * width;
  const top = (1 - stateValue(state, "target_box_y1")) / 2 * height;
  const bottom = (1 - stateValue(state, "target_box_y0")) / 2 * height;
  screenContext.strokeStyle = "rgba(255,255,255,0.9)";
  screenContext.lineWidth = 1.5;
  screenContext.strokeRect(left, top, right - left, bottom - top);
}

// The policy's spatial memory: top-down, forward up, drone at the centre (white triangle).
// Warm = goal evidence, dim blue = looked at, black = never seen. The white ring is the TRUE
// target position (replay-only ground truth, never a policy input).
function drawMemory(frame, x, width, height) {
  const { width: columns, height: rows, radius_m: radius } = manifest.memory_map;
  const plane = columns * rows;
  const base = frame * 2 * plane;
  const pixels = mapContext.createImageData(columns, rows);
  for (let cell = 0; cell < plane; cell += 1) {
    const evidence = memoryMap[base + cell] / BYTE_MAX;
    const seen = memoryMap[base + plane + cell] / BYTE_MAX;
    pixels.data[cell * 4] = Math.round(30 * seen + 225 * evidence);
    pixels.data[cell * 4 + 1] = Math.round(45 * seen + 170 * evidence);
    pixels.data[cell * 4 + 2] = Math.round(70 * seen * (1 - evidence));
    pixels.data[cell * 4 + 3] = 255;
  }
  drawMapPixels(pixels, columns, rows, x, width, height);
  drawDroneMarker(x + width / 2, height / 2);
  drawTargetRing(frame, x, width, height, radius);
}

function drawDroneMarker(centreX, centreY) {
  screenContext.fillStyle = "rgba(255,255,255,0.95)";
  screenContext.beginPath();
  screenContext.moveTo(centreX, centreY - 7);
  screenContext.lineTo(centreX - 5, centreY + 5);
  screenContext.lineTo(centreX + 5, centreY + 5);
  screenContext.fill();
}

// Ring at the target in the drone's frame: forward = up on the map, right = right.
function drawTargetRing(frame, x, width, height, radius) {
  const centreX = x + width / 2;
  const centreY = height / 2;
  const scale = width / 2 / radius;
  const state = environment().states[frame];
  const [qx, qy, qz, qw] = ["quat_x", "quat_y", "quat_z", "quat_w"].map((name) => stateValue(state, name));
  let forwardX = -2 * (qx * qz + qw * qy);
  let forwardZ = -(1 - 2 * (qx * qx + qy * qy));
  const norm = Math.hypot(forwardX, forwardZ) || 1;
  forwardX /= norm;
  forwardZ /= norm;
  const dx = stateValue(state, "target_x") - stateValue(state, "world_x");
  const dz = stateValue(state, "target_z") - stateValue(state, "world_z");
  const forward = dx * forwardX + dz * forwardZ;
  const right = -dx * forwardZ + dz * forwardX;
  screenContext.strokeStyle = "rgba(255,255,255,0.9)";
  screenContext.lineWidth = 1.5;
  screenContext.beginPath();
  screenContext.arc(centreX + right * scale, centreY - forward * scale, 6, 0, 2 * Math.PI);
  screenContext.stroke();
  screenContext.fillStyle = "rgba(255,255,255,0.75)";
  screenContext.font = "11px sans-serif";
  screenContext.fillText(`memory ±${radius} m`, x + 6, height - 8);
}

function present(source, time) {
  if (source !== activeVideo || source.seeking || source.readyState < 2 || pendingTarget !== null || failed
    || !mapsLoaded()) return;
  const frame = frameAt(time);
  let x = 0;
  for (const panel of panels()) {
    if (panel.encoder) drawEncoder(frame, x, panel.width, panel.height);
    else if (panel.memory) drawMemory(frame, x, panel.width, panel.height);
    else screenContext.drawImage(source, ...panel.rect, x, 0, panel.width, panel.height);
    if (panel.overlay) drawSaliency(frame, x, panel.width, panel.height);
    x += panel.width;
  }
  displayedTime = Math.min(time, environment().duration_seconds);
  drawOutcome(frame);
  showEpisodeStatus(frame);
  timeline.value = String(displayedTime);
  timeline.setAttribute("aria-valuetext", `frame ${frame + 1} of ${environment().frame_count}`);
  busy(false);
  playIcon();
}

// ---- Outcome and status text ----

// Distance from the drone to the target's box, height and speed at a recorded frame.
function flightAt(frame) {
  const states = environment().states;
  if (!Array.isArray(states) || states.length === 0) return null;
  const stateAt = (index) => states[Math.min(index, states.length - 1)];
  const state = stateAt(frame);
  const position = ["world_x", "world_y", "world_z"].map((name) => stateValue(state, name));
  const targetCentre = ["target_x", "target_y", "target_z"].map((name) => stateValue(state, name));
  const targetHalfExtent = ["target_half_x", "target_half_y", "target_half_z"].map((name) => stateValue(state, name));
  const gap = Math.hypot(...position.map((value, i) => Math.max(Math.abs(value - targetCentre[i]) - targetHalfExtent[i], 0)));
  const previousState = frame > 0 ? stateAt(frame - 1) : state;
  const previousPosition = ["world_x", "world_y", "world_z"].map((name) => stateValue(previousState, name));
  const speed = Math.hypot(...position.map((value, i) => value - previousPosition[i])) * manifest.control_hz;
  return {
    gap,
    height: position[1],
    speed,
    landed: stateValue(state, "landed") > FLAG_ON,
    visible: stateValue(state, "target_visible") > FLAG_ON,
  };
}

function drawOutcome(frame) {
  const env = environment();
  if (env.duration_seconds - frame / manifest.control_hz > BANNER_SECONDS) return;
  const label = OUTCOME_LABELS[env.outcome] ?? env.outcome;
  const size = Math.max(16, Math.round(screenCanvas.height / 9));
  screenContext.save();
  screenContext.font = `600 ${size}px system-ui, sans-serif`;
  const width = screenContext.measureText(label).width + size;
  screenContext.globalAlpha = 0.85;
  screenContext.fillStyle = OUTCOME_COLOURS[env.outcome] ?? "#555";
  screenContext.fillRect((screenCanvas.width - width) / 2, size * 0.4, width, size * 1.5);
  screenContext.globalAlpha = 1;
  screenContext.fillStyle = "#fff";
  screenContext.textAlign = "center";
  screenContext.textBaseline = "middle";
  screenContext.fillText(label, screenCanvas.width / 2, size * 1.15);
  screenContext.restore();
}

function showEpisodeStatus(frame) {
  const env = environment();
  const status = byId("status");
  status.replaceChildren();
  const outcome = document.createElement("b");
  outcome.className = env.outcome;
  outcome.textContent = OUTCOME_LABELS[env.outcome] ?? env.outcome;
  const head = `env ${env.id} (${selected + 1}/${manifest.environments.length})  ends: `;
  const visibility = visibilityLabel(env.bucket, "?");
  const start = `  at ${env.duration_seconds.toFixed(1)} s · target ${env.target_class}, ${visibility} at start`
    + ` · ${env.gps_available ? "hint" : "no hint"} · ${env.start_landed ? "landed" : "flying"} start`;
  const flight = flightAt(frame);
  const now = flight
    ? `\nt ${(frame / manifest.control_hz).toFixed(1)} s · ${flight.gap.toFixed(1)} m to target`
      + ` · height ${flight.height.toFixed(1)} m · ${flight.speed.toFixed(1)} m/s`
      + `${flight.landed ? " · on ground" : ""}${flight.visible ? " · target in view" : ""}`
    : "";
  status.append(head, outcome, start + now);
  if (manifest.presentation_render) status.append(`\n${manifest.presentation_render}`);
}

// ---- Playback lifecycle ----

function fail(message) {
  failed = true;
  activeVideo?.pause();
  screenContext.clearRect(0, 0, screenCanvas.width, screenCanvas.height);
  setControls(false);
  busy(false);
  screenCanvas.setAttribute("aria-label", message);
  console.error(message);
}

function renderLoop(source, token) {
  if (source !== activeVideo || token !== generation || failed) return;
  source.requestVideoFrameCallback((_now, metadata) => {
    if (source !== activeVideo || token !== generation) return;
    present(source, source.paused ? source.currentTime : metadata.mediaTime);
    renderLoop(source, token);
  });
}

function seekTo(target) {
  if (!activeVideo || !sourceReady || failed) return;
  activeVideo.pause();
  const limit = Math.min(environment().duration_seconds, Number.isFinite(activeVideo.duration) ? activeVideo.duration : Infinity);
  const requested = Math.min(limit, Math.max(0, target));
  if (Math.abs(activeVideo.currentTime - requested) < SEEK_MATCH_SECONDS && !activeVideo.seeking
    && activeVideo.readyState >= 2) {
    pendingTarget = null;
    present(activeVideo, requested);
  } else {
    pendingTarget = requested;
    activeVideo.currentTime = requested;
  }
}

function releaseVideo() {
  if (!activeVideo) return;
  activeVideo.pause();
  activeVideo.removeAttribute("src");
  activeVideo.load();
  activeVideo.remove();
}

function resetPlayback() {
  pendingTarget = null;
  failed = false;
  sourceReady = false;
  encoderMap = null;
  saliencyMap = null;
  memoryMap = null;
  displayedTime = 0;
}

function showGoalImage(env) {
  const goal = byId("goal");
  goal.hidden = false;
  goal.src = replayUrl(env.goal);
  goal.alt = goal.title = env.grounding
    ? `Gemma box: ${env.grounding.asset}`
    : `Goal crop: ${env.target_class}`;
}

function createVideo() {
  const source = document.createElement("video");
  activeVideo = source;
  source.preload = "auto";
  source.muted = true;
  source.playsInline = true;
  byId("video-source").append(source);
  return source;
}

// Fetch one per-frame map file, check its size, and hand the bytes to assign once it is still current.
function fetchMapBytes(name, expectedBytes, isCurrent, assign, onLoaded) {
  fetch(replayUrl(name), { cache: "no-store" })
    .then((response) => {
      if (!response.ok) throw new Error(`${name}: HTTP ${response.status}`);
      return response.arrayBuffer();
    })
    .then((buffer) => {
      if (!isCurrent()) return;
      if (buffer.byteLength !== expectedBytes) throw new Error(`${name}: wrong size`);
      assign(new Uint8Array(buffer));
      onLoaded();
    })
    .catch((error) => { if (isCurrent()) fail(error.message); });
}

function loadMapAssets(env, isCurrent, onLoaded) {
  if (manifest.encoder_map) {
    const { width, height } = manifest.encoder_map;
    fetchMapBytes(env.encoder_map, env.frame_count * width * height * 3, isCurrent,
      (data) => { encoderMap = data; }, onLoaded);
  }
  if (manifest.saliency) {
    const { width, height } = manifest.saliency;
    fetchMapBytes(env.saliency, env.frame_count * (width * height + 1), isCurrent,
      (data) => { saliencyMap = data; }, onLoaded);
  }
  if (manifest.memory_map) {
    const { width, height, channels } = manifest.memory_map;
    fetchMapBytes(env.memory_map, env.frame_count * channels * width * height, isCurrent,
      (data) => { memoryMap = data; }, onLoaded);
  }
}

// The first failed check, as the message the page shows; null when the video matches the recording.
function recordingMismatch(source, env) {
  if (source.videoWidth !== manifest.video_width || source.videoHeight !== manifest.video_height) {
    return "Video dimensions do not match the recording";
  }
  const durationOff = Math.abs(source.duration - env.duration_seconds);
  if (!Number.isFinite(source.duration) || durationOff > Math.max(DURATION_TOLERANCE_SECONDS, 1 / manifest.control_hz)) {
    return "Video duration does not match the recording";
  }
  return null;
}

function watchVideo(source, env, isCurrent, onMetadata) {
  source.addEventListener("loadedmetadata", () => {
    if (!isCurrent()) return;
    const mismatch = recordingMismatch(source, env);
    if (mismatch) return fail(mismatch);
    onMetadata();
  });
  source.addEventListener("loadeddata", () => { if (isCurrent()) present(source, source.currentTime); });
  source.addEventListener("seeked", () => {
    if (!isCurrent() || source.seeking) return;
    if (pendingTarget !== null && Math.abs(source.currentTime - pendingTarget) > SEEK_SETTLE_SECONDS) {
      source.currentTime = pendingTarget;
      return;
    }
    pendingTarget = null;
    present(source, source.currentTime);
  });
  source.addEventListener("pause", () => { if (isCurrent()) { present(source, source.currentTime); playIcon(); } });
  source.addEventListener("play", () => { if (isCurrent()) playIcon(); });
  source.addEventListener("ended", () => { if (isCurrent()) { present(source, env.duration_seconds); playIcon(); } });
  source.addEventListener("error", () => { if (isCurrent()) fail(`${env.video}: ${source.error?.message || "media error"}`); });
}

function chooseEnvironment(index) {
  const count = manifest.environments.length;
  selected = ((index % count) + count) % count;
  const env = environment();
  const token = ++generation;
  releaseVideo();
  resetPlayback();
  setControls(false);
  busy(true);
  const visibility = visibilityLabel(env.bucket, "unknown visibility");
  screenCanvas.setAttribute("aria-label", `Environment ${env.id}, ${visibility} start, ${env.outcome}`);
  timeline.max = String(env.duration_seconds);
  timeline.step = String(1 / manifest.control_hz);
  timeline.value = "0";
  showGoalImage(env);

  const source = createVideo();
  const isCurrent = () => token === generation && source === activeVideo;
  let metadataReady = false;
  const becomeReady = () => {
    if (!isCurrent() || !metadataReady || !mapsLoaded() || failed) return;
    sourceReady = true;
    setControls(true);
    present(source, source.currentTime);
  };
  loadMapAssets(env, isCurrent, becomeReady);
  watchVideo(source, env, isCurrent, () => {
    metadataReady = true;
    becomeReady();
  });
  source.src = replayUrl(env.video);
  source.load();
  renderLoop(source, token);
}

async function togglePlay() {
  if (!activeVideo || !sourceReady || failed) return;
  const source = activeVideo;
  if (!source.paused) { source.pause(); return; }
  if (source.ended || source.currentTime >= environment().duration_seconds - FRAME_EPSILON_SECONDS) {
    pendingTarget = null;
    source.currentTime = 0;
  }
  try { await source.play(); }
  catch (error) { if (source === activeVideo && error.name !== "AbortError") console.error(error); }
}

function stepFrame(delta) {
  if (!sourceReady || failed) return;
  const frame = clampFrame(frameAt(pendingTarget ?? displayedTime) + delta);
  seekTo(frame / manifest.control_hz);
}

function randomEnvironment() {
  const count = manifest.environments.length;
  if (count > 1) chooseEnvironment(selected + 1 + Math.floor(Math.random() * (count - 1)));
}

function cycleView() {
  viewMode = availableViewModes[(availableViewModes.indexOf(viewMode) + 1) % availableViewModes.length];
  byId("view-icon").setAttribute("d", VIEW_ICONS[viewMode]);
  byId("view").setAttribute("aria-label", `Camera view: ${viewMode}`);
  resize();
  if (activeVideo) present(activeVideo, activeVideo.currentTime);
}

// ---- Manifest validation ----

function demand(condition, message) { if (!condition) throw new Error(message); }

function validateHeader(data) {
  demand(data?.format === "sim-city-replay-v3", "Unsupported recording format");
  demand(typeof data.recording === "string" && RECORDING_ID.test(data.recording), "Missing recording id");
  demand(Number.isFinite(data.control_hz) && data.control_hz > 0, "Invalid recording frame rate");
  demand(Number.isInteger(data.video_width) && Number.isInteger(data.video_height), "Missing video dimensions");
}

function validateViews(data) {
  for (const key of ["first_person", "third_person"]) {
    const rect = data.views?.[key];
    demand(Array.isArray(rect) && rect.length === 4 && rect.every(Number.isInteger) && rect[0] >= 0 && rect[1] >= 0
      && rect[2] > 0 && rect[3] > 0 && rect[0] + rect[2] <= data.video_width && rect[1] + rect[3] <= data.video_height,
    `Invalid ${key} crop`);
  }
}

function validateMapLayouts(data) {
  demand(data.encoder_map == null || (Number.isInteger(data.encoder_map.width) && data.encoder_map.width > 0
    && Number.isInteger(data.encoder_map.height) && data.encoder_map.height > 0), "Invalid encoder map layout");
  demand(data.memory_map == null || (Number.isInteger(data.memory_map.width) && Number.isInteger(data.memory_map.height)
    && data.memory_map.channels === 2 && data.memory_map.radius_m > 0), "Invalid memory map layout");
}

function validateEnvironment(data, env) {
  demand(Number.isInteger(env.frame_count) && env.frame_count > 0, `Invalid frame count for environment ${env.id}`);
  demand(Math.abs(env.duration_seconds - env.frame_count / data.control_hz) < 0.0001, `Invalid duration for environment ${env.id}`);
  demand(typeof env.video === "string" && /^[A-Za-z0-9][A-Za-z0-9_.-]*\.mp4$/.test(env.video), "Unsafe recording video filename");
  demand(data.encoder_map == null || (typeof env.encoder_map === "string" && /^[A-Za-z0-9][A-Za-z0-9_.-]*\.encoder$/.test(env.encoder_map)), "Unsafe encoder map filename");
  demand(data.memory_map == null || (typeof env.memory_map === "string" && /^[A-Za-z0-9][A-Za-z0-9_.-]*\.memory$/.test(env.memory_map)), "Unsafe memory map filename");
  demand(typeof env.goal === "string" && /^[A-Za-z0-9][A-Za-z0-9_.-]*-goal\.png$/.test(env.goal), "Unsafe goal image filename");
}

function validateManifest(data) {
  validateHeader(data);
  validateViews(data);
  validateMapLayouts(data);
  demand(Array.isArray(data.environments) && data.environments.length > 0, "Recording has no environments");
  for (const env of data.environments) validateEnvironment(data, env);
  return data;
}

// ---- Controls ----

const keyActions = {
  " ": togglePlay,
  ArrowLeft: () => stepFrame(-1),
  ArrowRight: () => stepFrame(1),
  Home: () => seekTo(0),
  "[": () => chooseEnvironment(selected - 1),
  "]": () => chooseEnvironment(selected + 1),
  r: randomEnvironment,
  v: cycleView,
};

function bindControls() {
  byId("play-pause").addEventListener("click", togglePlay);
  byId("rewind").addEventListener("click", () => seekTo(0));
  byId("step-back").addEventListener("click", () => stepFrame(-1));
  byId("step-forward").addEventListener("click", () => stepFrame(1));
  byId("previous-env").addEventListener("click", () => chooseEnvironment(selected - 1));
  byId("next-env").addEventListener("click", () => chooseEnvironment(selected + 1));
  byId("random-env").addEventListener("click", randomEnvironment);
  byId("view").addEventListener("click", cycleView);
  timeline.addEventListener("input", () => seekTo(Number(timeline.value)));
  document.addEventListener("keydown", (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.target.closest("input")) return;
    if (event.code === "Space" && event.target.closest("button")) return;
    const action = manifest && keyActions[event.key];
    if (action) { event.preventDefault(); action(); }
  });
}

async function loadManifest() {
  const response = await fetch("/replay/manifest.json", { cache: "no-store" });
  if (!response.ok) throw new Error(`Manifest request returned HTTP ${response.status}`);
  manifest = validateManifest(await response.json());
  failed = false;
  const multiple = manifest.environments.length > 1;
  byId("previous-env").disabled = !multiple;
  byId("next-env").disabled = !multiple;
  byId("random-env").disabled = !multiple;
  byId("view").disabled = false;
  if (manifest.encoder_map) {
    availableViewModes = ALL_VIEW_MODES;
  } else {
    availableViewModes = ALL_VIEW_MODES.filter((name) => name !== "encoder");
    if (viewMode === "encoder") viewMode = "split";
  }
  resize();
  chooseEnvironment(0);
}

// ---- Live instructions ----
// Live mode: the server resolves typed instructions with Gemma, records the policy, then swaps recordings.

const instructionInput = byId("instruction");

// Show a pipeline state in the instruction box; returns true while the pipeline is still working.
function renderInstructionStatus(status) {
  const working = WORKING_STATES.includes(status.state);
  instructionInput.disabled = working;
  byId("send").disabled = working;
  const found = `${status.found} views with a box, ${status.matched} matched to a city object`;
  if (status.state === "framing") instructionInput.placeholder = `${status.instruction}: rendering start views`;
  else if (status.state === "grounding") instructionInput.placeholder = `${status.instruction}: Gemma looking`;
  else if (status.state === "flying") instructionInput.placeholder = `${status.instruction}: ${found} - flying`;
  else if (status.state === "done") instructionInput.placeholder = `${status.instruction}: ${found}`;
  else if (status.state === "error") instructionInput.placeholder = status.message;
  if (working) instructionInput.value = "";
  return working;
}

async function pollStatus() {
  const response = await fetch("/api/status", { cache: "no-store" });
  if (!response.ok) return;
  const status = await response.json();
  if (!status.live) return;
  byId("instruct").hidden = false;
  const working = renderInstructionStatus(status);
  // The server's current recording is the source of truth; switch whenever it differs from the one shown.
  if (status.current !== manifest?.recording) await loadManifest();
  if (working) setTimeout(() => pollStatus().catch((error) => fail(error.message)), STATUS_POLL_MS);
}

function bindInstructionForm() {
  byId("instruct").addEventListener("submit", async (event) => {
    event.preventDefault();
    const text = instructionInput.value.trim();
    if (!text) return;
    const response = await fetch("/api/instruct", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ instruction: text }),
    });
    if (!response.ok && response.status !== 409) return fail(`Instruction rejected: HTTP ${response.status}`);
    pollStatus().catch((error) => fail(error.message));
  });
}

// ---- Boot ----

bindControls();
bindInstructionForm();
(async () => {
  try {
    await loadManifest();
    await pollStatus();
  } catch (error) {
    fail(error.message);
  }
})();
