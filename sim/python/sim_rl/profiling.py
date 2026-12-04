"""Chrome/Kineto trace verification using CPU scopes and GPU correlations."""
from __future__ import annotations

import json
import re
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.profiler import record_function


# Scope names shared by gpu_range call sites and verify_trace.
COLLECT_SCOPE = "sim.collect"
UPDATE_SCOPE = "sim.ppo_update"
EVALUATE_SCOPE = "sim.evaluate"
EVALUATE_EXPLORE_SCOPE = "sim.evaluate_explore"


@contextmanager
def gpu_range(name):
    with record_function(name):
        torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            torch.cuda.nvtx.range_pop()


def _correlation(event):
    args = event.get("args", {})
    for key in ("correlation", "Correlation ID", "correlation id"):
        if key in args:
            return str(args[key])
    return None


def _external(event):
    args = event.get("args", {})
    for key in ("External id", "External Id", "external id"):
        if key in args:
            return str(args[key])
    return None


def _host_transfer(event):
    name = event.get("name", "")
    args = event.get("args", {})
    description = " ".join((name, json.dumps(args))).lower()
    compact = re.sub(r"[^a-z0-9]", "", description)
    host_to_device = (any(marker in compact for marker in ("htod", "h2d", "hosttodevice", "hosttodev"))
                      or re.search(r"host\s*(?:->|to)\s*device", description))
    device_to_host = (any(marker in compact for marker in ("dtoh", "d2h", "devicetohost", "devtohost"))
                      or re.search(r"device\s*(?:->|to)\s*host", description))
    return bool((host_to_device or device_to_host) and
                ("memcpy" in description or "copy" in description or "memory" in description))


def _host_wait(event):
    name = event.get("name", "")
    return bool(re.search(r"(?:cuda|cu)(?:Stream|Device|Event|Ctx)Synchronize", name, re.I))


# Trace categories and name prefixes that identify CUDA runtime calls and GPU activities.
RUNTIME_CATEGORIES = ("cuda_runtime", "cuda_driver")
RUNTIME_NAME_PREFIXES = ("cuda", "cuLaunch", "cuMemcpy", "cuStream")
GPU_CATEGORIES = ("kernel", "gpu_memcpy", "gpu_memset")
# Trace timestamps are microseconds; a host event may end this much past its scope's end.
SCOPE_SLACK_US = 0.01
# Native kernel names -> the stage each GPU time is attributed to in the report.
NATIVE_STAGES = {"rgba8_to_nchw": "preprocess", "integrate": "physics",
                 "control": "task", "finish": "task", "reset": "task"}
STAGE_NAMES = ("physics", "preprocess", "task", "other_cuda")


def _category_has(event, tokens):
    return any(token in event.get("cat", "").lower() for token in tokens)


def _is_runtime(event):
    return _category_has(event, RUNTIME_CATEGORIES) or event.get("name", "").startswith(RUNTIME_NAME_PREFIXES)


def _inside_scope(event, scopes):
    start, end = event.get("ts", 0), event.get("ts", 0) + event.get("dur", 0)
    return any(event.get("pid") == block.get("pid") and event.get("tid") == block.get("tid")
               and start >= block["ts"] and end <= block["ts"] + block.get("dur", 0) + SCOPE_SLACK_US
               for block in scopes)


def _starts_in_scope(event, scopes):
    return any(block["ts"] <= event["ts"] <= block["ts"] + block.get("dur", 0) for block in scopes)


def _stage_microseconds(linked):
    stage_us = dict.fromkeys(STAGE_NAMES, 0.0)
    for event in linked:
        stage_us[NATIVE_STAGES.get(event.get("name", ""), "other_cuda")] += event.get("dur", 0)
    return stage_us


def _report(scope, scopes, runtime, linked, unique):
    categories = Counter(event.get("name", "") for event in linked)
    return {"scope": scope, "scope_count": len(scopes), "cuda_runtime_calls": len(runtime),
            "linked_gpu_activities": len(linked), "host_transfers_or_waits": len(unique),
            "violations": [{"name": event.get("name"), "category": event.get("cat"),
                            "args": event.get("args", {})} for event in unique.values()],
            "cuda_stage_microseconds": _stage_microseconds(linked), "gpu_activity_names": dict(categories),
            "render_timing": "Vulkan work is included in stream elapsed time; CUDA Kineto does not time Vulkan draws separately"}


def verify_trace(trace_path, scope=COLLECT_SCOPE):
    """GPU activities may execute after the host scope; use launch correlation.

    Temporal overlap is only a fallback for GPU events without correlation IDs.
    A trace missing CUDA runtime or GPU activities is rejected, not certified.
    Device-to-device copies and cuStreamWaitEvent GPU ordering are permitted.
    """
    trace = json.loads(Path(trace_path).read_text())
    events = [event for event in trace.get("traceEvents", []) if event.get("ph") == "X"]
    scopes = [event for event in events if event.get("name") == scope]
    if not scopes:
        raise RuntimeError(f"trace has no {scope!r} collection scopes")
    host = [event for event in events if _inside_scope(event, scopes)]
    runtime = [event for event in host if _is_runtime(event)]
    correlations = {_correlation(event) for event in runtime} - {None}
    external_ids = {_external(event) for event in host} - {None}
    gpu = [event for event in events if _category_has(event, GPU_CATEGORIES)]
    linked = [event for event in gpu if _correlation(event) in correlations or _external(event) in external_ids]
    if not runtime or not gpu or not linked:
        raise RuntimeError("trace lacks correlated CUDA runtime/kernel activities; cannot verify zero staging")
    # CUDA memcpy activities without correlation still count if their device
    # timestamps overlap the scope. CPU memcpy calls themselves are not proof
    # of host transfer: actual activity direction identifies D2D vs H2D/D2H.
    temporal_transfers = [event for event in gpu if _host_transfer(event) and _starts_in_scope(event, scopes)]
    violations = [event for event in host if _host_wait(event) or _host_transfer(event)]
    violations += [event for event in linked if _host_transfer(event)] + temporal_transfers
    unique = {(event.get("name"), event.get("ts"), event.get("tid")): event for event in violations}
    result = _report(scope, scopes, runtime, linked, unique)
    if unique:
        raise RuntimeError("zero-staging verification failed: " + json.dumps(result))
    return result


def capture(trainer, out, iterations=1):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    trainer.env.stream.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA],
                                record_shapes=False, profile_memory=False,
                                with_stack=False) as profiler:
        for _ in range(iterations):
            length = trainer.collect()
            trainer.update(length)
        # Synchronization and profiler finalization are deliberately outside
        # sim.collect/sim.ppo_update, with trace scopes preserving that boundary.
        trainer.env.stream.synchronize()
    path = out / "trace.json"
    profiler.export_chrome_trace(str(path))
    result = {scope: verify_trace(path, scope) for scope in ("sim.collect", "sim.ppo_update")}
    (out / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
