"""FP16 TensorRT engine for a frozen encoder.

The encoder is exported to ONNX in float16 (strongly typed, so TensorRT keeps the graph's own
precisions, including the backbone's fp32 RoPE), built once per weights fingerprint, input size,
GPU and TensorRT version, and cached under ``$XDG_CACHE_HOME/visenc/tensorrt``. Inference reads
and writes torch tensors in place on the caller's current CUDA stream.
"""
from __future__ import annotations

import copy
import io
import os
import re
from pathlib import Path

import tensorrt as trt
import torch
from torch import nn

OPSET = 17
OPT_BATCH = 128
MAX_BATCH = 256
# Bump when the exported graph or builder settings change; old cache entries are then ignored.
ENGINE_VERSION = 1
FINGERPRINT_CHARS = 24           # leading characters of the weights fingerprint in an engine name
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "visenc" / "tensorrt"
IMAGE_CHANNELS = 3


class _Float16(nn.Module):
    """float32 [B,3,H,W] in [0,1] -> the encoder's (cls, patches), computed in float16."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, images):
        return self.encoder(images.half())


class TensorRTEncoder:
    """Drop-in for the frozen encoder: float32 [B,3,H,W] -> float16 (cls [B,D], patches [B,P,D])."""

    def __init__(self, encoder, fingerprint, device):
        self.encoder = encoder  # float32 module; exported only when an engine is not cached
        self.fingerprint = fingerprint
        self.device = device
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engines = {}
        # One execution context (and its scratch memory) serves every stream, so each call waits
        # for the previous call's work: concurrent use on two streams corrupted goal embeddings.
        self.done = None

    def __call__(self, images):
        _check_images(images, self.device)
        images = images.contiguous()
        batch, _, height, width = images.shape
        _, context = self._engine(height, width)
        context.set_input_shape("image", (min(batch, MAX_BATCH), IMAGE_CHANNELS, height, width))
        cls = torch.empty((batch, *context.get_tensor_shape("cls")[1:]), dtype=torch.float16, device=self.device)
        patches = torch.empty((batch, *context.get_tensor_shape("patches")[1:]), dtype=torch.float16,
                              device=self.device)
        current = torch.cuda.current_stream(self.device)
        if self.done is not None:
            current.wait_event(self.done)
        _run_chunks(context, current.cuda_stream, images, cls, patches)
        self.done = torch.cuda.Event()
        self.done.record(current)
        return cls, patches

    def _engine(self, height, width):
        key = (height, width)
        if key not in self.engines:
            path = CACHE / self._engine_name(height, width)
            if not path.exists():
                self._write_engine(path, height, width)
            engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
            if engine is None:
                raise RuntimeError(f"cannot load TensorRT engine {path}; delete it to rebuild")
            self.engines[key] = (engine, engine.create_execution_context())
        return self.engines[key]

    def _write_engine(self, path, height, width):
        """Builds the engine and publishes it atomically (write a per-process partial file, then rename)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}.partial")
        partial.write_bytes(self._build(height, width))
        partial.replace(path)

    def _engine_name(self, height, width):
        properties = torch.cuda.get_device_properties(self.device)
        gpu = re.sub(r"[^A-Za-z0-9]+", "-", properties.name).strip("-")
        compute = f"sm{properties.major}{properties.minor}"
        return (f"{self.fingerprint[:FINGERPRINT_CHARS]}-{width}x{height}-b{OPT_BATCH}-{MAX_BATCH}-fp16"
                f"-v{ENGINE_VERSION}-trt{trt.__version__}-{gpu}-{compute}.engine")

    def _build(self, height, width):
        onnx_bytes = self._export_onnx(height, width)
        return self._build_plan(onnx_bytes, height, width)

    def _export_onnx(self, height, width):
        model = _Float16(copy.deepcopy(self.encoder)).to(self.device).half().eval()
        onnx = io.BytesIO()
        with torch.no_grad():
            torch.onnx.export(
                model, (torch.rand(2, IMAGE_CHANNELS, height, width, device=self.device),), onnx,
                input_names=["image"], output_names=["cls", "patches"],
                dynamic_axes={"image": {0: "batch"}, "cls": {0: "batch"}, "patches": {0: "batch"}},
                opset_version=OPSET, dynamo=False, do_constant_folding=True,
            )  # fmt: skip
        del model
        torch.cuda.empty_cache()
        return onnx.getvalue()

    def _build_plan(self, onnx_bytes, height, width):
        builder = trt.Builder(self.logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        parser = trt.OnnxParser(network, self.logger)
        if not parser.parse(onnx_bytes):
            errors = "\n".join(str(parser.get_error(index)) for index in range(parser.num_errors))
            raise RuntimeError(f"TensorRT cannot parse the exported encoder:\n{errors}")
        config = builder.create_builder_config()
        profile = builder.create_optimization_profile()
        profile.set_shape("image", (1, IMAGE_CHANNELS, height, width), (OPT_BATCH, IMAGE_CHANNELS, height, width),
                          (MAX_BATCH, IMAGE_CHANNELS, height, width))
        config.add_optimization_profile(profile)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError("TensorRT engine build failed")
        return bytes(plan)


def _check_images(images, device):
    if images.dtype != torch.float32 or images.device != device or images.dim() != 4:
        raise ValueError("TensorRT encoder expects float32 [B,3,H,W] images on its device")


def _run_chunks(context, stream, images, cls, patches):
    """Executes the engine on MAX_BATCH-sized slices of the batch, writing outputs in place."""
    batch, _, height, width = images.shape
    for start in range(0, batch, MAX_BATCH):
        end = min(start + MAX_BATCH, batch)
        context.set_input_shape("image", (end - start, IMAGE_CHANNELS, height, width))
        context.set_tensor_address("image", images[start:end].data_ptr())
        context.set_tensor_address("cls", cls[start:end].data_ptr())
        context.set_tensor_address("patches", patches[start:end].data_ptr())
        if not context.execute_async_v3(stream):
            raise RuntimeError("TensorRT encoder execution failed")
