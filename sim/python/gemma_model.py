"""Gemma 4 model I/O: loading (optionally 4-bit), one greedy answer, and one grounding answer.

Heavy packages (transformers, bitsandbytes) are imported where they are used so that importing this
module stays cheap for pure-CPU code and tests.
"""
from __future__ import annotations

import time

import torch

from grounding import grounding_prompt, parse_box


def load_gemma(model_id, quantize=False):
    """Gemma 4 on the GPU except the per-layer embedding table (5.6 GB for E4B).

    That table is only a per-token lookup, so it stays in host memory and its result is
    copied to the GPU; accelerate's offload instead re-uploads the whole table per call.
    ``quantize`` stores the language model's linear layers as 4-bit NF4 (bitsandbytes, bf16
    compute); the vision tower and embeddings stay bf16. Same model, a quarter of the weight memory.
    """
    from transformers import AutoModelForMultimodalLM
    model = AutoModelForMultimodalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cpu")
    language = model.model.language_model
    table = language._modules.pop("embed_tokens_per_layer", None)
    if quantize:
        quantize_linear(language)
    model.to("cuda")
    if table is not None:
        language._modules["embed_tokens_per_layer"] = table
        lookup = table.forward
        table.forward = lambda ids, *rest, **kw: lookup(ids.cpu(), *rest, **kw).to("cuda", non_blocking=True)
    return model.eval()


def quantize_linear(module):
    """Replace every nn.Linear under ``module`` with a bitsandbytes NF4 Linear4bit holding the same
    weights; quantization happens when the module moves to the GPU."""
    import bitsandbytes as bnb
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.Linear):
            layer = bnb.nn.Linear4bit(child.in_features, child.out_features, bias=child.bias is not None,
                                      compute_dtype=torch.bfloat16, quant_type="nf4")
            layer.weight = bnb.nn.Params4bit(child.weight.data, requires_grad=False, quant_type="nf4")
            if child.bias is not None:
                layer.bias = torch.nn.Parameter(child.bias.data, requires_grad=False)
            setattr(module, name, layer)
        else:
            quantize_linear(child)


def ask(model, processor, image, prompt, max_new_tokens=96):
    """One greedy Gemma answer with optional image context -> (text, seconds)."""
    content = [{"type": "text", "text": prompt}]
    if image is not None:
        content.insert(0, {"type": "image", "image": image})
    inputs = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=True, return_dict=True,
                                           return_tensors="pt", add_generation_prompt=True).to("cuda")
    start = time.monotonic()
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    latency = time.monotonic() - start
    return processor.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip(), latency


def detect(model, processor, image, instruction):
    """Gemma's box for the instructed object -> (normalized [x0, y0, x1, y1] or None, raw answer, seconds)."""
    text, latency = ask(model, processor, image, grounding_prompt(instruction))
    return parse_box(text), text, latency
