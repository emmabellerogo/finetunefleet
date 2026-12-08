"""Runtime weight compression for CPU serving: int8 weights, float32 arithmetic.

Why: on Render Free (512 MB, one process) the fp32 DistilBERT winner (268 MB of weights) plus
the MobileBERT-MNLI zero-shot baseline is estimated to exceed memory. See docs/COMPRESSION.md.

Method ("int8 weight-only, symmetric, per output channel"), the same for every model:
  * For a weight matrix W (one row per output unit, or per vocabulary row for embeddings):
        scale[r] = max_j |W[r, j]| / 127        (scale = 1 where the row is all zeros)
        q[r, j]  = clamp(round(W[r, j] / scale[r]), -127, 127)  stored as int8
  * Forward pass: W' = q.float() * scale, then the ORIGINAL float32 operation (F.linear or
    an embedding lookup) runs on W'. Activations are never quantized, so no quantized CPU
    kernel (fbgemm/qnnpack) is involved and the stored values are identical on every platform.
  * The final classification layer (the module named ``classifier``) stays float32.
  * Biases, LayerNorms and every other parameter stay float32.

Scopes (pre-registered in training/compress_eval.py; chosen on VALIDATION only):
  * "linear":            every nn.Linear except ``classifier``
  * "linear+embedding":  the above plus every nn.Embedding (per-row scales)

Two loaders produce the same model:
  * :func:`compress_inplace` converts an already-loaded fp32 model (used for the zero-shot
    model, loaded first while little else is resident).
  * :func:`load_compressed_from_safetensors` builds the model skeleton on the ``meta`` device
    (no memory), then reads the checkpoint ONE TENSOR AT A TIME and compresses each target
    weight as it is read, so the full fp32 model is never resident (used for DistilBERT).

:func:`state_fingerprint` hashes the final state (int8 values, scales, every fp32 tensor) so
the served model can be checked against the one that was validated.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Tuple

METHOD = "int8_weight_only_symmetric_per_channel"
SCOPES = ("linear+embedding", "linear")
EXCLUDED_MODULES = ("classifier",)
QMAX = 127


def _torch():
    import torch

    return torch


def quantize_rows(w) -> Tuple[object, object]:
    """Return (int8 tensor, float32 per-row scale of shape [rows, 1]) for a 2-D weight."""
    torch = _torch()
    w = w.detach().to(torch.float32)
    if w.dim() != 2:
        raise ValueError("quantize_rows needs a 2-D weight")
    amax = w.abs().amax(dim=1, keepdim=True)
    scale = torch.where(amax > 0, amax / QMAX, torch.ones_like(amax))
    q = torch.clamp(torch.round(w / scale), -QMAX, QMAX).to(torch.int8)
    return q, scale


def _module_classes():
    torch = _torch()
    nn = torch.nn
    F = torch.nn.functional

    class Int8Linear(nn.Module):
        """y = x @ (q * scale).T + bias, computed in float32."""

        def __init__(self, q, scale, bias):
            super().__init__()
            self.in_features, self.out_features = int(q.shape[1]), int(q.shape[0])
            self.register_buffer("qweight", q)
            self.register_buffer("scale", scale)
            if bias is not None:
                self.register_buffer("bias", bias.detach().to(torch.float32))
            else:
                self.bias = None

        @classmethod
        def from_weight(cls, weight, bias):
            q, scale = quantize_rows(weight)
            return cls(q, scale, bias)

        def forward(self, x):
            return F.linear(x, self.qweight.to(x.dtype) * self.scale.to(x.dtype), self.bias)

    class Int8Embedding(nn.Module):
        """Row lookup of q * scale, in float32 (inference only)."""

        def __init__(self, q, scale, padding_idx=None):
            super().__init__()
            self.num_embeddings, self.embedding_dim = int(q.shape[0]), int(q.shape[1])
            self.padding_idx = padding_idx
            self.register_buffer("qweight", q)
            self.register_buffer("scale", scale)

        @classmethod
        def from_weight(cls, weight, padding_idx=None):
            q, scale = quantize_rows(weight)
            return cls(q, scale, padding_idx)

        def forward(self, ids):
            return self.qweight[ids].to(torch.float32) * self.scale[ids]

    return Int8Linear, Int8Embedding


def targets(model, scope: str) -> Dict[str, str]:
    """{module name: 'linear' | 'embedding'} of the modules ``scope`` compresses."""
    if scope not in SCOPES:
        raise ValueError(f"unknown compression scope {scope!r}; expected one of {SCOPES}")
    nn = _torch().nn
    out: Dict[str, str] = {}
    for name, mod in model.named_modules():
        if name.split(".")[-1] in EXCLUDED_MODULES:
            continue
        if isinstance(mod, nn.Linear):
            out[name] = "linear"
        elif isinstance(mod, nn.Embedding) and scope == "linear+embedding":
            out[name] = "embedding"
    if not out:
        raise ValueError("no module to compress")
    return out


def _set_module(model, name: str, new) -> None:
    parent_name, _, child = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, child, new)


def _check_untied(model, names) -> None:
    seen: Dict[int, str] = {}
    for n in names:
        w = model.get_submodule(n).weight
        key = id(w)
        if key in seen:
            raise ValueError(f"{n} shares its weight with {seen[key]}; tied weights are not supported")
        seen[key] = n


def compress_inplace(model, scope: str):
    """Replace target modules of a loaded fp32 model, one at a time (old weights freed)."""
    Int8Linear, Int8Embedding = _module_classes()
    plan = targets(model, scope)
    _check_untied(model, plan)
    for name, kind in plan.items():
        mod = model.get_submodule(name)
        if kind == "linear":
            new = Int8Linear.from_weight(mod.weight, mod.bias)
        else:
            new = Int8Embedding.from_weight(mod.weight, mod.padding_idx)
        _set_module(model, name, new)
        del mod
    model.eval()
    return model


def _fill_nonpersistent_buffers(model) -> None:
    torch = _torch()
    for mod_name, mod in model.named_modules():
        for b_name, buf in list(mod._buffers.items()):
            if buf is None or not buf.is_meta:
                continue
            if b_name == "position_ids":
                n = buf.shape[-1]
                mod._buffers[b_name] = torch.arange(n, dtype=buf.dtype).expand(tuple(buf.shape)).clone()
            elif b_name == "token_type_ids":
                mod._buffers[b_name] = torch.zeros(tuple(buf.shape), dtype=buf.dtype)
            else:
                raise ValueError(f"buffer {mod_name}.{b_name} is not in the checkpoint and has no "
                                 "known value")


def load_compressed_from_safetensors(model_dir: Path, scope: str):
    """Build a compressed sequence-classification model without materialising fp32 weights.

    Peak memory ~ the compressed model + one fp32 tensor. The checkpoint's tensor names must
    equal the model's state_dict names exactly (true for save_pretrained output).
    """
    torch = _torch()
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForSequenceClassification

    Int8Linear, Int8Embedding = _module_classes()
    model_dir = Path(model_dir)
    config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    with torch.device("meta"):
        model = AutoModelForSequenceClassification.from_config(config)
    expected = set(model.state_dict().keys())
    plan = targets(model, scope)
    _check_untied(model, plan)
    with safe_open(str(model_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        if keys != expected:
            missing, extra = sorted(expected - keys), sorted(keys - expected)
            raise ValueError(f"checkpoint tensors differ from the model (missing {missing[:3]}, "
                             f"unexpected {extra[:3]})")
        used = set()
        for name, kind in plan.items():
            mod = model.get_submodule(name)
            w = f.get_tensor(f"{name}.weight").to(torch.float32)
            used.add(f"{name}.weight")
            if kind == "linear":
                bias = None
                if mod.bias is not None:
                    bias = f.get_tensor(f"{name}.bias").to(torch.float32)
                    used.add(f"{name}.bias")
                new = Int8Linear.from_weight(w, bias)
            else:
                new = Int8Embedding.from_weight(w, mod.padding_idx)
            _set_module(model, name, new)
            del w
        for key in sorted(keys - used):
            mod_name, _, leaf = key.rpartition(".")
            mod = model.get_submodule(mod_name) if mod_name else model
            t = f.get_tensor(key)
            if leaf in mod._parameters:
                mod._parameters[leaf] = torch.nn.Parameter(t, requires_grad=False)
            elif leaf in mod._buffers:
                mod._buffers[leaf] = t
            else:
                raise ValueError(f"cannot place checkpoint tensor {key}")
    _fill_nonpersistent_buffers(model)
    leftover = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if leftover:
        raise ValueError(f"tensors not loaded: {leftover[:3]}")
    model.eval()
    return model


def state_fingerprint(model) -> str:
    """sha256 over every state_dict tensor (name, dtype, shape, bytes), sorted by name."""
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        t = t.detach().contiguous().cpu()
        h.update(name.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.reshape(-1).view(_torch().uint8).numpy().tobytes())
    return h.hexdigest()


def compressed_bytes(model) -> Dict[str, int]:
    """Bytes held by the model's tensors, split by dtype (int8 vs float32)."""
    out: Dict[str, int] = {}
    for t in list(model.state_dict().values()):
        k = str(t.dtype).replace("torch.", "")
        out[k] = out.get(k, 0) + t.numel() * t.element_size()
    return out


def describe(scope: str) -> Dict[str, object]:
    return {"method": METHOD, "scope": scope, "excluded_modules": list(EXCLUDED_MODULES),
            "compute_dtype": "float32", "implementation": "shared/compression.py"}


__all__: List[str] = ["METHOD", "SCOPES", "quantize_rows", "targets", "compress_inplace",
                      "load_compressed_from_safetensors", "state_fingerprint", "compressed_bytes",
                      "describe"]
