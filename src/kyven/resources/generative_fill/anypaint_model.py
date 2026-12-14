# SPDX-License-Identifier: Apache-2.0
# Derived from OpenMOSS MOSS-Image-Base pipeline_moss_image.py (85975793)
# and MOSS AnyPaint moss_model.py and pipeline.py (7edba8f2).
# Copyright 2026 DeepMachine contributors. See ANYPAINT_NOTICE and ANYPAINT_LICENSE.
# Kyven modifications: inference-only modules, cached reference branch, INT8-compatible
# unmerged adapters and explicit latent projection without DiffSynth or PEFT.
"""MOSS AnyPaint model code. Imported only in the isolated worker."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class _RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        return y.to(x.dtype) * self.weight


def _situ(hidden, gate):
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def _rotate(x, rope):
    sin, cos = rope.chunk(2, -1)
    sin = torch.cat((sin, sin), -1).unsqueeze(-2)
    cos = torch.cat((cos, cos), -1).unsqueeze(-2)
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def _attention(q, k, v, rope, heads):
    shape = (*q.shape[:2], heads, q.shape[-1] // heads)
    q = _rotate(q.reshape(shape), rope).transpose(1, 2)
    k = _rotate(k.reshape(shape), rope).transpose(1, 2)
    v = v.reshape(shape).transpose(1, 2)
    return F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v).transpose(1, 2).flatten(2)


class _TextBlock(nn.Module):
    def __init__(self, dim, ffn_dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = _RMSNorm(dim), _RMSNorm(dim)
        self.q_norm, self.k_norm = _RMSNorm(dim // heads), _RMSNorm(dim // heads)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ffn_gate, self.ffn_up = nn.Linear(dim, ffn_dim), nn.Linear(dim, ffn_dim)
        self.ffn_down = nn.Linear(ffn_dim, dim)

    def forward(self, x, rope):
        q, k, v = self.qkv(self.norm1(x)).chunk(3, -1)
        q = self.q_norm(q.unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(k.unflatten(-1, (self.heads, -1))).flatten(2)
        x = x + self.proj(_attention(q, k, v, rope, self.heads))
        y = self.norm2(x)
        return x + self.ffn_down(_situ(self.ffn_up(y), self.ffn_gate(y)))


class _TextProjection(nn.Module):
    def __init__(self, text_dim, dim, ffn_dim, heads):
        super().__init__()
        self.proj = nn.Linear(text_dim, dim)
        self.blocks = nn.ModuleList([_TextBlock(dim, ffn_dim, heads) for _ in range(2)])

    def forward(self, x, rope):
        x = self.proj(x.to(self.proj.weight.dtype))
        for block in self.blocks:
            x = block(x, rope)
        return x


class _Block(nn.Module):
    def __init__(self, dim, ffn_dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = _RMSNorm(dim), _RMSNorm(dim)
        self.q_norm, self.k_norm = _RMSNorm(dim // heads), _RMSNorm(dim // heads)
        self.proj = nn.ModuleDict({
            name: nn.Linear(dim, dim, bias=False) for name in ('q', 'k', 'v', 'o')
        })
        self.proj['ffn_up_gate'] = nn.Linear(dim, 2 * ffn_dim, bias=False)
        self.proj['ffn_down'] = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x, rope, modulation, reference=None):
        # The clean branch runs on its own. Only targets attend its cached keys/values.
        shift, scale, gate, ff_shift, ff_scale, ff_gate = modulation.unbind(1)
        y = (self.norm1(x) * (1 + scale[:, None]) + shift[:, None]).to(x.dtype)

        def project(name):
            return self.proj[name](y).unflatten(-1, (self.heads, -1))

        q = _rotate(self.q_norm(project("q")), rope).transpose(1, 2)
        k = _rotate(self.k_norm(project("k")), rope).transpose(1, 2)
        v = project("v").transpose(1, 2)
        if reference is not None:
            k = torch.cat((k, reference[0]), 2)
            v = torch.cat((v, reference[1]), 2)
        attended = F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v)
        x = x + self.proj["o"](attended.transpose(1, 2).flatten(2)) * gate[:, None]
        y = (self.norm2(x) * (1 + ff_scale[:, None]) + ff_shift[:, None]).to(x.dtype)
        hidden, activation = self.proj["ffn_up_gate"](y).chunk(2, -1)
        x = x + self.proj["ffn_down"](_situ(hidden, activation)) * ff_gate[:, None]
        return (x, (k, v)) if reference is None else x


class _RoPE(nn.Module):
    def __init__(self, head_dim, base):
        super().__init__()
        self.num_bands = head_dim // 8
        self.base = base
        self.register_buffer('bands', self._default_bands(torch.device('cpu')))

    def _default_bands(self, device):
        # Match training's CPU fp32 construction, including under meta init.
        exponent = torch.arange(self.num_bands, device='cpu', dtype=torch.float32) / self.num_bands
        return (1 / (self.base ** exponent)).to(device)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        # .float() cannot recover frequencies already rounded by .to(bf16).
        self.bands = self._default_bands(self.bands.device)
        return self

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        # Frequencies are derived constants; retain the key for checkpoint compatibility.
        self.bands = self._default_bands(self.bands.device)

    def forward(self, target_size, length, reference_size=None):
        height, width = target_size
        rows, cols = reference_size or target_size
        device = self.bands.device
        y, x = torch.meshgrid(torch.arange(rows, device=device), torch.arange(cols, device=device), indexing="ij")
        coords = torch.stack((torch.zeros_like(y), torch.full_like(y, length), y, x), -1).flatten(0, 1).float()
        if reference_size is not None:
            # Register the 384px reference at the target's pixel centers on its own axis.
            coords[:, 0] = 1
            coords[:, 2] = (coords[:, 2] + .5) * height / rows - .5
            coords[:, 3] = (coords[:, 3] + .5) * width / cols - .5
        coords[:, 2] -= (height - 1) / 2
        coords[:, 3] -= (width - 1) / 2
        if reference_size is None:
            text = torch.zeros(length, 4, device=device)
            text[:, 1] = torch.arange(length, device=device)
            coords = torch.cat((coords, text))
        phase = coords.unsqueeze(-1) * self.bands
        return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0)


class AnyPaintDiT(nn.Module):
    """Single-image inference with a clean, self-attending reference branch."""

    def __init__(self, dim=3072, ffn_dim=8192, num_heads=24, num_layers=42,
                 text_dim=4096, freq_dim=256, latent_channels=128, rope_base=10000.0):
        super().__init__()
        if dim % num_heads or (dim // num_heads) % 8 or freq_dim % 2:
            raise ValueError('Require dim divisible by heads, head_dim divisible by 8, and even freq_dim.')
        self.freq_dim = freq_dim
        self.video_embedder = nn.Linear(latent_channels, dim)
        self.text_embedder = _TextProjection(text_dim, dim, ffn_dim, num_heads)
        self.rope = _RoPE(dim // num_heads, rope_base)
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.shared_block_modulation = nn.Linear(dim, 6 * dim)
        self.layers = nn.ModuleList([_Block(dim, ffn_dim, num_heads) for _ in range(num_layers)])
        self.final_norm_video = _RMSNorm(dim)
        self.final_linear_video = nn.Linear(dim, latent_channels, bias=False)
        self.video_head_modulation = nn.Linear(dim, 2 * dim)

    def _time(self, timestep, like):
        half = self.freq_dim // 2
        freq = 10000 ** (-torch.arange(half, device=like.device, dtype=torch.float64) / half)
        phase = timestep.double().reshape(1, 1) * freq
        embedding = torch.cat((phase.cos(), phase.sin()), -1).float().to(like.dtype)
        time = self.time_embedding(embedding)
        return self.shared_block_modulation(time).view(1, 6, -1), self.video_head_modulation(time).view(1, 2, -1)

    def reference_cache(self, reference, target_size, length):
        rope = self.rope(target_size, length, reference.shape[-2:]).to(reference.dtype)
        mod, _ = self._time(reference.new_zeros(1), reference)
        x = self.video_embedder(reference.flatten(2).transpose(1, 2).contiguous())
        cache = []
        for layer in self.layers:
            x, kv = layer(x, rope, mod)
            cache.append(kv)
        return cache

    def forward(self, latent, timestep, text, cache):
        height, width = latent.shape[-2:]
        pixels = height * width
        rope = self.rope((height, width), text.shape[1]).to(latent.dtype)
        context = self.text_embedder(text, rope[:, pixels:])
        video = self.video_embedder(latent.flatten(2).transpose(1, 2).contiguous())
        x = torch.cat((video, context), 1)
        mod, head = self._time(timestep, latent)
        for layer, kv in zip(self.layers, cache, strict=True):
            x = layer(x, rope, mod, kv)
        x = self.final_norm_video(x[:, :pixels]) * (1 + head[:, 1, None]) + head[:, 0, None]
        return self.final_linear_video(x).transpose(1, 2).reshape_as(latent)


class AdaptedLinear(nn.Module):
    """Apply the task LoRA and the FP32 DMD2 delta without merging either into INT8."""

    def __init__(self, base, task, dmd):
        super().__init__()
        self.base = base
        self.lora_A, self.lora_B = (nn.Parameter(w, requires_grad=False) for w in task)
        self.dmd_A, self.dmd_B = (nn.Parameter(w, requires_grad=False) for w in dmd)

    def forward(self, x):
        result = self.base(x)
        task = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B)
        distill = F.linear(F.linear(x.float(), self.dmd_A), self.dmd_B)
        return (result + task + distill).to(result.dtype)


def attach_adapters(model, root):
    from safetensors.torch import load_file

    task = load_file(str(root / "moss_anypaint_rank32.safetensors"))
    dmd = load_file(str(root / "lora_dmd2.safetensors"))

    def take(state, key, shape, dtype):
        value = state.pop(key, None)
        if value is None or value.shape != shape or value.dtype != dtype or not torch.isfinite(value).all():
            raise ValueError(f"Invalid MOSS adapter tensor: {key}")
        return value

    for index, layer in enumerate(model.layers):
        for name, linear in layer.proj.items():
            prefix = f"layers.{index}.proj.{name}."
            distilled = "diffusion_model." + prefix
            if float(dmd.pop(distilled + "alpha")) != 128:
                raise ValueError(f"Invalid DMD2 alpha for {prefix}")
            inputs, outputs = linear.in_features, linear.out_features
            task_pair = (
                take(task, prefix + "lora_A.default.weight", (32, inputs), torch.bfloat16),
                take(task, prefix + "lora_B.default.weight", (outputs, 32), torch.bfloat16),
            )
            dmd_pair = (
                take(dmd, distilled + "lora_down.weight", (128, inputs), torch.float32),
                take(dmd, distilled + "lora_up.weight", (outputs, 128), torch.float32),
            )
            layer.proj[name] = AdaptedLinear(linear, task_pair, dmd_pair)
    if task or dmd:
        raise ValueError("Unexpected MOSS adapter keys. Repair the AnyPaint bundle.")


def schedule(steps):
    """Nearest training-grid sigmas from the MOSS Euler sampler, shift 5, CFG 1."""
    values = torch.linspace(1, 5 / 1004, steps)
    shifted = 5 * values / (1 + 4 * values)
    training = torch.linspace(1, .001, 1000).flip(0)
    indices = (shifted[:, None] - training).abs().argmin(1)
    return torch.cat((torch.unique_consecutive(training[indices]), torch.zeros(1)))


def sample(model, known, reference, text, selected, steps, seed, progress, *, guide_background=False):
    """Preserve the known area at the next noise level after every Euler update."""
    # Cover even a one-pixel stroke. A nearest downsample can lose it completely.
    keep = F.adaptive_max_pool2d(selected.float(), known.shape[-2:]) == 0
    cache = model.reference_cache(reference, known.shape[-2:], text.shape[1])
    noise = torch.randn(known.shape, generator=torch.Generator("cpu").manual_seed(seed),
                        dtype=torch.float32).to(known.device)
    latent = noise
    sigmas = schedule(steps).to(known.device)
    for i, sigma in enumerate(sigmas[:-1]):
        progress(i, len(sigmas) - 1)
        prediction = model(latent.bfloat16(), sigma * 1000, text, cache).float()
        following = sigmas[i + 1]
        latent = latent + (following - sigma) * prediction
        next_known = (1 - following) * known + following * noise
        if guide_background:
            # At high noise levels keep the broad layout of the reconstructed
            # background. The final update is entirely the model's prediction.
            latent = torch.lerp(latent, next_known, following.square())
        latent = torch.where(keep, next_known, latent)
    if not torch.isfinite(latent).all():
        raise RuntimeError("MOSS generated non-finite latents.")
    return latent
