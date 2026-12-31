"""Drain the native LTX Conv VAE's output writes without storing the RGB movie."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any


class _AlphaOutput:
    """Implement the Conv decoder's output_buffer[:, :, start:stop].copy_(chunk)."""

    def __init__(self, vae: Any, kept: range, shape: tuple, write: Callable) -> None:
        self.vae = vae
        self.kept = kept
        self.shape = shape
        self.write = write
        self.offset = self.stop = self.written = 0

    def __getitem__(self, slices: tuple[slice, ...]) -> _AlphaOutput:
        batch, channels, time = slices
        if (batch != slice(None) or channels != slice(None) or time.step is not None
                or time.start != self.offset or not self.offset < time.stop <= self.shape[2]):
            raise RuntimeError(f"Unexpected VAE output slice {slices} at frame {self.offset}")
        self.stop = time.stop
        return self

    def copy_(self, chunk: Any) -> None:
        count = self.stop - self.offset
        if count <= 0 or chunk.shape != (1, 3, count, *self.shape[3:]):
            raise RuntimeError(f"Unexpected VAE output shape {chunk.shape} at frame {self.offset}")
        # Skip Frame Hold replicas and trailing padding *before* any transfer.
        # Match comfy.sd.VAE.decode: normalize after casting to the output dtype.
        if self.written < len(self.kept) and self.kept[self.written] < self.stop:
            start = self.kept[self.written] - self.offset
            stop = min(self.stop, self.kept.stop) - self.offset
            red = chunk[0, 0, start:stop:self.kept.step].to(
                device=self.vae.output_device, dtype=self.vae.vae_output_dtype(), copy=True,
            )
            for frame in self.vae.process_output(red).float().cpu().numpy():
                self.write(self.written, frame)
                self.written += 1
        self.offset = self.stop


def stream_alpha(vae: Any, samples: Any, kept: range, padded: int, canvas: tuple[int, int],
                 write: Callable[[int, Any], None]) -> None:
    """Run one continuous decode. Only the VAE partitions its temporal activations."""
    model = vae.first_stage_model
    width, height = canvas
    shape = (1, 3, padded, height, width)
    if not getattr(model, "comfy_has_chunked_io", False):
        raise RuntimeError("The linked LTX Conv VAE does not support streamed output.")
    if tuple(model.decode_output_shape(samples.shape)) != shape:
        raise RuntimeError(f"Expected VAE output shape {shape}")
    output = _AlphaOutput(vae, kept, shape, write)
    model.decode(samples.to(device=vae.device, dtype=vae.vae_dtype), output_buffer=output)
    if output.offset != padded or output.written != len(kept):
        raise RuntimeError(f"Incomplete VAE output: {output.offset}/{padded} frames decoded, "
                           f"{output.written}/{len(kept)} mattes written")
