"""SAM 2 connected components for contiguous PyTorch masks on CPU and CUDA."""
from libc.stdint cimport uintptr_t

cdef extern from "launch.h":
    const char* launch_components(uintptr_t image, uintptr_t labels, uintptr_t scratch,
                                  uintptr_t counts, int batches, int height, int width,
                                  uintptr_t stream) noexcept nogil


def connected_components_cpu(image, connectivity=8):
    """Return labels and one area per foreground component for a 2D uint8 image."""
    import cv2

    if connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8.")
    _, labels, stats, _ = cv2.connectedComponentsWithStats(image, connectivity=connectivity)
    sizes = stats[:, cv2.CC_STAT_AREA]
    sizes[0] = 0
    return labels, sizes


def get_connected_componnets(mask):
    """Return labels and pixel areas using SAM 2's original public spelling."""
    cdef const char* error
    import torch

    if mask.ndim != 4 or mask.shape[1] != 1 or mask.dtype != torch.uint8:
        raise ValueError("Expected a uint8 tensor of shape [N, 1, H, W].")
    if mask.device.type not in ("cpu", "cuda"):
        raise ValueError("SAM 2 connected components requires a CPU or CUDA tensor.")
    batches, _, height, width = mask.shape
    if not mask.numel():
        return torch.zeros_like(mask, dtype=torch.int32), torch.zeros_like(mask, dtype=torch.int32)
    if (height + height % 2) * (width + width % 2) >= 2**31:
        raise ValueError("The mask exceeds the range of 32-bit component labels.")
    if not mask.is_cuda:
        import numpy as np

        images = mask.detach().contiguous().numpy()
        labels = np.empty(images.shape, dtype=np.int32)
        areas = np.empty_like(labels)
        for index, image in enumerate(images[:, 0]):
            plane, sizes = connected_components_cpu(image)
            labels[index, 0] = plane
            areas[index, 0] = sizes[plane]
        return torch.from_numpy(labels), torch.from_numpy(areas)

    # The upstream CUDA kernel labels 2x2 blocks. Zero padding cannot join components.
    with torch.cuda.device(mask.device):
        image = torch.nn.functional.pad(mask, (0, width % 2, 0, height % 2)) if (
            height % 2 or width % 2) else mask
        image = image.contiguous()
        labels = torch.zeros_like(image, dtype=torch.int32)
        scratch = torch.zeros_like(labels)
        areas = torch.zeros_like(labels)
        stream = torch.cuda.current_stream(mask.device)
        image.record_stream(stream)
        error = launch_components(image.data_ptr(), labels.data_ptr(), scratch.data_ptr(),
                                  areas.data_ptr(), batches, image.shape[2], image.shape[3],
                                  stream.cuda_stream)
        if error != NULL:
            raise RuntimeError((<bytes>error).decode("ascii", "replace"))
    return labels[:, :, :height, :width], areas[:, :, :height, :width]
