#include <cuda_runtime.h>
#include "launch.h"
// Extracted verbatim from the pinned HQ-SAM 2 source by build_wheel.py.
#include "kernels.cuh"

extern "C" const char* launch_components(uintptr_t image, uintptr_t labels, uintptr_t scratch,
                                         uintptr_t areas, int batches, int height, int width,
                                         uintptr_t stream_address) {
    const dim3 block(BLOCK_COLS, BLOCK_ROWS);
    const dim3 components_grid((width + 2 * BLOCK_COLS - 1) / (2 * BLOCK_COLS),
                               (height + 2 * BLOCK_ROWS - 1) / (2 * BLOCK_ROWS));
    const dim3 pixels_grid((width + BLOCK_COLS - 1) / BLOCK_COLS,
                           (height + BLOCK_ROWS - 1) / BLOCK_ROWS);
    auto stream = reinterpret_cast<cudaStream_t>(stream_address);
    for (int batch = 0; batch < batches; ++batch) {
        const size_t offset = static_cast<size_t>(batch) * height * width;
        auto* img = reinterpret_cast<uint8_t*>(image) + offset;
        auto* lab = reinterpret_cast<int32_t*>(labels) + offset;
        auto* tmp = reinterpret_cast<int32_t*>(scratch) + offset;
        auto* count = reinterpret_cast<int32_t*>(areas) + offset;
        cc2d::init_labeling<<<components_grid, block, 0, stream>>>(lab, width, height);
        cc2d::merge<<<components_grid, block, 0, stream>>>(img, lab, width, height);
        cc2d::compression<<<components_grid, block, 0, stream>>>(lab, width, height);
        cc2d::final_labeling<<<components_grid, block, 0, stream>>>(img, lab, width, height);
        cc2d::init_counting<<<pixels_grid, block, 0, stream>>>(lab, tmp, width, height);
        cc2d::final_counting<<<pixels_grid, block, 0, stream>>>(lab, tmp, count, width, height);
    }
    const auto status = cudaGetLastError();
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}
