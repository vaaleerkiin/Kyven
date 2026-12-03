#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
const char* launch_components(uintptr_t image, uintptr_t labels, uintptr_t scratch,
                              uintptr_t areas, int batches, int height, int width,
                              uintptr_t stream);
#ifdef __cplusplus
}
#endif
