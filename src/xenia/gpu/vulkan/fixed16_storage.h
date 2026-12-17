/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_VULKAN_FIXED16_STORAGE_H_
#define XENIA_GPU_VULKAN_FIXED16_STORAGE_H_

#include <algorithm>
#include <cstdint>

#include "xenia/base/math.h"
#include "xenia/gpu/xenos.h"

namespace xe::gpu::vulkan {

inline bool UsesFloat16ForFixedColor(xenos::ColorRenderTargetFormat format,
                                     bool snorm16_supported) {
  return !snorm16_supported &&
         (format == xenos::ColorRenderTargetFormat::k_16_16 ||
          format == xenos::ColorRenderTargetFormat::k_16_16_16_16);
}

// The UINT view of the fallback attachment holds half-float encodings.
// Values are normalized here. Guest range scaling is applied by the same
// shaders as for native SNORM. In [-1, 1] the two half formats coincide.
inline uint16_t Fixed16ClearToHalf(uint16_t bits) {
  const float normalized = std::max(-1.0f, int16_t(bits) / 32767.0f);
  return xe::float_to_xenos_half(normalized, true, true);
}

}  // namespace xe::gpu::vulkan

#endif  // XENIA_GPU_VULKAN_FIXED16_STORAGE_H_
