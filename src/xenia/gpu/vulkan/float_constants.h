/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_VULKAN_FLOAT_CONSTANTS_H_
#define XENIA_GPU_VULKAN_FLOAT_CONSTANTS_H_

#include <cstdint>
#include <cstring>

#include "xenia/base/math.h"

namespace xe::gpu::vulkan {

// The shader indexes referenced float4 registers in ascending order.
// Copy consecutive runs together, without reading any unreferenced slots.
inline void PackFloatConstants(uint8_t* dest, const uint32_t* source,
                               const uint64_t (&bitmap)[4]) {
  constexpr size_t kBytes = sizeof(uint32_t) * 4;
  if ((bitmap[0] & bitmap[1] & bitmap[2] & bitmap[3]) == UINT64_MAX) {
    // Dynamic addressing exposes the entire bank.
    std::memcpy(dest, source, 256 * kBytes);
    return;
  }
  for (uint64_t mask : bitmap) {
    // No adjacent registers. Skip run detection for sparse layouts.
    if (!(mask & (mask >> 1))) {
      while (mask) {
        const uint32_t index = xe::tzcnt(mask);
        mask &= mask - 1;
        std::memcpy(dest, source + index * 4, kBytes);
        dest += kBytes;
      }
      source += 64 * 4;
      continue;
    }
    while (mask) {
      uint32_t first = xe::tzcnt(mask);
      // Set the bits preceding the run, then carry into the first gap.
      // Overflow to zero is intentional for a run ending at bit 63.
      uint64_t after = (mask | (mask - 1)) + 1;
      uint32_t count = xe::tzcnt(after) - first;
      if (count == 1) {
        std::memcpy(dest, source + first * 4, kBytes);
      } else {
        std::memcpy(dest, source + first * 4, count * kBytes);
      }
      dest += count * kBytes;
      mask &= after;
    }
    source += 64 * 4;
  }
}

}  // namespace xe::gpu::vulkan

#endif  // XENIA_GPU_VULKAN_FLOAT_CONSTANTS_H_
