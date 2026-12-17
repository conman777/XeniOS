/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_VULKAN_ANDROID_MEMORY_PRESSURE_H_
#define XENIA_GPU_VULKAN_ANDROID_MEMORY_PRESSURE_H_

#include <cstdint>
#include <cstring>

namespace xe::gpu::vulkan {

inline bool UseAndroidAllocatorUsage(const char* device_name,
                                     uint64_t physical_memory,
                                     uint64_t heap_usage) {
  // Software Vulkan behind GFXStream may report the host's system-wide
  // usage. Only discard that estimate when it exceeds the virtual device's
  // entire RAM. Physical drivers keep their own budget and pressure checks.
  return physical_memory && heap_usage > physical_memory &&
         std::strstr(device_name, "GFXStream") != nullptr;
}

inline bool AndroidReclaimDue(uint64_t now_ms, uint64_t last_ms,
                              uint64_t cooldown_ms, bool emergency,
                              bool last_emergency) {
  // Reclaim immediately on entering emergency pressure. Repeated waits on
  // the same reading cannot recover more memory, so allow one per sample
  // while under sustained pressure. Normal reclamation uses the profile.
  if (!last_ms || (emergency && !last_emergency)) {
    return true;
  }
  return now_ms >= last_ms + (emergency ? 500 : cooldown_ms);
}

}  // namespace xe::gpu::vulkan

#endif  // XENIA_GPU_VULKAN_ANDROID_MEMORY_PRESSURE_H_
