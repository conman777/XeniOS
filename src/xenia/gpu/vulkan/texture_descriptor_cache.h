/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_VULKAN_TEXTURE_DESCRIPTOR_CACHE_H_
#define XENIA_GPU_VULKAN_TEXTURE_DESCRIPTOR_CACHE_H_

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

#include "xenia/ui/vulkan/vulkan_api.h"

namespace xe::gpu::vulkan {

// One cache per shader stage. The transient pool owns the sets and holds
// them until their frame completes. Views and samplers stay alive within a
// submission. The cache never extends either lifetime.
class TextureDescriptorCache {
 public:
  struct Bindings {
    uint64_t submission;
    uint64_t frame;
    VkDescriptorSetLayout layout;
    uint32_t texture_count;
    uint32_t sampler_count;
    const VkDescriptorImageInfo* images;
  };

  VkDescriptorSet Find(const Bindings& key) {
    // The most common hit needs no hashing.
    if (entries_[last_].Matches(key)) {
      return entries_[last_].set;
    }
    const size_t slot = Slot(key);
    if (slot != last_ && entries_[slot].Matches(key)) {
      last_ = slot;
      return entries_[slot].set;
    }
    return VK_NULL_HANDLE;
  }

  void Insert(const Bindings& key, VkDescriptorSet set) {
    last_ = Slot(key);
    Entry& entry = entries_[last_];
    entry.set = set;
    entry.submission = key.submission;
    entry.frame = key.frame;
    entry.layout = key.layout;
    entry.texture_count = key.texture_count;
    entry.images.assign(key.images,
                        key.images + key.texture_count + key.sampler_count);
  }

  void Clear() {
    for (Entry& entry : entries_) {
      entry.set = VK_NULL_HANDLE;
    }
  }

 private:
  struct Entry {
    VkDescriptorSet set = VK_NULL_HANDLE;
    uint64_t submission = 0;
    uint64_t frame = 0;
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    uint32_t texture_count = 0;
    std::vector<VkDescriptorImageInfo> images;

    bool Matches(const Bindings& key) const {
      if (set == VK_NULL_HANDLE || submission != key.submission ||
          frame != key.frame || layout != key.layout ||
          texture_count != key.texture_count ||
          images.size() != key.texture_count + key.sampler_count) {
        return false;
      }
      for (size_t i = 0; i < images.size(); ++i) {
        const auto& a = images[i];
        const auto& b = key.images[i];
        if (a.sampler != b.sampler || a.imageView != b.imageView ||
            a.imageLayout != b.imageLayout) {
          return false;
        }
      }
      return true;
    }
  };

  // Direct mapped, with an exact comparison above. Hash handles rather than
  // VkDescriptorImageInfo bytes (the struct can have trailing padding).
  static constexpr uint32_t kSlotBits = 8;
  static size_t Slot(const Bindings& key) {
    constexpr uint64_t kMultiplier = UINT64_C(0x9E3779B97F4A7C15);
    uint64_t hash = std::hash<VkDescriptorSetLayout>{}(key.layout);
    for (uint32_t i = 0; i < key.texture_count; ++i) {
      hash = (hash ^ std::hash<VkImageView>{}(key.images[i].imageView)) *
             kMultiplier;
    }
    for (uint32_t i = 0; i < key.sampler_count; ++i) {
      auto sampler = key.images[key.texture_count + i].sampler;
      hash = (hash ^ std::hash<VkSampler>{}(sampler)) * kMultiplier;
    }
    return size_t(hash >> (64 - kSlotBits));
  }

  std::array<Entry, 1u << kSlotBits> entries_;
  size_t last_ = 0;
};

}  // namespace xe::gpu::vulkan

#endif  // XENIA_GPU_VULKAN_TEXTURE_DESCRIPTOR_CACHE_H_
