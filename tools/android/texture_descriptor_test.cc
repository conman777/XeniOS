/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include <array>
#include <cstring>

#include "third_party/catch/include/catch.hpp"
#include "xenia/gpu/vulkan/android_memory_pressure.h"
#include "xenia/gpu/vulkan/fixed16_storage.h"
#include "xenia/gpu/vulkan/float_constants.h"
#include "xenia/gpu/vulkan/texture_descriptor_cache.h"

namespace xe::gpu::vulkan {

TEST_CASE("Fallback storage converts only fixed-point RG and RGBA",
          "[gpu_fixed16]") {
  using Format = xenos::ColorRenderTargetFormat;
  for (Format format : {Format::k_16_16, Format::k_16_16_16_16}) {
    CHECK(UsesFloat16ForFixedColor(format, false));
    CHECK_FALSE(UsesFloat16ForFixedColor(format, true));
  }
  for (Format format : {Format::k_16_16_FLOAT, Format::k_16_16_16_16_FLOAT,
                        Format::k_2_10_10_10_FLOAT, Format::k_8_8_8_8}) {
    CHECK_FALSE(UsesFloat16ForFixedColor(format, false));
    CHECK_FALSE(UsesFloat16ForFixedColor(format, true));
  }
  CHECK(Fixed16ClearToHalf(0) == 0);
  CHECK(Fixed16ClearToHalf(1) == 0x0200);
  CHECK(Fixed16ClearToHalf(0xFFFF) == 0x8200);
  CHECK(Fixed16ClearToHalf(0x4000) == 0x3800);
  CHECK(Fixed16ClearToHalf(0xC000) == 0xB800);
  CHECK(Fixed16ClearToHalf(0x7FFF) == 0x3C00);
  CHECK(Fixed16ClearToHalf(0x8000) == 0xBC00);
  CHECK(Fixed16ClearToHalf(0x8001) == 0xBC00);
}

TEST_CASE("Only an oversized virtual Vulkan heap falls back to VMA blocks",
          "[gpu_pressure]") {
  constexpr uint64_t kMiB = 1ull << 20;
  constexpr uint64_t kRam = 5922 * kMiB;
  constexpr auto* kVirtual = "Goldfish GFXStream (llvmpipe)";
  CHECK(UseAndroidAllocatorUsage(kVirtual, kRam, 78121 * kMiB));
  CHECK_FALSE(UseAndroidAllocatorUsage(kVirtual, kRam, 256 * kMiB));
  CHECK_FALSE(UseAndroidAllocatorUsage(kVirtual, 0, 78121 * kMiB));
  CHECK_FALSE(UseAndroidAllocatorUsage("Adreno", kRam, 6144 * kMiB));
  CHECK_FALSE(UseAndroidAllocatorUsage("Mali", kRam, 6144 * kMiB));
}

TEST_CASE("Sustained GPU pressure cannot trigger a wait on every draw",
          "[gpu_pressure]") {
  CHECK(AndroidReclaimDue(50, 0, 15000, false, false));
  CHECK_FALSE(AndroidReclaimDue(10040, 10000, 15000, false, false));
  CHECK(AndroidReclaimDue(10040, 10000, 15000, true, false));
  CHECK_FALSE(AndroidReclaimDue(10040, 10000, 15000, true, true));
  CHECK(AndroidReclaimDue(10500, 10000, 15000, true, true));
  CHECK_FALSE(AndroidReclaimDue(10500, 10000, 15000, false, true));
  CHECK(AndroidReclaimDue(25000, 10000, 15000, false, true));
}

TEST_CASE("Packed float constants keep exact register order and bit patterns",
          "[gpu_constants]") {
  std::array<uint32_t, 256 * 4> regs;
  uint32_t random = 0x4113DADF;
  auto next = [&] {
    random = random * 1664525u + 1013904223u;
    return random;
  };
  for (auto& v : regs) {
    v = next();
  }
  auto test = [&](uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    uint64_t map[4] = {a, b, c, d};
    // Include the untouched suffix and two guard words in the comparison.
    std::array<uint32_t, 256 * 4 + 2> expected;
    expected.fill(0xDEADBEEF);
    auto actual = expected;
    size_t index = 1;
    for (size_t i = 0; i < 256; ++i) {
      if (map[i / 64] & (UINT64_C(1) << (i % 64))) {
        std::memcpy(expected.data() + index, regs.data() + i * 4, 16);
        index += 4;
      }
    }
    PackFloatConstants(reinterpret_cast<uint8_t*>(actual.data() + 1),
                       regs.data(), map);
    CAPTURE(a, b, c, d);
    REQUIRE(actual == expected);
  };
  test(0, 0, 0, 0);
  test(UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX);
  test(0, UINT64_MAX, 0, 0);
  test(0xFF00000000000000ull, UINT64_MAX, 3, UINT64_C(1) << 63);
  test(0x5555555555555555ull, 0, 0, 0xAAAAAAAAAAAAAAAAull);
  for (unsigned i = 0; i < 64; ++i) {
    test(UINT64_C(1) << i, UINT64_MAX << i, UINT64_MAX >> i, 0);
  }
  for (unsigned i = 0; i < 512; ++i) {
    uint64_t bits[4];
    for (auto& mask : bits) {
      mask = uint64_t(next()) << 32;
      mask |= next();
    }
    test(bits[0], bits[1], bits[2], bits[3]);
  }
}

TEST_CASE("Recurrent texture sets are reusable only with identical bindings",
          "[texture_sets]") {
  TextureDescriptorCache cache;
  auto layout = VkDescriptorSetLayout(0x1000);
  auto set_a = VkDescriptorSet(0x2000);
  auto set_b = VkDescriptorSet(0x3000);
  VkDescriptorImageInfo images[3] = {};
  images[0].imageView = VkImageView(0x4000);
  images[1].imageView = VkImageView(0x5000);
  images[0].imageLayout = images[1].imageLayout =
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  images[2].sampler = VkSampler(0x6000);
  TextureDescriptorCache::Bindings key{5, 7, layout, 2, 1, images};
  CHECK(cache.Find(key) == VK_NULL_HANDLE);
  cache.Insert(key, set_a);
  CHECK(cache.Find(key) == set_a);
  images[1].imageView = VkImageView(0x7000);
  CHECK(cache.Find(key) == VK_NULL_HANDLE);
  cache.Insert(key, set_b);
  CHECK(cache.Find(key) == set_b);
  images[1].imageView = VkImageView(0x5000);
  CHECK(cache.Find(key) == set_a);
  images[1].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
  CHECK(cache.Find(key) == VK_NULL_HANDLE);
  images[1].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  images[2].sampler = VkSampler(0x8000);
  CHECK(cache.Find(key) == VK_NULL_HANDLE);
  images[2].sampler = VkSampler(0x6000);
  auto other = key;
  other.layout = VkDescriptorSetLayout(0x9000);
  CHECK(cache.Find(other) == VK_NULL_HANDLE);
  other = key;
  ++other.frame;
  CHECK(cache.Find(other) == VK_NULL_HANDLE);
  other = key;
  ++other.submission;
  CHECK(cache.Find(other) == VK_NULL_HANDLE);
  other = key;
  other.texture_count = 1;
  other.sampler_count = 2;
  CHECK(cache.Find(other) == VK_NULL_HANDLE);
  CHECK(cache.Find(key) == set_a);
  cache.Clear();
  CHECK(cache.Find(key) == VK_NULL_HANDLE);
}

TEST_CASE("Texture cache collisions never return stale descriptor handles",
          "[texture_sets]") {
  TextureDescriptorCache cache;
  VkDescriptorImageInfo image{};
  image.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  TextureDescriptorCache::Bindings key{1, 2, VkDescriptorSetLayout(0xA000),
                                       1, 0, &image};
  size_t hits = 0;
  for (uintptr_t i = 1; i <= 512; ++i) {
    image.imageView = VkImageView(i * 4096);
    REQUIRE(cache.Find(key) == VK_NULL_HANDLE);
    cache.Insert(key, VkDescriptorSet(i));
  }
  for (uintptr_t i = 1; i <= 512; ++i) {
    image.imageView = VkImageView(i * 4096);
    if (auto found = cache.Find(key)) {
      ++hits;
      REQUIRE(found == VkDescriptorSet(i));
    }
  }
  CHECK(hits > 32);
}

}  // namespace xe::gpu::vulkan
