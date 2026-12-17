/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_VULKAN_VULKAN_DIRECT_RESOLVE_BLIT_KEY_H_
#define XENIA_GPU_VULKAN_VULKAN_DIRECT_RESOLVE_BLIT_KEY_H_

#include <cstdint>

#include "xenia/base/assert.h"

// Description of the fragment shaders of
// vulkan_direct_rt_to_texture_blit_resolve (see VulkanRenderTargetCache), with
// no dependencies on the Vulkan backend or on the SPIR-V generation (the
// generator is in vulkan_direct_resolve_blit_shader.h).

namespace xe {
namespace gpu {
namespace vulkan {

// What the source host render target contains.
enum class DirectResolveBlitSource : uint32_t {
  // 8_8_8_8 or 2_10_10_10 stored as UNORM - the texels are written as they
  // are (after the red / blue swap) to a texture of the same host format.
  kUNormTexels,
  // 2_10_10_10_FLOAT stored as float16 - converted to 7e3 as by the dump
  // (and back as by the resolve), the alpha to 2-bit UNORM.
  kFloat16As7e3,
  // 16_16 or 16_16_16_16 stored as SNORM16, read as raw bits through the
  // integer ownership transfer view, -32...32 fixed-point for the resolve.
  kFixed16,
  // vulkan_direct_rt_to_texture_blit_depth: the depth aspect of a depth /
  // stencil render target, converted to the 24-bit guest depth as by the
  // dump, and to float32 as by the texture load.
  kDepth,
};

// How the value computed by the resolve (after the exponent bias and the red /
// blue swap) is packed to the guest texture and loaded to the host texture.
enum class DirectResolveBlitDestPack : uint32_t {
  // Determined by the source (the only behavior before
  // vulkan_direct_rt_to_texture_blit_extended): kUNormTexels - the same UNORM
  // texels (8_8_8_8 packed to 8 bits if averaged), kFloat16As7e3 and kFixed16
  // - 16-bit UNORM (see the encoding in the key), kDepth - float32.
  kBySource,
  // k_16_16_16_16_FLOAT (XePack64bpp4Pixels - pack_half_2x16 with no
  // clamping, loaded with a raw copy to VK_FORMAT_R16G16B16A16_SFLOAT).
  kFloat16,
  // k_8_8_8_8 from a source that is not 8_8_8_8 (XePackR8G8B8A8UNorm -
  // saturated, multiplied by 255, 0.5 added, truncated; loaded with a raw
  // copy to VK_FORMAT_R8G8B8A8_UNORM).
  kUNorm8,
};

union DirectResolveBlitShaderKey {
  uint32_t key;
  struct {
    DirectResolveBlitSource source : 2;
    // For kFixed16, whether the source is 16_16, not 16_16_16_16.
    uint32_t source_is_rg : 1;
    // The source is 4x MSAA, and all 4 samples are averaged (otherwise the
    // source is 1x, unless source_1x_as_4x, source_2x or source_4x_single).
    // For kUNormTexels, the source is 8_8_8_8 then, and the samples are
    // converted to the 8-bit integers and back, and the average is packed to
    // 8 bits, as by the dump and the resolve.
    uint32_t source_4x_average : 1;
    uint32_t swap_red_blue : 1;
    // VulkanTextureCache::DirectResolveBlitEncoding (0 - kUNorm, 1 -
    // kUNorm16ToHalf). Ignored (must be kUNorm) for kUNormTexels and kDepth,
    // and with a dest_pack other than kBySource.
    uint32_t encoding : 1;
    // The resolve averages 4 samples of what it treats as 4x MSAA, but the
    // source is a 1x render target (with the same EDRAM pitch) - the 4
    // samples of a resolved pixel are 2x2 pixels of the source (a
    // downscaling resolve). Same conversions as with source_4x_average.
    uint32_t source_1x_as_4x : 1;
    // For kFloat16As7e3 - the resolve reads the 7e3 bits of the source as
    // 2_10_10_10 (with a fast copy), and they are loaded as UNORM by the
    // texture: the integer 7e3 encodings (and the 2-bit alpha) normalized.
    uint32_t source_7e3_bits_as_unorm : 1;
    // For kDepth: the source is kD24FS8 (20e4 from the host float32 in the
    // 0...0.5 range), not kD24S8 (UNORM24 rounded to the nearest even).
    uint32_t depth_source_float24 : 1;
    // For kDepth: the texture is k_24_8_FLOAT (20e4 to float32), not k_24_8
    // (UNORM24 to float32).
    uint32_t depth_dest_float24 : 1;
    // vulkan_direct_rt_to_texture_blit_extended (all zero in the keys of the
    // blits that existed before it, which thus generate the same shaders).
    // The source is a 2x MSAA render target: either the guest sample
    // source_sample (0 - the top one, 1 - the bottom one) is resolved, or,
    // with source_2x_average, the sum of both (the guest sample 0 first, as
    // in the resolve shader; for kUNormTexels, converted through the 8-bit
    // integers like with source_4x_average).
    uint32_t source_2x : 1;
    uint32_t source_2x_average : 1;
    // The source is a 4x MSAA render target, and only the guest sample
    // source_sample is resolved.
    uint32_t source_4x_single : 1;
    uint32_t source_sample : 2;
    DirectResolveBlitDestPack dest_pack : 2;
  };
  DirectResolveBlitShaderKey() : key(0) {
    static_assert_size(*this, sizeof(key));
  }
};

struct DirectResolveBlitConstants {
  // Added to the destination pixel coordinates to get the source ones.
  int32_t source_offset[2];
  // Exponent bias factor, including the sample average factor (not used for
  // kUNormTexels resolved without an average to the same UNORM texels).
  float rgb_scale;
  float alpha_scale;
};

// What the shaders depend on other than the key - constant for the lifetime
// of the render target cache.
struct DirectResolveBlitShaderEnvironment {
  // VulkanRenderTargetCache::depth_float24_round.
  bool depth_float24_round = false;
  // AndroidHaloExperiment::arithmetic_7e3_conversion (which 7e3 conversion
  // functions the dump uses).
  bool arithmetic_7e3_conversion = false;
  // The host samples that the EDRAM dump takes the guest samples 0 and 1 of a
  // 2x MSAA render target from
  // (draw_util::GetD3D10SampleIndexForGuest2xMSAA).
  uint32_t msaa_2x_host_samples[2] = {1, 0};
};

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_VULKAN_VULKAN_DIRECT_RESOLVE_BLIT_KEY_H_
