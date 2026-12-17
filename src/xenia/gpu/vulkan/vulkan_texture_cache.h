/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_VULKAN_VULKAN_TEXTURE_CACHE_H_
#define XENIA_GPU_VULKAN_VULKAN_TEXTURE_CACHE_H_

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "xenia/base/hash.h"
#include "xenia/gpu/texture_cache.h"
#include "xenia/gpu/vulkan/vulkan_shader.h"
#include "xenia/gpu/vulkan/vulkan_shared_memory.h"
#include "xenia/ui/vulkan/vulkan_mem_alloc.h"

namespace xe {
namespace gpu {
namespace vulkan {

class VulkanCommandProcessor;

class VulkanTextureCache final : public TextureCache {
 public:
  // Sampler parameters that can be directly converted to a host sampler or used
  // for checking whether samplers bindings are up to date.
  union SamplerParameters {
    uint32_t value;
    struct {
      xenos::ClampMode clamp_x : 3;         // 3
      xenos::ClampMode clamp_y : 3;         // 6
      xenos::ClampMode clamp_z : 3;         // 9
      xenos::BorderColor border_color : 2;  // 11
      uint32_t mag_linear : 1;              // 12
      uint32_t min_linear : 1;              // 13
      uint32_t mip_linear : 1;              // 14
      xenos::AnisoFilter aniso_filter : 3;  // 17
      uint32_t mip_min_level : 4;           // 21
      uint32_t mip_base_map : 1;            // 22
      // Maximum mip level is in the texture resource itself, but mip_base_map
      // can be used to limit fetching to mip_min_level.
    };

    SamplerParameters() : value(0) { static_assert_size(*this, sizeof(value)); }
    struct Hasher {
      size_t operator()(const SamplerParameters& parameters) const {
        return std::hash<uint32_t>{}(parameters.value);
      }
    };
    bool operator==(const SamplerParameters& parameters) const {
      return value == parameters.value;
    }
    bool operator!=(const SamplerParameters& parameters) const {
      return value != parameters.value;
    }
  };

  // Transient descriptor set layouts must be initialized in the command
  // processor.
  static std::unique_ptr<VulkanTextureCache> Create(
      const RegisterFile& register_file, VulkanSharedMemory& shared_memory,
      uint32_t draw_resolution_scale_x, uint32_t draw_resolution_scale_y,
      VulkanCommandProcessor& command_processor,
      VkPipelineStageFlags guest_shader_pipeline_stages) {
    std::unique_ptr<VulkanTextureCache> texture_cache(new VulkanTextureCache(
        register_file, shared_memory, draw_resolution_scale_x,
        draw_resolution_scale_y, command_processor,
        guest_shader_pipeline_stages));
    if (!texture_cache->Initialize()) {
      return nullptr;
    }
    return std::move(texture_cache);
  }

  ~VulkanTextureCache();

  struct AllocatorMemoryUsage {
    VkDeviceSize block_bytes = 0;
    VkDeviceSize allocation_bytes = 0;
    uint32_t block_count = 0;
    uint32_t allocation_count = 0;
    VkDeviceSize heap_usage_bytes = 0;
    VkDeviceSize heap_budget_bytes = 0;
  };
  AllocatorMemoryUsage GetAllocatorMemoryUsage() const;

  // Diagnostic: the host image of the texture bound to a fetch constant and
  // the synchronization state it is in after being sampled by a draw.
  bool DebugGetBindingImage(uint32_t fetch_constant_index, bool is_signed,
                            VkImage& image, uint32_t& width, uint32_t& height,
                            uint32_t& vk_format,
                            VkPipelineStageFlags& stage_mask,
                            VkAccessFlags& access_mask, VkImageLayout& layout);

  void BeginSubmission(uint64_t new_submission_index) override;

  // Must be called within a frame - creates and untiles textures needed by
  // shaders, and enqueues transitioning them into the sampled usage. This may
  // bind compute pipelines (notifying the command processor about that), and
  // also since it may insert deferred barriers, before flushing the barriers
  // preceding host GPU work.
  void RequestTextures(uint32_t used_texture_mask) override;

  VkImageView GetActiveBindingOrNullImageView(uint32_t fetch_constant_index,
                                              xenos::FetchOpDimension dimension,
                                              bool is_signed);

#if XE_PLATFORM_ANDROID
  void LogActiveTextureBindingForAndroidDraw(
      const char* stage, uint32_t draw_sequence, uint32_t target_base,
      uint32_t target_pitch, uint32_t target_format, uint32_t target_msaa,
      uint32_t target_width, uint64_t vertex_shader_hash,
      uint64_t pixel_shader_hash, uint32_t binding_index,
      uint32_t fetch_constant_index, xenos::FetchOpDimension dimension,
      bool is_signed) const;
#endif

  SamplerParameters GetSamplerParameters(
      const VulkanShader::SamplerBinding& binding) const;

  // Must be called for every used sampler at least once in a single submission,
  // and a submission must be open for this to be callable.
  // Returns:
  // - The sampler, if obtained successfully - and increases its last usage
  //   submission index - and has_overflown_out = false.
  // - VK_NULL_HANDLE and has_overflown_out = true if there's a total sampler
  //   count overflow in a submission that potentially hasn't completed yet.
  // - VK_NULL_HANDLE and has_overflown_out = false in case of a general failure
  //   to create a sampler.
  VkSampler UseSampler(SamplerParameters parameters, bool& has_overflown_out);
  // Returns the submission index to await (may be the current submission in
  // case of an overflow within a single submission - in this case, it must be
  // ended, and a new one must be started) in case of sampler count overflow, so
  // samplers may be freed, and UseSamplers may take their slots.
  uint64_t GetSubmissionToAwaitOnSamplerOverflow(
      uint32_t overflowed_sampler_count) const;

  // Returns the 2D view of the front buffer texture (for fragment shader
  // reading - the barrier will be pushed in the command processor if needed),
  // or VK_NULL_HANDLE in case of failure. May call LoadTextureData.
  VkImageView RequestSwapTexture(uint32_t frontbuffer_ptr,
                                 uint32_t& width_scaled_out,
                                 uint32_t& height_scaled_out,
                                 xenos::TextureFormat& format_out);

  // For vulkan_direct_rt_to_texture_resolve (see VulkanRenderTargetCache): an
  // unscaled resolve that has just written raw 32bpp or 64bpp texels
  // (bit-identical to the texels of source_image) to the shared memory as a
  // tiled 2D texture.
  // How the resolved data reaches the textures.
  enum class DirectResolveTransfer : uint32_t {
    // vkCmdCopyImage - the texture texels are the source texels bit for bit
    // (raw copy load into the source host format).
    kImageCopy,
    // vulkan_direct_rt_to_texture_blit_resolve, a fullscreen draw into the
    // texture used as a color attachment (the conversion is done by the
    // fragment shader of the render target cache). The resolve writes the
    // texels of the UNORM source_format (8 or 10 bits per component, possibly
    // with red and blue swapped), and the texture loads them with a raw copy
    // into the same host format.
    kBlitUNormTexels,
    // Same, but the resolve converts the source to 16-bit UNORM components
    // (k_16_16 or k_16_16_16_16), and the texture holds them either as host
    // UNORM16 (raw copy load) or as float16 (*UNormToFloat load).
    kBlitUNorm16,
    // vulkan_direct_rt_to_texture_blit_depth: the resolve copies the 24-bit
    // depth (kD24S8 UNORM24 or kD24FS8 20e4, the stencil in the low 8 bits) to
    // a k_24_8 or k_24_8_FLOAT texture, which holds it converted to float32
    // in VK_FORMAT_R32_SFLOAT by the DepthUnorm / DepthFloat load shader (the
    // fragment shader writes that float32).
    kBlitDepth,
    // vulkan_direct_rt_to_texture_blit_extended: the resolve converts the
    // source to float16 components (k_16_16_16_16_FLOAT, packed with
    // pack_half_2x16), and the texture holds them in
    // VK_FORMAT_R16G16B16A16_SFLOAT loaded with a raw copy (the fragment
    // shader writes the values already rounded to float16 the same way).
    kBlitFloat16,
  };
  struct DirectResolveDest {
    // Page-aligned guest address of the destination origin (with no offset of
    // the resolved area from it).
    uint32_t base_address;
    // Tiled row pitch of the destination in texels (a multiple of 32).
    uint32_t pitch_texels;
    // Size of the area written from the origin.
    uint32_t width;
    uint32_t height;
    xenos::TextureFormat format;
    // Endianness the texels were written to the memory with - the texture
    // must load them with the same swap for the result to be the source bits.
    xenos::Endian endianness;
    // Host format of source_image. Its texels must hold exactly the guest
    // bits; it must be the host format of the texture, loaded with a raw copy
    // (32bpb or 64bpb). For DirectResolveTransfer::kBlitUNormTexels, the UNORM
    // format of the texels written by the resolve (may differ from the host
    // format of the source if the resolve reinterprets its bits). Not used for
    // DirectResolveTransfer::kBlitUNorm16, kBlitDepth and kBlitFloat16.
    VkFormat source_format;
    DirectResolveTransfer transfer;
  };
  // What the fragment shader of a direct resolve blit must output for the
  // texture to contain exactly what loading the resolved memory would give.
  enum class DirectResolveBlitEncoding : uint32_t {
    // UNORM attachment holding the guest bits - the normalized value (for
    // 16-bit, of the integer the resolve would write, n / 65535).
    kUNorm,
    // Float16 attachment loaded through R[G[BA]]16UNormToFloat - n / 65535
    // rounded to float16 the way the load shader rounds it (packHalf2x16).
    kUNorm16ToHalf,
  };
  struct DirectResolveBlitTarget {
    // Host format of the texture (and of the attachment).
    VkFormat format;
    DirectResolveBlitEncoding encoding;
    // Compatible with the framebuffer, with DONT_CARE loading and the final
    // layout for sampling.
    VkRenderPass render_pass;
    VkFramebuffer framebuffer;
    uint32_t width;
    uint32_t height;
    // The rows of the texture written by the resolve - all of them (0 and the
    // height) normally. With partial coverage
    // (vulkan_direct_rt_to_texture_blit_extended), only these rows must be
    // drawn (the render area and the scissor), the source rows for them
    // starting from the source origin (the row row_first of the texture is
    // the first row of the resolved area), and the render pass loads and
    // preserves the rest of the texture.
    uint32_t row_first;
    uint32_t row_count;
    uint32_t col_count;
    // Whether render_pass is the variant loading and preserving the texture
    // (not compatible with the normal one - pipelines must be created for it
    // separately).
    bool preserve;
  };
  // Why the textures at the destination base page were not updated (for the
  // miss diagnostics), the first candidate's reason.
  enum class DirectResolveTextureReject : uint32_t {
    kNone,
    kNoCandidate,
    kKey,         // Dimension, tiling, mips, signedness, 3D tiling.
    kFormat,      // Different guest format or endianness.
    kSize,        // Not fully covered by the resolved area.
    kLayout,      // Packed mip tail or a different row pitch.
    kHostFormat,  // Not a raw load into a host format of the same size.
    kAndroid,     // Android Halo load override.
    // Partially covered, but not up to date before the resolve (the rows not
    // written by the resolve can't be preserved).
    kNotUpToDate,
  };
  // vulkan_direct_rt_to_texture_blit_extended, partial coverage: a resolve may
  // write only a part of the rows of a texture (a tile of a frame rendered
  // with predicated tiling - the destination of the resolve of each tile is
  // the address of the first row of the tile in the same texture, a whole
  // number of 32-row macro tile rows from its base). Such a texture can be
  // updated by a blit of only those rows if the rest of it is up to date,
  // which is only known before the resolve invalidates the textures in its
  // range. Must be called for the resolve right before MarkRangeAsResolved if
  // DirectResolveBlit may be called for it after (the validity is consumed by
  // DirectResolveBlit, or by the next call of this function).
  void CaptureDirectResolvePartialValidity(const DirectResolveDest& dest,
                                           uint32_t source_width_max,
                                           uint32_t source_height_max);
  // Gathers (CPU only) the textures that DirectResolveFromImage would update.
  uint32_t CountDirectResolveTextures(
      const DirectResolveDest& dest, uint32_t source_width_max,
      uint32_t source_height_max,
      DirectResolveTextureReject* reject_out = nullptr);
  // vulkan_direct_rt_to_texture_resolve_skip_shared_memory skip invariants
  // checked by the texture cache, CPU only.
  enum class DirectResolveSkipCheck : uint32_t {
    kAllowed,
    // Allowed by vulkan_direct_rt_to_texture_resolve_skip_allow_overlap even
    // though textures other than the directly updated ones overlap the range.
    kAllowedWithOverlap,
    kNoTexture,
    kBlockedPage,
    kOverlap,
    kRingFull,
  };
  DirectResolveSkipCheck CheckDirectResolveSkip(const DirectResolveDest& dest,
                                                uint32_t extent_start,
                                                uint32_t extent_length,
                                                uint32_t source_width_max,
                                                uint32_t source_height_max);
  // Remembers that the shared memory of [start, start + length) was not
  // written by the resolve to dest (to the textures directly instead) - a
  // later texture load from that range counts as a stale load of the base
  // page and the format of dest, and
  // vulkan_direct_rt_to_texture_resolve_skip_stale_limit of them block
  // resolves to that page in that format from skipping.
  void RecordSkippedResolveMemoryWrite(uint32_t start, uint32_t length,
                                       const DirectResolveDest& dest);
  // A resolve has written the shared memory of the range normally - skipped
  // ranges fully within it are up to date again.
  void NoteResolveMemoryWritten(uint32_t start, uint32_t length);
  // Cumulative count of texture loads that hit a skipped range.
  uint64_t direct_resolve_skip_stale_loads() const {
    return direct_resolve_skip_stale_loads_;
  }
  // Must be called right after the resolve's shared memory write has been
  // recorded and the destination range has been marked as resolved (which
  // invalidates the textures there). Copies the source region starting at
  // (source_x, source_y) into every existing texture that would load exactly
  // those texels from the destination (2D, tiled, unscaled, a single level,
  // same base, pitch, format and endianness, fully covered by the written
  // area, no host-side load overrides), and makes them up to date without
  // loading from the shared memory. source_width_max / source_height_max
  // limit the region to the source image. prepare_source is invoked before the
  // copy if there's anything to copy, and must transition the source to
  // VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL for transfer reading (the barrier may
  // be pending). Returns the number of textures updated. copy_failed_out is
  // set if there were textures to update, but the copy couldn't be done (they
  // stay outdated and will be loaded from the shared memory as usual).
  uint32_t DirectResolveFromImage(const DirectResolveDest& dest,
                                  VkImage source_image, int32_t source_x,
                                  int32_t source_y, uint32_t source_width_max,
                                  uint32_t source_height_max,
                                  const std::function<void()>& prepare_source,
                                  bool& copy_failed_out);
  // The DirectResolveTransfer::kBlit* counterpart of DirectResolveFromImage
  // (same requirements for when it's called, same textures except for the host
  // format conditions, which are those of dest.transfer). For every texture,
  // draw is called with the render pass and the framebuffer to draw the
  // converted source region to (the whole texture must be written, in one
  // render pass begun and ended by draw, with all pending barriers submitted
  // before it), and if it returns true, the texture is made up to date and
  // transitioned to the sampled usage (by the render pass). Returns the number
  // of textures updated. blit_failed_out is set if any texture couldn't be
  // updated (it stays outdated and will be loaded from the shared memory).
  uint32_t DirectResolveBlit(
      const DirectResolveDest& dest, uint32_t source_width_max,
      uint32_t source_height_max,
      const std::function<bool(const DirectResolveBlitTarget&)>& draw,
      bool& blit_failed_out);

  // Scaled resolve buffer management (for use by VulkanRenderTargetCache)
  // Simple non-overlapping buffer (fallback when sparse binding unavailable)
  struct ScaledResolveBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    uint64_t size = 0;
    uint64_t range_start_scaled = 0;
    uint64_t range_length_scaled = 0;
  };

  // Sparse buffer wrapper for overlapping 2GB windows
  class ScaledResolveSparseBuffer {
   public:
    explicit ScaledResolveSparseBuffer(VkBuffer buffer) : buffer_(buffer) {}

    VkBuffer buffer() const { return buffer_; }

   private:
    VkBuffer buffer_ = VK_NULL_HANDLE;
  };

  // Constants for sparse scaled resolve
  static constexpr uint32_t kScaledResolveHeapSizeLog2 = 24;  // 16MB heaps
  static constexpr uint32_t kScaledResolveHeapSize =
      uint32_t(1) << kScaledResolveHeapSizeLog2;
  static constexpr uint64_t kScaledResolveSparseBufferSize =
      uint64_t(2) << 30;  // 2GB per buffer

  // Public scaled resolve buffer methods for use by VulkanRenderTargetCache
  bool EnsureScaledResolveMemoryCommittedPublic(
      uint32_t start_unscaled, uint32_t length_unscaled,
      uint32_t length_scaled_alignment_log2 = 0) {
    return EnsureScaledResolveMemoryCommitted(start_unscaled, length_unscaled,
                                              length_scaled_alignment_log2);
  }

  bool MakeScaledResolveRangeCurrent(uint32_t start_unscaled,
                                     uint32_t length_unscaled,
                                     uint32_t length_scaled_alignment_log2 = 0);

  VkBuffer GetCurrentScaledResolveBuffer() const;

  // Returns the base scaled address that the current buffer starts at.
  // For sparse buffers: buffer N starts at N GB (N << 30)
  // For simple buffers: returns the buffer's range_start_scaled
  uint64_t GetCurrentScaledResolveBufferBaseOffset() const {
    if (sparse_scaled_resolve_supported_) {
      return uint64_t(scaled_resolve_current_buffer_index_) << 30;
    }
    if (scaled_resolve_current_buffer_index_ < scaled_resolve_buffers_.size()) {
      return scaled_resolve_buffers_[scaled_resolve_current_buffer_index_]
          .range_start_scaled;
    }
    return 0;
  }

  size_t GetScaledResolveCurrentBufferIndex() const {
    return scaled_resolve_current_buffer_index_;
  }

  const ScaledResolveBuffer* GetScaledResolveBufferInfo(size_t index) const {
    if (index < scaled_resolve_buffers_.size()) {
      return &scaled_resolve_buffers_[index];
    }
    return nullptr;
  }

  // Get the current scaled resolve range (set by MakeScaledResolveRangeCurrent)
  uint64_t GetCurrentScaledResolveRangeStartScaled() const {
    return scaled_resolve_current_range_start_scaled_;
  }
  uint64_t GetCurrentScaledResolveRangeLengthScaled() const {
    return scaled_resolve_current_range_length_scaled_;
  }

 protected:
  bool IsScaledResolveSupportedForFormat(TextureKey key) const override;
  bool IsSignedVersionSeparateForFormat(TextureKey key) const override;
  uint32_t GetHostFormatSwizzle(TextureKey key) const override;

  uint32_t GetMaxHostTextureWidthHeight(
      xenos::DataDimension dimension) const override;
  uint32_t GetMaxHostTextureDepthOrArraySize(
      xenos::DataDimension dimension) const override;

  std::unique_ptr<Texture> CreateTexture(TextureKey key) override;

  bool LoadTextureDataFromResidentMemoryImpl(Texture& texture, bool load_base,
                                             bool load_mips) override;

  bool EnsureScaledResolveMemoryCommitted(
      uint32_t start_unscaled, uint32_t length_unscaled,
      uint32_t length_scaled_alignment_log2 = 0) override;

  void UpdateTextureBindingsImpl(uint32_t fetch_constant_mask) override;

 private:
  enum LoadDescriptorSetIndex {
    kLoadDescriptorSetIndexDestination,
    kLoadDescriptorSetIndexSource,
    kLoadDescriptorSetCount,
  };

  struct HostFormat {
    LoadShaderIndex load_shader;
    // Do NOT add integer formats to this - they are not filterable, can only be
    // read with ImageFetch, not ImageSample! If any game is seen using
    // num_format 1 for fixed-point formats (for floating-point, it's normally
    // set to 1 though), add a constant buffer containing multipliers for the
    // textures and multiplication to the tfetch implementation.
    VkFormat format;
    // Whether the format is block-compressed on the host (the host block size
    // matches the guest format block size in this case), and isn't decompressed
    // on load.
    bool block_compressed;

    // Set up dynamically based on what's supported by the device.
    bool linear_filterable;
  };

  struct HostFormatPair {
    HostFormat format_unsigned;
    HostFormat format_signed;
    // Mapping of Xenos swizzle components to Vulkan format components.
    uint32_t swizzle;
    // Whether the unsigned and the signed formats are compatible for one image
    // and the same image data (on a portability subset device, this should also
    // take imageViewFormatReinterpretation into account).
    bool unsigned_signed_compatible;
  };

  class VulkanTexture final : public Texture {
   public:
    enum class Usage {
      kUndefined,
      kTransferDestination,
      kGuestShaderSampled,
      kSwapSampled,
    };

    // Takes ownership of the image and its memory.
    // track_usage: if false, texture won't participate in LRU cache eviction.
    explicit VulkanTexture(VulkanTextureCache& texture_cache,
                           const TextureKey& key, VkImage image,
                           VmaAllocation allocation, bool track_usage = true);
    ~VulkanTexture();

    VkImage image() const { return image_; }

    // Doesn't transition (the caller must insert the barrier).
    Usage SetUsage(Usage new_usage) {
      Usage old_usage = usage_;
      usage_ = new_usage;
      return old_usage;
    }

    VkImageView GetView(bool is_signed, uint32_t host_swizzle,
                        bool is_array = true);

    // For 3D textures sampled as 2D - creates a 2D copy of slice 0.
    VkImageView GetOrCreate3DAs2DImageView(bool is_signed,
                                           uint32_t host_swizzle);

   private:
    union ViewKey {
      uint32_t key;
      struct {
        uint32_t is_signed_separate_view : 1;
        uint32_t host_swizzle : 12;
        uint32_t is_array : 1;
      };

      ViewKey() : key(0) { static_assert_size(*this, sizeof(key)); }

      struct Hasher {
        size_t operator()(const ViewKey& key) const {
          return std::hash<decltype(key.key)>{}(key.key);
        }
      };
      bool operator==(const ViewKey& other_key) const {
        return key == other_key.key;
      }
      bool operator!=(const ViewKey& other_key) const {
        return !(*this == other_key);
      }
    };

    static constexpr VkComponentSwizzle GetComponentSwizzle(
        uint32_t texture_swizzle, uint32_t component_index) {
      xenos::XE_GPU_TEXTURE_SWIZZLE texture_component_swizzle =
          xenos::XE_GPU_TEXTURE_SWIZZLE(
              (texture_swizzle >> (3 * component_index)) & 0b111);
      if (texture_component_swizzle ==
          xenos::XE_GPU_TEXTURE_SWIZZLE(component_index)) {
        // The portability subset requires all swizzles to be IDENTITY, return
        // IDENTITY specifically, not R, G, B, A.
        return VK_COMPONENT_SWIZZLE_IDENTITY;
      }
      switch (texture_component_swizzle) {
        case xenos::XE_GPU_TEXTURE_SWIZZLE_R:
          return VK_COMPONENT_SWIZZLE_R;
        case xenos::XE_GPU_TEXTURE_SWIZZLE_G:
          return VK_COMPONENT_SWIZZLE_G;
        case xenos::XE_GPU_TEXTURE_SWIZZLE_B:
          return VK_COMPONENT_SWIZZLE_B;
        case xenos::XE_GPU_TEXTURE_SWIZZLE_A:
          return VK_COMPONENT_SWIZZLE_A;
        case xenos::XE_GPU_TEXTURE_SWIZZLE_0:
          return VK_COMPONENT_SWIZZLE_ZERO;
        case xenos::XE_GPU_TEXTURE_SWIZZLE_1:
          return VK_COMPONENT_SWIZZLE_ONE;
        default:
          // An invalid value.
          return VK_COMPONENT_SWIZZLE_IDENTITY;
      }
    }

    friend class VulkanTextureCache;

    VkImage image_;
    VmaAllocation allocation_;

    Usage usage_ = Usage::kUndefined;

    // Whether the texture is in direct_resolve_textures_ of the cache.
    bool direct_resolve_indexed_ = false;

    // vulkan_direct_rt_to_texture_blit_resolve: whether the image has been
    // created with the color attachment usage (in the unsigned host format of
    // the key), and the lazily created single-level 2D attachment view and
    // framebuffer.
    bool supports_direct_blit_attachment_ = false;
    // direct_resolve_partial_serial_ of the cache when the texture was last
    // found up to date by CaptureDirectResolvePartialValidity.
    uint64_t direct_resolve_partial_valid_serial_ = 0;
    VkImageView direct_blit_view_ = VK_NULL_HANDLE;
    VkFramebuffer direct_blit_framebuffer_ = VK_NULL_HANDLE;
    // For the render pass preserving the rows not written (partial coverage)
    // - it's not compatible with the normal one (different dependencies).
    VkFramebuffer direct_blit_preserve_framebuffer_ = VK_NULL_HANDLE;

    std::unordered_map<ViewKey, VkImageView, ViewKey::Hasher> views_;

    // For 3D textures sampled as 2D - cached 2D texture loaded from slice 0.
    // Uses a modified key (depth=1) with 3D tiling to read from guest memory.
    std::unique_ptr<VulkanTexture> texture_3d_as_2d_;
    VkImageView image_view_3d_as_2d_unsigned_ = VK_NULL_HANDLE;
    VkImageView image_view_3d_as_2d_signed_ = VK_NULL_HANDLE;
  };

  struct VulkanTextureBinding {
    VkImageView image_view_unsigned;
    VkImageView image_view_signed;

    VulkanTextureBinding() { Reset(); }

    void Reset() {
      image_view_unsigned = VK_NULL_HANDLE;
      image_view_signed = VK_NULL_HANDLE;
    }
  };

  struct Sampler {
    VkSampler sampler;
    uint64_t last_usage_submission;
    std::pair<const SamplerParameters, Sampler>* used_previous;
    std::pair<const SamplerParameters, Sampler>* used_next;
  };

  static constexpr bool AreDimensionsCompatible(
      xenos::FetchOpDimension binding_dimension,
      xenos::DataDimension resource_dimension) {
    switch (binding_dimension) {
      case xenos::FetchOpDimension::k1D:
      case xenos::FetchOpDimension::k2D:
        return resource_dimension == xenos::DataDimension::k1D ||
               resource_dimension == xenos::DataDimension::k2DOrStacked ||
               resource_dimension == xenos::DataDimension::k3D;
      case xenos::FetchOpDimension::k3DOrStacked:
        return resource_dimension == xenos::DataDimension::k3D;
      case xenos::FetchOpDimension::kCube:
        return resource_dimension == xenos::DataDimension::kCube;
      default:
        return false;
    }
  }

  explicit VulkanTextureCache(
      const RegisterFile& register_file, VulkanSharedMemory& shared_memory,
      uint32_t draw_resolution_scale_x, uint32_t draw_resolution_scale_y,
      VulkanCommandProcessor& command_processor,
      VkPipelineStageFlags guest_shader_pipeline_stages);

  bool Initialize();

  const HostFormatPair& GetHostFormatPair(TextureKey key) const;
  bool ApplyAndroidDirectFrontbufferFill(uint32_t request_index,
                                         const TextureKey& key,
                                         const VulkanTexture& texture);
  bool DumpAndroidCpuSwapTexture(uint32_t request_index, const TextureKey& key,
                                 const VulkanTexture& texture,
                                 uint32_t fetch_swizzle);

  void GetTextureUsageMasks(VulkanTexture::Usage usage,
                            VkPipelineStageFlags& stage_mask,
                            VkAccessFlags& access_mask, VkImageLayout& layout);

  xenos::ClampMode NormalizeClampMode(xenos::ClampMode clamp_mode) const;

  // Sparse scaled resolve helper functions
  bool InitializeSparseScaledResolve();
  void ShutdownSparseScaledResolve();
  size_t GetScaledResolveSparseBufferCount() const;
  std::array<size_t, 2> GetPossibleScaledResolveBufferIndices(
      uint64_t address_scaled) const;
  bool EnsureScaledResolveMemoryCommittedSparse(
      uint32_t start_unscaled, uint32_t length_unscaled,
      uint32_t length_scaled_alignment_log2);
  bool MakeScaledResolveRangeCurrentSparse(
      uint32_t start_unscaled, uint32_t length_unscaled,
      uint32_t length_scaled_alignment_log2);
  void BindHeapToOverlappingBuffers(uint32_t heap_index, VkDeviceMemory heap);

  VulkanCommandProcessor& command_processor_;
  VkPipelineStageFlags guest_shader_pipeline_stages_;

  // Using the Vulkan Memory Allocator because texture count in games is
  // naturally pretty much unbounded, while Vulkan implementations, especially
  // on Windows versions before 10, may have an allocation count limit as low as
  // 4096.
  VmaAllocator vma_allocator_ = VK_NULL_HANDLE;

  static const HostFormatPair kBestHostFormats[64];
  static const HostFormatPair kHostFormatGBGRUnaligned;
  static const HostFormatPair kHostFormatBGRGUnaligned;
  HostFormatPair host_formats_[64];

  VkPipelineLayout load_pipeline_layout_ = VK_NULL_HANDLE;
  std::array<VkPipeline, kLoadShaderCount> load_pipelines_{};
  std::array<VkPipeline, kLoadShaderCount> load_pipelines_scaled_{};

  // If both images can be placed in the same allocation, it's one allocation,
  // otherwise it's two separate.
  std::array<VkDeviceMemory, 2> null_images_memory_{};
  VkImage null_image_2d_array_cube_ = VK_NULL_HANDLE;
  VkImage null_image_3d_ = VK_NULL_HANDLE;
  VkImageView null_image_view_2d_array_ = VK_NULL_HANDLE;
  VkImageView null_image_view_cube_ = VK_NULL_HANDLE;
  VkImageView null_image_view_3d_ = VK_NULL_HANDLE;
  bool null_images_cleared_ = false;

  std::array<VulkanTextureBinding, xenos::kTextureFetchConstantCount>
      vulkan_texture_bindings_;

  // Textures (created by CreateTexture, participating in caching) by the base
  // page, for DirectResolveFromImage (the textures map itself is private to
  // the common texture cache). Ordered for overlap queries (with the largest
  // base level span seen, in pages, to bound the lookback).
  std::multimap<uint32_t, VulkanTexture*> direct_resolve_textures_;
  uint32_t direct_resolve_max_base_span_pages_ = 0;
  // Textures with mips stored separately from the base, by the mip page.
  std::multimap<uint32_t, VulkanTexture*> direct_resolve_mip_textures_;
  uint32_t direct_resolve_max_mips_span_pages_ = 0;
  // Whether any texture overlaps [start, end) other than the excluded ones.
  bool IsAnyOtherTextureInRange(uint32_t start, uint32_t end,
                                VulkanTexture* const* excluded,
                                uint32_t excluded_count) const;
  // Gathers the textures DirectResolveFromImage updates.
  static constexpr uint32_t kMaxDirectResolveTextures = 8;
  // The rows of a gathered texture written by the resolve (0 and the height
  // of the texture unless it's covered partially).
  struct DirectResolveTextureRows {
    uint32_t first;
    uint32_t count;
    uint32_t col_count;
  };
  // If rows_out is null, only the textures covered completely are gathered
  // (as with partial coverage disabled).
  uint32_t GatherDirectResolveTextures(
      const DirectResolveDest& dest, uint32_t source_width_max,
      uint32_t source_height_max,
      std::array<VulkanTexture*, kMaxDirectResolveTextures>& textures_out,
      DirectResolveTextureReject* reject_out,
      std::array<DirectResolveTextureRows, kMaxDirectResolveTextures>*
          rows_out = nullptr);
  // Incremented by CaptureDirectResolvePartialValidity and when its result is
  // consumed by DirectResolveBlit, so the validity of a texture
  // (VulkanTexture::direct_resolve_partial_valid_serial_) never outlives the
  // resolve it was captured for.
  uint64_t direct_resolve_partial_serial_ = 1;
  // vulkan_direct_rt_to_texture_blit_resolve: whether the texture can be a
  // target of a direct resolve blit for dest.transfer (the host format and
  // the load conversion only - the key conditions are checked by
  // GatherDirectResolveTextures), and what must be written to it.
  bool GetDirectResolveBlitEncoding(
      const VulkanTexture& texture, const DirectResolveDest& dest,
      DirectResolveBlitEncoding& encoding_out) const;
  // Whether the host formats of the textures that may be direct resolve blit
  // targets (and their signed counterparts, for the mutable format images)
  // can be color attachments on the device, by VkFormat (checked once in
  // Initialize, false for all other formats).
  std::unordered_map<uint32_t, bool> direct_blit_color_attachment_formats_;
  bool IsDirectBlitColorAttachmentFormat(VkFormat format) const {
    auto it = direct_blit_color_attachment_formats_.find(uint32_t(format));
    return it != direct_blit_color_attachment_formats_.end() && it->second;
  }
  // Whether VkImageViewUsageCreateInfo (Vulkan 1.1) can be used to create a
  // sampled-only view in a format that can't be a color attachment.
  bool direct_blit_view_usage_supported_ = false;
  // Render passes for direct resolve blits by the attachment format
  // (VK_NULL_HANDLE if failed to create).
  std::unordered_map<uint32_t, VkRenderPass> direct_blit_render_passes_;
  // The same for the blits covering a texture partially - loading the
  // attachment from, and leaving it in, the layout for sampling.
  std::unordered_map<uint32_t, VkRenderPass>
      direct_blit_preserve_render_passes_;
  VkRenderPass GetDirectResolveBlitRenderPass(VkFormat format,
                                              bool preserve = false);
  // Checks a texture load against the skipped resolve ranges.
  void CheckLoadAgainstSkippedResolves(const VulkanTexture& texture,
                                       bool load_base, bool load_mips);

  // Shared memory ranges whose resolve was done only directly to textures.
  // block_key identifies the resolve that skipped the write - its destination
  // base page and guest texture format (GetDirectResolveSkipBlockKey), so a
  // format that keeps causing stale loads doesn't stop the resolves of the
  // other formats reusing the same scratch address from skipping.
  struct SkippedResolveRange {
    uint32_t start;
    uint32_t end;
    uint32_t block_key;
  };
  static uint32_t GetDirectResolveSkipBlockKey(const DirectResolveDest& dest) {
    return (((dest.base_address >> 12) & 0x1FFFF) << 8) |
           (uint32_t(dest.format) & 0xFF);
  }
  static constexpr size_t kMaxSkippedResolveRanges = 64;
  std::vector<SkippedResolveRange> direct_resolve_skipped_ranges_;
  // Removes [start, end) from the skipped ranges (splitting a range containing
  // it in the middle if the second part can still be tracked, otherwise
  // conservatively keeping that range whole).
  void SubtractFromSkippedResolveRanges(uint32_t start, uint32_t end);
  // Resolve destinations (GetDirectResolveSkipBlockKey) that may not be
  // skipped anymore (texture loads have read their stale memory
  // vulkan_direct_rt_to_texture_resolve_skip_stale_limit times - one stale
  // load is expected when a texture is created after the first skipped
  // resolve to its address with a cold cache, later resolves update it
  // directly).
  std::unordered_set<uint32_t> direct_resolve_skip_blocked_keys_;
  // Stale loads so far by GetDirectResolveSkipBlockKey.
  std::unordered_map<uint32_t, uint32_t> direct_resolve_skip_stale_counts_;
  uint64_t direct_resolve_skip_stale_loads_ = 0;

  uint32_t sampler_max_count_;

  xenos::AnisoFilter max_anisotropy_;

  std::unordered_map<SamplerParameters, Sampler, SamplerParameters::Hasher>
      samplers_;
  std::pair<const SamplerParameters, Sampler>* sampler_used_first_ = nullptr;
  std::pair<const SamplerParameters, Sampler>* sampler_used_last_ = nullptr;

  // Scaled resolve buffer storage (simple non-overlapping, fallback path)
  std::vector<ScaledResolveBuffer> scaled_resolve_buffers_;
  // Current scaled resolve range tracking
  uint64_t scaled_resolve_current_range_start_scaled_ = 0;
  uint64_t scaled_resolve_current_range_length_scaled_ = 0;
  size_t scaled_resolve_current_buffer_index_ = SIZE_MAX;

  // Sparse scaled resolve (overlapping 2GB windows)
  bool sparse_scaled_resolve_supported_ = false;
  // 2GB overlapping sparse buffers - buffer N covers [N GB ... (N+2) GB)
  // For 3x3 scale (4.5GB), need 4 buffers: 0:[0-2GB), 1:[1-3GB), 2:[2-4GB),
  // 3:[3-4.5GB)
  static constexpr size_t kMaxScaledResolveSparseBuffers =
      (uint64_t(SharedMemory::kBufferSize) * kMaxDrawResolutionScaleAlongAxis *
           kMaxDrawResolutionScaleAlongAxis -
       1) >>
      30;
  std::array<std::unique_ptr<ScaledResolveSparseBuffer>,
             kMaxScaledResolveSparseBuffers>
      scaled_resolve_sparse_buffers_;
  // 16MB heaps that can be mapped to multiple buffer regions
  std::vector<VkDeviceMemory> scaled_resolve_heaps_;
  uint32_t scaled_resolve_heap_count_ = 0;
  // Memory type for sparse allocations
  uint32_t scaled_resolve_memory_type_ = UINT32_MAX;
};

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_VULKAN_VULKAN_TEXTURE_CACHE_H_
