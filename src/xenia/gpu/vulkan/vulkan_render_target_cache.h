/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_VULKAN_VULKAN_RENDER_TARGET_CACHE_H_
#define XENIA_GPU_VULKAN_VULKAN_RENDER_TARGET_CACHE_H_

#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <unordered_map>

#include "xenia/base/hash.h"
#include "xenia/base/xxhash.h"
#include "xenia/gpu/render_target_cache.h"
#include "xenia/gpu/vulkan/android_halo_experiment.h"
#include "xenia/gpu/vulkan/vulkan_direct_resolve_blit_key.h"
#include "xenia/gpu/vulkan/vulkan_shared_memory.h"
#include "xenia/gpu/vulkan/vulkan_texture_cache.h"
#include "xenia/gpu/xenos.h"
#include "xenia/ui/vulkan/single_layout_descriptor_set_pool.h"
#include "xenia/ui/vulkan/vulkan_upload_buffer_pool.h"

namespace xe {
namespace gpu {
namespace vulkan {

class VulkanCommandProcessor;

class VulkanRenderTargetCache final : public RenderTargetCache {
 public:
  union RenderPassKey {
    struct {
      // If emulating 2x as 4x, this is still 2x for simplicity of using this
      // field to make guest-related decisions. Render pass objects are not very
      // expensive, and their dependencies can't be shared between 2x-as-4x and
      // true 4x MSAA passes (framebuffers because render target cache render
      // targets are different for 2x and 4x guest MSAA, pipelines because the
      // sample mask will have 2 samples excluded for 2x-as-4x).
      // This has effect only on the attachments, but even in cases when there
      // are no attachments, it can be used to pass the sample count between
      // subsystems, for instance, to specify the desired number of samples to
      // use when there are no attachments in pipelines.
      // Also, without attachments, using separate render passes for different
      // sample counts ensures that if the variableMultisampleRate feature is
      // not supported, no draws with different rasterization sample counts end
      // up in one render pass.
      xenos::MsaaSamples msaa_samples : xenos::kMsaaSamplesBits;  // 2
      // << 0 is depth, << 1...4 is color.
      uint32_t depth_and_color_used : 1 + xenos::kMaxColorRenderTargets;  // 7
      // 0 for unused attachments.
      // If VK_FORMAT_D24_UNORM_S8_UINT is not supported, this must be kD24FS8
      // even for kD24S8.
      xenos::DepthRenderTargetFormat depth_format
          : xenos::kDepthRenderTargetFormatBits;  // 8
      xenos::ColorRenderTargetFormat color_0_view_format
          : xenos::kColorRenderTargetFormatBits;  // 12
      xenos::ColorRenderTargetFormat color_1_view_format
          : xenos::kColorRenderTargetFormatBits;  // 16
      xenos::ColorRenderTargetFormat color_2_view_format
          : xenos::kColorRenderTargetFormatBits;  // 20
      xenos::ColorRenderTargetFormat color_3_view_format
          : xenos::kColorRenderTargetFormatBits;    // 24
      uint32_t color_rts_use_transfer_formats : 1;  // 25
    };
    uint32_t key = 0;
    struct Hasher {
      size_t operator()(const RenderPassKey& key) const {
        return std::hash<uint32_t>{}(key.key);
      }
    };
    bool operator==(const RenderPassKey& other_key) const {
      return key == other_key.key;
    }
    bool operator!=(const RenderPassKey& other_key) const {
      return !(*this == other_key);
    }
    bool operator<(const RenderPassKey& other_key) const {
      return key < other_key.key;
    }
  };
  static_assert_size(RenderPassKey, sizeof(uint32_t));

  struct Framebuffer {
    VkFramebuffer framebuffer = VK_NULL_HANDLE;
    VkExtent2D host_extent{};
    VkImage depth_image = VK_NULL_HANDLE;
    Framebuffer() = default;
    Framebuffer(VkFramebuffer framebuffer, const VkExtent2D& host_extent,
                VkImage depth_image = VK_NULL_HANDLE)
        : framebuffer(framebuffer),
          host_extent(host_extent),
          depth_image(depth_image) {}
  };

  VulkanRenderTargetCache(const RegisterFile& register_file,
                          const Memory& memory, TraceWriter& trace_writer,
                          uint32_t draw_resolution_scale_x,
                          uint32_t draw_resolution_scale_y,
                          VulkanCommandProcessor& command_processor);
  ~VulkanRenderTargetCache();

  // Transient descriptor set layouts must be initialized in the command
  // processor.
  bool Initialize(uint32_t shared_memory_binding_count);
  void Shutdown(bool from_destructor = false);
  void ClearCache() override;
  void ClearCache(const char* reason);
  VkDeviceSize render_target_memory_usage_bytes() const {
    return render_target_memory_usage_bytes_;
  }
  size_t transfer_upload_memory_usage() const {
    return transfer_vertex_buffer_pool_
               ? transfer_vertex_buffer_pool_->GetMemoryUsage()
               : 0;
  }

  void CompletedSubmissionUpdated();
  void EndSubmission();

  Path GetPath() const override { return path_; }

  VkBuffer edram_buffer() const { return edram_buffer_; }

  // Records a bit-exact 10 MiB EDRAM transfer for the diagnostic save-state
  // path. The command processor owns the staging buffers and submission.
  bool SaveStateSubmitEdramDownload(VkBuffer destination);
  // Diagnostic: host image of the render target bound to color output 0 by
  // the last Update, with its current synchronization state.
  bool DebugGetColor0Image(VkImage& image, uint32_t& width, uint32_t& height,
                           uint32_t& vk_format, VkPipelineStageFlags& stage_mask,
                           VkAccessFlags& access_mask,
                           VkImageLayout& layout) const;
  void SaveStateSubmitEdramUpload(VkBuffer source);

  // Performs the resolve to a shared memory area according to the current
  // register values, and also clears the render targets if needed. Must be in a
  // frame for calling.
  bool Resolve(const Memory& memory, VulkanSharedMemory& shared_memory,
               VulkanTextureCache& texture_cache, uint32_t& written_address_out,
               uint32_t& written_length_out);

  // Cumulative vulkan_skip_zero_stencil_transfers statistics (for per-swap
  // logging, differences between snapshots are used).
  struct ZeroStencilTransferCounts {
    // Depth to depth transfers whose stencil bit draws were replaced by only
    // the stencil clear, as the source stencil was known to be 0.
    uint64_t skipped = 0;
    // Transfer rectangles in them (each costing 8 draws per sample pipeline).
    uint64_t skipped_rectangles = 0;
    // Transfers still drawn bit by bit (source stencil not known to be 0).
    uint64_t drawn_depth_source = 0;
    uint64_t drawn_color_source = 0;
  };
  static ZeroStencilTransferCounts& zero_stencil_transfer_counts();

  // Cumulative vulkan_direct_rt_to_texture_resolve statistics (for per-swap
  // logging, differences between snapshots are used).
  struct DirectResolveCounts {
    // Resolves that updated at least one texture directly from the render
    // target (the texture won't be reloaded from memory).
    uint64_t hit = 0;
    // Textures updated directly.
    uint64_t textures = 0;
    // The part of hit / textures done with a
    // vulkan_direct_rt_to_texture_blit_resolve draw (a conversion in a
    // fragment shader) rather than with an image copy.
    uint64_t blit_hit = 0;
    uint64_t blit_textures = 0;
    // Resolves not eligible, by the first failed precondition.
    uint64_t miss_shader = 0;        // Not a 32bpp 1x/2x fast copy.
    uint64_t miss_android = 0;       // Android Halo compatibility override.
    uint64_t miss_resolve = 0;       // Dest offset, exp bias, sample, etc.
    uint64_t miss_owner = 0;         // Not a single exactly matching 1x owner.
    uint64_t miss_format = 0;        // Not a bit-identical format.
    uint64_t miss_no_texture = 0;    // No existing texture matching exactly.
    uint64_t miss_copy_failed = 0;   // Scratch buffer unavailable.
    // Round 3B split of the misses that a raw image copy can never handle
    // (before Round 3B, depth was in miss_format, the swap in miss_resolve,
    // and kFull* in miss_shader - miss_shader now only counts fast 4x MSAA).
    uint64_t miss_depth = 0;  // Depth resolve (different host encoding).
    uint64_t miss_full = 0;   // kFull* shader (exp bias / conversion / avg).
    uint64_t miss_msaa = 0;   // 2x MSAA source with a fast 1x/2x shader.
    uint64_t miss_swap = 0;   // Red / blue swap in the resolve.
    // vulkan_direct_rt_to_texture_resolve_skip_shared_memory: resolves done
    // only as direct copies to textures, without the EDRAM dump and the
    // resolve compute dispatch writing the shared memory.
    uint64_t skip_dump = 0;
    // The part of skip_dump allowed by
    // vulkan_direct_rt_to_texture_resolve_skip_allow_overlap with other
    // textures overlapping the destination.
    uint64_t skip_dump_overlap = 0;
    // Direct resolve candidates that still had to write the shared memory,
    // by the first failed skip invariant.
    uint64_t skip_block_readback = 0;  // CPU readback would read the memory.
    uint64_t skip_block_page = 0;      // Page blocked by an unmatched load.
    uint64_t skip_block_overlap = 0;   // Another texture overlaps the range.
    uint64_t skip_block_ring = 0;      // Skipped range tracking full.
    uint64_t skip_block_other = 0;     // Trace dumping, copy fell through.
    // Texture loads that read a range whose resolve memory write was skipped
    // (vulkan_direct_rt_to_texture_resolve_skip_stale_limit of them block the
    // resolve's page and format from being skipped again).
    uint64_t skip_stale_loads = 0;
    // Round 5B. The part of hit done by a
    // vulkan_direct_rt_to_texture_blit_depth draw.
    uint64_t blit_depth_hit = 0;
    // miss_owner by DirectResolveOwnerMiss (index 0 is not used).
    uint64_t miss_owner_detail[8] = {};
  };
  static DirectResolveCounts& direct_resolve_counts();

  // Ownership transfer draws actually issued by
  // PerformTransfersAndResolveClears (the GpuXfer pass timing also counts
  // guest draws that continue in the same render pass after the transfers).
  struct TransferDrawCounts {
    uint64_t passes = 0;        // Destinations with at least one transfer.
    uint64_t groups = 0;        // Merged (one-mesh) transfer groups.
    uint64_t draws = 0;         // CmdVkDraw calls for transfers.
    uint64_t rectangles = 0;    // Rectangles in the meshes.
    uint64_t depth_dest_draws = 0;
    uint64_t stencil_bit_draws = 0;
  };
  static TransferDrawCounts& transfer_draw_counts();

  // vulkan_transfer_skip_overwritten_by_clear_draw: what is known about the
  // draw the next Update is done for, and then about its transfers to the
  // depth render target.
  enum class DepthOverwriteState : uint32_t {
    // Not checked (the option is disabled, or the Update is not for a draw
    // the check was done for).
    kNotEvaluated,
    // The draw state is that of a clear overwriting both depth and stencil
    // with a single rectangle - the transfers to the depth render target may
    // be deferred until the draw is about to be recorded.
    kCandidate,
    // The draw state is that of a depth-only clear (z_enable, z_write, ALWAYS,
    // stencil_enable=false) overwriting depth with a single rectangle. Deferred
    // only when all depth transfer sources are color render targets or depth
    // targets with stencil_known_zero.
    kCandidateDepthOnly,
    // The draw also writes color (or is not a regular color / depth draw).
    kRejectColorOrPixelShader,
    // No color writes, but the pixel shader is needed (it may discard pixels
    // or write depth), or the draw exports to memory.
    kRejectPixelShaderNeeded,
    // Not a single rectangle of a rectangle list.
    kRejectPrimitive,
    // Depth is not written unconditionally (test not ALWAYS, or no writing).
    kRejectDepthNotOverwritten,
    // Stencil is not replaced unconditionally in all bits.
    kRejectStencilNotOverwritten,
    // Draw resolution scaling or a diagnostic option changing what is drawn.
    kRejectHostState,
    // The vertices can't be obtained on the CPU, or they are not three corners
    // of an axis-aligned rectangle within the depth clipping range.
    kRejectGeometry,
    // The rectangle (within the scissor and the viewport) doesn't cover any
    // transferred pixels.
    kRejectNoCoverage,
    // The draw was not recorded (skipped or failed after the Update) - the
    // transfers were performed in full later.
    kRejectDrawNotRecorded,
    kCount,
  };
  struct DepthOverwriteCounts {
    // Updates with transfers to the depth render target.
    uint64_t updates_with_depth_transfers = 0;
    // Of them, with the transfers deferred to the draw.
    uint64_t deferred = 0;
    // Deferred, and all the transfers were skipped as fully overwritten.
    uint64_t applied_full = 0;
    // Deferred, and a part of the transferred area was skipped.
    uint64_t applied_partial = 0;
    // Destination pixels not transferred, and transferred after the cutout in
    // the Updates where it was applied.
    uint64_t skipped_pixels = 0;
    uint64_t remaining_pixels = 0;
    // Updates with transfers to the depth render target where nothing was
    // skipped, by reason.
    uint64_t rejected[size_t(DepthOverwriteState::kCount)] = {};
  };
  static DepthOverwriteCounts& depth_overwrite_counts();
  static const char* GetDepthOverwriteStateName(DepthOverwriteState state);
  // To be called before Update for a draw (the state is reset by Update).
  void SetNextUpdateDepthOverwriteState(DepthOverwriteState state) {
    next_update_depth_overwrite_state_ = state;
  }
  // Whether the transfers to the depth render target of the last Update have
  // been deferred until EncodePendingDepthOverwriteTransfers (or, if the draw
  // is not recorded, until FlushPendingDrawPassTransfers).
  bool HasPendingDepthOverwriteTransfers() const {
    return pending_depth_overwrite_render_target_ != nullptr;
  }
  const RenderTarget* pending_depth_overwrite_render_target() const {
    return pending_depth_overwrite_render_target_;
  }
  // An area of a render target in guest pixels.
  struct DepthOverwriteRectangle {
    uint32_t x_pixels;
    uint32_t y_pixels;
    uint32_t width_pixels;
    uint32_t height_pixels;
  };
  // Performs the deferred transfers to the depth render target. To be called
  // only when the draw they were deferred for is going to be recorded right
  // after. overwritten_rectangle, if not null, is the area of the render
  // target (aligned to 8 pixels) where every sample of both depth and stencil
  // will be overwritten by that draw regardless of the previous contents -
  // it's not transferred. If it's null, reject_state is the reason.
  void EncodePendingDepthOverwriteTransfers(
      const DepthOverwriteRectangle* overwritten_rectangle,
      DepthOverwriteState reject_state);
  // vulkan_clear_draw_load_elision: if the render pass of the last Update has
  // only the depth attachment, and guest draws write all of its host samples,
  // returns the variant of that render pass not loading the attachment,
  // otherwise (or if failed to create it) VK_NULL_HANDLE.
  VkRenderPass GetLastUpdateDepthOnlyNoLoadRenderPass();
  // Cumulative: clear draws whose render pass was made a load elision
  // candidate with their rectangle reported as overwritten (whether the load
  // is actually skipped is in the load elision statistics).
  struct ClearDrawLoadElisionCounts {
    uint64_t reported = 0;
  };
  static ClearDrawLoadElisionCounts& clear_draw_load_elision_counts();

  // vulkan_fast_clear_msaa_depth_alias: redirects a 2x/4x MSAA pure
  // depth/stencil constant-clear rectangle draw directly onto an existing 1x
  // MSAA depth render target that already owns the full EDRAM tile range,
  // avoiding a 1x -> MSAA -> 1x ownership transfer round-trip.
  struct FastClearMsaaDepthAliasCounts {
    uint64_t hits = 0;
    uint64_t in_pass_hits = 0;
    uint64_t depth_only_hits = 0;
    uint64_t stencil_only_hits = 0;
    uint64_t depth_stencil_hits = 0;
  };
  static FastClearMsaaDepthAliasCounts& fast_clear_msaa_depth_alias_counts();
  bool TryFastClearDepthAlias1x(uint32_t base_tiles,
                                uint32_t pitch_tiles_at_32bpp,
                                xenos::DepthRenderTargetFormat depth_format,
                                uint32_t x_1x, uint32_t y_1x, uint32_t width_1x,
                                uint32_t height_1x, bool writes_depth,
                                float depth_value, bool writes_stencil,
                                uint32_t stencil_value,
                                uint64_t vertex_shader_hash);

  bool Update(bool is_rasterization_done,
              reg::RB_DEPTHCONTROL normalized_depth_control,
              uint32_t normalized_color_mask,
              const Shader& vertex_shader) override;
  // Binding information for the last successful update.
  RenderPassKey last_update_render_pass_key() const {
    return last_update_render_pass_key_;
  }
  VkRenderPass last_update_render_pass() const {
    return last_update_render_pass_;
  }
  const Framebuffer* last_update_framebuffer() const {
    return last_update_framebuffer_;
  }
  bool HasPendingDrawPassTransfers() const {
    return pending_draw_pass_transfer_mask_ != 0;
  }
  bool EncodePendingDrawPassTransfers();
  bool FlushPendingDrawPassTransfers();
  // vulkan_defer_resolve_clears: executes any deferred standalone resolve
  // clears attached to the current draw render pass's framebuffer inline.
  void EncodePendingResolveClearsInCurrentRenderPass(bool render_pass_fresh);
  void FlushAllPendingResolveClears();

  // For VK_KHR_dynamic_rendering: fills in attachment info structures.
  // Returns the number of color attachments (may be less than max if trailing
  // slots are unused). depth_attachment and stencil_attachment are filled if
  // depth is used (check key.depth_and_color_used & 0b1).
  void GetLastUpdateRenderingAttachments(
      VkRenderingAttachmentInfo* color_attachments,
      uint32_t* color_attachment_count_out,
      VkRenderingAttachmentInfo* depth_attachment,
      VkRenderingAttachmentInfo* stencil_attachment) const;

  // Using R16G16[B16A16]_SNORM, which are -1...1, not the needed -32...32.
  // Persistent data doesn't depend on this, so can be overriden by per-game
  // configuration.
  bool IsSnorm16RenderTargetFullRangeEnabled() const {
#if XE_PLATFORM_ANDROID
    const int32_t override_value =
        GetAndroidHaloExperiment().snorm16_render_target_full_range;
    if (override_value >= 0) {
      return override_value != 0;
    }
#endif
    return cvars::snorm16_render_target_full_range;
  }
  bool IsFixedRG16TruncatedToMinus1To1() const {
    // TODO(Triang3l): Not float16 condition.
    return GetPath() == Path::kHostRenderTargets &&
           !IsSnorm16RenderTargetFullRangeEnabled();
  }
  bool IsFixedRGBA16TruncatedToMinus1To1() const {
    // TODO(Triang3l): Not float16 condition.
    return GetPath() == Path::kHostRenderTargets &&
           !IsSnorm16RenderTargetFullRangeEnabled();
  }

  bool depth_unorm24_vulkan_format_supported() const {
    return depth_unorm24_vulkan_format_supported_;
  }
  bool depth_float24_round() const { return depth_float24_round_; }
  bool gamma_render_target_as_unorm16() const {
    return gamma_render_target_as_unorm16_;
  }
  uint32_t scaled_unorm_7e3_render_target_mode() const {
    return scaled_unorm_7e3_render_target_mode_;
  }
  bool UsesScaledUNorm7e3RenderTargets() const {
    return scaled_unorm_7e3_render_target_mode_ != 0;
  }

#if XE_PLATFORM_ANDROID
  // Returns Reach's live host 8888 composition target for presentation,
  // transitioning it for compute sampling. Returns null when the tracked RT
  // isn't an exact safe match so the caller can use the guest-memory path.
  VkImageView RequestAndroidHaloHostSwapTexture(
      uint32_t frontbuffer_width, uint32_t frontbuffer_height,
      uint32_t& width_scaled_out, uint32_t& height_scaled_out,
      xenos::TextureFormat& format_out);
#endif

  bool msaa_2x_attachments_supported() const {
    return msaa_2x_attachments_supported_;
  }
  bool msaa_2x_no_attachments_supported() const {
    return msaa_2x_no_attachments_supported_;
  }
  bool IsMsaa2xSupported(bool subpass_has_attachments) const {
    return subpass_has_attachments ? msaa_2x_attachments_supported_
                                   : msaa_2x_no_attachments_supported_;
  }

  // Returns the render pass object, or VK_NULL_HANDLE if failed to create.
  // A render pass managed by the render target cache may be ended and resumed
  // at any time (to allow for things like copying and texture loading).
  VkRenderPass GetHostRenderTargetsRenderPass(RenderPassKey key) {
    return GetOrCreateHostRenderTargetsRenderPass(key, 0);
  }
  // A variant of GetHostRenderTargetsRenderPass(key) with
  // VK_ATTACHMENT_LOAD_OP_DONT_CARE (for depth / stencil, both aspects) for
  // the attachments in dont_care_load_mask (bits like
  // depth_and_color_used). Differs only in load operations, so it's
  // compatible with the framebuffers and pipelines created for the original
  // render pass. Returns the original render pass if the mask has no used
  // attachments, or VK_NULL_HANDLE if failed to create.
  VkRenderPass GetHostRenderTargetsRenderPassNoLoad(
      RenderPassKey key, uint32_t dont_care_load_mask) {
    return GetOrCreateHostRenderTargetsRenderPass(key, dont_care_load_mask);
  }
  VkRenderPass GetFragmentShaderInterlockRenderPass() const {
    assert_true(GetPath() == Path::kPixelShaderInterlock);
    return fsi_render_pass_;
  }

  VkFormat GetDepthVulkanFormat(xenos::DepthRenderTargetFormat format) const;
  VkFormat GetColorVulkanFormat(xenos::ColorRenderTargetFormat format) const;
  VkFormat GetColorOwnershipTransferVulkanFormat(
      xenos::ColorRenderTargetFormat format,
      bool* is_integer_out = nullptr) const;

 protected:
  bool IsGammaFormatHostStorageSeparate() const override;

  uint32_t GetMaxRenderTargetWidth() const override;
  uint32_t GetMaxRenderTargetHeight() const override;

  RenderTarget* CreateRenderTarget(RenderTargetKey key) override;

  bool IsHostDepthEncodingDifferent(
      xenos::DepthRenderTargetFormat format) const override;

  void RequestPixelShaderInterlockBarrier() override;

 private:
  // vulkan_direct_rt_to_texture_resolve: after a fast 32bpp resolve from host
  // render targets has been written to the shared memory (and has invalidated
  // the textures there), if the resolved area is a bit-identical copy of a
  // single 1x render target region, copies that region directly into the
  // existing textures at the destination that are exactly covered by the
  // resolve, and marks them as up to date, so they are not reloaded and
  // untiled from the shared memory (possibly in the middle of a render pass).
  // The shared memory is still written by the resolve as usual, unless
  // vulkan_direct_rt_to_texture_resolve_skip_shared_memory skips it when it's
  // proven that nothing else will read it (TrySkipResolveMemoryWrite).
  // Eligible: fast 1x shaders (32bpp and 64bpp), a source format whose host
  // render target texels hold exactly the guest bits (so the dump and the fast
  // resolve only move bits), and textures loading those bits with a raw copy.
  enum class DirectResolveMiss : uint32_t {
    kNone,
    kDepth,
    kFull,
    kShader,
    kAndroid,
    kMsaa,
    kSwap,
    kResolve,
    kOwner,
    kFormat,
    kNoTexture,
    kCopyFailed,
  };
  // Why the render targets in the span read by the resolve can't be the
  // source of a direct resolve - the low 4 bits of the detail of
  // DirectResolveMiss::kOwner (kAndroidSpan is reported with kAndroid), see
  // MakeDirectResolveOwnerDetail for the rest.
  enum class DirectResolveOwnerMiss : uint32_t {
    kNone,
    // GetSingleOwnerOfResolveSpan - multiple owners, or a part not owned.
    kNotSingle,
    // Depth, sample count, 32bpp / 64bpp, pitch or base tile mismatch.
    kLayout,
    // The owner stores a different EDRAM format than the resolve reads, and
    // the reinterpretation is not one that is reproduced.
    kFormat,
    // The resolved area starts outside the owner.
    kBounds,
    // The dump of the Android Halo presentable color span may be replaced.
    kAndroidSpan,
  };
  // Bits of the detail after the DirectResolveOwnerMiss: the first render
  // target in the span (4:9 resource format, 10:11 MSAA samples log2, 12 depth,
  // 13 64bpp, 14:24 pitch in tiles), 25:28 the mismatch for kLayout (1 depth,
  // 2 samples, 4 32bpp / 64bpp, 8 pitch or base) or the number of dump
  // rectangles for kNotSingle (saturated).
  static uint32_t MakeDirectResolveOwnerDetail(DirectResolveOwnerMiss miss,
                                               const RenderTarget* owner,
                                               uint32_t extra);
  // Defined in the .cc (holds the owner render target and the texture cache
  // destination description).
  struct DirectResolvePlan;
  // CPU-only checks, done before the dump. On kNone, plan_out is filled.
  // Otherwise, detail_out is an additional code for the miss diagnostics (for
  // kOwner, see DirectResolveOwnerMiss).
  DirectResolveMiss PrepareDirectResolve(
      const draw_util::ResolveInfo& resolve_info,
      draw_util::ResolveCopyShaderIndex copy_shader,
      bool direct_android_override, uint32_t dump_base,
      uint32_t dump_row_length_used, uint32_t dump_rows, uint32_t dump_pitch,
      uint32_t copy_width, uint32_t copy_height, DirectResolvePlan& plan_out,
      uint32_t& detail_out);
  // vulkan_direct_rt_to_texture_blit_depth: PrepareDirectResolve for depth
  // resolves. The detail of DirectResolveMiss::kDepth: 1 - disabled, 2 - not a
  // fast copy of sample 0 of 1x (or, with
  // vulkan_direct_rt_to_texture_blit_extended, of one selected sample of 2x
  // or 4x MSAA), 3 - not to k_24_8 / k_24_8_FLOAT or with a red /
  // blue swap, 4 - destination layout, 6 and above - DirectResolveOwnerMiss
  // plus 5 in the low 4 bits (with the rest of the owner detail).
  DirectResolveMiss PrepareDirectResolveDepth(
      const draw_util::ResolveInfo& resolve_info,
      draw_util::ResolveCopyShaderIndex copy_shader,
      bool direct_android_override, uint32_t dump_base,
      uint32_t dump_row_length_used, uint32_t dump_rows, uint32_t dump_pitch,
      uint32_t copy_width, uint32_t copy_height, DirectResolvePlan& plan_out,
      uint32_t& detail_out);
  // Copies the planned region into the matching textures (after the
  // destination range has been marked as resolved). Returns the number of
  // textures updated.
  uint32_t ExecuteDirectResolve(const DirectResolvePlan& plan,
                                VulkanTextureCache& texture_cache,
                                bool& copy_failed_out);

  // vulkan_direct_rt_to_texture_blit_resolve: resolves that are not a raw
  // copy (a red / blue swap, or a conversion with an exponent bias and
  // possibly a 4x MSAA average) are drawn to the textures used as color
  // attachments, with a fragment shader computing, from the host render
  // target, exactly what the dump to the EDRAM buffer, the resolve to the
  // memory and the texture load would produce together.
  // The description of the fragment shader (DirectResolveBlitSource,
  // DirectResolveBlitShaderKey) and its push constants
  // (DirectResolveBlitConstants) are in vulkan_direct_resolve_blit_key.h.
  // What the shaders depend on other than the key.
  DirectResolveBlitShaderEnvironment GetDirectResolveBlitShaderEnvironment()
      const;
  // Creates the vertex shader and the pipeline layouts if needed.
  bool EnsureDirectResolveBlitResources();
  // VK_NULL_HANDLE if failed to create.
  VkShaderModule GetDirectResolveBlitShader(DirectResolveBlitShaderKey key);
  // preserve is whether render_pass is the variant for partial coverage,
  // which is not compatible with the normal one.
  VkPipeline GetDirectResolveBlitPipeline(DirectResolveBlitShaderKey key,
                                          VkFormat format,
                                          VkRenderPass render_pass,
                                          bool preserve);
  // The blit counterpart of the image copy done by ExecuteDirectResolve.
  uint32_t ExecuteDirectResolveBlit(const DirectResolvePlan& plan,
                                    VulkanTextureCache& texture_cache,
                                    bool& blit_failed_out);
  // Counts and (with halo_android_diagnostics, first distinct signatures
  // only) logs a direct resolve miss.
  void RecordDirectResolveMiss(DirectResolveMiss miss,
                               const draw_util::ResolveInfo& resolve_info,
                               draw_util::ResolveCopyShaderIndex copy_shader,
                               uint32_t copy_width, uint32_t copy_height,
                               uint32_t detail);
  // Counts a direct resolve done by ExecuteDirectResolve.
  static void CountDirectResolveHit(const DirectResolvePlan& plan,
                                    uint32_t texture_count);
  // vulkan_direct_rt_to_texture_resolve_skip_shared_memory: if every skip
  // invariant holds, marks the destination as resolved and copies the planned
  // region into the textures without writing the shared memory, and returns
  // true (the dump and the resolve dispatch must then be skipped). Returns
  // false, with nothing done that the normal resolve path wouldn't redo, if
  // the resolve must write the shared memory.
  bool TrySkipResolveMemoryWrite(const draw_util::ResolveInfo& resolve_info,
                                 const DirectResolvePlan& plan,
                                 VulkanSharedMemory& shared_memory,
                                 VulkanTextureCache& texture_cache);
  // Periodic logging of the fast path statistics (zero_stencil_transfer_counts
  // and direct_resolve_counts) when the respective options are enabled.
  void MaybeLogFastPathStats();

  enum class EdramBufferUsage {
    // There's no need for combined fragment and compute usages.
    // With host render targets, the usual usage sequence is as follows:
    // - Optionally compute writes - host depth copy storing for EDRAM range
    //   ownership transfers.
    // - Optionally fragment reads - host depth copy storing for EDRAM range
    //   ownership transfers.
    // - Compute writes - copying from host render targets during resolving.
    // - Compute reads - writing to the shared memory during resolving.
    // With the render backend implementation based on fragment shader
    // interlocks, it's:
    // - Fragment reads and writes - depth / stencil and color operations.
    // - Compute reads - writing to the shared memory during resolving.
    // So, fragment reads and compute reads normally don't follow each other,
    // and there's no need to amortize the cost of a read > read barrier in an
    // exceptional situation by using a wider barrier in the normal scenario.

    // Host depth copy storing.
    kFragmentRead,
    // Fragment shader interlock depth / stencil and color operations.
    kFragmentReadWrite,
    // Resolve - copying to the shared memory.
    kComputeRead,
    // Resolve - copying from host render targets.
    kComputeWrite,
    // Trace recording.
    kTransferRead,
    // Trace playback.
    kTransferWrite,
  };

  enum class EdramBufferModificationStatus {
    // The values are ordered by how strong the barrier conditions are.
    // No uncommitted shader writes.
    kUnmodified,
    // Need to commit before the next fragment shader interlock usage with
    // overlap.
    kViaFragmentShaderInterlock,
    // Need to commit before any next fragment shader interlock usage.
    kViaUnordered,
  };

  enum ResolveCopyDescriptorSet : uint32_t {
    // Never changes.
    kResolveCopyDescriptorSetEdram,
    // Shared memory or a region in it.
    kResolveCopyDescriptorSetDest,

    kResolveCopyDescriptorSetCount,
  };

  struct ResolveCopyShaderCode {
    const uint32_t* unscaled;
    size_t unscaled_size_bytes;
    const uint32_t* scaled;
    size_t scaled_size_bytes;
  };

  static void GetEdramBufferUsageMasks(EdramBufferUsage usage,
                                       VkPipelineStageFlags& stage_mask_out,
                                       VkAccessFlags& access_mask_out);
  void UseEdramBuffer(EdramBufferUsage new_usage);
  void MarkEdramBufferModified(
      EdramBufferModificationStatus modification_status =
          EdramBufferModificationStatus::kViaUnordered);
  void CommitEdramBufferShaderWrites(
      EdramBufferModificationStatus commit_status =
          EdramBufferModificationStatus::kViaFragmentShaderInterlock);

  VulkanCommandProcessor& command_processor_;
  TraceWriter& trace_writer_;

  Path path_ = Path::kHostRenderTargets;

  // Cached SPIR-V version based on device capabilities.
  unsigned int spirv_version_;

  // Accessible in fragment and compute shaders.
  VkDescriptorSetLayout descriptor_set_layout_storage_buffer_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout descriptor_set_layout_sampled_image_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout descriptor_set_layout_sampled_image_x2_ =
      VK_NULL_HANDLE;

  std::unique_ptr<ui::vulkan::SingleLayoutDescriptorSetPool>
      descriptor_set_pool_sampled_image_;
  std::unique_ptr<ui::vulkan::SingleLayoutDescriptorSetPool>
      descriptor_set_pool_sampled_image_x2_;

  VkDeviceMemory edram_buffer_memory_ = VK_NULL_HANDLE;
  VkBuffer edram_buffer_ = VK_NULL_HANDLE;
  EdramBufferUsage edram_buffer_usage_;
  EdramBufferModificationStatus edram_buffer_modification_status_ =
      EdramBufferModificationStatus::kUnmodified;
  VkDescriptorPool edram_storage_buffer_descriptor_pool_ = VK_NULL_HANDLE;
  VkDescriptorSet edram_storage_buffer_descriptor_set_;

  VkPipelineLayout resolve_copy_pipeline_layout_ = VK_NULL_HANDLE;
  static const ResolveCopyShaderCode
      kResolveCopyShaders[size_t(draw_util::ResolveCopyShaderIndex::kCount)];
  std::array<VkPipeline, size_t(draw_util::ResolveCopyShaderIndex::kCount)>
      resolve_copy_pipelines_{};

  // On the fragment shader interlock path, the render pass key is used purely
  // for passing parameters to pipeline setup - there's always only one render
  // pass.
  RenderPassKey last_update_render_pass_key_;
  VkRenderPass last_update_render_pass_ = VK_NULL_HANDLE;
  // The pitch is not used on the fragment shader interlock path.
  uint32_t last_update_framebuffer_pitch_tiles_at_32bpp_ = 0;
  // The attachments are not used on the fragment shader interlock path.
  const RenderTarget* const*
      last_update_framebuffer_attachments_[1 + xenos::kMaxColorRenderTargets] =
          {};
  const Framebuffer* last_update_framebuffer_ = VK_NULL_HANDLE;

  // For host render targets.

  // Can only be destroyed when framebuffers referencing it are destroyed!
  class VulkanRenderTarget final : public RenderTarget {
   public:
    static constexpr VkPipelineStageFlags kColorDrawStageMask =
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    static constexpr VkAccessFlags kColorDrawAccessMask =
        VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    static constexpr VkImageLayout kColorDrawLayout =
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    static constexpr VkPipelineStageFlags kDepthDrawStageMask =
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    static constexpr VkAccessFlags kDepthDrawAccessMask =
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    static constexpr VkImageLayout kDepthDrawLayout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    // Takes ownership of the Vulkan objects passed to the constructor.
    VulkanRenderTarget(RenderTargetKey key,
                       VulkanRenderTargetCache& render_target_cache,
                       VkImage image, VkDeviceMemory memory,
                       VkDeviceSize memory_size,
                       VkImageView view_depth_color,
                       VkImageView view_depth_stencil, VkImageView view_stencil,
                       VkImageView view_color_transfer_separate,
                       size_t descriptor_set_index_transfer_source)
        : RenderTarget(key),
          render_target_cache_(render_target_cache),
          image_(image),
          memory_(memory),
          memory_size_(memory_size),
          view_depth_color_(view_depth_color),
          view_depth_stencil_(view_depth_stencil),
          view_stencil_(view_stencil),
          view_color_transfer_separate_(view_color_transfer_separate),
          descriptor_set_index_transfer_source_(
              descriptor_set_index_transfer_source) {}
    ~VulkanRenderTarget();

    VkImage image() const { return image_; }

    VkImageView view_depth_color() const { return view_depth_color_; }
    VkImageView view_depth_stencil() const { return view_depth_stencil_; }
    VkImageView view_color_transfer_separate() const {
      return view_color_transfer_separate_;
    }
    VkImageView view_color_transfer() const {
      return view_color_transfer_separate_ != VK_NULL_HANDLE
                 ? view_color_transfer_separate_
                 : view_depth_color_;
    }
    VkDescriptorSet GetDescriptorSetTransferSource() const {
      ui::vulkan::SingleLayoutDescriptorSetPool& descriptor_set_pool =
          key().is_depth
              ? *render_target_cache_.descriptor_set_pool_sampled_image_x2_
              : *render_target_cache_.descriptor_set_pool_sampled_image_;
      return descriptor_set_pool.Get(descriptor_set_index_transfer_source_);
    }

    static void GetDrawUsage(bool is_depth,
                             VkPipelineStageFlags* stage_mask_out,
                             VkAccessFlags* access_mask_out,
                             VkImageLayout* layout_out) {
      if (stage_mask_out) {
        *stage_mask_out = is_depth ? kDepthDrawStageMask : kColorDrawStageMask;
      }
      if (access_mask_out) {
        *access_mask_out =
            is_depth ? kDepthDrawAccessMask : kColorDrawAccessMask;
      }
      if (layout_out) {
        *layout_out = is_depth ? kDepthDrawLayout : kColorDrawLayout;
      }
    }
    void GetDrawUsage(VkPipelineStageFlags* stage_mask_out,
                      VkAccessFlags* access_mask_out,
                      VkImageLayout* layout_out) const {
      GetDrawUsage(key().is_depth, stage_mask_out, access_mask_out, layout_out);
    }
    VkPipelineStageFlags current_stage_mask() const {
      return current_stage_mask_;
    }
    VkAccessFlags current_access_mask() const { return current_access_mask_; }
    VkImageLayout current_layout() const { return current_layout_; }
    void SetUsage(VkPipelineStageFlags stage_mask, VkAccessFlags access_mask,
                  VkImageLayout layout) {
      current_stage_mask_ = stage_mask;
      current_access_mask_ = access_mask;
      current_layout_ = layout;
    }

    struct PendingResolveClear {
      bool active = false;
      VkClearAttachment attachment = {};
      VkClearRect rect = {};
    };
    bool has_pending_resolve_clear() const {
      return pending_resolve_clear_.active;
    }
    const PendingResolveClear& pending_resolve_clear() const {
      return pending_resolve_clear_;
    }
    void SetPendingResolveClear(const VkClearAttachment& attachment,
                                const VkClearRect& rect) {
      pending_resolve_clear_.active = true;
      pending_resolve_clear_.attachment = attachment;
      pending_resolve_clear_.rect = rect;
    }
    void ClearPendingResolveClear() { pending_resolve_clear_.active = false; }

    uint32_t temporary_sort_index() const { return temporary_sort_index_; }
    void SetTemporarySortIndex(uint32_t index) {
      temporary_sort_index_ = index;
    }

   private:
    VulkanRenderTargetCache& render_target_cache_;

    VkImage image_;
    VkDeviceMemory memory_;
    VkDeviceSize memory_size_;

    // TODO(Triang3l): Per-format drawing views for mutable formats with EDRAM
    // aliasing without transfers.
    VkImageView view_depth_color_;
    // Optional views.
    VkImageView view_depth_stencil_;
    VkImageView view_stencil_;
    VkImageView view_color_transfer_separate_;

    // 2 sampled images for depth / stencil, 1 sampled image for color.
    size_t descriptor_set_index_transfer_source_;

    VkPipelineStageFlags current_stage_mask_ = 0;
    VkAccessFlags current_access_mask_ = 0;
    VkImageLayout current_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;

    // Temporary storage for indices in operations like transfers and dumps.
    uint32_t temporary_sort_index_ = 0;

    PendingResolveClear pending_resolve_clear_;
  };

  struct FramebufferKey {
    RenderPassKey render_pass_key;

    // Same as RenderTargetKey::pitch_tiles_at_32bpp.
    uint32_t pitch_tiles_at_32bpp : 8;  // 8
    // [0, 2047].
    uint32_t depth_base_tiles : xenos::kEdramBaseTilesBits;    // 19
    uint32_t color_0_base_tiles : xenos::kEdramBaseTilesBits;  // 30

    uint32_t color_1_base_tiles : xenos::kEdramBaseTilesBits;  // 43
    uint32_t color_2_base_tiles : xenos::kEdramBaseTilesBits;  // 54

    uint32_t color_3_base_tiles : xenos::kEdramBaseTilesBits;  // 75

    // Including all the padding, for a stable hash.
    FramebufferKey() { Reset(); }
    FramebufferKey(const FramebufferKey& key) {
      std::memcpy(this, &key, sizeof(*this));
    }
    FramebufferKey& operator=(const FramebufferKey& key) {
      std::memcpy(this, &key, sizeof(*this));
      return *this;
    }
    bool operator==(const FramebufferKey& key) const {
      return std::memcmp(this, &key, sizeof(*this)) == 0;
    }
    using Hasher = xe::hash::XXHasher<FramebufferKey>;
    void Reset() { std::memset(this, 0, sizeof(*this)); }
  };

  enum TransferUsedDescriptorSet : uint32_t {
    // Ordered from the least to the most frequently changed.
    kTransferUsedDescriptorSetHostDepthBuffer,
    kTransferUsedDescriptorSetHostDepthStencilTextures,
    kTransferUsedDescriptorSetDepthStencilTextures,
    // Mutually exclusive with kTransferUsedDescriptorSetDepthStencilTextures.
    kTransferUsedDescriptorSetColorTexture,

    kTransferUsedDescriptorSetCount,

    kTransferUsedDescriptorSetHostDepthBufferBit =
        uint32_t(1) << kTransferUsedDescriptorSetHostDepthBuffer,
    kTransferUsedDescriptorSetHostDepthStencilTexturesBit =
        uint32_t(1) << kTransferUsedDescriptorSetHostDepthStencilTextures,
    kTransferUsedDescriptorSetDepthStencilTexturesBit =
        uint32_t(1) << kTransferUsedDescriptorSetDepthStencilTextures,
    kTransferUsedDescriptorSetColorTextureBit =
        uint32_t(1) << kTransferUsedDescriptorSetColorTexture,
  };

  // 32-bit push constants (for simplicity of size calculation and to avoid
  // std140 packing issues).
  enum TransferUsedPushConstantDword : uint32_t {
    kTransferUsedPushConstantDwordHostDepthAddress,
    kTransferUsedPushConstantDwordAddress,
    // Changed 8 times per transfer.
    kTransferUsedPushConstantDwordStencilMask,

    kTransferUsedPushConstantDwordCount,

    kTransferUsedPushConstantDwordHostDepthAddressBit =
        uint32_t(1) << kTransferUsedPushConstantDwordHostDepthAddress,
    kTransferUsedPushConstantDwordAddressBit =
        uint32_t(1) << kTransferUsedPushConstantDwordAddress,
    kTransferUsedPushConstantDwordStencilMaskBit =
        uint32_t(1) << kTransferUsedPushConstantDwordStencilMask,
  };

  enum class TransferPipelineLayoutIndex {
    kColor,
    kDepth,
    kColorToStencilBit,
    kDepthToStencilBit,
    kColorAndHostDepthTexture,
    kColorAndHostDepthBuffer,
    kDepthAndHostDepthTexture,
    kDepthAndHostDepthBuffer,

    kCount,
  };

  struct TransferPipelineLayoutInfo {
    uint32_t used_descriptor_sets;
    uint32_t used_push_constant_dwords;
  };

  static const TransferPipelineLayoutInfo
      kTransferPipelineLayoutInfos[size_t(TransferPipelineLayoutIndex::kCount)];

  enum class TransferMode : uint32_t {
    kColorToDepth,
    kColorToColor,

    kDepthToDepth,
    kDepthToColor,

    kColorToStencilBit,
    kDepthToStencilBit,

    // Two-source modes, using the host depth if it, when converted to the guest
    // format, matches what's in the owner source (not modified, keep host
    // precision), or the guest data otherwise (significantly modified, possibly
    // cleared). Stencil for FragStencilRef is always taken from the guest
    // source.

    kColorAndHostDepthToDepth,
    // When using different source and destination depth formats.
    kDepthAndHostDepthToDepth,

    // If host depth is fetched, but it's the same image as the destination,
    // it's copied to the EDRAM buffer (but since it's just a scratch buffer,
    // with tiles laid out linearly with the same pitch as in the original
    // render target; also no swapping of 40-sample columns as opposed to the
    // host render target - this is done only for the color source) and fetched
    // from there instead of the host depth texture.
    kColorAndHostDepthCopyToDepth,
    kDepthAndHostDepthCopyToDepth,

    kCount,
  };

  enum class TransferOutput {
    kColor,
    kDepth,
    kStencilBit,
  };

  struct TransferModeInfo {
    TransferOutput output;
    TransferPipelineLayoutIndex pipeline_layout;
  };

  static const TransferModeInfo kTransferModes[size_t(TransferMode::kCount)];

  union TransferShaderKey {
    uint32_t key;
    struct {
      xenos::MsaaSamples dest_msaa_samples : xenos::kMsaaSamplesBits;
      uint32_t dest_color_rt_index : xenos::kColorRenderTargetIndexBits;
      uint32_t dest_resource_format : xenos::kRenderTargetFormatBits;
      xenos::MsaaSamples source_msaa_samples : xenos::kMsaaSamplesBits;
      // Always 1x when the host depth is a copy from a buffer rather than an
      // image, not to create the same pipeline for different MSAA sample counts
      // as it doesn't matter in this case.
      xenos::MsaaSamples host_depth_source_msaa_samples
          : xenos::kMsaaSamplesBits;
      uint32_t source_resource_format : xenos::kRenderTargetFormatBits;
      // Android-only Halo Reach diagnostics for 4x depth -> 1x color
      // ownership transfers. Kept in the key so diagnostic shaders don't
      // accidentally reuse the normal cached transfer shader.
      uint32_t android_depth_to_color_diag_mode : 4;
      uint32_t android_depth_to_color_sample_mode : 3;
      uint32_t android_value_convert_1010102_to_8888 : 1;
      uint32_t android_value_convert_16bit_to_8888 : 1;

      // Last bits because this affects the pipeline layout - after sorting,
      // only change it as fewer times as possible. Depth buffers have an
      // additional stencil texture.
      static_assert(size_t(TransferMode::kCount) <= (size_t(1) << 4));
      TransferMode mode : 4;
    };

    TransferShaderKey() : key(0) { static_assert_size(*this, sizeof(key)); }

    struct Hasher {
      size_t operator()(const TransferShaderKey& key) const {
        return std::hash<uint32_t>{}(key.key);
      }
    };
    bool operator==(const TransferShaderKey& other_key) const {
      return key == other_key.key;
    }
    bool operator!=(const TransferShaderKey& other_key) const {
      return !(*this == other_key);
    }
    bool operator<(const TransferShaderKey& other_key) const {
      return key < other_key.key;
    }
  };

  struct TransferPipelineKey {
    RenderPassKey render_pass_key;
    TransferShaderKey shader_key;

    TransferPipelineKey(RenderPassKey render_pass_key,
                        TransferShaderKey shader_key)
        : render_pass_key(render_pass_key), shader_key(shader_key) {}

    struct Hasher {
      size_t operator()(const TransferPipelineKey& key) const {
        XXH3_state_t hash_state;
        XXH3_64bits_reset(&hash_state);
        XXH3_64bits_update(&hash_state, &key.render_pass_key,
                           sizeof(key.render_pass_key));
        XXH3_64bits_update(&hash_state, &key.shader_key,
                           sizeof(key.shader_key));
        return static_cast<size_t>(XXH3_64bits_digest(&hash_state));
      }
    };
    bool operator==(const TransferPipelineKey& other_key) const {
      return render_pass_key == other_key.render_pass_key &&
             shader_key == other_key.shader_key;
    }
    bool operator!=(const TransferPipelineKey& other_key) const {
      return !(*this == other_key);
    }
    bool operator<(const TransferPipelineKey& other_key) const {
      if (render_pass_key != other_key.render_pass_key) {
        return render_pass_key < other_key.render_pass_key;
      }
      return shader_key < other_key.shader_key;
    }
  };

  union TransferAddressConstant {
    uint32_t constant;
    struct {
      // All in tiles.
      uint32_t dest_pitch : xenos::kEdramPitchTilesBits;
      uint32_t source_pitch : xenos::kEdramPitchTilesBits;
      // Destination base in tiles minus source base in tiles (not vice versa
      // because this is a transform of the coordinate system, not addresses
      // themselves).
      // + 1 bit because this is a signed difference between two EDRAM bases.
      // 0 for host_depth_source_is_copy (ignored in this case anyway as
      // destination == source anyway).
      int32_t source_to_dest : xenos::kEdramBaseTilesBits + 1;
    };
    TransferAddressConstant() : constant(0) {
      static_assert_size(*this, sizeof(constant));
    }
    bool operator==(const TransferAddressConstant& other_constant) const {
      return constant == other_constant.constant;
    }
    bool operator!=(const TransferAddressConstant& other_constant) const {
      return !(*this == other_constant);
    }
  };

  struct TransferInvocation {
    Transfer transfer;
    TransferShaderKey shader_key;
    TransferInvocation(const Transfer& transfer,
                       const TransferShaderKey& shader_key)
        : transfer(transfer), shader_key(shader_key) {}
    bool operator<(const TransferInvocation& other_invocation) const {
      // TODO(Triang3l): See if it may be better to sort by the source in the
      // first place, especially when reading the same data multiple times (like
      // to write the stencil bits after depth) for better read locality.
      // Sort by the shader key primarily to reduce pipeline state (context)
      // switches.
      if (shader_key != other_invocation.shader_key) {
        return shader_key < other_invocation.shader_key;
      }
      // Host depth render targets are changed rarely if they exist, won't save
      // many binding changes, ignore them for simplicity (their existence is
      // caught by the shader key change).
      assert_not_null(transfer.source);
      assert_not_null(other_invocation.transfer.source);
      uint32_t source_index =
          static_cast<const VulkanRenderTarget*>(transfer.source)
              ->temporary_sort_index();
      uint32_t other_source_index = static_cast<const VulkanRenderTarget*>(
                                        other_invocation.transfer.source)
                                        ->temporary_sort_index();
      if (source_index != other_source_index) {
        return source_index < other_source_index;
      }
      // CanBeMergedIntoOneDraw also requires the same host depth source, so
      // keep the invocations with the same one adjacent (the order of the
      // transfers into one destination doesn't matter, their ranges don't
      // overlap).
      if (transfer.host_depth_source !=
          other_invocation.transfer.host_depth_source) {
        return std::less<const RenderTarget*>()(
            transfer.host_depth_source,
            other_invocation.transfer.host_depth_source);
      }
      return transfer.start_tiles < other_invocation.transfer.start_tiles;
    }
    bool CanBeMergedIntoOneDraw(
        const TransferInvocation& other_invocation) const {
      return shader_key == other_invocation.shader_key &&
             transfer.AreSourcesSame(other_invocation.transfer);
    }
  };

  struct TransferRectanglePlan {
    std::array<Transfer::Rectangle, Transfer::kMaxRectanglesWithCutout>
        rectangles;
    uint32_t rectangle_count = 0;
  };

  union DumpPipelineKey {
    uint32_t key;
    struct {
      xenos::MsaaSamples msaa_samples : 2;
      uint32_t resource_format : 4;
      // Read host sample 0 for every EDRAM sample slot, collapsing an MSAA
      // source so a subsequent 1x-MSAA resolve read returns one shaded value
      // per source pixel instead of interleaved samples (Android Halo
      // frontbuffer compat).
      uint32_t source_to_1x : 1;
      // Android Halo diagnostic: swap G/B while packing 8888 color dumps into
      // EDRAM, used to test whether the final-presentable writer is the menu
      // channel-order root cause.
      uint32_t android_writer_gb_fix : 1;
      // Explicitly convert a collapsed color source to guest 8888. Set by
      // repack_mode or the direct-MSAA presentation experiment.
      uint32_t android_force_8888_repack : 1;
      // Include the optional display curve in the cache key so a configuration
      // change cannot silently reuse a shader with different behavior.
      uint32_t android_normalize_7e3_curve : 2;
      uint32_t android_normalize_7e3 : 1;
      // Last bit because this affects the pipeline - after sorting, only change
      // it at most once. Depth buffers have an additional stencil SRV.
      uint32_t is_depth : 1;
    };

    DumpPipelineKey() : key(0) { static_assert_size(*this, sizeof(key)); }

    struct Hasher {
      size_t operator()(const DumpPipelineKey& key) const {
        return std::hash<uint32_t>{}(key.key);
      }
    };
    bool operator==(const DumpPipelineKey& other_key) const {
      return key == other_key.key;
    }
    bool operator!=(const DumpPipelineKey& other_key) const {
      return !(*this == other_key);
    }
    bool operator<(const DumpPipelineKey& other_key) const {
      return key < other_key.key;
    }

    xenos::ColorRenderTargetFormat GetColorFormat() const {
      assert_false(is_depth);
      return xenos::ColorRenderTargetFormat(resource_format);
    }
    xenos::DepthRenderTargetFormat GetDepthFormat() const {
      assert_true(is_depth);
      return xenos::DepthRenderTargetFormat(resource_format);
    }
  };

  // There's no strict dependency on the group size in dumping, for simplicity
  // calculations especially with resolution scaling, dividing manually (as the
  // group size is not unlimited). The only restriction is that an integer
  // multiple of it must be 80x16 samples (and no larger than that) for 32bpp,
  // or 40x16 samples for 64bpp (because only a half of the pair of tiles may
  // need to be dumped). Using 8x16 since that's 128 - the minimum required
  // group size on Vulkan, and the maximum number of lanes in a subgroup on
  // Vulkan.
  static constexpr uint32_t kDumpSamplesPerGroupX = 8;
  static constexpr uint32_t kDumpSamplesPerGroupY = 16;

  union DumpPitches {
    uint32_t pitches;
    struct {
      // Both in tiles.
      uint32_t dest_pitch : xenos::kEdramPitchTilesBits;
      uint32_t source_pitch : xenos::kEdramPitchTilesBits;
    };
    DumpPitches() : pitches(0) { static_assert_size(*this, sizeof(pitches)); }
    bool operator==(const DumpPitches& other_pitches) const {
      return pitches == other_pitches.pitches;
    }
    bool operator!=(const DumpPitches& other_pitches) const {
      return !(*this == other_pitches);
    }
  };

  union DumpOffsets {
    uint32_t offsets;
    struct {
      // May be beyond the EDRAM tile count in case of EDRAM addressing
      // wrapping, thus + 1 bit.
      uint32_t dispatch_first_tile : xenos::kEdramBaseTilesBits + 1;
      uint32_t source_base_tiles : xenos::kEdramBaseTilesBits;
    };
    DumpOffsets() : offsets(0) { static_assert_size(*this, sizeof(offsets)); }
    bool operator==(const DumpOffsets& other_offsets) const {
      return offsets == other_offsets.offsets;
    }
    bool operator!=(const DumpOffsets& other_offsets) const {
      return !(*this == other_offsets);
    }
  };

  enum DumpDescriptorSet : uint32_t {
    // Never changes. Same in both color and depth pipeline layouts, keep the
    // first for pipeline layout compatibility, to only have to set it once.
    kDumpDescriptorSetEdram,
    // One resolve may need multiple sources. Different descriptor set layouts
    // for color and depth.
    kDumpDescriptorSetSource,

    kDumpDescriptorSetCount,
  };

  enum DumpPushConstant : uint32_t {
    // May be different for different sources.
    kDumpPushConstantPitches,
    // May be changed multiple times for the same source.
    kDumpPushConstantOffsets,

    kDumpPushConstantCount,
  };

  struct DumpInvocation {
    ResolveCopyDumpRectangle rectangle;
    DumpPipelineKey pipeline_key;
    DumpInvocation(const ResolveCopyDumpRectangle& rectangle,
                   const DumpPipelineKey& pipeline_key)
        : rectangle(rectangle), pipeline_key(pipeline_key) {}
    bool operator<(const DumpInvocation& other_invocation) const {
      // Sort by the pipeline key primarily to reduce pipeline state (context)
      // switches.
      if (pipeline_key != other_invocation.pipeline_key) {
        return pipeline_key < other_invocation.pipeline_key;
      }
      assert_not_null(rectangle.render_target);
      uint32_t render_target_index =
          static_cast<const VulkanRenderTarget*>(rectangle.render_target)
              ->temporary_sort_index();
      const ResolveCopyDumpRectangle& other_rectangle =
          other_invocation.rectangle;
      uint32_t other_render_target_index =
          static_cast<const VulkanRenderTarget*>(other_rectangle.render_target)
              ->temporary_sort_index();
      if (render_target_index != other_render_target_index) {
        return render_target_index < other_render_target_index;
      }
      if (rectangle.row_first != other_rectangle.row_first) {
        return rectangle.row_first < other_rectangle.row_first;
      }
      return rectangle.row_first_start < other_rectangle.row_first_start;
    }
  };

  // Returns the framebuffer object, or VK_NULL_HANDLE if failed to create.
  const Framebuffer* GetHostRenderTargetsFramebuffer(
      RenderPassKey render_pass_key, uint32_t pitch_tiles_at_32bpp,
      const RenderTarget* const* depth_and_color_render_targets);

  VkShaderModule GetTransferShader(TransferShaderKey key);
  // With sample-rate shading, returns a pointer to one pipeline. Without
  // sample-rate shading, returns a pointer to as many pipelines as there are
  // samples. If there was a failure to create a pipeline, returns nullptr.
  VkPipeline const* GetTransferPipelines(TransferPipelineKey key);

  // Do ownership transfers for render targets - each render target / vector may
  // be null / empty in case there's nothing to do for them.
  // resolve_clear_rectangle is expected to be provided by
  // PrepareHostRenderTargetsResolveClear which should do all the needed size
  // bound checks.
  void PerformTransfersAndResolveClears(
      uint32_t render_target_count, RenderTarget* const* render_targets,
      const std::vector<Transfer>* render_target_transfers,
      const uint64_t* render_target_resolve_clear_values = nullptr,
      const Transfer::Rectangle* resolve_clear_rectangle = nullptr,
      bool in_current_render_pass = false,
      const Transfer::Rectangle* draw_overwritten_rectangle = nullptr);

  void ClearPendingDrawPassTransfers();
  void FlushPendingResolveClear(VulkanRenderTarget* rt);
  void UnregisterPendingResolveClear(VulkanRenderTarget* rt);
  void ClearPendingResolveClears();
  // Returns whether any transfers were performed.
  bool PerformPendingDepthOverwriteTransfers(
      const Transfer::Rectangle* overwritten_rectangle,
      DepthOverwriteState reject_state);
  void FlushPendingDepthOverwriteTransfers();
  bool CanQueueDrawPassTransfers(uint32_t render_target_index,
                                 RenderTarget* const* render_targets,
                                 const std::vector<Transfer>& transfers) const;
  bool BuildTransferRectanglePlans(
      RenderTargetKey dest_key, const std::vector<Transfer>& transfers,
      std::vector<TransferRectanglePlan>& transfer_rectangles_out) const;
  bool PreflightPendingDrawPassTransfers(RenderPassKey render_pass_key);
  void PreparePendingDrawPassTransferBarriers();

  VkPipeline GetDumpPipeline(DumpPipelineKey key);

  // Writes contents of host render targets within rectangles from
  // ResolveInfo::GetCopyEdramTileSpan to edram_buffer_.
  void DumpRenderTargets(uint32_t dump_base, uint32_t dump_row_length_used,
                         uint32_t dump_rows, uint32_t dump_pitch);
  void ExecutePendingDumpRectanglesToEdram(uint32_t dump_base,
                                           uint32_t dump_row_length_used,
                                           uint32_t dump_rows,
                                           uint32_t dump_pitch);

#if XE_PLATFORM_ANDROID
  enum class AndroidHaloOwnerKind {
    kUnknown,
    kPresentableColor,
    kDepthColorAliasNonPresentable,
  };

  static constexpr uint32_t kAndroidHaloShadowBaseTiles = 1350;
  static constexpr uint32_t kAndroidHaloShadowPitchTiles = 15;
  static constexpr uint32_t kAndroidHaloShadowRows = 45;
  static constexpr uint32_t kAndroidHaloShadowRowLengthTiles = 15;
  static constexpr uint32_t kAndroidHaloFrontbufferAddress = 0x03044000;
  static constexpr uint32_t kAndroidHaloShadowTileBytes =
      xenos::kEdramTileWidthSamples * xenos::kEdramTileHeightSamples *
      sizeof(uint32_t);
  static constexpr uint32_t kAndroidHaloShadowBytes =
      kAndroidHaloShadowPitchTiles * kAndroidHaloShadowRows *
      kAndroidHaloShadowTileBytes;
  static constexpr uint32_t kAndroidHaloMenuSceneBaseTiles = 675;
  static constexpr uint32_t kAndroidHaloMenuScenePitchTiles = 15;
  static constexpr uint32_t kAndroidHaloMenuSceneRows = 45;
  static constexpr uint32_t kAndroidHaloMenuSceneBytes =
      kAndroidHaloMenuScenePitchTiles * kAndroidHaloMenuSceneRows *
      kAndroidHaloShadowTileBytes;

  bool IsAndroidHaloCompatActive() const;
  static bool IsAndroidHaloShadowSpan(uint32_t base, uint32_t row_length_used,
                                      uint32_t rows, uint32_t pitch);
  static bool IsAndroidHaloPresentableColorKey(const RenderTargetKey& key);
  static bool IsAndroidHaloMsaaSceneColorKey(const RenderTargetKey& key);
  static const char* GetAndroidHaloOwnerKindName(AndroidHaloOwnerKind kind);
  void AndroidHaloNoteColorDrawTargets(
      RenderTarget* const* depth_and_color_render_targets);
  void AndroidHaloQuarantineDepthToColor(const Transfer& transfer,
                                         const RenderTargetKey& source_key,
                                         const RenderTargetKey& dest_key);
  void AndroidHaloTransitionShadowBuffer(VkPipelineStageFlags dst_stage_mask,
                                         VkAccessFlags dst_access_mask);
  void AndroidHaloTransitionMenuSceneShadowBuffer(
      VkPipelineStageFlags dst_stage_mask, VkAccessFlags dst_access_mask);
  void AndroidHaloCaptureMenuSceneShadow(uint32_t dump_base,
                                         uint32_t dump_row_length_used,
                                         uint32_t dump_rows,
                                         uint32_t dump_pitch);
  bool AndroidHaloRefreshPresentableEdramForFinalResolve(
      const draw_util::ResolveInfo& resolve_info, uint32_t dump_base,
      uint32_t dump_row_length_used, uint32_t dump_rows, uint32_t dump_pitch,
      uint32_t copy_width, uint32_t copy_height, uint32_t copy_bpp,
      const draw_util::ResolveCopyShaderConstants& copy_shader_constants);
  void AndroidHaloExecutePendingDumpRectangles(uint32_t dump_base,
                                               uint32_t dump_row_length_used,
                                               uint32_t dump_rows,
                                               uint32_t dump_pitch) {
    ExecutePendingDumpRectanglesToEdram(dump_base, dump_row_length_used,
                                        dump_rows, dump_pitch);
  }
  void AndroidHaloCapturePresentableShadow(uint32_t dump_base,
                                           uint32_t dump_row_length_used,
                                           uint32_t dump_rows,
                                           uint32_t dump_pitch);
  bool AndroidHaloMaybeOverrideEdramWithPresentableShadow(
      const draw_util::ResolveInfo& resolve_info, uint32_t dump_base,
      uint32_t dump_row_length_used, uint32_t dump_rows, uint32_t dump_pitch,
      uint32_t copy_width, uint32_t copy_height, uint32_t copy_bpp,
      const draw_util::ResolveCopyShaderConstants& copy_shader_constants);
  // dump_host_675_stats: read a center crop of the host RT image owning the
  // dump span and log HOSTDUMP_675 float stats (capped).
  void AndroidHaloMaybeLogHost675Stats(uint32_t dump_base,
                                       uint32_t dump_row_length_used,
                                       uint32_t dump_rows, uint32_t dump_pitch,
                                       uint32_t resolve_dest,
                                       uint32_t resolve_dest_fmt);
#endif

  bool gamma_render_target_as_unorm16_ = false;

  bool depth_unorm24_vulkan_format_supported_ = false;
  bool depth_float24_round_ = false;
  bool snorm16_color_attachments_supported_ = true;
  // Effective host storage selected after Vulkan format capability checks:
  // 0 = float, 1 = A2B10G10R10 UNORM, 2 = RGBA16 UNORM.
  uint32_t scaled_unorm_7e3_render_target_mode_ = 0;
  // Set around DumpRenderTargets during a resolve when the guest reads the
  // dumped span as 1x MSAA (used to collapse 4x-MSAA owner samples on
  // Android - samples-as-pixels aliasing).
  bool android_resolve_read_msaa_1x_ = false;
  // Set around DumpRenderTargets for dest 0x02354000 fmt26: prefer dumping the
  // 7e3 FLOAT RT at base 675 even if LDR currently owns the tiles.
  bool android_prefer_7e3_dump_675_ = false;
  bool android_resolve_read_64bpp_ = false;

  bool msaa_2x_attachments_supported_ = false;
  bool msaa_2x_no_attachments_supported_ = false;

  // VK_NULL_HANDLE if failed to create.
  std::unordered_map<RenderPassKey, VkRenderPass, RenderPassKey::Hasher>
      render_passes_;
  // Variants of render_passes_ not loading some attachments, keyed by
  // RenderPassKey::key | (load-skipping attachment mask << 32).
  // VK_NULL_HANDLE if failed to create.
  std::unordered_map<uint64_t, VkRenderPass> render_passes_no_load_;
  VkRenderPass GetOrCreateHostRenderTargetsRenderPass(
      RenderPassKey key, uint32_t dont_care_load_mask);

  std::unordered_map<FramebufferKey, Framebuffer, FramebufferKey::Hasher>
      framebuffers_;

  void MaybeRequestRenderTargetMemoryClear();
  VkDeviceSize render_target_memory_usage_bytes_ = 0;
  bool render_target_memory_clear_requested_ = false;

  // Set 0 - EDRAM storage buffer, set 1 - source depth sampled image (and
  // unused stencil from the transfer descriptor set), HostDepthStoreConstants
  // passed via push constants.
  VkPipelineLayout host_depth_store_pipeline_layout_ = VK_NULL_HANDLE;
  VkPipeline host_depth_store_pipelines_[size_t(xenos::MsaaSamples::k4X) + 1] =
      {};

  std::unique_ptr<ui::vulkan::VulkanUploadBufferPool>
      transfer_vertex_buffer_pool_;
  VkShaderModule transfer_passthrough_vertex_shader_ = VK_NULL_HANDLE;
  VkPipelineLayout transfer_pipeline_layouts_[size_t(
      TransferPipelineLayoutIndex::kCount)] = {};
  // VK_NULL_HANDLE if failed to create.
  std::unordered_map<TransferShaderKey, VkShaderModule,
                     TransferShaderKey::Hasher>
      transfer_shaders_;
  // With sample-rate shading, one pipeline per entry. Without sample-rate
  // shading, one pipeline per sample per entry. VK_NULL_HANDLE if failed to
  // create.
  std::unordered_map<TransferPipelineKey, std::array<VkPipeline, 4>,
                     TransferPipelineKey::Hasher>
      transfer_pipelines_;

  // vulkan_direct_rt_to_texture_blit_resolve.
  VkShaderModule direct_resolve_blit_vertex_shader_ = VK_NULL_HANDLE;
  // Set 0 - the source render target sampled image (the ownership transfer
  // source descriptor set), DirectResolveBlitConstants push constants.
  VkPipelineLayout direct_resolve_blit_pipeline_layout_ = VK_NULL_HANDLE;
  // Same, but with the depth / stencil ownership transfer source descriptor
  // set (two sampled images, only the depth one is used), for
  // DirectResolveBlitSource::kDepth.
  VkPipelineLayout direct_resolve_blit_depth_pipeline_layout_ = VK_NULL_HANDLE;
  bool direct_resolve_blit_resources_failed_ = false;
  // VK_NULL_HANDLE if failed to create.
  std::unordered_map<uint32_t, VkShaderModule> direct_resolve_blit_shaders_;
  // By (preserve << 63) | (VkFormat << 32) | DirectResolveBlitShaderKey.
  // VK_NULL_HANDLE if failed
  // to create.
  std::unordered_map<uint64_t, VkPipeline> direct_resolve_blit_pipelines_;

  VkPipelineLayout dump_pipeline_layout_color_ = VK_NULL_HANDLE;
  VkPipelineLayout dump_pipeline_layout_depth_ = VK_NULL_HANDLE;
  // Compute pipelines for copying host render target contents to the EDRAM
  // buffer. VK_NULL_HANDLE if failed to create.
  std::unordered_map<DumpPipelineKey, VkPipeline, DumpPipelineKey::Hasher>
      dump_pipelines_;

  // Temporary storage for Resolve.
  std::vector<Transfer> clear_transfers_[2];

  // Temporary storage for PerformTransfersAndResolveClears.
  std::vector<TransferInvocation> current_transfer_invocations_;
  std::array<RenderTarget*, 1 + xenos::kMaxColorRenderTargets>
      pending_draw_pass_render_targets_ = {};
  std::array<std::vector<Transfer>, 1 + xenos::kMaxColorRenderTargets>
      pending_draw_pass_transfers_;
  uint32_t pending_draw_pass_transfer_mask_ = 0;

  // vulkan_transfer_skip_overwritten_by_clear_draw.
  DepthOverwriteState next_update_depth_overwrite_state_ =
      DepthOverwriteState::kNotEvaluated;
  RenderTarget* pending_depth_overwrite_render_target_ = nullptr;
  bool pending_depth_overwrite_depth_only_ = false;
  std::vector<Transfer> pending_depth_overwrite_transfers_;
  // Temporary storage for EncodePendingDepthOverwriteTransfers.
  std::vector<Transfer> depth_overwrite_remaining_transfers_;

  // vulkan_defer_resolve_clears: render targets holding a deferred standalone
  // resolve clear waiting to merge into their next draw render pass.
  std::array<VulkanRenderTarget*, 1 + xenos::kMaxColorRenderTargets>
      last_update_vulkan_render_targets_ = {};
  std::vector<VulkanRenderTarget*> pending_resolve_clear_rts_;

  // Temporary storage for DumpRenderTargets.
  std::vector<ResolveCopyDumpRectangle> dump_rectangles_;
  std::vector<DumpInvocation> dump_invocations_;

#if XE_PLATFORM_ANDROID
  // Narrow Halo Reach fallback: if the exact 4x depth -> 1x color ownership
  // transfer at base 1350 is skipped, dump the source depth RT directly to
  // EDRAM on the next matching resolve span instead of dumping the corrupt
  // destination color RT.
  VulkanRenderTarget* android_depth_to_color_edram_fallback_source_ = nullptr;
  VulkanRenderTarget* android_halo_presentable_color_rt_ = nullptr;
  VulkanRenderTarget* android_halo_msaa_scene_color_rt_ = nullptr;

  VkDeviceMemory android_halo_present_shadow_memory_ = VK_NULL_HANDLE;
  VkBuffer android_halo_present_shadow_buffer_ = VK_NULL_HANDLE;
  VkPipelineStageFlags android_halo_present_shadow_stage_mask_ =
      VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
  VkAccessFlags android_halo_present_shadow_access_mask_ = 0;
  bool android_halo_present_shadow_valid_ = false;
  bool android_halo_reclaim_shadow_required_ = false;
  VkDeviceMemory android_halo_menu_scene_shadow_memory_ = VK_NULL_HANDLE;
  VkBuffer android_halo_menu_scene_shadow_buffer_ = VK_NULL_HANDLE;
  VkPipelineStageFlags android_halo_menu_scene_shadow_stage_mask_ =
      VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
  VkAccessFlags android_halo_menu_scene_shadow_access_mask_ = 0;
  bool android_halo_menu_scene_shadow_valid_ = false;
  uint32_t android_halo_menu_scene_shadow_capture_count_ = 0;
  AndroidHaloOwnerKind android_halo_owner_kind_ =
      AndroidHaloOwnerKind::kUnknown;
  bool android_halo_transfer_render_pass_active_ = false;
  bool android_halo_force_writer_gb_fix_ = false;
  bool android_halo_force_8888_repack_ = false;
  bool android_halo_depth_alias_quarantine_latched_ = false;
  uint32_t android_halo_depth_to_color_quarantine_count_ = 0;
  uint32_t android_halo_presentable_owner_suppressed_count_ = 0;
  uint32_t android_halo_present_shadow_update_count_ = 0;
  uint32_t android_halo_present_shadow_override_count_ = 0;
  uint32_t android_halo_direct_presentable_resolve_count_ = 0;
  uint32_t android_halo_present_shadow_skip_log_count_ = 0;
  uint64_t android_halo_cache_reclaim_generation_ = 0;
#endif

  // For pixel (fragment) shader interlock.

  VkRenderPass fsi_render_pass_ = VK_NULL_HANDLE;
  Framebuffer fsi_framebuffer_;

  VkPipelineLayout resolve_fsi_clear_pipeline_layout_ = VK_NULL_HANDLE;
  VkPipeline resolve_fsi_clear_32bpp_pipeline_ = VK_NULL_HANDLE;
  VkPipeline resolve_fsi_clear_64bpp_pipeline_ = VK_NULL_HANDLE;
};

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_VULKAN_VULKAN_RENDER_TARGET_CACHE_H_
