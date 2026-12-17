/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_VULKAN_DEFERRED_COMMAND_BUFFER_H_
#define XENIA_GPU_VULKAN_DEFERRED_COMMAND_BUFFER_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "xenia/base/assert.h"
#include "xenia/base/math.h"
#include "xenia/ui/vulkan/vulkan_api.h"

namespace xe {
namespace gpu {
namespace vulkan {

class VulkanCommandProcessor;

class DeferredCommandBuffer {
 public:
  // Cumulative host GPU work recorded by Execute, for performance summaries
  // (command processor thread only).
  struct WorkStats {
    uint64_t render_passes = 0;
    uint64_t render_pass_pixels = 0;
    uint64_t draws = 0;
    uint64_t indexed_draws = 0;
    uint64_t index_buffer_binds = 0;
    uint64_t texture_sets_written = 0;
    uint64_t texture_sets_revisited = 0;
    uint64_t dispatches = 0;
    uint64_t barriers = 0;
    uint64_t copies = 0;
    uint64_t clears = 0;
    uint64_t hoisted_uploads = 0;
    uint64_t upload_regions = 0;
    uint64_t upload_bytes = 0;
    uint64_t large_upload_bytes = 0;
    // Guest draws with memexport, their host vertices, and guest draws
    // shaded at a coarse rate (vulkan_coarse_shading).
    uint64_t memexport_draws = 0;
    uint64_t memexport_vertices = 0;
    // Memexport draws recorded with no rasterization output (rasterizer
    // discard), excluded from the render pass bounds.
    uint64_t memexport_discard_draws = 0;
    uint64_t coarse_draws = 0;
    // Draws eligible for coarse shading under vulkan_coarse_shading, even on
    // hosts without VK_KHR_fragment_shading_rate (for Odin2 Portal simulation).
    uint64_t coarse_eligible_draws = 0;
    // Shared memory Use() from draws: barrier skipped, read-after-write or
    // write-after-write hazard, write-after-read hazard, not eligible.
    uint64_t draw_use_skipped = 0;
    uint64_t draw_use_raw = 0;
    uint64_t draw_use_war = 0;
    uint64_t draw_use_ineligible = 0;
    // Resolve readback to guest memory: copies, bytes, and GPU waits.
    uint64_t readback_copies = 0;
    uint64_t readback_bytes = 0;
    uint64_t readback_waits = 0;
    uint64_t readback_gpu_copies_skipped = 0;
    uint64_t readback_gpu_bytes_skipped = 0;
    // Render pass load elision (vulkan_render_pass_load_elision), counted
    // when recorded: candidate passes begun without loading, candidate
    // passes kept loading (render area not covered by overwrites, unbounded
    // or no bounds), and passes forced not to load by the
    // vulkan_debug_force_load_dont_care diagnostic.
    uint64_t load_elided = 0;
    uint64_t load_elision_rejected = 0;
    uint64_t load_forced = 0;
  };
  static WorkStats& work_stats() {
    static WorkStats stats;
    return stats;
  }
  // GPU time from timestamps around every render pass (vulkan_gpu_timing),
  // cumulative. Passes are bucketed by draw count: 0, 1, 2-5, 6-20, 21-100,
  // >100. Glue is everything between passes (barriers, copies, dispatches).
  static constexpr size_t kGpuTimingBuckets = 6;
  struct GpuTiming {
    double total_ms = 0.0;
    double glue_ms = 0.0;
    uint64_t submissions = 0;
    double bucket_ms[kGpuTimingBuckets] = {};
    uint64_t bucket_passes[kGpuTimingBuckets] = {};
    double dispatch_ms = 0.0;
    uint64_t dispatches = 0;
    double copy_ms = 0.0;
    uint64_t copies = 0;
    // Submissions whose timestamps weren't available when their query pool
    // had to be reused (not counted in anything above).
    uint64_t dropped = 0;
  };
  static GpuTiming& gpu_timing() {
    static GpuTiming timing;
    return timing;
  }
  // Compute pipeline names for per-pipeline dispatch timing.
  static std::unordered_map<VkPipeline, std::string>& compute_pipeline_names() {
    static std::unordered_map<VkPipeline, std::string> names;
    return names;
  }
  static void NameComputePipeline(VkPipeline pipeline, std::string name) {
    if (pipeline != VK_NULL_HANDLE) {
      compute_pipeline_names()[pipeline] = std::move(name);
    }
  }
  struct DispatchTiming {
    double ms = 0.0;
    uint64_t count = 0;
    uint64_t draws = 0;
  };
  static std::unordered_map<VkRenderPass, std::string>& render_pass_names() {
    static std::unordered_map<VkRenderPass, std::string> names;
    return names;
  }
  static void NameRenderPass(VkRenderPass render_pass, std::string name) {
    if (render_pass != VK_NULL_HANDLE) {
      render_pass_names()[render_pass] = std::move(name);
    }
  }
  // Cumulative GPU time per render pass object and render area size
  // (vulkan_gpu_timing), keyed by a description string.
  static std::unordered_map<std::string, DispatchTiming>& pass_timing() {
    static std::unordered_map<std::string, DispatchTiming> timing;
    return timing;
  }
  // Cumulative GPU time per compute pipeline (vulkan_gpu_timing).
  static std::unordered_map<VkPipeline, DispatchTiming>& dispatch_timing() {
    static std::unordered_map<VkPipeline, DispatchTiming> timing;
    return timing;
  }

  // What a timed render pass was begun for (vulkan_gpu_timing). The first
  // TagRenderPassForTiming call while the pass is open decides it; passes
  // never tagged are kOther.
  enum class TimedPassCategory : uint32_t {
    kOther,
    kGuest,
    kTransfer,
    kCount,
  };
  // Render target description for transfer pass signatures: 0 means none
  // (resolve clear without a transfer).
  static uint32_t PackTimedRenderTarget(bool is_depth, uint32_t resource_format,
                                        uint32_t msaa_samples_log2,
                                        uint32_t pitch_tiles_at_32bpp,
                                        uint32_t base_tiles) {
    return (uint32_t(1) << 31) | (uint32_t(is_depth) << 30) |
           ((resource_format & 0xF) << 26) | ((msaa_samples_log2 & 0x3) << 24) |
           ((pitch_tiles_at_32bpp & 0xFF) << 16) | (base_tiles & 0xFFFF);
  }
  struct TimedRenderTarget {
    bool valid;
    bool is_depth;
    uint32_t resource_format;
    uint32_t msaa_samples;
    uint32_t pitch_tiles_at_32bpp;
    uint32_t base_tiles;
  };
  static TimedRenderTarget UnpackTimedRenderTarget(uint32_t packed) {
    TimedRenderTarget rt;
    rt.valid = (packed >> 31) != 0;
    rt.is_depth = ((packed >> 30) & 1) != 0;
    rt.resource_format = (packed >> 26) & 0xF;
    rt.msaa_samples = uint32_t(1) << ((packed >> 24) & 0x3);
    rt.pitch_tiles_at_32bpp = (packed >> 16) & 0xFF;
    rt.base_tiles = packed & 0xFFFF;
    return rt;
  }
  // Transfer pass signature: source in the high 32 bits, destination in the
  // low 32 bits, each from PackTimedRenderTarget.
  static uint64_t MakeTransferSignature(uint32_t source, uint32_t dest) {
    return (uint64_t(source) << 32) | dest;
  }
  struct CategoryTiming {
    double ms = 0.0;
    uint64_t passes = 0;
    uint64_t draws = 0;
    // kTransfer only: the passes begun for transfers that guest draws were
    // then recorded into (the same render pass and framebuffer, such as a
    // depth-only shadow map pass) - their time is mostly not transfer time.
    double shared_ms = 0.0;
    uint64_t shared_passes = 0;
    uint64_t transfer_draws = 0;
  };
  static CategoryTiming* category_timing() {
    static CategoryTiming timing[size_t(TimedPassCategory::kCount)];
    return timing;
  }
  struct TransferTiming {
    double ms = 0.0;
    uint64_t passes = 0;
    // All draws in the passes, including the guest draws continuing in them.
    uint64_t draws = 0;
    uint64_t pixels = 0;
    // Only the transfer draws, and the passes containing guest draws too.
    uint64_t transfer_draws = 0;
    double shared_ms = 0.0;
    uint64_t shared_passes = 0;
  };
  // Cumulative GPU time of transfer passes by signature.
  static std::unordered_map<uint64_t, TransferTiming>& transfer_timing() {
    static std::unordered_map<uint64_t, TransferTiming> timing;
    return timing;
  }
  // Ownership transfers by class (see vulkan_debug_skip_transfer_classes),
  // cumulative, counted when recorded (vulkan_gpu_timing).
  static constexpr size_t kTransferClassCount = 7;
  struct TransferClassCounts {
    uint64_t drawn[kTransferClassCount] = {};
    uint64_t skipped[kTransferClassCount] = {};
  };
  static TransferClassCounts& transfer_class_counts() {
    static TransferClassCounts counts;
    return counts;
  }
  struct SoloDrawKey {
    uint64_t ps_hash;
    uint64_t vs_hash;
    uint32_t width, height;
    bool operator==(const SoloDrawKey& other) const {
      return ps_hash == other.ps_hash && vs_hash == other.vs_hash &&
             width == other.width && height == other.height;
    }
    struct Hasher {
      size_t operator()(const SoloDrawKey& key) const {
        uint64_t h = key.ps_hash ^ (key.vs_hash * UINT64_C(0x9E3779B97F4A7C15));
        h ^= (uint64_t(key.width) << 32 | key.height) *
             UINT64_C(0xC2B2AE3D27D4EB4F);
        return size_t(h ^ (h >> 29));
      }
    };
  };
  // Cumulative GPU time of guest passes containing exactly one draw.
  static std::unordered_map<SoloDrawKey, DispatchTiming, SoloDrawKey::Hasher>&
  solo_draw_timing() {
    static std::unordered_map<SoloDrawKey, DispatchTiming, SoloDrawKey::Hasher>
        timing;
    return timing;
  }

  // Tags the currently open render pass for timing if it isn't tagged yet.
  // The tag is stored in the pass's own begin arguments, so it moves with
  // the pass when commands are hoisted before it.
  void TagRenderPassForTiming(TimedPassCategory category, uint64_t signature,
                              uint64_t vertex_shader_hash,
                              uint64_t pixel_shader_hash) {
    if (render_pass_args_offset_ == SIZE_MAX || hoisting_) {
      return;
    }
    auto& args = *reinterpret_cast<ArgsVkBeginRenderPass*>(
        command_stream_.data() + render_pass_args_offset_);
    if (args.timing_category != TimedPassCategory::kOther) {
      return;
    }
    args.timing_category = category;
    args.timing_signature = signature;
    args.timing_vertex_shader_hash = vertex_shader_hash;
    args.timing_pixel_shader_hash = pixel_shader_hash;
  }
  // Counts ownership transfer draws recorded into the currently open render
  // pass (vulkan_gpu_timing), so the guest draws sharing a pass begun for a
  // transfer can be told apart from the transfer draws.
  void AddRenderPassTimingTransferDraws(uint32_t count) {
    if (render_pass_args_offset_ == SIZE_MAX || hoisting_) {
      return;
    }
    auto& args = *reinterpret_cast<ArgsVkBeginRenderPass*>(
        command_stream_.data() + render_pass_args_offset_);
    args.timing_transfer_draws += count;
  }

  // Render pass load elision (vulkan_render_pass_load_elision). Makes the
  // currently open render pass a candidate for being begun with
  // no_load_render_pass instead - a variant, compatible with the recorded
  // render pass, that doesn't load its attachments. When the pass ends, the
  // variant and the shrunk render area are used only if the shrunk area is
  // fully covered by the rectangles from AddRenderPassOverwriteRect, otherwise
  // the pass is left as recorded.
  void MarkRenderPassLoadElisionCandidate(VkRenderPass no_load_render_pass) {
    if (render_pass_args_offset_ == SIZE_MAX || hoisting_ ||
        no_load_render_pass == VK_NULL_HANDLE) {
      return;
    }
    if (render_pass_no_load_ != VK_NULL_HANDLE &&
        render_pass_no_load_ != no_load_render_pass) {
      render_pass_overwrite_invalid_ = true;
    }
    render_pass_no_load_ = no_load_render_pass;
  }
  // For a load elision candidate pass: the draw or clear just recorded wrote
  // every sample and every aspect of all attachments of the pass within rect
  // without depending on their previous contents. Draws are clipped by the
  // scissor, clears are not.
  void AddRenderPassOverwriteRect(const VkRect2D& rect, bool clip_to_scissor) {
    if (render_pass_args_offset_ == SIZE_MAX || hoisting_ ||
        render_pass_no_load_ == VK_NULL_HANDLE) {
      return;
    }
    int32_t x0 = rect.offset.x, y0 = rect.offset.y;
    int32_t x1 = x0 + int32_t(rect.extent.width);
    int32_t y1 = y0 + int32_t(rect.extent.height);
    if (clip_to_scissor) {
      if (!current_scissor_valid_) {
        return;
      }
      x0 = std::max(x0, current_scissor_.offset.x);
      y0 = std::max(y0, current_scissor_.offset.y);
      x1 = std::min(x1, current_scissor_.offset.x +
                            int32_t(current_scissor_.extent.width));
      y1 = std::min(y1, current_scissor_.offset.y +
                            int32_t(current_scissor_.extent.height));
    }
    if (x1 <= x0 || y1 <= y0) {
      return;
    }
    if (render_pass_overwrite_rect_count_ >= kMaxRenderPassOverwriteRects) {
      render_pass_overwrite_invalid_ = true;
      return;
    }
    VkRect2D& overwrite_rect =
        render_pass_overwrite_rects_[render_pass_overwrite_rect_count_++];
    overwrite_rect.offset.x = x0;
    overwrite_rect.offset.y = y0;
    overwrite_rect.extent.width = uint32_t(x1 - x0);
    overwrite_rect.extent.height = uint32_t(y1 - y0);
  }
  // Diagnostic (vulkan_debug_force_load_dont_care), may produce wrong
  // results: begins the currently open render pass with no_load_render_pass,
  // which must be compatible with the recorded render pass.
  void ForceRenderPassNoLoad(VkRenderPass no_load_render_pass) {
    if (render_pass_args_offset_ == SIZE_MAX || hoisting_ ||
        no_load_render_pass == VK_NULL_HANDLE) {
      return;
    }
    VkRenderPass& render_pass =
        reinterpret_cast<ArgsVkBeginRenderPass*>(command_stream_.data() +
                                                 render_pass_args_offset_)
            ->render_pass;
    if (render_pass != no_load_render_pass) {
      render_pass = no_load_render_pass;
      ++work_stats().load_forced;
    }
  }

  // Render area shrinking (vulkan_shrink_render_area_viewport): whether
  // primitive clipping guarantees that the next draws can't produce fragments
  // outside the current viewport, so their render pass bounds may be
  // intersected with it. True after Reset; guest draws set it before drawing
  // and must restore true afterwards.
  void SetCurrentDrawClippedToViewport(bool clipped) {
    current_draw_clipped_to_viewport_ = clipped;
  }
  // Whether the next draws produce no fragments (rasterizer discard, such as
  // pure memexport draws without pixel shader, depth, stencil or occlusion
  // query), so they don't expand the render pass bounds. False after Reset;
  // guest draws set it before drawing and must restore false afterwards.
  void SetCurrentDrawRasterizerDiscard(bool discard) {
    current_draw_rasterizer_discard_ = discard;
  }

  DeferredCommandBuffer(const VulkanCommandProcessor& command_processor,
                        size_t initial_size_bytes = 1024 * 1024);

  void Reset();
  void Execute(VkCommandBuffer command_buffer);

  // Changes whenever a render pass begins or the buffer is reset.
  uint64_t render_pass_serial() const { return render_pass_serial_; }
  // Commands recorded between Begin/EndHoistBeforeRenderPass are inserted
  // before the currently open render pass instead of at the end, so work that
  // can't be done inside a render pass (copies, barriers) doesn't split it.
  // The caller must ensure the commands don't conflict with anything already
  // recorded in the pass.
  bool can_hoist_before_render_pass() const {
    return render_pass_args_offset_ != SIZE_MAX && !hoisting_;
  }
  // Queues a buffer copy to be done before the currently open render pass.
  // All copies queued for a pass are recorded when it ends, as one copy
  // command per source buffer between one pair of whole-buffer barriers on
  // dst_buffer: [before_stage_mask/access -> transfer write] and
  // [transfer write -> after_stage_mask/access]. The caller must ensure the
  // copies don't conflict with anything already recorded in the pass.
  void HoistBufferCopyBeforeRenderPass(VkBuffer src_buffer, VkBuffer dst_buffer,
                                       const VkBufferCopy& region,
                                       VkPipelineStageFlags before_stage_mask,
                                       VkAccessFlags before_access_mask,
                                       VkPipelineStageFlags after_stage_mask,
                                       VkAccessFlags after_access_mask);

  // render_pass_begin->pNext of all barriers must be null.
  void CmdVkBeginRenderPass(const VkRenderPassBeginInfo* render_pass_begin,
                            VkSubpassContents contents) {
    assert_null(render_pass_begin->pNext);
    size_t arguments_size = sizeof(ArgsVkBeginRenderPass);
    uint32_t clear_value_count = render_pass_begin->clearValueCount;
    size_t clear_values_offset = 0;
    if (clear_value_count) {
      arguments_size = xe::align(arguments_size, alignof(VkClearValue));
      clear_values_offset = arguments_size;
      arguments_size += sizeof(VkClearValue) * clear_value_count;
    }
    uint8_t* args_ptr = reinterpret_cast<uint8_t*>(
        WriteCommand(Command::kVkBeginRenderPass, arguments_size));
    auto& args = *reinterpret_cast<ArgsVkBeginRenderPass*>(args_ptr);
    args.render_pass = render_pass_begin->renderPass;
    args.framebuffer = render_pass_begin->framebuffer;
    args.render_area = render_pass_begin->renderArea;
    args.clear_value_count = clear_value_count;
    args.contents = contents;
    args.timing_category = TimedPassCategory::kOther;
    args.timing_transfer_draws = 0;
    args.timing_signature = 0;
    args.timing_vertex_shader_hash = 0;
    args.timing_pixel_shader_hash = 0;
    if (clear_value_count) {
      std::memcpy(args_ptr + clear_values_offset,
                  render_pass_begin->pClearValues,
                  sizeof(VkClearValue) * clear_value_count);
    }
    render_pass_args_offset_ =
        size_t(reinterpret_cast<uintmax_t*>(args_ptr) - command_stream_.data());
    ++render_pass_serial_;
    // Clear load ops act on the whole render area, so keep it.
    render_pass_unbounded_ = clear_value_count != 0;
    render_pass_has_bounds_ = false;
    render_pass_has_discarded_draws_ = false;
    ResetRenderPassLoadElision();
  }

  void CmdVkBindDescriptorSets(VkPipelineBindPoint pipeline_bind_point,
                               VkPipelineLayout layout, uint32_t first_set,
                               uint32_t descriptor_set_count,
                               const VkDescriptorSet* descriptor_sets,
                               uint32_t dynamic_offset_count,
                               const uint32_t* dynamic_offsets) {
    size_t arguments_size =
        xe::align(sizeof(ArgsVkBindDescriptorSets), alignof(VkDescriptorSet));
    size_t descriptor_sets_offset = arguments_size;
    arguments_size += sizeof(VkDescriptorSet) * descriptor_set_count;
    size_t dynamic_offsets_offset = 0;
    if (dynamic_offset_count) {
      arguments_size = xe::align(arguments_size, alignof(uint32_t));
      dynamic_offsets_offset = arguments_size;
      arguments_size += sizeof(uint32_t) * dynamic_offset_count;
    }
    uint8_t* args_ptr = reinterpret_cast<uint8_t*>(
        WriteCommand(Command::kVkBindDescriptorSets, arguments_size));
    auto& args = *reinterpret_cast<ArgsVkBindDescriptorSets*>(args_ptr);
    args.pipeline_bind_point = pipeline_bind_point;
    args.layout = layout;
    args.first_set = first_set;
    args.descriptor_set_count = descriptor_set_count;
    args.dynamic_offset_count = dynamic_offset_count;
    std::memcpy(args_ptr + descriptor_sets_offset, descriptor_sets,
                sizeof(VkDescriptorSet) * descriptor_set_count);
    if (dynamic_offset_count) {
      std::memcpy(args_ptr + dynamic_offsets_offset, dynamic_offsets,
                  sizeof(uint32_t) * dynamic_offset_count);
    }
  }

  // Use firstIndex to select a subrange. Successive draws often use different
  // offsets in the same shared-memory or converted index buffer. The binding
  // survives render pass and pipeline changes within this command buffer.
  uint32_t BindIndexBufferForDraw(VkBuffer buffer, VkDeviceSize offset,
                                  VkIndexType index_type,
                                  uint32_t index_count) {
    const uint32_t shift = index_type == VK_INDEX_TYPE_UINT16 ? 1 : 2;
    uint32_t first_index = 0;
    if (!(offset & ((1u << shift) - 1)) &&
        (offset >> shift) <= UINT32_MAX - index_count) {
      first_index = uint32_t(offset >> shift);
      offset = 0;
    }
    if (bound_index_buffer_.buffer != buffer ||
        bound_index_buffer_.index_type != index_type ||
        bound_index_buffer_.offset != offset) {
      bound_index_buffer_ = {buffer, offset, index_type};
      auto& args = *reinterpret_cast<ArgsVkBindIndexBuffer*>(WriteCommand(
          Command::kVkBindIndexBuffer, sizeof(ArgsVkBindIndexBuffer)));
      args = bound_index_buffer_;
    }
    return first_index;
  }

  void CmdVkBindPipeline(VkPipelineBindPoint pipeline_bind_point,
                         VkPipeline pipeline) {
    auto& args = *reinterpret_cast<ArgsVkBindPipeline*>(
        WriteCommand(Command::kVkBindPipeline, sizeof(ArgsVkBindPipeline)));
    args.pipeline_bind_point = pipeline_bind_point;
    args.pipeline = pipeline;
  }

  void CmdVkBindVertexBuffers(uint32_t first_binding, uint32_t binding_count,
                              const VkBuffer* buffers,
                              const VkDeviceSize* offsets) {
    size_t arguments_size =
        xe::align(sizeof(ArgsVkBindVertexBuffers), alignof(VkBuffer));
    size_t buffers_offset = arguments_size;
    arguments_size =
        xe::align(arguments_size + sizeof(VkBuffer) * binding_count,
                  alignof(VkDeviceSize));
    size_t offsets_offset = arguments_size;
    arguments_size += sizeof(VkDeviceSize) * binding_count;
    uint8_t* args_ptr = reinterpret_cast<uint8_t*>(
        WriteCommand(Command::kVkBindVertexBuffers, arguments_size));
    auto& args = *reinterpret_cast<ArgsVkBindVertexBuffers*>(args_ptr);
    args.first_binding = first_binding;
    args.binding_count = binding_count;
    std::memcpy(args_ptr + buffers_offset, buffers,
                sizeof(VkBuffer) * binding_count);
    std::memcpy(args_ptr + offsets_offset, offsets,
                sizeof(VkDeviceSize) * binding_count);
  }

  void CmdVkBeginQuery(VkQueryPool query_pool, uint32_t query,
                       VkQueryControlFlags flags) {
    auto& args = *reinterpret_cast<ArgsVkBeginQuery*>(
        WriteCommand(Command::kVkBeginQuery, sizeof(ArgsVkBeginQuery)));
    args.query_pool = query_pool;
    args.query = query;
    args.flags = flags;
  }

  void CmdVkEndQuery(VkQueryPool query_pool, uint32_t query) {
    auto& args = *reinterpret_cast<ArgsVkEndQuery*>(
        WriteCommand(Command::kVkEndQuery, sizeof(ArgsVkEndQuery)));
    args.query_pool = query_pool;
    args.query = query;
  }

  void CmdVkCopyQueryPoolResults(VkQueryPool query_pool, uint32_t first_query,
                                 uint32_t query_count, VkBuffer dst_buffer,
                                 VkDeviceSize dst_offset, VkDeviceSize stride,
                                 VkQueryResultFlags flags) {
    auto& args = *reinterpret_cast<ArgsVkCopyQueryPoolResults*>(WriteCommand(
        Command::kVkCopyQueryPoolResults, sizeof(ArgsVkCopyQueryPoolResults)));
    args.query_pool = query_pool;
    args.first_query = first_query;
    args.query_count = query_count;
    args.dst_buffer = dst_buffer;
    args.dst_offset = dst_offset;
    args.stride = stride;
    args.flags = flags;
  }

  void CmdVkResetQueryPool(VkQueryPool query_pool, uint32_t first_query,
                           uint32_t query_count) {
    auto& args = *reinterpret_cast<ArgsVkResetQueryPool*>(
        WriteCommand(Command::kVkResetQueryPool, sizeof(ArgsVkResetQueryPool)));
    args.query_pool = query_pool;
    args.first_query = first_query;
    args.query_count = query_count;
  }

  void CmdClearAttachmentsEmplace(uint32_t attachment_count,
                                  VkClearAttachment*& attachments_out,
                                  uint32_t rect_count,
                                  VkClearRect*& rects_out) {
    size_t arguments_size =
        xe::align(sizeof(ArgsVkClearAttachments), alignof(VkClearAttachment));
    size_t attachments_offset = arguments_size;
    arguments_size =
        xe::align(arguments_size + sizeof(VkClearAttachment) * attachment_count,
                  alignof(VkClearRect));
    size_t rects_offset = arguments_size;
    arguments_size += sizeof(VkClearRect) * rect_count;
    // Rects are filled in by the caller later, so keep the full area.
    render_pass_unbounded_ = true;
    uint8_t* args_ptr = reinterpret_cast<uint8_t*>(
        WriteCommand(Command::kVkClearAttachments, arguments_size));
    auto& args = *reinterpret_cast<ArgsVkClearAttachments*>(args_ptr);
    args.attachment_count = attachment_count;
    args.rect_count = rect_count;
    attachments_out =
        reinterpret_cast<VkClearAttachment*>(args_ptr + attachments_offset);
    rects_out = reinterpret_cast<VkClearRect*>(args_ptr + rects_offset);
  }
  void CmdVkClearAttachments(uint32_t attachment_count,
                             const VkClearAttachment* attachments,
                             uint32_t rect_count, const VkClearRect* rects) {
    // The rects are known, so the render area can still be shrunk to them
    // (CmdClearAttachmentsEmplace keeps the full area).
    bool render_pass_was_unbounded = render_pass_unbounded_;
    VkClearAttachment* attachments_arg;
    VkClearRect* rects_arg;
    CmdClearAttachmentsEmplace(attachment_count, attachments_arg, rect_count,
                               rects_arg);
    render_pass_unbounded_ = render_pass_was_unbounded;
    for (uint32_t i = 0; i < rect_count; ++i) {
      const VkRect2D& clear_rect = rects[i].rect;
      AddRectToRenderPassBounds(
          clear_rect.offset.x, clear_rect.offset.y,
          clear_rect.offset.x + int32_t(clear_rect.extent.width),
          clear_rect.offset.y + int32_t(clear_rect.extent.height));
    }
    std::memcpy(attachments_arg, attachments,
                sizeof(VkClearAttachment) * attachment_count);
    std::memcpy(rects_arg, rects, sizeof(VkClearRect) * rect_count);
  }

  VkImageSubresourceRange* CmdClearColorImageEmplace(
      VkImage image, VkImageLayout image_layout, const VkClearColorValue* color,
      uint32_t range_count) {
    const size_t header_size = xe::align(sizeof(ArgsVkClearColorImage),
                                         alignof(VkImageSubresourceRange));
    uint8_t* args_ptr = reinterpret_cast<uint8_t*>(WriteCommand(
        Command::kVkClearColorImage,
        header_size + sizeof(VkImageSubresourceRange) * range_count));
    auto& args = *reinterpret_cast<ArgsVkClearColorImage*>(args_ptr);
    args.image = image;
    args.image_layout = image_layout;
    args.color = *color;
    args.range_count = range_count;
    return reinterpret_cast<VkImageSubresourceRange*>(args_ptr + header_size);
  }
  void CmdVkClearColorImage(VkImage image, VkImageLayout image_layout,
                            const VkClearColorValue* color,
                            uint32_t range_count,
                            const VkImageSubresourceRange* ranges) {
    std::memcpy(
        CmdClearColorImageEmplace(image, image_layout, color, range_count),
        ranges, sizeof(VkImageSubresourceRange) * range_count);
  }

  VkBufferCopy* CmdCopyBufferEmplace(VkBuffer src_buffer, VkBuffer dst_buffer,
                                     uint32_t region_count) {
    const size_t header_size =
        xe::align(sizeof(ArgsVkCopyBuffer), alignof(VkBufferCopy));
    uint8_t* args_ptr = reinterpret_cast<uint8_t*>(
        WriteCommand(Command::kVkCopyBuffer,
                     header_size + sizeof(VkBufferCopy) * region_count));
    auto& args = *reinterpret_cast<ArgsVkCopyBuffer*>(args_ptr);
    args.src_buffer = src_buffer;
    args.dst_buffer = dst_buffer;
    args.region_count = region_count;
    return reinterpret_cast<VkBufferCopy*>(args_ptr + header_size);
  }
  void CmdVkCopyBuffer(VkBuffer src_buffer, VkBuffer dst_buffer,
                       uint32_t region_count, const VkBufferCopy* regions) {
    std::memcpy(CmdCopyBufferEmplace(src_buffer, dst_buffer, region_count),
                regions, sizeof(VkBufferCopy) * region_count);
  }

  VkBufferImageCopy* CmdCopyBufferToImageEmplace(VkBuffer src_buffer,
                                                 VkImage dst_image,
                                                 VkImageLayout dst_image_layout,
                                                 uint32_t region_count) {
    const size_t header_size =
        xe::align(sizeof(ArgsVkCopyBufferToImage), alignof(VkBufferImageCopy));
    uint8_t* args_ptr = reinterpret_cast<uint8_t*>(
        WriteCommand(Command::kVkCopyBufferToImage,
                     header_size + sizeof(VkBufferImageCopy) * region_count));
    auto& args = *reinterpret_cast<ArgsVkCopyBufferToImage*>(args_ptr);
    args.src_buffer = src_buffer;
    args.dst_image = dst_image;
    args.dst_image_layout = dst_image_layout;
    args.region_count = region_count;
    return reinterpret_cast<VkBufferImageCopy*>(args_ptr + header_size);
  }
  void CmdVkCopyBufferToImage(VkBuffer src_buffer, VkImage dst_image,
                              VkImageLayout dst_image_layout,
                              uint32_t region_count,
                              const VkBufferImageCopy* regions) {
    std::memcpy(CmdCopyBufferToImageEmplace(src_buffer, dst_image,
                                            dst_image_layout, region_count),
                regions, sizeof(VkBufferImageCopy) * region_count);
  }

  VkBufferImageCopy* CmdCopyImageToBufferEmplace(
      VkImage src_image, VkImageLayout src_image_layout, VkBuffer dst_buffer,
      uint32_t region_count) {
    const size_t header_size =
        xe::align(sizeof(ArgsVkCopyImageToBuffer), alignof(VkBufferImageCopy));
    uint8_t* args_ptr = reinterpret_cast<uint8_t*>(
        WriteCommand(Command::kVkCopyImageToBuffer,
                     header_size + sizeof(VkBufferImageCopy) * region_count));
    auto& args = *reinterpret_cast<ArgsVkCopyImageToBuffer*>(args_ptr);
    args.src_image = src_image;
    args.src_image_layout = src_image_layout;
    args.dst_buffer = dst_buffer;
    args.region_count = region_count;
    return reinterpret_cast<VkBufferImageCopy*>(args_ptr + header_size);
  }
  void CmdVkCopyImageToBuffer(VkImage src_image, VkImageLayout src_image_layout,
                              VkBuffer dst_buffer, uint32_t region_count,
                              const VkBufferImageCopy* regions) {
    std::memcpy(CmdCopyImageToBufferEmplace(src_image, src_image_layout,
                                            dst_buffer, region_count),
                regions, sizeof(VkBufferImageCopy) * region_count);
  }

  VkImageCopy* CmdCopyImageEmplace(VkImage src_image,
                                   VkImageLayout src_image_layout,
                                   VkImage dst_image,
                                   VkImageLayout dst_image_layout,
                                   uint32_t region_count) {
    const size_t header_size =
        xe::align(sizeof(ArgsVkCopyImage), alignof(VkImageCopy));
    uint8_t* args_ptr = reinterpret_cast<uint8_t*>(
        WriteCommand(Command::kVkCopyImage,
                     header_size + sizeof(VkImageCopy) * region_count));
    auto& args = *reinterpret_cast<ArgsVkCopyImage*>(args_ptr);
    args.src_image = src_image;
    args.src_image_layout = src_image_layout;
    args.dst_image = dst_image;
    args.dst_image_layout = dst_image_layout;
    args.region_count = region_count;
    return reinterpret_cast<VkImageCopy*>(args_ptr + header_size);
  }
  void CmdVkCopyImage(VkImage src_image, VkImageLayout src_image_layout,
                      VkImage dst_image, VkImageLayout dst_image_layout,
                      uint32_t region_count, const VkImageCopy* regions) {
    std::memcpy(CmdCopyImageEmplace(src_image, src_image_layout, dst_image,
                                    dst_image_layout, region_count),
                regions, sizeof(VkImageCopy) * region_count);
  }

  VkImageBlit* CmdBlitImageEmplace(VkImage src_image,
                                   VkImageLayout src_image_layout,
                                   VkImage dst_image,
                                   VkImageLayout dst_image_layout,
                                   uint32_t region_count, VkFilter filter) {
    const size_t header_size =
        xe::align(sizeof(ArgsVkBlitImage), alignof(VkImageBlit));
    uint8_t* args_ptr = reinterpret_cast<uint8_t*>(
        WriteCommand(Command::kVkBlitImage,
                     header_size + sizeof(VkImageBlit) * region_count));
    auto& args = *reinterpret_cast<ArgsVkBlitImage*>(args_ptr);
    args.src_image = src_image;
    args.src_image_layout = src_image_layout;
    args.dst_image = dst_image;
    args.dst_image_layout = dst_image_layout;
    args.region_count = region_count;
    args.filter = filter;
    return reinterpret_cast<VkImageBlit*>(args_ptr + header_size);
  }
  void CmdVkBlitImage(VkImage src_image, VkImageLayout src_image_layout,
                      VkImage dst_image, VkImageLayout dst_image_layout,
                      uint32_t region_count, const VkImageBlit* regions,
                      VkFilter filter) {
    std::memcpy(CmdBlitImageEmplace(src_image, src_image_layout, dst_image,
                                    dst_image_layout, region_count, filter),
                regions, sizeof(VkImageBlit) * region_count);
  }

  void CmdVkDispatch(uint32_t group_count_x, uint32_t group_count_y,
                     uint32_t group_count_z) {
    auto& args = *reinterpret_cast<ArgsVkDispatch*>(
        WriteCommand(Command::kVkDispatch, sizeof(ArgsVkDispatch)));
    args.group_count_x = group_count_x;
    args.group_count_y = group_count_y;
    args.group_count_z = group_count_z;
  }

  void CmdVkDraw(uint32_t vertex_count, uint32_t instance_count,
                 uint32_t first_vertex, uint32_t first_instance) {
    AddDrawToRenderPassBounds();
    auto& args = *reinterpret_cast<ArgsVkDraw*>(
        WriteCommand(Command::kVkDraw, sizeof(ArgsVkDraw)));
    args.vertex_count = vertex_count;
    args.instance_count = instance_count;
    args.first_vertex = first_vertex;
    args.first_instance = first_instance;
  }

  void CmdVkDrawIndexed(uint32_t index_count, uint32_t instance_count,
                        uint32_t first_index, int32_t vertex_offset,
                        uint32_t first_instance) {
    AddDrawToRenderPassBounds();
    auto& args = *reinterpret_cast<ArgsVkDrawIndexed*>(
        WriteCommand(Command::kVkDrawIndexed, sizeof(ArgsVkDrawIndexed)));
    args.index_count = index_count;
    args.instance_count = instance_count;
    args.first_index = first_index;
    args.vertex_offset = vertex_offset;
    args.first_instance = first_instance;
  }

  void CmdVkEndRenderPass() {
    FlushHoistedBufferCopies();
    ShrinkRenderPassArea();
    WriteCommand(Command::kVkEndRenderPass, 0);
  }

  // Dynamic rendering (VK_KHR_dynamic_rendering / Vulkan 1.3)
  // Simpler than CmdVkBeginRenderPass - doesn't need
  // VkRenderPass/VkFramebuffer.
  void CmdVkBeginRendering(const VkRenderingInfo* rendering_info);
  void CmdVkEndRendering() { WriteCommand(Command::kVkEndRendering, 0); }

  // pNext of all barriers must be null.
  void CmdVkPipelineBarrier(VkPipelineStageFlags src_stage_mask,
                            VkPipelineStageFlags dst_stage_mask,
                            VkDependencyFlags dependency_flags,
                            uint32_t memory_barrier_count,
                            const VkMemoryBarrier* memory_barriers,
                            uint32_t buffer_memory_barrier_count,
                            const VkBufferMemoryBarrier* buffer_memory_barriers,
                            uint32_t image_memory_barrier_count,
                            const VkImageMemoryBarrier* image_memory_barriers);

  void CmdVkPushConstants(VkPipelineLayout layout,
                          VkShaderStageFlags stage_flags, uint32_t offset,
                          uint32_t size, const void* values) {
    uint8_t* args_ptr = reinterpret_cast<uint8_t*>(WriteCommand(
        Command::kVkPushConstants, sizeof(ArgsVkPushConstants) + size));
    auto& args = *reinterpret_cast<ArgsVkPushConstants*>(args_ptr);
    args.layout = layout;
    args.stage_flags = stage_flags;
    args.offset = offset;
    args.size = size;
    std::memcpy(args_ptr + sizeof(ArgsVkPushConstants), values, size);
  }

  void CmdVkSetBlendConstants(const float* blend_constants) {
    auto& args = *reinterpret_cast<ArgsVkSetBlendConstants*>(WriteCommand(
        Command::kVkSetBlendConstants, sizeof(ArgsVkSetBlendConstants)));
    std::memcpy(args.blend_constants, blend_constants, sizeof(float) * 4);
  }

  void CmdVkSetDepthBias(float depth_bias_constant_factor,
                         float depth_bias_clamp,
                         float depth_bias_slope_factor) {
    auto& args = *reinterpret_cast<ArgsVkSetDepthBias*>(
        WriteCommand(Command::kVkSetDepthBias, sizeof(ArgsVkSetDepthBias)));
    args.depth_bias_constant_factor = depth_bias_constant_factor;
    args.depth_bias_clamp = depth_bias_clamp;
    args.depth_bias_slope_factor = depth_bias_slope_factor;
  }

  void CmdVkSetScissor(uint32_t first_scissor, uint32_t scissor_count,
                       const VkRect2D* scissors) {
    constexpr size_t header_size =
        xe::align(sizeof(ArgsVkSetScissor), alignof(VkRect2D));
    uint8_t* args_ptr = reinterpret_cast<uint8_t*>(
        WriteCommand(Command::kVkSetScissor,
                     header_size + sizeof(VkRect2D) * scissor_count));
    auto& args = *reinterpret_cast<ArgsVkSetScissor*>(args_ptr);
    args.first_scissor = first_scissor;
    args.scissor_count = scissor_count;
    if (first_scissor == 0 && scissor_count) {
      current_scissor_ = scissors[0];
      current_scissor_valid_ = true;
    }
    std::memcpy(args_ptr + header_size, scissors,
                sizeof(VkRect2D) * scissor_count);
  }

  void CmdVkSetStencilCompareMask(VkStencilFaceFlags face_mask,
                                  uint32_t compare_mask) {
    auto& args = *reinterpret_cast<ArgsSetStencilMaskReference*>(
        WriteCommand(Command::kVkSetStencilCompareMask,
                     sizeof(ArgsSetStencilMaskReference)));
    args.face_mask = face_mask;
    args.mask_reference = compare_mask;
  }

  // VK_KHR_fragment_shading_rate (vulkan_coarse_shading). Combiner ops are
  // always KEEP.
  void CmdVkSetFragmentShadingRate(uint32_t width, uint32_t height) {
    auto& args = *reinterpret_cast<ArgsSetFragmentShadingRate*>(WriteCommand(
        Command::kVkSetFragmentShadingRate,
        sizeof(ArgsSetFragmentShadingRate)));
    args.width = width;
    args.height = height;
  }

  void CmdVkSetStencilReference(VkStencilFaceFlags face_mask,
                                uint32_t reference) {
    auto& args = *reinterpret_cast<ArgsSetStencilMaskReference*>(WriteCommand(
        Command::kVkSetStencilReference, sizeof(ArgsSetStencilMaskReference)));
    args.face_mask = face_mask;
    args.mask_reference = reference;
  }

  void CmdVkSetStencilWriteMask(VkStencilFaceFlags face_mask,
                                uint32_t write_mask) {
    auto& args = *reinterpret_cast<ArgsSetStencilMaskReference*>(WriteCommand(
        Command::kVkSetStencilWriteMask, sizeof(ArgsSetStencilMaskReference)));
    args.face_mask = face_mask;
    args.mask_reference = write_mask;
  }

  void CmdVkSetViewport(uint32_t first_viewport, uint32_t viewport_count,
                        const VkViewport* viewports) {
    constexpr size_t header_size =
        xe::align(sizeof(ArgsVkSetViewport), alignof(VkViewport));
    uint8_t* args_ptr = reinterpret_cast<uint8_t*>(
        WriteCommand(Command::kVkSetViewport,
                     header_size + sizeof(VkViewport) * viewport_count));
    auto& args = *reinterpret_cast<ArgsVkSetViewport*>(args_ptr);
    args.first_viewport = first_viewport;
    args.viewport_count = viewport_count;
    if (first_viewport == 0 && viewport_count) {
      UpdateCurrentViewportBounds(viewports[0]);
    }
    std::memcpy(args_ptr + header_size, viewports,
                sizeof(VkViewport) * viewport_count);
  }

  // Debug marker support for RenderDoc/debug tools annotation.
  void CmdVkBeginDebugUtilsLabelEXT(const char* label_name) {
    size_t label_len = std::strlen(label_name);
    uint8_t* args_ptr = reinterpret_cast<uint8_t*>(
        WriteCommand(Command::kVkBeginDebugUtilsLabelEXT,
                     sizeof(ArgsVkDebugUtilsLabel) + label_len + 1));
    auto& args = *reinterpret_cast<ArgsVkDebugUtilsLabel*>(args_ptr);
    args.label_length = static_cast<uint32_t>(label_len);
    std::memcpy(args_ptr + sizeof(ArgsVkDebugUtilsLabel), label_name,
                label_len + 1);
  }

  void CmdVkEndDebugUtilsLabelEXT() {
    WriteCommand(Command::kVkEndDebugUtilsLabelEXT, 0);
  }

  void CmdVkInsertDebugUtilsLabelEXT(const char* label_name) {
    size_t label_len = std::strlen(label_name);
    uint8_t* args_ptr = reinterpret_cast<uint8_t*>(
        WriteCommand(Command::kVkInsertDebugUtilsLabelEXT,
                     sizeof(ArgsVkDebugUtilsLabel) + label_len + 1));
    auto& args = *reinterpret_cast<ArgsVkDebugUtilsLabel*>(args_ptr);
    args.label_length = static_cast<uint32_t>(label_len);
    std::memcpy(args_ptr + sizeof(ArgsVkDebugUtilsLabel), label_name,
                label_len + 1);
  }

 private:
  // Render area shrinking (vulkan_shrink_render_area): all host render passes
  // load and store their attachments, so the render area can be reduced to
  // the union of the draw scissors without changing results. On tiled GPUs
  // this skips loading and storing the unused part of each render target.
  // With vulkan_shrink_render_area_viewport, the scissor of draws clipped to
  // the viewport is also intersected with the viewport.
  void AddDrawToRenderPassBounds();
  void UpdateCurrentViewportBounds(const VkViewport& viewport) {
    float vx0 = std::min(viewport.x, viewport.x + viewport.width);
    float vx1 = std::max(viewport.x, viewport.x + viewport.width);
    float vy0 = std::min(viewport.y, viewport.y + viewport.height);
    float vy1 = std::max(viewport.y, viewport.y + viewport.height);
    if (!std::isfinite(vx0) || !std::isfinite(vx1) || !std::isfinite(vy0) ||
        !std::isfinite(vy1)) {
      current_viewport_valid_ = false;
      return;
    }
    // Clamp before converting to avoid overflow, far outside any
    // framebuffer.
    constexpr float kViewportBoundLimit = float(1 << 30);
    auto to_bound = [&](float value, bool round_up) -> int32_t {
      value = round_up ? std::ceil(value) : std::floor(value);
      return int32_t(
          std::min(std::max(value, -kViewportBoundLimit), kViewportBoundLimit));
    };
    current_viewport_bounds_[0] = to_bound(vx0, false);
    current_viewport_bounds_[1] = to_bound(vy0, false);
    current_viewport_bounds_[2] = to_bound(vx1, true);
    current_viewport_bounds_[3] = to_bound(vy1, true);
    current_viewport_valid_ = true;
  }
  void AddRectToRenderPassBounds(int32_t x0, int32_t y0, int32_t x1,
                                 int32_t y1) {
    if (render_pass_args_offset_ == SIZE_MAX || render_pass_unbounded_) {
      return;
    }
    if (!render_pass_has_bounds_) {
      render_pass_bounds_[0] = x0;
      render_pass_bounds_[1] = y0;
      render_pass_bounds_[2] = x1;
      render_pass_bounds_[3] = y1;
      render_pass_has_bounds_ = true;
    } else {
      render_pass_bounds_[0] = std::min(render_pass_bounds_[0], x0);
      render_pass_bounds_[1] = std::min(render_pass_bounds_[1], y0);
      render_pass_bounds_[2] = std::max(render_pass_bounds_[2], x1);
      render_pass_bounds_[3] = std::max(render_pass_bounds_[3], y1);
    }
  }
  void ShrinkRenderPassArea();
  size_t render_pass_args_offset_ = SIZE_MAX;
  uint64_t render_pass_serial_ = 0;
  bool hoisting_ = false;
  std::vector<uintmax_t> hoist_saved_stream_;
  struct HoistedBufferCopy {
    VkBuffer src_buffer;
    VkBufferCopy region;
  };
  std::vector<HoistedBufferCopy> hoisted_copies_;
  std::vector<VkBufferCopy> hoisted_copy_regions_;
  VkBuffer hoisted_copies_dst_buffer_ = VK_NULL_HANDLE;
  VkPipelineStageFlags hoisted_before_stage_mask_ = 0;
  VkAccessFlags hoisted_before_access_mask_ = 0;
  VkPipelineStageFlags hoisted_after_stage_mask_ = 0;
  VkAccessFlags hoisted_after_access_mask_ = 0;
  void FlushHoistedBufferCopies();
  bool render_pass_unbounded_ = false;
  bool render_pass_has_bounds_ = false;
  // Whether rasterizer discard draws were recorded in the current pass (if
  // they are the only content, the render area can be minimal).
  bool render_pass_has_discarded_draws_ = false;
  int32_t render_pass_bounds_[4] = {};
  // Render pass load elision state for the currently open pass.
  void ResetRenderPassLoadElision() {
    render_pass_no_load_ = VK_NULL_HANDLE;
    render_pass_overwrite_rect_count_ = 0;
    render_pass_overwrite_invalid_ = false;
  }
  static constexpr uint32_t kMaxRenderPassOverwriteRects = 64;
  VkRenderPass render_pass_no_load_ = VK_NULL_HANDLE;
  uint32_t render_pass_overwrite_rect_count_ = 0;
  bool render_pass_overwrite_invalid_ = false;
  VkRect2D render_pass_overwrite_rects_[kMaxRenderPassOverwriteRects];
  VkRect2D current_scissor_ = {};
  bool current_scissor_valid_ = false;
  // Bounding rectangle of viewport 0 in framebuffer pixels: x0, y0, x1, y1.
  int32_t current_viewport_bounds_[4] = {};
  bool current_viewport_valid_ = false;
  bool current_draw_clipped_to_viewport_ = true;
  bool current_draw_rasterizer_discard_ = false;

  enum class Command {
    kVkBeginRenderPass,
    kVkBindDescriptorSets,
    kVkBindIndexBuffer,
    kVkBindPipeline,
    kVkBindVertexBuffers,
    kVkBeginQuery,
    kVkEndQuery,
    kVkCopyQueryPoolResults,
    kVkResetQueryPool,
    kVkClearAttachments,
    kVkClearColorImage,
    kVkCopyBuffer,
    kVkCopyBufferToImage,
    kVkCopyImageToBuffer,
    kVkCopyImage,
    kVkBlitImage,
    kVkDispatch,
    kVkDraw,
    kVkDrawIndexed,
    kVkEndRenderPass,
    kVkBeginRendering,
    kVkEndRendering,
    kVkPipelineBarrier,
    kVkPushConstants,
    kVkSetBlendConstants,
    kVkSetDepthBias,
    kVkSetScissor,
    kVkSetStencilCompareMask,
    kVkSetStencilReference,
    kVkSetStencilWriteMask,
    kVkSetFragmentShadingRate,
    kVkSetViewport,
    kVkBeginDebugUtilsLabelEXT,
    kVkEndDebugUtilsLabelEXT,
    kVkInsertDebugUtilsLabelEXT,
  };

  struct CommandHeader {
    Command command;
    uint32_t arguments_size_elements;
  };
  static constexpr size_t kCommandHeaderSizeElements =
      (sizeof(CommandHeader) + sizeof(uintmax_t) - 1) / sizeof(uintmax_t);

  struct ArgsVkBeginRenderPass {
    VkRenderPass render_pass;
    VkFramebuffer framebuffer;
    VkRect2D render_area;
    uint32_t clear_value_count;
    VkSubpassContents contents;
    // Set by TagRenderPassForTiming, only read by GPU timing.
    TimedPassCategory timing_category;
    // Set by AddRenderPassTimingTransferDraws.
    uint32_t timing_transfer_draws;
    uint64_t timing_signature;
    uint64_t timing_vertex_shader_hash;
    uint64_t timing_pixel_shader_hash;
    // Followed by aligned optional VkClearValue[].
    static_assert(alignof(VkClearValue) <= alignof(uintmax_t));
  };

  // For VK_KHR_dynamic_rendering / Vulkan 1.3.
  struct ArgsVkBeginRendering {
    VkRenderingFlags flags;
    VkRect2D render_area;
    uint32_t layer_count;
    uint32_t view_mask;
    uint32_t color_attachment_count;
    bool has_depth_attachment;
    bool has_stencil_attachment;
    // Followed by:
    // - VkRenderingAttachmentInfo[color_attachment_count] for color attachments
    // - VkRenderingAttachmentInfo for depth (if has_depth_attachment)
    // - VkRenderingAttachmentInfo for stencil (if has_stencil_attachment)
    static_assert(alignof(VkRenderingAttachmentInfo) <= alignof(uintmax_t));
  };

  struct ArgsVkBindDescriptorSets {
    VkPipelineBindPoint pipeline_bind_point;
    VkPipelineLayout layout;
    uint32_t first_set;
    uint32_t descriptor_set_count;
    uint32_t dynamic_offset_count;
    // Followed by aligned VkDescriptorSet[], optional uint32_t[].
    static_assert(alignof(VkDescriptorSet) <= alignof(uintmax_t));
  };

  struct ArgsVkBindIndexBuffer {
    VkBuffer buffer;
    VkDeviceSize offset;
    VkIndexType index_type;
  };

  struct ArgsVkBindPipeline {
    VkPipelineBindPoint pipeline_bind_point;
    VkPipeline pipeline;
  };

  struct ArgsVkBindVertexBuffers {
    uint32_t first_binding;
    uint32_t binding_count;
    // Followed by aligned VkBuffer[], VkDeviceSize[].
    static_assert(alignof(VkBuffer) <= alignof(uintmax_t));
    static_assert(alignof(VkDeviceSize) <= alignof(uintmax_t));
  };

  struct ArgsVkBeginQuery {
    VkQueryPool query_pool;
    uint32_t query;
    VkQueryControlFlags flags;
  };

  struct ArgsVkEndQuery {
    VkQueryPool query_pool;
    uint32_t query;
  };

  struct ArgsVkCopyQueryPoolResults {
    VkQueryPool query_pool;
    uint32_t first_query;
    uint32_t query_count;
    VkBuffer dst_buffer;
    VkDeviceSize dst_offset;
    VkDeviceSize stride;
    VkQueryResultFlags flags;
  };

  struct ArgsVkResetQueryPool {
    VkQueryPool query_pool;
    uint32_t first_query;
    uint32_t query_count;
  };

  struct ArgsVkClearAttachments {
    uint32_t attachment_count;
    uint32_t rect_count;
    // Followed by aligned VkClearAttachment[], VkClearRect[].
    static_assert(alignof(VkClearAttachment) <= alignof(uintmax_t));
    static_assert(alignof(VkClearRect) <= alignof(uintmax_t));
  };

  struct ArgsVkClearColorImage {
    VkImage image;
    VkImageLayout image_layout;
    VkClearColorValue color;
    uint32_t range_count;
    // Followed by aligned VkImageSubresourceRange[].
    static_assert(alignof(VkImageSubresourceRange) <= alignof(uintmax_t));
  };

  struct ArgsVkCopyBuffer {
    VkBuffer src_buffer;
    VkBuffer dst_buffer;
    uint32_t region_count;
    // Followed by aligned VkBufferCopy[].
    static_assert(alignof(VkBufferCopy) <= alignof(uintmax_t));
  };

  struct ArgsVkCopyBufferToImage {
    VkBuffer src_buffer;
    VkImage dst_image;
    VkImageLayout dst_image_layout;
    uint32_t region_count;
    // Followed by aligned VkBufferImageCopy[].
    static_assert(alignof(VkBufferImageCopy) <= alignof(uintmax_t));
  };

  struct ArgsVkCopyImageToBuffer {
    VkImage src_image;
    VkImageLayout src_image_layout;
    VkBuffer dst_buffer;
    uint32_t region_count;
    // Followed by aligned VkBufferImageCopy[].
    static_assert(alignof(VkBufferImageCopy) <= alignof(uintmax_t));
  };

  struct ArgsVkCopyImage {
    VkImage src_image;
    VkImageLayout src_image_layout;
    VkImage dst_image;
    VkImageLayout dst_image_layout;
    uint32_t region_count;
    // Followed by aligned VkImageCopy[].
    static_assert(alignof(VkImageCopy) <= alignof(uintmax_t));
  };

  struct ArgsVkBlitImage {
    VkImage src_image;
    VkImageLayout src_image_layout;
    VkImage dst_image;
    VkImageLayout dst_image_layout;
    uint32_t region_count;
    VkFilter filter;
    // Followed by aligned VkImageBlit[].
    static_assert(alignof(VkImageBlit) <= alignof(uintmax_t));
  };

  struct ArgsVkDispatch {
    uint32_t group_count_x;
    uint32_t group_count_y;
    uint32_t group_count_z;
  };

  struct ArgsVkDraw {
    uint32_t vertex_count;
    uint32_t instance_count;
    uint32_t first_vertex;
    uint32_t first_instance;
  };

  struct ArgsVkDrawIndexed {
    uint32_t index_count;
    uint32_t instance_count;
    uint32_t first_index;
    int32_t vertex_offset;
    uint32_t first_instance;
  };

  struct ArgsVkPipelineBarrier {
    VkPipelineStageFlags src_stage_mask;
    VkPipelineStageFlags dst_stage_mask;
    VkDependencyFlags dependency_flags;
    uint32_t memory_barrier_count;
    uint32_t buffer_memory_barrier_count;
    uint32_t image_memory_barrier_count;
    // Followed by aligned optional VkMemoryBarrier[],
    // optional VkBufferMemoryBarrier[], optional VkImageMemoryBarrier[].
    static_assert(alignof(VkMemoryBarrier) <= alignof(uintmax_t));
    static_assert(alignof(VkBufferMemoryBarrier) <= alignof(uintmax_t));
    static_assert(alignof(VkImageMemoryBarrier) <= alignof(uintmax_t));
  };

  struct ArgsVkPushConstants {
    VkPipelineLayout layout;
    VkShaderStageFlags stage_flags;
    uint32_t offset;
    uint32_t size;
    // Followed by `size` bytes of values.
  };

  struct ArgsVkSetBlendConstants {
    float blend_constants[4];
  };

  struct ArgsVkSetDepthBias {
    float depth_bias_constant_factor;
    float depth_bias_clamp;
    float depth_bias_slope_factor;
  };

  struct ArgsVkSetScissor {
    uint32_t first_scissor;
    uint32_t scissor_count;
    // Followed by aligned VkRect2D[].
    static_assert(alignof(VkRect2D) <= alignof(uintmax_t));
  };

  struct ArgsSetStencilMaskReference {
    VkStencilFaceFlags face_mask;
    uint32_t mask_reference;
  };

  struct ArgsSetFragmentShadingRate {
    uint32_t width;
    uint32_t height;
  };

  struct ArgsVkSetViewport {
    uint32_t first_viewport;
    uint32_t viewport_count;
    // Followed by aligned VkViewport[].
    static_assert(alignof(VkViewport) <= alignof(uintmax_t));
  };

  struct ArgsVkDebugUtilsLabel {
    uint32_t label_length;
    // Followed by null-terminated label string.
  };

  void* WriteCommand(Command command, size_t arguments_size_bytes);

  const VulkanCommandProcessor& command_processor_;

  // Must exceed the submissions the CPU can be ahead of the GPU by
  // (kMaxFramesInFlight frames, each possibly with several submissions), or
  // results aren't available yet when a pool is reused. Slots are also
  // collected as soon as their submission is known to be completed.
  static constexpr uint32_t kGpuTimingRing = 16;
  static constexpr uint32_t kGpuTimingMaxQueries = 4096;
  VkQueryPool gpu_timing_pools_[kGpuTimingRing] = {};
  uint32_t gpu_timing_query_counts_[kGpuTimingRing] = {};
  uint64_t gpu_timing_submissions_[kGpuTimingRing] = {};
  // Timed segments in query order: draw count for render passes, or
  // kGpuTimingSegmentDispatch / kGpuTimingSegmentCopy.
  static constexpr uint32_t kGpuTimingSegmentDispatch = UINT32_MAX;
  static constexpr uint32_t kGpuTimingSegmentCopy = UINT32_MAX - 1;
  std::vector<uint32_t> gpu_timing_pass_draws_[kGpuTimingRing];
  // Compute pipeline of each dispatch segment, in order.
  std::vector<VkPipeline> gpu_timing_dispatch_pipelines_[kGpuTimingRing];
  struct TimedPass {
    VkRenderPass render_pass;
    uint32_t width, height;
    TimedPassCategory category;
    uint64_t signature;
    uint64_t vertex_shader_hash;
    uint64_t pixel_shader_hash;
    uint32_t transfer_draws;
  };
  std::vector<TimedPass> gpu_timing_passes_[kGpuTimingRing];
  uint32_t gpu_timing_ring_index_ = 0;
  double gpu_timing_period_ns_ = 0.0;
  // Returns false if the results are not available yet and the slot is still
  // pending (only if !reusing - when reusing, they're dropped instead).
  bool CollectGpuTiming(uint32_t slot, bool reusing);

  // uintmax_t to ensure uint64_t and pointer alignment of all structures.
  std::vector<uintmax_t> command_stream_;
  ArgsVkBindIndexBuffer bound_index_buffer_ = {};
};

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_VULKAN_DEFERRED_COMMAND_BUFFER_H_
