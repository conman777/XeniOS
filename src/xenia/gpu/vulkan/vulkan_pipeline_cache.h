/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_VULKAN_VULKAN_PIPELINE_STATE_CACHE_H_
#define XENIA_GPU_VULKAN_VULKAN_PIPELINE_STATE_CACHE_H_

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <set>
#include <shared_mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "xenia/base/hash.h"
#include "xenia/base/platform.h"
#include "xenia/base/threading.h"
#include "xenia/base/xxhash.h"
#include "xenia/gpu/primitive_processor.h"
#include "xenia/gpu/register_file.h"
#include "xenia/gpu/registers.h"
#include "xenia/gpu/shader_storage.h"
#include "xenia/gpu/spirv_shader_translator.h"
#include "xenia/gpu/vulkan/vulkan_render_target_cache.h"
#include "xenia/gpu/vulkan/vulkan_shader.h"
#include "xenia/gpu/xenos.h"
#include "xenia/ui/vulkan/vulkan_api.h"

namespace xe {
namespace ui {
namespace vulkan {
class SpirvToolsContext;
}  // namespace vulkan
}  // namespace ui
namespace gpu {
namespace vulkan {

class VulkanCommandProcessor;

// TODO(Triang3l): Create a common base for both the Vulkan and the Direct3D
// implementations.
class VulkanPipelineCache {
 public:
  class PipelineLayoutProvider {
   public:
    virtual ~PipelineLayoutProvider() {}
    virtual VkPipelineLayout GetPipelineLayout() const = 0;

   protected:
    PipelineLayoutProvider() = default;
  };

  struct Pipeline {
    std::atomic<VkPipeline> pipeline{VK_NULL_HANDLE};
    // The layouts are owned by the VulkanCommandProcessor, and must not be
    // destroyed by it while the pipeline cache is active.
    const PipelineLayoutProvider* pipeline_layout;

    // Placeholder pipeline support for reduced stutter.
    // When true, the current pipeline uses a placeholder pixel shader and
    // the real pipeline is being compiled in the background.
    std::atomic<bool> is_placeholder{false};

    // True while a creation request for this pipeline sits in the creation
    // queue or is being compiled by a worker. Guards against permanently-null
    // placeholders when a request had to be dropped because the creation queue
    // was full - the next draw of this state re-queues it once there is room.
    std::atomic<bool> creation_queued{false};
    // A driver/translation failure must not be compiled again on every draw.
    std::atomic<bool> creation_failed{false};

    // Monotonically increasing command-processor usage stamp. Pipelines loaded
    // speculatively from storage remain at zero until a guest draw uses them,
    // making them the first candidates for memory-pressure eviction.
    uint64_t last_used_sequence = 0;

    Pipeline(const PipelineLayoutProvider* pipeline_layout_provider)
        : pipeline_layout(pipeline_layout_provider) {}

    // Copy constructor needed for unordered_map
    Pipeline(const Pipeline& other)
        : pipeline(other.pipeline.load(std::memory_order_acquire)),
          pipeline_layout(other.pipeline_layout),
          is_placeholder(other.is_placeholder.load(std::memory_order_acquire)),
          creation_queued(false),
          creation_failed(other.creation_failed.load(std::memory_order_acquire)),
          last_used_sequence(other.last_used_sequence) {
    }

    // Move constructor
    Pipeline(Pipeline&& other) noexcept
        : pipeline(other.pipeline.load(std::memory_order_acquire)),
          pipeline_layout(other.pipeline_layout),
          is_placeholder(other.is_placeholder.load(std::memory_order_acquire)),
          creation_queued(
              other.creation_queued.load(std::memory_order_acquire)),
          creation_failed(other.creation_failed.load(std::memory_order_acquire)),
          last_used_sequence(other.last_used_sequence) {
    }

    // Deleted copy assignment to prevent accidental copying
    Pipeline& operator=(const Pipeline&) = delete;

    // Deleted move assignment
    Pipeline& operator=(Pipeline&&) = delete;
  };

  static constexpr size_t kLayoutUIDEmpty = 0;

  VulkanPipelineCache(VulkanCommandProcessor& command_processor,
                      const RegisterFile& register_file,
                      VulkanRenderTargetCache& render_target_cache,
                      VkShaderStageFlags guest_shader_vertex_stages);
  ~VulkanPipelineCache();

  bool Initialize();
  void Shutdown();

  // Shader and pipeline storage.
  void InitializeShaderStorage(
      const std::filesystem::path& cache_root, uint32_t title_id, bool blocking,
      std::function<void()> completion_callback = nullptr);
  void ShutdownShaderStorage();

  // Non-blocking reclamation after the command processor's completion
  // timeline has been refreshed.
  void CompletedSubmissionUpdated();
  size_t deferred_pipeline_count();
  // Flushes shader/pipeline storage and wakes creation threads. Does not wait
  // for compiles — placeholders keep the frame loop moving (D3D12 behavior).
  void EndSubmission();


  // vulkan_memexport_rasterizer_discard is not applied while a guest
  // occlusion query is active, as the host query would not count the samples.
  // Must be called by the command processor when beginning and ending a guest
  // occlusion query.
  void SetGuestOcclusionQueryActive(bool active) {
    guest_occlusion_query_active_ = active;
  }

  void BeginPostRestoreWarmup();
  void EndPostRestoreWarmup();
  void ClearCache();
  // Evicts the least recently used guest pipelines until no more than
  // max_pipeline_count remain. If requested, the driver compiler cache is
  // reset even when the guest pipeline count is already within the limit.
  // The caller must idle the GPU queue first.
  // protect_recent: skip placeholders, in-flight compiles, and pipelines used
  // in the last 1024 ConfigurePipeline calls so a flyover growth spike cannot
  // evict the working set (t160). Emergency reclaim passes false.
  size_t TrimCache(size_t max_pipeline_count, bool reset_driver_cache,
                   bool protect_recent = true);
  // Removes old entries after a submission and defers VkPipeline destruction
  // until that submission completes, avoiding an idle wait on the hot path.
  size_t TrimCacheAfterSubmission(size_t max_pipeline_count,
                                  uint64_t submission_index);
  size_t pipeline_count() const { return pipelines_.size(); }
  bool IsCreatingPipelines();
  struct CreationStats {
    size_t live = 0;
    size_t placeholders = 0;
    size_t null_handles = 0;
    size_t queued = 0;
    size_t busy = 0;
    size_t deferred = 0;
    size_t warmup_remaining = 0;
  };
  // Command-processor thread only. Iterates pipelines_ plus the creation and
  // deferred-destroy queues so SwapSummary can show compile backlog without
  // waiting on workers.
  CreationStats GetCreationStats();
  // Only the creation queue fields (queued, busy) - lock-free, cheap enough
  // per draw, unlike GetCreationStats, which walks every pipeline. The two
  // fields are read separately, so they're a heuristic snapshot, but a request
  // moving from the queue to a worker is never observed as neither queued nor
  // busy.
  CreationStats GetCreationQueueStats();
  // Logs what the live pipeline set is actually made of: how many distinct
  // shader programs it represents, and which PipelineDescription state fields
  // are multiplying those programs into separate pipelines. Gated on the
  // log_pipeline_key_census experiment key; safe to call from the command
  // processor thread only.
  void LogPipelineKeyCensus(const char* reason);
  // Blocks until no creation thread is running or has queued work. Callers that
  // are about to destroy anything a queued creation request still holds by raw
  // handle - render passes and pipeline layouts as well as entries in
  // pipelines_ - must call this first, otherwise the worker hands a freed
  // handle to vkCreateGraphicsPipelines and the driver faults inside it. No-op
  // when creation is synchronous, since then creation cannot outlive the draw.
  void DrainCreationThreads();

  VulkanShader* LoadShader(xenos::ShaderType shader_type,
                           const uint32_t* host_address, uint32_t dword_count);
  // Analyze shader microcode on the translator thread.
  void AnalyzeShaderUcode(Shader& shader) {
    shader.AnalyzeUcode(ucode_disasm_buffer_);
  }

  // Retrieves the shader modification for the current state. The shader must
  // have microcode analyzed.
  SpirvShaderTranslator::Modification GetCurrentVertexShaderModification(
      const Shader& shader,
      Shader::HostVertexShaderType host_vertex_shader_type,
      uint32_t interpolator_mask, bool ps_param_gen_used) const;
  SpirvShaderTranslator::Modification GetCurrentPixelShaderModification(
      const Shader& shader, uint32_t interpolator_mask, uint32_t param_gen_pos,
      uint32_t normalized_color_mask) const;

  bool EnsureShadersTranslated(VulkanShader::VulkanTranslation* vertex_shader,
                               VulkanShader::VulkanTranslation* pixel_shader);
  bool ConfigurePipeline(
      VulkanShader::VulkanTranslation* vertex_shader,
      VulkanShader::VulkanTranslation* pixel_shader,
      const PrimitiveProcessor::ProcessingResult& primitive_processing_result,
      reg::RB_DEPTHCONTROL normalized_depth_control,
      uint32_t normalized_color_mask,
      VulkanRenderTargetCache::RenderPassKey render_pass_key,
      Pipeline** pipeline_out);
  bool ConfigureComputeMemExportPipeline(
      VulkanShader::VulkanTranslation* vertex_shader, VkPipeline* pipeline_out,
      const PipelineLayoutProvider** pipeline_layout_out);

 private:
  enum class PipelineGeometryShader : uint32_t {
    kNone,
    kPointList,
    kRectangleList,
    kQuadList,
  };

  enum class PipelinePrimitiveTopology : uint32_t {
    kPointList,
    kLineList,
    kLineStrip,
    kTriangleList,
    kTriangleStrip,
    kTriangleFan,
    kLineListWithAdjacency,
    kPatchList,
  };

  enum class PipelinePolygonMode : uint32_t {
    kFill,
    kLine,
    kPoint,
  };

  // Tessellation mode for pipeline creation.
  // Must match the TCS (hull shader) selection logic.
  enum class PipelineTessellationMode : uint32_t {
    kNone,
    kDiscrete,    // Integer tessellation factors.
    kContinuous,  // Fractional (fractional_even) tessellation factors.
    kAdaptive,    // Per-edge factors from index buffer.
  };

  // Tessellation primitive type.
  enum class PipelineTessellationPatchType : uint32_t {
    kNone,
    kTriangle,
    kQuad,
  };

  enum class PipelineBlendFactor : uint32_t {
    kZero,
    kOne,
    kSrcColor,
    kOneMinusSrcColor,
    kDstColor,
    kOneMinusDstColor,
    kSrcAlpha,
    kOneMinusSrcAlpha,
    kDstAlpha,
    kOneMinusDstAlpha,
    kConstantColor,
    kOneMinusConstantColor,
    kConstantAlpha,
    kOneMinusConstantAlpha,
    kSrcAlphaSaturate,
  };

  // Update PipelineDescription::kVersion if anything is changed!
  XEPACKEDSTRUCT(PipelineRenderTarget, {
    PipelineBlendFactor src_color_blend_factor : 4;  // 4
    PipelineBlendFactor dst_color_blend_factor : 4;  // 8
    xenos::BlendOp color_blend_op : 3;               // 11
    PipelineBlendFactor src_alpha_blend_factor : 4;  // 15
    PipelineBlendFactor dst_alpha_blend_factor : 4;  // 19
    xenos::BlendOp alpha_blend_op : 3;               // 22
    uint32_t color_write_mask : 4;                   // 26
  });

  XEPACKEDSTRUCT(PipelineDescription, {
    uint64_t vertex_shader_hash;
    uint64_t vertex_shader_modification;
    // 0 if no pixel shader.
    uint64_t pixel_shader_hash;
    uint64_t pixel_shader_modification;
    VulkanRenderTargetCache::RenderPassKey render_pass_key;

    // Shader stages.
    PipelineGeometryShader geometry_shader : 2;            // 2
    PipelineTessellationMode tessellation_mode : 2;        // 4
    PipelineTessellationPatchType tessellation_patch : 2;  // 6
    // Input assembly.
    PipelinePrimitiveTopology primitive_topology : 3;  // 9
    uint32_t primitive_restart : 1;                    // 10
    // Rasterization.
    uint32_t depth_clamp_enable : 1;       // 7
    PipelinePolygonMode polygon_mode : 2;  // 9
    uint32_t cull_front : 1;               // 10
    uint32_t cull_back : 1;                // 11
    uint32_t front_face_clockwise : 1;     // 12
    // Depth / stencil.
    uint32_t depth_write_enable : 1;                      // 13
    xenos::CompareFunction depth_compare_op : 3;          // 15
    uint32_t stencil_test_enable : 1;                     // 17
    xenos::StencilOp stencil_front_fail_op : 3;           // 20
    xenos::StencilOp stencil_front_pass_op : 3;           // 23
    xenos::StencilOp stencil_front_depth_fail_op : 3;     // 26
    xenos::CompareFunction stencil_front_compare_op : 3;  // 29
    xenos::StencilOp stencil_back_fail_op : 3;            // 32

    xenos::StencilOp stencil_back_pass_op : 3;           // 3
    xenos::StencilOp stencil_back_depth_fail_op : 3;     // 6
    xenos::CompareFunction stencil_back_compare_op : 3;  // 9
    // vulkan_memexport_rasterizer_discard: the draw has no rasterization
    // output (memory export only), rasterizerDiscardEnable, no geometry and
    // fragment shaders.
    uint32_t rasterizer_discard : 1;  // 10

    // Filled only for the attachments present in the render pass object.
    PipelineRenderTarget render_targets[xenos::kMaxColorRenderTargets];

    // spirv_specialize_texture_sign: the pixel shader's
    // SpirvShaderTranslator::kSpecConstantTextureSignStates value (2-bit
    // TextureSignState per fetch constant 0..15 used by the pixel shader), 0
    // (fully dynamic) if disabled.
    uint32_t pixel_texture_sign_states;

    // spirv_specialize_memexport: the vertex shader's
    // SpirvShaderTranslator::kSpecConstantMemExportFormat value, 0 (dynamic)
    // if disabled or not exporting.
    uint32_t vertex_memexport_format_spec;
    // spirv_specialize_memexport: the vertex shader's
    // SpirvShaderTranslator::kSpecConstantMemExportFormatMask and
    // kSpecConstantMemExportFlags values, 0 (not provided - dynamic) if
    // disabled or not exporting.
    uint32_t vertex_memexport_format_mask_spec;
    uint32_t vertex_memexport_flags_spec;
    // spirv_specialize_memexport: the vertex shader's
    // SpirvShaderTranslator::kSpecConstantMemExportStreamBase + slot values
    // for the stream constants in Shader::memexport_stream_constants() order,
    // 0 (not provided - dynamic) for the slots not used by the shader, or all
    // if disabled or not exporting.
    uint32_t vertex_memexport_stream_format_specs
        [SpirvShaderTranslator::kMaxMemExportSpecStreams];

    // Including all the padding, for a stable hash.
    PipelineDescription() { Reset(); }
    PipelineDescription(const PipelineDescription& description) {
      std::memcpy(this, &description, sizeof(*this));
    }
    PipelineDescription& operator=(const PipelineDescription& description) {
      std::memcpy(this, &description, sizeof(*this));
      return *this;
    }
    bool operator==(const PipelineDescription& description) const {
      return std::memcmp(this, &description, sizeof(*this)) == 0;
    }
    void Reset() { std::memset(this, 0, sizeof(*this)); }
    uint64_t GetHash() const { return XXH3_64bits(this, sizeof(*this)); }
    struct Hasher {
      size_t operator()(const PipelineDescription& description) const {
        return size_t(description.GetHash());
      }
    };

    static constexpr uint32_t kVersion = 0x20261123;
  });

  // Pipeline storage constants.
  static constexpr uint32_t kPipelineStorageVersionWithoutAPI = 0x20201219;
  static constexpr uint32_t kPipelineStorageAPIMagicVulkan = 'VLKN';

  // Pipeline storage description.
  XEPACKEDSTRUCT(PipelineStoredDescription, {
    uint64_t description_hash;
    PipelineDescription description;
  });

  // creation threads, with everything needed from caches pre-looked-up.
  struct PipelineCreationArguments {
    std::pair<const PipelineDescription, Pipeline>* pipeline;
    VulkanShader::VulkanTranslation* vertex_shader;
    VulkanShader::VulkanTranslation* pixel_shader;
    VkShaderModule geometry_shader;
    // Tessellation shaders (only used when tessellation is active).
    VkShaderModule tessellation_vertex_shader;   // VS for passing data to TCS.
    VkShaderModule tessellation_control_shader;  // TCS (hull shader).
    VkRenderPass render_pass;
    // For dynamic rendering (VK_KHR_dynamic_rendering / Vulkan 1.3).
    VulkanRenderTargetCache::RenderPassKey render_pass_key;
    // Priority for async compilation (higher = compiled sooner).
    // Pipelines that write to visible render targets get higher priority.
    uint8_t priority = 0;
  };

  // Comparator for priority queue - higher priority first.
  struct PipelineCreationPriorityCompare {
    bool operator()(const PipelineCreationArguments& a,
                    const PipelineCreationArguments& b) const {
      return a.priority < b.priority;  // max-heap: lower priority at bottom
    }
  };

  union GeometryShaderKey {
    uint32_t key;
    struct {
      PipelineGeometryShader type : 2;
      uint32_t interpolator_count : 5;
      uint32_t has_user_clip_planes : 1;
      uint32_t has_vertex_kill_and : 1;
      uint32_t has_point_size : 1;
      uint32_t has_point_coordinates : 1;
    };

    GeometryShaderKey() : key(0) { static_assert_size(*this, sizeof(key)); }

    struct Hasher {
      size_t operator()(const GeometryShaderKey& key) const {
        return std::hash<uint32_t>{}(key.key);
      }
    };
    bool operator==(const GeometryShaderKey& other_key) const {
      return key == other_key.key;
    }
    bool operator!=(const GeometryShaderKey& other_key) const {
      return !(*this == other_key);
    }
  };

  // Can be called from multiple threads.
  bool TranslateAnalyzedShader(SpirvShaderTranslator& translator,
                               VulkanShader::VulkanTranslation& translation);

  // Translates shaders in parallel for storage loading.
  void TranslateShadersForStorage(
      const std::set<std::pair<uint64_t, uint64_t>>& translations_needed,
      bool edram_fsi_used);

  void WritePipelineRenderTargetDescription(
      reg::RB_BLENDCONTROL blend_control, uint32_t write_mask,
      PipelineRenderTarget& render_target_out) const;
  bool GetCurrentStateDescription(
      const VulkanShader::VulkanTranslation* vertex_shader,
      const VulkanShader::VulkanTranslation* pixel_shader,
      const PrimitiveProcessor::ProcessingResult& primitive_processing_result,
      reg::RB_DEPTHCONTROL normalized_depth_control,
      uint32_t normalized_color_mask,
      VulkanRenderTargetCache::RenderPassKey render_pass_key,
      PipelineDescription& description_out) const;

  // Whether the pipeline for the given description is supported by the device.
  bool ArePipelineRequirementsMet(const PipelineDescription& description) const;

  static bool GetGeometryShaderKey(
      PipelineGeometryShader geometry_shader_type,
      SpirvShaderTranslator::Modification vertex_shader_modification,
      SpirvShaderTranslator::Modification pixel_shader_modification,
      GeometryShaderKey& key_out);
  VkShaderModule GetGeometryShader(GeometryShaderKey key);

  // Get the appropriate tessellation control shader (hull shader) module.
  VkShaderModule GetTessellationControlShader(
      PipelineTessellationMode mode, PipelineTessellationPatchType patch_type,
      bool use_control_point_count) const;

  // Get the appropriate tessellation vertex shader module.
  VkShaderModule GetTessellationVertexShader(
      PipelineTessellationMode mode) const;

  // Can be called from creation threads - all needed data must be fully set up
  // at the point of the call: shaders must be translated, pipeline layout and
  // render pass objects must be available.
  // If fragment_shader_override is not VK_NULL_HANDLE, it is used instead of
  // the pixel shader from creation_arguments (for placeholder pipelines).
  bool EnsurePipelineCreated(
      const PipelineCreationArguments& creation_arguments,
      VkShaderModule fragment_shader_override = VK_NULL_HANDLE);



  // Optimizes a shader's SPIR-V binary if optimization is enabled and the
  // shader module hasn't been created yet. Called from creation threads.
  void OptimizeTranslationIfNeeded(
      VulkanShader::VulkanTranslation& translation);

  VulkanCommandProcessor& command_processor_;
  const RegisterFile& register_file_;
  VulkanRenderTargetCache& render_target_cache_;
  VkShaderStageFlags guest_shader_vertex_stages_;

  bool guest_occlusion_query_active_ = false;
  // Created pipelines with a memory exporting vertex shader, by
  // spirv_specialize_memexport mode, and with vulkan_memexport_rasterizer_
  // discard (halo_android_diagnostics logging).
  std::atomic<uint32_t> memexport_pipelines_spec_exact_{0};
  std::atomic<uint32_t> memexport_pipelines_spec_no_subdword_{0};
  std::atomic<uint32_t> memexport_pipelines_spec_dynamic_{0};
  // Pipelines whose vertex shader has memory export points using the
  // per-stream specialization constants provided for them, and pipelines with
  // the format mask and flags specialization constants provided and used by
  // the vertex shader for at least one memory export point (not exclusive
  // with each other and with exact, no_subdword and dynamic, which describe
  // the kSpecConstantMemExportFormat value).
  std::atomic<uint32_t> memexport_pipelines_spec_per_stream_{0};
  std::atomic<uint32_t> memexport_pipelines_spec_format_mask_{0};
  std::atomic<uint32_t> memexport_pipelines_rasterizer_discard_{0};

  // Cached SPIR-V version based on device capabilities.
  unsigned int spirv_version_;

  // Temporary storage for AnalyzeUcode calls on the processor thread.
  StringBuffer ucode_disasm_buffer_;
  // SPIRV-Tools context for optimizing shaders.
  std::unique_ptr<ui::vulkan::SpirvToolsContext> spirv_tools_context_;
  // Reusable shader translator on the command processor thread.
  std::unique_ptr<SpirvShaderTranslator> shader_translator_;

  struct LayoutUID {
    size_t uid;
    size_t vector_span_offset;
    size_t vector_span_length;
  };
  std::mutex layouts_mutex_;
  // Texture binding layouts of different shaders, for obtaining layout UIDs.
  std::vector<VulkanShader::TextureBinding> texture_binding_layouts_;
  // Map of texture binding layouts used by shaders, for obtaining UIDs. Keys
  // are XXH3 hashes of layouts, values need manual collision resolution using
  // layout_vector_offset:layout_length of texture_binding_layouts_.
  std::unordered_multimap<uint64_t, LayoutUID,
                          xe::hash::IdentityHasher<uint64_t>>
      texture_binding_layout_map_;

  // Ucode hash -> shader.
  std::unordered_map<uint64_t, VulkanShader*,
                     xe::hash::IdentityHasher<uint64_t>>
      shaders_;

  // Geometry shaders for Xenos primitive types not supported by Vulkan.
  // Stores VK_NULL_HANDLE if failed to create.
  std::unordered_map<GeometryShaderKey, VkShaderModule,
                     GeometryShaderKey::Hasher>
      geometry_shaders_;

  // Empty depth-only pixel shader for writing to depth buffer using fragment
  // shader interlock when no Xenos pixel shader provided.
  VkShaderModule depth_only_fragment_shader_ = VK_NULL_HANDLE;

  // Placeholder pixel shader for pipeline hot-swap to reduce stutter.
  // Outputs opaque black while the real shader compiles in background so
  // alpha-tested draws still write depth instead of punching holes.
  VkShaderModule placeholder_pixel_shader_ = VK_NULL_HANDLE;

  // Tessellation shaders.
  // Vertex shaders for tessellation - pass indices/factors to TCS.
  VkShaderModule tessellation_indexed_vs_ = VK_NULL_HANDLE;
  VkShaderModule tessellation_adaptive_vs_ = VK_NULL_HANDLE;
  // Tessellation control shaders (hull shaders) for different modes and
  // primitive types.
  // Discrete mode (integer tessellation factors).
  VkShaderModule discrete_triangle_1cp_hs_ = VK_NULL_HANDLE;
  VkShaderModule discrete_triangle_3cp_hs_ = VK_NULL_HANDLE;
  VkShaderModule discrete_quad_1cp_hs_ = VK_NULL_HANDLE;
  VkShaderModule discrete_quad_4cp_hs_ = VK_NULL_HANDLE;
  // Continuous mode (fractional_even tessellation factors).
  VkShaderModule continuous_triangle_1cp_hs_ = VK_NULL_HANDLE;
  VkShaderModule continuous_triangle_3cp_hs_ = VK_NULL_HANDLE;
  VkShaderModule continuous_quad_1cp_hs_ = VK_NULL_HANDLE;
  VkShaderModule continuous_quad_4cp_hs_ = VK_NULL_HANDLE;
  // Adaptive mode (per-edge factors from index buffer).
  VkShaderModule adaptive_triangle_hs_ = VK_NULL_HANDLE;
  VkShaderModule adaptive_quad_hs_ = VK_NULL_HANDLE;

  // Vulkan pipeline cache for faster pipeline creation.
  VkPipelineCache vk_pipeline_cache_ = VK_NULL_HANDLE;
  // Shared across vkCreateGraphicsPipelines so placeholder compiles on the
  // command-processor thread can overlap real compiles on creation threads.
  // Exclusive for any destroy/reset of driver-visible pipeline objects
  // (VkPipeline, VkPipelineCache). Adreno/KGSL faults inside
  // vkCreateGraphicsPipelines if a cache handle or in-flight pipeline is
  // destroyed during create (t159). ProcessDeferredDestructions try-locks
  // exclusive so the frame loop never waits on a compile.
  std::shared_mutex pipeline_driver_mutex_;

  std::unordered_map<PipelineDescription, Pipeline, PipelineDescription::Hasher>
      pipelines_;

  struct ComputeMemExportPipelineKey {
    uint64_t vertex_shader_hash;
    uint64_t vertex_shader_modification;
    uint32_t memexport_format_spec;
    uint32_t memexport_format_mask_spec;
    uint32_t memexport_flags_spec;
    uint32_t memexport_stream_format_specs
        [SpirvShaderTranslator::kMaxMemExportSpecStreams];
    ComputeMemExportPipelineKey() { std::memset(this, 0, sizeof(*this)); }
    bool operator==(const ComputeMemExportPipelineKey& other) const {
      return std::memcmp(this, &other, sizeof(*this)) == 0;
    }
    struct Hasher {
      size_t operator()(const ComputeMemExportPipelineKey& key) const {
        return size_t(XXH3_64bits(&key, sizeof(key)));
      }
    };
  };
  struct ComputeMemExportPipeline {
    VkPipeline pipeline = VK_NULL_HANDLE;
    const PipelineLayoutProvider* pipeline_layout = nullptr;
  };
  std::unordered_map<ComputeMemExportPipelineKey, ComputeMemExportPipeline,
                     ComputeMemExportPipelineKey::Hasher>
      compute_memexport_pipelines_;
  void FillMemExportSpecConstants(
      const Shader& vertex_shader_ucode, uint32_t& format_spec_out,
      uint32_t& format_mask_spec_out, uint32_t& flags_spec_out,
      uint32_t (&stream_format_specs_out)
          [SpirvShaderTranslator::kMaxMemExportSpecStreams]) const;

  uint64_t pipeline_usage_sequence_ = 0;

#if XE_PLATFORM_ANDROID
  // A restored guest resumes in the middle of a frame graph, but host Vulkan
  // pipelines are deliberately not serialized. Compile a bounded number of
  // first-use pipelines synchronously so placeholder output can't turn a valid
  // restore into a persistent black screen.
  std::atomic<bool> post_restore_sync_active_{false};
  // Command-processor thread only. Keep descriptions, never cache pointers,
  // so pending work doesn't pin pipelines or render passes during eviction.
  std::deque<PipelineDescription> storage_warmup_;
  void ProcessStoredPipelineWarmup();
#endif

  // Previously used pipeline, to avoid lookups if the state wasn't changed.
  std::pair<const PipelineDescription, Pipeline>* last_pipeline_ = nullptr;

  void CreationThread();

  // Maximum pending vkCreateGraphicsPipelines requests allowed in the creation
  // queue. The opening Halo Reach flyover enqueues ~130 unique pipelines in
  // ~6 s; an unbounded queue let Adreno compiler memory balloon until the
  // device entered system-wide critical memory pressure (t160-t166). Keeping
  // the cap at 16 (matching the Android backlog throttle threshold of 14)
  // bounds worker queue latency so newly requested states aren't stranded
  // behind dozens of older compiles. Requests refused here leave a null-handle
  // placeholder whose draw is skipped, and the next draw of that state
  // re-queues it once room exists.
  static constexpr size_t kMaxQueuedPipelineCreates = 16;
  // Re-queues a placeholder whose original request was dropped (queue was
  // full) or lost. Called from the existing-entry fast path of
  // ConfigurePipeline when a draw hit a null handle that nobody is compiling.
  void TryRecoverUnqueuedPipeline(
      std::pair<const PipelineDescription, Pipeline>& pipeline_pair,
      VulkanShader::VulkanTranslation* vertex_shader,
      VulkanShader::VulkanTranslation* pixel_shader,
      uint32_t normalized_color_mask,
      VulkanRenderTargetCache::RenderPassKey render_pass_key,
      bool storage_warmup = false);
  // Enqueues a real pipeline compile for async creation. Returns false when
  // the queue is at capacity (the caller keeps the null handle; draws skip
  // and retry later). Storage warmup may wait for room. The flag stays set
  // until the worker finishes, covering queued and in-flight requests.
  bool TryEnqueuePipelineCreation(
      const PipelineCreationArguments& creation_arguments,
      bool wait_for_space = false);

  // For asynchronous creation.
  std::vector<std::unique_ptr<xe::threading::Thread>> creation_threads_;
  std::atomic<bool> creation_threads_shutdown_{false};
  std::atomic<size_t> creation_threads_busy_{0};
  // Priority queue contains pointers to map entries. Cache trimming drains
  // this queue before evicting entries. Higher priority pipelines (those
  // writing to visible RTs) are compiled first.
  std::priority_queue<PipelineCreationArguments,
                      std::vector<PipelineCreationArguments>,
                      PipelineCreationPriorityCompare>
      creation_queue_;
  // Mirrors creation_queue_.size(), written under creation_request_lock_ after
  // every push / pop, for lock-free GetCreationQueueStats.
  std::atomic<size_t> creation_queue_size_{0};
  std::mutex creation_request_lock_;
  std::condition_variable creation_request_cond_;
  std::condition_variable creation_queue_space_cond_;
  std::unique_ptr<xe::threading::Event> creation_completion_event_ = nullptr;
  std::atomic<bool> creation_completion_set_event_{false};
  std::function<void()> creation_completion_callback_;
  // During startup loading, don't block on pipeline creation to allow game
  // boot.
  bool startup_loading_ = false;

  // Deferred destruction of pipelines.
  // Pipelines are only destroyed after the GPU submission that might reference
  // them has completed (tracked via submission numbers from command processor).
  void ProcessDeferredDestructions();
  bool IsProtectedFromTrim(const Pipeline& pipeline, bool protect_recent) const;
  std::vector<std::pair<VkPipeline, uint64_t>> deferred_destroy_pipelines_;
  std::mutex deferred_destroy_mutex_;

  // Shader and pipeline storage.
  uint32_t shader_storage_title_id_ = 0;
  std::atomic<bool> shader_storage_file_flush_needed_{false};
  std::atomic<bool> pipeline_storage_file_flush_needed_{false};

  // Storage writer for shaders and pipelines (owns file handles and storage
  // index).
  ShaderStorageWriter<PipelineStoredDescription> storage_writer_;

  // VkPipelineCache persistence path.
  std::filesystem::path vk_pipeline_cache_path_;
  // Android apps are rarely shut down cleanly, so the driver cache is also
  // saved periodically (in the background) once pipeline creation is idle.
  void SaveVkPipelineCache();
  void MaybeSaveVkPipelineCacheInBackground();
  void JoinVkPipelineCacheSaveThread();
  std::atomic<uint32_t> pipelines_created_since_cache_save_{0};
  uint64_t last_vk_pipeline_cache_save_ms_ = 0;
  std::thread vk_pipeline_cache_save_thread_;
};

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_VULKAN_VULKAN_PIPELINE_STATE_CACHE_H_
