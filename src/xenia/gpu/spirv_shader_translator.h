/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_SPIRV_SHADER_TRANSLATOR_H_
#define XENIA_GPU_SPIRV_SHADER_TRANSLATOR_H_

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "xenia/base/platform.h"
#include "xenia/gpu/shader_translator.h"
#include "xenia/gpu/spirv_builder.h"
#include "xenia/gpu/xenos.h"
#if !XE_PLATFORM_APPLE
#include "xenia/ui/vulkan/vulkan_device.h"
#endif  // !XE_PLATFORM_APPLE

namespace xe {
namespace ui {
namespace vulkan {
class VulkanDevice;
class SpirvToolsContext;
}  // namespace vulkan
}  // namespace ui
namespace gpu {

class SpirvShaderTranslator : public ShaderTranslator {
 public:
  union Modification {
    // If anything in this is structure is changed in a way not compatible with
    // the previous layout, invalidate the pipeline storages by increasing this
    // version number (0xYYYYMMDD)!
    // TODO(Triang3l): Change to 0xYYYYMMDD once it's out of the rapid
    // prototyping stage (easier to do small granular updates with an
    // incremental counter).
    static constexpr uint32_t kVersion = 15;

    enum class DepthStencilMode : uint32_t {
      kNoModifiers,
      // Early fragment tests - enable if alpha test and alpha to coverage are
      // disabled; ignored if anything in the shader blocks early Z writing.
      kEarlyHint,
      // TODO(Triang3l): Unorm24 (rounding) and float24 (truncating and
      // rounding) output modes.
    };

    struct {
      // uint32_t 0.
      // Interpolators written by the vertex shader and needed by the pixel
      // shader.
      uint32_t interpolator_mask : xenos::kMaxInterpolators;
      // For HostVertexShaderType kPointListAsTriangleStrip, whether to output
      // the point coordinates.
      // For other HostVertexShaderTypes (though truly reachable only for
      // kVertex), whether to output the point size.
      uint32_t output_point_parameters : 1;
      // Dynamically indexable register count from SQ_PROGRAM_CNTL.
      uint32_t dynamic_addressable_register_count : 8;
      // Pipeline stage and input configuration.
      Shader::HostVertexShaderType host_vertex_shader_type
          : Shader::kHostVertexShaderTypeBitCount;
      // User clip plane count, number of clip planes enabled (0-6).
      uint32_t user_clip_plane_count : 3;
      // If user_clip_plane_count is non-zero, whether they should be cull
      // distances instead of clip distances.
      uint32_t user_clip_plane_cull : 1;
      // Zero uses the fetch constant at runtime, otherwise 1 + xenos::Endian.
      uint32_t common_fetch_endian : 3;
    } vertex;
    struct PixelShaderModification {
      // uint32_t 0.
      // Interpolators written by the vertex shader and needed by the pixel
      // shader.
      uint32_t interpolator_mask : xenos::kMaxInterpolators;
      uint32_t interpolators_centroid : xenos::kMaxInterpolators;
      // uint32_t 1.
      // Dynamically indexable register count from SQ_PROGRAM_CNTL.
      uint32_t dynamic_addressable_register_count : 8;
      uint32_t param_gen_enable : 1;
      uint32_t param_gen_interpolator : 4;
      // If param_gen_enable is set, this must be set for point primitives, and
      // must not be set for other primitive types - enables the point sprite
      // coordinates input, and also effects the flag bits in PsParamGen.
      uint32_t param_gen_point : 1;
      // For host render targets - depth / stencil output mode.
      DepthStencilMode depth_stencil_mode : 1;
      // Previously the unused high bit of depth_stencil_mode. Old keys use
      // dynamic alpha-to-coverage and remain valid.
      uint32_t no_alpha_to_mask : 1;
      uint32_t no_alpha_coverage : 1;
      // For host render targets with MIN/MAX blend op - the source blend factor
      // to pre-multiply the shader output by (since Vulkan/D3D12 MIN/MAX
      // ignores blend factors, but Xbox 360 applies them). kOne means no
      // pre-multiply. Only RT0 is supported for now.
      xenos::BlendFactor rt0_blend_rgb_factor_for_premult : 5;
      xenos::BlendFactor rt0_blend_a_factor_for_premult : 5;
      // For host render targets - which color render targets are actually
      // bound.
      uint32_t color_targets_used : xenos::kMaxColorRenderTargets;
      // Whether to use manual barycentric interpolation for precision.
      uint32_t precise_interpolation : 1;
    } pixel;
    uint64_t value = 0;

    explicit Modification(uint64_t modification_value = 0)
        : value(modification_value) {
      static_assert_size(*this, sizeof(value));
    }
  };

  enum : uint32_t {
    kSysFlag_VertexIndexLoad_Shift,
    kSysFlag_ComputeOrPrimitiveVertexIndexLoad_Shift,
    kSysFlag_ComputeOrPrimitiveVertexIndexLoad32Bit_Shift,
    kSysFlag_XYDividedByW_Shift,
    kSysFlag_ZDividedByW_Shift,
    kSysFlag_WNotReciprocal_Shift,
    kSysFlag_PrimitivePolygonal_Shift,
    kSysFlag_PrimitiveLine_Shift,
    kSysFlag_MsaaSamples_Shift,
    kSysFlag_DepthFloat24_Shift =
        kSysFlag_MsaaSamples_Shift + xenos::kMsaaSamplesBits,
    kSysFlag_AlphaPassIfLess_Shift,
    kSysFlag_AlphaPassIfEqual_Shift,
    kSysFlag_AlphaPassIfGreater_Shift,
    kSysFlag_ConvertColor0ToGamma_Shift,
    kSysFlag_ConvertColor1ToGamma_Shift,
    kSysFlag_ConvertColor2ToGamma_Shift,
    kSysFlag_ConvertColor3ToGamma_Shift,

    kSysFlag_FSIDepthStencil_Shift,
    kSysFlag_FSIDepthPassIfLess_Shift,
    kSysFlag_FSIDepthPassIfEqual_Shift,
    kSysFlag_FSIDepthPassIfGreater_Shift,
    // 1 to write new depth to the depth buffer, 0 to keep the old one if the
    // depth test passes.
    kSysFlag_FSIDepthWrite_Shift,
    kSysFlag_FSIStencilTest_Shift,
    // If the depth / stencil test has failed, but resulted in a stencil value
    // that is different than the one currently in the depth buffer, write it
    // anyway and don't run the rest of the shader (to check if the sample may
    // be discarded some way) - use when alpha test and alpha to coverage are
    // disabled. Ignored by the shader if not applicable to it (like if it has
    // kill instructions or writes the depth output).
    // TODO(Triang3l): Investigate replacement with an alpha-to-mask flag,
    // checking `(flags & (alpha test | alpha to mask)) == (always | disabled)`,
    // taking into account the potential relation with occlusion queries (but
    // should be safe at least temporarily).
    kSysFlag_FSIDepthStencilEarlyWrite_Shift,

    kSysFlag_Count,

    // For HostVertexShaderType kVertex, if fullDrawIndexUint32 is not
    // supported (ignored otherwise), whether to fetch the index manually
    // (32-bit only - 16-bit indices are always fetched via the Vulkan index
    // buffer).
    kSysFlag_VertexIndexLoad = 1u << kSysFlag_VertexIndexLoad_Shift,
    // For HostVertexShaderTypes kMemExportCompute, kPointListAsTriangleStrip,
    // kRectangleListAsTriangleStrip, whether the vertex index needs to be
    // loaded from the index buffer (rather than using autogenerated indices),
    // and whether it's 32-bit. This is separate from kSysFlag_VertexIndexLoad
    // because the same system constants may be used for the memexporting
    // compute shader and the vertex shader for the same draw, but
    // kSysFlag_VertexIndexLoad may be not needed.
    kSysFlag_ComputeOrPrimitiveVertexIndexLoad =
        1u << kSysFlag_ComputeOrPrimitiveVertexIndexLoad_Shift,
    kSysFlag_ComputeOrPrimitiveVertexIndexLoad32Bit =
        1u << kSysFlag_ComputeOrPrimitiveVertexIndexLoad32Bit_Shift,
    kSysFlag_XYDividedByW = 1u << kSysFlag_XYDividedByW_Shift,
    kSysFlag_ZDividedByW = 1u << kSysFlag_ZDividedByW_Shift,
    kSysFlag_WNotReciprocal = 1u << kSysFlag_WNotReciprocal_Shift,
    kSysFlag_PrimitivePolygonal = 1u << kSysFlag_PrimitivePolygonal_Shift,
    kSysFlag_PrimitiveLine = 1u << kSysFlag_PrimitiveLine_Shift,
    kSysFlag_DepthFloat24 = 1u << kSysFlag_DepthFloat24_Shift,
    kSysFlag_AlphaPassIfLess = 1u << kSysFlag_AlphaPassIfLess_Shift,
    kSysFlag_AlphaPassIfEqual = 1u << kSysFlag_AlphaPassIfEqual_Shift,
    kSysFlag_AlphaPassIfGreater = 1u << kSysFlag_AlphaPassIfGreater_Shift,
    kSysFlag_ConvertColor0ToGamma = 1u << kSysFlag_ConvertColor0ToGamma_Shift,
    kSysFlag_ConvertColor1ToGamma = 1u << kSysFlag_ConvertColor1ToGamma_Shift,
    kSysFlag_ConvertColor2ToGamma = 1u << kSysFlag_ConvertColor2ToGamma_Shift,
    kSysFlag_ConvertColor3ToGamma = 1u << kSysFlag_ConvertColor3ToGamma_Shift,
    kSysFlag_FSIDepthStencil = 1u << kSysFlag_FSIDepthStencil_Shift,
    kSysFlag_FSIDepthPassIfLess = 1u << kSysFlag_FSIDepthPassIfLess_Shift,
    kSysFlag_FSIDepthPassIfEqual = 1u << kSysFlag_FSIDepthPassIfEqual_Shift,
    kSysFlag_FSIDepthPassIfGreater = 1u << kSysFlag_FSIDepthPassIfGreater_Shift,
    kSysFlag_FSIDepthWrite = 1u << kSysFlag_FSIDepthWrite_Shift,
    kSysFlag_FSIStencilTest = 1u << kSysFlag_FSIStencilTest_Shift,
    kSysFlag_FSIDepthStencilEarlyWrite =
        1u << kSysFlag_FSIDepthStencilEarlyWrite_Shift,
  };
  static_assert(kSysFlag_Count <= 32, "Too many flags in the system constants");

  // IF SYSTEM CONSTANTS ARE CHANGED OR ADDED, THE FOLLOWING MUST BE UPDATED:
  // - SystemConstantIndex enum.
  // - Structure members in BeginTranslation.
  //
  // Using the std140 layout - vec2 must be aligned to 8 bytes, vec3 and vec4 to
  // 16 bytes.
  struct SystemConstants {
    uint32_t flags;
    uint32_t vertex_index_load_address;
    uint32_t vertex_index_count;
    xenos::Endian vertex_index_endian;
    int32_t vertex_base_index;

    // C++ arrays of floats only have scalar alignment. Start each group
    // following the five scalar members on a std140 vec4 boundary.
    alignas(16) float ndc_scale[3];
    float point_vertex_diameter_min;

    float ndc_offset[3];
    float point_vertex_diameter_max;

    float point_constant_diameter[2];
    // Diameter in guest screen coordinates > radius (0.5 * diameter) in the NDC
    // for the host viewport.
    float point_screen_diameter_to_ndc_radius[2];

    // Each byte contains post-swizzle TextureSign values for each of the needed
    // components of each of the 32 used texture fetch constants.
    uint32_t texture_swizzled_signs[8];

    // If the imageViewFormatSwizzle portability subset is not supported, the
    // component swizzle (taking both guest and host swizzles into account) to
    // apply to the result directly in the shader code. In each uint32_t,
    // swizzles for 2 texture fetch constants (in bits 0:11 and 12:23).
    uint32_t texture_swizzles[16];

    // Whether the contents of each texture in fetch constants comes from a
    // resolve operation (bit per texture, 32 textures max).
    uint32_t textures_resolved;

    float alpha_test_reference;
    uint32_t edram_32bpp_tile_pitch_dwords_scaled;
    uint32_t edram_depth_base_dwords_scaled;
    // If alpha to mask is disabled, the entire alpha_to_mask value must be 0.
    // If alpha to mask is enabled, bits 0:7 are sample offsets, and bit 8 must
    // be 1.
    uint32_t alpha_to_mask;

    alignas(16) float color_exp_bias[4];

    float edram_poly_offset_front_scale;
    float edram_poly_offset_back_scale;
    float edram_poly_offset_front_offset;
    float edram_poly_offset_back_offset;

    union {
      struct {
        uint32_t edram_stencil_front_reference_masks;
        uint32_t edram_stencil_front_func_ops;

        uint32_t edram_stencil_back_reference_masks;
        uint32_t edram_stencil_back_func_ops;
      };
      struct {
        uint32_t edram_stencil_front[2];
        uint32_t edram_stencil_back[2];
      };
    };

    uint32_t edram_rt_base_dwords_scaled[4];

    // RT format combined with RenderTargetCache::kPSIColorFormatFlag values
    // (pass via RenderTargetCache::AddPSIColorFormatFlags).
    uint32_t edram_rt_format_flags[4];

    // Render target blending options - RB_BLENDCONTROL, with only the relevant
    // options (factors and operations - AND 0x1FFF1FFF). If 0x00010001
    // (1 * src + 0 * dst), blending is disabled for the render target.
    uint32_t edram_rt_blend_factors_ops[4];

    // Format info - mask to apply to the old packed RT data, and to apply as
    // inverted to the new packed data, before storing (more or less the inverse
    // of the write mask packed like render target channels). This can be used
    // to bypass unpacking if blending is not used. If 0 and not blending,
    // reading the old data from the EDRAM buffer is not required.
    uint32_t edram_rt_keep_mask[4][2];

    // Format info - values to clamp the color to before blending or storing.
    // Low color, low alpha, high color, high alpha.
    float edram_rt_clamp[4][4];

    // The constant blend factor for the respective modes.
    float edram_blend_constant[4];
  };

  // Separate constant buffer for user clip planes
  struct ClipPlaneConstants {
    float user_clip_planes[6][4];
  };

  // Separate constant buffer for tessellation parameters.
  // Must match the layout in xenos_draw.glsli (std140).
  struct TessellationConstants {
    // Tessellation factor range: [0] = min, [1] = max.
    // 1.0 is added on the CPU according to Xbox 360 tessellation documentation.
    // For fractional_even partitioning, minimum factor must be >= 2.0.
    float tessellation_factor_range[2];
    // Padding to align next member to 8 bytes (std140 rules).
    float padding0[2];
    // Vertex/index processing parameters.
    uint32_t vertex_index_endian;
    uint32_t vertex_index_offset;
    uint32_t vertex_index_min_max[2];
  };

  // Fragment shader specialization constants (pipeline-time, via
  // VkSpecializationInfo, so the shader module is shared between pipelines).
  enum SpecConstantId : uint32_t {
    // spirv_specialize_texture_sign: 2 bits per fetch constant 0..15 with a
    // TextureSignState, the rest of the fetch constants are always dynamic.
    // The default (0) is fully dynamic, so pipelines that don't provide the
    // value behave exactly like without the specialization.
    kSpecConstantTextureSignStates,
    // spirv_specialize_memexport (vertex shaders): see
    // kMemExportFormatSpec*. The default (0) is fully dynamic.
    kSpecConstantMemExportFormat,
    // spirv_specialize_memexport (vertex shaders): one constant per memory
    // export stream slot (kMaxMemExportSpecStreams of them, SpecId
    // kSpecConstantMemExportStreamBase + slot), see
    // GetMemExportStreamFormatSpec. The default (0) is fully dynamic.
    kSpecConstantMemExportStreamBase,
    // spirv_specialize_memexport (vertex shaders): see
    // kMemExportFormatMaskSpec* and kMemExportFlagsSpec*. The default
    // (UINT32_MAX) has everything enabled (fully dynamic).
    kSpecConstantMemExportFormatMask = kSpecConstantMemExportStreamBase + 16,
    kSpecConstantMemExportFlags,
  };
  static_assert(kSpecConstantMemExportFormat == 1);
  static_assert(kSpecConstantMemExportStreamBase == 2);
  static_assert(kSpecConstantMemExportFormatMask == 18);
  static_assert(kSpecConstantMemExportFlags == 19);
  // Per-stream memory export specialization (level A). A stream slot is the
  // index of the stream float constant in the sorted
  // Shader::memexport_stream_constants() set. At every memory export point
  // where the eA value is statically known to have been written by the
  // canonical `mad eA, r#, c_const0100, c#stream` for one specific stream
  // constant (unconditionally, with only straight-line control flow between
  // the write and the export), the translated shader uses the exact format of
  // that stream from the slot's specialization constant, no matter what the
  // formats of the other streams are.
  static constexpr uint32_t kMaxMemExportSpecStreams = 16;
  static_assert(kSpecConstantMemExportFormatMask ==
                kSpecConstantMemExportStreamBase + kMaxMemExportSpecStreams);
  static constexpr uint32_t kUnknownMemExportStreamSlot = UINT32_MAX;
  // The number of the format groups handled by different cases in the memory
  // export format switch, see GetMemExportFormatCase.
  static constexpr uint32_t kMemExportFormatCaseCount = 19;
  // kSpecConstantMemExportFormatMask (level B, for the memory export points
  // where the stream is not statically known) value layout:
  // - Bits 0:18 - whether the format switch case (GetMemExportFormatCase) is
  //   needed by any stream this draw can store to.
  // - Bit 31 - set whenever the value is provided by the pipeline (so it's
  //   never 0, which means "not provided" in the pipeline description).
  static constexpr uint32_t kMemExportFormatMaskSpecActive = UINT32_C(1) << 31;
  // kSpecConstantMemExportFlags value layout (among the streams this draw can
  // store to that have a supported format; the numeric format bits only from
  // the streams with a fixed-point format, as they're ignored for floating-
  // point formats):
  static constexpr uint32_t kMemExportFlagsSpecSigned = UINT32_C(1) << 0;
  static constexpr uint32_t kMemExportFlagsSpecUnsigned = UINT32_C(1) << 1;
  static constexpr uint32_t kMemExportFlagsSpecNormalized = UINT32_C(1) << 2;
  static constexpr uint32_t kMemExportFlagsSpecInteger = UINT32_C(1) << 3;
  static constexpr uint32_t kMemExportFlagsSpecSwapRedBlue = UINT32_C(1) << 4;
  static constexpr uint32_t kMemExportFlagsSpecNoSwapRedBlue = UINT32_C(1) << 5;
  // 8 bits - which xenos::Endian128 values (format_info bits 0:2) are used.
  static constexpr uint32_t kMemExportFlagsSpecEndianShift = 8;
  // 5 bits - which element sizes (log2 of bytes, 0...4) are stored.
  static constexpr uint32_t kMemExportFlagsSpecElementSizeShift = 16;
  static constexpr uint32_t kMemExportFlagsSpecActive = UINT32_C(1) << 31;
  // kSpecConstantMemExportFormat value layout:
  // - Bit 31 set: every memexport stream this draw can store to has the
  //   format_info (eA.z) bits kMemExportFormatInfoMask equal to bits 0:19 of
  //   the value - the format, numeric format, red/blue swap and endianness
  //   become constants.
  // - Bit 31 clear, bit 30 set: multiple formats, but none of them is stored
  //   as 8 or 16 bits (no read-modify-write atomics needed). Informational -
  //   the translated shader doesn't read this bit anymore, the element sizes
  //   (and much more) are removed using kSpecConstantMemExportFormatMask and
  //   kSpecConstantMemExportFlags instead.
  // - 0: dynamic.
  // The translated shader only reads the constant if every eA write in it is
  // the canonical `mad eA, r#, c_const0100, c#stream` (and so eA.z is the
  // stream constant's format dword, assuming the multiplier's z is 0, the same
  // assumption draw_util::AddMemExportRanges is built on), unless
  // spirv_specialize_memexport_guard is enabled, which compares the actual
  // eA.z at runtime and falls back to the dynamic path.
  static constexpr uint32_t kMemExportFormatSpecExact = UINT32_C(1) << 31;
  static constexpr uint32_t kMemExportFormatSpecNoSubdword = UINT32_C(1) << 30;
  // Endianness (0:2), format (8:13), signed (16), normalized (17),
  // red/blue swap (19).
  static constexpr uint32_t kMemExportFormatInfoMask = 0x000B3F07u;
  // Whether vertex shaders read kSpecConstantMemExportFormat
  // (spirv_specialize_memexport).
  static bool IsMemExportSpecializationEnabled();
  // log2 of the size of an element stored by memory export for the format, or
  // UINT32_MAX if memory export to the format is not supported (nothing is
  // stored).
  static uint32_t GetMemExportElementBytesLog2(xenos::ColorFormat format);
  // Computes the kSpecConstantMemExportFormat value from the eA.z (format
  // dwords) of the memory export streams that may be stored to in the draw
  // (streams that are guaranteed to fail the translated shader's eA validation
  // or to store no elements may be omitted).
  static uint32_t GetMemExportFormatSpec(const uint32_t* stream_format_dwords,
                                         size_t stream_count);
  // The index of the case of the memory export format switch handling the
  // format (0...kMemExportFormatCaseCount - 1), or UINT32_MAX if memory export
  // to the format is not supported (nothing is stored).
  static uint32_t GetMemExportFormatCase(xenos::ColorFormat format);
  // Computes the kSpecConstantMemExportStreamBase + slot value from the eA.z
  // (format dword) of the stream constant in that slot. The address validation
  // in the translated shader is not affected by the specialization, and if
  // the format is not supported, the specialized code doesn't store anything,
  // just like the dynamic one. 0 (the generic path) must be used instead for
  // the slots that don't have a stream constant, and should be used for the
  // streams excluded from GetMemExportFormatSpec.
  static uint32_t GetMemExportStreamFormatSpec(uint32_t stream_format_dword) {
    return kMemExportFormatSpecExact |
           (stream_format_dword & kMemExportFormatInfoMask);
  }
  // Computes the kSpecConstantMemExportFormatMask and
  // kSpecConstantMemExportFlags values from the same streams as
  // GetMemExportFormatSpec. Both are 0 (not provided - dynamic) if there are
  // no streams.
  static void GetMemExportFormatMaskSpec(const uint32_t* stream_format_dwords,
                                         size_t stream_count,
                                         uint32_t& format_mask_spec_out,
                                         uint32_t& flags_spec_out);
  // For diagnostics - the numbers of the memory export points in the most
  // recent translation of the vertex shader with the ucode hash that use the
  // per-stream specialization constants (level A), and of those that use the
  // draw-wide ones (kSpecConstantMemExportFormat and the format mask), and
  // whether the draw-wide ones are used at all (not if there are eA writes
  // not from stream constants). Returns false if the shader hasn't been
  // translated with spirv_specialize_memexport.
  static bool GetMemExportSpecializationInfo(uint64_t ucode_data_hash,
                                             uint32_t& per_stream_sites_out,
                                             uint32_t& generic_sites_out,
                                             bool& specialization_used_out);
  enum class TextureSignState : uint32_t {
    // Signedness taken from the system constants.
    kDynamic,
    // All 4 fetch constant component signs are kUnsigned - every swizzled
    // component (including constant 0/1 ones) is kUnsigned.
    kAllUnsigned,
    // All 4 fetch constant component signs are kSigned - every swizzled
    // component (including constant 0/1 ones) is kSigned.
    kAllSigned,
    // No fetch constant component sign is kSigned (but there's kUnsignedBiased
    // or kGamma) - only the unsigned view is needed, bias and gamma are still
    // dynamic as they depend on the swizzle.
    kNoneSigned,
  };
  static constexpr uint32_t kTextureSignStateBits = 2;
  static constexpr uint32_t kTextureSignStateFetchConstantCount = 16;
  // Exact mapping of the 8 sign bits of the fetch constant (dword_0 bits 2:9,
  // X/Y/Z/W, pre-swizzle) to a TextureSignState. The runtime swizzled signs
  // (texture_util::SwizzleSigns, or all kUnsigned for an invalid binding, which
  // then uses the same null image view for both signednesses) never
  // contradict the result.
  static TextureSignState GetTextureSignState(uint32_t fetch_signs) {
    fetch_signs &= 0xFF;
    if (fetch_signs == uint32_t(xenos::TextureSign::kUnsigned) * 0b01010101) {
      return TextureSignState::kAllUnsigned;
    }
    if (fetch_signs == uint32_t(xenos::TextureSign::kSigned) * 0b01010101) {
      return TextureSignState::kAllSigned;
    }
    for (uint32_t i = 0; i < 4; ++i) {
      if (((fetch_signs >> (i * 2)) & 0b11) ==
          uint32_t(xenos::TextureSign::kSigned)) {
        return TextureSignState::kDynamic;
      }
    }
    return TextureSignState::kNoneSigned;
  }
  // Whether pixel shaders read the kSpecConstantTextureSignStates
  // specialization constant (spirv_specialize_texture_sign).
  static bool IsTextureSignSpecializationEnabled();

  enum ConstantBuffer : uint32_t {
    kConstantBufferSystem,
    kConstantBufferFloatVertex,
    kConstantBufferFloatPixel,
    kConstantBufferBoolLoop,
    kConstantBufferFetch,
    kConstantBufferClipPlanes,
    kConstantBufferTessellation,

    kConstantBufferCount,
  };

  // The minimum limit for maxPerStageDescriptorStorageBuffers is 4, and for
  // maxStorageBufferRange it's 128 MB. These are the values of those limits on
  // Arm Mali as of November 2020. Xenia needs 512 MB shared memory to be bound,
  // therefore SSBOs must only be used for shared memory - all other storage
  // resources must be images or texel buffers.
  enum DescriptorSet : uint32_t {
    // According to the "Pipeline Layout Compatibility" section of the Vulkan
    // specification:
    // "Two pipeline layouts are defined to be "compatible for set N" if they
    //  were created with identically defined descriptor set layouts for sets
    //  zero through N, and if they were created with identical push constant
    //  ranges."
    // "Place the least frequently changing descriptor sets near the start of
    //  the pipeline layout, and place the descriptor sets representing the most
    //  frequently changing resources near the end. When pipelines are switched,
    //  only the descriptor set bindings that have been invalidated will need to
    //  be updated and the remainder of the descriptor set bindings will remain
    //  in place."
    // This is partially the reverse of the Direct3D 12's rule of placing the
    // most frequently changed descriptor sets in the beginning. Here all
    // descriptor sets with an immutable layout are placed first, in reverse
    // frequency of changing, and sets that may be different for different
    // pipeline states last.

    // Always the same descriptor set layouts for all pipeline layouts:

    // Never changed.
    kDescriptorSetSharedMemoryAndEdram,
    // Changed in case of changes in the data.
    kDescriptorSetConstants,

    // Mutable part of the pipeline layout:
    kDescriptorSetMutableLayoutsStart,

    // Rarely used at all, but may be changed at an unpredictable rate when
    // vertex textures are used (for example, for bones of an object, which may
    // consist of multiple draw commands with different materials).
    kDescriptorSetTexturesVertex = kDescriptorSetMutableLayoutsStart,
    // Per-material textures.
    kDescriptorSetTexturesPixel,

    kDescriptorSetCount,
  };
  static_assert(
      kDescriptorSetCount <= 4,
      "The number of descriptor sets used by translated shaders must be within "
      "the minimum Vulkan maxBoundDescriptorSets requirement of 4, which is "
      "the limit on most GPUs used in Android devices - Arm Mali, Imagination "
      "PowerVR, Qualcomm Adreno 6xx and older, as well as on old PC Nvidia "
      "drivers");

  // "Xenia Emulator Microcode Translator".
  // https://github.com/KhronosGroup/SPIRV-Headers/blob/c43a43c7cc3af55910b9bec2a71e3e8a622443cf/include/spirv/spir-v.xml#L79
  static constexpr uint32_t kSpirvMagicToolId = 26;

  struct Features {
#if !XE_PLATFORM_APPLE
    explicit Features(const ui::vulkan::VulkanDevice* vulkan_device);
#endif  // !XE_PLATFORM_APPLE
    explicit Features(bool all = false);

    unsigned int spirv_version;

    uint32_t max_storage_buffer_range;

    bool full_draw_index_uint32;

    bool vertex_pipeline_stores_and_atomics;
    bool fragment_stores_and_atomics;

    bool clip_distance;
    bool cull_distance;

    bool image_view_format_swizzle;

    bool signed_zero_inf_nan_preserve_float32;
    bool denorm_flush_to_zero_float32;
    bool rounding_mode_rte_float32;

    bool fragment_shader_sample_interlock;
    // Any interlock flavor available at all. When false but the FSI render
    // target path is forced (Android experiment), interlock instructions and
    // the SPV_EXT_fragment_shader_interlock extension are omitted - EDRAM
    // access stays bit-exact but unordered.
    bool fragment_shader_interlock;

    bool demote_to_helper_invocation;

    bool fragment_shader_barycentric;
    // Index the shared memory storage buffer array directly instead of a
    // switch over the bindings when the memory is split into several.
    bool storage_buffer_array_nonuniform_indexing;
    // Shared memory reads through a uniform texel buffer at binding 2.
    bool shared_memory_texel_buffer;
  };

  SpirvShaderTranslator(
      const Features& features, bool native_2x_msaa_with_attachments,
      bool native_2x_msaa_no_attachments, bool edram_fragment_shader_interlock,
      uint32_t draw_resolution_scale_x = 1,
      uint32_t draw_resolution_scale_y = 1,
#if !XE_PLATFORM_APPLE
      ui::vulkan::SpirvToolsContext* spirv_tools_context = nullptr,
#endif  // !XE_PLATFORM_APPLE
      bool spirv_optimize = true)
      : features_(features),
        native_2x_msaa_with_attachments_(native_2x_msaa_with_attachments),
        native_2x_msaa_no_attachments_(native_2x_msaa_no_attachments),
        edram_fragment_shader_interlock_(edram_fragment_shader_interlock),
        draw_resolution_scale_x_(draw_resolution_scale_x),
        draw_resolution_scale_y_(draw_resolution_scale_y),
#if !XE_PLATFORM_APPLE
        spirv_tools_context_(spirv_tools_context),
#endif  // !XE_PLATFORM_APPLE
        spirv_optimize_(spirv_optimize) {
  }

  uint64_t GetDefaultVertexShaderModification(
      uint32_t dynamic_addressable_register_count,
      Shader::HostVertexShaderType host_vertex_shader_type =
          Shader::HostVertexShaderType::kVertex) const override;
  uint64_t GetDefaultPixelShaderModification(
      uint32_t dynamic_addressable_register_count) const override;

  static constexpr uint32_t GetSharedMemoryStorageBufferCountLog2(
      uint32_t max_storage_buffer_range) {
    if (max_storage_buffer_range >= 512 * 1024 * 1024) {
      return 0;
    }
    if (max_storage_buffer_range >= 256 * 1024 * 1024) {
      return 1;
    }
    return 2;
  }
  uint32_t GetSharedMemoryStorageBufferCountLog2() const {
    return GetSharedMemoryStorageBufferCountLog2(
        features_.max_storage_buffer_range);
  }

  // Creates a special fragment shader without color outputs - this resets the
  // state of the translator.
  std::vector<uint8_t> CreateDepthOnlyFragmentShader();

  // Common functions useful not only for the translator, but also for EDRAM
  // emulation via conventional render targets.

  // Converts the color value externally clamped to [0, 31.875] to 7e3 floating
  // point, with zeros in bits 10:31, rounding to the nearest even.
  static spv::Id PreClampedFloat32To7e3(SpirvBuilder& builder,
                                        spv::Id f32_scalar,
                                        spv::Id ext_inst_glsl_std_450);
  // Same as PreClampedFloat32To7e3, but clamps the input to [0, 31.875].
  static spv::Id UnclampedFloat32To7e3(SpirvBuilder& builder,
                                       spv::Id f32_scalar,
                                       spv::Id ext_inst_glsl_std_450);
  // Arithmetic equivalents used to avoid bit-scan and variable-shift paths
  // on Vulkan drivers where those paths are unreliable.
  static spv::Id UnclampedFloat32To7e3Arithmetic(
      SpirvBuilder& builder, spv::Id f32_scalar,
      spv::Id ext_inst_glsl_std_450);
  // Converts the 7e3 number in bits [f10_shift, f10_shift + 10) to a 32-bit
  // float.
  static spv::Id Float7e3To32(SpirvBuilder& builder, spv::Id f10_uint_scalar,
                              uint32_t f10_shift, bool result_as_uint,
                              spv::Id ext_inst_glsl_std_450);
  static spv::Id Float7e3To32Arithmetic(SpirvBuilder& builder,
                                        spv::Id f10_uint_scalar,
                                        uint32_t f10_shift,
                                        bool result_as_uint);
  // Converts the depth value externally clamped to the representable [0, 2)
  // range to 20e4 floating point, with zeros in bits 24:31, rounding to the
  // nearest even or towards zero. If remap_from_0_to_0_5 is true, it's assumed
  // that 0...1 is pre-remapped to 0...0.5 in the input.
  static spv::Id PreClampedDepthTo20e4(SpirvBuilder& builder,
                                       spv::Id f32_scalar,
                                       bool round_to_nearest_even,
                                       bool remap_from_0_to_0_5,
                                       spv::Id ext_inst_glsl_std_450);
  // Converts the 20e4 number in bits [f24_shift, f24_shift + 10) to a 32-bit
  // float.
  static spv::Id Depth20e4To32(SpirvBuilder& builder, spv::Id f24_uint_scalar,
                               uint32_t f24_shift, bool remap_to_0_to_0_5,
                               bool result_as_uint,
                               spv::Id ext_inst_glsl_std_450);

 protected:
  void Reset() override;

  uint32_t GetModificationRegisterCount() const override;

  void StartTranslation() override;

  std::vector<uint8_t> CompleteTranslation() override;

  void PostTranslation() override;

  void ProcessLabel(uint32_t cf_index) override;
  void ProcessControlFlowInstructionBegin(uint32_t cf_index) override;

  void ProcessExecInstructionBegin(const ParsedExecInstruction& instr) override;
  void ProcessExecInstructionEnd(const ParsedExecInstruction& instr) override;
  void ProcessLoopStartInstruction(
      const ParsedLoopStartInstruction& instr) override;
  void ProcessLoopEndInstruction(
      const ParsedLoopEndInstruction& instr) override;
  void ProcessJumpInstruction(const ParsedJumpInstruction& instr) override;
  void ProcessAllocInstruction(const ParsedAllocInstruction& instr,
                               uint8_t export_eM) override;

  void ProcessVertexFetchInstruction(
      const ParsedVertexFetchInstruction& instr) override;
  void ProcessTextureFetchInstruction(
      const ParsedTextureFetchInstruction& instr) override;
  void ProcessAluInstruction(
      const ParsedAluInstruction& instr,
      uint8_t memexport_eM_potentially_written_before) override;

 private:
  struct TextureBinding {
    uint32_t fetch_constant;
    // Stacked and 3D are separate TextureBindings.
    xenos::FetchOpDimension dimension;
    bool is_signed;

    spv::Id variable;
  };

  struct SamplerBinding {
    uint32_t fetch_constant;
    xenos::TextureFilter mag_filter;
    xenos::TextureFilter min_filter;
    xenos::TextureFilter mip_filter;
    xenos::AnisoFilter aniso_filter;

    spv::Id variable;
  };

  // Builder helpers.
  spv::Id SpirvSmearScalarResultOrConstant(spv::Id scalar, spv::Id vector_type);

  Modification GetSpirvShaderModification() const {
    return Modification(current_translation().modification());
  }

  bool IsSpirvVertexShader() const {
    return is_vertex_shader() &&
           !Shader::IsHostVertexShaderTypeDomain(
               GetSpirvShaderModification().vertex.host_vertex_shader_type) &&
           !IsSpirvComputeShader();
  }
  bool IsSpirvTessEvalShader() const {
    return is_vertex_shader() &&
           Shader::IsHostVertexShaderTypeDomain(
               GetSpirvShaderModification().vertex.host_vertex_shader_type);
  }
  bool IsSpirvComputeShader() const {
    return is_vertex_shader() &&
           GetSpirvShaderModification().vertex.host_vertex_shader_type ==
               Shader::HostVertexShaderType::kMemExportCompute;
  }
  bool IsSpirvRectListAsTriangleStrip() const {
    return IsSpirvVertexShader() &&
           GetSpirvShaderModification().vertex.host_vertex_shader_type ==
               Shader::HostVertexShaderType::kRectangleListAsTriangleStrip;
  }

  bool IsExecutionModeEarlyFragmentTests() const {
    return is_pixel_shader() &&
           GetSpirvShaderModification().pixel.depth_stencil_mode ==
               Modification::DepthStencilMode::kEarlyHint &&
           !edram_fragment_shader_interlock_ &&
           current_shader().implicit_early_z_write_allowed();
  }

  uint32_t GetModificationInterpolatorMask() const {
    Modification modification = GetSpirvShaderModification();
    return is_vertex_shader() ? modification.vertex.interpolator_mask
                              : modification.pixel.interpolator_mask;
  }

  // Returns UINT32_MAX if PsParamGen doesn't need to be written.
  uint32_t GetPsParamGenInterpolator() const;

  // Must be called before emitting any SPIR-V operations that must be in a
  // block in translator callbacks to ensure that if the last instruction added
  // was something like OpBranch - in this case, an unreachable block is
  // created.
  void EnsureBuildPointAvailable();

  void StartVertexOrTessEvalShaderBeforeMain();
  void StartVertexOrTessEvalShaderInMain();
  void CompleteVertexOrTessEvalShaderInMain();
  void ResetUcodeInvocationStateInMain();
  void ResetVertexShaderInvocationStateInMain();
  void WriteVertexIndexToRegister0(spv::Id vertex_index);

  void StartFragmentShaderBeforeMain();
  void StartFragmentShaderInMain();
  void CompleteFragmentShaderInMain();

  // Updates the current flow control condition (to be called in the beginning
  // of exec and in jumps), closing the previous conditionals if needed.
  // However, if the condition is not different, the instruction-level predicate
  // conditional also won't be closed - this must be checked separately if
  // needed (for example, in jumps).
  void UpdateExecConditionals(ParsedExecInstruction::Type type,
                              uint32_t bool_constant_index, bool condition);
  // Opens or reopens the predicate check conditional for the instruction.
  // Should be called before processing a non-control-flow instruction.
  void UpdateInstructionPredication(bool predicated, bool condition);
  // Closes the instruction-level predicate conditional if it's open, useful if
  // a control flow instruction needs to do some code which needs to respect the
  // current exec conditional, but can't itself be predicated.
  void CloseInstructionPredication();
  // Closes conditionals opened by exec and instructions within them (but not by
  // labels) and updates the state accordingly.
  void CloseExecConditionals();

  spv::Id GetStorageAddressingIndex(
      InstructionStorageAddressingMode addressing_mode, uint32_t storage_index,
      bool is_float_constant = false);
  spv::Id LoadRegisterVec4(uint32_t reg, uint32_t component_mask = 0b1111);
  void StoreRegisterVec4(uint32_t reg, spv::Id value);
  void StoreRegisterScalar(uint32_t reg, uint32_t component, spv::Id value);
  // Loads unswizzled operand without sign modifiers as float4.
  spv::Id LoadOperandStorage(const InstructionOperand& operand);
  spv::Id ApplyOperandModifiers(spv::Id operand_value,
                                const InstructionOperand& original_operand,
                                bool invert_negate = false,
                                bool force_absolute = false);
  // Returns the requested components, with the operand's swizzle applied, in a
  // condensed form, but without negation / absolute value modifiers. The
  // storage is float4, no matter what the component count of original_operand
  // is (the storage will be either r# or c#, but the instruction may be
  // scalar).
  spv::Id GetUnmodifiedOperandComponents(
      spv::Id operand_storage, const InstructionOperand& original_operand,
      uint32_t components);
  spv::Id GetOperandComponents(spv::Id operand_storage,
                               const InstructionOperand& original_operand,
                               uint32_t components, bool invert_negate = false,
                               bool force_absolute = false) {
    return ApplyOperandModifiers(
        GetUnmodifiedOperandComponents(operand_storage, original_operand,
                                       components),
        original_operand, invert_negate, force_absolute);
  }
  // If components are identical, the same Id will be written to both outputs.
  void GetOperandScalarXY(spv::Id operand_storage,
                          const InstructionOperand& original_operand,
                          spv::Id& a_out, spv::Id& b_out,
                          bool invert_negate = false,
                          bool force_absolute = false);
  // Gets the absolute value of the loaded operand if it's not absolute already.
  spv::Id GetAbsoluteOperand(spv::Id operand_storage,
                             const InstructionOperand& original_operand);
  // The type of the value must be a float vector consisting of
  // xe::bit_count(result.GetUsedResultComponents()) elements, or (to replicate
  // a scalar into all used components) float, or the value can be spv::NoResult
  // if there's no result to store (like constants only).
  void StoreResult(const InstructionResult& result, spv::Id value);

  // For Shader Model 3 multiplication (+-0 or denormal * anything = +0),
  // replaces the value with +0 if the minimum of the two operands is 0. This
  // must be called with absolute values of operands - use GetAbsoluteOperand!
  bool IsGuestZeroMultiplyEnabled() const;
  // spirv_fast_finite_zero_multiply - the zero multiplication rule is
  // approximated without touching any product: all guest products are raw IEEE
  // multiplications, and the results of the scalar instructions that can
  // return infinity or NaN for finite operands (rcp, rsq, log, exp, sqrt and
  // their variants) are made finite with SanitizeFiniteFloat instead, so 0
  // multiplied by them is 0 anyway.
  bool IsFastFiniteZeroMultiplyActive() const;
  // Whether the zero multiplication rule is applied to the products
  // themselves - in vector mul / mad, and in dot products, dst and scalar
  // multiplications (the callers of ZeroIfAnyOperandIsZero). Both are false if
  // the rule is disabled or IsFastFiniteZeroMultiplyActive.
  bool IsVectorZeroMultiplyRuleActive() const;
  bool IsDotAndScalarZeroMultiplyRuleActive() const;
  // With spirv_guest_zero_multiply_nan_to_zero and allow_nan_to_zero, only
  // replaces NaN with +0 (cheaper approximation). Returns the value as is if
  // not IsDotAndScalarZeroMultiplyRuleActive.
  spv::Id ZeroIfAnyOperandIsZero(spv::Id value, spv::Id operand_0_abs,
                                 spv::Id operand_1_abs,
                                 bool allow_nan_to_zero = true);
  // The magnitude that SanitizeFiniteFloat clamps to. The square of it (and it
  // multiplied by any usual shading value) is still finite, so a clamped value
  // squared or scaled, and only then multiplied by 0, still gives 0. Also the
  // threshold from which muls_prev2 treats its operands as not finite with
  // IsFastFiniteZeroMultiplyActive.
  static constexpr float kFastFiniteLimit = 1.0e18f;
  // For a scalar float, clamps finite values and infinities to
  // +-kFastFiniteLimit and replaces NaN with +0, or, if nan_to_negative_limit,
  // with -kFastFiniteLimit (for logc, so muls_prev2 treats the logarithm of a
  // negative number the same as of 0). Doesn't check
  // IsFastFiniteZeroMultiplyActive.
  spv::Id SanitizeFiniteFloat(spv::Id value,
                              bool nan_to_negative_limit = false);
  // Reduces floating-point precision by truncating mantissa bits with rounding.
  // Used to match Xbox 360 Xenos GPU hardware approximation instructions
  // (RCP, RSQ, EXP, LOG, SQRT) that provide ~2^-21 relative error tolerance
  // instead of full IEEE-754 precision (equivalent to 21 vs 23 mantissa bits).
  spv::Id ReduceFloatPrecision(spv::Id value, uint32_t mantissa_bits);
  // Conditionally discard the current fragment. Changes the build point.
  void KillPixel(spv::Id condition,
                 uint8_t memexport_eM_potentially_written_before);
  // Return type is a xe::bit_count(result.GetUsedResultComponents())-component
  // float vector or a single float, depending on whether it's a reduction
  // instruction (check getTypeId of the result), or returns spv::NoResult if
  // nothing to store.
  spv::Id ProcessVectorAluOperation(
      const ParsedAluInstruction& instr,
      uint8_t memexport_eM_potentially_written_before, bool& predicate_written);
  // Returns a float value to write to the previous scalar register and to the
  // destination. If the return value is ps itself (in the retain_prev case),
  // returns spv::NoResult (handled as a special case, so if it's retain_prev,
  // but don't need to write to anywhere, no OpLoad(ps) will be done).
  spv::Id ProcessScalarAluOperation(
      const ParsedAluInstruction& instr,
      uint8_t memexport_eM_potentially_written_before, bool& predicate_written);

  // Perform endian swap of a uint scalar or vector.
  spv::Id EndianSwap32Uint(spv::Id value, spv::Id endian);
  // Perform endian swap of a uint4 vector.
  spv::Id EndianSwap128Uint4(spv::Id value, spv::Id endian);

  spv::Id LoadUint32FromSharedMemory(spv::Id address_dwords_int);
  // Loads the words at `base_address_dwords_int + word_offsets[i]` (offsets
  // ascending, at most 4, spanning at most 4 dwords) into `values_out`. With
  // the memory split into storage buffers selected by a switch, all the words
  // are loaded in one switch when they're in the same buffer, falling back to
  // per-word loads in the switch default otherwise.
  void LoadUint32sFromSharedMemory(spv::Id base_address_dwords_int,
                                   const int32_t* word_offsets,
                                   uint32_t word_count, spv::Id* values_out);
  // If `replace_mask` is provided, the bits specified in the mask will be
  // replaced with those from the value via OpAtomicAnd/Or.
  // Bits of `value` not in `replace_mask` will be ignored.
  void StoreUint32ToSharedMemory(spv::Id value, spv::Id address_dwords_int,
                                 spv::Id replace_mask = spv::NoResult);

  bool IsMemoryExportSupported() const {
    if (is_pixel_shader()) {
      return features_.fragment_stores_and_atomics;
    }
    return features_.vertex_pipeline_stores_and_atomics ||
           IsSpirvComputeShader();
  }

  bool IsMemoryExportUsed() const {
    return current_shader().memexport_eM_written() && IsMemoryExportSupported();
  }

  // Performs the memory export of the eM# in export_eM at the current point of
  // main (checks whether the export is allowed in the invocation, loads the
  // eA and eM# variables, and either calls a helper function, or with
  // spirv_memexport_function disabled, emits the export inline).
  // stream_slot is the memory export stream slot (see
  // kMaxMemExportSpecStreams) eA is statically known to have been written
  // for at this point, or kUnknownMemExportStreamSlot.
  void ExportToMemory(uint8_t export_eM,
                      uint32_t stream_slot = kUnknownMemExportStreamSlot);
  // Address validation, packing and storing. eA_vector is uint4, eM_written is
  // uint, eM_original is the float4 values indexed by the eM# index (only the
  // ones in export_eM are used). Must be called in the function the values
  // belong to.
  void ExportToMemoryBody(uint8_t export_eM, spv::Id eA_vector,
                          spv::Id eM_written, const spv::Id* eM_original,
                          bool allow_specialization);
  // bool - whether eA_vector (uint4) has the correct signs and exponents, and
  // the index doesn't overflow the mantissa bits.
  spv::Id GetMemExportAddressValid(spv::Id eA_vector);
  // The body of a per-stream memory export helper function - with the slot's
  // specialization constant provided by the pipeline, the address validation,
  // packing and storing for the exact format of the stream, otherwise calls
  // generic_function (with the same parameters as the function being built).
  void ExportToMemoryStreamBody(uint8_t export_eM, uint32_t stream_slot,
                                spv::Id eA_vector, spv::Id eM_written,
                                const spv::Id* eM_original,
                                bool allow_specialization,
                                spv::Function* generic_function);
  // Specialization constant booleans (spv::NoResult if not guarded) removing
  // the unneeded parts of the dynamic format path in
  // ExportToMemoryFormatAndStore.
  struct MemExportFormatGuards {
    // Whether the format switch case is needed.
    std::array<spv::Id, kMemExportFormatCaseCount> format_case_enabled;
    // Whether storing of elements of the size (log2 of bytes) is needed.
    std::array<spv::Id, 5> element_size_enabled;
    // For fixed-point formats.
    spv::Id any_signed;
    spv::Id none_unsigned;
    spv::Id any_normalized;
    spv::Id none_integer;
    spv::Id any_swap_red_blue;
    spv::Id none_no_swap_red_blue;
    // Whether xenos::Endian128 with the index is the only one used.
    std::array<spv::Id, 6> endian_only;
  };
  // Packing and storing for a specific format_info (uint, eA.z or a constant).
  // With guards (for the eA.z format_info), the parts of the code not needed
  // according to the kSpecConstantMemExportFormatMask and
  // kSpecConstantMemExportFlags specialization constants can be eliminated by
  // the driver (nothing is stored for the formats not enabled in them).
  void ExportToMemoryFormatAndStore(uint8_t export_eM, spv::Id eA_vector,
                                    spv::Id eM_written,
                                    const spv::Id* eM_original,
                                    spv::Id format_info,
                                    const MemExportFormatGuards* guards);
  // Emits the bodies of the memory export helper functions referenced by
  // ExportToMemory. Must be called after leaving main.
  void CompleteMemExportFunctions();
  spv::Id GetMemExportFormatSpecConstant();
  spv::Id GetMemExportStreamFormatSpecConstant(uint32_t stream_slot);
  spv::Id GetMemExportFormatMaskSpecConstant();
  spv::Id GetMemExportFlagsSpecConstant();
  // Creates the specialization constant operations for the level B guards.
  void GetMemExportFormatGuards(MemExportFormatGuards& guards_out);
  // The stream slot of a memory export stream float constant, or
  // kUnknownMemExportStreamSlot if it can't be specialized per-stream.
  uint32_t GetMemExportStreamSlot(uint32_t stream_constant) const;

  // The source may be a floating-point scalar or a vector.
  spv::Id PWLGammaToLinear(spv::Id gamma, bool gamma_pre_saturated);
  spv::Id LinearToPWLGamma(spv::Id linear, bool linear_pre_saturated);

  size_t FindOrAddTextureBinding(uint32_t fetch_constant,
                                 xenos::FetchOpDimension dimension,
                                 bool is_signed);
  size_t FindOrAddSamplerBinding(uint32_t fetch_constant,
                                 xenos::TextureFilter mag_filter,
                                 xenos::TextureFilter min_filter,
                                 xenos::TextureFilter mip_filter,
                                 xenos::AnisoFilter aniso_filter);
  // `texture_parameters` need to be set up except for `sampler`, which will be
  // set internally, optionally doing linear interpolation between the an
  // existing value and the new one (the result location may be the same as for
  // the first lerp endpoint, but not across signedness).
  void SampleTexture(spv::Builder::TextureParameters& texture_parameters,
                     spv::ImageOperandsMask image_operands_mask,
                     spv::Id image_unsigned, spv::Id image_signed,
                     spv::Id sampler, spv::Id is_any_unsigned,
                     spv::Id is_any_signed, spv::Id& result_unsigned_out,
                     spv::Id& result_signed_out,
                     spv::Id lerp_factor = spv::NoResult,
                     spv::Id lerp_first_unsigned = spv::NoResult,
                     spv::Id lerp_first_signed = spv::NoResult);
  // `texture_parameters` need to be set up except for `sampler`, which will be
  // set internally.
  spv::Id QueryTextureLod(spv::Builder::TextureParameters& texture_parameters,
                          spv::Id image_unsigned, spv::Id image_signed,
                          spv::Id sampler, spv::Id is_all_signed);

  spv::Id LoadMsaaSamplesFromFlags();
  // Whether it's possible and worth skipping running the translated shader for
  // 2x2 quads.
  bool FSI_IsDepthStencilEarly() const {
    assert_true(edram_fragment_shader_interlock_);
    return !is_depth_only_fragment_shader_ &&
           !current_shader().writes_depth() &&
           !current_shader().memexport_eM_written();
  }
  void FSI_LoadSampleMask(spv::Id msaa_samples);
  void FSI_LoadEdramOffsets(spv::Id msaa_samples);
  // The address must be a signed int. Whether the render target is 64bpp, if
  // present at all, must be a bool (if it's NoResult, 32bpp will be assumed).
  spv::Id FSI_AddSampleOffset(spv::Id sample_0_address, uint32_t sample_index,
                              spv::Id is_64bpp = spv::NoResult);
  // Updates main_fsi_sample_mask_. Must be called outside non-uniform control
  // flow because of taking derivatives of the fragment depth.
  void FSI_DepthStencilTest(spv::Id msaa_samples,
                            bool sample_mask_potentially_narrowed_previouly);

  // Alpha to coverage helper - tests one sample.
  // coverage_out is modified to include this sample if it passes.
  void FSI_AlphaToMaskSample(bool initialize, uint32_t sample_index,
                             float threshold_base, spv::Id threshold_offset,
                             float threshold_offset_scale, spv::Id alpha,
                             spv::Id& coverage_out);

  // Alpha to coverage main function.
  void FSI_AlphaToMask();
  // Returns the first and the second 32 bits as two uints.
  std::array<spv::Id, 2> FSI_ClampAndPackColor(spv::Id color_float4,
                                               spv::Id format_with_flags);
  std::array<spv::Id, 4> FSI_UnpackColor(std::array<spv::Id, 2> color_packed,
                                         spv::Id format_with_flags);
  // The bounds must have the same number of components as the color or alpha.
  spv::Id FSI_FlushNaNClampAndInBlending(spv::Id color_or_alpha,
                                         spv::Id is_fixed_point,
                                         spv::Id min_value, spv::Id max_value);
  spv::Id FSI_ApplyColorBlendFactor(spv::Id value, spv::Id is_fixed_point,
                                    spv::Id clamp_min_value,
                                    spv::Id clamp_max_value, spv::Id factor,
                                    spv::Id source_color, spv::Id source_alpha,
                                    spv::Id dest_color, spv::Id dest_alpha,
                                    spv::Id constant_color,
                                    spv::Id constant_alpha);
  spv::Id FSI_ApplyAlphaBlendFactor(spv::Id value, spv::Id is_fixed_point,
                                    spv::Id clamp_min_value,
                                    spv::Id clamp_max_value, spv::Id factor,
                                    spv::Id source_alpha, spv::Id dest_alpha,
                                    spv::Id constant_alpha);
  // If source_color_clamped, dest_color, constant_color_clamped are
  // spv::NoResult, will blend the alpha. Otherwise, will blend the color.
  // The result will be unclamped (color packing is supposed to clamp it).
  spv::Id FSI_BlendColorOrAlphaWithUnclampedResult(
      spv::Id is_fixed_point, spv::Id clamp_min_value, spv::Id clamp_max_value,
      spv::Id source_color_clamped, spv::Id source_alpha_clamped,
      spv::Id dest_color, spv::Id dest_alpha, spv::Id constant_color_clamped,
      spv::Id constant_alpha_clamped, spv::Id equation, spv::Id source_factor,
      spv::Id dest_factor);

  Features features_;
  bool native_2x_msaa_with_attachments_;
  bool native_2x_msaa_no_attachments_;
  uint32_t draw_resolution_scale_x_;
  uint32_t draw_resolution_scale_y_;
#if !XE_PLATFORM_APPLE
  ui::vulkan::SpirvToolsContext* spirv_tools_context_;
#endif  // !XE_PLATFORM_APPLE
  bool spirv_optimize_;

  // For safety with different drivers (even though fragment shader interlock in
  // SPIR-V only has one control flow requirement - that both begin and end must
  // be dynamically executed exactly once in this order), adhering to the more
  // strict control flow limitations of OpenGL (GLSL) fragment shader interlock,
  // that begin and end are called only on the outermost level of the control
  // flow of the main function, and that there are no returns before either
  // (there's a single return from the shader).
  bool edram_fragment_shader_interlock_;

  // Is currently writing the empty depth-only pixel shader, such as for depth
  // and stencil testing with fragment shader interlock.
  bool is_depth_only_fragment_shader_ = false;

  std::unique_ptr<SpirvBuilder> builder_;

  std::vector<spv::Id> id_vector_temp_;
  // For helper functions like operand loading, so they don't conflict with
  // id_vector_temp_ usage in bigger callbacks.
  std::vector<spv::Id> id_vector_temp_util_;
  std::vector<unsigned int> uint_vector_temp_;
  std::vector<unsigned int> uint_vector_temp_util_;

  spv::Id ext_inst_glsl_std_450_;

  spv::Id type_void_;

  union {
    struct {
      spv::Id type_bool_;
      spv::Id type_bool2_;
      spv::Id type_bool3_;
      spv::Id type_bool4_;
    };
    // Index = component count - 1.
    spv::Id type_bool_vectors_[4];
  };
  union {
    struct {
      spv::Id type_int_;
      spv::Id type_int2_;
      spv::Id type_int3_;
      spv::Id type_int4_;
    };
    spv::Id type_int_vectors_[4];
  };
  union {
    struct {
      spv::Id type_uint_;
      spv::Id type_uint2_;
      spv::Id type_uint3_;
      spv::Id type_uint4_;
    };
    spv::Id type_uint_vectors_[4];
  };
  union {
    struct {
      spv::Id type_float_;
      spv::Id type_float2_;
      spv::Id type_float3_;
      spv::Id type_float4_;
    };
    spv::Id type_float_vectors_[4];
  };

  spv::Id const_int_0_;
  spv::Id const_int4_0_;
  spv::Id const_uint_0_;
  spv::Id const_uint4_0_;
  union {
    struct {
      spv::Id const_float_0_;
      spv::Id const_float2_0_;
      spv::Id const_float3_0_;
      spv::Id const_float4_0_;
    };
    spv::Id const_float_vectors_0_[4];
  };
  union {
    struct {
      spv::Id const_float_1_;
      spv::Id const_float2_1_;
      spv::Id const_float3_1_;
      spv::Id const_float4_1_;
    };
    spv::Id const_float_vectors_1_[4];
  };
  // vec2(0.0, 1.0), to arbitrarily VectorShuffle non-constant and constant
  // components.
  spv::Id const_float2_0_1_;

  enum SystemConstantIndex : unsigned int {
    kSystemConstantFlags,
    kSystemConstantVertexIndexLoadAddress,
    kSystemConstantVertexIndexCount,
    kSystemConstantVertexIndexEndian,
    kSystemConstantVertexBaseIndex,
    kSystemConstantNdcScale,
    kSystemConstantPointVertexDiameterMin,
    kSystemConstantNdcOffset,
    kSystemConstantPointVertexDiameterMax,
    kSystemConstantPointConstantDiameter,
    kSystemConstantPointScreenDiameterToNdcRadius,
    kSystemConstantTextureSwizzledSigns,
    kSystemConstantTextureSwizzles,
    kSystemConstantTexturesResolved,
    kSystemConstantAlphaTestReference,
    kSystemConstantAlphaToMask,
    kSystemConstantEdram32bppTilePitchDwordsScaled,
    kSystemConstantEdramDepthBaseDwordsScaled,
    kSystemConstantColorExpBias,
    kSystemConstantEdramPolyOffsetFrontScale,
    kSystemConstantEdramPolyOffsetBackScale,
    kSystemConstantEdramPolyOffsetFrontOffset,
    kSystemConstantEdramPolyOffsetBackOffset,
    kSystemConstantEdramStencilFront,
    kSystemConstantEdramStencilBack,
    kSystemConstantEdramRTBaseDwordsScaled,
    kSystemConstantEdramRTFormatFlags,
    kSystemConstantEdramRTBlendFactorsOps,
    // Accessed as float4[2], not float2[4], due to std140 array stride
    // alignment.
    kSystemConstantEdramRTKeepMask,
    kSystemConstantEdramRTClamp,
    kSystemConstantEdramBlendConstant,
  };
  spv::Id uniform_system_constants_;
  spv::Id uniform_clip_plane_constants_;
  spv::Id uniform_float_constants_;
  spv::Id uniform_bool_loop_constants_;
  spv::Id uniform_fetch_constants_;

  spv::Id buffers_shared_memory_;
  spv::Id texel_buffer_shared_memory_ = spv::NoResult;
  spv::Id buffer_edram_;

  // Not using combined images and samplers because
  // maxPerStageDescriptorSamplers is often lower than
  // maxPerStageDescriptorSampledImages, and for every fetch constant, there
  // are, for regular fetches, two bindings (unsigned and signed).
  std::vector<TextureBinding> texture_bindings_;
  std::vector<SamplerBinding> sampler_bindings_;

  // VS as VS only - int.
  spv::Id input_vertex_index_;
  // VS as compute (kMemExportCompute) only - uint3.
  spv::Id input_global_invocation_id_;
  // VS as TES only - int.
  spv::Id input_primitive_id_;
  // VS as TES only - float3 (barycentric coordinates).
  spv::Id input_tess_coord_;
  // PS, only when needed - float2.
  spv::Id input_point_coordinates_;
  // PS, only when needed - float4.
  spv::Id input_fragment_coordinates_;
  // PS, only when needed - bool.
  spv::Id input_front_facing_;
  // PS, only when needed - int[1].
  spv::Id input_sample_mask_;

  // PS, barycentric coordinate inputs (when fragment_shader_barycentric is
  // enabled) - float3.
  spv::Id input_barycentric_coord_;
  spv::Id input_barycentric_coord_no_persp_;

  // PS, per-vertex interpolator arrays for barycentric interpolation (when
  // fragment_shader_barycentric is enabled). Stores the array variable
  // (float4[3]) for each interpolator.
  std::array<spv::Id, xenos::kMaxInterpolators> input_interpolators_per_vertex_;

  // VS output or PS input, only the ones that are needed (spv::NoResult for the
  // unneeded interpolators), indexed by the guest interpolator index - float4.
  // The Qualcomm Adreno driver has strict requirements for stage linkage - as
  // Xenia uses separate variables, not an array (so the interpolation
  // qualifiers can be applied to each element separately), the interpolators
  // must also be separate variables in the other stage, including the geometry
  // shader (not just an array assuming that consecutive locations will be
  // linked as consecutive array elements, on Qualcomm, they won't be linked at
  // all).
  std::array<spv::Id, xenos::kMaxInterpolators> input_output_interpolators_;

  // VS, only for HostVertexShaderType::kPointListAsTriangleStrip when needed
  // for the PS - float2.
  spv::Id output_point_coordinates_;
  // VS, only when needed - float.
  spv::Id output_point_size_;

  enum OutputPerVertexMember : unsigned int {
    kOutputPerVertexMemberPosition,
    kOutputPerVertexMemberCount,
  };
  spv::Id output_per_vertex_;
  unsigned int output_per_vertex_clip_distance_member_index_ = 0;
  unsigned int output_per_vertex_cull_distance_member_index_ = 0;

  // VS, only for HostVertexShaderType::kRectangleListAsTriangleStrip.
  bool main_vertex_rect_list_as_triangle_strip_ = false;
  // uint (lower 2 bits of the expanded host vertex index).
  spv::Id var_main_rect_list_strip_vertex_;
  // int3 (guest indices for the 3 rectangle vertices after base addition).
  spv::Id var_main_rect_list_guest_vertex_indices_;
  // float4[3] (guest clip-space positions for the 3 rectangle vertices).
  spv::Id var_main_rect_list_guest_positions_;
  // For used interpolators only: float4[3].
  std::array<spv::Id, xenos::kMaxInterpolators>
      var_main_rect_list_guest_interpolators_;

  // Function-scoped variables for fragment color data.
  // Used by both FSI and FBO paths so that color values can be read back
  // (e.g., for alpha test). For FBO, these are copied to output_fragment_data_
  // at the end of the shader.
  std::array<spv::Id, xenos::kMaxColorRenderTargets>
      output_or_var_fragment_data_;

  // FBO only: Actual framebuffer color attachment outputs (Output storage).
  // These are write-only and populated at the end of the shader from
  // output_or_var_fragment_data_.
  std::array<spv::Id, xenos::kMaxColorRenderTargets> output_fragment_data_;

  // Fragment shader depth output (gl_FragDepth).
  // With fragment shader interlock, a variable in the main function.
  // Otherwise, the depth output (only created if shader writes depth).
  spv::Id output_or_var_fragment_depth_;

  // Fragment shader sample mask output (gl_SampleMask).
  // Only used for alpha-to-coverage in non-FSI mode.
  // For FSI mode, sample mask is handled via main_fsi_sample_mask_.
  spv::Id output_fragment_sample_mask_;

  std::vector<spv::Id> main_interface_;
  spv::Function* function_main_;
  spv::Id main_system_constant_flags_;
  // bool.
  spv::Id var_main_predicate_;
  // uint4.
  spv::Id var_main_loop_count_;
  // int4.
  spv::Id var_main_loop_address_;
  // int.
  spv::Id var_main_address_register_;
  // float.
  spv::Id var_main_previous_scalar_;
  // `base + index * stride` in dwords from the last vfetch_full as it may be
  // needed by vfetch_mini - int.
  spv::Id var_main_vfetch_address_;
  // float.
  spv::Id var_main_tfetch_lod_;
  // float3.
  spv::Id var_main_tfetch_gradients_h_;
  spv::Id var_main_tfetch_gradients_v_;
  // float4[register_count()].
  spv::Id var_main_registers_;
  // When spirv_scalar_registers is active and registers aren't dynamically
  // indexed: individual Function-scoped float variables [reg * 4 + comp] so
  // mobile compilers (Adreno) can promote live channels to SSA registers
  // without spilling a large vec4[N] local array to private scratch memory.
  bool use_scalar_registers_ = false;
  std::vector<spv::Id> var_main_register_scalars_;
  // spirv_debug_ps_output <= -200: raw unsigned sample of one fetch.
  spv::Id var_debug_fetch_ = spv::NoResult;
  // kSpecConstantTextureSignStates, created on the first use.
  spv::Id spec_texture_sign_states_ = spv::NoResult;
  spv::Id GetTextureSignStatesSpecConstant();
  bool IsDebugPsTarget() const;
  // Memory export variables are created only when needed.
  // float4.
  spv::Id var_main_memexport_address_;
  // Each is float4.
  spv::Id var_main_memexport_data_[ucode::kMaxMemExportElementCount];
  // Bit field of which eM# elements have been written so far by the invocation
  // since the last memory write - uint.
  spv::Id var_main_memexport_data_written_;
  // If memory export is disabled in certain invocations or (if emulating some
  // primitive types without a geometry shader) at specific guest vertex loop
  // iterations because the translated shader is executed multiple times for the
  // same guest vertex or pixel, this contains whether memory export is allowed
  // in the current execution of the translated code.
  // bool.
  spv::Id main_memexport_allowed_;
  // Memory export helper functions (spirv_memexport_function) by the export_eM
  // mask, and by 0 for the generic function (the stream is not known
  // statically), or 1 + the stream slot for the per-stream function, with the
  // body emitted in CompleteTranslation. Parameters: eA (uint4), eM_written
  // (uint), then a float4 for each eM# in the mask, ascending.
  struct MemExportFunction {
    spv::Function* function = nullptr;
    spv::Block* entry = nullptr;
  };
  std::array<std::array<MemExportFunction, 1 + kMaxMemExportSpecStreams>,
             size_t(1) << ucode::kMaxMemExportElementCount>
      memexport_functions_;
  // Returns the function for the export_eM mask and the stream slot (or the
  // generic one for kUnknownMemExportStreamSlot), creating its entry if
  // needed (the build point is preserved).
  MemExportFunction& GetMemExportFunction(uint8_t export_eM,
                                          uint32_t stream_slot);
  // For spirv_specialize_memexport per-stream specialization - the stream slot
  // of the stream constant the current eA value is known to have been written
  // from by a canonical eA write, at the current point of the guest control
  // flow (tracked in the order of translation), or
  // kUnknownMemExportStreamSlot. Only valid along straight-line control flow -
  // an unconditional, non-predicated canonical eA write sets it, and anything
  // that may make the eA value different or unknown (any other eA write, a
  // label that may be jumped to, loops, calls, returns, jumps, `alloc export`
  // that resets eA) resets it.
  uint32_t current_memexport_stream_slot_ = kUnknownMemExportStreamSlot;
  // Whether the exec control flow instruction currently being translated is
  // unconditional.
  bool current_exec_unconditional_ = false;
  // The numbers of calls to per-stream and to generic memory export functions
  // emitted (for diagnostics).
  uint32_t memexport_per_stream_sites_ = 0;
  uint32_t memexport_generic_sites_ = 0;
  // Whether an eA write in the shader that is not the canonical
  // `mad eA, r#, c#, c#stream` (ParsedAluInstruction::
  // GetMemExportStreamConstant) may be used for exporting eM# data, so the
  // stream constants may not describe all the possible export formats.
  // Non-canonical eA writes are harmless if no eM# may have been written since
  // the last flush before them, and no eM# write follows them before the next
  // `alloc export` (which resets eA) or an unconditional end, in the
  // straight-line control flow (like the `mad eA, c#.yyyy, c#.yyyy, c#.yyyy`
  // at the end of Halo: Reach memory exporting vertex shaders) - any other
  // control flow instruction while pending is treated as tainting.
  bool memexport_eA_noncanonical_ = false;
  bool memexport_eA_noncanonical_pending_ = false;
  // kSpecConstantMemExportFormat, created on the first use.
  spv::Id spec_memexport_format_ = spv::NoResult;
  // kSpecConstantMemExportStreamBase + slot, created on the first use.
  std::array<spv::Id, kMaxMemExportSpecStreams> spec_memexport_stream_format_;
  // kSpecConstantMemExportFormatMask and kSpecConstantMemExportFlags, created
  // on the first use.
  spv::Id spec_memexport_format_mask_ = spv::NoResult;
  spv::Id spec_memexport_flags_ = spv::NoResult;
  // VS only - float3 (special exports).
  spv::Id var_main_point_size_edge_flag_kill_vertex_;
  // PS, only when needed - bool.
  spv::Id var_main_kill_pixel_;
  // PS, when writing to color render targets - uint.
  // Whether color buffers have been written to, if not written on the taken
  // execution path, don't export according to Direct3D 9 register documentation
  // (some games rely on this behavior).
  // Used by both FSI and FBO paths for proper alpha test / alpha-to-coverage
  // behavior.
  spv::Id var_main_fsi_color_written_;
  // Loaded by FSI_LoadSampleMask.
  // Can be modified on the outermost control flow level in the main function.
  // 0:3 - Per-sample coverage at the current stage of the shader's execution.
  //       Affected by things like gl_SampleMaskIn, early or late depth /
  //       stencil (always resets bits for failing, no matter if need to defer
  //       writing), alpha to coverage.
  // 4:7 - Depth write deferred mask - when early depth / stencil resulted in a
  //       different value for the sample (like different stencil if the test
  //       failed), but can't write it before running the shader because it's
  //       not known if the sample will be discarded by the shader, alphatest or
  //       AtoC.
  // Early depth / stencil rejection of the pixel is possible when both 0:3 and
  // 4:7 are zero.
  spv::Id main_fsi_sample_mask_;
  // Loaded by FSI_LoadEdramOffsets.
  // Including the depth render target base.
  spv::Id main_fsi_address_depth_;
  // Not including the render target base.
  spv::Id main_fsi_offset_32bpp_;
  spv::Id main_fsi_offset_64bpp_;
  // Loaded by FSI_DepthStencilTest for early depth / stencil, the depth /
  // stencil values to write at the end of the shader if the specified in
  // main_fsi_sample_mask_ and if the samples were not discarded later after the
  // early test.
  std::array<spv::Id, 4> main_fsi_late_write_depth_stencil_;
  spv::Block* main_fsi_early_depth_stencil_execute_quad_merge_;
  spv::Block* main_loop_header_;
  spv::Block* main_loop_continue_;
  spv::Block* main_loop_merge_;
  spv::Id main_loop_pc_next_;
  // VS only, for HostVertexShaderType::kRectangleListAsTriangleStrip.
  spv::Block* main_rect_list_loop_header_;
  spv::Block* main_rect_list_loop_continue_;
  spv::Block* main_rect_list_loop_merge_;
  // int (0..2), OpPhi in main_rect_list_loop_header_.
  spv::Id main_rect_list_loop_vertex_index_;
  // int, produced in main_rect_list_loop_continue_ and consumed by the OpPhi in
  // main_rect_list_loop_header_.
  spv::Id main_rect_list_loop_vertex_index_next_;
  spv::Block* main_switch_header_;
  std::unique_ptr<spv::Instruction> main_switch_op_;
  // Whether the program counter dispatch (loop + switch) is used. Without
  // it, either there are no jumps, or forward_jump_mode_ is used.
  bool main_switch_used_ = false;
  // Forward-only jumps (Shader::jumps_forward_only) are translated as
  // sequential segments, each executed only if skip_target <= its first
  // control flow index; a taken jump stores its target in skip_target.
  // Unlike the dispatch loop, this keeps guest registers out of loop-carried
  // state, which otherwise forces drivers to spill them to scratch memory.
  bool forward_jump_mode_ = false;
  spv::Id var_main_skip_target_ = spv::NoResult;
  spv::Block* forward_segment_merge_ = nullptr;
  void OpenForwardSegment(uint32_t cf_index);
  void CloseForwardSegment();
  // Structured guest loops in forward_jump_mode_ (innermost last).
  struct StructuredLoop {
    // Merge of `if (skip_target <= loop cf index)`.
    spv::Block* guard_merge;
    // Merge of `if (count != 0)` around the SPIR-V loop.
    spv::Block* enter_merge;
    spv::Block* loop_header;
    spv::Block* loop_continue;
    spv::Block* loop_merge;
    uint32_t body_address;
  };
  std::vector<StructuredLoop> structured_loops_;
  // spirv_structurize_forward_jumps_nested: in forward_jump_mode_, if the
  // jumps can be expressed as properly nested if / if-else constructs (see
  // BuildNestedJumpPlan), they're translated this way instead of skip_target
  // guards around every segment.
  bool nested_jump_mode_ = false;
  struct NestedJumpAction {
    // false - open `if (!taken) { ... }` merging at merge_cf_index.
    // true - this unconditional jump ends the then-part of the innermost
    // construct (merging right after the jump); turn it into an if-else, with
    // the else-part merging at merge_cf_index.
    bool begin_else;
    uint32_t merge_cf_index;
  };
  // Keyed by the control flow index of the jump.
  std::unordered_map<uint32_t, NestedJumpAction> nested_jump_actions_;
  struct NestedJumpConstruct {
    // The selection header is finished when the construct is closed, as the
    // false target (else or merge) is not known until then.
    spv::Block* header;
    spv::Id condition_not_taken;
    spv::Block* then_block;
    spv::Block* else_block;
    spv::Block* merge_block;
    uint32_t else_cf_index;
    uint32_t merge_cf_index;
  };
  std::vector<NestedJumpConstruct> nested_jump_constructs_;
  bool BuildNestedJumpPlan();
  // Closes constructs merging at cf_index, and begins the else-part if needed.
  void NestedJumpsEnterControlFlowIndex(uint32_t cf_index);
  void CloseNestedJumpConstruct();
  spv::SelectionControlMask GetGuestBranchSelectionControl() const;
  spv::Block* main_switch_merge_;
  std::vector<spv::Id> main_switch_next_pc_phi_operands_;

  // If the exec bool constant / predicate conditional is open, block after it
  // (not added to the function yet).
  spv::Block* cf_exec_conditional_merge_;
  // If the instruction-level predicate conditional is open, block after it (not
  // added to the function yet).
  spv::Block* cf_instruction_predicate_merge_;
  // When cf_exec_conditional_merge_ is not null:
  // If the current exec conditional is based on a bool constant: the number of
  // the bool constant.
  // If it's based on the predicate value: kCfExecBoolConstantPredicate.
  uint32_t cf_exec_bool_constant_or_predicate_;
  static constexpr uint32_t kCfExecBoolConstantPredicate = UINT32_MAX;
  // When cf_exec_conditional_merge_ is not null, the expected bool constant or
  // predicate value for the current exec conditional.
  bool cf_exec_condition_;
  // When cf_instruction_predicate_merge_ is not null, the expected predicate
  // value for the current or the last instruction.
  bool cf_instruction_predicate_condition_;
  // Whether there was a `setp` in the current exec before the current
  // instruction, thus instruction-level predicate value can be different than
  // the exec-level predicate value, and can't merge two execs with the same
  // predicate condition anymore.
  bool cf_exec_predicate_written_;
};

}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_SPIRV_SHADER_TRANSLATOR_H_
