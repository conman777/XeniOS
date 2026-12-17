/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_VULKAN_VULKAN_DIRECT_RESOLVE_BLIT_SHADER_H_
#define XENIA_GPU_VULKAN_VULKAN_DIRECT_RESOLVE_BLIT_SHADER_H_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "third_party/glslang/SPIRV/GLSL.std.450.h"
#include "xenia/base/assert.h"
#include "xenia/gpu/spirv_builder.h"
#include "xenia/gpu/spirv_compatibility.h"
#include "xenia/gpu/spirv_shader_translator.h"
#include "xenia/gpu/vulkan/vulkan_direct_resolve_blit_key.h"

// The fragment shader generator of vulkan_direct_rt_to_texture_blit_resolve
// (see VulkanRenderTargetCache). Kept in a header with no dependencies on the
// Vulkan backend, so every shader variant can also be generated and validated
// offline (spirv-val) by a host tool.

namespace xe {
namespace gpu {
namespace vulkan {

// Generates the SPIR-V of the fragment shader for the key.
inline void BuildDirectResolveBlitShaderCode(
    DirectResolveBlitShaderKey key,
    const DirectResolveBlitShaderEnvironment& environment,
    std::vector<unsigned int>& shader_code) {
  // The shader must give exactly what these stages would produce in sequence
  // (every operation is the same as in them, in the same order, so the result
  // is the same as long as the driver evaluates the same floating-point
  // operations the same way in compute and fragment shaders):
  // 1. GetDumpPipeline - host render target texel to the EDRAM bits.
  // 2. resolve_full_32bpp / resolve_full_64bpp (XeResolveLoad4RGBAColors and
  //    XePack32bpp4Pixels / XePack64bpp4Pixels) - EDRAM bits to float, the
  //    sample sum, the exponent bias, the red / blue swap, to the guest
  //    texture bits.
  // 3. The texture load shader - the guest texture bits to the host texel.
  // The endian swaps of the resolve and of the load are the same (checked by
  // the texture cache) and cancel each other.
  // For depth (DirectResolveBlitSource::kDepth), see
  // VulkanRenderTargetCache::PrepareDirectResolveDepth.

  std::vector<spv::Id> id_vector_temp;
  std::vector<unsigned int> uint_vector_temp;
  SpirvBuilder builder(spv::Spv_1_0,
                       (SpirvShaderTranslator::kSpirvMagicToolId << 16) | 1,
                       nullptr);
  spv::Id ext_inst_glsl_std_450 = builder.import("GLSL.std.450");
  builder.addCapability(spv::CapabilityShader);
  builder.setMemoryModel(spv::AddressingModelLogical, spv::MemoryModelGLSL450);
  builder.setSource(spv::SourceLanguageUnknown, 0);

  spv::Id type_void = builder.makeVoidType();
  spv::Id type_int = builder.makeIntType(32);
  spv::Id type_int2 = builder.makeVectorType(type_int, 2);
  spv::Id type_uint = builder.makeUintType(32);
  spv::Id type_uint4 = builder.makeVectorType(type_uint, 4);
  spv::Id type_float = builder.makeFloatType(32);
  spv::Id type_float2 = builder.makeVectorType(type_float, 2);
  spv::Id type_float4 = builder.makeVectorType(type_float, 4);

  // 16_16 and 16_16_16_16 are read as the raw 16-bit integers through the
  // ownership transfer view (like in the dump), everything else (including
  // the depth aspect) as float.
  bool source_is_uint = key.source == DirectResolveBlitSource::kFixed16;
  // At most one way of taking the samples.
  assert_true(uint32_t(key.source_4x_average) + uint32_t(key.source_1x_as_4x) +
                  uint32_t(key.source_2x) + uint32_t(key.source_4x_single) <=
              1);
  assert_true(!key.source_2x_average || key.source_2x);
  bool source_is_multisampled = key.source_4x_average != 0 ||
                                key.source_2x != 0 ||
                                key.source_4x_single != 0;
  // The sum of 4 samples - of a 4x MSAA pixel, or of 2x2 pixels of a 1x
  // source.
  bool source_average =
      key.source_4x_average != 0 || key.source_1x_as_4x != 0;
  // The number of samples summed (4 as above, or both samples of a 2x MSAA
  // pixel).
  uint32_t sample_count =
      source_average ? 4 : (key.source_2x_average != 0 ? 2 : 1);
  // 8_8_8_8 averaged - converted through the 8-bit integers like in the dump
  // and the full resolve (without the average, the texels are passed through).
  bool source_is_unorm8_average =
      key.source == DirectResolveBlitSource::kUNormTexels && sample_count > 1;
  // The result is packed to 16-bit UNORM by the resolve.
  bool pack_unorm16 =
      key.dest_pack == DirectResolveBlitDestPack::kBySource &&
      ((key.source == DirectResolveBlitSource::kFloat16As7e3 &&
        !key.source_7e3_bits_as_unorm) ||
       key.source == DirectResolveBlitSource::kFixed16);
  // The result is packed to 8-bit UNORM by the resolve (XePackR8G8B8A8UNorm).
  bool pack_unorm8 = source_is_unorm8_average ||
                     key.dest_pack == DirectResolveBlitDestPack::kUNorm8;
  // The result is packed to float16 by the resolve (pack_half_2x16).
  bool pack_float16 = key.dest_pack == DirectResolveBlitDestPack::kFloat16;
  // Only the conversions of the color sources to these formats exist.
  assert_true(key.dest_pack == DirectResolveBlitDestPack::kBySource ||
              (key.source == DirectResolveBlitSource::kFloat16As7e3 &&
               !key.source_7e3_bits_as_unorm));

  std::vector<spv::Id> main_interface;

  // Output.
  spv::Id output_color = builder.createVariable(
      spv::NoPrecision, spv::StorageClassOutput, type_float4,
      "xe_direct_resolve_blit_color");
  builder.addDecoration(output_color, spv::DecorationLocation, 0);
  main_interface.push_back(output_color);

  // Source render target.
  // Generating SPIR-V 1.0, no need to add bindings to the entry point's
  // interface until SPIR-V 1.4.
  spv::Id source_texture = builder.createVariable(
      spv::NoPrecision, spv::StorageClassUniformConstant,
      builder.makeImageType(source_is_uint ? type_uint : type_float, spv::Dim2D,
                            false, false, source_is_multisampled, 1,
                            spv::ImageFormatUnknown),
      "xe_direct_resolve_blit_source");
  builder.addDecoration(source_texture, spv::DecorationDescriptorSet, 0);
  builder.addDecoration(source_texture, spv::DecorationBinding, 0);

  // Push constants (DirectResolveBlitConstants).
  id_vector_temp.clear();
  id_vector_temp.push_back(type_int2);
  id_vector_temp.push_back(type_float);
  id_vector_temp.push_back(type_float);
  spv::Id type_push_constants = builder.makeStructType(
      id_vector_temp, "XeDirectResolveBlitPushConstants");
  builder.addMemberName(type_push_constants, 0, "source_offset");
  builder.addMemberDecoration(
      type_push_constants, 0, spv::DecorationOffset,
      int(offsetof(DirectResolveBlitConstants, source_offset)));
  builder.addMemberName(type_push_constants, 1, "rgb_scale");
  builder.addMemberDecoration(
      type_push_constants, 1, spv::DecorationOffset,
      int(offsetof(DirectResolveBlitConstants, rgb_scale)));
  builder.addMemberName(type_push_constants, 2, "alpha_scale");
  builder.addMemberDecoration(
      type_push_constants, 2, spv::DecorationOffset,
      int(offsetof(DirectResolveBlitConstants, alpha_scale)));
  builder.addDecoration(type_push_constants, spv::DecorationBlock);
  spv::Id push_constants = builder.createVariable(
      spv::NoPrecision, spv::StorageClassPushConstant, type_push_constants,
      "xe_direct_resolve_blit_push_constants");

  // Destination pixel coordinates.
  spv::Id input_fragment_coord = builder.createVariable(
      spv::NoPrecision, spv::StorageClassInput, type_float4, "gl_FragCoord");
  builder.addDecoration(input_fragment_coord, spv::DecorationBuiltIn,
                        static_cast<int>(spv::BuiltIn::FragCoord));
  main_interface.push_back(input_fragment_coord);

  // Begin the main function.
  std::vector<spv::Id> main_param_types;
  std::vector<std::vector<spv::Decoration>> main_precisions;
  spv::Block* main_entry;
  spv::Function* main_function =
      builder.makeFunctionEntry(spv::NoPrecision, type_void, "main",
                                main_param_types, main_precisions, &main_entry);

  spv::Id const_float_0 = builder.makeFloatConstant(0.0f);
  spv::Id const_float_1 = builder.makeFloatConstant(1.0f);

  // Source pixel coordinates - the destination (texture) pixel plus the origin
  // of the resolved region in the render target.
  uint_vector_temp.clear();
  uint_vector_temp.push_back(0);
  uint_vector_temp.push_back(1);
  spv::Id dest_pixel_coord = builder.createUnaryOp(
      spv::OpConvertFToS, type_int2,
      builder.createRvalueSwizzle(
          spv::NoPrecision, type_float2,
          builder.createLoad(input_fragment_coord, spv::NoPrecision),
          uint_vector_temp));
  id_vector_temp.clear();
  id_vector_temp.push_back(builder.makeIntConstant(0));
  spv::Id source_offset = builder.createLoad(
      builder.createAccessChain(spv::StorageClassPushConstant, push_constants,
                                id_vector_temp),
      spv::NoPrecision);
  spv::Id source_pixel_coord = builder.createBinOp(
      spv::OpIAdd, type_int2, dest_pixel_coord, source_offset);

  // Fetch the samples and convert them to what the resolve shader unpacks
  // from the EDRAM, and sum them. For the average of 4 samples, the resolve
  // shader adds, to the EDRAM sample at (0, 0) of the pixel, the samples at
  // (0, 1), (1, 0) and (1, 1) in this order, and the dump writes the host
  // sample (x | (y << 1)) to the EDRAM sample at (x, y) of the pixel - so the
  // host samples are added in the order 0, 2, 1, 3 (the order matters for
  // the rounding). With source_1x_as_4x, the EDRAM sample at (x, y) of the
  // resolved pixel is the pixel of the 1x source at twice the coordinates of
  // the resolved pixel plus (x, y).
  // With source_2x, the EDRAM sample row of the guest sample 0 (the top one)
  // of a pixel is followed by the row of the guest sample 1 (the resolve
  // shader adds the latter to the former for the average), and the dump
  // writes the host sample environment.msaa_2x_host_samples[guest sample] to
  // them. With source_4x_single, the guest sample (x << 1) | y is the EDRAM
  // sample at (x, y) of the pixel (XeEdramOffsetBytes), which is the host
  // sample x | (y << 1) as above.
  static const int32_t kSampleOrder[4] = {0, 2, 1, 3};
  spv::Id source_image = builder.createLoad(source_texture, spv::NoPrecision);
  if (key.source_1x_as_4x) {
    id_vector_temp.clear();
    id_vector_temp.push_back(builder.makeIntConstant(2));
    id_vector_temp.push_back(builder.makeIntConstant(2));
    source_pixel_coord = builder.createBinOp(
        spv::OpIMul, type_int2, source_pixel_coord,
        builder.makeCompositeConstant(type_int2, id_vector_temp));
  }
  spv::Id value = spv::NoResult;
  for (uint32_t i = 0; i < sample_count; ++i) {
    spv::Builder::TextureParameters source_texture_parameters = {};
    source_texture_parameters.sampler = source_image;
    source_texture_parameters.coords = source_pixel_coord;
    if (source_is_multisampled) {
      int32_t host_sample;
      if (key.source_2x) {
        host_sample = int32_t(environment.msaa_2x_host_samples
                                  [key.source_2x_average
                                       ? i
                                       : (uint32_t(key.source_sample) & 1)]);
      } else if (key.source_4x_single) {
        host_sample = int32_t(((uint32_t(key.source_sample) & 1) << 1) |
                              (uint32_t(key.source_sample) >> 1));
      } else {
        host_sample = kSampleOrder[i];
      }
      source_texture_parameters.sample = builder.makeIntConstant(host_sample);
    } else {
      if (key.source_1x_as_4x && kSampleOrder[i]) {
        id_vector_temp.clear();
        id_vector_temp.push_back(builder.makeIntConstant(kSampleOrder[i] & 1));
        id_vector_temp.push_back(builder.makeIntConstant(kSampleOrder[i] >> 1));
        source_texture_parameters.coords = builder.createBinOp(
            spv::OpIAdd, type_int2, source_pixel_coord,
            builder.makeCompositeConstant(type_int2, id_vector_temp));
      }
      source_texture_parameters.lod = builder.makeIntConstant(0);
    }
    spv::Id source_fetched = builder.createTextureCall(
        spv::NoPrecision, source_is_uint ? type_uint4 : type_float4, false,
        true, false, false, false, source_texture_parameters,
        spv::ImageOperandsMaskNone);
    spv::Id sample_value = spv::NoResult;
    switch (key.source) {
      case DirectResolveBlitSource::kUNormTexels: {
        if (source_is_unorm8_average) {
          // The dump: every component of 8_8_8_8 multiplied by 255, 0.5
          // added, truncated to the integer. The resolve
          // (XeUnpackR8G8B8A8UNorm): the integers multiplied by 1 / 255.
          id_vector_temp.clear();
          for (uint32_t j = 0; j < 4; ++j) {
            id_vector_temp.push_back(builder.makeFloatConstant(0.5f));
          }
          spv::Id sample_uint = builder.createUnaryOp(
              spv::OpConvertFToU, type_uint4,
              builder.createBinOp(
                  spv::OpFAdd, type_float4,
                  builder.createBinOp(spv::OpVectorTimesScalar, type_float4,
                                      source_fetched,
                                      builder.makeFloatConstant(255.0f)),
                  builder.makeCompositeConstant(type_float4, id_vector_temp)));
          sample_value = builder.createBinOp(
              spv::OpVectorTimesScalar, type_float4,
              builder.createUnaryOp(spv::OpConvertUToF, type_float4,
                                    sample_uint),
              builder.makeFloatConstant(1.0f / 255.0f));
        } else {
          // The dump packs the UNORM value to the same bits the host texel
          // has, and the texture is loaded with the same bits in the same
          // host format - the normalized value is passed through.
          sample_value = source_fetched;
        }
      } break;
      case DirectResolveBlitSource::kFloat16As7e3: {
        // The dump: float16 clamped and converted to 7e3 (rounding to 10
        // bits), the alpha saturated and rounded to 2 bits. The resolve
        // (XeUnpackR10G10B10A2Float): 7e3 to float32 (exact), the alpha
        // divided by 3. With source_7e3_bits_as_unorm, the resolve copies the
        // bits instead, and the texture load gives the 10-bit 7e3 encodings
        // divided by 1023, and the alpha divided by 3 (as UNORM texels).
        spv::Id components[4];
        for (uint32_t j = 0; j < 3; ++j) {
          spv::Id component_float =
              builder.createCompositeExtract(source_fetched, type_float, j);
          spv::Id component_7e3 =
              environment.arithmetic_7e3_conversion
                  ? SpirvShaderTranslator::UnclampedFloat32To7e3Arithmetic(
                        builder, component_float, ext_inst_glsl_std_450)
                  : SpirvShaderTranslator::UnclampedFloat32To7e3(
                        builder, component_float, ext_inst_glsl_std_450);
          if (key.source_7e3_bits_as_unorm) {
            components[j] = builder.createBinOp(
                spv::OpFMul, type_float,
                builder.createUnaryOp(spv::OpConvertUToF, type_float,
                                      component_7e3),
                builder.makeFloatConstant(1.0f / 1023.0f));
          } else {
            components[j] =
                environment.arithmetic_7e3_conversion
                    ? SpirvShaderTranslator::Float7e3To32Arithmetic(
                          builder, component_7e3, 0, false)
                    : SpirvShaderTranslator::Float7e3To32(
                          builder, component_7e3, 0, false,
                          ext_inst_glsl_std_450);
          }
        }
        spv::Id alpha_saturated = builder.createTriBuiltinCall(
            type_float, ext_inst_glsl_std_450, GLSLstd450NClamp,
            builder.createCompositeExtract(source_fetched, type_float, 3),
            const_float_0, const_float_1);
        spv::Id alpha_2_bits = builder.createUnaryOp(
            spv::OpConvertFToU, type_uint,
            builder.createBinOp(
                spv::OpFAdd, type_float,
                builder.createBinOp(spv::OpFMul, type_float, alpha_saturated,
                                    builder.makeFloatConstant(3.0f)),
                builder.makeFloatConstant(0.5f)));
        components[3] = builder.createBinOp(
            spv::OpFMul, type_float,
            builder.createUnaryOp(spv::OpConvertUToF, type_float, alpha_2_bits),
            builder.makeFloatConstant(float(1.0 / 3.0)));
        id_vector_temp.clear();
        for (uint32_t j = 0; j < 4; ++j) {
          id_vector_temp.push_back(components[j]);
        }
        sample_value =
            builder.createCompositeConstruct(type_float4, id_vector_temp);
      } break;
      case DirectResolveBlitSource::kFixed16: {
        // The dump: the raw 16 bits of every component. The resolve
        // (XeUnpackR16G16Edram / XeUnpackR16G16B16A16Edram): sign-extended,
        // multiplied by 32 / 32767, not below -32, the components missing in
        // 16_16 are 0.
        uint32_t component_count = key.source_is_rg ? 2 : 4;
        spv::Id const_uint_16 = builder.makeUintConstant(16);
        id_vector_temp.clear();
        for (uint32_t j = 0; j < 4; ++j) {
          if (j >= component_count) {
            id_vector_temp.push_back(const_float_0);
            continue;
          }
          spv::Id component_signed = builder.createBinOp(
              spv::OpShiftRightArithmetic, type_int,
              builder.createUnaryOp(
                  spv::OpBitcast, type_int,
                  builder.createBinOp(
                      spv::OpShiftLeftLogical, type_uint,
                      builder.createCompositeExtract(source_fetched, type_uint,
                                                     j),
                      const_uint_16)),
              const_uint_16);
          id_vector_temp.push_back(builder.createBinBuiltinCall(
              type_float, ext_inst_glsl_std_450, GLSLstd450FMax,
              builder.makeFloatConstant(-32.0f),
              builder.createBinOp(
                  spv::OpFMul, type_float,
                  builder.createUnaryOp(spv::OpConvertSToF, type_float,
                                        component_signed),
                  builder.makeFloatConstant(float(32.0 / 32767.0)))));
        }
        sample_value =
            builder.createCompositeConstruct(type_float4, id_vector_temp);
      } break;
      case DirectResolveBlitSource::kDepth: {
        // The depth aspect as a float (0...1 for kD24S8, 0...0.5 for kD24FS8).
        spv::Id source_depth32 =
            builder.createCompositeExtract(source_fetched, type_float, 0);
        // The dump (GetDumpPipeline): the 24-bit guest depth.
        spv::Id guest_depth24;
        if (key.depth_source_float24) {
          guest_depth24 = SpirvShaderTranslator::PreClampedDepthTo20e4(
              builder, source_depth32, environment.depth_float24_round, true,
              ext_inst_glsl_std_450);
        } else {
          guest_depth24 = builder.createUnaryOp(
              spv::OpConvertFToU, type_uint,
              builder.createUnaryBuiltinCall(
                  type_float, ext_inst_glsl_std_450, GLSLstd450RoundEven,
                  builder.createBinOp(
                      spv::OpFMul, type_float, source_depth32,
                      builder.makeFloatConstant(float(0xFFFFFF)))));
        }
        // The texture load: the 24 bits to float32.
        spv::Id texture_depth32;
        if (key.depth_dest_float24) {
          // texture_load_depth_float (XeFloat20e4To32, the full 0...2 range).
          texture_depth32 = SpirvShaderTranslator::Depth20e4To32(
              builder, guest_depth24, 0, false, false, ext_inst_glsl_std_450);
        } else {
          // texture_load_depth_unorm (XeUNorm24To32): (n + (n >> 23)) / 2^24.
          texture_depth32 = builder.createBinOp(
              spv::OpFMul, type_float,
              builder.createUnaryOp(
                  spv::OpConvertUToF, type_float,
                  builder.createBinOp(
                      spv::OpIAdd, type_uint, guest_depth24,
                      builder.createBinOp(spv::OpShiftRightLogical, type_uint,
                                          guest_depth24,
                                          builder.makeUintConstant(23)))),
              builder.makeFloatConstant(1.0f / 16777216.0f));
        }
        // Only the red component exists in the texture.
        id_vector_temp.clear();
        id_vector_temp.push_back(texture_depth32);
        id_vector_temp.push_back(const_float_0);
        id_vector_temp.push_back(const_float_0);
        id_vector_temp.push_back(const_float_1);
        sample_value =
            builder.createCompositeConstruct(type_float4, id_vector_temp);
      } break;
    }
    value = i ? builder.createBinOp(spv::OpFAdd, type_float4, value,
                                    sample_value)
              : sample_value;
  }

  if (pack_unorm16 || pack_unorm8 || pack_float16) {
    // The exponent bias (with the 1 / 4 or the 1 / 2 of the sample average) -
    // for the red, the green and the blue, and for the alpha, separately,
    // because the resolve doesn't scale the alpha of 7e3 unless the
    // destination is floating-point (alpha_scale is 1 then).
    id_vector_temp.clear();
    id_vector_temp.push_back(builder.makeIntConstant(1));
    spv::Id rgb_scale = builder.createLoad(
        builder.createAccessChain(spv::StorageClassPushConstant, push_constants,
                                  id_vector_temp),
        spv::NoPrecision);
    id_vector_temp.clear();
    id_vector_temp.push_back(builder.makeIntConstant(2));
    spv::Id alpha_scale = builder.createLoad(
        builder.createAccessChain(spv::StorageClassPushConstant, push_constants,
                                  id_vector_temp),
        spv::NoPrecision);
    spv::Id scaled_components[4];
    for (uint32_t i = 0; i < 4; ++i) {
      scaled_components[i] = builder.createBinOp(
          spv::OpFMul, type_float,
          builder.createCompositeExtract(value, type_float, i),
          i < 3 ? rgb_scale : alpha_scale);
    }
    id_vector_temp.clear();
    for (uint32_t i = 0; i < 4; ++i) {
      id_vector_temp.push_back(scaled_components[i]);
    }
    value = builder.createCompositeConstruct(type_float4, id_vector_temp);
  }

  if (key.swap_red_blue) {
    // After the exponent bias, as in the resolve shaders.
    uint_vector_temp.clear();
    uint_vector_temp.push_back(2);
    uint_vector_temp.push_back(1);
    uint_vector_temp.push_back(0);
    uint_vector_temp.push_back(3);
    value = builder.createRvalueSwizzle(spv::NoPrecision, type_float4, value,
                                        uint_vector_temp);
  }

  if (pack_unorm8) {
    // The resolve (XePackR8G8B8A8UNorm): saturated, multiplied by 255, 0.5
    // added, truncated to the integer. The texture (a UNORM8 texel loaded
    // with a raw copy): the integer divided by 255 (the conversion to the
    // attachment format gives the integer back).
    id_vector_temp.clear();
    for (uint32_t i = 0; i < 4; ++i) {
      id_vector_temp.push_back(const_float_0);
    }
    spv::Id const_float4_0 =
        builder.makeCompositeConstant(type_float4, id_vector_temp);
    id_vector_temp.clear();
    for (uint32_t i = 0; i < 4; ++i) {
      id_vector_temp.push_back(const_float_1);
    }
    spv::Id const_float4_1 =
        builder.makeCompositeConstant(type_float4, id_vector_temp);
    id_vector_temp.clear();
    for (uint32_t i = 0; i < 4; ++i) {
      id_vector_temp.push_back(builder.makeFloatConstant(0.5f));
    }
    spv::Id const_float4_0_5 =
        builder.makeCompositeConstant(type_float4, id_vector_temp);
    spv::Id packed = builder.createUnaryOp(
        spv::OpConvertFToU, type_uint4,
        builder.createBinOp(
            spv::OpFAdd, type_float4,
            builder.createBinOp(
                spv::OpVectorTimesScalar, type_float4,
                builder.createTriBuiltinCall(
                    type_float4, ext_inst_glsl_std_450, GLSLstd450NClamp, value,
                    const_float4_0, const_float4_1),
                builder.makeFloatConstant(255.0f)),
            const_float4_0_5));
    value = builder.createBinOp(
        spv::OpVectorTimesScalar, type_float4,
        builder.createUnaryOp(spv::OpConvertUToF, type_float4, packed),
        builder.makeFloatConstant(1.0f / 255.0f));
  }

  if (pack_unorm16) {
    // The resolve (XePackR16G16UNorm / XePackR16G16B16A16UNorm): saturated,
    // multiplied by 65535, 0.5 added, truncated to the integer.
    id_vector_temp.clear();
    for (uint32_t i = 0; i < 4; ++i) {
      id_vector_temp.push_back(const_float_0);
    }
    spv::Id const_float4_0 =
        builder.makeCompositeConstant(type_float4, id_vector_temp);
    id_vector_temp.clear();
    for (uint32_t i = 0; i < 4; ++i) {
      id_vector_temp.push_back(const_float_1);
    }
    spv::Id const_float4_1 =
        builder.makeCompositeConstant(type_float4, id_vector_temp);
    id_vector_temp.clear();
    for (uint32_t i = 0; i < 4; ++i) {
      id_vector_temp.push_back(builder.makeFloatConstant(0.5f));
    }
    spv::Id const_float4_0_5 =
        builder.makeCompositeConstant(type_float4, id_vector_temp);
    spv::Id packed = builder.createUnaryOp(
        spv::OpConvertFToU, type_uint4,
        builder.createBinOp(
            spv::OpFAdd, type_float4,
            builder.createBinOp(
                spv::OpVectorTimesScalar, type_float4,
                builder.createTriBuiltinCall(
                    type_float4, ext_inst_glsl_std_450, GLSLstd450NClamp, value,
                    const_float4_0, const_float4_1),
                builder.makeFloatConstant(65535.0f)),
            const_float4_0_5));
    // The texture: the integer divided by 65535 - either as a UNORM16 texel
    // itself (the conversion to the attachment format gives the integer
    // back), or by the R[G[BA]]16UNormToFloat load shader.
    value = builder.createBinOp(
        spv::OpVectorTimesScalar, type_float4,
        builder.createUnaryOp(spv::OpConvertUToF, type_float4, packed),
        builder.makeFloatConstant(float(1.0 / 65535.0)));
  }

  if ((pack_unorm16 && key.encoding != 0) || pack_float16) {
    {
      // pack_unorm16 with the kUNorm16ToHalf encoding: the load shader rounds
      // to float16 with packHalf2x16 - do the same rounding here, so the
      // value written to the float16 attachment is already representable, and
      // its conversion is exact.
      // pack_float16: the resolve (XePack64bpp4Pixels for
      // k_16_16_16_16_FLOAT) packs the red and the green, and the blue and
      // the alpha, with pack_half_2x16, without clamping, and the texture is
      // loaded with a raw copy to a float16 format - the same rounding by the
      // same function here.
      spv::Id rounded_components[4];
      for (uint32_t i = 0; i < 2; ++i) {
        uint_vector_temp.clear();
        uint_vector_temp.push_back(2 * i);
        uint_vector_temp.push_back(2 * i + 1);
        spv::Id rounded_pair = builder.createUnaryBuiltinCall(
            type_float2, ext_inst_glsl_std_450, GLSLstd450UnpackHalf2x16,
            builder.createUnaryBuiltinCall(
                type_uint, ext_inst_glsl_std_450, GLSLstd450PackHalf2x16,
                builder.createRvalueSwizzle(spv::NoPrecision, type_float2,
                                            value, uint_vector_temp)));
        rounded_components[2 * i] =
            builder.createCompositeExtract(rounded_pair, type_float, 0);
        rounded_components[2 * i + 1] =
            builder.createCompositeExtract(rounded_pair, type_float, 1);
      }
      id_vector_temp.clear();
      for (uint32_t i = 0; i < 4; ++i) {
        id_vector_temp.push_back(rounded_components[i]);
      }
      value = builder.createCompositeConstruct(type_float4, id_vector_temp);
    }
  }

  builder.createStore(value, output_color);

  // End the main function and make it the entry point.
  builder.leaveFunction();
  builder.addExecutionMode(main_function, spv::ExecutionModeOriginUpperLeft);
  spv::Instruction* entry_point =
      builder.addEntryPoint(spv::ExecutionModelFragment, main_function, "main");
  for (spv::Id interface_id : main_interface) {
    entry_point->addIdOperand(interface_id);
  }

  // Serialize the shader code.
  shader_code.clear();
  builder.dump(shader_code);
}

}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_VULKAN_VULKAN_DIRECT_RESOLVE_BLIT_SHADER_H_
