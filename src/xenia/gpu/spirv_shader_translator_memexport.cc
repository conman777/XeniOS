/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2024 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/gpu/spirv_shader_translator.h"

#include <array>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "third_party/fmt/include/fmt/format.h"
#include "third_party/glslang/SPIRV/GLSL.std.450.h"
#include "xenia/base/assert.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/math.h"
#include "xenia/gpu/spirv_compatibility.h"
#include "xenia/gpu/ucode.h"

DECLARE_bool(spirv_memexport_function);
DECLARE_bool(spirv_specialize_memexport_guard);

namespace xe {
namespace gpu {

uint32_t SpirvShaderTranslator::GetMemExportElementBytesLog2(
    xenos::ColorFormat format) {
  // Must match the cases in ExportToMemoryFormatAndStore.
  switch (format) {
    case xenos::ColorFormat::k_8:
    case xenos::ColorFormat::k_8_A:
    case xenos::ColorFormat::k_8_B:
      return 0;
    case xenos::ColorFormat::k_1_5_5_5:
    case xenos::ColorFormat::k_5_6_5:
    case xenos::ColorFormat::k_6_5_5:
    case xenos::ColorFormat::k_8_8:
    case xenos::ColorFormat::k_4_4_4_4:
    case xenos::ColorFormat::k_16:
    case xenos::ColorFormat::k_16_FLOAT:
      return 1;
    case xenos::ColorFormat::k_8_8_8_8:
    case xenos::ColorFormat::k_8_8_8_8_A:
    case xenos::ColorFormat::k_8_8_8_8_AS_16_16_16_16:
    case xenos::ColorFormat::k_2_10_10_10:
    case xenos::ColorFormat::k_2_10_10_10_AS_16_16_16_16:
    case xenos::ColorFormat::k_10_11_11:
    case xenos::ColorFormat::k_10_11_11_AS_16_16_16_16:
    case xenos::ColorFormat::k_11_11_10:
    case xenos::ColorFormat::k_11_11_10_AS_16_16_16_16:
    case xenos::ColorFormat::k_16_16:
    case xenos::ColorFormat::k_16_16_FLOAT:
    case xenos::ColorFormat::k_32_FLOAT:
      return 2;
    case xenos::ColorFormat::k_16_16_16_16:
    case xenos::ColorFormat::k_16_16_16_16_FLOAT:
    case xenos::ColorFormat::k_32_32_FLOAT:
      return 3;
    case xenos::ColorFormat::k_32_32_32_32_FLOAT:
      return 4;
    default:
      return UINT32_MAX;
  }
}

uint32_t SpirvShaderTranslator::GetMemExportFormatSpec(
    const uint32_t* stream_format_dwords, size_t stream_count) {
  bool format_found = false;
  bool formats_different = false;
  bool subdword_found = false;
  uint32_t first_format_info = 0;
  for (size_t i = 0; i < stream_count; ++i) {
    uint32_t format_info = stream_format_dwords[i] & kMemExportFormatInfoMask;
    if (!format_found) {
      format_found = true;
      first_format_info = format_info;
    } else if (format_info != first_format_info) {
      formats_different = true;
    }
    // UINT32_MAX (unsupported, nothing stored) is not a sub-dword format.
    if (GetMemExportElementBytesLog2(
            xenos::ColorFormat((format_info >> 8) & 0b111111)) < 2) {
      subdword_found = true;
    }
  }
  if (!format_found) {
    return 0;
  }
  if (!formats_different) {
    return kMemExportFormatSpecExact | first_format_info;
  }
  if (!subdword_found) {
    return kMemExportFormatSpecNoSubdword;
  }
  return 0;
}

// The format switch cases with the indices below this use the numeric format
// (signed, normalized) bits of the format info, the rest are floating-point.
static constexpr uint32_t kMemExportFixedPointFormatCaseCount = 13;

uint32_t SpirvShaderTranslator::GetMemExportFormatCase(
    xenos::ColorFormat format) {
  // Must match the cases in ExportToMemoryFormatAndStore.
  switch (format) {
    case xenos::ColorFormat::k_8:
    case xenos::ColorFormat::k_8_A:
    case xenos::ColorFormat::k_8_B:
      return 0;
    case xenos::ColorFormat::k_1_5_5_5:
      return 1;
    case xenos::ColorFormat::k_5_6_5:
      return 2;
    case xenos::ColorFormat::k_6_5_5:
      return 3;
    case xenos::ColorFormat::k_8_8_8_8:
    case xenos::ColorFormat::k_8_8_8_8_A:
    case xenos::ColorFormat::k_8_8_8_8_AS_16_16_16_16:
      return 4;
    case xenos::ColorFormat::k_2_10_10_10:
    case xenos::ColorFormat::k_2_10_10_10_AS_16_16_16_16:
      return 5;
    case xenos::ColorFormat::k_8_8:
      return 6;
    case xenos::ColorFormat::k_4_4_4_4:
      return 7;
    case xenos::ColorFormat::k_10_11_11:
    case xenos::ColorFormat::k_10_11_11_AS_16_16_16_16:
      return 8;
    case xenos::ColorFormat::k_11_11_10:
    case xenos::ColorFormat::k_11_11_10_AS_16_16_16_16:
      return 9;
    case xenos::ColorFormat::k_16:
      return 10;
    case xenos::ColorFormat::k_16_16:
      return 11;
    case xenos::ColorFormat::k_16_16_16_16:
      return 12;
    // kMemExportFixedPointFormatCaseCount.
    case xenos::ColorFormat::k_16_FLOAT:
      return 13;
    case xenos::ColorFormat::k_16_16_FLOAT:
      return 14;
    case xenos::ColorFormat::k_16_16_16_16_FLOAT:
      return 15;
    case xenos::ColorFormat::k_32_FLOAT:
      return 16;
    case xenos::ColorFormat::k_32_32_FLOAT:
      return 17;
    case xenos::ColorFormat::k_32_32_32_32_FLOAT:
      return 18;
    // kMemExportFormatCaseCount.
    default:
      return UINT32_MAX;
  }
}

void SpirvShaderTranslator::GetMemExportFormatMaskSpec(
    const uint32_t* stream_format_dwords, size_t stream_count,
    uint32_t& format_mask_spec_out, uint32_t& flags_spec_out) {
  format_mask_spec_out = 0;
  flags_spec_out = 0;
  if (!stream_count) {
    return;
  }
  uint32_t format_mask_spec = kMemExportFormatMaskSpecActive;
  uint32_t flags_spec = kMemExportFlagsSpecActive;
  for (size_t i = 0; i < stream_count; ++i) {
    uint32_t format_info = stream_format_dwords[i] & kMemExportFormatInfoMask;
    xenos::ColorFormat format =
        xenos::ColorFormat((format_info >> 8) & 0b111111);
    uint32_t format_case = GetMemExportFormatCase(format);
    if (format_case == UINT32_MAX) {
      // Nothing is stored for unsupported formats.
      continue;
    }
    uint32_t element_bytes_log2 = GetMemExportElementBytesLog2(format);
    assert_true(element_bytes_log2 <= 4);
    format_mask_spec |= UINT32_C(1) << format_case;
    flags_spec |= UINT32_C(1)
                  << (kMemExportFlagsSpecElementSizeShift + element_bytes_log2);
    flags_spec |= UINT32_C(1)
                  << (kMemExportFlagsSpecEndianShift + (format_info & 0b111));
    flags_spec |= (format_info & (UINT32_C(1) << 19))
                      ? kMemExportFlagsSpecSwapRedBlue
                      : kMemExportFlagsSpecNoSwapRedBlue;
    if (format_case < kMemExportFixedPointFormatCaseCount) {
      flags_spec |= (format_info & (UINT32_C(1) << 16))
                        ? kMemExportFlagsSpecSigned
                        : kMemExportFlagsSpecUnsigned;
      // The bit is set for non-normalized (integer) formats.
      flags_spec |= (format_info & (UINT32_C(1) << 17))
                        ? kMemExportFlagsSpecInteger
                        : kMemExportFlagsSpecNormalized;
    }
  }
  format_mask_spec_out = format_mask_spec;
  flags_spec_out = flags_spec;
}

namespace {
struct MemExportSpecializationInfo {
  uint32_t per_stream_sites;
  uint32_t generic_sites;
  bool specialization_used;
};
std::mutex memexport_specialization_info_mutex;
std::unordered_map<uint64_t, MemExportSpecializationInfo>
    memexport_specialization_info;
}  // namespace

bool SpirvShaderTranslator::GetMemExportSpecializationInfo(
    uint64_t ucode_data_hash, uint32_t& per_stream_sites_out,
    uint32_t& generic_sites_out, bool& specialization_used_out) {
  std::lock_guard<std::mutex> lock(memexport_specialization_info_mutex);
  auto it = memexport_specialization_info.find(ucode_data_hash);
  if (it == memexport_specialization_info.end()) {
    per_stream_sites_out = 0;
    generic_sites_out = 0;
    specialization_used_out = false;
    return false;
  }
  per_stream_sites_out = it->second.per_stream_sites;
  generic_sites_out = it->second.generic_sites;
  specialization_used_out = it->second.specialization_used;
  return true;
}

spv::Id SpirvShaderTranslator::GetMemExportFormatSpecConstant() {
  if (spec_memexport_format_ == spv::NoResult) {
    // Default 0 - dynamic.
    spec_memexport_format_ = builder_->makeUintConstant(0, true);
    builder_->addDecoration(spec_memexport_format_, spv::DecorationSpecId,
                            int(kSpecConstantMemExportFormat));
    builder_->addName(spec_memexport_format_, "xe_memexport_format");
  }
  return spec_memexport_format_;
}

spv::Id SpirvShaderTranslator::GetMemExportStreamFormatSpecConstant(
    uint32_t stream_slot) {
  assert_true(stream_slot < kMaxMemExportSpecStreams);
  spv::Id& spec_stream_format = spec_memexport_stream_format_[stream_slot];
  if (spec_stream_format == spv::NoResult) {
    // Default 0 - dynamic.
    spec_stream_format = builder_->makeUintConstant(0, true);
    builder_->addDecoration(
        spec_stream_format, spv::DecorationSpecId,
        int(kSpecConstantMemExportStreamBase + stream_slot));
    builder_->addName(
        spec_stream_format,
        fmt::format("xe_memexport_stream_format_{}", stream_slot).c_str());
  }
  return spec_stream_format;
}

spv::Id SpirvShaderTranslator::GetMemExportFormatMaskSpecConstant() {
  if (spec_memexport_format_mask_ == spv::NoResult) {
    // Default - all format cases enabled (dynamic).
    spec_memexport_format_mask_ = builder_->makeUintConstant(UINT32_MAX, true);
    builder_->addDecoration(spec_memexport_format_mask_, spv::DecorationSpecId,
                            int(kSpecConstantMemExportFormatMask));
    builder_->addName(spec_memexport_format_mask_, "xe_memexport_format_mask");
  }
  return spec_memexport_format_mask_;
}

spv::Id SpirvShaderTranslator::GetMemExportFlagsSpecConstant() {
  if (spec_memexport_flags_ == spv::NoResult) {
    // Default - everything is possible (dynamic).
    spec_memexport_flags_ = builder_->makeUintConstant(UINT32_MAX, true);
    builder_->addDecoration(spec_memexport_flags_, spv::DecorationSpecId,
                            int(kSpecConstantMemExportFlags));
    builder_->addName(spec_memexport_flags_, "xe_memexport_flags");
  }
  return spec_memexport_flags_;
}

void SpirvShaderTranslator::GetMemExportFormatGuards(
    MemExportFormatGuards& guards_out) {
  // Only the operations allowed for shaders in OpSpecConstantOp in SPIR-V 1.0
  // (OpBitwiseAnd, OpIEqual, OpINotEqual) are used.
  spv::Id format_mask = GetMemExportFormatMaskSpecConstant();
  spv::Id flags = GetMemExportFlagsSpecConstant();
  spv::Id const_uint_0 = builder_->makeUintConstant(0);
  std::vector<spv::Id> spec_operands;
  const std::vector<unsigned int> spec_literals;
  auto spec_binary = [&](spv::Op op, spv::Id type, spv::Id a,
                         spv::Id b) -> spv::Id {
    spec_operands.clear();
    spec_operands.push_back(a);
    spec_operands.push_back(b);
    return builder_->createSpecConstantOp(op, type, spec_operands,
                                          spec_literals);
  };
  auto spec_any_bit_set = [&](spv::Id value, uint32_t bits) -> spv::Id {
    return spec_binary(spv::OpINotEqual, type_bool_,
                       spec_binary(spv::OpBitwiseAnd, type_uint_, value,
                                   builder_->makeUintConstant(bits)),
                       const_uint_0);
  };
  auto spec_no_bits_set = [&](spv::Id value, uint32_t bits) -> spv::Id {
    return spec_binary(spv::OpIEqual, type_bool_,
                       spec_binary(spv::OpBitwiseAnd, type_uint_, value,
                                   builder_->makeUintConstant(bits)),
                       const_uint_0);
  };
  for (uint32_t i = 0; i < kMemExportFormatCaseCount; ++i) {
    guards_out.format_case_enabled[i] =
        spec_any_bit_set(format_mask, UINT32_C(1) << i);
  }
  for (uint32_t i = 0; i < uint32_t(guards_out.element_size_enabled.size());
       ++i) {
    guards_out.element_size_enabled[i] = spec_any_bit_set(
        flags, UINT32_C(1) << (kMemExportFlagsSpecElementSizeShift + i));
  }
  guards_out.any_signed = spec_any_bit_set(flags, kMemExportFlagsSpecSigned);
  guards_out.none_unsigned =
      spec_no_bits_set(flags, kMemExportFlagsSpecUnsigned);
  guards_out.any_normalized =
      spec_any_bit_set(flags, kMemExportFlagsSpecNormalized);
  guards_out.none_integer = spec_no_bits_set(flags, kMemExportFlagsSpecInteger);
  guards_out.any_swap_red_blue =
      spec_any_bit_set(flags, kMemExportFlagsSpecSwapRedBlue);
  guards_out.none_no_swap_red_blue =
      spec_no_bits_set(flags, kMemExportFlagsSpecNoSwapRedBlue);
  spv::Id endians =
      spec_binary(spv::OpBitwiseAnd, type_uint_, flags,
                  builder_->makeUintConstant(UINT32_C(0xFF)
                                             << kMemExportFlagsSpecEndianShift));
  for (uint32_t i = 0; i < uint32_t(guards_out.endian_only.size()); ++i) {
    guards_out.endian_only[i] = spec_binary(
        spv::OpIEqual, type_bool_, endians,
        builder_->makeUintConstant(UINT32_C(1)
                                   << (kMemExportFlagsSpecEndianShift + i)));
  }
}

uint32_t SpirvShaderTranslator::GetMemExportStreamSlot(
    uint32_t stream_constant) const {
  // Must be the same order as in the pipeline cache.
  const std::set<uint32_t>& stream_constants =
      current_shader().memexport_stream_constants();
  auto it = stream_constants.find(stream_constant);
  if (it == stream_constants.end()) {
    return kUnknownMemExportStreamSlot;
  }
  size_t stream_slot = size_t(std::distance(stream_constants.begin(), it));
  return stream_slot < kMaxMemExportSpecStreams ? uint32_t(stream_slot)
                                                : kUnknownMemExportStreamSlot;
}

SpirvShaderTranslator::MemExportFunction&
SpirvShaderTranslator::GetMemExportFunction(uint8_t export_eM,
                                            uint32_t stream_slot) {
  assert_true(stream_slot == kUnknownMemExportStreamSlot ||
              stream_slot < kMaxMemExportSpecStreams);
  MemExportFunction& memexport_function =
      memexport_functions_[export_eM]
                          [stream_slot != kUnknownMemExportStreamSlot
                               ? 1 + stream_slot
                               : 0];
  if (!memexport_function.function) {
    spv::Block* previous_build_point = builder_->getBuildPoint();
    std::vector<spv::Id> parameter_types;
    parameter_types.push_back(type_uint4_);
    parameter_types.push_back(type_uint_);
    for (uint32_t eM_index = 0; eM_index < ucode::kMaxMemExportElementCount;
         ++eM_index) {
      if (export_eM & (uint8_t(1) << eM_index)) {
        parameter_types.push_back(type_float4_);
      }
    }
    std::string function_name =
        stream_slot != kUnknownMemExportStreamSlot
            ? fmt::format("xe_memexport_{:02X}_s{}", export_eM, stream_slot)
            : fmt::format("xe_memexport_{:02X}", export_eM);
    memexport_function.function = builder_->makeFunctionEntry(
        spv::NoPrecision, type_void_, function_name.c_str(), parameter_types,
        std::vector<std::vector<spv::Decoration>>(), &memexport_function.entry);
    builder_->setBuildPoint(previous_build_point);
  }
  return memexport_function;
}

void SpirvShaderTranslator::ExportToMemory(uint8_t export_eM,
                                           uint32_t stream_slot) {
  if (!export_eM) {
    return;
  }

  assert_zero(export_eM & ~current_shader().memexport_eM_written());

  if (!IsMemoryExportSupported()) {
    return;
  }

  // Check if memory export is allowed in this guest shader invocation.
  spv::Id memexport_allowed = main_memexport_allowed_;

  // For pixel shaders with resolution scaling, only allow memory export from
  // the center host pixel to avoid duplicate exports.
  if (is_pixel_shader() &&
      (draw_resolution_scale_x_ > 1 || draw_resolution_scale_y_ > 1)) {
    assert_true(input_fragment_coordinates_ != spv::NoResult);

    // Check if we're at the center pixel (scale/2 for both X and Y).
    spv::Id is_center_pixel = builder_->makeBoolConstant(true);

    // Check X coordinate.
    if (draw_resolution_scale_x_ > 1) {
      id_vector_temp_.clear();
      id_vector_temp_.push_back(const_int_0_);
      spv::Id pixel_x = builder_->createUnaryOp(
          spv::OpConvertFToU, type_uint_,
          builder_->createLoad(
              builder_->createAccessChain(spv::StorageClassInput,
                                          input_fragment_coordinates_,
                                          id_vector_temp_),
              spv::NoPrecision));
      spv::Id pixel_x_remainder = builder_->createBinOp(
          spv::OpUMod, type_uint_, pixel_x,
          builder_->makeUintConstant(draw_resolution_scale_x_));
      is_center_pixel = builder_->createBinOp(
          spv::OpLogicalAnd, type_bool_, is_center_pixel,
          builder_->createBinOp(
              spv::OpIEqual, type_bool_, pixel_x_remainder,
              builder_->makeUintConstant(draw_resolution_scale_x_ >> 1)));
    }

    // Check Y coordinate.
    if (draw_resolution_scale_y_ > 1) {
      id_vector_temp_.clear();
      id_vector_temp_.push_back(builder_->makeIntConstant(1));
      spv::Id pixel_y = builder_->createUnaryOp(
          spv::OpConvertFToU, type_uint_,
          builder_->createLoad(
              builder_->createAccessChain(spv::StorageClassInput,
                                          input_fragment_coordinates_,
                                          id_vector_temp_),
              spv::NoPrecision));
      spv::Id pixel_y_remainder = builder_->createBinOp(
          spv::OpUMod, type_uint_, pixel_y,
          builder_->makeUintConstant(draw_resolution_scale_y_));
      is_center_pixel = builder_->createBinOp(
          spv::OpLogicalAnd, type_bool_, is_center_pixel,
          builder_->createBinOp(
              spv::OpIEqual, type_bool_, pixel_y_remainder,
              builder_->makeUintConstant(draw_resolution_scale_y_ >> 1)));
    }

    // Combine with existing memexport_allowed condition.
    memexport_allowed =
        memexport_allowed != spv::NoResult
            ? builder_->createBinOp(spv::OpLogicalAnd, type_bool_,
                                    memexport_allowed, is_center_pixel)
            : is_center_pixel;
  }

  // If the pixel was killed (but the actual killing on the SPIR-V side has not
  // been performed yet because the device doesn't support demotion to helper
  // invocation that doesn't interfere with control flow), the current
  // invocation is not considered active anymore.
  if (var_main_kill_pixel_ != spv::NoResult) {
    spv::Id pixel_not_killed = builder_->createUnaryOp(
        spv::OpLogicalNot, type_bool_,
        builder_->createLoad(var_main_kill_pixel_, spv::NoPrecision));
    memexport_allowed =
        memexport_allowed != spv::NoResult
            ? builder_->createBinOp(spv::OpLogicalAnd, type_bool_,
                                    memexport_allowed, pixel_not_killed)
            : pixel_not_killed;
  }

  std::optional<SpirvBuilder::IfBuilder> if_memexport_allowed;
  if (memexport_allowed != spv::NoResult) {
    if_memexport_allowed.emplace(
        memexport_allowed, spv::SelectionControlDontFlattenMask, *builder_);
  }

  spv::Id eA_vector = builder_->createUnaryOp(
      spv::OpBitcast, type_uint4_,
      builder_->createLoad(var_main_memexport_address_, spv::NoPrecision));
  spv::Id eM_written =
      builder_->createLoad(var_main_memexport_data_written_, spv::NoPrecision);
  std::array<spv::Id, ucode::kMaxMemExportElementCount> eM_original;
  eM_original.fill(spv::NoResult);
  {
    uint8_t eM_remaining = export_eM;
    uint32_t eM_index;
    while (xe::bit_scan_forward(eM_remaining, &eM_index)) {
      eM_remaining &= ~(uint8_t(1) << eM_index);
      eM_original[eM_index] = builder_->createLoad(
          var_main_memexport_data_[eM_index], spv::NoPrecision);
    }
  }

  if (cvars::spirv_memexport_function) {
    // Emit the large packing and storing code once per shader (per eM# set)
    // rather than at every export point. The body is emitted in
    // CompleteMemExportFunctions, when the information about the whole shader
    // is available.
    // With the per-stream specialization, if the stream eA was written for is
    // statically known here, a function using the specialization constant of
    // that stream is called (the driver inlines it and removes everything not
    // needed for the format of the stream), falling back to the generic
    // function if the constant is not provided.
    uint32_t function_stream_slot = kUnknownMemExportStreamSlot;
    if (stream_slot < kMaxMemExportSpecStreams && is_vertex_shader() &&
        IsMemExportSpecializationEnabled()) {
      function_stream_slot = stream_slot;
      // The fallback.
      GetMemExportFunction(export_eM, kUnknownMemExportStreamSlot);
      ++memexport_per_stream_sites_;
    } else {
      ++memexport_generic_sites_;
    }
    const MemExportFunction& memexport_function =
        GetMemExportFunction(export_eM, function_stream_slot);
    std::vector<spv::Id> arguments;
    arguments.push_back(eA_vector);
    arguments.push_back(eM_written);
    for (spv::Id eM_value : eM_original) {
      if (eM_value != spv::NoResult) {
        arguments.push_back(eM_value);
      }
    }
    builder_->createFunctionCall(memexport_function.function, arguments);
  } else {
    ExportToMemoryBody(export_eM, eA_vector, eM_written, eM_original.data(),
                       false);
  }

  if (if_memexport_allowed.has_value()) {
    if_memexport_allowed->makeEndIf();
  }
}

void SpirvShaderTranslator::CompleteMemExportFunctions() {
  // The specialization constant is used only if all eA writes are made from
  // the stream constants it's calculated from (or if checked at runtime with
  // the guard).
  bool allow_specialization =
      is_vertex_shader() && IsMemExportSpecializationEnabled() &&
      (!memexport_eA_noncanonical_ || cvars::spirv_specialize_memexport_guard);
  if (is_vertex_shader() && IsMemExportSpecializationEnabled() &&
      !allow_specialization) {
    XELOGI(
        "spirv_specialize_memexport: vertex shader {:016X} has eA writes not "
        "from stream constants that may be used for exporting, not "
        "specializing",
        current_shader().ucode_data_hash());
  }
  if (is_vertex_shader() && IsMemExportSpecializationEnabled() &&
      (memexport_per_stream_sites_ || memexport_generic_sites_)) {
    XELOGI(
        "spirv_specialize_memexport: vertex shader {:016X} has {} per-stream "
        "and {} generic export sites for {} stream constants{}",
        current_shader().ucode_data_hash(), memexport_per_stream_sites_,
        memexport_generic_sites_,
        current_shader().memexport_stream_constants().size(),
        allow_specialization ? "" : " (not specializing)");
    MemExportSpecializationInfo specialization_info;
    specialization_info.per_stream_sites = memexport_per_stream_sites_;
    specialization_info.generic_sites = memexport_generic_sites_;
    specialization_info.specialization_used = allow_specialization;
    std::lock_guard<std::mutex> lock(memexport_specialization_info_mutex);
    memexport_specialization_info[current_shader().ucode_data_hash()] =
        specialization_info;
  }
  for (size_t export_eM = 1; export_eM < memexport_functions_.size();
       ++export_eM) {
    const auto& memexport_eM_functions = memexport_functions_[export_eM];
    for (size_t function_index = 0;
         function_index < memexport_eM_functions.size(); ++function_index) {
      const MemExportFunction& memexport_function =
          memexport_eM_functions[function_index];
      if (!memexport_function.function) {
        continue;
      }
      builder_->setBuildPoint(memexport_function.entry);
      std::array<spv::Id, ucode::kMaxMemExportElementCount> eM_original;
      eM_original.fill(spv::NoResult);
      int parameter_index = 2;
      for (uint32_t eM_index = 0; eM_index < ucode::kMaxMemExportElementCount;
           ++eM_index) {
        if (export_eM & (size_t(1) << eM_index)) {
          eM_original[eM_index] =
              memexport_function.function->getParamId(parameter_index++);
        }
      }
      if (!function_index) {
        // The generic function.
        ExportToMemoryBody(uint8_t(export_eM),
                           memexport_function.function->getParamId(0),
                           memexport_function.function->getParamId(1),
                           eM_original.data(), allow_specialization);
      } else {
        // A per-stream function, the generic function it falls back to is
        // always created along with it.
        assert_not_null(memexport_eM_functions[0].function);
        ExportToMemoryStreamBody(uint8_t(export_eM),
                                 uint32_t(function_index - 1),
                                 memexport_function.function->getParamId(0),
                                 memexport_function.function->getParamId(1),
                                 eM_original.data(), allow_specialization,
                                 memexport_eM_functions[0].function);
      }
      builder_->leaveFunction();
    }
  }
}

spv::Id SpirvShaderTranslator::GetMemExportAddressValid(spv::Id eA_vector) {
  // Check if the address with the correct sign and exponent was written, and
  // that the index doesn't overflow the mantissa bits.
  // all((eA_vector >> uvec4(30, 23, 23, 23)) == uvec4(0x1, 0x96, 0x96, 0x96))
  id_vector_temp_.clear();
  id_vector_temp_.push_back(builder_->makeUintConstant(30));
  id_vector_temp_.push_back(builder_->makeUintConstant(23));
  id_vector_temp_.push_back(id_vector_temp_.back());
  id_vector_temp_.push_back(id_vector_temp_.back());
  spv::Id address_validation_shift =
      builder_->makeCompositeConstant(type_uint4_, id_vector_temp_);
  id_vector_temp_.clear();
  id_vector_temp_.push_back(builder_->makeUintConstant(0x1));
  id_vector_temp_.push_back(builder_->makeUintConstant(0x96));
  id_vector_temp_.push_back(id_vector_temp_.back());
  id_vector_temp_.push_back(id_vector_temp_.back());
  spv::Id address_validation_value =
      builder_->makeCompositeConstant(type_uint4_, id_vector_temp_);
  return builder_->createUnaryOp(
      spv::OpAll, type_bool_,
      builder_->createBinOp(
          spv::OpIEqual, type_bool4_,
          builder_->createBinOp(spv::OpShiftRightLogical, type_uint4_,
                                eA_vector, address_validation_shift),
          address_validation_value));
}

void SpirvShaderTranslator::ExportToMemoryStreamBody(
    uint8_t export_eM, uint32_t stream_slot, spv::Id eA_vector,
    spv::Id eM_written, const spv::Id* eM_original, bool allow_specialization,
    spv::Function* generic_function) {
  auto call_generic_function = [&]() {
    std::vector<spv::Id> arguments;
    arguments.push_back(eA_vector);
    arguments.push_back(eM_written);
    for (uint32_t eM_index = 0; eM_index < ucode::kMaxMemExportElementCount;
         ++eM_index) {
      if (export_eM & (uint8_t(1) << eM_index)) {
        arguments.push_back(eM_original[eM_index]);
      }
    }
    builder_->createFunctionCall(generic_function, arguments);
  };

  if (!allow_specialization) {
    call_generic_function();
    return;
  }

  // The branch condition is a specialization constant operation (only the ones
  // allowed for shaders in SPIR-V 1.0), so the driver keeps only one of the
  // branches. In the exact format branch, format_info is a constant, so the
  // format and the element size switches, the numeric format conditionals and
  // the swaps are folded.
  spv::Id spec = GetMemExportStreamFormatSpecConstant(stream_slot);
  std::vector<spv::Id> spec_operands;
  const std::vector<unsigned int> spec_literals;
  auto spec_binary = [&](spv::Op op, spv::Id type, spv::Id a,
                         spv::Id b) -> spv::Id {
    spec_operands.clear();
    spec_operands.push_back(a);
    spec_operands.push_back(b);
    return builder_->createSpecConstantOp(op, type, spec_operands,
                                          spec_literals);
  };
  spv::Id spec_exact = spec_binary(
      spv::OpINotEqual, type_bool_,
      spec_binary(spv::OpBitwiseAnd, type_uint_, spec,
                  builder_->makeUintConstant(kMemExportFormatSpecExact)),
      builder_->makeUintConstant(0));
  spv::Id spec_format_info =
      spec_binary(spv::OpBitwiseAnd, type_uint_, spec,
                  builder_->makeUintConstant(kMemExportFormatInfoMask));

  spv::Id exact_condition = spec_exact;
  if (cvars::spirv_specialize_memexport_guard) {
    // Verify at runtime that the format is actually the specialized one,
    // falling back to the generic function otherwise.
    exact_condition = builder_->createBinOp(
        spv::OpLogicalAnd, type_bool_, exact_condition,
        builder_->createBinOp(
            spv::OpIEqual, type_bool_,
            builder_->createBinOp(
                spv::OpBitwiseAnd, type_uint_,
                builder_->createCompositeExtract(eA_vector, type_uint_, 2),
                builder_->makeUintConstant(kMemExportFormatInfoMask)),
            spec_format_info));
  }

  SpirvBuilder::IfBuilder if_exact(
      exact_condition, spv::SelectionControlDontFlattenMask, *builder_);
  {
    SpirvBuilder::IfBuilder if_address_valid(
        GetMemExportAddressValid(eA_vector),
        spv::SelectionControlDontFlattenMask, *builder_, 2, 1);
    ExportToMemoryFormatAndStore(export_eM, eA_vector, eM_written, eM_original,
                                 spec_format_info, nullptr);
    if_address_valid.makeEndIf();
  }
  if_exact.makeBeginElse();
  {
    call_generic_function();
  }
  if_exact.makeEndIf();
}

void SpirvShaderTranslator::ExportToMemoryBody(uint8_t export_eM,
                                               spv::Id eA_vector,
                                               spv::Id eM_written,
                                               const spv::Id* eM_original,
                                               bool allow_specialization) {
  SpirvBuilder::IfBuilder if_address_valid(
      GetMemExportAddressValid(eA_vector), spv::SelectionControlDontFlattenMask,
      *builder_, 2, 1);

  spv::Id format_info =
      builder_->createCompositeExtract(eA_vector, type_uint_, 2);

  if (!allow_specialization) {
    ExportToMemoryFormatAndStore(export_eM, eA_vector, eM_written, eM_original,
                                 format_info, nullptr);
  } else {
    // spirv_specialize_memexport. The branch conditions are specialization
    // constant operations (only the ones allowed for shaders in SPIR-V 1.0), so
    // the driver keeps only one of the branches. In the exact format branch,
    // format_info is a constant, so the format and the element size switches
    // and the swaps are folded.
    spv::Id spec = GetMemExportFormatSpecConstant();
    spv::Id const_uint_0 = builder_->makeUintConstant(0);
    std::vector<spv::Id> spec_operands;
    const std::vector<unsigned int> spec_literals;
    auto spec_binary = [&](spv::Op op, spv::Id type, spv::Id a,
                           spv::Id b) -> spv::Id {
      spec_operands.clear();
      spec_operands.push_back(a);
      spec_operands.push_back(b);
      return builder_->createSpecConstantOp(op, type, spec_operands,
                                            spec_literals);
    };
    spv::Id spec_exact = spec_binary(
        spv::OpINotEqual, type_bool_,
        spec_binary(spv::OpBitwiseAnd, type_uint_, spec,
                    builder_->makeUintConstant(kMemExportFormatSpecExact)),
        const_uint_0);
    spv::Id spec_format_info =
        spec_binary(spv::OpBitwiseAnd, type_uint_, spec,
                    builder_->makeUintConstant(kMemExportFormatInfoMask));

    spv::Id exact_condition = spec_exact;
    if (cvars::spirv_specialize_memexport_guard) {
      // Verify at runtime that the format is actually the specialized one,
      // falling back to the dynamic path otherwise.
      exact_condition = builder_->createBinOp(
          spv::OpLogicalAnd, type_bool_, exact_condition,
          builder_->createBinOp(
              spv::OpIEqual, type_bool_,
              builder_->createBinOp(
                  spv::OpBitwiseAnd, type_uint_, format_info,
                  builder_->makeUintConstant(kMemExportFormatInfoMask)),
              spec_format_info));
    }

    SpirvBuilder::IfBuilder if_exact(
        exact_condition, spv::SelectionControlDontFlattenMask, *builder_);
    {
      // A single format.
      ExportToMemoryFormatAndStore(export_eM, eA_vector, eM_written,
                                   eM_original, spec_format_info, nullptr);
    }
    if_exact.makeBeginElse();
    {
      if (cvars::spirv_specialize_memexport_guard) {
        // Fully dynamic - the format mask and flags specialization constants
        // are not verified at runtime, so they are not used with the guard.
        ExportToMemoryFormatAndStore(export_eM, eA_vector, eM_written,
                                     eM_original, format_info, nullptr);
      } else {
        // Multiple formats (or the format specialization constant is not
        // provided) - dynamic, but with every format switch case, element
        // size, numeric format conditional and swap guarded by the format
        // mask and the flags specialization constants, so only the parts
        // needed for the streams of the draw are left by the driver (replaces
        // kMemExportFormatSpecNoSubdword, which only removed the 8/16-bit
        // formats, in the shader). With the default values of the constants,
        // everything is enabled.
        MemExportFormatGuards guards;
        GetMemExportFormatGuards(guards);
        ExportToMemoryFormatAndStore(export_eM, eA_vector, eM_written,
                                     eM_original, format_info, &guards);
      }
    }
    if_exact.makeEndIf();
  }

  if_address_valid.makeEndIf();
}

void SpirvShaderTranslator::ExportToMemoryFormatAndStore(
    uint8_t export_eM, spv::Id eA_vector, spv::Id eM_written,
    const spv::Id* eM_original_in, spv::Id format_info,
    const MemExportFormatGuards* guards) {
  // Makes a runtime condition a constant if according to the specialization
  // constants it's the same for all the streams: any && (condition || none_not)
  // is false if not `any`, true if `none_not`, and the condition otherwise.
  auto guard_condition = [&](spv::Id condition, spv::Id any,
                             spv::Id none_not) -> spv::Id {
    return builder_->createBinOp(
        spv::OpLogicalAnd, type_bool_, any,
        builder_->createBinOp(spv::OpLogicalOr, type_bool_, condition,
                              none_not));
  };

  using EMIdArray = std::array<spv::Id, ucode::kMaxMemExportElementCount>;

  auto for_each_eM = [&](std::function<void(uint32_t eM_index)> fn) {
    uint8_t eM_remaining = export_eM;
    uint32_t eM_index;
    while (xe::bit_scan_forward(eM_remaining, &eM_index)) {
      eM_remaining &= ~(uint8_t(1) << eM_index);
      fn(eM_index);
    }
  };

  EMIdArray eM_original;
  eM_original.fill(spv::NoResult);
  for_each_eM([&](uint32_t eM_index) {
    eM_original[eM_index] = eM_original_in[eM_index];
  });

  // If format_info is a specialization constant (the exact format paths),
  // everything derived from it directly is also calculated using
  // specialization constant operations (only the ones allowed for shaders in
  // SPIR-V 1.0 - OpBitwiseAnd, OpShiftRightLogical, OpIEqual, OpINotEqual), so
  // the conditions of the branches and the selector of the format switch are
  // constants as soon as the pipeline is specialized, and removing the unused
  // code doesn't depend on the driver being able to fold operations like
  // OpBitFieldUExtract with constant operands.
  bool format_info_is_spec_constant = builder_->isSpecConstant(format_info);
  std::vector<spv::Id> format_info_spec_operands;
  auto format_info_binary = [&](spv::Op op, spv::Id type, spv::Id a,
                                spv::Id b) -> spv::Id {
    if (!format_info_is_spec_constant) {
      return builder_->createBinOp(op, type, a, b);
    }
    format_info_spec_operands.clear();
    format_info_spec_operands.push_back(a);
    format_info_spec_operands.push_back(b);
    return builder_->createSpecConstantOp(op, type, format_info_spec_operands,
                                          std::vector<unsigned int>());
  };
  // bool - whether the bit of format_info is set or clear.
  auto format_info_bit = [&](uint32_t bit_index, bool is_set) -> spv::Id {
    return format_info_binary(
        is_set ? spv::OpINotEqual : spv::OpIEqual, type_bool_,
        format_info_binary(spv::OpBitwiseAnd, type_uint_, format_info,
                           builder_->makeUintConstant(uint32_t(1) << bit_index)),
        const_uint_0_);
  };

  // Swap red and blue if needed.
  spv::Id swap_red_blue = format_info_bit(19, true);
  if (guards) {
    swap_red_blue = guard_condition(swap_red_blue, guards->any_swap_red_blue,
                                    guards->none_no_swap_red_blue);
  }
  EMIdArray eM_swapped;
  uint_vector_temp_.clear();
  uint_vector_temp_.push_back(2);
  uint_vector_temp_.push_back(1);
  uint_vector_temp_.push_back(0);
  uint_vector_temp_.push_back(3);
  spv::Id swap_red_blue_bool4 =
      builder_->smearScalar(spv::NoPrecision, swap_red_blue, type_bool4_);
  for_each_eM([&](uint32_t eM_index) {
    eM_swapped[eM_index] = builder_->createTriOp(
        spv::OpSelect, type_float4_, swap_red_blue_bool4,
        builder_->createRvalueSwizzle(spv::NoPrecision, type_float4_,
                                      eM_original[eM_index], uint_vector_temp_),
        eM_original[eM_index]);
  });

  // Extract the numeric format.
  spv::Id is_signed = format_info_bit(16, true);
  spv::Id is_norm = format_info_bit(17, false);
  if (guards) {
    is_signed =
        guard_condition(is_signed, guards->any_signed, guards->none_unsigned);
    is_norm = guard_condition(is_norm, guards->any_normalized,
                              guards->none_integer);
  }

  // Perform format packing.

  auto flush_nan = [&](const EMIdArray& eM) -> EMIdArray {
    EMIdArray eM_flushed;
    for_each_eM([&](uint32_t eM_index) {
      spv::Id element_unflushed = eM[eM_index];
      unsigned int component_count =
          builder_->getNumComponents(element_unflushed);
      eM_flushed[eM_index] = builder_->createTriOp(
          spv::OpSelect, type_float_vectors_[component_count - 1],
          builder_->createUnaryOp(spv::OpIsNan,
                                  type_bool_vectors_[component_count - 1],
                                  element_unflushed),
          const_float_vectors_0_[component_count - 1], element_unflushed);
    });
    return eM_flushed;
  };

  auto make_float_constant_vectors =
      [&](float value) -> std::array<spv::Id, 4> {
    std::array<spv::Id, 4> const_vectors;
    const_vectors[0] = builder_->makeFloatConstant(value);
    id_vector_temp_.clear();
    id_vector_temp_.push_back(const_vectors[0]);
    for (unsigned int component_count_minus_1 = 1; component_count_minus_1 < 4;
         ++component_count_minus_1) {
      id_vector_temp_.push_back(const_vectors[0]);
      const_vectors[component_count_minus_1] = builder_->makeCompositeConstant(
          type_float_vectors_[component_count_minus_1], id_vector_temp_);
    }
    return const_vectors;
  };
  std::array<spv::Id, 4> const_float_vectors_minus_1 =
      make_float_constant_vectors(-1.0f);
  std::array<spv::Id, 4> const_float_vectors_minus_0_5 =
      make_float_constant_vectors(-0.5f);
  std::array<spv::Id, 4> const_float_vectors_0_5 =
      make_float_constant_vectors(0.5f);

  // The widths must be without holes (R, RG, RGB, RGBA), and expecting the
  // widths to add up to the size of the stored texel (8, 16 or 32 bits), as the
  // unused upper bits will contain junk from the sign extension of X if the
  // number is signed.
  auto pack_8_16_32 = [&](std::array<uint32_t, 4> widths) -> EMIdArray {
    unsigned int component_count;
    std::array<uint32_t, 4> offsets{};
    for (component_count = 0; component_count < widths.size();
         ++component_count) {
      if (!widths[component_count]) {
        break;
      }
      // Only formats for which max + 0.5 can be represented exactly.
      assert(widths[component_count] <= 23);
      if (component_count) {
        offsets[component_count] =
            offsets[component_count - 1] + widths[component_count - 1];
      }
    }
    assert_not_zero(component_count);

    // Extract the needed components.
    EMIdArray eM_unflushed = eM_swapped;
    if (component_count < 4) {
      if (component_count == 1) {
        for_each_eM([&](uint32_t eM_index) {
          eM_unflushed[eM_index] = builder_->createCompositeExtract(
              eM_unflushed[eM_index], type_float_, 0);
        });
      } else {
        uint_vector_temp_.clear();
        for (unsigned int component_index = 0;
             component_index < component_count; ++component_index) {
          uint_vector_temp_.push_back(component_index);
        }
        for_each_eM([&](uint32_t eM_index) {
          eM_unflushed[eM_index] = builder_->createRvalueSwizzle(
              spv::NoPrecision, type_float_vectors_[component_count - 1],
              eM_unflushed[eM_index], uint_vector_temp_);
        });
      }
    }

    // Flush NaNs.
    EMIdArray eM_flushed = flush_nan(eM_unflushed);

    // Convert to integers.
    SpirvBuilder::IfBuilder if_signed(
        is_signed, spv::SelectionControlDontFlattenMask, *builder_);
    EMIdArray eM_signed;
    {
      // Signed.
      SpirvBuilder::IfBuilder if_norm(
          is_norm, spv::SelectionControlDontFlattenMask, *builder_);
      EMIdArray eM_norm;
      {
        // Signed normalized.
        id_vector_temp_.clear();
        for (unsigned int component_index = 0;
             component_index < component_count; ++component_index) {
          id_vector_temp_.push_back(builder_->makeFloatConstant(
              float((uint32_t(1) << (widths[component_index] - 1)) - 1)));
        }
        spv::Id const_max_value =
            component_count > 1
                ? builder_->makeCompositeConstant(
                      type_float_vectors_[component_count - 1], id_vector_temp_)
                : id_vector_temp_.front();
        for_each_eM([&](uint32_t eM_index) {
          eM_norm[eM_index] = builder_->createNoContractionBinOp(
              spv::OpFMul, type_float_vectors_[component_count - 1],
              builder_->createTriBuiltinCall(
                  type_float_vectors_[component_count - 1],
                  ext_inst_glsl_std_450_, GLSLstd450FClamp,
                  eM_flushed[eM_index],
                  const_float_vectors_minus_1[component_count - 1],
                  const_float_vectors_1_[component_count - 1]),
              const_max_value);
        });
      }
      if_norm.makeEndIf();
      // All phi instructions must be in the beginning of the block.
      for_each_eM([&](uint32_t eM_index) {
        eM_signed[eM_index] =
            if_norm.createMergePhi(eM_norm[eM_index], eM_flushed[eM_index]);
      });
      // Convert to signed integer, adding plus/minus 0.5 before truncating
      // according to the Direct3D format conversion rules.
      for_each_eM([&](uint32_t eM_index) {
        eM_signed[eM_index] = builder_->createUnaryOp(
            spv::OpBitcast, type_uint_vectors_[component_count - 1],
            builder_->createUnaryOp(
                spv::OpConvertFToS, type_int_vectors_[component_count - 1],
                builder_->createNoContractionBinOp(
                    spv::OpFAdd, type_float_vectors_[component_count - 1],
                    eM_signed[eM_index],
                    builder_->createTriOp(
                        spv::OpSelect, type_float_vectors_[component_count - 1],
                        builder_->createBinOp(
                            spv::OpFOrdLessThan,
                            type_bool_vectors_[component_count - 1],
                            eM_signed[eM_index],
                            const_float_vectors_0_[component_count - 1]),
                        const_float_vectors_minus_0_5[component_count - 1],
                        const_float_vectors_0_5[component_count - 1]))));
      });
    }
    if_signed.makeBeginElse();
    EMIdArray eM_unsigned;
    {
      SpirvBuilder::IfBuilder if_norm(
          is_norm, spv::SelectionControlDontFlattenMask, *builder_);
      EMIdArray eM_norm;
      {
        // Unsigned normalized.
        id_vector_temp_.clear();
        for (unsigned int component_index = 0;
             component_index < component_count; ++component_index) {
          id_vector_temp_.push_back(builder_->makeFloatConstant(
              float((uint32_t(1) << widths[component_index]) - 1)));
        }
        spv::Id const_max_value =
            component_count > 1
                ? builder_->makeCompositeConstant(
                      type_float_vectors_[component_count - 1], id_vector_temp_)
                : id_vector_temp_.front();
        for_each_eM([&](uint32_t eM_index) {
          eM_norm[eM_index] = builder_->createNoContractionBinOp(
              spv::OpFMul, type_float_vectors_[component_count - 1],
              builder_->createTriBuiltinCall(
                  type_float_vectors_[component_count - 1],
                  ext_inst_glsl_std_450_, GLSLstd450FClamp,
                  eM_flushed[eM_index],
                  const_float_vectors_0_[component_count - 1],
                  const_float_vectors_1_[component_count - 1]),
              const_max_value);
        });
      }
      if_norm.makeEndIf();
      // All phi instructions must be in the beginning of the block.
      for_each_eM([&](uint32_t eM_index) {
        eM_unsigned[eM_index] =
            if_norm.createMergePhi(eM_norm[eM_index], eM_flushed[eM_index]);
      });
      // Convert to unsigned integer, adding 0.5 before truncating according to
      // the Direct3D format conversion rules.
      for_each_eM([&](uint32_t eM_index) {
        eM_unsigned[eM_index] = builder_->createUnaryOp(
            spv::OpConvertFToU, type_uint_vectors_[component_count - 1],
            builder_->createNoContractionBinOp(
                spv::OpFAdd, type_float_vectors_[component_count - 1],
                eM_unsigned[eM_index],
                const_float_vectors_0_5[component_count - 1]));
      });
    }
    if_signed.makeEndIf();
    EMIdArray eM_unpacked;
    for_each_eM([&](uint32_t eM_index) {
      eM_unpacked[eM_index] =
          if_signed.createMergePhi(eM_signed[eM_index], eM_unsigned[eM_index]);
    });

    // Pack into a 32-bit value, and pad to a 4-component vector for the phi.
    EMIdArray eM_packed;
    for_each_eM([&](uint32_t eM_index) {
      spv::Id element_unpacked = eM_unpacked[eM_index];
      eM_packed[eM_index] = component_count > 1
                                ? builder_->createCompositeExtract(
                                      element_unpacked, type_uint_, 0)
                                : element_unpacked;
      for (unsigned int component_index = 1; component_index < component_count;
           ++component_index) {
        eM_packed[eM_index] = builder_->createQuadOp(
            spv::OpBitFieldInsert, type_uint_, eM_packed[eM_index],
            builder_->createCompositeExtract(element_unpacked, type_uint_,
                                             component_index),
            builder_->makeUintConstant(offsets[component_index]),
            builder_->makeUintConstant(widths[component_index]));
      }
      id_vector_temp_.clear();
      id_vector_temp_.resize(4, const_uint_0_);
      id_vector_temp_.front() = eM_packed[eM_index];
      eM_packed[eM_index] =
          builder_->createCompositeConstruct(type_uint4_, id_vector_temp_);
    });

    return eM_packed;
  };

  SpirvBuilder::SwitchBuilder format_switch(
      format_info_is_spec_constant
          ? format_info_binary(
                spv::OpBitwiseAnd, type_uint_,
                format_info_binary(spv::OpShiftRightLogical, type_uint_,
                                   format_info, builder_->makeUintConstant(8)),
                builder_->makeUintConstant(0b111111))
          : builder_->createTriOp(spv::OpBitFieldUExtract, type_uint_,
                                  format_info, builder_->makeUintConstant(8),
                                  builder_->makeUintConstant(6)),
      spv::SelectionControlDontFlattenMask, *builder_);

  struct FormatCase {
    EMIdArray eM_packed;
    // uint constant (or a specialization constant operation result).
    spv::Id element_bytes_log2;
    spv::Id phi_parent;
  };
  std::vector<FormatCase> format_cases;
  // With guards, the whole body of each case is in a conditional on the
  // specialization constant boolean for the case, so the driver can drop the
  // cases for the formats not used by the draw. If the case is disabled, zeros
  // are returned from it, with the element size for which nothing is stored.
  std::optional<SpirvBuilder::IfBuilder> format_case_guard;
  spv::Id format_case_guard_condition = spv::NoResult;
  // Begins the switch case for the formats, which must all be in the same
  // GetMemExportFormatCase. Everything between this and add_format_case is
  // inside the guard conditional.
  auto begin_format_case =
      [&](std::initializer_list<xenos::ColorFormat> formats) {
        assert_false(format_case_guard.has_value());
        uint32_t format_case_index = UINT32_MAX;
        for (xenos::ColorFormat format : formats) {
          if (format_case_index == UINT32_MAX) {
            format_case_index = GetMemExportFormatCase(format);
            format_switch.makeBeginCase(static_cast<unsigned int>(format));
          } else {
            assert_true(GetMemExportFormatCase(format) == format_case_index);
            format_switch.addCurrentCaseLiteral(
                static_cast<unsigned int>(format));
          }
        }
        assert_true(format_case_index < kMemExportFormatCaseCount);
        format_case_guard_condition =
            guards ? guards->format_case_enabled[format_case_index]
                   : spv::NoResult;
        if (format_case_guard_condition != spv::NoResult) {
          format_case_guard.emplace(format_case_guard_condition,
                                    spv::SelectionControlDontFlattenMask,
                                    *builder_);
        }
      };
  // Must be called at the end of the switch case segment for the correct phi
  // parent.
  auto add_format_case = [&](const EMIdArray& eM_packed,
                             uint32_t element_bytes_log2) {
    FormatCase& format_case = format_cases.emplace_back();
    format_case.eM_packed = eM_packed;
    format_case.element_bytes_log2 =
        builder_->makeUintConstant(element_bytes_log2);
    if (format_case_guard.has_value()) {
      // Close the guard conditional - the phi parent of the case is its merge
      // block, with phi instructions (which must be in the beginning of the
      // block) choosing between the packed values from the end of the body
      // and zeros from the guard header.
      format_case_guard->makeEndIf();
      for_each_eM([&](uint32_t eM_index) {
        format_case.eM_packed[eM_index] = format_case_guard->createMergePhi(
            eM_packed[eM_index], const_uint4_0_);
      });
      format_case_guard.reset();
      // 5 - doesn't enter any element size conditional (like for an invalid
      // format) - if the case is disabled. OpSelect is allowed in
      // OpSpecConstantOp for shaders in SPIR-V 1.0.
      std::vector<spv::Id> spec_operands;
      spec_operands.push_back(format_case_guard_condition);
      spec_operands.push_back(format_case.element_bytes_log2);
      spec_operands.push_back(builder_->makeUintConstant(5));
      format_case.element_bytes_log2 = builder_->createSpecConstantOp(
          spv::OpSelect, type_uint_, spec_operands,
          std::vector<unsigned int>());
    }
    format_case.phi_parent = builder_->getBuildPoint()->getId();
  };

  // k_8, k_8_A, k_8_B
  // TODO(Triang3l): Investigate how input should be treated for k_8_A, k_8_B.
  begin_format_case({xenos::ColorFormat::k_8, xenos::ColorFormat::k_8_A,
                     xenos::ColorFormat::k_8_B});
  add_format_case(pack_8_16_32({8}), 0);

  // k_1_5_5_5
  begin_format_case({xenos::ColorFormat::k_1_5_5_5});
  add_format_case(pack_8_16_32({5, 5, 5, 1}), 1);

  // k_5_6_5
  begin_format_case({xenos::ColorFormat::k_5_6_5});
  add_format_case(pack_8_16_32({5, 6, 5}), 1);

  // k_6_5_5
  begin_format_case({xenos::ColorFormat::k_6_5_5});
  add_format_case(pack_8_16_32({5, 5, 6}), 1);

  // k_8_8_8_8, k_8_8_8_8_A, k_8_8_8_8_AS_16_16_16_16
  // TODO(Triang3l): Investigate how input should be treated for k_8_8_8_8_A.
  begin_format_case({xenos::ColorFormat::k_8_8_8_8,
                     xenos::ColorFormat::k_8_8_8_8_A,
                     xenos::ColorFormat::k_8_8_8_8_AS_16_16_16_16});
  add_format_case(pack_8_16_32({8, 8, 8, 8}), 2);

  // k_2_10_10_10, k_2_10_10_10_AS_16_16_16_16
  begin_format_case({xenos::ColorFormat::k_2_10_10_10,
                     xenos::ColorFormat::k_2_10_10_10_AS_16_16_16_16});
  add_format_case(pack_8_16_32({10, 10, 10, 2}), 2);

  // k_8_8
  begin_format_case({xenos::ColorFormat::k_8_8});
  add_format_case(pack_8_16_32({8, 8}), 1);

  // k_4_4_4_4
  begin_format_case({xenos::ColorFormat::k_4_4_4_4});
  add_format_case(pack_8_16_32({4, 4, 4, 4}), 1);

  // k_10_11_11, k_10_11_11_AS_16_16_16_16
  begin_format_case({xenos::ColorFormat::k_10_11_11,
                     xenos::ColorFormat::k_10_11_11_AS_16_16_16_16});
  add_format_case(pack_8_16_32({11, 11, 10}), 2);

  // k_11_11_10, k_11_11_10_AS_16_16_16_16
  begin_format_case({xenos::ColorFormat::k_11_11_10,
                     xenos::ColorFormat::k_11_11_10_AS_16_16_16_16});
  add_format_case(pack_8_16_32({10, 11, 11}), 2);

  // k_16
  begin_format_case({xenos::ColorFormat::k_16});
  add_format_case(pack_8_16_32({16}), 1);

  // k_16_16
  begin_format_case({xenos::ColorFormat::k_16_16});
  add_format_case(pack_8_16_32({16, 16}), 2);

  // k_16_16_16_16
  begin_format_case({xenos::ColorFormat::k_16_16_16_16});
  {
    // Flush NaNs.
    EMIdArray fixed16_flushed = flush_nan(eM_swapped);

    // Convert to integers.
    SpirvBuilder::IfBuilder if_signed(
        is_signed, spv::SelectionControlDontFlattenMask, *builder_);
    EMIdArray fixed16_signed;
    {
      // Signed.
      SpirvBuilder::IfBuilder if_norm(
          is_norm, spv::SelectionControlDontFlattenMask, *builder_);
      EMIdArray fixed16_norm;
      {
        // Signed normalized.
        id_vector_temp_.clear();
        id_vector_temp_.resize(4, builder_->makeFloatConstant(
                                      float((uint32_t(1) << (16 - 1)) - 1)));
        spv::Id const_snorm16_max_value =
            builder_->makeCompositeConstant(type_float4_, id_vector_temp_);
        for_each_eM([&](uint32_t eM_index) {
          fixed16_norm[eM_index] = builder_->createNoContractionBinOp(
              spv::OpFMul, type_float4_,
              builder_->createTriBuiltinCall(
                  type_float4_, ext_inst_glsl_std_450_, GLSLstd450FClamp,
                  fixed16_flushed[eM_index], const_float_vectors_minus_1[3],
                  const_float4_1_),
              const_snorm16_max_value);
        });
      }
      if_norm.makeEndIf();
      // All phi instructions must be in the beginning of the block.
      for_each_eM([&](uint32_t eM_index) {
        fixed16_signed[eM_index] = if_norm.createMergePhi(
            fixed16_norm[eM_index], fixed16_flushed[eM_index]);
      });
      // Convert to signed integer, adding plus/minus 0.5 before truncating
      // according to the Direct3D format conversion rules.
      for_each_eM([&](uint32_t eM_index) {
        fixed16_signed[eM_index] = builder_->createUnaryOp(
            spv::OpBitcast, type_uint4_,
            builder_->createUnaryOp(
                spv::OpConvertFToS, type_int4_,
                builder_->createNoContractionBinOp(
                    spv::OpFAdd, type_float4_, fixed16_signed[eM_index],
                    builder_->createTriOp(
                        spv::OpSelect, type_float4_,
                        builder_->createBinOp(spv::OpFOrdLessThan, type_bool4_,
                                              fixed16_signed[eM_index],
                                              const_float4_0_),
                        const_float_vectors_minus_0_5[3],
                        const_float_vectors_0_5[3]))));
      });
    }
    if_signed.makeBeginElse();
    EMIdArray fixed16_unsigned;
    {
      // Unsigned.
      SpirvBuilder::IfBuilder if_norm(
          is_norm, spv::SelectionControlDontFlattenMask, *builder_);
      EMIdArray fixed16_norm;
      {
        // Unsigned normalized.
        id_vector_temp_.clear();
        id_vector_temp_.resize(
            4, builder_->makeFloatConstant(float((uint32_t(1) << 16) - 1)));
        spv::Id const_unorm16_max_value =
            builder_->makeCompositeConstant(type_float4_, id_vector_temp_);
        for_each_eM([&](uint32_t eM_index) {
          fixed16_norm[eM_index] = builder_->createNoContractionBinOp(
              spv::OpFMul, type_float4_,
              builder_->createTriBuiltinCall(
                  type_float4_, ext_inst_glsl_std_450_, GLSLstd450FClamp,
                  fixed16_flushed[eM_index], const_float4_0_, const_float4_1_),
              const_unorm16_max_value);
        });
      }
      if_norm.makeEndIf();
      // All phi instructions must be in the beginning of the block.
      for_each_eM([&](uint32_t eM_index) {
        fixed16_unsigned[eM_index] = if_norm.createMergePhi(
            fixed16_norm[eM_index], fixed16_flushed[eM_index]);
      });
      // Convert to unsigned integer, adding 0.5 before truncating according to
      // the Direct3D format conversion rules.
      for_each_eM([&](uint32_t eM_index) {
        fixed16_unsigned[eM_index] = builder_->createUnaryOp(
            spv::OpConvertFToU, type_uint4_,
            builder_->createNoContractionBinOp(spv::OpFAdd, type_float4_,
                                               fixed16_unsigned[eM_index],
                                               const_float_vectors_0_5[3]));
      });
    }
    if_signed.makeEndIf();
    EMIdArray fixed16_unpacked;
    for_each_eM([&](uint32_t eM_index) {
      fixed16_unpacked[eM_index] = if_signed.createMergePhi(
          fixed16_signed[eM_index], fixed16_unsigned[eM_index]);
    });

    // Pack into two 32-bit values, and pad to a 4-component vector for the phi.
    EMIdArray fixed16_packed;
    spv::Id const_uint_16 = builder_->makeUintConstant(16);
    for_each_eM([&](uint32_t eM_index) {
      spv::Id fixed16_element_unpacked = fixed16_unpacked[eM_index];
      id_vector_temp_.clear();
      for (uint32_t component_index = 0; component_index < 2;
           ++component_index) {
        id_vector_temp_.push_back(builder_->createQuadOp(
            spv::OpBitFieldInsert, type_uint_,
            builder_->createCompositeExtract(fixed16_element_unpacked,
                                             type_uint_, 2 * component_index),
            builder_->createCompositeExtract(
                fixed16_element_unpacked, type_uint_, 2 * component_index + 1),
            const_uint_16, const_uint_16));
      }
      for (uint32_t component_index = 2; component_index < 4;
           ++component_index) {
        id_vector_temp_.push_back(const_uint_0_);
      }
      fixed16_packed[eM_index] =
          builder_->createCompositeConstruct(type_uint4_, id_vector_temp_);
    });

    add_format_case(fixed16_packed, 3);
  }

  // Xbox 360 float16 uses extended range: exponent 31 is NOT Inf/NaN
  // but a valid large value (up to +/-131008). Standard PackHalf2x16
  // clamps to +/-65504 and produces Inf for larger values. This helper
  // detects where standard conversion overflowed to Inf/NaN and
  // re-encodes those values using the extended range representation:
  // halve the value, convert to standard f16 (giving exponent <= 30),
  // then increment the exponent by 1 (placing it in the exponent 31
  // slot that Xbox 360 treats as a normal value, not Inf/NaN).
  // Operates on a float2 packed via PackHalf2x16 into a uint32, with
  // per-lane overflow detection and selection.
  auto pack_half_2x16_extended_range = [&](spv::Id float2_value) -> spv::Id {
    // Standard f32 to f16 conversion (handles +/-0..65504 correctly).
    spv::Id standard =
        builder_->createUnaryBuiltinCall(type_uint_, ext_inst_glsl_std_450_,
                                         GLSLstd450PackHalf2x16, float2_value);

    // Detect where standard conversion produced Inf or NaN
    // (exponent field = 31, i.e. bits [14:10] all set = 0x7C00)
    // in each 16-bit lane of the packed result.
    spv::Id const_0x7C00 = builder_->makeUintConstant(0x7C00);
    spv::Id lower_exp = builder_->createBinOp(spv::OpBitwiseAnd, type_uint_,
                                              standard, const_0x7C00);
    spv::Id lower_overflow = builder_->createBinOp(spv::OpIEqual, type_bool_,
                                                   lower_exp, const_0x7C00);
    spv::Id upper_bits =
        builder_->createBinOp(spv::OpShiftRightLogical, type_uint_, standard,
                              builder_->makeUintConstant(16));
    spv::Id upper_exp = builder_->createBinOp(spv::OpBitwiseAnd, type_uint_,
                                              upper_bits, const_0x7C00);
    spv::Id upper_overflow = builder_->createBinOp(spv::OpIEqual, type_bool_,
                                                   upper_exp, const_0x7C00);

    // For values that overflowed, compute extended range encoding:
    // 1. Clamp to +/-131008.0 (max extended float16 can represent).
    spv::Id const_131008 = builder_->makeFloatConstant(131008.0f);
    spv::Id const_neg_131008 = builder_->makeFloatConstant(-131008.0f);
    id_vector_temp_.clear();
    id_vector_temp_.push_back(const_neg_131008);
    id_vector_temp_.push_back(const_neg_131008);
    spv::Id const_neg_131008_vec2 =
        builder_->makeCompositeConstant(type_float2_, id_vector_temp_);
    id_vector_temp_.clear();
    id_vector_temp_.push_back(const_131008);
    id_vector_temp_.push_back(const_131008);
    spv::Id const_131008_vec2 =
        builder_->makeCompositeConstant(type_float2_, id_vector_temp_);
    spv::Id clamped = builder_->createTriBuiltinCall(
        type_float2_, ext_inst_glsl_std_450_, GLSLstd450FClamp, float2_value,
        const_neg_131008_vec2, const_131008_vec2);

    // 2. Halve to bring into standard float16 range (max 65504).
    spv::Id const_half = builder_->makeFloatConstant(0.5f);
    id_vector_temp_.clear();
    id_vector_temp_.push_back(const_half);
    id_vector_temp_.push_back(const_half);
    spv::Id const_half_vec2 =
        builder_->makeCompositeConstant(type_float2_, id_vector_temp_);
    spv::Id halved = builder_->createBinOp(spv::OpFMul, type_float2_, clamped,
                                           const_half_vec2);

    // 3. Convert the halved value (will have exponent <= 30).
    spv::Id halved_packed = builder_->createUnaryBuiltinCall(
        type_uint_, ext_inst_glsl_std_450_, GLSLstd450PackHalf2x16, halved);

    // 4. Increment exponent by 1 in both lanes (add 0x0400 to each
    //    16-bit half = 0x04000400) to compensate for the halving.
    spv::Id extended =
        builder_->createBinOp(spv::OpIAdd, type_uint_, halved_packed,
                              builder_->makeUintConstant(0x04000400));

    // Select: use extended result where standard gave Inf/NaN,
    // keep standard result otherwise. Per-lane selection via masking.
    spv::Id const_0xFFFF = builder_->makeUintConstant(0xFFFF);
    spv::Id const_0xFFFF0000 = builder_->makeUintConstant(0xFFFF0000);
    spv::Id result_lower = builder_->createTriOp(
        spv::OpSelect, type_uint_, lower_overflow,
        builder_->createBinOp(spv::OpBitwiseAnd, type_uint_, extended,
                              const_0xFFFF),
        builder_->createBinOp(spv::OpBitwiseAnd, type_uint_, standard,
                              const_0xFFFF));
    spv::Id result_upper = builder_->createTriOp(
        spv::OpSelect, type_uint_, upper_overflow,
        builder_->createBinOp(spv::OpBitwiseAnd, type_uint_, extended,
                              const_0xFFFF0000),
        builder_->createBinOp(spv::OpBitwiseAnd, type_uint_, standard,
                              const_0xFFFF0000));
    return builder_->createBinOp(spv::OpBitwiseOr, type_uint_, result_lower,
                                 result_upper);
  };

  // k_16_FLOAT
  {
    begin_format_case({xenos::ColorFormat::k_16_FLOAT});
    {
      EMIdArray format_packed_16_float;
      for_each_eM([&](uint32_t eM_index) {
        id_vector_temp_.clear();
        id_vector_temp_.push_back(builder_->createCompositeExtract(
            eM_swapped[eM_index], type_float_, 0));
        id_vector_temp_.push_back(const_float_0_);
        spv::Id format_packed_16_float_x = pack_half_2x16_extended_range(
            builder_->createCompositeConstruct(type_float2_, id_vector_temp_));
        id_vector_temp_.clear();
        id_vector_temp_.resize(4, const_uint_0_);
        id_vector_temp_.front() = format_packed_16_float_x;
        format_packed_16_float[eM_index] =
            builder_->createCompositeConstruct(type_uint4_, id_vector_temp_);
      });
      add_format_case(format_packed_16_float, 1);
    }
  }

  // k_16_16_FLOAT
  begin_format_case({xenos::ColorFormat::k_16_16_FLOAT});
  {
    EMIdArray format_packed_16_16_float;
    for_each_eM([&](uint32_t eM_index) {
      uint_vector_temp_.clear();
      uint_vector_temp_.push_back(0);
      uint_vector_temp_.push_back(1);
      spv::Id format_packed_16_16_float_xy =
          pack_half_2x16_extended_range(builder_->createRvalueSwizzle(
              spv::NoPrecision, type_float2_, eM_swapped[eM_index],
              uint_vector_temp_));
      id_vector_temp_.clear();
      id_vector_temp_.resize(4, const_uint_0_);
      id_vector_temp_.front() = format_packed_16_16_float_xy;
      format_packed_16_16_float[eM_index] =
          builder_->createCompositeConstruct(type_uint4_, id_vector_temp_);
    });
    add_format_case(format_packed_16_16_float, 2);
  }

  // k_16_16_16_16_FLOAT
  begin_format_case({xenos::ColorFormat::k_16_16_16_16_FLOAT});
  {
    EMIdArray format_packed_16_16_16_16_float;
    for_each_eM([&](uint32_t eM_index) {
      spv::Id format_packed_16_16_16_16_float_xy_zw[2];
      for (uint32_t component_index = 0; component_index < 2;
           ++component_index) {
        uint_vector_temp_.clear();
        uint_vector_temp_.push_back(2 * component_index);
        uint_vector_temp_.push_back(2 * component_index + 1);
        format_packed_16_16_16_16_float_xy_zw[component_index] =
            pack_half_2x16_extended_range(builder_->createRvalueSwizzle(
                spv::NoPrecision, type_float2_, eM_swapped[eM_index],
                uint_vector_temp_));
      }
      id_vector_temp_.clear();
      id_vector_temp_.push_back(format_packed_16_16_16_16_float_xy_zw[0]);
      id_vector_temp_.push_back(format_packed_16_16_16_16_float_xy_zw[1]);
      id_vector_temp_.push_back(const_uint_0_);
      id_vector_temp_.push_back(const_uint_0_);
      format_packed_16_16_16_16_float[eM_index] =
          builder_->createCompositeConstruct(type_uint4_, id_vector_temp_);
    });
    add_format_case(format_packed_16_16_16_16_float, 3);
  }

  // k_32_FLOAT
  begin_format_case({xenos::ColorFormat::k_32_FLOAT});
  {
    EMIdArray format_packed_32_float;
    for_each_eM([&](uint32_t eM_index) {
      format_packed_32_float[eM_index] = builder_->createUnaryOp(
          spv::OpBitcast, type_uint4_, eM_swapped[eM_index]);
    });
    add_format_case(format_packed_32_float, 2);
  }

  // k_32_32_FLOAT
  begin_format_case({xenos::ColorFormat::k_32_32_FLOAT});
  {
    EMIdArray format_packed_32_32_float;
    for_each_eM([&](uint32_t eM_index) {
      format_packed_32_32_float[eM_index] = builder_->createUnaryOp(
          spv::OpBitcast, type_uint4_, eM_swapped[eM_index]);
    });
    add_format_case(format_packed_32_32_float, 3);
  }

  // k_32_32_32_32_FLOAT
  begin_format_case({xenos::ColorFormat::k_32_32_32_32_FLOAT});
  {
    EMIdArray format_packed_32_32_32_32_float;
    for_each_eM([&](uint32_t eM_index) {
      format_packed_32_32_32_32_float[eM_index] = builder_->createUnaryOp(
          spv::OpBitcast, type_uint4_, eM_swapped[eM_index]);
    });
    add_format_case(format_packed_32_32_32_32_float, 4);
  }

  format_switch.makeEndSwitch();

  // Select the result and the element size based on the format.
  // Phi must be the first instructions in a block.
  EMIdArray eM_packed;
  for_each_eM([&](uint32_t eM_index) {
    auto eM_packed_phi = std::make_unique<spv::Instruction>(
        builder_->getUniqueId(), type_uint4_, spv::OpPhi);
    // Default case for an invalid format.
    eM_packed_phi->addIdOperand(const_uint4_0_);
    eM_packed_phi->addIdOperand(format_switch.getDefaultPhiParent());
    for (const FormatCase& format_case : format_cases) {
      eM_packed_phi->addIdOperand(format_case.eM_packed[eM_index]);
      eM_packed_phi->addIdOperand(format_case.phi_parent);
    }
    eM_packed[eM_index] = eM_packed_phi->getResultId();
    builder_->getBuildPoint()->addInstruction(std::move(eM_packed_phi));
  });
  spv::Id element_bytes_log2;
  {
    auto element_bytes_log2_phi = std::make_unique<spv::Instruction>(
        builder_->getUniqueId(), type_uint_, spv::OpPhi);
    // Default case for an invalid format (doesn't enter any element size
    // conditional, skipped).
    element_bytes_log2_phi->addIdOperand(builder_->makeUintConstant(5));
    element_bytes_log2_phi->addIdOperand(format_switch.getDefaultPhiParent());
    for (const FormatCase& format_case : format_cases) {
      element_bytes_log2_phi->addIdOperand(format_case.element_bytes_log2);
      element_bytes_log2_phi->addIdOperand(format_case.phi_parent);
    }
    element_bytes_log2 = element_bytes_log2_phi->getResultId();
    builder_->getBuildPoint()->addInstruction(
        std::move(element_bytes_log2_phi));
  }

  // Endian-swap.
  spv::Id endian =
      format_info_is_spec_constant
          ? format_info_binary(spv::OpBitwiseAnd, type_uint_, format_info,
                               builder_->makeUintConstant(0b111))
          : builder_->createTriOp(spv::OpBitFieldUExtract, type_uint_,
                                  format_info, const_uint_0_,
                                  builder_->makeUintConstant(3));
  if (guards) {
    // If all the streams have the same endianness, make it a constant so the
    // swaps are folded.
    for (uint32_t endian_index = 0;
         endian_index < uint32_t(guards->endian_only.size()); ++endian_index) {
      endian = builder_->createTriOp(spv::OpSelect, type_uint_,
                                     guards->endian_only[endian_index],
                                     builder_->makeUintConstant(endian_index),
                                     endian);
    }
  }
  for_each_eM([&](uint32_t eM_index) {
    eM_packed[eM_index] = EndianSwap128Uint4(eM_packed[eM_index], endian);
  });

  // Load the index of eM0 in the stream.
  spv::Id eM0_index = builder_->createTriOp(
      spv::OpBitFieldUExtract, type_uint_,
      builder_->createCompositeExtract(eA_vector, type_uint_, 1), const_uint_0_,
      builder_->makeUintConstant(23));

  // Check how many elements starting from eM0 are within the bounds of the
  // stream, and from the eM# that were written, exclude the out-of-bounds ones.
  // The index can't be negative, and the index and the count are limited to 23
  // bits, so it's safe to use 32-bit signed subtraction and clamping to get the
  // remaining eM# count.
  spv::Id eM_indices_to_store = builder_->createTriOp(
      spv::OpBitFieldUExtract, type_uint_,
      eM_written,
      const_uint_0_,
      builder_->createUnaryOp(
          spv::OpBitcast, type_uint_,
          builder_->createTriBuiltinCall(
              type_int_, ext_inst_glsl_std_450_, GLSLstd450SClamp,
              builder_->createBinOp(
                  spv::OpISub, type_int_,
                  builder_->createUnaryOp(
                      spv::OpBitcast, type_int_,
                      builder_->createTriOp(spv::OpBitFieldUExtract, type_uint_,
                                            builder_->createCompositeExtract(
                                                eA_vector, type_uint_, 3),
                                            const_uint_0_,
                                            builder_->makeUintConstant(23))),
                  builder_->createUnaryOp(spv::OpBitcast, type_int_,
                                          eM0_index)),
              const_int_0_,
              builder_->makeIntConstant(ucode::kMaxMemExportElementCount))));

  // Get the eM0 address in bytes.
  // Left-shift the stream base address by 2 to both convert it from dwords to
  // bytes and drop the upper bits.
  spv::Id const_uint_2 = builder_->makeUintConstant(2);
  spv::Id eM0_address_bytes = builder_->createBinOp(
      spv::OpIAdd, type_uint_,
      builder_->createBinOp(
          spv::OpShiftLeftLogical, type_uint_,
          builder_->createCompositeExtract(eA_vector, type_uint_, 0),
          const_uint_2),
      builder_->createBinOp(spv::OpShiftLeftLogical, type_uint_, eM0_index,
                            element_bytes_log2));

  // Store based on the element size.
  auto store_needed_eM = [&](std::function<void(uint32_t eM_index)> fn) {
    for_each_eM([&](uint32_t eM_index) {
      SpirvBuilder::IfBuilder if_eM_needed(
          builder_->createBinOp(
              spv::OpINotEqual, type_bool_,
              builder_->createBinOp(spv::OpBitwiseAnd, type_uint_,
                                    eM_indices_to_store,
                                    builder_->makeUintConstant(1u << eM_index)),
              const_uint_0_),
          spv::SelectionControlDontFlattenMask, *builder_, 2, 1);
      fn(eM_index);
      if_eM_needed.makeEndIf();
    });
  };
  SpirvBuilder::SwitchBuilder element_size_switch(
      element_bytes_log2, spv::SelectionControlDontFlattenMask, *builder_);
  // With guards, the stores for each element size are in a conditional on the
  // specialization constant boolean for the size, so the driver can drop the
  // sizes not used by the draw (including the 8/16-bit atomic
  // read-modify-write).
  std::optional<SpirvBuilder::IfBuilder> element_size_guard;
  auto begin_element_size_case = [&](uint32_t element_size_log2) {
    assert_false(element_size_guard.has_value());
    element_size_switch.makeBeginCase(element_size_log2);
    if (guards &&
        guards->element_size_enabled[element_size_log2] != spv::NoResult) {
      element_size_guard.emplace(
          guards->element_size_enabled[element_size_log2],
          spv::SelectionControlDontFlattenMask, *builder_);
    }
  };
  auto end_element_size_case = [&]() {
    if (element_size_guard.has_value()) {
      element_size_guard->makeEndIf();
      element_size_guard.reset();
    }
  };
  {
    begin_element_size_case(0);
    {
      store_needed_eM([&](uint32_t eM_index) {
        spv::Id element_address_bytes =
            eM_index != 0 ? builder_->createBinOp(
                                spv::OpIAdd, type_uint_, eM0_address_bytes,
                                builder_->makeUintConstant(eM_index))
                          : eM0_address_bytes;
        // replace_shift = 8 * (element_address_bytes & 3)
        spv::Id replace_shift = builder_->createQuadOp(
            spv::OpBitFieldInsert, type_uint_, const_uint_0_,
            element_address_bytes, builder_->makeUintConstant(3), const_uint_2);
        StoreUint32ToSharedMemory(
            builder_->createBinOp(spv::OpShiftLeftLogical, type_uint_,
                                  builder_->createCompositeExtract(
                                      eM_packed[eM_index], type_uint_, 0),
                                  replace_shift),
            builder_->createUnaryOp(
                spv::OpBitcast, type_int_,
                builder_->createBinOp(spv::OpShiftRightLogical, type_uint_,
                                      element_address_bytes, const_uint_2)),
            builder_->createBinOp(spv::OpShiftLeftLogical, type_uint_,
                                  builder_->makeUintConstant(0xFFu),
                                  replace_shift));
      });
    }
    end_element_size_case();
  }
  {
    begin_element_size_case(1);
    {
      spv::Id const_uint_1 = builder_->makeUintConstant(1);
      spv::Id eM0_address_words = builder_->createBinOp(
          spv::OpShiftRightLogical, type_uint_, eM0_address_bytes, const_uint_1);
      store_needed_eM([&](uint32_t eM_index) {
        spv::Id element_address_words =
            eM_index != 0 ? builder_->createBinOp(
                                spv::OpIAdd, type_uint_, eM0_address_words,
                                builder_->makeUintConstant(eM_index))
                          : eM0_address_words;
        // replace_shift = 16 * (element_address_words & 1)
        spv::Id replace_shift = builder_->createQuadOp(
            spv::OpBitFieldInsert, type_uint_, const_uint_0_,
            element_address_words, builder_->makeUintConstant(4), const_uint_1);
        StoreUint32ToSharedMemory(
            builder_->createBinOp(spv::OpShiftLeftLogical, type_uint_,
                                  builder_->createCompositeExtract(
                                      eM_packed[eM_index], type_uint_, 0),
                                  replace_shift),
            builder_->createUnaryOp(
                spv::OpBitcast, type_int_,
                builder_->createBinOp(spv::OpShiftRightLogical, type_uint_,
                                      element_address_words, const_uint_1)),
            builder_->createBinOp(spv::OpShiftLeftLogical, type_uint_,
                                  builder_->makeUintConstant(0xFFFFu),
                                  replace_shift));
      });
    }
    end_element_size_case();
  }
  begin_element_size_case(2);
  {
    spv::Id eM0_address_dwords = builder_->createBinOp(
        spv::OpShiftRightLogical, type_uint_, eM0_address_bytes, const_uint_2);
    store_needed_eM([&](uint32_t eM_index) {
      StoreUint32ToSharedMemory(
          builder_->createCompositeExtract(eM_packed[eM_index], type_uint_, 0),
          builder_->createUnaryOp(
              spv::OpBitcast, type_int_,
              eM_index != 0 ? builder_->createBinOp(
                                  spv::OpIAdd, type_uint_, eM0_address_dwords,
                                  builder_->makeUintConstant(eM_index))
                            : eM0_address_dwords));
    });
  }
  end_element_size_case();
  begin_element_size_case(3);
  {
    spv::Id eM0_address_dwords = builder_->createBinOp(
        spv::OpShiftRightLogical, type_uint_, eM0_address_bytes, const_uint_2);
    store_needed_eM([&](uint32_t eM_index) {
      spv::Id element_value = eM_packed[eM_index];
      spv::Id element_address_dwords_int = builder_->createUnaryOp(
          spv::OpBitcast, type_int_,
          eM_index != 0 ? builder_->createBinOp(
                              spv::OpIAdd, type_uint_, eM0_address_dwords,
                              builder_->makeUintConstant(2 * eM_index))
                        : eM0_address_dwords);
      StoreUint32ToSharedMemory(
          builder_->createCompositeExtract(element_value, type_uint_, 0),
          element_address_dwords_int);
      StoreUint32ToSharedMemory(
          builder_->createCompositeExtract(element_value, type_uint_, 1),
          builder_->createBinOp(spv::OpIAdd, type_int_,
                                element_address_dwords_int,
                                builder_->makeIntConstant(1)));
    });
  }
  end_element_size_case();
  begin_element_size_case(4);
  {
    spv::Id eM0_address_dwords = builder_->createBinOp(
        spv::OpShiftRightLogical, type_uint_, eM0_address_bytes, const_uint_2);
    store_needed_eM([&](uint32_t eM_index) {
      spv::Id element_value = eM_packed[eM_index];
      spv::Id element_address_dwords_int = builder_->createUnaryOp(
          spv::OpBitcast, type_int_,
          eM_index != 0 ? builder_->createBinOp(
                              spv::OpIAdd, type_uint_, eM0_address_dwords,
                              builder_->makeUintConstant(4 * eM_index))
                        : eM0_address_dwords);
      StoreUint32ToSharedMemory(
          builder_->createCompositeExtract(element_value, type_uint_, 0),
          element_address_dwords_int);
      for (uint32_t element_dword_index = 1; element_dword_index < 4;
           ++element_dword_index) {
        StoreUint32ToSharedMemory(
            builder_->createCompositeExtract(element_value, type_uint_,
                                             element_dword_index),
            builder_->createBinOp(spv::OpIAdd, type_int_,
                                  element_address_dwords_int,
                                  builder_->makeIntConstant(
                                      static_cast<int>(element_dword_index))));
      }
    });
  }
  end_element_size_case();
  element_size_switch.makeEndSwitch();
}

}  // namespace gpu
}  // namespace xe
