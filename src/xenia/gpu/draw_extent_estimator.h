/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_DRAW_EXTENT_ESTIMATOR_H_
#define XENIA_GPU_DRAW_EXTENT_ESTIMATOR_H_

#include <cstdint>
#include <optional>

#include "xenia/gpu/register_file.h"
#include "xenia/gpu/shader.h"
#include "xenia/gpu/shader_interpreter.h"
#include "xenia/gpu/trace_writer.h"
#include "xenia/memory.h"

namespace xe {
namespace gpu {

class DrawExtentEstimator {
 public:
  DrawExtentEstimator(const RegisterFile& register_file, const Memory& memory,
                      TraceWriter* trace_writer)
      : register_file_(register_file),
        memory_(memory),
        trace_writer_(trace_writer),
        shader_interpreter_(register_file, memory) {
    shader_interpreter_.SetTraceWriter(trace_writer);
  }

  // The shader must have its ucode analyzed.
  uint32_t EstimateVertexMaxY(const Shader& vertex_shader);
  uint32_t EstimateMaxY(bool try_to_estimate_vertex_max_y,
                        const Shader& vertex_shader);

  // For a draw of exactly one rectangle of a rectangle list (such as a
  // screen-space clear), executes the vertex shader on the CPU for its three
  // vertices, and if they are three corners of an axis-aligned rectangle with
  // the same depth and W that can't be affected by Z clipping, returns the
  // range of guest render target pixels entirely inside the rectangle (all
  // samples of them are covered regardless of the sample count), as
  // [left, right) x [top, bottom), not clamped to the scissor, the viewport or
  // the render target (so the bounds may be negative). Returns false if this
  // can't be proven for the draw. The shader must have its ucode analyzed.
  bool EstimateSingleRectangleCoveredPixels(
      const Shader& vertex_shader, int32_t& left_out, int32_t& top_out,
      int32_t& right_out, int32_t& bottom_out, float* z_out = nullptr,
      bool* exact_pixel_aligned_out = nullptr);

 private:
  class PositionYExportSink : public ShaderInterpreter::ExportSink {
   public:
    void Export(ucode::ExportRegister export_register, const float* value,
                uint32_t value_mask) override;

    void Reset() {
      position_y_.reset();
      position_w_.reset();
      point_size_.reset();
      vertex_kill_.reset();
    }

    const std::optional<float>& position_y() const { return position_y_; }
    const std::optional<float>& position_w() const { return position_w_; }
    const std::optional<float>& point_size() const { return point_size_; }
    const std::optional<uint32_t>& vertex_kill() const { return vertex_kill_; }

   private:
    std::optional<float> position_y_;
    std::optional<float> position_w_;
    std::optional<float> point_size_;
    std::optional<uint32_t> vertex_kill_;
  };

  class PositionExportSink : public ShaderInterpreter::ExportSink {
   public:
    void Export(ucode::ExportRegister export_register, const float* value,
                uint32_t value_mask) override;

    void Reset() {
      position_written_ = 0;
      vertex_kill_.reset();
    }

    // Bit mask of the position components written.
    uint32_t position_written() const { return position_written_; }
    const float* position() const { return position_; }
    const std::optional<uint32_t>& vertex_kill() const { return vertex_kill_; }

   private:
    float position_[4] = {};
    uint32_t position_written_ = 0;
    std::optional<uint32_t> vertex_kill_;
  };

  const RegisterFile& register_file_;
  const Memory& memory_;
  TraceWriter* trace_writer_;

  ShaderInterpreter shader_interpreter_;
};

}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_DRAW_EXTENT_ESTIMATOR_H_
