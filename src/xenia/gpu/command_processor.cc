/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/gpu/command_processor.h"

#include <cstdio>
#include <filesystem>
#include <thread>

#include "third_party/fmt/include/fmt/format.h"
#include "xenia/base/byte_stream.h"
#include "xenia/base/clock.h"
#include "xenia/base/cvar.h"
#include "xenia/base/filesystem.h"
#include "xenia/base/logging.h"
#include "xenia/base/profiling.h"
#include "xenia/base/threading.h"
#include "xenia/config.h"
#include "xenia/gpu/gpu_flags.h"
#include "xenia/gpu/graphics_system.h"
#include "xenia/gpu/packet_disassembler.h"
#include "xenia/gpu/sampler_info.h"
#include "xenia/gpu/texture_info.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/user_module.h"
#if !defined(NDEBUG)

#define XE_ENABLE_GPU_REG_WRITE_LOGGING 1
#endif
DEFINE_bool(
    log_guest_driven_gpu_register_written_values, false,
    "Only does anything in debug builds, if set will log every write to a gpu "
    "register done by a guest. Does not log writes that are done by the CP on "
    "its own, just ones the guest makes or instructs it to make.",
    "GPU");

DEFINE_bool(disassemble_pm4, false,
            "Only does anything in debug builds, if set will disassemble and "
            "log all PM4 packets sent to the CP.",
            "GPU");

DEFINE_bool(
    log_ringbuffer_kickoff_initiator_bts, false,
    "Only does anything in debug builds, if set will log the pseudo-stacktrace "
    "of the guest thread that wrote the new read position.",
    "GPU");

DEFINE_bool(clear_memory_page_state, true,
            "Clear uploaded CPU pages each frame while keeping GPU writes. "
            "(Disable for minor performance boost, but may break rendering)",
            "GPU");

DEFINE_string(
    readback_resolve, "fast",
    "Controls CPU readback of render-to-texture resolve results.\n"
    " fast: Read from previous frame, copy every frame (default)\n"
    " some: Read from previous frame, skip copy on cache hit\n"
    " full: Wait for GPU to finish (accurate but slow, GPU-CPU sync stall)\n"
    " none: Disable readback completely (some games render better without it)",
    "GPU");

DEFINE_bool(
    readback_memexport, true,
    "Read data written by memory export in shaders on the CPU. "
    "This is needed in some games but many only access exported data on "
    "the GPU, so can be disabled for minor optimization. When "
    "combined with readback_memexport_fast, performance impact is minimal.",
    "GPU");

DEFINE_bool(readback_memexport_fast, true,
            "Use fast (double-buffered, 1 frame delayed) readback for "
            "memexport instead\n"
            "of immediate GPU sync. Removes main performance penalty when "
            "readback_memexport\n"
            "is enabled at the expense of accuracy.",
            "GPU");

DEFINE_path(trace_dump_resolves_path, "",
            "If set, write every resolve's guest output and copy registers to "
            "this folder (forces readback_resolve=full). For comparing GPU "
            "backends checkpoint by checkpoint when replaying a trace.",
            "GPU");
DEFINE_string(trace_dump_edram_draws, "",
              "With trace_dump_resolves_path: also dump the whole EDRAM "
              "after each draw in this inclusive range of draw indices "
              "(e.g. 250-300, or a single index).",
              "GPU");

DEFINE_bool(trace_dump_draw_shaders, false,
            "With trace_dump_resolves_path: log the vertex and pixel shader "
            "hashes of every draw to all_draw_shaders.csv.",
            "GPU");

DEFINE_int32(trace_dump_skip_draw_after_setup, -1,
             "Debugging: for this draw index, set up render targets (including "
             "ownership transfers) but don't issue the draw itself.",
             "GPU");

namespace xe {
namespace gpu {

// This should be written completely differently with support for different
// types.
void SaveGPUSetting(GPUSetting setting, uint64_t value) {
  switch (setting) {
    case GPUSetting::ClearMemoryPageState:
      OVERRIDE_bool(clear_memory_page_state, static_cast<bool>(value));
      break;
    case GPUSetting::ReadbackMemexport:
      OVERRIDE_bool(readback_memexport, static_cast<bool>(value));
      break;
    case GPUSetting::ReadbackMemexportFast:
      OVERRIDE_bool(readback_memexport_fast, static_cast<bool>(value));
      break;
  }
}

bool GetGPUSetting(GPUSetting setting) {
  switch (setting) {
    case GPUSetting::ClearMemoryPageState:
      return cvars::clear_memory_page_state;
    case GPUSetting::ReadbackMemexport:
      return cvars::readback_memexport;
    case GPUSetting::ReadbackMemexportFast:
      return cvars::readback_memexport_fast;
    default:
      return false;
  }
}

static ReadbackResolveMode ParseReadbackResolveMode() {
  const std::string& mode = cvars::readback_resolve;
  if (mode == "full") {
    return ReadbackResolveMode::kFull;
  } else if (mode == "some") {
    return ReadbackResolveMode::kSome;
  } else if (mode == "none") {
    return ReadbackResolveMode::kDisabled;
  } else {
    // Default to "fast" for any unrecognized value
    return ReadbackResolveMode::kFast;
  }
}

static void SetReadbackResolveCvar(const std::string& mode) {
  OVERRIDE_string(readback_resolve, mode);
}

using namespace xe::gpu::xenos;

CommandProcessor::CommandProcessor(GraphicsSystem* graphics_system,
                                   kernel::KernelState* kernel_state)
    : reader_(nullptr, 0),
      memory_(graphics_system->memory()),
      kernel_state_(kernel_state),
      graphics_system_(graphics_system),
      register_file_(graphics_system_->register_file()),
      trace_writer_(graphics_system->memory()->physical_membase()),
      worker_running_(true),
      write_ptr_index_event_(xe::threading::Event::CreateAutoResetEvent(false)),
      write_ptr_index_(0) {
  assert_not_null(write_ptr_index_event_);
  // Resolve dumps read the result from guest memory right after the copy.
  if (!cvars::trace_dump_resolves_path.empty()) {
    SetReadbackResolveCvar("full");
  }
  // Parse and cache readback resolve mode once
  cached_readback_resolve_mode_ = ParseReadbackResolveMode();
}

CommandProcessor::~CommandProcessor() = default;

bool CommandProcessor::ShouldSkipDrawAfterSetupForDump() const {
  return cvars::trace_dump_skip_draw_after_setup >= 0 &&
         uint32_t(cvars::trace_dump_skip_draw_after_setup) ==
             draw_dump_index_;
}

void CommandProcessor::DumpEdramAfterDrawIfRequested() {
  const uint32_t draw = draw_dump_index_++;
  if (cvars::trace_dump_draw_shaders &&
      !cvars::trace_dump_resolves_path.empty()) {
    FILE* all_shaders_file = xe::filesystem::OpenFile(
        std::filesystem::path(cvars::trace_dump_resolves_path) /
            "all_draw_shaders.csv",
        "ab");
    if (all_shaders_file) {
      std::fputs(fmt::format("{},{:016X},{:016X}\n", draw,
                             active_vertex_shader_
                                 ? active_vertex_shader_->ucode_data_hash()
                                 : 0,
                             active_pixel_shader_
                                 ? active_pixel_shader_->ucode_data_hash()
                                 : 0)
                     .c_str(),
                 all_shaders_file);
      std::fclose(all_shaders_file);
    }
  }
  if (cvars::trace_dump_edram_draws.empty() ||
      cvars::trace_dump_resolves_path.empty()) {
    return;
  }
  unsigned first = 0, last = 0;
  const int parsed = std::sscanf(cvars::trace_dump_edram_draws.c_str(),
                                "%u-%u", &first, &last);
  if (parsed < 1) {
    return;
  }
  if (parsed == 1) {
    last = first;
  }
  if (draw < first || draw > last) {
    return;
  }
  {
    // Draw state for matching dumps to draws across backends.
    const RegisterFile& regs = *register_file_;
    const std::filesystem::path& state_dir =
        cvars::trace_dump_resolves_path;
    std::filesystem::create_directories(state_dir);
    const std::filesystem::path state_path = state_dir / "edram_draws.csv";
    const bool new_file = !std::filesystem::exists(state_path);
    FILE* state_file = xe::filesystem::OpenFile(state_path, "ab");
    if (state_file) {
      if (new_file) {
        std::fputs("draw,vgt_draw_initiator,rb_modecontrol,rb_surface_info,rb_color_info,rb_color1_info,rb_color2_info,rb_color3_info,rb_depth_info,rb_color_mask,rb_colorcontrol,rb_blendcontrol0,rb_depthcontrol,pa_su_sc_mode_cntl,sq_program_cntl,pa_sc_window_scissor_tl,pa_sc_window_scissor_br,tf0_0,tf0_1,tf0_2,tf0_3,tf0_4,tf0_5,tf1_0,tf1_1,tf1_2,tf1_3,tf1_4,tf1_5\n", state_file);
      }
      std::fputs(
          fmt::format("{},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X}\n", draw,
                      regs[XE_GPU_REG_VGT_DRAW_INITIATOR], regs[XE_GPU_REG_RB_MODECONTROL], regs[XE_GPU_REG_RB_SURFACE_INFO], regs[XE_GPU_REG_RB_COLOR_INFO], regs[XE_GPU_REG_RB_COLOR1_INFO], regs[XE_GPU_REG_RB_COLOR2_INFO], regs[XE_GPU_REG_RB_COLOR3_INFO], regs[XE_GPU_REG_RB_DEPTH_INFO], regs[XE_GPU_REG_RB_COLOR_MASK], regs[XE_GPU_REG_RB_COLORCONTROL], regs[XE_GPU_REG_RB_BLENDCONTROL0], regs[XE_GPU_REG_RB_DEPTHCONTROL], regs[XE_GPU_REG_PA_SU_SC_MODE_CNTL], regs[XE_GPU_REG_SQ_PROGRAM_CNTL], regs[XE_GPU_REG_PA_SC_WINDOW_SCISSOR_TL], regs[XE_GPU_REG_PA_SC_WINDOW_SCISSOR_BR],
                      regs[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + 0], regs[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + 1], regs[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + 2], regs[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + 3], regs[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + 4], regs[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + 5], regs[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + 6], regs[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + 7], regs[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + 8], regs[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + 9], regs[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + 10], regs[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + 11])
              .c_str(),
          state_file);
      std::fclose(state_file);
    }
    FILE* shader_file =
        xe::filesystem::OpenFile(state_dir / "edram_draw_shaders.csv", "ab");
    if (shader_file) {
      std::fputs(fmt::format("{},{:016X},{:016X}\n", draw,
                             active_vertex_shader_
                                 ? active_vertex_shader_->ucode_data_hash()
                                 : 0,
                             active_pixel_shader_
                                 ? active_pixel_shader_->ucode_data_hash()
                                 : 0)
                     .c_str(),
                 shader_file);
      std::fclose(shader_file);
    }
  }
  std::vector<uint8_t> edram;
  if (!ReadbackEdramForDump(edram)) {
    XELOGE("EDRAM dump after draw {} is not supported or failed", draw);
    return;
  }
  const std::filesystem::path& dir = cvars::trace_dump_resolves_path;
  std::filesystem::create_directories(dir);
  FILE* file = xe::filesystem::OpenFile(
      dir / fmt::format("edram_draw_{:05}.bin", draw), "wb");
  if (file) {
    std::fwrite(edram.data(), 1, edram.size(), file);
    std::fclose(file);
  }
  DumpTextureAfterDraw(draw, dir);
}

bool CommandProcessor::IssueCopyAndDumpResolve() {
  last_resolve_address_ = 0;
  last_resolve_length_ = 0;
  const bool result = IssueCopy();
  if (cvars::trace_dump_resolves_path.empty()) {
    return result;
  }

  const std::filesystem::path& dir = cvars::trace_dump_resolves_path;
  const uint32_t index = resolve_dump_index_++;
  if (index == 0) {
    std::filesystem::create_directories(dir);
  }
  const RegisterFile& regs = *register_file_;
  const uint32_t address = last_resolve_address_;
  const uint32_t length = last_resolve_length_;

  // One CSV row per resolve, including ones that wrote nothing (clears), so
  // indices line up across backends.
  FILE* index_file =
      xe::filesystem::OpenFile(dir / "resolves.csv", index ? "ab" : "wb");
  if (index_file) {
    if (!index) {
      std::fputs(
          "index,result,address,length,rb_copy_control,rb_copy_dest_base,"
          "rb_copy_dest_pitch,rb_copy_dest_info,rb_copy_surface_slice,"
          "rb_surface_info,rb_color_info,rb_color1_info,rb_depth_info,"
          "rb_modecontrol,pa_sc_window_offset,draws_before\n",
          index_file);
    }
    std::fputs(
        fmt::format("{},{},0x{:08X},{},0x{:08X},0x{:08X},0x{:08X},0x{:08X},"
                    "0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},0x{:08X},"
                    "0x{:08X},{}\n",
                    index, uint32_t(result), address, length,
                    regs[XE_GPU_REG_RB_COPY_CONTROL],
                    regs[XE_GPU_REG_RB_COPY_DEST_BASE],
                    regs[XE_GPU_REG_RB_COPY_DEST_PITCH],
                    regs[XE_GPU_REG_RB_COPY_DEST_INFO],
                    regs[XE_GPU_REG_RB_COPY_SURFACE_SLICE],
                    regs[XE_GPU_REG_RB_SURFACE_INFO],
                    regs[XE_GPU_REG_RB_COLOR_INFO],
                    regs[XE_GPU_REG_RB_COLOR1_INFO],
                    regs[XE_GPU_REG_RB_DEPTH_INFO],
                    regs[XE_GPU_REG_RB_MODECONTROL],
                    regs[XE_GPU_REG_PA_SC_WINDOW_OFFSET], draw_dump_index_)
            .c_str(),
        index_file);
    std::fclose(index_file);
  }

  if (length) {
    FILE* data_file = xe::filesystem::OpenFile(
        dir / fmt::format("resolve_{:05}_{:08X}.bin", index, address), "wb");
    if (data_file) {
      std::fwrite(memory_->TranslatePhysical(address), 1, length, data_file);
      std::fclose(data_file);
    }
  }
  return result;
}

bool CommandProcessor::Initialize() {
  // Android may override cvars after construction; make the cached mode match
  // the effective runtime configuration before any resolve readback decisions.
  cached_readback_resolve_mode_ = ParseReadbackResolveMode();
  XELOGI("CommandProcessor readback_resolve initialized as '{}'",
         cvars::readback_resolve);

  // Initialize the gamma ramps to their default (linear) values - taken from
  // what games set when starting with the sRGB (return value 1)
  // VdGetCurrentDisplayGamma.
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t value = i * 0x3FF / 0xFF;
    reg::DC_LUT_30_COLOR& gamma_ramp_entry = gamma_ramp_256_entry_table_[i];
    gamma_ramp_entry.color_10_blue = value;
    gamma_ramp_entry.color_10_green = value;
    gamma_ramp_entry.color_10_red = value;
  }
  for (uint32_t i = 0; i < 128; ++i) {
    reg::DC_LUT_PWL_DATA gamma_ramp_entry = {};
    gamma_ramp_entry.base = (i * 0xFFFF / 0x7F) & ~UINT32_C(0x3F);
    gamma_ramp_entry.delta = i < 0x7F ? 0x200 : 0;
    for (uint32_t j = 0; j < 3; ++j) {
      gamma_ramp_pwl_rgb_[i][j] = gamma_ramp_entry;
    }
  }

  worker_running_ = true;
  worker_thread_ =
      kernel::object_ref<kernel::XHostThread>(new kernel::XHostThread(
          kernel_state_, 128 * 1024, 0,
          [this]() {
            WorkerThreadMain();
            return 0;
          },
          kernel_state_->GetIdleProcess()));
  worker_thread_->set_name("GPU Commands");
  worker_thread_->Create();

  return true;
}

void CommandProcessor::Shutdown() {
  EndTracing();

  worker_running_ = false;
  save_state_command_admission_.CancelWorkerParkForShutdown();
  write_ptr_index_event_->Set();
  worker_thread_->Wait(0, 0, 0, nullptr);
  worker_thread_.reset();
  {
    std::lock_guard<std::mutex> lock(save_state_pm4_pending_mutex_);
    save_state_pm4_pending_admission_.Reset();
  }
  {
    std::lock_guard<std::mutex> lock(pending_fns_mutex_);
    std::queue<PendingFunction> empty;
    pending_fns_.swap(empty);
  }
}

void CommandProcessor::InitializeShaderStorage(
    const std::filesystem::path& cache_root, uint32_t title_id, bool blocking,
    std::function<void()> completion_callback) {
  if (completion_callback) {
    completion_callback();
  }
}

void CommandProcessor::RequestFrameTrace(
    const std::filesystem::path& root_path) {
  if (trace_state_ == TraceState::kStreaming) {
    XELOGE("Streaming trace; cannot also trace frame.");
    return;
  }
  if (trace_state_ == TraceState::kSingleFrame) {
    XELOGE("Frame trace already pending; ignoring.");
    return;
  }
  trace_state_ = TraceState::kSingleFrame;
  trace_frame_path_ = root_path;
}

void CommandProcessor::BeginTracing(const std::filesystem::path& root_path) {
  if (trace_state_ == TraceState::kStreaming) {
    XELOGE("Streaming already active; ignoring request.");
    return;
  }
  if (trace_state_ == TraceState::kSingleFrame) {
    XELOGE("Frame trace pending; ignoring streaming request.");
    return;
  }
  // Streaming starts on the next primary buffer execute.
  trace_state_ = TraceState::kStreaming;
  trace_stream_path_ = root_path;
}

void CommandProcessor::EndTracing() {
  if (!trace_writer_.is_open()) {
    return;
  }
  assert_true(trace_state_ == TraceState::kStreaming);
  trace_state_ = TraceState::kDisabled;
  trace_writer_.Close();
}

void CommandProcessor::RestoreRegisters(uint32_t first_register,
                                        const uint32_t* register_values,
                                        uint32_t register_count,
                                        bool execute_callbacks) {
  if (first_register > RegisterFile::kRegisterCount ||
      RegisterFile::kRegisterCount - first_register < register_count) {
    XELOGW(
        "CommandProcessor::RestoreRegisters out of bounds (0x{:X} registers "
        "starting with 0x{:X}, while a total of 0x{:X} registers are stored)",
        register_count, first_register, RegisterFile::kRegisterCount);
    if (first_register > RegisterFile::kRegisterCount) {
      return;
    }
    register_count =
        std::min(uint32_t(RegisterFile::kRegisterCount) - first_register,
                 register_count);
  }
  if (execute_callbacks) {
    for (uint32_t i = 0; i < register_count; ++i) {
      WriteRegister(first_register + i, register_values[i]);
    }
  } else {
    std::memcpy(register_file_->values + first_register, register_values,
                sizeof(uint32_t) * register_count);
  }
}

void CommandProcessor::RestoreGammaRamp(
    const reg::DC_LUT_30_COLOR* new_gamma_ramp_256_entry_table,
    const reg::DC_LUT_PWL_DATA* new_gamma_ramp_pwl_rgb,
    uint32_t new_gamma_ramp_rw_component) {
  std::memcpy(gamma_ramp_256_entry_table_, new_gamma_ramp_256_entry_table,
              sizeof(reg::DC_LUT_30_COLOR) * 256);
  std::memcpy(gamma_ramp_pwl_rgb_, new_gamma_ramp_pwl_rgb,
              sizeof(reg::DC_LUT_PWL_DATA) * 3 * 128);
  gamma_ramp_rw_component_ = new_gamma_ramp_rw_component;
  OnGammaRamp256EntryTableValueWritten();
  OnGammaRampPWLValueWritten();
}

void CommandProcessor::CallInThread(std::function<void()> fn) {
  auto producer_admission =
      save_state_command_admission_.EnterPendingCallback();
  // Callable from any thread (e.g. Android memory-pressure callbacks), so the
  // queue must be locked against the worker thread's drain.
  {
    std::unique_lock<std::mutex> lock(pending_fns_mutex_);
    if (!pending_fns_.empty() ||
        !kernel::XThread::IsInThread(worker_thread_.get())) {
      pending_fns_.emplace(std::move(fn), std::move(producer_admission));
      return;
    }
  }
  fn();
}

bool CommandProcessor::HasPendingFns() {
  std::unique_lock<std::mutex> lock(pending_fns_mutex_);
  return !pending_fns_.empty();
}

void CommandProcessor::ClearCaches() {}

void CommandProcessor::InvalidateGpuMemory() {}

void CommandProcessor::ClearReadbackBuffers() {}

void CommandProcessor::SetReadbackResolveMode(ReadbackResolveMode mode) {
  if (cached_readback_resolve_mode_ == mode) {
    return;
  }
  // Update cached value
  cached_readback_resolve_mode_ = mode;
  // Update cvar string for UI display
  const char* mode_str = "fast";
  switch (mode) {
    case ReadbackResolveMode::kDisabled:
      mode_str = "none";
      break;
    case ReadbackResolveMode::kSome:
      mode_str = "some";
      break;
    case ReadbackResolveMode::kFull:
      mode_str = "full";
      break;
    default:
      break;
  }
  SetReadbackResolveCvar(mode_str);

  // Save to per-game config if a title is loaded
  uint32_t title_id = kernel_state_ ? kernel_state_->title_id() : 0;
  if (title_id != 0) {
    toml::table config_table = config::LoadGameConfig(title_id);

    if (!config_table.contains("GPU")) {
      config_table.insert("GPU", toml::table{});
    }

    auto* gpu_table = config_table["GPU"].as_table();
    if (gpu_table) {
      gpu_table->insert_or_assign("readback_resolve", mode_str);
    }

    config::SaveGameConfig(title_id, config_table);
  }
}

void CommandProcessor::SetDesiredSwapPostEffect(
    SwapPostEffect swap_post_effect) {
  if (swap_post_effect_desired_ == swap_post_effect) {
    return;
  }
  swap_post_effect_desired_ = swap_post_effect;
  CallInThread([this, swap_post_effect]() {
    swap_post_effect_actual_ = swap_post_effect;
  });
}

void CommandProcessor::ThrottlePresentation() {
  // Host frame rate limiting based on framerate_limit cvar.
  // This is separate from guest vblank timing (controlled by vsync cvar).
  const uint64_t framerate_limit = cvars::framerate_limit;
  if (framerate_limit == 0) {
    // No host frame limiting
    return;
  }

  const double target_duration_ms =
      1000.0 / static_cast<double>(framerate_limit);
  const uint64_t tick_freq = Clock::guest_tick_frequency();

  const uint64_t target_duration_ticks = static_cast<uint64_t>(
      target_duration_ms * static_cast<double>(tick_freq) / 1000.0);

  // Spin until target duration has elapsed
  while (true) {
    const uint64_t current_time = Clock::QueryGuestTickCount();
    const uint64_t time_delta = current_time - last_swap_time_;

    if (time_delta >= target_duration_ticks) {
      // If we've fallen behind by more than 12.5% of a frame, resync to now
      // rather than banking debt that turns a late 50 ms frame into a 16.7 ms
      // catch-up spike on the next swap (which doubles perceived judder).
      if (time_delta > target_duration_ticks + (target_duration_ticks >> 3)) {
        last_swap_time_ = current_time;
      } else {
        last_swap_time_ += target_duration_ticks;
      }
      return;
    }

    const double elapsed_ms = static_cast<double>(time_delta) /
                              (static_cast<double>(tick_freq) / 1000.0);

    const double remaining_ms = target_duration_ms - elapsed_ms;
#if XE_PLATFORM_WIN32
    // Sleep 90% of remaining, spin the rest for accuracy
    const uint64_t sleep_ns =
        static_cast<uint64_t>(remaining_ms * 1000000.0 * 0.90);
    if (sleep_ns > 0) {
      xe::threading::NanoSleep(sleep_ns);
    }
#else
    // Sleep until 1 ms before the deadline, then short-yield the tail so OS
    // timer slack cannot oversleep and cause 16.7/50 ms vblank beat judder.
    if (remaining_ms > 1.2) {
      const uint64_t sleep_ns =
          static_cast<uint64_t>((remaining_ms - 1.0) * 1000000.0);
      xe::threading::NanoSleep(sleep_ns);
    } else {
      std::this_thread::yield();
    }
#endif
  }
}

void CommandProcessor::WorkerThreadMain() {
  if (!SetupContext()) {
    xe::FatalError("Unable to setup command processor internal state");
    return;
  }

  while (worker_running_) {
    save_state_command_admission_.PollWorkerPark();
    if (!worker_running_) {
      break;
    }
    for (;;) {
      PendingFunction pending_function;
      {
        std::unique_lock<std::mutex> lock(pending_fns_mutex_);
        if (pending_fns_.empty()) {
          break;
        }
        pending_function = std::move(pending_fns_.front());
        pending_fns_.pop();
      }
      pending_function.function();
    }

    uint32_t write_ptr_index = write_ptr_index_.load();
    uint32_t read_ptr_index = read_ptr_index_.load(std::memory_order_relaxed);
    if (write_ptr_index == 0xBAADF00D || read_ptr_index == write_ptr_index) {
      SCOPE_profile_cpu_i("gpu", "xe::gpu::CommandProcessor::Stall");
      // We've run out of commands to execute.
      // We spin here waiting for new ones, as the overhead of waiting on our
      // event is too high.
      PrepareForWait();
      uint32_t loop_count = 0;
      do {
        // If we spin around too much, revert to a "low-power" state.
        if (loop_count > 500) {
          constexpr int wait_time_ms = 2;
          xe::threading::Wait(write_ptr_index_event_.get(), true,
                              std::chrono::milliseconds(wait_time_ms));
        } else {
          xe::threading::MaybeYield();
        }
        loop_count++;
        write_ptr_index = write_ptr_index_.load();
        read_ptr_index = read_ptr_index_.load(std::memory_order_relaxed);
      } while (
          worker_running_ && !HasPendingFns() &&
          !save_state_command_admission_.WorkerParkRequested() &&
          (write_ptr_index == 0xBAADF00D || read_ptr_index == write_ptr_index));
      ReturnFromWait();
      if (!worker_running_ || HasPendingFns() ||
          save_state_command_admission_.WorkerParkRequested()) {
        continue;
      }
    }
    assert_true(read_ptr_index != write_ptr_index);

    // Execute. Note that we handle wraparound transparently.
    read_ptr_index = ExecutePrimaryBuffer(read_ptr_index, write_ptr_index);
    read_ptr_index_.store(read_ptr_index, std::memory_order_relaxed);

    // TODO(benvanik): use reader->Read_update_freq_ and only issue after moving
    //     that many indices.
    // Keep in mind that the gpu also updates the cpu-side copy if the write
    // pointer and read pointer would be equal
    uint32_t read_ptr_writeback_ptr =
        read_ptr_writeback_ptr_.load(std::memory_order_relaxed);
    if (read_ptr_writeback_ptr) {
      xe::store_and_swap<uint32_t>(
          memory_->TranslatePhysical(read_ptr_writeback_ptr), read_ptr_index);
    }
    ReleaseSaveStatePm4AdmissionIfDrained(read_ptr_index);

    // FIXME: We're supposed to process the WAIT_UNTIL register at this point,
    // but no games seem to actually use it.
  }

  ShutdownContext();
}

void CommandProcessor::Pause() {
  if (paused_) {
    return;
  }
  paused_ = true;

  threading::Fence fence;
  CallInThread([&fence]() {
    fence.Signal();
    threading::Thread::GetCurrentThread()->Suspend();
  });

  fence.Wait();
}

bool CommandProcessor::PauseForSaveState(std::string* error_message) {
  if (paused_) {
    if (error_message) {
      *error_message = "The command processor is already paused.";
    }
    return false;
  }
  paused_ = true;
  save_state_pause_requested_.store(true, std::memory_order_release);

  struct PauseRequest {
    std::mutex mutex;
    std::condition_variable condition;
    bool canceled = false;
    bool done = false;
    bool prepared = false;
    std::string error;
  };
  auto request = std::make_shared<PauseRequest>();
  // Halo's Android Vulkan command stream can spend more than five seconds
  // draining a large PM4 batch (especially immediately after restore) while
  // still making forward progress. Keep the rendezvous bounded and
  // cancellation-safe, but don't reject a healthy worker prematurely.
  constexpr auto kSaveStateWorkerDeadline = std::chrono::seconds(15);
  const auto deadline =
      std::chrono::steady_clock::now() + kSaveStateWorkerDeadline;
  CallInThread([this, request, deadline]() {
    {
      std::lock_guard<std::mutex> lock(request->mutex);
      if (request->canceled) {
        request->done = true;
        request->condition.notify_all();
        return;
      }
    }

    std::string prepare_error;
    const bool prepared = PrepareForSaveState(deadline, &prepare_error);
    bool canceled = false;
    {
      std::lock_guard<std::mutex> lock(request->mutex);
      canceled = request->canceled;
      request->prepared = prepared && !canceled;
      request->error = std::move(prepare_error);
      request->done = true;
    }
    request->condition.notify_all();

    if (canceled) {
      if (prepared) {
        ResumeAfterSaveState();
        SetSaveStateEdramSnapshot({});
      }
      return;
    }
    if (prepared) {
      threading::Thread::GetCurrentThread()->Suspend();
    }
  });

  bool prepared = false;
  std::string prepare_error;
  {
    std::unique_lock<std::mutex> lock(request->mutex);
    if (!request->condition.wait_until(
            lock, deadline, [&request]() { return request->done; })) {
      request->canceled = true;
      save_state_pause_requested_.store(false, std::memory_order_release);
      paused_ = false;
      if (error_message) {
        *error_message =
            "The GPU command worker did not reach a safe boundary in time.";
      }
      return false;
    }
    prepared = request->prepared;
    prepare_error = std::move(request->error);
  }
  if (!prepared) {
    save_state_pause_requested_.store(false, std::memory_order_release);
    paused_ = false;
    if (error_message) {
      *error_message = prepare_error.empty()
                           ? "The GPU did not reach a safe save boundary."
                           : std::move(prepare_error);
    }
    return false;
  }
  paused_for_save_state_ = true;
  return true;
}

bool CommandProcessor::PrepareForSaveState(
    std::chrono::steady_clock::time_point deadline,
    std::string* error_message) {
  if (error_message) {
    *error_message = "The active graphics backend does not support safe saves.";
  }
  return false;
}

void CommandProcessor::Resume() {
  if (!paused_) {
    return;
  }
  paused_ = false;
  save_state_pause_requested_.store(false, std::memory_order_release);

  worker_thread_->thread()->Resume();
  if (paused_for_save_state_) {
    paused_for_save_state_ = false;
    ResumeAfterSaveState();
  }
}

bool CommandProcessor::Save(ByteStream* stream) {
  assert_true(paused_);

  constexpr uint32_t kCommandProcessorSaveSignature = 0x32555047;  // GPU2
  stream->Write<uint32_t>(kCommandProcessorSaveSignature);

  stream->Write<uint32_t>(primary_buffer_ptr_.load(std::memory_order_relaxed));
  stream->Write<uint32_t>(primary_buffer_size_.load(std::memory_order_relaxed));
  stream->Write<uint32_t>(read_ptr_index_.load(std::memory_order_relaxed));
  stream->Write<uint32_t>(
      read_ptr_update_freq_.load(std::memory_order_relaxed));
  stream->Write<uint32_t>(
      read_ptr_writeback_ptr_.load(std::memory_order_relaxed));
  stream->Write<uint32_t>(write_ptr_index_.load());

  stream->Write(register_file_->values,
                sizeof(uint32_t) * RegisterFile::kRegisterCount);
  stream->Write(gamma_ramp_256_entry_table_,
                sizeof(gamma_ramp_256_entry_table_));
  stream->Write(gamma_ramp_pwl_rgb_, sizeof(gamma_ramp_pwl_rgb_));
  stream->Write<uint32_t>(gamma_ramp_rw_component_);
  stream->Write<uint32_t>(uint32_t(save_state_edram_snapshot_.size()));
  if (!save_state_edram_snapshot_.empty()) {
    stream->Write(save_state_edram_snapshot_.data(),
                  save_state_edram_snapshot_.size());
  }

  return !save_state_edram_snapshot_.empty();
}

bool CommandProcessor::Restore(ByteStream* stream) {
  assert_true(paused_);

  constexpr uint32_t kCommandProcessorSaveSignature = 0x32555047;  // GPU2
  if (stream->Read<uint32_t>() != kCommandProcessorSaveSignature) {
    return false;
  }

  primary_buffer_ptr_.store(stream->Read<uint32_t>(),
                            std::memory_order_relaxed);
  primary_buffer_size_.store(stream->Read<uint32_t>(),
                             std::memory_order_relaxed);
  read_ptr_index_.store(stream->Read<uint32_t>(), std::memory_order_relaxed);
  read_ptr_update_freq_.store(stream->Read<uint32_t>(),
                              std::memory_order_relaxed);
  read_ptr_writeback_ptr_.store(stream->Read<uint32_t>(),
                                std::memory_order_relaxed);
  write_ptr_index_.store(stream->Read<uint32_t>());

  stream->Read(register_file_->values,
               sizeof(uint32_t) * RegisterFile::kRegisterCount);
  stream->Read(gamma_ramp_256_entry_table_,
               sizeof(gamma_ramp_256_entry_table_));
  stream->Read(gamma_ramp_pwl_rgb_, sizeof(gamma_ramp_pwl_rgb_));
  gamma_ramp_rw_component_ = stream->Read<uint32_t>();
  const uint32_t edram_size = stream->Read<uint32_t>();
  if (edram_size != xenos::kEdramSizeBytes) {
    return false;
  }
  save_state_edram_snapshot_.resize(edram_size);
  stream->Read(save_state_edram_snapshot_.data(),
               save_state_edram_snapshot_.size());
  RestoreGammaRamp(gamma_ramp_256_entry_table_, gamma_ramp_pwl_rgb_[0],
                   gamma_ramp_rw_component_);
  return RestoreSaveStateEdramSnapshot(save_state_edram_snapshot_.data());
}

bool CommandProcessor::SetupContext() { return true; }

void CommandProcessor::ShutdownContext() {}

void CommandProcessor::InitializeRingBuffer(uint32_t ptr, uint32_t size_log2) {
  auto producer_admission =
      save_state_command_admission_.EnterPm4Producer();
  std::lock_guard<std::mutex> pending_lock(
      save_state_pm4_pending_mutex_);
  save_state_pm4_pending_admission_.Reset();
  read_ptr_index_.store(0, std::memory_order_relaxed);
  const uint32_t buffer_ptr = ptr;
  const uint32_t buffer_size = uint32_t(1) << (size_log2 + 3);
  primary_buffer_ptr_.store(buffer_ptr, std::memory_order_relaxed);
  primary_buffer_size_.store(buffer_size, std::memory_order_relaxed);

  std::memset(kernel_state_->memory()->TranslatePhysical(buffer_ptr), 0,
              buffer_size);
}

void CommandProcessor::EnableReadPointerWriteBack(uint32_t ptr,
                                                  uint32_t block_size_log2) {
  auto producer_admission =
      save_state_command_admission_.EnterPm4Producer();
  // CP_RB_RPTR_ADDR Ring Buffer Read Pointer Address 0x70C
  // ptr = RB_RPTR_ADDR, pointer to write back the address to.
  read_ptr_writeback_ptr_.store(ptr, std::memory_order_relaxed);
  // CP_RB_CNTL Ring Buffer Control 0x704
  // block_size = RB_BLKSZ, log2 of number of quadwords read between updates of
  //              the read pointer.
  read_ptr_update_freq_.store(uint32_t(1) << block_size_log2 >> 2,
                              std::memory_order_relaxed);
}

XE_NOINLINE XE_COLD void CommandProcessor::LogKickoffInitator(uint32_t value) {
  cpu::backend::GuestPseudoStackTrace st;

  if (logging::ShouldLog(LogLevel::Debug) &&
      kernel_state_->processor()->backend()->PopulatePseudoStacktrace(&st)) {
    logging::LoggerBatch<LogLevel::Debug> log_initiator{};

    log_initiator("Updating read ptr to {}, initiator stacktrace below\n",
                  value);

    for (uint32_t i = 0; i < st.count; ++i) {
      log_initiator("\t{:08X}\n", st.return_addrs[i]);
    }

    if (st.truncated_flag) {
      log_initiator("\t(Truncated stacktrace to {} entries)\n",
                    cpu::backend::MAX_GUEST_PSEUDO_STACKTRACE_ENTRIES);
    }
    log_initiator.submit('d');
  }
}

void CommandProcessor::UpdateWritePointer(uint32_t value) {
  auto producer_admission =
      save_state_command_admission_.EnterPm4Producer();
  XE_UNLIKELY_IF(cvars::log_ringbuffer_kickoff_initiator_bts) {
    LogKickoffInitator(value);
  }
  {
    std::lock_guard<std::mutex> lock(save_state_pm4_pending_mutex_);
    register_file_->values[0x01C5] = value;
    write_ptr_index_ = value;
    if (read_ptr_index_.load(std::memory_order_acquire) == value) {
      save_state_pm4_pending_admission_.Reset();
    } else if (!save_state_pm4_pending_admission_) {
      save_state_pm4_pending_admission_ = std::move(producer_admission);
    }
  }
  write_ptr_index_event_->SetBoostPriority();
}

void CommandProcessor::ReleaseSaveStatePm4AdmissionIfDrained(
    uint32_t read_ptr_index) {
  std::lock_guard<std::mutex> lock(save_state_pm4_pending_mutex_);
  if (write_ptr_index_.load(std::memory_order_acquire) == read_ptr_index) {
    save_state_pm4_pending_admission_.Reset();
  }
}

void CommandProcessor::LogRegisterSet(uint32_t register_index, uint32_t value) {
#if XE_ENABLE_GPU_REG_WRITE_LOGGING == 1
  if (cvars::log_guest_driven_gpu_register_written_values &&
      logging::ShouldLog(LogLevel::Debug)) {
    const RegisterInfo* reginfo = RegisterFile::GetRegisterInfo(register_index);

    if (!reginfo) {
      XELOGD("Unknown_Reg{:04X} <- {:08X}\n", register_index, value);
    } else {
      XELOGD("{} <- {:08X}\n", reginfo->name, value);
    }
  }
#endif
}

void CommandProcessor::LogRegisterSets(uint32_t base_register_index,
                                       const uint32_t* values,
                                       uint32_t n_values) {
#if XE_ENABLE_GPU_REG_WRITE_LOGGING == 1
  if (cvars::log_guest_driven_gpu_register_written_values &&
      logging::ShouldLog(LogLevel::Debug)) {
    auto target = logging::internal::GetThreadBuffer();

    auto target_ptr = target.first;

    size_t total_size = 0;

    size_t rem_size = target.second;

    for (uint32_t i = 0; i < n_values; ++i) {
      uint32_t register_index = base_register_index + i;

      uint32_t value = xe::load_and_swap<uint32_t>(&values[i]);

      const RegisterInfo* reginfo =
          RegisterFile::GetRegisterInfo(register_index);

      if (!reginfo) {
        auto tmpres = fmt::format_to_n(target_ptr, rem_size,
                                       "Unknown_Reg{:04X} <- {:08X}\n",
                                       register_index, value);
        target_ptr = tmpres.out;
        rem_size -= tmpres.size;
        total_size += tmpres.size;

      } else {
        auto tmpres = fmt::format_to_n(target_ptr, rem_size, "{} <- {:08X}\n",
                                       reginfo->name, value);
        rem_size -= tmpres.size;
        target_ptr = tmpres.out;
        total_size += tmpres.size;
      }
    }
    logging::internal::AppendLogLine(LogLevel::Debug, 'd', total_size);
  }
#endif
}

void CommandProcessor::HandleSpecialRegisterWrite(uint32_t index,
                                                  uint32_t value) {
  RegisterFile& regs = *register_file_;
  // Scratch register writeback.
  if (index >= XE_GPU_REG_SCRATCH_REG0 && index <= XE_GPU_REG_SCRATCH_REG7) {
    uint32_t scratch_reg = index - XE_GPU_REG_SCRATCH_REG0;
    if ((1 << scratch_reg) & regs.values[XE_GPU_REG_SCRATCH_UMSK]) {
      // Enabled - write to address.
      uint32_t scratch_addr = regs.values[XE_GPU_REG_SCRATCH_ADDR];
      uint32_t mem_addr = scratch_addr + (scratch_reg * 4);
      xe::store_and_swap<uint32_t>(memory_->TranslatePhysical(mem_addr), value);
    }
  } else {
    switch (index) {
      // If this is a COHER register, set the dirty flag.
      // This will block the command processor the next time it WAIT_MEM_REGs
      // and allow us to synchronize the memory.
      case XE_GPU_REG_COHER_STATUS_HOST: {
        regs.values[index] |= UINT32_C(0x80000000);
      } break;

      case XE_GPU_REG_DC_LUT_RW_INDEX: {
        // Reset the sequential read / write component index (see the M56
        // DC_LUT_SEQ_COLOR documentation).
        gamma_ramp_rw_component_ = 0;
      } break;

      case XE_GPU_REG_DC_LUT_SEQ_COLOR: {
        // Should be in the 256-entry table writing mode.
        assert_zero(regs[XE_GPU_REG_DC_LUT_RW_MODE] & 0b1);
        auto gamma_ramp_rw_index = regs.Get<reg::DC_LUT_RW_INDEX>();
        // DC_LUT_SEQ_COLOR is in the red, green, blue order, but the write
        // enable mask is blue, green, red.
        bool write_gamma_ramp_component =
            (regs[XE_GPU_REG_DC_LUT_WRITE_EN_MASK] &
             (UINT32_C(1) << (2 - gamma_ramp_rw_component_))) != 0;
        if (write_gamma_ramp_component) {
          reg::DC_LUT_30_COLOR& gamma_ramp_entry =
              gamma_ramp_256_entry_table_[gamma_ramp_rw_index.rw_index];
          // Bits 0:5 are hardwired to zero.
          uint32_t gamma_ramp_seq_color =
              regs.Get<reg::DC_LUT_SEQ_COLOR>().seq_color >> 6;
          switch (gamma_ramp_rw_component_) {
            case 0:
              gamma_ramp_entry.color_10_red = gamma_ramp_seq_color;
              break;
            case 1:
              gamma_ramp_entry.color_10_green = gamma_ramp_seq_color;
              break;
            case 2:
              gamma_ramp_entry.color_10_blue = gamma_ramp_seq_color;
              break;
          }
        }
        if (++gamma_ramp_rw_component_ >= 3) {
          gamma_ramp_rw_component_ = 0;
          reg::DC_LUT_RW_INDEX new_gamma_ramp_rw_index = gamma_ramp_rw_index;
          ++new_gamma_ramp_rw_index.rw_index;
          WriteRegister(
              XE_GPU_REG_DC_LUT_RW_INDEX,
              xe::memory::Reinterpret<uint32_t>(new_gamma_ramp_rw_index));
        }
        if (write_gamma_ramp_component) {
          OnGammaRamp256EntryTableValueWritten();
        }
      } break;

      case XE_GPU_REG_DC_LUT_PWL_DATA: {
        // Should be in the PWL writing mode.
        assert_not_zero(regs[XE_GPU_REG_DC_LUT_RW_MODE] & 0b1);
        auto gamma_ramp_rw_index = regs.Get<reg::DC_LUT_RW_INDEX>();
        // Bit 7 of the index is ignored for PWL.
        uint32_t gamma_ramp_rw_index_pwl = gamma_ramp_rw_index.rw_index & 0x7F;
        // DC_LUT_PWL_DATA is likely in the red, green, blue order because
        // DC_LUT_SEQ_COLOR is, but the write enable mask is blue, green, red.
        bool write_gamma_ramp_component =
            (regs[XE_GPU_REG_DC_LUT_WRITE_EN_MASK] &
             (UINT32_C(1) << (2 - gamma_ramp_rw_component_))) != 0;
        if (write_gamma_ramp_component) {
          reg::DC_LUT_PWL_DATA& gamma_ramp_entry =
              gamma_ramp_pwl_rgb_[gamma_ramp_rw_index_pwl]
                                 [gamma_ramp_rw_component_];
          auto gamma_ramp_value = regs.Get<reg::DC_LUT_PWL_DATA>();
          // Bits 0:5 are hardwired to zero.
          gamma_ramp_entry.base = gamma_ramp_value.base & ~UINT32_C(0x3F);
          gamma_ramp_entry.delta = gamma_ramp_value.delta & ~UINT32_C(0x3F);
        }
        if (++gamma_ramp_rw_component_ >= 3) {
          gamma_ramp_rw_component_ = 0;
          reg::DC_LUT_RW_INDEX new_gamma_ramp_rw_index = gamma_ramp_rw_index;
          // TODO(Triang3l): Should this increase beyond 7 bits for PWL?
          // Direct3D 9 explicitly sets rw_index to 0x80 after writing the last
          // PWL entry. However, the DC_LUT_RW_INDEX documentation says that for
          // PWL, the bit 7 is ignored.
          new_gamma_ramp_rw_index.rw_index =
              (gamma_ramp_rw_index.rw_index & ~UINT32_C(0x7F)) |
              ((gamma_ramp_rw_index_pwl + 1) & 0x7F);
          WriteRegister(
              XE_GPU_REG_DC_LUT_RW_INDEX,
              xe::memory::Reinterpret<uint32_t>(new_gamma_ramp_rw_index));
        }
        if (write_gamma_ramp_component) {
          OnGammaRampPWLValueWritten();
        }
      } break;

      case XE_GPU_REG_DC_LUT_30_COLOR: {
        // Should be in the 256-entry table writing mode.
        assert_zero(regs[XE_GPU_REG_DC_LUT_RW_MODE] & 0b1);
        auto gamma_ramp_rw_index = regs.Get<reg::DC_LUT_RW_INDEX>();
        uint32_t gamma_ramp_write_enable_mask =
            regs[XE_GPU_REG_DC_LUT_WRITE_EN_MASK] & 0b111;
        if (gamma_ramp_write_enable_mask) {
          reg::DC_LUT_30_COLOR& gamma_ramp_entry =
              gamma_ramp_256_entry_table_[gamma_ramp_rw_index.rw_index];
          auto gamma_ramp_value = regs.Get<reg::DC_LUT_30_COLOR>();
          if (gamma_ramp_write_enable_mask & 0b001) {
            gamma_ramp_entry.color_10_blue = gamma_ramp_value.color_10_blue;
          }
          if (gamma_ramp_write_enable_mask & 0b010) {
            gamma_ramp_entry.color_10_green = gamma_ramp_value.color_10_green;
          }
          if (gamma_ramp_write_enable_mask & 0b100) {
            gamma_ramp_entry.color_10_red = gamma_ramp_value.color_10_red;
          }
        }
        // TODO(Triang3l): Should this reset the component write index? If this
        // increase is assumed to behave like a full DC_LUT_RW_INDEX write, it
        // probably should. Currently this also calls WriteRegister for
        // DC_LUT_RW_INDEX, which resets gamma_ramp_rw_component_ as well.
        gamma_ramp_rw_component_ = 0;
        reg::DC_LUT_RW_INDEX new_gamma_ramp_rw_index = gamma_ramp_rw_index;
        ++new_gamma_ramp_rw_index.rw_index;
        WriteRegister(
            XE_GPU_REG_DC_LUT_RW_INDEX,
            xe::memory::Reinterpret<uint32_t>(new_gamma_ramp_rw_index));
        if (gamma_ramp_write_enable_mask) {
          OnGammaRamp256EntryTableValueWritten();
        }
      } break;
    }
  }
}
void CommandProcessor::WriteRegister(uint32_t index, uint32_t value) {
  // chrispy: rearrange check order, place set after checks

  if (XE_LIKELY(index < RegisterFile::kRegisterCount)) {
    register_file_->values[index] = value;

    // quick pre-test
    // todo: figure out just how unlikely this is. if very (it ought to be,
    // theres a ton of registers other than these) make this predicate
    // branchless and mark with unlikely, then make HandleSpecialRegisterWrite
    // noinline yep, its very unlikely. these ORS here are meant to be bitwise
    // ors, so that we do not do branching evaluation of the conditions (we will
    // almost always take all of the branches)

    unsigned expr = (index - XE_GPU_REG_SCRATCH_REG0 < 8) |
                    (index == XE_GPU_REG_COHER_STATUS_HOST) |
                    ((index - XE_GPU_REG_DC_LUT_RW_INDEX) <=
                     (XE_GPU_REG_DC_LUT_30_COLOR - XE_GPU_REG_DC_LUT_RW_INDEX));
    // chrispy: reordered for msvc branch probability (assumes if is taken and
    // else is not)
    if (XE_LIKELY(expr == 0)) {
      XE_MSVC_REORDER_BARRIER();

    } else {
      HandleSpecialRegisterWrite(index, value);
    }
  } else {
    XELOGW("CommandProcessor::WriteRegister index out of bounds: {}", index);
    return;
  }
}
void CommandProcessor::WriteRegistersFromMem(uint32_t start_index,
                                             uint32_t* base,
                                             uint32_t num_registers) {
  for (uint32_t i = 0; i < num_registers; ++i) {
    uint32_t data = xe::load_and_swap<uint32_t>(base + i);
    this->WriteRegister(start_index + i, data);
  }
}

void CommandProcessor::WriteRegisterRangeFromRing(xe::RingBuffer* ring,
                                                  uint32_t base,
                                                  uint32_t num_registers) {
  for (uint32_t i = 0; i < num_registers; ++i) {
    uint32_t data = ring->ReadAndSwap<uint32_t>();
    WriteRegister(base + i, data);
  }
}

void CommandProcessor::WriteALURangeFromRing(xe::RingBuffer* ring,
                                             uint32_t base,
                                             uint32_t num_times) {
  WriteRegisterRangeFromRing(ring, base + 0x4000, num_times);
}

void CommandProcessor::WriteFetchRangeFromRing(xe::RingBuffer* ring,
                                               uint32_t base,
                                               uint32_t num_times) {
  WriteRegisterRangeFromRing(ring, base + 0x4800, num_times);
}

void CommandProcessor::WriteBoolRangeFromRing(xe::RingBuffer* ring,
                                              uint32_t base,
                                              uint32_t num_times) {
  WriteRegisterRangeFromRing(ring, base + 0x4900, num_times);
}

void CommandProcessor::WriteLoopRangeFromRing(xe::RingBuffer* ring,
                                              uint32_t base,
                                              uint32_t num_times) {
  WriteRegisterRangeFromRing(ring, base + 0x4908, num_times);
}

void CommandProcessor::WriteREGISTERSRangeFromRing(xe::RingBuffer* ring,
                                                   uint32_t base,
                                                   uint32_t num_times) {
  WriteRegisterRangeFromRing(ring, base + 0x2000, num_times);
}

void CommandProcessor::WriteALURangeFromMem(uint32_t start_index,
                                            uint32_t* base,
                                            uint32_t num_registers) {
  WriteRegistersFromMem(start_index + 0x4000, base, num_registers);
}

void CommandProcessor::WriteFetchRangeFromMem(uint32_t start_index,
                                              uint32_t* base,
                                              uint32_t num_registers) {
  WriteRegistersFromMem(start_index + 0x4800, base, num_registers);
}

void CommandProcessor::WriteBoolRangeFromMem(uint32_t start_index,
                                             uint32_t* base,
                                             uint32_t num_registers) {
  WriteRegistersFromMem(start_index + 0x4900, base, num_registers);
}

void CommandProcessor::WriteLoopRangeFromMem(uint32_t start_index,
                                             uint32_t* base,
                                             uint32_t num_registers) {
  WriteRegistersFromMem(start_index + 0x4908, base, num_registers);
}

void CommandProcessor::WriteREGISTERSRangeFromMem(uint32_t start_index,
                                                  uint32_t* base,
                                                  uint32_t num_registers) {
  WriteRegistersFromMem(start_index + 0x2000, base, num_registers);
}
XE_NOINLINE
void CommandProcessor::WriteOneRegisterFromRing(uint32_t base,
                                                uint32_t num_times) {
  for (uint32_t m = 0; m < num_times; m++) {
    uint32_t reg_data = reader_.ReadAndSwap<uint32_t>();
    uint32_t target_index = base;
    WriteRegister(target_index, reg_data);
  }
}
void CommandProcessor::MakeCoherent() {
  SCOPE_profile_cpu_f("gpu");

  // Status host often has 0x01000000 or 0x03000000.
  // This is likely toggling VC (vertex cache) or TC (texture cache).
  // Or, it also has a direction in here maybe - there is probably
  // some way to check for dest coherency (what all the COHER_DEST_BASE_*
  // registers are for).
  // Best docs I've found on this are here:
  // https://web.archive.org/web/20160711162346/https://amd-dev.wpengine.netdna-cdn.com/wordpress/media/2013/10/R6xx_R7xx_3D.pdf
  // https://cgit.freedesktop.org/xorg/driver/xf86-video-radeonhd/tree/src/r6xx_accel.c?id=3f8b6eccd9dba116cc4801e7f80ce21a879c67d2#n454

  volatile uint32_t* regs_volatile = register_file_->values;
  auto status_host = xe::memory::Reinterpret<reg::COHER_STATUS_HOST>(
      uint32_t(regs_volatile[XE_GPU_REG_COHER_STATUS_HOST]));
  uint32_t base_host = regs_volatile[XE_GPU_REG_COHER_BASE_HOST];
  uint32_t size_host = regs_volatile[XE_GPU_REG_COHER_SIZE_HOST];

  if (!status_host.status) {
    return;
  }

  const char* action = "N/A";
  if (status_host.vc_action_ena && status_host.tc_action_ena) {
    action = "VC | TC";
  } else if (status_host.tc_action_ena) {
    action = "TC";
  } else if (status_host.vc_action_ena) {
    action = "VC";
  }

  // TODO(benvanik): notify resource cache of base->size and type.
  XELOGGPU("Make {:08X} -> {:08X} ({}b) coherent, action = {}", base_host,
           base_host + size_host, size_host, action);

  // Mark coherent.
  regs_volatile[XE_GPU_REG_COHER_STATUS_HOST] = 0;
}

void CommandProcessor::PrepareForWait() { trace_writer_.Flush(); }

void CommandProcessor::ReturnFromWait() {}

void CommandProcessor::InitializeTrace() {
  // Write the initial register values, to be loaded directly into the
  // RegisterFile since all registers, including those that may have side
  // effects on setting, will be saved.
  trace_writer_.WriteRegisters(
      0, reinterpret_cast<const uint32_t*>(register_file_->values),
      RegisterFile::kRegisterCount, false);

  trace_writer_.WriteGammaRamp(gamma_ramp_256_entry_table(),
                               gamma_ramp_pwl_rgb(), gamma_ramp_rw_component_);
}
#define COMMAND_PROCESSOR CommandProcessor
#include "pm4_command_processor_implement.h"
}  // namespace gpu
}  // namespace xe
