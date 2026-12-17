/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/gpu/vulkan/vulkan_command_processor.h"

#include "xenia/base/filesystem.h"

#if XE_PLATFORM_ANDROID
#include "xenia/gpu/vulkan/android_halo_experiment.h"
#include "xenia/gpu/vulkan/android_memory_pressure.h"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if XE_PLATFORM_ANDROID
#include <unistd.h>
#endif

#include "xenia/apu/audio_system.h"
#include "xenia/base/assert.h"
#include "xenia/base/byte_order.h"
#include "xenia/base/clock.h"
#include "xenia/base/logging.h"
#include "xenia/base/math.h"
#include "xenia/base/profiling.h"
#include "xenia/base/string_util.h"
#include "xenia/emulator.h"
#include "xenia/gpu/draw_util.h"
#include "xenia/gpu/gpu_flags.h"
#include "xenia/gpu/packet_disassembler.h"
#include "xenia/gpu/registers.h"
#include "xenia/gpu/shader.h"
#include "xenia/gpu/spirv_shader_translator.h"
#include "xenia/gpu/vulkan/float_constants.h"
#include "xenia/gpu/vulkan/vulkan_pipeline_cache.h"
#include "xenia/gpu/vulkan/vulkan_render_target_cache.h"
#include "xenia/gpu/vulkan/vulkan_shader.h"
#include "xenia/gpu/vulkan/vulkan_shared_memory.h"
#include "xenia/gpu/xenos.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/user_module.h"
#include "xenia/ui/vulkan/vulkan_presenter.h"
#include "xenia/ui/vulkan/vulkan_util.h"

DECLARE_bool(clear_memory_page_state);
DECLARE_bool(gpu_debug_markers);
DECLARE_bool(halo_android_diagnostics);
DECLARE_bool(halo_android_diag_log_texture_bindings);
DECLARE_uint32(halo_android_gpu_summary_ms);
DECLARE_bool(occlusion_query_enable);
DECLARE_bool(readback_memexport_fast);
DECLARE_bool(submit_on_primary_buffer_end);
DECLARE_bool(vulkan_gpu_timing);
DECLARE_int32(vulkan_coarse_shading);
DECLARE_int32(vulkan_debug_force_load_dont_care);
DECLARE_uint32(vulkan_debug_framebuffer_max_height);
DECLARE_bool(vulkan_render_pass_load_elision);
DECLARE_bool(vulkan_transfer_skip_overwritten_by_clear_draw);
DECLARE_bool(vulkan_transfer_skip_overwritten_depth_clear_color_src);
DECLARE_bool(vulkan_clear_draw_load_elision);
DECLARE_bool(vulkan_fast_clear_msaa_depth_alias);
DECLARE_uint32(vulkan_memory_limit_mb);
DECLARE_uint32(vulkan_texture_memory_limit_mb);
DECLARE_uint32(vulkan_memexport_compute_group_size);

DEFINE_bool(
    vulkan_memexport_compute, false,
    "Dispatch pure rasterizer-discard memory export vertex shaders via Vulkan "
    "compute (vkCmdDispatch) instead of a 1x1 graphics render pass.",
    "Vulkan");

DEFINE_bool(
    vulkan_dynamic_rendering, true,
    "Use VK_KHR_dynamic_rendering instead of traditional render passes. "
    "May improve or worsen performance depending on driver. Requires Vulkan "
    "1.3 or VK_KHR_dynamic_rendering extension support.",
    "Vulkan");
DEFINE_bool(halo_android_gpu_frame_dumps, false,
            "Dump selected Android guest output frames for Halo diagnostics.",
            "Android");
DEFINE_bool(halo_android_diag_dump_resolve_images, false,
            "Dump selected Android Halo resolve readback buffers as PPM "
            "images for frontbuffer address investigation.",
            "Android");
DEFINE_bool(halo_android_diag_log_draws, false,
            "Log Android guest draws and render-target bindings.", "Android");
DEFINE_bool(halo_android_diag_skip_draws_to_base_1350, false,
            "Skip Android guest draws that target color RT base tile 1350.",
            "Android");
DEFINE_uint32(
    vulkan_kgsl_memory_limit_mb, 0,
    "Maximum process GPU allocation bytes reported by Qualcomm KGSL, in MiB. "
    "0 disables KGSL-level reclamation or is used when KGSL debug data is "
    "unavailable.",
    "Android");
DEFINE_bool(
    vulkan_kgsl_reclaim_clears_render_targets, false,
    "When KGSL (driver) memory is over vulkan_kgsl_memory_limit_mb, also "
    "clear the texture and render target caches, not only trim pipelines. "
    "Off by default: KGSL pressure comes from per-pipeline driver memory "
    "(scratch), textures and render targets are small, and dropping render "
    "targets mid-frame loses EDRAM contents - full-screen corruption.",
    "Android");
DEFINE_bool(trace_dump_color0_host, false,
            "With trace_dump_edram_draws: also dump the raw host image of "
            "color render target 0 after each dumped draw.",
            "GPU");
DEFINE_int32(trace_dump_texture_slot, -1,
             "With trace_dump_edram_draws: also dump the host texture bound "
             "to this fetch constant slot after each dumped draw.",
             "GPU");
DEFINE_bool(readback_resolve_deferred, true,
            "Copy fast/some-mode resolve readback into guest memory only when "
            "the guest first accesses those pages (via page protection), "
            "instead of every resolve.",
            "GPU");
#if XE_PLATFORM_ANDROID
#define XE_READBACK_RESOLVE_DEFER_MIN_KB_DEFAULT 16
#else
#define XE_READBACK_RESOLVE_DEFER_MIN_KB_DEFAULT 256
#endif
DEFINE_uint32(readback_resolve_defer_min_kb,
              XE_READBACK_RESOLVE_DEFER_MIN_KB_DEFAULT,
              "With readback_resolve_deferred, only defer resolves larger than "
              "this (KB); smaller ones (such as tiny exposure luminance "
              "resolves) are copied eagerly. Defaults to 16 KB on Android so "
              "medium GPU-only resolves can enter adaptive dormant skipping "
              "under readback_resolve_max_kb.",
              "GPU");
#undef XE_READBACK_RESOLVE_DEFER_MIN_KB_DEFAULT
DEFINE_bool(readback_resolve_adaptive_gpu_copy, true,
            "With readback_resolve_deferred in fast/some mode, skip the "
            "GPU->staging copy and transfer barrier for large resolves that "
            "the guest CPU has not accessed for "
            "readback_resolve_adaptive_idle_frames consecutive resolves. "
            "Page-fault traps remain armed so any later CPU access wakes "
            "readback back up automatically.",
            "GPU");
DEFINE_uint32(readback_resolve_adaptive_idle_frames, 4,
              "Consecutive unaccessed deferred resolves before skipping "
              "GPU->staging readback copies for that resolve key.",
              "GPU");
DEFINE_uint32(readback_resolve_max_kb, 0,
            "Only copy resolves up to this size (KB) back to guest memory for "
            "the CPU (0 = all). Games read back small results such as exposure "
            "luminance, not whole render targets.",
            "GPU");
DEFINE_bool(vulkan_debug_tiny_scissor, false,
            "Diagnostic: clamp guest draw scissors to 1x1 pixel to measure "
            "vertex cost without rasterization.",
            "Vulkan");
DEFINE_double(vulkan_debug_scissor_fraction, 1.0,
              "Diagnostic: keep only the top-left fraction (per axis) of each "
              "guest draw's scissor/viewport area to estimate sub-native fill "
              "savings. 1.0 = off. Transfers, clears and resolves are "
              "unaffected.",
              "Vulkan");
DEFINE_bool(vulkan_log_render_pass_breaks, false,
            "Diagnostic: record the call stack of every render pass end and "
            "log the most frequent ones (module offsets) with each summary.",
            "Vulkan");
DEFINE_bool(vulkan_debug_sync_after_request_textures, false,
            "Diagnostic: submit and wait for the GPU after texture requests "
            "on every draw.",
            "GPU");
DEFINE_bool(vulkan_debug_reupload_constants, false,
            "Diagnostic: rewrite every constant buffer for every draw.",
            "GPU");
#if XE_PLATFORM_ANDROID
#define XE_GPU_VULKAN_REUSE_TEXTURE_DESCRIPTOR_SETS_DEFAULT true
#else
#define XE_GPU_VULKAN_REUSE_TEXTURE_DESCRIPTOR_SETS_DEFAULT false
#endif
DEFINE_bool(vulkan_reuse_texture_descriptor_sets,
            XE_GPU_VULKAN_REUSE_TEXTURE_DESCRIPTOR_SETS_DEFAULT,
            "Reuse matching texture descriptor sets within a submission and "
            "frame. Enabled by default on Android.",
            "GPU");
#undef XE_GPU_VULKAN_REUSE_TEXTURE_DESCRIPTOR_SETS_DEFAULT
#if XE_PLATFORM_ANDROID
#define XE_GPU_VULKAN_DYNAMIC_CONSTANT_BUFFERS_DEFAULT true
#else
#define XE_GPU_VULKAN_DYNAMIC_CONSTANT_BUFFERS_DEFAULT false
#endif
DEFINE_bool(vulkan_dynamic_constant_buffers,
            XE_GPU_VULKAN_DYNAMIC_CONSTANT_BUFFERS_DEFAULT,
            "Bind the guest draw constant buffers as dynamic uniform buffers, "
            "caching one descriptor set per combination of upload buffer "
            "pages and passing the per-draw offsets when binding, instead of "
            "allocating and writing a new descriptor set for almost every "
            "draw. Enabled by default on Android. Read at startup; changing "
            "it changes the pipeline layouts, so all pipelines are recreated.",
            "GPU");
#undef XE_GPU_VULKAN_DYNAMIC_CONSTANT_BUFFERS_DEFAULT
DEFINE_bool(vulkan_debug_clear_textures_after_resolve, false,
            "Diagnostic: after every resolve, wait for the GPU and clear the "
            "whole texture cache (rules out stale textures over resolved "
            "memory). Very slow.",
            "GPU");
#if XE_PLATFORM_ANDROID
#define XE_GPU_VULKAN_MEMEXPORT_SKIP_POINT_EXPANSION_DEFAULT true
#else
#define XE_GPU_VULKAN_MEMEXPORT_SKIP_POINT_EXPANSION_DEFAULT false
#endif
DEFINE_bool(
    vulkan_memexport_skip_point_expansion,
    XE_GPU_VULKAN_MEMEXPORT_SKIP_POINT_EXPANSION_DEFAULT,
    "For pure rasterizer-discard auto-indexed kPointList memory export draws, "
    "skip kPointListAsTriangleStrip 4x vertex expansion and execute unexpanded "
    "VK_PRIMITIVE_TOPOLOGY_POINT_LIST directly in the graphics 1x1 pass. "
    "Enabled by default on Android.",
    "Vulkan");
#undef XE_GPU_VULKAN_MEMEXPORT_SKIP_POINT_EXPANSION_DEFAULT
DEFINE_bool(
    odin_sim_pacing, false,
    "Pace host swaps in real time to the calibrated AYN Odin2 Portal "
    "(Adreno 740 @ 680 MHz) frame time predicted from per-frame GPU pass, "
    "draw, transfer, dispatch, copy, and hoisted-upload work.",
    "GPU");
DEFINE_double(
    odin_sim_clock_mhz, 680.0,
    "Target Odin2 Portal Adreno 740 GPU clock in MHz used by "
    "odin_sim_pacing (default 680 MHz peak sustained).",
    "GPU");
DEFINE_string(
    frame_telemetry_path, "",
    "Optional CSV path to write per-swap smoothness, frame-pacing jitter, "
    "GPU workload, coarse shading, pipeline completeness, and Odin2 "
    "predicted frame time telemetry.",
    "GPU");

namespace {
std::mutex g_odin_sim_stats_mutex;
xe::gpu::vulkan::VulkanCommandProcessor::OdinSimLiveStats g_odin_sim_stats;

double ComputeOdinPredictedGpuMs(double guest_passes, double guest_draws,
                                 double transfer_passes, double other_passes,
                                 double dispatches, double copies,
                                 double hoisted_uploads, double render_passes,
                                 double total_draws, bool has_cat_timing,
                                 double clock_mhz) {
  double ms_at_680 = 0.0;
  if (has_cat_timing) {
    // Calibrated cat_physics weights matching tools/android/odin_perf_model.py.
    ms_at_680 = guest_passes * 0.0766 + guest_draws * 0.00828 +
                transfer_passes * 0.1102 + other_passes * 0.0409 +
                dispatches * 0.0459 + copies * 0.0241 +
                hoisted_uploads * 0.0058;
  } else {
    // Fallback gpuwork_fallback weights when vulkan_gpu_timing is off.
    ms_at_680 = render_passes * 0.05805 + total_draws * 0.00954 +
                dispatches * 0.0459 + copies * 0.0241 +
                hoisted_uploads * 0.0058;
  }
  double clamped_mhz = clock_mhz > 100.0 ? clock_mhz : 680.0;
  return ms_at_680 * (680.0 / clamped_mhz);
}

void UpdateOdinSimLiveStatsAndPacing(bool guest_output_refreshed) {
  static uint64_t sim_swap_total = 0;
  static uint64_t sim_refreshed_total = 0;
  static xe::gpu::vulkan::DeferredCommandBuffer::WorkStats pace_last_work;
  static xe::gpu::vulkan::DeferredCommandBuffer::CategoryTiming pace_last_cat
      [size_t(xe::gpu::vulkan::DeferredCommandBuffer::TimedPassCategory::kCount)];
  static uint64_t pace_pending_swaps = 0;
  static bool pace_initialized = false;
  static double pace_ewma_ms = 0.0;
  static double pace_ewma_fps = 0.0;
  static double last_gp = 0.0;
  static double last_tp = 0.0;
  static double last_gdraws = 0.0;
  static double last_disp = 0.0;
  static double last_copy = 0.0;
  static bool last_has_cat = false;
  static std::chrono::steady_clock::time_point pace_last_swap_tp;
  static bool pace_has_prev_tp = false;

  ++sim_swap_total;
  if (guest_output_refreshed) {
    ++sim_refreshed_total;
  }

  using DCB = xe::gpu::vulkan::DeferredCommandBuffer;
  const DCB::WorkStats& work_now = DCB::work_stats();
  const DCB::CategoryTiming* cat_now = DCB::category_timing();
  constexpr size_t kCatCount = size_t(DCB::TimedPassCategory::kCount);

  if (!pace_initialized) {
    pace_last_work = work_now;
    std::copy(cat_now, cat_now + kCatCount, pace_last_cat);
    pace_last_swap_tp = std::chrono::steady_clock::now();
    pace_has_prev_tp = true;
    pace_initialized = true;
    return;
  }

  ++pace_pending_swaps;
  const auto& g_now = cat_now[size_t(DCB::TimedPassCategory::kGuest)];
  const auto& g_prev = pace_last_cat[size_t(DCB::TimedPassCategory::kGuest)];
  const auto& t_now = cat_now[size_t(DCB::TimedPassCategory::kTransfer)];
  const auto& t_prev = pace_last_cat[size_t(DCB::TimedPassCategory::kTransfer)];
  const auto& o_now = cat_now[size_t(DCB::TimedPassCategory::kOther)];
  const auto& o_prev = pace_last_cat[size_t(DCB::TimedPassCategory::kOther)];

  double d_gp_raw = double(g_now.passes - g_prev.passes);
  double d_tp_raw = double(t_now.passes - t_prev.passes);
  double d_op_raw = double(o_now.passes - o_prev.passes);
  bool has_cat = (d_gp_raw + d_tp_raw + d_op_raw) > 0.0;

  if (has_cat || pace_pending_swaps >= 4) {
    double inv_n = 1.0 / double(pace_pending_swaps);
    double d_rp = double(work_now.render_passes - pace_last_work.render_passes) * inv_n;
    double d_draws = double(work_now.draws - pace_last_work.draws) * inv_n;
    double d_disp = double(work_now.dispatches - pace_last_work.dispatches) * inv_n;
    double d_copy = double(work_now.copies - pace_last_work.copies) * inv_n;
    double d_hoist =
        double(work_now.hoisted_uploads - pace_last_work.hoisted_uploads) * inv_n;
    double d_gp = d_gp_raw * inv_n;
    double d_tp = d_tp_raw * inv_n;
    double d_op = d_op_raw * inv_n;
    double d_tdraws = double(t_now.transfer_draws - t_prev.transfer_draws) * inv_n;
    double d_gdraws = std::max(0.0, d_draws - d_tdraws);

    double frame_pred_ms = ComputeOdinPredictedGpuMs(
        d_gp, d_gdraws, d_tp, d_op, d_disp, d_copy, d_hoist, d_rp, d_draws,
        has_cat, cvars::odin_sim_clock_mhz);
    if (frame_pred_ms > 0.1) {
      pace_ewma_ms = pace_ewma_ms > 0.0
                         ? (pace_ewma_ms * 0.85 + frame_pred_ms * 0.15)
                         : frame_pred_ms;
    }
    last_gp = d_gp;
    last_tp = d_tp;
    last_gdraws = has_cat ? d_gdraws : d_draws;
    last_disp = d_disp;
    last_copy = d_copy;
    last_has_cat = has_cat;
    pace_last_work = work_now;
    std::copy(cat_now, cat_now + kCatCount, pace_last_cat);
    pace_pending_swaps = 0;
  }

  auto now_tp = std::chrono::steady_clock::now();
  if (cvars::odin_sim_pacing && pace_has_prev_tp && pace_ewma_ms > 1.0) {
    auto target_tp =
        pace_last_swap_tp +
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double, std::milli>(pace_ewma_ms));
    if (target_tp > now_tp) {
      auto coarse_until = target_tp - std::chrono::milliseconds(2);
      if (coarse_until > now_tp) {
        std::this_thread::sleep_until(coarse_until);
      }
      while (std::chrono::steady_clock::now() < target_tp) {
        std::this_thread::yield();
      }
      now_tp = std::chrono::steady_clock::now();
    }
  }
  if (pace_has_prev_tp) {
    double swap_dt_ms =
        std::chrono::duration<double, std::milli>(now_tp - pace_last_swap_tp)
            .count();
    if (swap_dt_ms > 0.5 && swap_dt_ms < 2000.0) {
      double inst_fps = 1000.0 / swap_dt_ms;
      pace_ewma_fps = pace_ewma_fps > 0.0
                          ? (pace_ewma_fps * 0.85 + inst_fps * 0.15)
                          : inst_fps;
    }
  }
  pace_last_swap_tp = now_tp;
  pace_has_prev_tp = true;
  {
    std::lock_guard<std::mutex> lock(g_odin_sim_stats_mutex);
    g_odin_sim_stats.live_swap_fps = pace_ewma_fps;
    g_odin_sim_stats.live_refresh_fps = pace_ewma_fps;
    g_odin_sim_stats.predicted_odin_gpu_ms = pace_ewma_ms;
    g_odin_sim_stats.predicted_odin_fps =
        pace_ewma_ms > 0.1 ? std::min(30.0, 1000.0 / pace_ewma_ms) : 0.0;
    g_odin_sim_stats.guest_passes = last_gp;
    g_odin_sim_stats.transfer_passes = last_tp;
    g_odin_sim_stats.guest_draws = last_gdraws;
    g_odin_sim_stats.dispatches = last_disp;
    g_odin_sim_stats.copies = last_copy;
    g_odin_sim_stats.total_swaps = sim_swap_total;
    g_odin_sim_stats.total_refreshed = sim_refreshed_total;
    g_odin_sim_stats.using_cat_physics = last_has_cat;
  }
}

struct FrameTelemetryState {
  std::mutex mutex;
  std::ofstream file;
  std::string opened_path;
  bool header_written = false;
  bool prev_initialized = false;
  uint64_t swap_idx = 0;
  uint64_t prev_swap_us = 0;
  double prev_frametime_ms = 0.0;
  uint32_t cached_gpu_mhz = 0;
  xe::gpu::vulkan::DeferredCommandBuffer::WorkStats prev_work{};
  xe::gpu::vulkan::DeferredCommandBuffer::CategoryTiming prev_cat
      [size_t(xe::gpu::vulkan::DeferredCommandBuffer::TimedPassCategory::kCount)];
};

FrameTelemetryState& GetFrameTelemetryState() {
  static FrameTelemetryState state;
  return state;
}

void CloseFrameTelemetryWriter() {
  auto& st = GetFrameTelemetryState();
  std::lock_guard<std::mutex> lock(st.mutex);
  if (st.file.is_open()) {
    st.file.flush();
    st.file.close();
  }
  st.opened_path.clear();
  st.header_written = false;
}

void RecordPerSwapFrameTelemetry(
    uint64_t now_us, uint64_t uptime_ms, double swap_cpu_ms,
    bool guest_output_refreshed, int64_t replay_frame,
    uint32_t null_pipelines, uint32_t compiling_pipelines, uint64_t kgsl_mb,
    uint32_t gpu_mhz, double odin_ewma_ms) {
  const std::string& path_str = cvars::frame_telemetry_path;
  if (path_str.empty()) {
    return;
  }
  auto& st = GetFrameTelemetryState();
  std::lock_guard<std::mutex> lock(st.mutex);
  if (!st.file.is_open() || st.opened_path != path_str) {
    if (st.file.is_open()) {
      st.file.flush();
      st.file.close();
    }
    std::filesystem::path out_path = xe::to_path(path_str);
    std::error_code ec;
    if (out_path.has_parent_path()) {
      std::filesystem::create_directories(out_path.parent_path(), ec);
    }
    st.file.open(out_path, std::ios::out | std::ios::trunc);
    if (!st.file.is_open()) {
      XELOGW("FrameTelemetry: Failed to open '{}'", path_str);
      return;
    }
    st.opened_path = path_str;
    st.file << "swap_idx,replay_frame,uptime_ms,frametime_ms,jitter_ms,"
               "swap_cpu_ms,refreshed,render_passes,draws,coarse_draws,"
               "coarse_eligible,dispatches,copies,memexport_draws,"
               "uploaded_kib,readback_waits,null_pipelines,"
               "compiling_pipelines,kgsl_mb,gpu_mhz,odin_pred_ms,"
               "odin_ewma_ms\n";
    st.header_written = true;
    st.prev_initialized = false;
    st.swap_idx = 0;
    st.prev_swap_us = 0;
    st.prev_frametime_ms = 0.0;
    XELOGI("FrameTelemetry: Writing per-swap CSV to '{}'", path_str);
  }

  using DCB = xe::gpu::vulkan::DeferredCommandBuffer;
  const DCB::WorkStats& work_now = DCB::work_stats();
  const DCB::CategoryTiming* cat_now = DCB::category_timing();
  constexpr size_t kCatCount = size_t(DCB::TimedPassCategory::kCount);

  ++st.swap_idx;
  double frametime_ms = 0.0;
  double jitter_ms = 0.0;
  if (st.prev_swap_us && now_us > st.prev_swap_us) {
    frametime_ms = double(now_us - st.prev_swap_us) / 1000.0;
    if (st.prev_frametime_ms > 0.0) {
      jitter_ms = std::fabs(frametime_ms - st.prev_frametime_ms);
    }
    st.prev_frametime_ms = frametime_ms;
  }
  st.prev_swap_us = now_us;

  uint64_t d_rp = 0, d_draws = 0, d_coarse = 0, d_coarse_elig = 0;
  uint64_t d_disp = 0, d_copies = 0, d_memexp = 0, d_upload_bytes = 0;
  uint64_t d_rb_waits = 0, d_hoist = 0;
  double odin_pred_ms = 0.0;
  if (st.prev_initialized) {
    d_rp = work_now.render_passes - st.prev_work.render_passes;
    d_draws = work_now.draws - st.prev_work.draws;
    d_coarse = work_now.coarse_draws - st.prev_work.coarse_draws;
    d_coarse_elig =
        work_now.coarse_eligible_draws - st.prev_work.coarse_eligible_draws;
    d_disp = work_now.dispatches - st.prev_work.dispatches;
    d_copies = work_now.copies - st.prev_work.copies;
    d_memexp = work_now.memexport_draws - st.prev_work.memexport_draws;
    d_upload_bytes = work_now.upload_bytes - st.prev_work.upload_bytes;
    d_rb_waits = work_now.readback_waits - st.prev_work.readback_waits;
    d_hoist = work_now.hoisted_uploads - st.prev_work.hoisted_uploads;

    const auto& g_now = cat_now[size_t(DCB::TimedPassCategory::kGuest)];
    const auto& g_prev = st.prev_cat[size_t(DCB::TimedPassCategory::kGuest)];
    const auto& t_now = cat_now[size_t(DCB::TimedPassCategory::kTransfer)];
    const auto& t_prev = st.prev_cat[size_t(DCB::TimedPassCategory::kTransfer)];
    const auto& o_now = cat_now[size_t(DCB::TimedPassCategory::kOther)];
    const auto& o_prev = st.prev_cat[size_t(DCB::TimedPassCategory::kOther)];
    double d_gp = double(g_now.passes - g_prev.passes);
    double d_tp = double(t_now.passes - t_prev.passes);
    double d_op = double(o_now.passes - o_prev.passes);
    bool has_cat = (d_gp + d_tp + d_op) > 0.0;
    double d_tdraws = double(t_now.transfer_draws - t_prev.transfer_draws);
    double d_gdraws = std::max(0.0, double(d_draws) - d_tdraws);
    odin_pred_ms = ComputeOdinPredictedGpuMs(
        d_gp, d_gdraws, d_tp, d_op, double(d_disp), double(d_copies),
        double(d_hoist), double(d_rp), double(d_draws), has_cat,
        cvars::odin_sim_clock_mhz);
  }
  st.prev_work = work_now;
  std::copy(cat_now, cat_now + kCatCount, st.prev_cat);
  st.prev_initialized = true;

  char line[512];
  int n = std::snprintf(
      line, sizeof(line),
      "%llu,%lld,%llu,%.3f,%.3f,%.3f,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,"
      "%.1f,%llu,%u,%u,%llu,%u,%.3f,%.3f\n",
      static_cast<unsigned long long>(st.swap_idx),
      static_cast<long long>(replay_frame),
      static_cast<unsigned long long>(uptime_ms), frametime_ms, jitter_ms,
      swap_cpu_ms, guest_output_refreshed ? 1u : 0u,
      static_cast<unsigned long long>(d_rp),
      static_cast<unsigned long long>(d_draws),
      static_cast<unsigned long long>(d_coarse),
      static_cast<unsigned long long>(d_coarse_elig),
      static_cast<unsigned long long>(d_disp),
      static_cast<unsigned long long>(d_copies),
      static_cast<unsigned long long>(d_memexp),
      double(d_upload_bytes) / 1024.0,
      static_cast<unsigned long long>(d_rb_waits), null_pipelines,
      compiling_pipelines, static_cast<unsigned long long>(kgsl_mb), gpu_mhz,
      odin_pred_ms, odin_ewma_ms);
  if (n > 0) {
    st.file.write(line, std::min<size_t>(size_t(n), sizeof(line) - 1));
    if ((st.swap_idx % 30) == 0) {
      st.file.flush();
    }
  }
}

double PercentileSorted(const std::vector<double>& sorted, double pct) {
  if (sorted.empty()) {
    return 0.0;
  }
  double idx = (pct / 100.0) * double(sorted.size() - 1);
  size_t lo = size_t(std::floor(idx));
  size_t hi = std::min(sorted.size() - 1, lo + 1);
  double frac = idx - double(lo);
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}
}  // namespace

namespace xe {
namespace gpu {
namespace vulkan {
VulkanCommandProcessor::OdinSimLiveStats
VulkanCommandProcessor::GetOdinSimLiveStats() {
  std::lock_guard<std::mutex> lock(g_odin_sim_stats_mutex);
  return g_odin_sim_stats;
}
}  // namespace vulkan
}  // namespace gpu
}  // namespace xe

#if XE_PLATFORM_ANDROID
#include <jni.h>
// Guest frames presented, for the in-game FPS overlay.
static std::atomic<uint64_t> g_android_guest_frame_count{0};
extern "C" JNIEXPORT jlong JNICALL
Java_jp_xenios_emulator_EmulatorActivity_getGuestFrameCountNative(JNIEnv*,
                                                                  jobject) {
  return jlong(g_android_guest_frame_count.load(std::memory_order_relaxed));
}
#else
static std::atomic<uint64_t> g_android_guest_frame_count{0};
#endif  // XE_PLATFORM_ANDROID

#if XE_PLATFORM_ANDROID
#include <dlfcn.h>
#include <unwind.h>
#include <map>
namespace {
struct RenderPassBreakBacktrace {
  uintptr_t pcs[6];
  size_t count;
};
_Unwind_Reason_Code RenderPassBreakUnwind(_Unwind_Context* context,
                                          void* arg) {
  auto& bt = *static_cast<RenderPassBreakBacktrace*>(arg);
  uintptr_t pc = _Unwind_GetIP(context);
  if (pc && bt.count < 6) {
    bt.pcs[bt.count++] = pc;
  }
  return bt.count < 6 ? _URC_NO_REASON : _URC_END_OF_STACK;
}
std::map<std::array<uintptr_t, 5>, uint64_t>& RenderPassBreakCensus(
    int kind = 0) {
  static std::map<std::array<uintptr_t, 5>, uint64_t> census[2];
  return census[kind];
}
void RecordRenderPassBreak(int kind = 0) {
  RenderPassBreakBacktrace bt = {};
  _Unwind_Backtrace(RenderPassBreakUnwind, &bt);
  std::array<uintptr_t, 5> key = {};
  // Skip this function itself.
  for (size_t i = 1; i < bt.count && i <= 5; ++i) {
    key[i - 1] = bt.pcs[i];
  }
  ++RenderPassBreakCensus(kind)[key];
}
void LogRenderPassBreakCensus(uint32_t swaps, int kind = 0) {
  auto& census = RenderPassBreakCensus(kind);
  std::vector<std::pair<uint64_t, std::array<uintptr_t, 5>>> sorted;
  for (auto& entry : census) {
    sorted.emplace_back(entry.second, entry.first);
  }
  std::sort(sorted.begin(), sorted.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
  for (size_t i = 0; i < std::min(sorted.size(), size_t(12)); ++i) {
    std::string frames;
    for (uintptr_t pc : sorted[i].second) {
      if (!pc) {
        break;
      }
      Dl_info info = {};
      uintptr_t offset = pc;
      if (dladdr(reinterpret_cast<void*>(pc), &info) && info.dli_fbase) {
        offset = pc - reinterpret_cast<uintptr_t>(info.dli_fbase);
      }
      frames += fmt::format(" 0x{:X}", offset);
    }
    XELOGI("HaloReach {} per_swap={:.1f} frames={}",
           kind ? "RPBarrier" : "RPBreak",
           swaps ? double(sorted[i].first) / swaps : 0.0, frames);
  }
  census.clear();
}
}  // namespace
#endif  // XE_PLATFORM_ANDROID

namespace xe {
namespace gpu {
namespace vulkan {

namespace {

// vulkan_transfer_skip_overwritten_by_clear_draw: whether the state of the
// draw is that of a clear writing every sample of both depth and stencil it
// covers regardless of their previous values, with one rectangle. Whether the
// rectangle actually covers anything is checked later, when the draw is about
// to be recorded.
VulkanRenderTargetCache::DepthOverwriteState GetClearDrawDepthOverwriteState(
    const RegisterFile& regs, bool is_rasterization_done,
    bool pixel_shader_used, bool memexport_used,
    reg::RB_DEPTHCONTROL normalized_depth_control,
    uint32_t normalized_color_mask, bool host_state_supported) {
  using State = VulkanRenderTargetCache::DepthOverwriteState;
  if (!cvars::vulkan_transfer_skip_overwritten_by_clear_draw &&
      !(cvars::vulkan_clear_draw_load_elision &&
        cvars::vulkan_render_pass_load_elision)) {
    return State::kNotEvaluated;
  }
  const xenos::EdramMode edram_mode =
      regs.Get<reg::RB_MODECONTROL>().edram_mode;
  if (!is_rasterization_done || normalized_color_mask ||
      (edram_mode != xenos::EdramMode::kColorDepth &&
       edram_mode != xenos::EdramMode::kDepthOnly)) {
    return State::kRejectColorOrPixelShader;
  }
  // No pixel shader means no discarding (kill, alpha test, alpha to coverage)
  // and no depth output - see draw_util::IsPixelShaderNeededWithRasterization.
  if (pixel_shader_used || memexport_used) {
    return State::kRejectPixelShaderNeeded;
  }
  // Rectangle lists are not polygonal - not culled, and always filled.
  auto vgt_draw_initiator = regs.Get<reg::VGT_DRAW_INITIATOR>();
  if (vgt_draw_initiator.prim_type != xenos::PrimitiveType::kRectangleList ||
      vgt_draw_initiator.num_indices != 3) {
    return State::kRejectPrimitive;
  }
  if (!normalized_depth_control.z_enable ||
      !normalized_depth_control.z_write_enable ||
      normalized_depth_control.zfunc != xenos::CompareFunction::kAlways) {
    return State::kRejectDepthNotOverwritten;
  }
  // With the depth test always passing, the stencil test always passing means
  // the depth pass operation is always performed - it must not depend on the
  // previous value, and must write all the bits.
  auto is_stencil_overwritten = [](xenos::CompareFunction function,
                                   xenos::StencilOp depth_pass_op,
                                   uint32_t write_mask) -> bool {
    return function == xenos::CompareFunction::kAlways &&
           (depth_pass_op == xenos::StencilOp::kReplace ||
            depth_pass_op == xenos::StencilOp::kZero) &&
           write_mask == 0xFF;
  };
  if (!normalized_depth_control.stencil_enable ||
      !is_stencil_overwritten(
          normalized_depth_control.stencilfunc,
          normalized_depth_control.stencilzpass,
          regs.Get<reg::RB_STENCILREFMASK>().stencilwritemask) ||
      (normalized_depth_control.backface_enable &&
       !is_stencil_overwritten(
           normalized_depth_control.stencilfunc_bf,
           normalized_depth_control.stencilzpass_bf,
           regs.Get<reg::RB_STENCILREFMASK>(XE_GPU_REG_RB_STENCILREFMASK_BF)
               .stencilwritemask))) {
    if (cvars::vulkan_transfer_skip_overwritten_by_clear_draw &&
        cvars::vulkan_transfer_skip_overwritten_depth_clear_color_src &&
        !normalized_depth_control.stencil_enable && host_state_supported) {
      return State::kCandidateDepthOnly;
    }
    return State::kRejectStencilNotOverwritten;
  }
  if (!host_state_supported) {
    return State::kRejectHostState;
  }
  return State::kCandidate;
}

}  // namespace

#if XE_PLATFORM_ANDROID
namespace {

uint64_t ReadAndroidKgslProcessMemoryUsage() {
  std::ifstream memory_file("/d/kgsl/proc/" + std::to_string(getpid()) +
                            "/mem");
  if (!memory_file) {
    // WO44: on retail builds SELinux denies debugfs access (avc: denied for
    // comm="GPU Commands" in every logcat since t160). Returning a bare 0
    // made every kgsl_limit_exceeded check permanently false, so the GPU
    // memory reclaim valve never fired while Adreno compiler memory grew
    // unbounded during the flyover compile burst. Callers now fall back to
    // the Vulkan heap budget when this returns 0 - see
    // ReadAndroidGpuMemoryUsageWithFallback below.
    static std::atomic<bool> kgsl_failure_logged{false};
    bool expected = false;
    if (kgsl_failure_logged.compare_exchange_strong(expected, true,
                                                    std::memory_order_acq_rel)) {
      XELOGW(
          "KGSL debugfs /d/kgsl/proc/<pid>/mem is not readable (SELinux "
          "denied). Falling back to Vulkan heap usage as the GPU memory "
          "signal for reclamation.");
    }
    return 0;
  }
  uint64_t total_bytes = 0;
  std::string line;
  std::getline(memory_file, line);
  while (std::getline(memory_file, line)) {
    std::istringstream line_stream(line);
    std::string gpu_address;
    std::string user_address;
    uint64_t size = 0;
    if (line_stream >> gpu_address >> user_address >> size) {
      total_bytes += size;
    }
  }
  return total_bytes;
}

// WO44: KGSL totals when debugfs is readable, otherwise the driver-visible
// Vulkan heap usage from VMA (VK_EXT_memory_budget is enabled in the texture
// cache allocator). This keeps the kgsl-limit reclaim logic meaningful on
// devices where SELinux blocks /d/kgsl. Pass the heap bytes currently
// available from texture_cache_->GetAllocatorMemoryUsage().
uint64_t ReadAndroidGpuMemoryUsageWithFallback(uint64_t vulkan_heap_bytes) {
  const uint64_t kgsl_bytes = ReadAndroidKgslProcessMemoryUsage();
  return kgsl_bytes ? kgsl_bytes : vulkan_heap_bytes;
}

uint32_t ReadAndroidKgslGpuClockMhz() {
  std::ifstream clk_file("/sys/class/kgsl/kgsl-3d0/gpuclk");
  uint64_t hz = 0;
  if (clk_file >> hz && hz > 0) {
    return static_cast<uint32_t>(hz / 1000000);
  }
  return 0;
}

struct AndroidRawImageStats {
  uint8_t min[3] = {std::numeric_limits<uint8_t>::max(),
                    std::numeric_limits<uint8_t>::max(),
                    std::numeric_limits<uint8_t>::max()};
  uint8_t max[3] = {};
  uint64_t sum[3] = {};
  uint32_t nonblack_pixels = 0;
};

struct AndroidResolveBufferStats {
  uint8_t min[3] = {std::numeric_limits<uint8_t>::max(),
                    std::numeric_limits<uint8_t>::max(),
                    std::numeric_limits<uint8_t>::max()};
  uint8_t max[3] = {};
  uint64_t sum[3] = {};
  uint32_t nonblack_pixels = 0;
  uint32_t pixel_count = 0;
  uint32_t first_nonzero_offset = UINT32_MAX;
  uint32_t first_nonzero_dword = 0;
};

bool ShouldDumpAndroidGuestOutputFrame(uint32_t frame_index) {
  constexpr uint32_t kDiagnosticFrames[] = {1, 10, 30, 90, 180,
                                            600, 1200, 1800};
  for (uint32_t diagnostic_frame : kDiagnosticFrames) {
    if (frame_index == diagnostic_frame) {
      return true;
    }
  }
  return false;
}

const char* AndroidReadbackModeName(ReadbackResolveMode mode) {
  switch (mode) {
    case ReadbackResolveMode::kDisabled:
      return "none";
    case ReadbackResolveMode::kSome:
      return "some";
    case ReadbackResolveMode::kFast:
      return "fast";
    case ReadbackResolveMode::kFull:
      return "full";
  }
  return "unknown";
}

uint32_t ReadAndroidLe32(const uint8_t* data) {
  return uint32_t(data[0]) | (uint32_t(data[1]) << 8) |
         (uint32_t(data[2]) << 16) | (uint32_t(data[3]) << 24);
}

AndroidResolveBufferStats ComputeAndroidResolveBufferStats(const uint8_t* data,
                                                           uint32_t length) {
  AndroidResolveBufferStats stats;
  if (!data || length < 4) {
    stats.min[0] = stats.min[1] = stats.min[2] = 0;
    return stats;
  }

  stats.pixel_count = length >> 2;
  for (uint32_t i = 0; i < stats.pixel_count; ++i) {
    const uint8_t* pixel = data + size_t(i) * 4;
    bool nonblack = false;
    for (uint32_t c = 0; c < 3; ++c) {
      stats.min[c] = std::min(stats.min[c], pixel[c]);
      stats.max[c] = std::max(stats.max[c], pixel[c]);
      stats.sum[c] += pixel[c];
      nonblack |= pixel[c] != 0;
    }
    if (nonblack) {
      ++stats.nonblack_pixels;
      if (stats.first_nonzero_offset == UINT32_MAX) {
        stats.first_nonzero_offset = i << 2;
        stats.first_nonzero_dword = ReadAndroidLe32(pixel);
      }
    }
  }
  return stats;
}

void LogAndroidResolveBufferStats(uint32_t resolve_total, const char* stage,
                                  uint32_t written_address,
                                  uint32_t written_length,
                                  const uint8_t* data) {
  AndroidResolveBufferStats stats =
      ComputeAndroidResolveBufferStats(data, written_length);
  const double divisor =
      stats.pixel_count ? static_cast<double>(stats.pixel_count) : 1.0;
  XELOGI(
      "HaloReach ResolveReadbackStats total={} stage={} addr=0x{:08X} "
      "len={} pixels={} first_nonzero=0x{:X} first_dword=0x{:08X} "
      "nonblack={}/{} min_rgb={},{},{} max_rgb={},{},{} "
      "mean_rgb={:.2f},{:.2f},{:.2f}",
      resolve_total, stage, written_address, written_length,
      stats.pixel_count,
      stats.first_nonzero_offset == UINT32_MAX ? 0 : stats.first_nonzero_offset,
      stats.first_nonzero_dword, stats.nonblack_pixels, stats.pixel_count,
      uint32_t(stats.min[0]), uint32_t(stats.min[1]), uint32_t(stats.min[2]),
      uint32_t(stats.max[0]), uint32_t(stats.max[1]), uint32_t(stats.max[2]),
      stats.sum[0] / divisor, stats.sum[1] / divisor,
      stats.sum[2] / divisor);
}

void LogAndroidMemexportBufferStats(uint32_t sequence, const char* mode,
                                    const char* stage, uint32_t address,
                                    uint32_t length, const uint8_t* data) {
  AndroidResolveBufferStats stats =
      ComputeAndroidResolveBufferStats(data, length);
  const double divisor =
      stats.pixel_count ? static_cast<double>(stats.pixel_count) : 1.0;
  XELOGI(
      "HaloReach MemexportReadbackStats seq={} mode={} stage={} "
      "addr=0x{:08X} len={} dwords={} first_nonzero=0x{:X} "
      "first_dword=0x{:08X} nonzero_dwords={}/{} "
      "min_b0b1b2={},{},{} max_b0b1b2={},{},{} "
      "mean_b0b1b2={:.2f},{:.2f},{:.2f}",
      sequence, mode, stage, address, length, stats.pixel_count,
      stats.first_nonzero_offset == UINT32_MAX ? 0 : stats.first_nonzero_offset,
      stats.first_nonzero_dword, stats.nonblack_pixels, stats.pixel_count,
      uint32_t(stats.min[0]), uint32_t(stats.min[1]), uint32_t(stats.min[2]),
      uint32_t(stats.max[0]), uint32_t(stats.max[1]), uint32_t(stats.max[2]),
      stats.sum[0] / divisor, stats.sum[1] / divisor,
      stats.sum[2] / divisor);
}

AndroidRawImageStats ComputeAndroidRawImageStats(const ui::RawImage& image) {
  AndroidRawImageStats stats;
  if (!image.width || !image.height || image.data.empty()) {
    stats.min[0] = stats.min[1] = stats.min[2] = 0;
    return stats;
  }

  for (uint32_t y = 0; y < image.height; ++y) {
    const uint8_t* row = image.data.data() + size_t(y) * image.stride;
    for (uint32_t x = 0; x < image.width; ++x) {
      const uint8_t* pixel = row + size_t(x) * 4;
      bool nonblack = false;
      for (uint32_t c = 0; c < 3; ++c) {
        stats.min[c] = std::min(stats.min[c], pixel[c]);
        stats.max[c] = std::max(stats.max[c], pixel[c]);
        stats.sum[c] += pixel[c];
        nonblack |= pixel[c] != 0;
      }
      if (nonblack) {
        ++stats.nonblack_pixels;
      }
    }
  }
  return stats;
}

void LogAndroidRawImageStats(uint32_t frame_index,
                             xenos::TextureFormat frontbuffer_format,
                             const ui::RawImage& image) {
  const uint64_t pixel_count = uint64_t(image.width) * image.height;
  AndroidRawImageStats stats = ComputeAndroidRawImageStats(image);
  const double divisor = pixel_count ? static_cast<double>(pixel_count) : 1.0;
  XELOGI(
      "Android GPU image stats frame={} size={}x{} stride={} format={} "
      "min_rgb={},{},{} max_rgb={},{},{} mean_rgb={:.2f},{:.2f},{:.2f} "
      "nonblack={}/{}",
      frame_index, image.width, image.height, image.stride,
      uint32_t(frontbuffer_format), uint32_t(stats.min[0]),
      uint32_t(stats.min[1]), uint32_t(stats.min[2]),
      uint32_t(stats.max[0]), uint32_t(stats.max[1]),
      uint32_t(stats.max[2]), stats.sum[0] / divisor, stats.sum[1] / divisor,
      stats.sum[2] / divisor, stats.nonblack_pixels, pixel_count);
}

bool WriteAndroidGuestOutputPpm(const std::filesystem::path& path,
                                const ui::RawImage& image) {
  if (!image.width || !image.height || image.data.empty()) {
    return false;
  }

  std::error_code ec;
  std::filesystem::create_directories(path.parent_path(), ec);
  if (ec) {
    return false;
  }

  std::ofstream file(path, std::ios::binary);
  if (!file) {
    return false;
  }

  file << "P6\n" << image.width << " " << image.height << "\n255\n";
  for (uint32_t y = 0; y < image.height; ++y) {
    const uint8_t* row = image.data.data() + size_t(y) * image.stride;
    for (uint32_t x = 0; x < image.width; ++x) {
      file.write(reinterpret_cast<const char*>(row + size_t(x) * 4), 3);
    }
  }
  return file.good();
}

bool WriteAndroidResolvePpm(const std::filesystem::path& path,
                            const uint8_t* data, uint32_t data_length,
                            uint32_t width, uint32_t height,
                            bool bgra_to_rgb) {
  if (!data || !width || !height) {
    return false;
  }
  const uint64_t required_length = uint64_t(width) * height * 4;
  if (required_length > data_length) {
    return false;
  }

  std::error_code ec;
  std::filesystem::create_directories(path.parent_path(), ec);
  if (ec) {
    return false;
  }

  std::ofstream file(path, std::ios::binary);
  if (!file) {
    return false;
  }

  file << "P6\n" << width << " " << height << "\n255\n";
  for (uint32_t y = 0; y < height; ++y) {
    const uint8_t* row = data + size_t(y) * width * 4;
    for (uint32_t x = 0; x < width; ++x) {
      const uint8_t* pixel = row + size_t(x) * 4;
      if (bgra_to_rgb) {
        const uint8_t rgb[3] = {pixel[2], pixel[1], pixel[0]};
        file.write(reinterpret_cast<const char*>(rgb), sizeof(rgb));
      } else {
        file.write(reinterpret_cast<const char*>(pixel), 3);
      }
    }
  }
  return file.good();
}

void MaybeDumpAndroidResolveImage(uint32_t resolve_total,
                                  uint32_t written_address,
                                  uint32_t written_length,
                                  const uint8_t* data) {
  if (!cvars::halo_android_diag_dump_resolve_images || !data ||
      written_length < 1152 * 720 * 4) {
    return;
  }

  struct Candidate {
    uint32_t address;
    uint32_t dumps;
    uint32_t last_total;
  };
  static Candidate candidates[] = {
      {0x02354000, 0, 0}, {0x02690000, 0, 0}, {0x029CC000, 0, 0},
      {0x02D08000, 0, 0}, {0x02F6C000, 0, 0}, {0x03044000, 0, 0},
  };

  Candidate* candidate = nullptr;
  for (Candidate& entry : candidates) {
    if (entry.address == written_address) {
      candidate = &entry;
      break;
    }
  }
  if (!candidate || candidate->dumps >= 4 || resolve_total < 16000 ||
      (candidate->last_total &&
       resolve_total - candidate->last_total < 600)) {
    return;
  }

  constexpr const char* kDiagnosticRoots[] = {
      "/sdcard/Android/data/jp.xenios.emulator.github.debug/files/diagnostics",
      "/sdcard/Android/data/jp.xenios.emulator.github/files/diagnostics",
  };
  const std::string base_name =
      "resolve_total_" + std::to_string(resolve_total) + "_addr_0x" +
      xe::string_util::to_hex_string(written_address) + "_1152x720";
  bool wrote_any = false;
  for (const char* diagnostic_root : kDiagnosticRoots) {
    std::filesystem::path raw_path =
        std::filesystem::path(diagnostic_root) / (base_name + "_raw.ppm");
    std::filesystem::path rgb_path =
        std::filesystem::path(diagnostic_root) / (base_name + "_bgra.ppm");
    if (WriteAndroidResolvePpm(raw_path, data, written_length, 1152, 720,
                               false)) {
      WriteAndroidResolvePpm(rgb_path, data, written_length, 1152, 720, true);
      XELOGI("Android resolve diagnostic wrote {} and {}",
             raw_path.string(), rgb_path.string());
      wrote_any = true;
      break;
    }
  }
  if (wrote_any) {
    ++candidate->dumps;
    candidate->last_total = resolve_total;
  }
}

bool DumpAndroidGuestOutputFrame(uint32_t frame_index,
                                 xenos::TextureFormat frontbuffer_format,
                                 ui::Presenter& presenter) {
  ui::RawImage image;
  if (!presenter.CaptureGuestOutput(image)) {
    XELOGW("Android GPU diagnostic frame {} capture failed", frame_index);
    return false;
  }
  LogAndroidRawImageStats(frame_index, frontbuffer_format, image);

  std::string filename =
      "guest_output_frame_" + std::to_string(frame_index) + "_" +
      std::to_string(image.width) + "x" + std::to_string(image.height) +
      "_format_" + std::to_string(uint32_t(frontbuffer_format)) + ".ppm";
  constexpr const char* kDiagnosticRoots[] = {
      "/sdcard/Android/data/jp.xenios.emulator.github.debug/files/diagnostics",
      "/sdcard/Android/data/jp.xenios.emulator.github/files/diagnostics",
  };
  for (const char* diagnostic_root : kDiagnosticRoots) {
    std::filesystem::path path =
        std::filesystem::path(diagnostic_root) / filename;
    if (WriteAndroidGuestOutputPpm(path, image)) {
      XELOGI("Android GPU diagnostic wrote {}", path.string());
      return true;
    }
  }

  XELOGW("Android GPU diagnostic frame {} write failed", frame_index);
  return false;
}

}  // namespace
#endif  // XE_PLATFORM_ANDROID

// Generated with `xb buildshaders`.
namespace shaders {
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/apply_gamma_pwl_cs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/apply_gamma_pwl_fxaa_luma_cs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/apply_gamma_table_cs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/apply_gamma_table_fxaa_luma_cs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/fxaa_cs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/fxaa_extreme_cs.h"
#include "xenia/gpu/shaders/bytecode/vulkan_spirv/resolve_downscale_cs.h"
}  // namespace shaders

constexpr VkDescriptorPoolSize
    VulkanCommandProcessor::kDescriptorPoolSizeUniformBuffer = {
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        SpirvShaderTranslator::kConstantBufferCount*
            kLinkedTypeDescriptorPoolSetCount};

constexpr VkDescriptorPoolSize
    VulkanCommandProcessor::kDescriptorPoolSizeStorageBuffer = {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kLinkedTypeDescriptorPoolSetCount};

// 2x descriptors for texture images because of unsigned and signed bindings.
constexpr VkDescriptorPoolSize
    VulkanCommandProcessor::kDescriptorPoolSizeTextures[2] = {
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         2 * kLinkedTypeDescriptorPoolSetCount},
        {VK_DESCRIPTOR_TYPE_SAMPLER, kLinkedTypeDescriptorPoolSetCount},
};

VulkanCommandProcessor::VulkanCommandProcessor(
    VulkanGraphicsSystem* graphics_system, kernel::KernelState* kernel_state)
    : CommandProcessor(graphics_system, kernel_state),
      completion_timeline_(static_cast<const ui::vulkan::VulkanProvider*>(
                               graphics_system->provider())
                               ->vulkan_device()),
      deferred_command_buffer_(*this),
      transient_descriptor_allocator_uniform_buffer_(
          static_cast<const ui::vulkan::VulkanProvider*>(
              graphics_system->provider())
              ->vulkan_device(),
          &kDescriptorPoolSizeUniformBuffer, 1,
          kLinkedTypeDescriptorPoolSetCount),
      transient_descriptor_allocator_storage_buffer_(
          static_cast<const ui::vulkan::VulkanProvider*>(
              graphics_system->provider())
              ->vulkan_device(),
          &kDescriptorPoolSizeStorageBuffer, 1,
          kLinkedTypeDescriptorPoolSetCount),
      transient_descriptor_allocator_textures_(
          static_cast<const ui::vulkan::VulkanProvider*>(
              graphics_system->provider())
              ->vulkan_device(),
          kDescriptorPoolSizeTextures,
          uint32_t(xe::countof(kDescriptorPoolSizeTextures)),
          kLinkedTypeDescriptorPoolSetCount) {}

VulkanCommandProcessor::~VulkanCommandProcessor() = default;

void VulkanCommandProcessor::UpdateDebugMarkersEnabled() {
  // Enable debug markers if the CVAR is set or RenderDoc is detected.
  debug_markers_enabled_ = IsGpuDebugMarkersEnabled();
}

void VulkanCommandProcessor::PushDebugMarker(const char* format, ...) {
  if (!debug_markers_enabled_) {
    return;
  }
  char label[256];
  va_list args;
  va_start(args, format);
  vsnprintf(label, sizeof(label), format, args);
  va_end(args);
  deferred_command_buffer_.CmdVkBeginDebugUtilsLabelEXT(label);
}

void VulkanCommandProcessor::PopDebugMarker() {
  if (!debug_markers_enabled_) {
    return;
  }
  deferred_command_buffer_.CmdVkEndDebugUtilsLabelEXT();
}

void VulkanCommandProcessor::InsertDebugMarker(const char* format, ...) {
  if (!debug_markers_enabled_) {
    return;
  }
  char label[256];
  va_list args;
  va_start(args, format);
  vsnprintf(label, sizeof(label), format, args);
  va_end(args);
  deferred_command_buffer_.CmdVkInsertDebugUtilsLabelEXT(label);
}

void VulkanCommandProcessor::ClearCaches() {
  CommandProcessor::ClearCaches();
  cache_clear_requested_ = true;
}

bool VulkanCommandProcessor::Save(ByteStream* stream) {
  // Emulator::SaveToFile calls this only after the CPU, GPU, audio and kernel
  // producers have stopped. Old per-resolve readback buffers may overlap or
  // refer to memory that the CPU has reused. Capture the current GPU-owned
  // pages instead, including memexport data when ordinary readback is disabled.
  assert_true(is_paused());
  if (!BeginSubmission(false)) {
    return false;
  }
  bool capture_success = false;
  const bool submitted =
      shared_memory_->InitializeTraceSubmitDownloads(&capture_success);
  if (!capture_success) {
    return false;
  }
  if (submitted &&
      (!AwaitAllQueueOperationsCompletion() ||
       !shared_memory_->InitializeTraceCompleteDownloads(true))) {
    return false;
  }
  return CommandProcessor::Save(stream);
}

void VulkanCommandProcessor::InvalidateGpuMemory() {
  shared_memory_->InvalidateAllPages();
}

void VulkanCommandProcessor::BeginPostRestoreWarmup() {
#if XE_PLATFORM_ANDROID
  if (pipeline_cache_) {
    pipeline_cache_->BeginPostRestoreWarmup();
  }
#endif
}

void VulkanCommandProcessor::DrainPipelineCreationThreads() {
  if (pipeline_cache_) {
    pipeline_cache_->DrainCreationThreads();
  }
}

#if XE_PLATFORM_ANDROID
void VulkanCommandProcessor::LockAsyncPipelineCreate() {
  android_pipeline_create_mutex_.lock();
}

void VulkanCommandProcessor::UnlockAsyncPipelineCreate() {
  android_pipeline_create_mutex_.unlock();
}
#endif

void VulkanCommandProcessor::ClearReadbackBuffers() {
  if (readback_buffers_.empty() && memexport_readback_buffers_.empty() &&
      memexport_readback_buffer_ == VK_NULL_HANDLE) {
    return;
  }
  if (!AwaitAllQueueOperationsCompletion()) {
    XELOGE("VulkanCommandProcessor: Failed to wait before clearing readback "
           "buffers");
    return;
  }
  // Deferred guest memory writes point into the readback buffers.
  memory_->FlushDeferredPhysicalMemoryWrites();

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  auto destroy_buffer_map = [&](auto& buffer_map) {
    for (auto& pair : buffer_map) {
      ReadbackBuffer& readback_buffer = pair.second;
      for (uint32_t i = 0; i < 2; ++i) {
        if (readback_buffer.mapped_data[i] != nullptr) {
          dfn.vkUnmapMemory(device, readback_buffer.memories[i]);
        }
        ui::vulkan::util::DestroyAndNullHandle(
            dfn.vkDestroyBuffer, device, readback_buffer.buffers[i]);
        ui::vulkan::util::DestroyAndNullHandle(
            dfn.vkFreeMemory, device, readback_buffer.memories[i]);
      }
    }
    buffer_map.clear();
  };
  destroy_buffer_map(readback_buffers_);
  destroy_buffer_map(memexport_readback_buffers_);

  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device,
                                         memexport_readback_buffer_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                         memexport_readback_buffer_memory_);
  memexport_readback_buffer_size_ = 0;
}

void VulkanCommandProcessor::TracePlaybackWroteMemory(uint32_t base_ptr,
                                                      uint32_t length) {
  shared_memory_->MemoryInvalidationCallback(base_ptr, length, true);
  primitive_processor_->MemoryInvalidationCallback(base_ptr, length, true);
}

void VulkanCommandProcessor::InitializeShaderStorage(
    const std::filesystem::path& cache_root, uint32_t title_id, bool blocking,
    std::function<void()> completion_callback) {
  CommandProcessor::InitializeShaderStorage(cache_root, title_id, blocking,
                                            nullptr);
  pipeline_cache_->InitializeShaderStorage(cache_root, title_id, blocking,
                                           std::move(completion_callback));
}

void VulkanCommandProcessor::RestoreEdramSnapshot(const void* snapshot) {
  // Trace playback retains the legacy void interface. The checked path is
  // also used by live restoration and logs individual backend failures.
  RestoreSaveStateEdramSnapshot(snapshot);
}

bool VulkanCommandProcessor::RestoreSaveStateEdramSnapshot(
    const void* snapshot) {
  if (!snapshot || device_lost_ || !render_target_cache_ ||
      render_target_cache_->IsDrawResolutionScaled()) {
    XELOGE("Vulkan save state: EDRAM restore is unavailable");
    return false;
  }
  ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  VkBuffer upload_buffer = VK_NULL_HANDLE;
  VkDeviceMemory upload_memory = VK_NULL_HANDLE;
  if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
          vulkan_device, xenos::kEdramSizeBytes,
          VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
          ui::vulkan::util::MemoryPurpose::kUpload, upload_buffer,
          upload_memory)) {
    XELOGE("Vulkan save state: failed to allocate EDRAM upload buffer");
    return false;
  }
  void* mapping = nullptr;
  if (dfn.vkMapMemory(device, upload_memory, 0, VK_WHOLE_SIZE, 0, &mapping) !=
      VK_SUCCESS) {
    dfn.vkDestroyBuffer(device, upload_buffer, nullptr);
    dfn.vkFreeMemory(device, upload_memory, nullptr);
    XELOGE("Vulkan save state: failed to map EDRAM upload buffer");
    return false;
  }
  std::memcpy(mapping, snapshot, xenos::kEdramSizeBytes);
  dfn.vkUnmapMemory(device, upload_memory);

  render_target_cache_->ClearCache("save-state restore");
  // Save states replace the register file without WriteRegister callbacks.
  // A game may subsequently write the same values as the restored snapshot.
  current_constant_buffers_up_to_date_ = 0;
  if (texture_cache_) {
    texture_cache_->TextureFetchConstantsWritten(0, 31);
  }
  if (!BeginSubmission(true)) {
    dfn.vkDestroyBuffer(device, upload_buffer, nullptr);
    dfn.vkFreeMemory(device, upload_memory, nullptr);
    return false;
  }
  // Once recorded, keep the staging allocation alive until its submission
  // completes, including on failure/timeout. Shutdown also drains these queues.
  const uint64_t target = GetCurrentSubmission();
  destroy_buffers_.emplace_back(target, upload_buffer);
  destroy_memory_.emplace_back(target, upload_memory);
  render_target_cache_->SaveStateSubmitEdramUpload(upload_buffer);
  if (!EndSubmission(false)) {
    return false;
  }
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (completion_timeline_.UpdateAndGetCompletedSubmission() < target &&
         std::chrono::steady_clock::now() <= deadline &&
         !vulkan_device->IsLost()) {
    std::this_thread::yield();
  }
  if (GetCompletedSubmission() < target || vulkan_device->IsLost()) {
    device_lost_ = vulkan_device->IsLost();
    XELOGE("Vulkan save state: EDRAM restore did not complete");
    return false;
  }
  CheckSubmissionCompletionAndDeviceLoss(0);
  return !device_lost_;
}

bool VulkanCommandProcessor::PrepareForSaveState(
    std::chrono::steady_clock::time_point deadline,
    std::string* error_message) {
  if (device_lost_ || GetVulkanDevice()->IsLost()) {
    if (error_message) {
      *error_message = "The Vulkan device is lost.";
    }
    return false;
  }
  if (render_target_cache_->IsDrawResolutionScaled()) {
    if (error_message) {
      *error_message =
          "Diagnostic saves currently require native (1x) resolution.";
    }
    return false;
  }
  while (pipeline_cache_->IsCreatingPipelines() &&
         std::chrono::steady_clock::now() <= deadline) {
    std::this_thread::yield();
  }
  if (pipeline_cache_->IsCreatingPipelines()) {
    if (error_message) {
      *error_message = "Vulkan pipeline creation did not become idle.";
    }
    return false;
  }

  ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  VkBuffer download_buffer = VK_NULL_HANDLE;
  VkDeviceMemory download_memory = VK_NULL_HANDLE;
  if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
          vulkan_device, xenos::kEdramSizeBytes,
          VK_BUFFER_USAGE_TRANSFER_DST_BIT,
          ui::vulkan::util::MemoryPurpose::kReadback, download_buffer,
          download_memory)) {
    if (error_message) {
      *error_message = "Failed to allocate the Vulkan EDRAM readback.";
    }
    return false;
  }
  uint64_t target = 0;
  auto destroy_download = [&]() {
    if (target > GetCompletedSubmission()) {
      destroy_buffers_.emplace_back(target, download_buffer);
      destroy_memory_.emplace_back(target, download_memory);
    } else {
      dfn.vkDestroyBuffer(device, download_buffer, nullptr);
      dfn.vkFreeMemory(device, download_memory, nullptr);
    }
  };

  if (!BeginSubmission(true)) {
    destroy_download();
    if (error_message) {
      *error_message = "Failed to begin the Vulkan save-state readback.";
    }
    return false;
  }
  target = GetCurrentSubmission();
  if (!render_target_cache_->SaveStateSubmitEdramDownload(download_buffer) ||
      !EndSubmission(false)) {
    destroy_download();
    if (error_message) {
      *error_message = "Failed to submit the Vulkan save-state readback.";
    }
    return false;
  }
  while (completion_timeline_.UpdateAndGetCompletedSubmission() < target &&
         std::chrono::steady_clock::now() <= deadline &&
         !vulkan_device->IsLost()) {
    std::this_thread::yield();
  }
  if (GetCompletedSubmission() < target || vulkan_device->IsLost()) {
    destroy_download();
    if (error_message) {
      *error_message = vulkan_device->IsLost()
                           ? "The Vulkan device was lost during capture."
                           : "Vulkan work did not complete before the deadline.";
    }
    return false;
  }
  CheckSubmissionCompletionAndDeviceLoss(0);

  void* mapping = nullptr;
  if (dfn.vkMapMemory(device, download_memory, 0, VK_WHOLE_SIZE, 0, &mapping) !=
      VK_SUCCESS) {
    destroy_download();
    if (error_message) {
      *error_message = "Failed to map the Vulkan EDRAM readback.";
    }
    return false;
  }
  std::vector<uint8_t> snapshot(xenos::kEdramSizeBytes);
  std::memcpy(snapshot.data(), mapping, snapshot.size());
  dfn.vkUnmapMemory(device, download_memory);
  destroy_download();
  SetSaveStateEdramSnapshot(std::move(snapshot));

  constexpr uint64_t kPresenterSaveStateOwner = 0x58454E494F535356ull;
  if (!graphics_system_->presenter()->QuiesceForSaveState(
          kPresenterSaveStateOwner, deadline)) {
    SetSaveStateEdramSnapshot({});
    if (error_message) {
      *error_message =
          "Presentation work did not complete before the deadline.";
    }
    return false;
  }
  return true;
}

void VulkanCommandProcessor::ResumeAfterSaveState() noexcept {
  constexpr uint64_t kPresenterSaveStateOwner = 0x58454E494F535356ull;
  graphics_system_->presenter()->ReopenAfterSaveState(
      kPresenterSaveStateOwner);
}

void VulkanCommandProcessor::PrepareForWait() {
  CheckSubmissionCompletionAndDeviceLoss(GetCompletedSubmission());
  CommandProcessor::PrepareForWait();
}

void VulkanCommandProcessor::ReturnFromWait() {
  CheckSubmissionCompletionAndDeviceLoss(GetCompletedSubmission());
  CommandProcessor::ReturnFromWait();
}

bool VulkanCommandProcessor::SupportsGuestOcclusionQueries() const {
  return occlusion_query_resources_available_ &&
         cvars::occlusion_query_enable;
}

bool VulkanCommandProcessor::ExecutePacketType3_EVENT_WRITE_ZPD(
    uint32_t packet, uint32_t count) {
  if (!cvars::occlusion_query_enable || !occlusion_query_resources_available_) {
    return CommandProcessor::ExecutePacketType3_EVENT_WRITE_ZPD(packet, count);
  }

  const uint32_t kQueryFinished = xe::byte_swap(0xFFFFFEED);
  assert_true(count == 1);
  uint32_t initiator = reader_.ReadAndSwap<uint32_t>();
  VulkanCommandProcessor::WriteEventInitiator(initiator & 0x3F);

  uint32_t sample_count_addr =
      register_file_->values[XE_GPU_REG_RB_SAMPLE_COUNT_ADDR];
  auto* sample_counts =
      memory_->TranslatePhysical<xenos::xe_gpu_depth_sample_counts*>(
          sample_count_addr);
  if (!sample_counts) {
    DisableHostOcclusionQueries();
    return CommandProcessor::ExecutePacketType3_EVENT_WRITE_ZPD(packet, count);
  }

  bool is_end_via_z_pass = sample_counts->ZPass_A == kQueryFinished &&
                           sample_counts->ZPass_B == kQueryFinished;
  bool is_end_via_z_fail = sample_counts->ZFail_A == kQueryFinished &&
                           sample_counts->ZFail_B == kQueryFinished;
  bool is_end = is_end_via_z_pass || is_end_via_z_fail;

  if (!is_end) {
    if (!BeginGuestOcclusionQuery(sample_count_addr)) {
      DisableHostOcclusionQueries();
      return CommandProcessor::ExecutePacketType3_EVENT_WRITE_ZPD(packet,
                                                                  count);
    }
    // Don't clear sample_counts here - the query is async and games may poll it
    return true;
  }

  // Clear before writing end results
  std::memset(sample_counts, 0, sizeof(xenos::xe_gpu_depth_sample_counts));

  if (!EndGuestOcclusionQuery(sample_count_addr)) {
    DisableHostOcclusionQueries();
    return CommandProcessor::ExecutePacketType3_EVENT_WRITE_ZPD(packet, count);
  }

  return true;
}

std::string VulkanCommandProcessor::GetWindowTitleText() const {
  std::ostringstream title;
  title << "Vulkan";
  if (render_target_cache_) {
    switch (render_target_cache_->GetPath()) {
      case RenderTargetCache::Path::kHostRenderTargets:
        title << " - FBO";
        break;
      case RenderTargetCache::Path::kPixelShaderInterlock:
        title << " - FSI";
        break;
      default:
        break;
    }
    uint32_t draw_resolution_scale_x =
        texture_cache_ ? texture_cache_->draw_resolution_scale_x() : 1;
    uint32_t draw_resolution_scale_y =
        texture_cache_ ? texture_cache_->draw_resolution_scale_y() : 1;
    if (draw_resolution_scale_x > 1 || draw_resolution_scale_y > 1) {
      title << ' ' << draw_resolution_scale_x << 'x' << draw_resolution_scale_y;
    }
  }
  auto* audio_system = kernel_state_->emulator()->audio_system();
  if (audio_system) {
    title << " - " << audio_system->name();
  }
  return title.str();
}

bool VulkanCommandProcessor::SetupContext() {
  if (!CommandProcessor::SetupContext()) {
    XELOGE("Failed to initialize base command processor context");
    return false;
  }

  // Check if debug markers should be enabled (CVAR or RenderDoc detection).
  UpdateDebugMarkersEnabled();
  if (debug_markers_enabled_) {
    XELOGI("GPU debug markers enabled for RenderDoc/debug tools");
  }

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  const ui::vulkan::VulkanDevice::Properties& device_properties =
      vulkan_device->properties();

  // The unconditional inclusion of the vertex shader stage also covers the case
  // of manual index / factor buffer fetch (the system constants and the shared
  // memory are needed for that) in the tessellation vertex shader when
  // fullDrawIndexUint32 is not supported.
  guest_shader_pipeline_stages_ = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
  guest_shader_vertex_stages_ = VK_SHADER_STAGE_VERTEX_BIT;
  if (device_properties.tessellationShader) {
    guest_shader_pipeline_stages_ |=
        VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT;
    guest_shader_vertex_stages_ |= VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
  }
  if (!device_properties.vertexPipelineStoresAndAtomics ||
      cvars::vulkan_memexport_compute) {
    // For memory export from vertex shaders converted to compute shaders.
    guest_shader_pipeline_stages_ |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    guest_shader_vertex_stages_ |= VK_SHADER_STAGE_COMPUTE_BIT;
  }

  // 16384 is bigger than any single uniform buffer that Xenia needs, but is the
  // minimum maxUniformBufferRange, thus the safe minimum amount.
  // The page size passed here is a lower bound of every page VkBuffer size
  // (the pool may only round it up or grow it into the allocation padding).
  uniform_buffer_pool_page_size_min_ =
      xe::align(std::max(ui::GraphicsUploadBufferPool::kDefaultPageSize,
                         size_t(16384)),
                size_t(device_properties.minUniformBufferOffsetAlignment));
  uniform_buffer_pool_ = std::make_unique<ui::vulkan::VulkanUploadBufferPool>(
      vulkan_device, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
      uniform_buffer_pool_page_size_min_);
  constants_dynamic_offsets_ =
      cvars::vulkan_dynamic_constant_buffers &&
      device_properties.maxDescriptorSetUniformBuffersDynamic >=
          SpirvShaderTranslator::kConstantBufferCount &&
      uniform_buffer_pool_page_size_min_ >=
          size_t(kConstantsDynamicFloatConstantsRange);
  if (cvars::vulkan_dynamic_constant_buffers && !constants_dynamic_offsets_) {
    XELOGW(
        "Vulkan: dynamic constant buffers unsupported "
        "(maxDescriptorSetUniformBuffersDynamic {}), using regular uniform "
        "buffer descriptors",
        device_properties.maxDescriptorSetUniformBuffersDynamic);
  }
  constants_dynamic_descriptor_sets_.clear();
  constants_dynamic_descriptor_sets_free_.clear();
  constants_dynamic_descriptor_allocator_.reset();
  if (constants_dynamic_offsets_) {
    VkDescriptorPoolSize constants_dynamic_descriptor_pool_size;
    constants_dynamic_descriptor_pool_size.type =
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    constants_dynamic_descriptor_pool_size.descriptorCount =
        SpirvShaderTranslator::kConstantBufferCount *
        kConstantsDynamicDescriptorPoolSetCount;
    constants_dynamic_descriptor_allocator_ =
        std::make_unique<ui::vulkan::LinkedTypeDescriptorSetAllocator>(
            vulkan_device, &constants_dynamic_descriptor_pool_size, 1,
            kConstantsDynamicDescriptorPoolSetCount);
    XELOGI("Vulkan: using dynamic uniform buffers for guest draw constants");
  }

  // Descriptor set layouts that don't depend on the setup of other subsystems.
  VkShaderStageFlags guest_shader_stages =
      guest_shader_vertex_stages_ | VK_SHADER_STAGE_FRAGMENT_BIT;
  // Empty.
  VkDescriptorSetLayoutCreateInfo descriptor_set_layout_create_info;
  descriptor_set_layout_create_info.sType =
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  descriptor_set_layout_create_info.pNext = nullptr;
  descriptor_set_layout_create_info.flags = 0;
  descriptor_set_layout_create_info.bindingCount = 0;
  descriptor_set_layout_create_info.pBindings = nullptr;
  if (dfn.vkCreateDescriptorSetLayout(
          device, &descriptor_set_layout_create_info, nullptr,
          &descriptor_set_layout_empty_) != VK_SUCCESS) {
    XELOGE("Failed to create an empty Vulkan descriptor set layout");
    return false;
  }
  // Guest draw constants.
  VkDescriptorSetLayoutBinding descriptor_set_layout_bindings_constants
      [SpirvShaderTranslator::kConstantBufferCount] = {};
  for (uint32_t i = 0; i < SpirvShaderTranslator::kConstantBufferCount; ++i) {
    VkDescriptorSetLayoutBinding& constants_binding =
        descriptor_set_layout_bindings_constants[i];
    constants_binding.binding = i;
    constants_binding.descriptorType =
        constants_dynamic_offsets_ ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                                   : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    constants_binding.descriptorCount = 1;
    constants_binding.pImmutableSamplers = nullptr;
  }
  descriptor_set_layout_bindings_constants
      [SpirvShaderTranslator::kConstantBufferSystem]
          .stageFlags =
      guest_shader_stages |
      (device_properties.tessellationShader
           ? VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT
           : 0) |
      (device_properties.geometryShader ? VK_SHADER_STAGE_GEOMETRY_BIT : 0);
  descriptor_set_layout_bindings_constants
      [SpirvShaderTranslator::kConstantBufferFloatVertex]
          .stageFlags = guest_shader_vertex_stages_;
  descriptor_set_layout_bindings_constants
      [SpirvShaderTranslator::kConstantBufferFloatPixel]
          .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
  descriptor_set_layout_bindings_constants
      [SpirvShaderTranslator::kConstantBufferBoolLoop]
          .stageFlags = guest_shader_stages;
  descriptor_set_layout_bindings_constants
      [SpirvShaderTranslator::kConstantBufferFetch]
          .stageFlags = guest_shader_stages;
  // Clip plane constants - used by vertex shader (and TES for tessellation).
  descriptor_set_layout_bindings_constants
      [SpirvShaderTranslator::kConstantBufferClipPlanes]
          .stageFlags = guest_shader_vertex_stages_;
  // Tessellation constants - used by tessellation control shader, the
  // tessellation vertex shader (for index/factor processing), and the
  // tessellation evaluation shader (domain shader, which is the translated
  // Xenos vertex shader).
  descriptor_set_layout_bindings_constants
      [SpirvShaderTranslator::kConstantBufferTessellation]
          .stageFlags = device_properties.tessellationShader
                            ? (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                               VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
                               VK_SHADER_STAGE_VERTEX_BIT)
                            : 0;
  descriptor_set_layout_create_info.bindingCount =
      uint32_t(xe::countof(descriptor_set_layout_bindings_constants));
  descriptor_set_layout_create_info.pBindings =
      descriptor_set_layout_bindings_constants;
  if (dfn.vkCreateDescriptorSetLayout(
          device, &descriptor_set_layout_create_info, nullptr,
          &descriptor_set_layout_constants_) != VK_SUCCESS) {
    XELOGE(
        "Failed to create a Vulkan descriptor set layout for guest draw "
        "constant buffers");
    return false;
  }
  // Transient: storage buffer for compute shaders.
  VkDescriptorSetLayoutBinding descriptor_set_layout_binding_transient;
  descriptor_set_layout_binding_transient.binding = 0;
  descriptor_set_layout_binding_transient.descriptorType =
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  descriptor_set_layout_binding_transient.descriptorCount = 1;
  descriptor_set_layout_binding_transient.stageFlags =
      VK_SHADER_STAGE_COMPUTE_BIT;
  descriptor_set_layout_binding_transient.pImmutableSamplers = nullptr;
  descriptor_set_layout_create_info.bindingCount = 1;
  descriptor_set_layout_create_info.pBindings =
      &descriptor_set_layout_binding_transient;
  if (dfn.vkCreateDescriptorSetLayout(
          device, &descriptor_set_layout_create_info, nullptr,
          &descriptor_set_layouts_single_transient_[size_t(
              SingleTransientDescriptorLayout::kStorageBufferCompute)]) !=
      VK_SUCCESS) {
    XELOGE(
        "Failed to create a Vulkan descriptor set layout for a storage buffer "
        "bound to the compute shader");
    return false;
  }

  shared_memory_ = std::make_unique<VulkanSharedMemory>(
      *this, *memory_, trace_writer_, guest_shader_pipeline_stages_);
  if (!shared_memory_->Initialize()) {
    XELOGE("Failed to initialize shared memory");
    return false;
  }

  primitive_processor_ = std::make_unique<VulkanPrimitiveProcessor>(
      *register_file_, *memory_, trace_writer_, *shared_memory_, *this);
  if (!primitive_processor_->Initialize()) {
    XELOGE("Failed to initialize the geometric primitive processor");
    return false;
  }

  uint32_t shared_memory_binding_count_log2 =
      SpirvShaderTranslator::GetSharedMemoryStorageBufferCountLog2(
          device_properties.maxStorageBufferRange);
  uint32_t shared_memory_binding_count = UINT32_C(1)
                                         << shared_memory_binding_count_log2;

  // Requires the transient descriptor set layouts.
  // Get draw resolution scale and clamp based on device capabilities
  uint32_t draw_resolution_scale_x, draw_resolution_scale_y;
  bool draw_resolution_scale_not_clamped =
      TextureCache::GetConfigDrawResolutionScale(draw_resolution_scale_x,
                                                 draw_resolution_scale_y);
  // Check if sparse binding is supported for resolution scaling
  bool has_sparse_binding = device_properties.sparseBinding &&
                            device_properties.sparseResidencyBuffer;
  if (!TextureCache::ClampDrawResolutionScaleToMaxSupported(
          draw_resolution_scale_x, draw_resolution_scale_y, has_sparse_binding,
          0)) {
    draw_resolution_scale_not_clamped = false;
  }
  if (!draw_resolution_scale_not_clamped) {
    XELOGW(
        "The requested draw resolution scale is not supported by the device or "
        "the emulator, reducing to {}x{}",
        draw_resolution_scale_x, draw_resolution_scale_y);
  }

  render_target_cache_ = std::make_unique<VulkanRenderTargetCache>(
      *register_file_, *memory_, trace_writer_, draw_resolution_scale_x,
      draw_resolution_scale_y, *this);
  if (!render_target_cache_->Initialize(shared_memory_binding_count)) {
    XELOGE("Failed to initialize the render target cache");
    return false;
  }

  // Shared memory and EDRAM descriptor set layout.
  bool edram_fragment_shader_interlock =
      render_target_cache_->GetPath() ==
      RenderTargetCache::Path::kPixelShaderInterlock;
  VkDescriptorSetLayoutBinding
      shared_memory_and_edram_descriptor_set_layout_bindings[3];
  shared_memory_and_edram_descriptor_set_layout_bindings[0].binding = 0;
  shared_memory_and_edram_descriptor_set_layout_bindings[0].descriptorType =
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  shared_memory_and_edram_descriptor_set_layout_bindings[0].descriptorCount =
      shared_memory_binding_count;
  shared_memory_and_edram_descriptor_set_layout_bindings[0].stageFlags =
      guest_shader_stages;
  shared_memory_and_edram_descriptor_set_layout_bindings[0].pImmutableSamplers =
      nullptr;
  VkDescriptorSetLayoutCreateInfo
      shared_memory_and_edram_descriptor_set_layout_create_info;
  shared_memory_and_edram_descriptor_set_layout_create_info.sType =
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  shared_memory_and_edram_descriptor_set_layout_create_info.pNext = nullptr;
  shared_memory_and_edram_descriptor_set_layout_create_info.flags = 0;
  shared_memory_and_edram_descriptor_set_layout_create_info.pBindings =
      shared_memory_and_edram_descriptor_set_layout_bindings;
  if (edram_fragment_shader_interlock) {
    // EDRAM.
    shared_memory_and_edram_descriptor_set_layout_bindings[1].binding = 1;
    shared_memory_and_edram_descriptor_set_layout_bindings[1].descriptorType =
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    shared_memory_and_edram_descriptor_set_layout_bindings[1].descriptorCount =
        1;
    shared_memory_and_edram_descriptor_set_layout_bindings[1].stageFlags =
        VK_SHADER_STAGE_FRAGMENT_BIT;
    shared_memory_and_edram_descriptor_set_layout_bindings[1]
        .pImmutableSamplers = nullptr;
    shared_memory_and_edram_descriptor_set_layout_create_info.bindingCount = 2;
  } else {
    shared_memory_and_edram_descriptor_set_layout_create_info.bindingCount = 1;
  }
  const bool shared_memory_texel_buffer =
      shared_memory_->texel_buffer_view() != VK_NULL_HANDLE;
  if (shared_memory_texel_buffer) {
    VkDescriptorSetLayoutBinding& texel_binding =
        shared_memory_and_edram_descriptor_set_layout_bindings
            [shared_memory_and_edram_descriptor_set_layout_create_info
                 .bindingCount++];
    texel_binding.binding = 2;
    texel_binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
    texel_binding.descriptorCount = 1;
    texel_binding.stageFlags = guest_shader_stages;
    texel_binding.pImmutableSamplers = nullptr;
  }
  if (dfn.vkCreateDescriptorSetLayout(
          device, &shared_memory_and_edram_descriptor_set_layout_create_info,
          nullptr,
          &descriptor_set_layout_shared_memory_and_edram_) != VK_SUCCESS) {
    XELOGE(
        "Failed to create a Vulkan descriptor set layout for the shared memory "
        "and the EDRAM");
    return false;
  }

  pipeline_cache_ = std::make_unique<VulkanPipelineCache>(
      *this, *register_file_, *render_target_cache_,
      guest_shader_vertex_stages_);
  if (!pipeline_cache_->Initialize()) {
    XELOGE("Failed to initialize the graphics pipeline cache");
    return false;
  }

  // Requires the transient descriptor set layouts.
  // Use the same draw resolution scale as render target cache
  texture_cache_ = VulkanTextureCache::Create(
      *register_file_, *shared_memory_, draw_resolution_scale_x,
      draw_resolution_scale_y, *this, guest_shader_pipeline_stages_);
  if (!texture_cache_) {
    XELOGE("Failed to initialize the texture cache");
    return false;
  }

  // Shared memory and EDRAM common bindings.
  VkDescriptorPoolSize descriptor_pool_sizes[2];
  descriptor_pool_sizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  descriptor_pool_sizes[0].descriptorCount =
      shared_memory_binding_count + uint32_t(edram_fragment_shader_interlock);
  descriptor_pool_sizes[1].type = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
  descriptor_pool_sizes[1].descriptorCount = 1;
  VkDescriptorPoolCreateInfo descriptor_pool_create_info;
  descriptor_pool_create_info.sType =
      VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  descriptor_pool_create_info.pNext = nullptr;
  descriptor_pool_create_info.flags = 0;
  descriptor_pool_create_info.maxSets = 1;
  descriptor_pool_create_info.poolSizeCount =
      shared_memory_texel_buffer ? 2 : 1;
  descriptor_pool_create_info.pPoolSizes = descriptor_pool_sizes;
  if (dfn.vkCreateDescriptorPool(device, &descriptor_pool_create_info, nullptr,
                                 &shared_memory_and_edram_descriptor_pool_) !=
      VK_SUCCESS) {
    XELOGE(
        "Failed to create the Vulkan descriptor pool for shared memory and "
        "EDRAM");
    return false;
  }
  VkDescriptorSetAllocateInfo descriptor_set_allocate_info;
  descriptor_set_allocate_info.sType =
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  descriptor_set_allocate_info.pNext = nullptr;
  descriptor_set_allocate_info.descriptorPool =
      shared_memory_and_edram_descriptor_pool_;
  descriptor_set_allocate_info.descriptorSetCount = 1;
  descriptor_set_allocate_info.pSetLayouts =
      &descriptor_set_layout_shared_memory_and_edram_;
  if (dfn.vkAllocateDescriptorSets(device, &descriptor_set_allocate_info,
                                   &shared_memory_and_edram_descriptor_set_) !=
      VK_SUCCESS) {
    XELOGE(
        "Failed to allocate the Vulkan descriptor set for shared memory and "
        "EDRAM");
    return false;
  }
  VkDescriptorBufferInfo
      shared_memory_descriptor_buffers_info[SharedMemory::kBufferSize /
                                            (128 << 20)];
  uint32_t shared_memory_binding_range =
      SharedMemory::kBufferSize >> shared_memory_binding_count_log2;
  for (uint32_t i = 0; i < shared_memory_binding_count; ++i) {
    VkDescriptorBufferInfo& shared_memory_descriptor_buffer_info =
        shared_memory_descriptor_buffers_info[i];
    shared_memory_descriptor_buffer_info.buffer = shared_memory_->buffer();
    shared_memory_descriptor_buffer_info.offset =
        shared_memory_binding_range * i;
    shared_memory_descriptor_buffer_info.range = shared_memory_binding_range;
  }
  VkWriteDescriptorSet write_descriptor_sets[3];
  uint32_t write_descriptor_set_count =
      1 + uint32_t(edram_fragment_shader_interlock);
  VkBufferView shared_memory_texel_buffer_view =
      shared_memory_->texel_buffer_view();
  if (shared_memory_texel_buffer) {
    VkWriteDescriptorSet& write_texel =
        write_descriptor_sets[write_descriptor_set_count++];
    write_texel.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write_texel.pNext = nullptr;
    write_texel.dstSet = shared_memory_and_edram_descriptor_set_;
    write_texel.dstBinding = 2;
    write_texel.dstArrayElement = 0;
    write_texel.descriptorCount = 1;
    write_texel.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
    write_texel.pImageInfo = nullptr;
    write_texel.pBufferInfo = nullptr;
    write_texel.pTexelBufferView = &shared_memory_texel_buffer_view;
  }
  VkWriteDescriptorSet& write_descriptor_set_shared_memory =
      write_descriptor_sets[0];
  write_descriptor_set_shared_memory.sType =
      VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  write_descriptor_set_shared_memory.pNext = nullptr;
  write_descriptor_set_shared_memory.dstSet =
      shared_memory_and_edram_descriptor_set_;
  write_descriptor_set_shared_memory.dstBinding = 0;
  write_descriptor_set_shared_memory.dstArrayElement = 0;
  write_descriptor_set_shared_memory.descriptorCount =
      shared_memory_binding_count;
  write_descriptor_set_shared_memory.descriptorType =
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  write_descriptor_set_shared_memory.pImageInfo = nullptr;
  write_descriptor_set_shared_memory.pBufferInfo =
      shared_memory_descriptor_buffers_info;
  write_descriptor_set_shared_memory.pTexelBufferView = nullptr;
  VkDescriptorBufferInfo edram_descriptor_buffer_info;
  if (edram_fragment_shader_interlock) {
    edram_descriptor_buffer_info.buffer = render_target_cache_->edram_buffer();
    edram_descriptor_buffer_info.offset = 0;
    edram_descriptor_buffer_info.range = VK_WHOLE_SIZE;
    VkWriteDescriptorSet& write_descriptor_set_edram = write_descriptor_sets[1];
    write_descriptor_set_edram.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write_descriptor_set_edram.pNext = nullptr;
    write_descriptor_set_edram.dstSet = shared_memory_and_edram_descriptor_set_;
    write_descriptor_set_edram.dstBinding = 1;
    write_descriptor_set_edram.dstArrayElement = 0;
    write_descriptor_set_edram.descriptorCount = 1;
    write_descriptor_set_edram.descriptorType =
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write_descriptor_set_edram.pImageInfo = nullptr;
    write_descriptor_set_edram.pBufferInfo = &edram_descriptor_buffer_info;
    write_descriptor_set_edram.pTexelBufferView = nullptr;
  }
  dfn.vkUpdateDescriptorSets(device, write_descriptor_set_count,
                             write_descriptor_sets, 0, nullptr);

  // Swap objects.

  // Gamma ramp, either device-local and host-visible at once, or separate
  // device-local texel buffer and host-visible upload buffer.
  gamma_ramp_256_entry_table_current_frame_ = UINT32_MAX;
  gamma_ramp_pwl_current_frame_ = UINT32_MAX;
  // Try to create a device-local host-visible buffer first, to skip copying.
  constexpr uint32_t kGammaRampSize256EntryTable = sizeof(uint32_t) * 256;
  constexpr uint32_t kGammaRampSizePWL = sizeof(uint16_t) * 2 * 3 * 128;
  constexpr uint32_t kGammaRampSize =
      kGammaRampSize256EntryTable + kGammaRampSizePWL;
  VkBufferCreateInfo gamma_ramp_host_visible_buffer_create_info;
  gamma_ramp_host_visible_buffer_create_info.sType =
      VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  gamma_ramp_host_visible_buffer_create_info.pNext = nullptr;
  gamma_ramp_host_visible_buffer_create_info.flags = 0;
  gamma_ramp_host_visible_buffer_create_info.size =
      kGammaRampSize * kMaxFramesInFlight;
  gamma_ramp_host_visible_buffer_create_info.usage =
      VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT;
  gamma_ramp_host_visible_buffer_create_info.sharingMode =
      VK_SHARING_MODE_EXCLUSIVE;
  gamma_ramp_host_visible_buffer_create_info.queueFamilyIndexCount = 0;
  gamma_ramp_host_visible_buffer_create_info.pQueueFamilyIndices = nullptr;
  if (dfn.vkCreateBuffer(device, &gamma_ramp_host_visible_buffer_create_info,
                         nullptr, &gamma_ramp_buffer_) == VK_SUCCESS) {
    bool use_gamma_ramp_host_visible_buffer = false;
    VkMemoryRequirements gamma_ramp_host_visible_buffer_memory_requirements;
    dfn.vkGetBufferMemoryRequirements(
        device, gamma_ramp_buffer_,
        &gamma_ramp_host_visible_buffer_memory_requirements);
    uint32_t gamma_ramp_host_visible_buffer_memory_types =
        gamma_ramp_host_visible_buffer_memory_requirements.memoryTypeBits &
        (vulkan_device->memory_types().device_local &
         vulkan_device->memory_types().host_visible);
    VkMemoryAllocateInfo gamma_ramp_host_visible_buffer_memory_allocate_info;
    // Prefer a host-uncached (because it's write-only) memory type, but try a
    // host-cached host-visible device-local one as well.
    if (xe::bit_scan_forward(
            gamma_ramp_host_visible_buffer_memory_types &
                ~vulkan_device->memory_types().host_cached,
            &(gamma_ramp_host_visible_buffer_memory_allocate_info
                  .memoryTypeIndex)) ||
        xe::bit_scan_forward(
            gamma_ramp_host_visible_buffer_memory_types,
            &(gamma_ramp_host_visible_buffer_memory_allocate_info
                  .memoryTypeIndex))) {
      VkMemoryAllocateInfo*
          gamma_ramp_host_visible_buffer_memory_allocate_info_last =
              &gamma_ramp_host_visible_buffer_memory_allocate_info;
      gamma_ramp_host_visible_buffer_memory_allocate_info.sType =
          VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
      gamma_ramp_host_visible_buffer_memory_allocate_info.pNext = nullptr;
      gamma_ramp_host_visible_buffer_memory_allocate_info.allocationSize =
          gamma_ramp_host_visible_buffer_memory_requirements.size;
      VkMemoryDedicatedAllocateInfo
          gamma_ramp_host_visible_buffer_memory_dedicated_allocate_info;
      if (vulkan_device->extensions().ext_1_1_KHR_dedicated_allocation) {
        gamma_ramp_host_visible_buffer_memory_allocate_info_last->pNext =
            &gamma_ramp_host_visible_buffer_memory_dedicated_allocate_info;
        gamma_ramp_host_visible_buffer_memory_allocate_info_last =
            reinterpret_cast<VkMemoryAllocateInfo*>(
                &gamma_ramp_host_visible_buffer_memory_dedicated_allocate_info);
        gamma_ramp_host_visible_buffer_memory_dedicated_allocate_info.sType =
            VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        gamma_ramp_host_visible_buffer_memory_dedicated_allocate_info.pNext =
            nullptr;
        gamma_ramp_host_visible_buffer_memory_dedicated_allocate_info.image =
            VK_NULL_HANDLE;
        gamma_ramp_host_visible_buffer_memory_dedicated_allocate_info.buffer =
            gamma_ramp_buffer_;
      }
      if (dfn.vkAllocateMemory(
              device, &gamma_ramp_host_visible_buffer_memory_allocate_info,
              nullptr, &gamma_ramp_buffer_memory_) == VK_SUCCESS) {
        if (dfn.vkBindBufferMemory(device, gamma_ramp_buffer_,
                                   gamma_ramp_buffer_memory_,
                                   0) == VK_SUCCESS) {
          if (dfn.vkMapMemory(device, gamma_ramp_buffer_memory_, 0,
                              VK_WHOLE_SIZE, 0,
                              &gamma_ramp_upload_mapping_) == VK_SUCCESS) {
            use_gamma_ramp_host_visible_buffer = true;
            gamma_ramp_upload_memory_size_ =
                gamma_ramp_host_visible_buffer_memory_allocate_info
                    .allocationSize;
            gamma_ramp_upload_memory_type_ =
                gamma_ramp_host_visible_buffer_memory_allocate_info
                    .memoryTypeIndex;
          }
        }
        if (!use_gamma_ramp_host_visible_buffer) {
          dfn.vkFreeMemory(device, gamma_ramp_buffer_memory_, nullptr);
          gamma_ramp_buffer_memory_ = VK_NULL_HANDLE;
        }
      }
    }
    if (!use_gamma_ramp_host_visible_buffer) {
      dfn.vkDestroyBuffer(device, gamma_ramp_buffer_, nullptr);
      gamma_ramp_buffer_ = VK_NULL_HANDLE;
    }
  }
  if (gamma_ramp_buffer_ == VK_NULL_HANDLE) {
    // Create separate buffers for the shader and uploading.
    if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
            vulkan_device, kGammaRampSize,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT,
            ui::vulkan::util::MemoryPurpose::kDeviceLocal, gamma_ramp_buffer_,
            gamma_ramp_buffer_memory_)) {
      XELOGE("Failed to create the gamma ramp buffer");
      return false;
    }
    if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
            vulkan_device, kGammaRampSize * kMaxFramesInFlight,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            ui::vulkan::util::MemoryPurpose::kUpload, gamma_ramp_upload_buffer_,
            gamma_ramp_upload_buffer_memory_, &gamma_ramp_upload_memory_type_,
            &gamma_ramp_upload_memory_size_)) {
      XELOGE("Failed to create the gamma ramp upload buffer");
      return false;
    }
    if (dfn.vkMapMemory(device, gamma_ramp_upload_buffer_memory_, 0,
                        VK_WHOLE_SIZE, 0,
                        &gamma_ramp_upload_mapping_) != VK_SUCCESS) {
      XELOGE("Failed to map the gamma ramp upload buffer");
      return false;
    }
  }

  // Gamma ramp buffer views.
  uint32_t gamma_ramp_frame_count =
      gamma_ramp_upload_buffer_ == VK_NULL_HANDLE ? kMaxFramesInFlight : 1;
  VkBufferViewCreateInfo gamma_ramp_buffer_view_create_info;
  gamma_ramp_buffer_view_create_info.sType =
      VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
  gamma_ramp_buffer_view_create_info.pNext = nullptr;
  gamma_ramp_buffer_view_create_info.flags = 0;
  gamma_ramp_buffer_view_create_info.buffer = gamma_ramp_buffer_;
  // 256-entry table.
  gamma_ramp_buffer_view_create_info.format =
      VK_FORMAT_A2B10G10R10_UNORM_PACK32;
  gamma_ramp_buffer_view_create_info.range = kGammaRampSize256EntryTable;
  for (uint32_t i = 0; i < gamma_ramp_frame_count; ++i) {
    gamma_ramp_buffer_view_create_info.offset = kGammaRampSize * i;
    if (dfn.vkCreateBufferView(device, &gamma_ramp_buffer_view_create_info,
                               nullptr, &gamma_ramp_buffer_views_[i * 2]) !=
        VK_SUCCESS) {
      XELOGE("Failed to create a 256-entry table gamma ramp buffer view");
      return false;
    }
  }
  // Piecewise linear.
  gamma_ramp_buffer_view_create_info.format = VK_FORMAT_R16G16_UINT;
  gamma_ramp_buffer_view_create_info.range = kGammaRampSizePWL;
  for (uint32_t i = 0; i < gamma_ramp_frame_count; ++i) {
    gamma_ramp_buffer_view_create_info.offset =
        kGammaRampSize * i + kGammaRampSize256EntryTable;
    if (dfn.vkCreateBufferView(device, &gamma_ramp_buffer_view_create_info,
                               nullptr, &gamma_ramp_buffer_views_[i * 2 + 1]) !=
        VK_SUCCESS) {
      XELOGE("Failed to create a PWL gamma ramp buffer view");
      return false;
    }
  }

  // Swap descriptor set layouts.
  VkDescriptorSetLayoutBinding swap_descriptor_set_layout_binding;
  swap_descriptor_set_layout_binding.binding = 0;
  swap_descriptor_set_layout_binding.descriptorCount = 1;
  swap_descriptor_set_layout_binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  swap_descriptor_set_layout_binding.pImmutableSamplers = nullptr;
  VkDescriptorSetLayoutCreateInfo swap_descriptor_set_layout_create_info;
  swap_descriptor_set_layout_create_info.sType =
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  swap_descriptor_set_layout_create_info.pNext = nullptr;
  swap_descriptor_set_layout_create_info.flags = 0;
  swap_descriptor_set_layout_create_info.bindingCount = 1;
  swap_descriptor_set_layout_create_info.pBindings =
      &swap_descriptor_set_layout_binding;
  swap_descriptor_set_layout_binding.descriptorType =
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
  if (dfn.vkCreateDescriptorSetLayout(
          device, &swap_descriptor_set_layout_create_info, nullptr,
          &swap_descriptor_set_layout_sampled_image_) != VK_SUCCESS) {
    XELOGE(
        "Failed to create the presentation sampled image descriptor set "
        "layout");
    return false;
  }
  swap_descriptor_set_layout_binding.descriptorType =
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
  if (dfn.vkCreateDescriptorSetLayout(
          device, &swap_descriptor_set_layout_create_info, nullptr,
          &swap_descriptor_set_layout_uniform_texel_buffer_) != VK_SUCCESS) {
    XELOGE(
        "Failed to create the presentation uniform texel buffer descriptor set "
        "layout");
    return false;
  }
  swap_descriptor_set_layout_binding.descriptorType =
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  if (dfn.vkCreateDescriptorSetLayout(
          device, &swap_descriptor_set_layout_create_info, nullptr,
          &swap_descriptor_set_layout_storage_image_) != VK_SUCCESS) {
    XELOGE(
        "Failed to create the presentation storage image descriptor set "
        "layout");
    return false;
  }
  // FXAA source descriptor set layout (combined image sampler for linear
  // filtering).
  swap_descriptor_set_layout_binding.descriptorType =
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  if (dfn.vkCreateDescriptorSetLayout(
          device, &swap_descriptor_set_layout_create_info, nullptr,
          &fxaa_source_descriptor_set_layout_) != VK_SUCCESS) {
    XELOGE("Failed to create the FXAA source descriptor set layout");
    return false;
  }

  // Swap descriptor pool.
  std::array<VkDescriptorPoolSize, 4> swap_descriptor_pool_sizes;
  VkDescriptorPoolCreateInfo swap_descriptor_pool_create_info;
  swap_descriptor_pool_create_info.sType =
      VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  swap_descriptor_pool_create_info.pNext = nullptr;
  swap_descriptor_pool_create_info.flags = 0;
  swap_descriptor_pool_create_info.maxSets = 0;
  swap_descriptor_pool_create_info.poolSizeCount = 0;
  swap_descriptor_pool_create_info.pPoolSizes =
      swap_descriptor_pool_sizes.data();
  {
    VkDescriptorPoolSize& swap_descriptor_pool_size_sampled_image =
        swap_descriptor_pool_sizes[swap_descriptor_pool_create_info
                                       .poolSizeCount++];
    swap_descriptor_pool_size_sampled_image.type =
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    // Source images.
    swap_descriptor_pool_size_sampled_image.descriptorCount =
        kMaxFramesInFlight;
    swap_descriptor_pool_create_info.maxSets += kMaxFramesInFlight;
  }
  // 256-entry table and PWL gamma ramps. If the gamma ramp buffer is
  // host-visible, for multiple frames.
  uint32_t gamma_ramp_buffer_view_count = 2 * gamma_ramp_frame_count;
  {
    VkDescriptorPoolSize& swap_descriptor_pool_size_uniform_texel_buffer =
        swap_descriptor_pool_sizes[swap_descriptor_pool_create_info
                                       .poolSizeCount++];
    swap_descriptor_pool_size_uniform_texel_buffer.type =
        VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
    swap_descriptor_pool_size_uniform_texel_buffer.descriptorCount =
        gamma_ramp_buffer_view_count;
    swap_descriptor_pool_create_info.maxSets += gamma_ramp_buffer_view_count;
  }
  // Destination storage images for compute shader output.
  // Also includes storage image for writing to FXAA source (gamma+luma output).
  {
    VkDescriptorPoolSize& swap_descriptor_pool_size_storage_image =
        swap_descriptor_pool_sizes[swap_descriptor_pool_create_info
                                       .poolSizeCount++];
    swap_descriptor_pool_size_storage_image.type =
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    swap_descriptor_pool_size_storage_image.descriptorCount =
        kMaxFramesInFlight * 2;  // dest + FXAA source storage
    swap_descriptor_pool_create_info.maxSets += kMaxFramesInFlight * 2;
  }
  // FXAA source combined image samplers.
  {
    VkDescriptorPoolSize& swap_descriptor_pool_size_combined_image_sampler =
        swap_descriptor_pool_sizes[swap_descriptor_pool_create_info
                                       .poolSizeCount++];
    swap_descriptor_pool_size_combined_image_sampler.type =
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    swap_descriptor_pool_size_combined_image_sampler.descriptorCount =
        kMaxFramesInFlight;
    swap_descriptor_pool_create_info.maxSets += kMaxFramesInFlight;
  }
  if (dfn.vkCreateDescriptorPool(device, &swap_descriptor_pool_create_info,
                                 nullptr,
                                 &swap_descriptor_pool_) != VK_SUCCESS) {
    XELOGE("Failed to create the presentation descriptor pool");
    return false;
  }

  // Swap descriptor set allocation.
  VkDescriptorSetAllocateInfo swap_descriptor_set_allocate_info;
  swap_descriptor_set_allocate_info.sType =
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  swap_descriptor_set_allocate_info.pNext = nullptr;
  swap_descriptor_set_allocate_info.descriptorPool = swap_descriptor_pool_;
  swap_descriptor_set_allocate_info.descriptorSetCount = 1;
  swap_descriptor_set_allocate_info.pSetLayouts =
      &swap_descriptor_set_layout_uniform_texel_buffer_;
  for (uint32_t i = 0; i < gamma_ramp_buffer_view_count; ++i) {
    if (dfn.vkAllocateDescriptorSets(device, &swap_descriptor_set_allocate_info,
                                     &swap_descriptors_gamma_ramp_[i]) !=
        VK_SUCCESS) {
      XELOGE("Failed to allocate the gamma ramp descriptor sets");
      return false;
    }
  }
  swap_descriptor_set_allocate_info.pSetLayouts =
      &swap_descriptor_set_layout_sampled_image_;
  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
    if (dfn.vkAllocateDescriptorSets(device, &swap_descriptor_set_allocate_info,
                                     &swap_descriptors_source_[i]) !=
        VK_SUCCESS) {
      XELOGE(
          "Failed to allocate the presentation source image descriptor sets");
      return false;
    }
  }
  swap_descriptor_set_allocate_info.pSetLayouts =
      &swap_descriptor_set_layout_storage_image_;
  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
    if (dfn.vkAllocateDescriptorSets(device, &swap_descriptor_set_allocate_info,
                                     &swap_descriptors_dest_[i]) !=
        VK_SUCCESS) {
      XELOGE(
          "Failed to allocate the presentation destination image descriptor "
          "sets");
      return false;
    }
  }
  swap_descriptor_set_allocate_info.pSetLayouts =
      &fxaa_source_descriptor_set_layout_;
  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
    if (dfn.vkAllocateDescriptorSets(device, &swap_descriptor_set_allocate_info,
                                     &fxaa_source_descriptors_[i]) !=
        VK_SUCCESS) {
      XELOGE("Failed to allocate the FXAA source image descriptor sets");
      return false;
    }
  }
  // Allocate storage image descriptor sets for writing to FXAA source.
  swap_descriptor_set_allocate_info.pSetLayouts =
      &swap_descriptor_set_layout_storage_image_;
  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
    if (dfn.vkAllocateDescriptorSets(device, &swap_descriptor_set_allocate_info,
                                     &fxaa_source_storage_descriptors_[i]) !=
        VK_SUCCESS) {
      XELOGE("Failed to allocate the FXAA source storage descriptor sets");
      return false;
    }
  }

  // Gamma ramp descriptor sets.
  VkWriteDescriptorSet gamma_ramp_write_descriptor_set;
  gamma_ramp_write_descriptor_set.sType =
      VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  gamma_ramp_write_descriptor_set.pNext = nullptr;
  gamma_ramp_write_descriptor_set.dstBinding = 0;
  gamma_ramp_write_descriptor_set.dstArrayElement = 0;
  gamma_ramp_write_descriptor_set.descriptorCount = 1;
  gamma_ramp_write_descriptor_set.descriptorType =
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
  gamma_ramp_write_descriptor_set.pImageInfo = nullptr;
  gamma_ramp_write_descriptor_set.pBufferInfo = nullptr;
  for (uint32_t i = 0; i < gamma_ramp_buffer_view_count; ++i) {
    gamma_ramp_write_descriptor_set.dstSet = swap_descriptors_gamma_ramp_[i];
    gamma_ramp_write_descriptor_set.pTexelBufferView =
        &gamma_ramp_buffer_views_[i];
    dfn.vkUpdateDescriptorSets(device, 1, &gamma_ramp_write_descriptor_set, 0,
                               nullptr);
  }

  // Gamma ramp application compute pipeline layout.
  std::array<VkDescriptorSetLayout, kSwapApplyGammaDescriptorSetCount>
      swap_apply_gamma_descriptor_set_layouts{};
  swap_apply_gamma_descriptor_set_layouts[kSwapApplyGammaDescriptorSetRamp] =
      swap_descriptor_set_layout_uniform_texel_buffer_;
  swap_apply_gamma_descriptor_set_layouts[kSwapApplyGammaDescriptorSetSource] =
      swap_descriptor_set_layout_sampled_image_;
  swap_apply_gamma_descriptor_set_layouts[kSwapApplyGammaDescriptorSetDest] =
      swap_descriptor_set_layout_storage_image_;
  VkPushConstantRange swap_apply_gamma_push_constant_range;
  swap_apply_gamma_push_constant_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  swap_apply_gamma_push_constant_range.offset = 0;
  swap_apply_gamma_push_constant_range.size = sizeof(ApplyGammaConstants);
  VkPipelineLayoutCreateInfo swap_apply_gamma_pipeline_layout_create_info;
  swap_apply_gamma_pipeline_layout_create_info.sType =
      VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  swap_apply_gamma_pipeline_layout_create_info.pNext = nullptr;
  swap_apply_gamma_pipeline_layout_create_info.flags = 0;
  swap_apply_gamma_pipeline_layout_create_info.setLayoutCount =
      uint32_t(swap_apply_gamma_descriptor_set_layouts.size());
  swap_apply_gamma_pipeline_layout_create_info.pSetLayouts =
      swap_apply_gamma_descriptor_set_layouts.data();
  swap_apply_gamma_pipeline_layout_create_info.pushConstantRangeCount = 1;
  swap_apply_gamma_pipeline_layout_create_info.pPushConstantRanges =
      &swap_apply_gamma_push_constant_range;
  if (dfn.vkCreatePipelineLayout(
          device, &swap_apply_gamma_pipeline_layout_create_info, nullptr,
          &swap_apply_gamma_pipeline_layout_) != VK_SUCCESS) {
    XELOGE("Failed to create the gamma ramp application pipeline layout");
    return false;
  }

  // Gamma ramp application compute pipelines.
  VkShaderModule swap_apply_gamma_table_shader_module =
      ui::vulkan::util::CreateShaderModule(
          vulkan_device, shaders::apply_gamma_table_cs,
          sizeof(shaders::apply_gamma_table_cs));
  VkShaderModule swap_apply_gamma_pwl_shader_module =
      ui::vulkan::util::CreateShaderModule(vulkan_device,
                                           shaders::apply_gamma_pwl_cs,
                                           sizeof(shaders::apply_gamma_pwl_cs));
  VkShaderModule swap_apply_gamma_table_fxaa_luma_shader_module =
      ui::vulkan::util::CreateShaderModule(
          vulkan_device, shaders::apply_gamma_table_fxaa_luma_cs,
          sizeof(shaders::apply_gamma_table_fxaa_luma_cs));
  VkShaderModule swap_apply_gamma_pwl_fxaa_luma_shader_module =
      ui::vulkan::util::CreateShaderModule(
          vulkan_device, shaders::apply_gamma_pwl_fxaa_luma_cs,
          sizeof(shaders::apply_gamma_pwl_fxaa_luma_cs));
  if (swap_apply_gamma_table_shader_module == VK_NULL_HANDLE ||
      swap_apply_gamma_pwl_shader_module == VK_NULL_HANDLE ||
      swap_apply_gamma_table_fxaa_luma_shader_module == VK_NULL_HANDLE ||
      swap_apply_gamma_pwl_fxaa_luma_shader_module == VK_NULL_HANDLE) {
    XELOGE(
        "Failed to create the gamma ramp application compute shader modules");
    if (swap_apply_gamma_table_shader_module != VK_NULL_HANDLE) {
      dfn.vkDestroyShaderModule(device, swap_apply_gamma_table_shader_module,
                                nullptr);
    }
    if (swap_apply_gamma_pwl_shader_module != VK_NULL_HANDLE) {
      dfn.vkDestroyShaderModule(device, swap_apply_gamma_pwl_shader_module,
                                nullptr);
    }
    if (swap_apply_gamma_table_fxaa_luma_shader_module != VK_NULL_HANDLE) {
      dfn.vkDestroyShaderModule(
          device, swap_apply_gamma_table_fxaa_luma_shader_module, nullptr);
    }
    if (swap_apply_gamma_pwl_fxaa_luma_shader_module != VK_NULL_HANDLE) {
      dfn.vkDestroyShaderModule(
          device, swap_apply_gamma_pwl_fxaa_luma_shader_module, nullptr);
    }
    return false;
  }

  VkComputePipelineCreateInfo swap_apply_gamma_pipeline_create_info;
  swap_apply_gamma_pipeline_create_info.sType =
      VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  swap_apply_gamma_pipeline_create_info.pNext = nullptr;
  swap_apply_gamma_pipeline_create_info.flags = 0;
  swap_apply_gamma_pipeline_create_info.stage.sType =
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  swap_apply_gamma_pipeline_create_info.stage.pNext = nullptr;
  swap_apply_gamma_pipeline_create_info.stage.flags = 0;
  swap_apply_gamma_pipeline_create_info.stage.stage =
      VK_SHADER_STAGE_COMPUTE_BIT;
  swap_apply_gamma_pipeline_create_info.stage.pName = "main";
  swap_apply_gamma_pipeline_create_info.stage.pSpecializationInfo = nullptr;
  swap_apply_gamma_pipeline_create_info.layout =
      swap_apply_gamma_pipeline_layout_;
  swap_apply_gamma_pipeline_create_info.basePipelineHandle = VK_NULL_HANDLE;
  swap_apply_gamma_pipeline_create_info.basePipelineIndex = -1;

  swap_apply_gamma_pipeline_create_info.stage.module =
      swap_apply_gamma_table_shader_module;
  VkResult swap_apply_gamma_pipeline_256_entry_table_create_result =
      dfn.vkCreateComputePipelines(
          device, VK_NULL_HANDLE, 1, &swap_apply_gamma_pipeline_create_info,
          nullptr, &swap_apply_gamma_256_entry_table_pipeline_);
  swap_apply_gamma_pipeline_create_info.stage.module =
      swap_apply_gamma_pwl_shader_module;
  VkResult swap_apply_gamma_pipeline_pwl_create_result =
      dfn.vkCreateComputePipelines(device, VK_NULL_HANDLE, 1,
                                   &swap_apply_gamma_pipeline_create_info,
                                   nullptr, &swap_apply_gamma_pwl_pipeline_);
  DeferredCommandBuffer::NameComputePipeline(swap_apply_gamma_pwl_pipeline_,
                                             "gamma_pwl");
  swap_apply_gamma_pipeline_create_info.stage.module =
      swap_apply_gamma_table_fxaa_luma_shader_module;
  VkResult swap_apply_gamma_pipeline_256_entry_table_fxaa_luma_create_result =
      dfn.vkCreateComputePipelines(
          device, VK_NULL_HANDLE, 1, &swap_apply_gamma_pipeline_create_info,
          nullptr, &swap_apply_gamma_256_entry_table_fxaa_luma_pipeline_);
  swap_apply_gamma_pipeline_create_info.stage.module =
      swap_apply_gamma_pwl_fxaa_luma_shader_module;
  VkResult swap_apply_gamma_pipeline_pwl_fxaa_luma_create_result =
      dfn.vkCreateComputePipelines(
          device, VK_NULL_HANDLE, 1, &swap_apply_gamma_pipeline_create_info,
          nullptr, &swap_apply_gamma_pwl_fxaa_luma_pipeline_);
  dfn.vkDestroyShaderModule(device, swap_apply_gamma_table_shader_module,
                            nullptr);
  dfn.vkDestroyShaderModule(device, swap_apply_gamma_pwl_shader_module,
                            nullptr);
  dfn.vkDestroyShaderModule(
      device, swap_apply_gamma_table_fxaa_luma_shader_module, nullptr);
  dfn.vkDestroyShaderModule(
      device, swap_apply_gamma_pwl_fxaa_luma_shader_module, nullptr);
  if (swap_apply_gamma_pipeline_256_entry_table_create_result != VK_SUCCESS ||
      swap_apply_gamma_pipeline_pwl_create_result != VK_SUCCESS ||
      swap_apply_gamma_pipeline_256_entry_table_fxaa_luma_create_result !=
          VK_SUCCESS ||
      swap_apply_gamma_pipeline_pwl_fxaa_luma_create_result != VK_SUCCESS) {
    XELOGE("Failed to create the gamma ramp application compute pipelines");
    return false;
  }

  // FXAA sampler (linear filtering, clamp to edge).
  VkSamplerCreateInfo fxaa_sampler_create_info;
  fxaa_sampler_create_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  fxaa_sampler_create_info.pNext = nullptr;
  fxaa_sampler_create_info.flags = 0;
  fxaa_sampler_create_info.magFilter = VK_FILTER_LINEAR;
  fxaa_sampler_create_info.minFilter = VK_FILTER_LINEAR;
  fxaa_sampler_create_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  fxaa_sampler_create_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  fxaa_sampler_create_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  fxaa_sampler_create_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  fxaa_sampler_create_info.mipLodBias = 0.0f;
  fxaa_sampler_create_info.anisotropyEnable = VK_FALSE;
  fxaa_sampler_create_info.maxAnisotropy = 1.0f;
  fxaa_sampler_create_info.compareEnable = VK_FALSE;
  fxaa_sampler_create_info.compareOp = VK_COMPARE_OP_NEVER;
  fxaa_sampler_create_info.minLod = 0.0f;
  fxaa_sampler_create_info.maxLod = 0.0f;
  fxaa_sampler_create_info.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
  fxaa_sampler_create_info.unnormalizedCoordinates = VK_FALSE;
  if (dfn.vkCreateSampler(device, &fxaa_sampler_create_info, nullptr,
                          &fxaa_sampler_) != VK_SUCCESS) {
    XELOGE("Failed to create the FXAA sampler");
    return false;
  }

  // FXAA pipeline layout.
  // set=0: destination storage image (rgb10_a2)
  // set=1: source combined image sampler (FXAA source with luma in alpha)
  std::array<VkDescriptorSetLayout, 2> fxaa_descriptor_set_layouts = {
      swap_descriptor_set_layout_storage_image_,
      fxaa_source_descriptor_set_layout_,
  };
  VkPushConstantRange fxaa_push_constant_range;
  fxaa_push_constant_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  fxaa_push_constant_range.offset = 0;
  fxaa_push_constant_range.size = sizeof(FxaaConstants);
  VkPipelineLayoutCreateInfo fxaa_pipeline_layout_create_info;
  fxaa_pipeline_layout_create_info.sType =
      VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  fxaa_pipeline_layout_create_info.pNext = nullptr;
  fxaa_pipeline_layout_create_info.flags = 0;
  fxaa_pipeline_layout_create_info.setLayoutCount =
      uint32_t(fxaa_descriptor_set_layouts.size());
  fxaa_pipeline_layout_create_info.pSetLayouts =
      fxaa_descriptor_set_layouts.data();
  fxaa_pipeline_layout_create_info.pushConstantRangeCount = 1;
  fxaa_pipeline_layout_create_info.pPushConstantRanges =
      &fxaa_push_constant_range;
  if (dfn.vkCreatePipelineLayout(device, &fxaa_pipeline_layout_create_info,
                                 nullptr,
                                 &fxaa_pipeline_layout_) != VK_SUCCESS) {
    XELOGE("Failed to create the FXAA pipeline layout");
    return false;
  }

  // FXAA compute pipelines.
  VkShaderModule fxaa_shader_module = ui::vulkan::util::CreateShaderModule(
      vulkan_device, shaders::fxaa_cs, sizeof(shaders::fxaa_cs));
  VkShaderModule fxaa_extreme_shader_module =
      ui::vulkan::util::CreateShaderModule(vulkan_device,
                                           shaders::fxaa_extreme_cs,
                                           sizeof(shaders::fxaa_extreme_cs));
  if (fxaa_shader_module == VK_NULL_HANDLE ||
      fxaa_extreme_shader_module == VK_NULL_HANDLE) {
    XELOGE("Failed to create the FXAA compute shader modules");
    if (fxaa_shader_module != VK_NULL_HANDLE) {
      dfn.vkDestroyShaderModule(device, fxaa_shader_module, nullptr);
    }
    if (fxaa_extreme_shader_module != VK_NULL_HANDLE) {
      dfn.vkDestroyShaderModule(device, fxaa_extreme_shader_module, nullptr);
    }
    return false;
  }

  VkComputePipelineCreateInfo fxaa_pipeline_create_info;
  fxaa_pipeline_create_info.sType =
      VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  fxaa_pipeline_create_info.pNext = nullptr;
  fxaa_pipeline_create_info.flags = 0;
  fxaa_pipeline_create_info.stage.sType =
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  fxaa_pipeline_create_info.stage.pNext = nullptr;
  fxaa_pipeline_create_info.stage.flags = 0;
  fxaa_pipeline_create_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  fxaa_pipeline_create_info.stage.pName = "main";
  fxaa_pipeline_create_info.stage.pSpecializationInfo = nullptr;
  fxaa_pipeline_create_info.layout = fxaa_pipeline_layout_;
  fxaa_pipeline_create_info.basePipelineHandle = VK_NULL_HANDLE;
  fxaa_pipeline_create_info.basePipelineIndex = -1;

  fxaa_pipeline_create_info.stage.module = fxaa_shader_module;
  VkResult fxaa_pipeline_create_result = dfn.vkCreateComputePipelines(
      device, VK_NULL_HANDLE, 1, &fxaa_pipeline_create_info, nullptr,
      &fxaa_pipeline_);
  fxaa_pipeline_create_info.stage.module = fxaa_extreme_shader_module;
  VkResult fxaa_extreme_pipeline_create_result = dfn.vkCreateComputePipelines(
      device, VK_NULL_HANDLE, 1, &fxaa_pipeline_create_info, nullptr,
      &fxaa_extreme_pipeline_);
  dfn.vkDestroyShaderModule(device, fxaa_shader_module, nullptr);
  dfn.vkDestroyShaderModule(device, fxaa_extreme_shader_module, nullptr);
  if (fxaa_pipeline_create_result != VK_SUCCESS ||
      fxaa_extreme_pipeline_create_result != VK_SUCCESS) {
    XELOGE("Failed to create the FXAA compute pipelines");
    return false;
  }

  // Resolve downscale compute shader for scaled resolution readback.
  // Descriptor set layout: binding 0 = source storage buffer,
  //                        binding 1 = destination storage buffer.
  {
    std::array<VkDescriptorSetLayoutBinding, 2> resolve_downscale_bindings;
    // Source buffer (readonly).
    resolve_downscale_bindings[0].binding = 0;
    resolve_downscale_bindings[0].descriptorType =
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    resolve_downscale_bindings[0].descriptorCount = 1;
    resolve_downscale_bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    resolve_downscale_bindings[0].pImmutableSamplers = nullptr;
    // Destination buffer (writeonly).
    resolve_downscale_bindings[1].binding = 1;
    resolve_downscale_bindings[1].descriptorType =
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    resolve_downscale_bindings[1].descriptorCount = 1;
    resolve_downscale_bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    resolve_downscale_bindings[1].pImmutableSamplers = nullptr;

    VkDescriptorSetLayoutCreateInfo resolve_downscale_set_layout_create_info;
    resolve_downscale_set_layout_create_info.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    resolve_downscale_set_layout_create_info.pNext = nullptr;
    resolve_downscale_set_layout_create_info.flags = 0;
    resolve_downscale_set_layout_create_info.bindingCount =
        uint32_t(resolve_downscale_bindings.size());
    resolve_downscale_set_layout_create_info.pBindings =
        resolve_downscale_bindings.data();
    if (dfn.vkCreateDescriptorSetLayout(
            device, &resolve_downscale_set_layout_create_info, nullptr,
            &resolve_downscale_descriptor_set_layout_) != VK_SUCCESS) {
      XELOGE("Failed to create the resolve downscale descriptor set layout");
      return false;
    }

    // Pipeline layout with push constants.
    VkPushConstantRange resolve_downscale_push_constant_range;
    resolve_downscale_push_constant_range.stageFlags =
        VK_SHADER_STAGE_COMPUTE_BIT;
    resolve_downscale_push_constant_range.offset = 0;
    resolve_downscale_push_constant_range.size =
        sizeof(ResolveDownscaleConstants);

    VkPipelineLayoutCreateInfo resolve_downscale_pipeline_layout_create_info;
    resolve_downscale_pipeline_layout_create_info.sType =
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    resolve_downscale_pipeline_layout_create_info.pNext = nullptr;
    resolve_downscale_pipeline_layout_create_info.flags = 0;
    resolve_downscale_pipeline_layout_create_info.setLayoutCount = 1;
    resolve_downscale_pipeline_layout_create_info.pSetLayouts =
        &resolve_downscale_descriptor_set_layout_;
    resolve_downscale_pipeline_layout_create_info.pushConstantRangeCount = 1;
    resolve_downscale_pipeline_layout_create_info.pPushConstantRanges =
        &resolve_downscale_push_constant_range;
    if (dfn.vkCreatePipelineLayout(
            device, &resolve_downscale_pipeline_layout_create_info, nullptr,
            &resolve_downscale_pipeline_layout_) != VK_SUCCESS) {
      XELOGE("Failed to create the resolve downscale pipeline layout");
      return false;
    }

    // Compute pipeline.
    VkShaderModule resolve_downscale_shader_module =
        ui::vulkan::util::CreateShaderModule(
            vulkan_device, shaders::resolve_downscale_cs,
            sizeof(shaders::resolve_downscale_cs));
    if (resolve_downscale_shader_module == VK_NULL_HANDLE) {
      XELOGE("Failed to create the resolve downscale shader module");
      return false;
    }

    VkComputePipelineCreateInfo resolve_downscale_pipeline_create_info;
    resolve_downscale_pipeline_create_info.sType =
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    resolve_downscale_pipeline_create_info.pNext = nullptr;
    resolve_downscale_pipeline_create_info.flags = 0;
    resolve_downscale_pipeline_create_info.stage.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    resolve_downscale_pipeline_create_info.stage.pNext = nullptr;
    resolve_downscale_pipeline_create_info.stage.flags = 0;
    resolve_downscale_pipeline_create_info.stage.stage =
        VK_SHADER_STAGE_COMPUTE_BIT;
    resolve_downscale_pipeline_create_info.stage.module =
        resolve_downscale_shader_module;
    resolve_downscale_pipeline_create_info.stage.pName = "main";
    resolve_downscale_pipeline_create_info.stage.pSpecializationInfo = nullptr;
    resolve_downscale_pipeline_create_info.layout =
        resolve_downscale_pipeline_layout_;
    resolve_downscale_pipeline_create_info.basePipelineHandle = VK_NULL_HANDLE;
    resolve_downscale_pipeline_create_info.basePipelineIndex = -1;

    VkResult resolve_downscale_pipeline_result = dfn.vkCreateComputePipelines(
        device, VK_NULL_HANDLE, 1, &resolve_downscale_pipeline_create_info,
        nullptr, &resolve_downscale_pipeline_);
    dfn.vkDestroyShaderModule(device, resolve_downscale_shader_module, nullptr);
    if (resolve_downscale_pipeline_result != VK_SUCCESS) {
      XELOGE("Failed to create the resolve downscale compute pipeline");
      return false;
    }

    // Descriptor pool chain for resolve downscale shader.
    // Uses pool chain to avoid mid-frame GPU stalls on pool exhaustion.
    // Each pool has 64 sets with 2 storage buffers each.
    VkDescriptorPoolSize resolve_downscale_pool_size;
    resolve_downscale_pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    resolve_downscale_pool_size.descriptorCount = 128;  // 64 sets * 2 buffers
    resolve_downscale_descriptor_pool_chain_ =
        std::make_unique<ui::vulkan::VulkanDescriptorPoolChain>(
            vulkan_device, 0, 64, &resolve_downscale_pool_size, 1,
            resolve_downscale_descriptor_set_layout_);
  }

  occlusion_query_resources_available_ = InitializeOcclusionQueryResources();

  // Just not to expose uninitialized memory.
  std::memset(&system_constants_, 0, sizeof(system_constants_));

  return true;
}

void VulkanCommandProcessor::ShutdownContext() {
  CloseFrameTelemetryWriter();
  AwaitAllQueueOperationsCompletion();

  ShutdownOcclusionQueryResources();

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  DestroyScratchBuffer();

  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device,
                                         swap_apply_gamma_pwl_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(
      dfn.vkDestroyPipeline, device,
      swap_apply_gamma_256_entry_table_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(
      dfn.vkDestroyPipeline, device, swap_apply_gamma_pwl_fxaa_luma_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(
      dfn.vkDestroyPipeline, device,
      swap_apply_gamma_256_entry_table_fxaa_luma_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipelineLayout, device,
                                         swap_apply_gamma_pipeline_layout_);

  // FXAA cleanup.
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device,
                                         fxaa_extreme_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device,
                                         fxaa_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipelineLayout, device,
                                         fxaa_pipeline_layout_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroySampler, device,
                                         fxaa_sampler_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyImageView, device,
                                         fxaa_source_image_view_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyImage, device,
                                         fxaa_source_image_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                         fxaa_source_memory_);
  fxaa_source_width_ = 0;
  fxaa_source_height_ = 0;
  fxaa_source_last_submission_ = 0;
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout,
                                         device,
                                         fxaa_source_descriptor_set_layout_);

  // Resolve downscale cleanup.
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device,
                                         resolve_downscale_buffer_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                         resolve_downscale_buffer_memory_);
  resolve_downscale_buffer_size_ = 0;
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipeline, device,
                                         resolve_downscale_pipeline_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyPipelineLayout, device,
                                         resolve_downscale_pipeline_layout_);
  ui::vulkan::util::DestroyAndNullHandle(
      dfn.vkDestroyDescriptorSetLayout, device,
      resolve_downscale_descriptor_set_layout_);
  resolve_downscale_descriptor_pool_chain_.reset();

  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorPool, device,
                                         swap_descriptor_pool_);

  ui::vulkan::util::DestroyAndNullHandle(
      dfn.vkDestroyDescriptorSetLayout, device,
      swap_descriptor_set_layout_storage_image_);
  ui::vulkan::util::DestroyAndNullHandle(
      dfn.vkDestroyDescriptorSetLayout, device,
      swap_descriptor_set_layout_uniform_texel_buffer_);
  ui::vulkan::util::DestroyAndNullHandle(
      dfn.vkDestroyDescriptorSetLayout, device,
      swap_descriptor_set_layout_sampled_image_);
  for (VkBufferView& gamma_ramp_buffer_view : gamma_ramp_buffer_views_) {
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBufferView, device,
                                           gamma_ramp_buffer_view);
  }
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device,
                                         gamma_ramp_upload_buffer_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                         gamma_ramp_upload_buffer_memory_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device,
                                         gamma_ramp_buffer_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                         gamma_ramp_buffer_memory_);

  // Clean up all readback buffers.
  // Deferred guest memory writes point into the readback buffers.
  memory_->FlushDeferredPhysicalMemoryWrites();
  for (auto& pair : readback_buffers_) {
    for (int i = 0; i < 2; i++) {
      if (pair.second.mapped_data[i] != nullptr) {
        dfn.vkUnmapMemory(device, pair.second.memories[i]);
      }
    }
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device,
                                           pair.second.buffers[0]);
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                           pair.second.memories[0]);
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device,
                                           pair.second.buffers[1]);
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                           pair.second.memories[1]);
  }
  readback_buffers_.clear();

  // Clean up all memexport readback buffers.
  for (auto& pair : memexport_readback_buffers_) {
    for (int i = 0; i < 2; i++) {
      if (pair.second.mapped_data[i] != nullptr) {
        dfn.vkUnmapMemory(device, pair.second.memories[i]);
      }
    }
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device,
                                           pair.second.buffers[0]);
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                           pair.second.memories[0]);
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device,
                                           pair.second.buffers[1]);
    ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                           pair.second.memories[1]);
  }
  memexport_readback_buffers_.clear();

  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device,
                                         memexport_readback_buffer_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                         memexport_readback_buffer_memory_);
  memexport_readback_buffer_size_ = 0;

  ui::vulkan::util::DestroyAndNullHandle(
      dfn.vkDestroyDescriptorPool, device,
      shared_memory_and_edram_descriptor_pool_);

  texture_cache_.reset();

  pipeline_cache_.reset();

  render_target_cache_.reset();

  primitive_processor_.reset();

  shared_memory_.reset();

  ClearTransientDescriptorPools();
  constants_dynamic_descriptor_allocator_.reset();

  for (const auto& pipeline_layout_pair : pipeline_layouts_) {
    dfn.vkDestroyPipelineLayout(
        device, pipeline_layout_pair.second.GetPipelineLayout(), nullptr);
  }
  pipeline_layouts_.clear();
  for (const auto& descriptor_set_layout_pair :
       descriptor_set_layouts_textures_) {
    dfn.vkDestroyDescriptorSetLayout(device, descriptor_set_layout_pair.second,
                                     nullptr);
  }
  descriptor_set_layouts_textures_.clear();

  ui::vulkan::util::DestroyAndNullHandle(
      dfn.vkDestroyDescriptorSetLayout, device,
      descriptor_set_layout_shared_memory_and_edram_);
  for (VkDescriptorSetLayout& descriptor_set_layout_single_transient :
       descriptor_set_layouts_single_transient_) {
    ui::vulkan::util::DestroyAndNullHandle(
        dfn.vkDestroyDescriptorSetLayout, device,
        descriptor_set_layout_single_transient);
  }
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout,
                                         device,
                                         descriptor_set_layout_constants_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyDescriptorSetLayout,
                                         device, descriptor_set_layout_empty_);

  uniform_buffer_pool_.reset();

  sparse_bind_wait_stage_mask_ = 0;
  sparse_buffer_binds_.clear();
  sparse_memory_binds_.clear();

  deferred_command_buffer_.Reset();
  for (const auto& command_buffer_pair : command_buffers_submitted_) {
    dfn.vkDestroyCommandPool(device, command_buffer_pair.second.pool, nullptr);
  }
  command_buffers_submitted_.clear();
  for (const CommandBuffer& command_buffer : command_buffers_writable_) {
    dfn.vkDestroyCommandPool(device, command_buffer.pool, nullptr);
  }
  command_buffers_writable_.clear();

  for (const auto& destroy_pair : destroy_framebuffers_) {
    dfn.vkDestroyFramebuffer(device, destroy_pair.second, nullptr);
  }
  destroy_framebuffers_.clear();
  for (const auto& destroy_pair : destroy_buffers_) {
    dfn.vkDestroyBuffer(device, destroy_pair.second, nullptr);
  }
  destroy_buffers_.clear();
  for (const auto& destroy_pair : destroy_image_views_) {
    dfn.vkDestroyImageView(device, destroy_pair.second, nullptr);
  }
  destroy_image_views_.clear();
  for (const auto& destroy_pair : destroy_images_) {
    dfn.vkDestroyImage(device, destroy_pair.second, nullptr);
  }
  destroy_images_.clear();
  for (const auto& destroy_pair : destroy_memory_) {
    dfn.vkFreeMemory(device, destroy_pair.second, nullptr);
  }
  destroy_memory_.clear();

  std::memset(closed_frame_submissions_, 0, sizeof(closed_frame_submissions_));
  frame_completed_ = 0;
  frame_current_ = 1;
  frame_open_ = false;

  for (const auto& semaphore : submissions_in_flight_semaphores_) {
    dfn.vkDestroySemaphore(device, semaphore.second, nullptr);
  }
  submissions_in_flight_semaphores_.clear();
  current_submission_wait_stage_masks_.clear();
  for (VkSemaphore semaphore : current_submission_wait_semaphores_) {
    dfn.vkDestroySemaphore(device, semaphore, nullptr);
  }
  current_submission_wait_semaphores_.clear();
  submission_open_ = false;

  for (VkSemaphore semaphore : semaphores_free_) {
    dfn.vkDestroySemaphore(device, semaphore, nullptr);
  }
  semaphores_free_.clear();

  device_lost_ = false;

  CommandProcessor::ShutdownContext();
}

void VulkanCommandProcessor::WriteRegister(uint32_t index, uint32_t value) {
  // Only shader constants are plain data. Replaying an identical scratch,
  // coherency or gamma write must still run the base class's side effects.
  // Compare raw bits so signed zero and distinct NaN payloads are preserved.
  if (((index >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
        index <= XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5) ||
       (index >= XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031 &&
        index <= XE_GPU_REG_SHADER_CONSTANT_LOOP_31)) &&
      register_file_->values[index] == value) {
    return;
  }
  CommandProcessor::WriteRegister(index, value);

  if (index >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
      index <= XE_GPU_REG_SHADER_CONSTANT_511_W) {
    if (frame_open_) {
      uint32_t float_constant_index =
          (index - XE_GPU_REG_SHADER_CONSTANT_000_X) >> 2;
      if (float_constant_index >= 256) {
        float_constant_index -= 256;
        if (current_float_constant_map_pixel_[float_constant_index >> 6] &
            (1ull << (float_constant_index & 63))) {
          current_constant_buffers_up_to_date_ &= ~(
              UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatPixel);
        }
      } else {
        if (current_float_constant_map_vertex_[float_constant_index >> 6] &
            (1ull << (float_constant_index & 63))) {
          current_constant_buffers_up_to_date_ &= ~(
              UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatVertex);
        }
      }
    }
  } else if (index >= XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031 &&
             index <= XE_GPU_REG_SHADER_CONSTANT_LOOP_31) {
    current_constant_buffers_up_to_date_ &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferBoolLoop);
  } else if (index >= XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 &&
             index <= XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5) {
    current_constant_buffers_up_to_date_ &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFetch);
    if (texture_cache_) {
      texture_cache_->TextureFetchConstantWritten(
          (index - XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0) / 6);
    }
  }
}

// PM4 constant packets normally contain whole float4s or six-word fetch
// constants. Compare all the raw words of one slot before invalidating it.
template <size_t N>
static bool WriteConstantSlot(uint32_t* dest, const uint32_t* source) {
  uint32_t words[N];
  for (size_t i = 0; i < N; ++i) {
    words[i] = xe::load_and_swap<uint32_t>(source + i);
  }
  if (std::memcmp(dest, words, sizeof(words)) == 0) {
    return false;
  }
  std::memcpy(dest, words, sizeof(words));
  return true;
}

void VulkanCommandProcessor::WriteRegistersFromMem(uint32_t start_index,
                                                   uint32_t* base,
                                                   uint32_t num_registers) {
  const uint32_t first_float = start_index - XE_GPU_REG_SHADER_CONSTANT_000_X;
  if (first_float < 512 * 4 && num_registers <= 512 * 4 - first_float &&
      !((first_float | num_registers) & 3)) {
    uint32_t* dest = register_file_->values + start_index;
    for (uint32_t i = 0; i < num_registers; i += 4) {
      if (!WriteConstantSlot<4>(dest + i, base + i) || !frame_open_) {
        continue;
      }
      const uint32_t slot = (first_float + i) >> 2;
      const bool pixel = slot >= 256;
      const auto* map = pixel ? current_float_constant_map_pixel_
                              : current_float_constant_map_vertex_;
      if (map[(slot & 255) >> 6] & (UINT64_C(1) << (slot & 63))) {
        const uint32_t buffer =
            pixel ? SpirvShaderTranslator::kConstantBufferFloatPixel
                  : SpirvShaderTranslator::kConstantBufferFloatVertex;
        current_constant_buffers_up_to_date_ &= ~(UINT32_C(1) << buffer);
      }
    }
    return;
  }
  const uint32_t first_fetch =
      start_index - XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0;
  if (first_fetch < 32 * 6 && num_registers <= 32 * 6 - first_fetch &&
      !(first_fetch % 6) && !(num_registers % 6)) {
    uint32_t* dest = register_file_->values + start_index;
    for (uint32_t i = 0; i < num_registers; i += 6) {
      if (WriteConstantSlot<6>(dest + i, base + i)) {
        current_constant_buffers_up_to_date_ &=
            ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFetch);
        if (texture_cache_) {
          texture_cache_->TextureFetchConstantWritten((first_fetch + i) / 6);
        }
      }
    }
    return;
  }
  for (uint32_t i = 0; i < num_registers; ++i) {
    uint32_t data = xe::load_and_swap<uint32_t>(base + i);
    VulkanCommandProcessor::WriteRegister(start_index + i, data);
  }
}

void VulkanCommandProcessor::WriteRegisterRangeFromRing(
    xe::RingBuffer* ring, uint32_t start_index, uint32_t num_registers) {
  // Keep wraparound, mixed ranges and registers with side effects on the
  // scalar path, including their original per-word read pointer advances.
  if (num_registers >= 4 && start_index >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
      start_index <= XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5 &&
      num_registers <=
          XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5 - start_index + 1 &&
      num_registers <= (ring->capacity() - ring->read_offset()) / 4) {
    WriteRegistersFromMem(start_index,
                          reinterpret_cast<uint32_t*>(ring->read_ptr()),
                          num_registers);
    ring->AdvanceRead(num_registers * sizeof(uint32_t));
    return;
  }
  for (uint32_t i = 0; i < num_registers; ++i) {
    WriteRegister(start_index + i, ring->ReadAndSwap<uint32_t>());
  }
}

void VulkanCommandProcessor::SparseBindBuffer(
    VkBuffer buffer, uint32_t bind_count, const VkSparseMemoryBind* binds,
    VkPipelineStageFlags wait_stage_mask) {
  if (!bind_count) {
    return;
  }
  SparseBufferBind& buffer_bind = sparse_buffer_binds_.emplace_back();
  buffer_bind.buffer = buffer;
  buffer_bind.bind_offset = sparse_memory_binds_.size();
  buffer_bind.bind_count = bind_count;
  sparse_memory_binds_.reserve(sparse_memory_binds_.size() + bind_count);
  sparse_memory_binds_.insert(sparse_memory_binds_.end(), binds,
                              binds + bind_count);
  sparse_bind_wait_stage_mask_ |= wait_stage_mask;
}

void VulkanCommandProcessor::OnGammaRamp256EntryTableValueWritten() {
  gamma_ramp_256_entry_table_current_frame_ = UINT32_MAX;
}

void VulkanCommandProcessor::OnGammaRampPWLValueWritten() {
  gamma_ramp_pwl_current_frame_ = UINT32_MAX;
}

void VulkanCommandProcessor::IssueSwap(uint32_t frontbuffer_ptr,
                                       uint32_t frontbuffer_width,
                                       uint32_t frontbuffer_height) {
  SCOPE_profile_cpu_f("gpu");
  const uint64_t swap_entry_us = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());

  ui::Presenter* presenter = graphics_system_->presenter();
  if (!presenter) {
    return;
  }

  // In case the swap command is the only one in the frame.
  if (!BeginSubmission(true)) {
    return;
  }

  // Obtaining the actual front buffer size to pass to RefreshGuestOutput,
  // resolution-scaled if it's a resolve destination, or not otherwise.
  uint32_t frontbuffer_width_scaled, frontbuffer_height_scaled;
  xenos::TextureFormat frontbuffer_format;
  VkImageView swap_texture_view = VK_NULL_HANDLE;
#if XE_PLATFORM_ANDROID
  // Live experiment-file reload (rate-limited to 2 s inside Poll).
  PollAndroidHaloExperiment();
  const AndroidHaloExperiment& android_halo_experiment =
      GetAndroidHaloExperiment();
  if (!android_halo_experiment.present_cpu_swap_texture) {
    swap_texture_view =
        render_target_cache_->RequestAndroidHaloHostSwapTexture(
            frontbuffer_width, frontbuffer_height, frontbuffer_width_scaled,
            frontbuffer_height_scaled, frontbuffer_format);
    if (swap_texture_view != VK_NULL_HANDLE) {
      // RequestSwapTexture normally advances this presentation classifier.
      AndroidHaloTickGameplayPresentCounter();
    }
  }
#endif
  if (swap_texture_view == VK_NULL_HANDLE) {
    swap_texture_view = texture_cache_->RequestSwapTexture(
        frontbuffer_ptr, frontbuffer_width_scaled, frontbuffer_height_scaled,
        frontbuffer_format);
  }
  if (swap_texture_view == VK_NULL_HANDLE) {
    return;
  }
  auto aspect = graphics_system_->GetScaledAspectRatio();

  bool guest_output_refreshed = presenter->RefreshGuestOutput(
      frontbuffer_width_scaled, frontbuffer_height_scaled, aspect.first,
      aspect.second,
      [this, frontbuffer_width_scaled, frontbuffer_height_scaled,
       frontbuffer_format, swap_texture_view](
          ui::Presenter::GuestOutputRefreshContext& context) -> bool {
        // In case the swap command is the only one in the frame.
        if (!BeginSubmission(true)) {
          return false;
        }

        auto& vulkan_context = static_cast<
            ui::vulkan::VulkanPresenter::VulkanGuestOutputRefreshContext&>(
            context);
        uint64_t guest_output_image_version = vulkan_context.image_version();

        const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
        const ui::vulkan::VulkanDevice::Functions& dfn =
            vulkan_device->functions();
        const VkDevice device = vulkan_device->device();

        uint32_t swap_frame_index =
            uint32_t(frame_current_ % kMaxFramesInFlight);

        // This is according to D3D::InitializePresentationParameters from a
        // game executable, which initializes the 256-entry table gamma ramp for
        // 8_8_8_8 output and the PWL gamma ramp for 2_10_10_10.
        // TODO(Triang3l): Choose between the table and PWL based on
        // DC_LUTA_CONTROL, support both for all formats (and also different
        // increments for PWL).
        bool use_pwl_gamma_ramp =
            frontbuffer_format == xenos::TextureFormat::k_2_10_10_10 ||
            frontbuffer_format ==
                xenos::TextureFormat::k_2_10_10_10_AS_16_16_16_16;

        SwapPostEffect swap_post_effect = GetActualSwapPostEffect();
        bool use_fxaa = swap_post_effect == SwapPostEffect::kFxaa ||
                        swap_post_effect == SwapPostEffect::kFxaaExtreme;

        if (use_fxaa) {
          // Make sure the texture of the correct size is available for FXAA.
          if (fxaa_source_image_ != VK_NULL_HANDLE &&
              (fxaa_source_width_ != frontbuffer_width_scaled ||
               fxaa_source_height_ != frontbuffer_height_scaled)) {
            // Need to resize the FXAA source texture.
            if (GetCompletedSubmission() < fxaa_source_last_submission_) {
              // Still in use - defer destruction.
              destroy_memory_.emplace_back(fxaa_source_last_submission_,
                                           fxaa_source_memory_);
              destroy_images_.emplace_back(fxaa_source_last_submission_,
                                           fxaa_source_image_);
              destroy_image_views_.emplace_back(fxaa_source_last_submission_,
                                                fxaa_source_image_view_);
            } else {
              dfn.vkDestroyImageView(device, fxaa_source_image_view_, nullptr);
              dfn.vkDestroyImage(device, fxaa_source_image_, nullptr);
              dfn.vkFreeMemory(device, fxaa_source_memory_, nullptr);
            }
            fxaa_source_image_ = VK_NULL_HANDLE;
            fxaa_source_image_view_ = VK_NULL_HANDLE;
            fxaa_source_memory_ = VK_NULL_HANDLE;
            fxaa_source_width_ = 0;
            fxaa_source_height_ = 0;
            fxaa_source_last_submission_ = 0;
          }
          if (fxaa_source_image_ == VK_NULL_HANDLE) {
            // Create the FXAA source texture.
            VkImageCreateInfo fxaa_source_image_create_info;
            fxaa_source_image_create_info.sType =
                VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            fxaa_source_image_create_info.pNext = nullptr;
            fxaa_source_image_create_info.flags = 0;
            fxaa_source_image_create_info.imageType = VK_IMAGE_TYPE_2D;
            fxaa_source_image_create_info.format = kFxaaSourceFormat;
            fxaa_source_image_create_info.extent.width =
                frontbuffer_width_scaled;
            fxaa_source_image_create_info.extent.height =
                frontbuffer_height_scaled;
            fxaa_source_image_create_info.extent.depth = 1;
            fxaa_source_image_create_info.mipLevels = 1;
            fxaa_source_image_create_info.arrayLayers = 1;
            fxaa_source_image_create_info.samples = VK_SAMPLE_COUNT_1_BIT;
            fxaa_source_image_create_info.tiling = VK_IMAGE_TILING_OPTIMAL;
            fxaa_source_image_create_info.usage =
                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            fxaa_source_image_create_info.sharingMode =
                VK_SHARING_MODE_EXCLUSIVE;
            fxaa_source_image_create_info.queueFamilyIndexCount = 0;
            fxaa_source_image_create_info.pQueueFamilyIndices = nullptr;
            fxaa_source_image_create_info.initialLayout =
                VK_IMAGE_LAYOUT_UNDEFINED;
            if (dfn.vkCreateImage(device, &fxaa_source_image_create_info,
                                  nullptr, &fxaa_source_image_) != VK_SUCCESS) {
              XELOGE("Failed to create the FXAA source image");
              use_fxaa = false;
            } else {
              VkMemoryRequirements fxaa_source_memory_requirements;
              dfn.vkGetImageMemoryRequirements(
                  device, fxaa_source_image_, &fxaa_source_memory_requirements);
              VkMemoryAllocateInfo fxaa_source_memory_allocate_info;
              fxaa_source_memory_allocate_info.sType =
                  VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
              fxaa_source_memory_allocate_info.pNext = nullptr;
              fxaa_source_memory_allocate_info.allocationSize =
                  fxaa_source_memory_requirements.size;
              fxaa_source_memory_allocate_info.memoryTypeIndex =
                  ui::vulkan::util::ChooseMemoryType(
                      vulkan_device->memory_types(),
                      fxaa_source_memory_requirements.memoryTypeBits,
                      ui::vulkan::util::MemoryPurpose::kDeviceLocal);
              if (fxaa_source_memory_allocate_info.memoryTypeIndex ==
                      UINT32_MAX ||
                  dfn.vkAllocateMemory(
                      device, &fxaa_source_memory_allocate_info, nullptr,
                      &fxaa_source_memory_) != VK_SUCCESS) {
                XELOGE("Failed to allocate FXAA source image memory");
                dfn.vkDestroyImage(device, fxaa_source_image_, nullptr);
                fxaa_source_image_ = VK_NULL_HANDLE;
                use_fxaa = false;
              } else if (dfn.vkBindImageMemory(device, fxaa_source_image_,
                                               fxaa_source_memory_,
                                               0) != VK_SUCCESS) {
                XELOGE("Failed to bind FXAA source image memory");
                dfn.vkFreeMemory(device, fxaa_source_memory_, nullptr);
                fxaa_source_memory_ = VK_NULL_HANDLE;
                dfn.vkDestroyImage(device, fxaa_source_image_, nullptr);
                fxaa_source_image_ = VK_NULL_HANDLE;
                use_fxaa = false;
              } else {
                VkImageViewCreateInfo fxaa_source_image_view_create_info;
                fxaa_source_image_view_create_info.sType =
                    VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                fxaa_source_image_view_create_info.pNext = nullptr;
                fxaa_source_image_view_create_info.flags = 0;
                fxaa_source_image_view_create_info.image = fxaa_source_image_;
                fxaa_source_image_view_create_info.viewType =
                    VK_IMAGE_VIEW_TYPE_2D;
                fxaa_source_image_view_create_info.format = kFxaaSourceFormat;
                fxaa_source_image_view_create_info.components.r =
                    VK_COMPONENT_SWIZZLE_IDENTITY;
                fxaa_source_image_view_create_info.components.g =
                    VK_COMPONENT_SWIZZLE_IDENTITY;
                fxaa_source_image_view_create_info.components.b =
                    VK_COMPONENT_SWIZZLE_IDENTITY;
                fxaa_source_image_view_create_info.components.a =
                    VK_COMPONENT_SWIZZLE_IDENTITY;
                fxaa_source_image_view_create_info.subresourceRange.aspectMask =
                    VK_IMAGE_ASPECT_COLOR_BIT;
                fxaa_source_image_view_create_info.subresourceRange
                    .baseMipLevel = 0;
                fxaa_source_image_view_create_info.subresourceRange.levelCount =
                    1;
                fxaa_source_image_view_create_info.subresourceRange
                    .baseArrayLayer = 0;
                fxaa_source_image_view_create_info.subresourceRange.layerCount =
                    1;
                if (dfn.vkCreateImageView(
                        device, &fxaa_source_image_view_create_info, nullptr,
                        &fxaa_source_image_view_) != VK_SUCCESS) {
                  XELOGE("Failed to create the FXAA source image view");
                  dfn.vkFreeMemory(device, fxaa_source_memory_, nullptr);
                  fxaa_source_memory_ = VK_NULL_HANDLE;
                  dfn.vkDestroyImage(device, fxaa_source_image_, nullptr);
                  fxaa_source_image_ = VK_NULL_HANDLE;
                  use_fxaa = false;
                } else {
                  fxaa_source_width_ = frontbuffer_width_scaled;
                  fxaa_source_height_ = frontbuffer_height_scaled;
                }
              }
            }
          }
        }

        // FXAA can result in more than 8 bits of precision.
        context.SetIs8bpc(!use_pwl_gamma_ramp && !use_fxaa);

        // Update the gamma ramp if it's out of date.
        uint32_t& gamma_ramp_frame_index_ref =
            use_pwl_gamma_ramp ? gamma_ramp_pwl_current_frame_
                               : gamma_ramp_256_entry_table_current_frame_;
        if (gamma_ramp_frame_index_ref == UINT32_MAX) {
          constexpr uint32_t kGammaRampSize256EntryTable =
              sizeof(uint32_t) * 256;
          constexpr uint32_t kGammaRampSizePWL = sizeof(uint16_t) * 2 * 3 * 128;
          constexpr uint32_t kGammaRampSize =
              kGammaRampSize256EntryTable + kGammaRampSizePWL;
          uint32_t gamma_ramp_offset_in_frame =
              use_pwl_gamma_ramp ? kGammaRampSize256EntryTable : 0;
          uint32_t gamma_ramp_upload_offset =
              kGammaRampSize * swap_frame_index + gamma_ramp_offset_in_frame;
          uint32_t gamma_ramp_size = use_pwl_gamma_ramp
                                         ? kGammaRampSizePWL
                                         : kGammaRampSize256EntryTable;
          void* gamma_ramp_frame_upload =
              reinterpret_cast<uint8_t*>(gamma_ramp_upload_mapping_) +
              gamma_ramp_upload_offset;
          if (std::endian::native != std::endian::little &&
              use_pwl_gamma_ramp) {
            // R16G16 is first R16, where the shader expects the base, and
            // second G16, where the delta should be, but gamma_ramp_pwl_rgb()
            // is an array of 32-bit DC_LUT_PWL_DATA registers - swap 16 bits in
            // each 32.
            auto gamma_ramp_pwl_upload =
                reinterpret_cast<reg::DC_LUT_PWL_DATA*>(
                    gamma_ramp_frame_upload);
            const reg::DC_LUT_PWL_DATA* gamma_ramp_pwl = gamma_ramp_pwl_rgb();
            for (size_t i = 0; i < 128 * 3; ++i) {
              reg::DC_LUT_PWL_DATA& gamma_ramp_pwl_upload_entry =
                  gamma_ramp_pwl_upload[i];
              reg::DC_LUT_PWL_DATA gamma_ramp_pwl_entry = gamma_ramp_pwl[i];
              gamma_ramp_pwl_upload_entry.base = gamma_ramp_pwl_entry.delta;
              gamma_ramp_pwl_upload_entry.delta = gamma_ramp_pwl_entry.base;
            }
          } else {
            std::memcpy(
                gamma_ramp_frame_upload,
                use_pwl_gamma_ramp
                    ? static_cast<const void*>(gamma_ramp_pwl_rgb())
                    : static_cast<const void*>(gamma_ramp_256_entry_table()),
                gamma_ramp_size);
          }
          bool gamma_ramp_has_upload_buffer =
              gamma_ramp_upload_buffer_memory_ != VK_NULL_HANDLE;
          ui::vulkan::util::FlushMappedMemoryRange(
              vulkan_device,
              gamma_ramp_has_upload_buffer ? gamma_ramp_upload_buffer_memory_
                                           : gamma_ramp_buffer_memory_,
              gamma_ramp_upload_memory_type_, gamma_ramp_upload_offset,
              gamma_ramp_upload_memory_size_, gamma_ramp_size);
          if (gamma_ramp_has_upload_buffer) {
            // Copy from the host-visible buffer to the device-local one.
            PushBufferMemoryBarrier(
                gamma_ramp_buffer_, gamma_ramp_offset_in_frame, gamma_ramp_size,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_READ_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_QUEUE_FAMILY_IGNORED,
                VK_QUEUE_FAMILY_IGNORED, false);
            SubmitBarriers(true);
            InsertDebugMarker("Gamma Ramp Upload: %u bytes",
                              static_cast<uint32_t>(gamma_ramp_size));
            VkBufferCopy gamma_ramp_buffer_copy;
            gamma_ramp_buffer_copy.srcOffset = gamma_ramp_upload_offset;
            gamma_ramp_buffer_copy.dstOffset = gamma_ramp_offset_in_frame;
            gamma_ramp_buffer_copy.size = gamma_ramp_size;
            deferred_command_buffer_.CmdVkCopyBuffer(gamma_ramp_upload_buffer_,
                                                     gamma_ramp_buffer_, 1,
                                                     &gamma_ramp_buffer_copy);
            PushBufferMemoryBarrier(
                gamma_ramp_buffer_, gamma_ramp_offset_in_frame, gamma_ramp_size,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, false);
          }
          // The device-local, but not host-visible, gamma ramp buffer doesn't
          // have per-frame sets of gamma ramps.
          gamma_ramp_frame_index_ref =
              gamma_ramp_has_upload_buffer ? 0 : swap_frame_index;
        }

        // Track FXAA source texture submission.
        if (use_fxaa) {
          fxaa_source_last_submission_ = GetCurrentSubmission();
        }

        // Determine the destination image for gamma application.
        // If FXAA is enabled, gamma writes to the FXAA source texture.
        // Otherwise, it writes directly to the guest output.
        VkImage apply_gamma_dest_image =
            use_fxaa ? fxaa_source_image_ : vulkan_context.image();
        VkImageView apply_gamma_dest_image_view =
            use_fxaa ? fxaa_source_image_view_ : vulkan_context.image_view();

        // Transition destination image for compute shader storage image write.
        if (use_fxaa) {
          // FXAA source - transition from undefined (we'll be overwriting).
          PushImageMemoryBarrier(apply_gamma_dest_image,
                                 ui::vulkan::util::InitializeSubresourceRange(),
                                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                 VK_ACCESS_SHADER_WRITE_BIT,
                                 VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_GENERAL);
        } else if (vulkan_context.image_ever_written_previously()) {
          // Guest output - insert a barrier after the last presenter's usage.
          // Will be overwriting all the contents, so oldLayout can be
          // UNDEFINED.
          PushImageMemoryBarrier(
              apply_gamma_dest_image,
              ui::vulkan::util::InitializeSubresourceRange(),
              ui::vulkan::VulkanPresenter::kGuestOutputInternalStageMask,
              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
              ui::vulkan::VulkanPresenter::kGuestOutputInternalAccessMask,
              VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
              VK_IMAGE_LAYOUT_GENERAL);
        } else {
          // Guest output - first write to the image, just transition.
          PushImageMemoryBarrier(apply_gamma_dest_image,
                                 ui::vulkan::util::InitializeSubresourceRange(),
                                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                 VK_ACCESS_SHADER_WRITE_BIT,
                                 VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_GENERAL);
        }

        // End the current render pass before inserting barriers.
        SubmitBarriers(true);

        PushDebugMarker("Apply Gamma Ramp: %s%s",
                        use_pwl_gamma_ramp ? "PWL" : "256-entry table",
                        use_fxaa ? " (with FXAA luma)" : "");

        // Select the appropriate gamma pipeline.
        VkPipeline gamma_pipeline;
        if (use_pwl_gamma_ramp) {
          gamma_pipeline = use_fxaa ? swap_apply_gamma_pwl_fxaa_luma_pipeline_
                                    : swap_apply_gamma_pwl_pipeline_;
        } else {
          gamma_pipeline =
              use_fxaa ? swap_apply_gamma_256_entry_table_fxaa_luma_pipeline_
                       : swap_apply_gamma_256_entry_table_pipeline_;
        }
        deferred_command_buffer_.CmdVkBindPipeline(
            VK_PIPELINE_BIND_POINT_COMPUTE, gamma_pipeline);

        // Update the source descriptor set with the swap texture.
        VkDescriptorSet swap_descriptor_source =
            swap_descriptors_source_[swap_frame_index];
        VkDescriptorImageInfo swap_descriptor_source_image_info;
        swap_descriptor_source_image_info.sampler = VK_NULL_HANDLE;
        swap_descriptor_source_image_info.imageView = swap_texture_view;
        swap_descriptor_source_image_info.imageLayout =
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkWriteDescriptorSet swap_descriptor_source_write;
        swap_descriptor_source_write.sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        swap_descriptor_source_write.pNext = nullptr;
        swap_descriptor_source_write.dstSet = swap_descriptor_source;
        swap_descriptor_source_write.dstBinding = 0;
        swap_descriptor_source_write.dstArrayElement = 0;
        swap_descriptor_source_write.descriptorCount = 1;
        swap_descriptor_source_write.descriptorType =
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        swap_descriptor_source_write.pImageInfo =
            &swap_descriptor_source_image_info;
        swap_descriptor_source_write.pBufferInfo = nullptr;
        swap_descriptor_source_write.pTexelBufferView = nullptr;

        // Update the destination descriptor set with the destination image.
        // When FXAA is enabled, use a separate descriptor set for writing to
        // FXAA source to avoid the issue where both passes would use the same
        // descriptor set (which gets updated twice before submission).
        VkDescriptorSet swap_descriptor_dest =
            use_fxaa ? fxaa_source_storage_descriptors_[swap_frame_index]
                     : swap_descriptors_dest_[swap_frame_index];
        VkDescriptorImageInfo swap_descriptor_dest_image_info;
        swap_descriptor_dest_image_info.sampler = VK_NULL_HANDLE;
        swap_descriptor_dest_image_info.imageView = apply_gamma_dest_image_view;
        swap_descriptor_dest_image_info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkWriteDescriptorSet swap_descriptor_dest_write;
        swap_descriptor_dest_write.sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        swap_descriptor_dest_write.pNext = nullptr;
        swap_descriptor_dest_write.dstSet = swap_descriptor_dest;
        swap_descriptor_dest_write.dstBinding = 0;
        swap_descriptor_dest_write.dstArrayElement = 0;
        swap_descriptor_dest_write.descriptorCount = 1;
        swap_descriptor_dest_write.descriptorType =
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        swap_descriptor_dest_write.pImageInfo =
            &swap_descriptor_dest_image_info;
        swap_descriptor_dest_write.pBufferInfo = nullptr;
        swap_descriptor_dest_write.pTexelBufferView = nullptr;

        std::array<VkWriteDescriptorSet, 2> swap_descriptor_writes = {
            swap_descriptor_source_write, swap_descriptor_dest_write};
        dfn.vkUpdateDescriptorSets(device,
                                   uint32_t(swap_descriptor_writes.size()),
                                   swap_descriptor_writes.data(), 0, nullptr);

        // Set push constants.
        ApplyGammaConstants apply_gamma_constants;
        apply_gamma_constants.size[0] = frontbuffer_width_scaled;
        apply_gamma_constants.size[1] = frontbuffer_height_scaled;
        deferred_command_buffer_.CmdVkPushConstants(
            swap_apply_gamma_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
            sizeof(apply_gamma_constants), &apply_gamma_constants);

        // Bind descriptor sets.
        std::array<VkDescriptorSet, kSwapApplyGammaDescriptorSetCount>
            swap_descriptor_sets{};
        swap_descriptor_sets[kSwapApplyGammaDescriptorSetRamp] =
            swap_descriptors_gamma_ramp_[2 * gamma_ramp_frame_index_ref +
                                         uint32_t(use_pwl_gamma_ramp)];
        swap_descriptor_sets[kSwapApplyGammaDescriptorSetSource] =
            swap_descriptor_source;
        swap_descriptor_sets[kSwapApplyGammaDescriptorSetDest] =
            swap_descriptor_dest;
        // TODO(Triang3l): Red / blue swap without imageViewFormatSwizzle.
        deferred_command_buffer_.CmdVkBindDescriptorSets(
            VK_PIPELINE_BIND_POINT_COMPUTE, swap_apply_gamma_pipeline_layout_,
            0, uint32_t(swap_descriptor_sets.size()),
            swap_descriptor_sets.data(), 0, nullptr);

        // Dispatch compute shader. Local size is 16x8.
        uint32_t group_count_x = (frontbuffer_width_scaled + 15) / 16;
        uint32_t group_count_y = (frontbuffer_height_scaled + 7) / 8;
        deferred_command_buffer_.CmdVkDispatch(group_count_x, group_count_y, 1);

        PopDebugMarker();

        // Apply FXAA if enabled.
        if (use_fxaa) {
          PushDebugMarker("FXAA: %s",
                          swap_post_effect == SwapPostEffect::kFxaaExtreme
                              ? "Extreme"
                              : "Standard");

          // Transition FXAA source from storage image write to sampled read.
          // Transition guest output to storage image write.
          PushImageMemoryBarrier(
              fxaa_source_image_,
              ui::vulkan::util::InitializeSubresourceRange(),
              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
              VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
          if (vulkan_context.image_ever_written_previously()) {
            PushImageMemoryBarrier(
                vulkan_context.image(),
                ui::vulkan::util::InitializeSubresourceRange(),
                ui::vulkan::VulkanPresenter::kGuestOutputInternalStageMask,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                ui::vulkan::VulkanPresenter::kGuestOutputInternalAccessMask,
                VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL);
          } else {
            PushImageMemoryBarrier(
                vulkan_context.image(),
                ui::vulkan::util::InitializeSubresourceRange(),
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL);
          }
          SubmitBarriers(true);

          // Bind FXAA pipeline.
          deferred_command_buffer_.CmdVkBindPipeline(
              VK_PIPELINE_BIND_POINT_COMPUTE,
              swap_post_effect == SwapPostEffect::kFxaaExtreme
                  ? fxaa_extreme_pipeline_
                  : fxaa_pipeline_);

          // Update FXAA source descriptor (combined image sampler).
          VkDescriptorSet fxaa_source_descriptor =
              fxaa_source_descriptors_[swap_frame_index];
          VkDescriptorImageInfo fxaa_source_descriptor_image_info;
          fxaa_source_descriptor_image_info.sampler = fxaa_sampler_;
          fxaa_source_descriptor_image_info.imageView = fxaa_source_image_view_;
          fxaa_source_descriptor_image_info.imageLayout =
              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
          VkWriteDescriptorSet fxaa_source_descriptor_write;
          fxaa_source_descriptor_write.sType =
              VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
          fxaa_source_descriptor_write.pNext = nullptr;
          fxaa_source_descriptor_write.dstSet = fxaa_source_descriptor;
          fxaa_source_descriptor_write.dstBinding = 0;
          fxaa_source_descriptor_write.dstArrayElement = 0;
          fxaa_source_descriptor_write.descriptorCount = 1;
          fxaa_source_descriptor_write.descriptorType =
              VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
          fxaa_source_descriptor_write.pImageInfo =
              &fxaa_source_descriptor_image_info;
          fxaa_source_descriptor_write.pBufferInfo = nullptr;
          fxaa_source_descriptor_write.pTexelBufferView = nullptr;

          // Update FXAA destination descriptor (guest output image).
          VkDescriptorSet fxaa_dest_descriptor =
              swap_descriptors_dest_[swap_frame_index];
          VkDescriptorImageInfo fxaa_dest_descriptor_image_info;
          fxaa_dest_descriptor_image_info.sampler = VK_NULL_HANDLE;
          fxaa_dest_descriptor_image_info.imageView =
              vulkan_context.image_view();
          fxaa_dest_descriptor_image_info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
          VkWriteDescriptorSet fxaa_dest_descriptor_write;
          fxaa_dest_descriptor_write.sType =
              VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
          fxaa_dest_descriptor_write.pNext = nullptr;
          fxaa_dest_descriptor_write.dstSet = fxaa_dest_descriptor;
          fxaa_dest_descriptor_write.dstBinding = 0;
          fxaa_dest_descriptor_write.dstArrayElement = 0;
          fxaa_dest_descriptor_write.descriptorCount = 1;
          fxaa_dest_descriptor_write.descriptorType =
              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
          fxaa_dest_descriptor_write.pImageInfo =
              &fxaa_dest_descriptor_image_info;
          fxaa_dest_descriptor_write.pBufferInfo = nullptr;
          fxaa_dest_descriptor_write.pTexelBufferView = nullptr;

          std::array<VkWriteDescriptorSet, 2> fxaa_descriptor_writes = {
              fxaa_source_descriptor_write, fxaa_dest_descriptor_write};
          dfn.vkUpdateDescriptorSets(device,
                                     uint32_t(fxaa_descriptor_writes.size()),
                                     fxaa_descriptor_writes.data(), 0, nullptr);

          // Set FXAA push constants.
          FxaaConstants fxaa_constants;
          fxaa_constants.size[0] = frontbuffer_width_scaled;
          fxaa_constants.size[1] = frontbuffer_height_scaled;
          fxaa_constants.size_inv[0] =
              1.0f / static_cast<float>(frontbuffer_width_scaled);
          fxaa_constants.size_inv[1] =
              1.0f / static_cast<float>(frontbuffer_height_scaled);
          deferred_command_buffer_.CmdVkPushConstants(
              fxaa_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
              sizeof(fxaa_constants), &fxaa_constants);

          // Bind FXAA descriptor sets.
          std::array<VkDescriptorSet, 2> fxaa_descriptor_sets = {
              fxaa_dest_descriptor, fxaa_source_descriptor};
          deferred_command_buffer_.CmdVkBindDescriptorSets(
              VK_PIPELINE_BIND_POINT_COMPUTE, fxaa_pipeline_layout_, 0,
              uint32_t(fxaa_descriptor_sets.size()),
              fxaa_descriptor_sets.data(), 0, nullptr);

          // Dispatch FXAA compute shader.
          deferred_command_buffer_.CmdVkDispatch(group_count_x, group_count_y,
                                                 1);

          PopDebugMarker();
        }

        // Insert the release barrier - transition from GENERAL to the
        // presenter's expected layout.
        PushImageMemoryBarrier(
            vulkan_context.image(),
            ui::vulkan::util::InitializeSubresourceRange(),
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            ui::vulkan::VulkanPresenter::kGuestOutputInternalStageMask,
            VK_ACCESS_SHADER_WRITE_BIT,
            ui::vulkan::VulkanPresenter::kGuestOutputInternalAccessMask,
            VK_IMAGE_LAYOUT_GENERAL,
            ui::vulkan::VulkanPresenter::kGuestOutputInternalLayout);

        // Need to submit all the commands before giving the image back to the
        // presenter so it can submit its own commands for displaying it to the
        // queue, and also need to submit the release barrier.
        EndSubmission(true);
        return true;
      });

  if (guest_output_refreshed) {
    g_android_guest_frame_count.fetch_add(1, std::memory_order_relaxed);
    GraphicsSystem::NotifyGuestFramePresented();
    pipeline_cache_->EndPostRestoreWarmup();
  }
  const uint64_t swap_after_present_us = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
  const double swap_cpu_ms =
      swap_after_present_us > swap_entry_us
          ? double(swap_after_present_us - swap_entry_us) / 1000.0
          : 0.0;
  if (cvars::halo_android_diagnostics || cvars::odin_sim_pacing) {
    UpdateOdinSimLiveStatsAndPacing(guest_output_refreshed);
  }
  if (!cvars::frame_telemetry_path.empty()) {
    const uint64_t telem_now_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
    VulkanPipelineCache::CreationStats pstats;
    if (pipeline_cache_) {
      pstats = pipeline_cache_->GetCreationStats();
    }
#if XE_PLATFORM_ANDROID
    const uint64_t telem_kgsl_mb = android_kgsl_usage_ >> 20;
    static uint32_t telem_cached_mhz = 0;
    static uint64_t telem_mhz_tick = 0;
    if ((telem_mhz_tick++ % 10) == 0) {
      telem_cached_mhz = ReadAndroidKgslGpuClockMhz();
    }
    const uint32_t telem_gpu_mhz = telem_cached_mhz;
#else
    const uint64_t telem_kgsl_mb = 0;
    const uint32_t telem_gpu_mhz = 0;
#endif
    const auto live_stats = GetOdinSimLiveStats();
    RecordPerSwapFrameTelemetry(
        telem_now_us, xe::Clock::QueryHostUptimeMillis(), swap_cpu_ms,
        guest_output_refreshed, GraphicsSystem::GetActiveReplayFrame(),
        static_cast<uint32_t>(pstats.null_handles),
        static_cast<uint32_t>(pstats.queued + pstats.busy), telem_kgsl_mb,
        telem_gpu_mhz, live_stats.predicted_odin_gpu_ms);
  }
  if (cvars::halo_android_diagnostics) {
    static uint32_t android_swap_total = 0;
    static uint32_t android_swap_refreshed_total = 0;
    static uint32_t android_swap_last_total = 0;
    static uint32_t android_swap_last_refreshed = 0;
    static uint64_t android_swap_last_summary_ms = 0;
    static uint64_t android_swap_prev_frame_us = 0;
    static double android_swap_prev_frame_ms = 0.0;
    static double android_swap_max_frame_ms = 0.0;
    static std::vector<double> android_swap_frame_ms_window;
    static std::vector<double> android_swap_jitter_ms_window;
    static uint32_t android_swap_missing_pipe_frames = 0;

    ++android_swap_total;
    if (guest_output_refreshed) {
      ++android_swap_refreshed_total;
    }
    if (pipeline_cache_) {
      const auto pcur = pipeline_cache_->GetCreationStats();
      if (pcur.null_handles > 0 || pcur.queued > 0 || pcur.busy > 0) {
        ++android_swap_missing_pipe_frames;
      }
    }

    uint64_t now_ms = xe::Clock::QueryHostUptimeMillis();
    const uint64_t now_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
    if (android_swap_prev_frame_us && now_us > android_swap_prev_frame_us) {
      const double frame_ms =
          double(now_us - android_swap_prev_frame_us) / 1000.0;
      if (frame_ms > android_swap_max_frame_ms) {
        android_swap_max_frame_ms = frame_ms;
      }
      android_swap_frame_ms_window.push_back(frame_ms);
      if (android_swap_prev_frame_ms > 0.0) {
        android_swap_jitter_ms_window.push_back(
            std::fabs(frame_ms - android_swap_prev_frame_ms));
      }
      android_swap_prev_frame_ms = frame_ms;
    }
    android_swap_prev_frame_us = now_us;
    uint32_t summary_interval_ms = cvars::halo_android_gpu_summary_ms
                                       ? cvars::halo_android_gpu_summary_ms
                                       : 5000;
    if (!android_swap_last_summary_ms) {
      android_swap_last_summary_ms = now_ms;
      android_swap_last_total = android_swap_total;
      android_swap_last_refreshed = android_swap_refreshed_total;
      android_swap_max_frame_ms = 0.0;
      android_swap_frame_ms_window.clear();
      android_swap_jitter_ms_window.clear();
      android_swap_missing_pipe_frames = 0;
    } else if (now_ms - android_swap_last_summary_ms >= summary_interval_ms) {
      uint32_t delta_swaps = android_swap_total - android_swap_last_total;
      uint32_t delta_refreshed =
          android_swap_refreshed_total - android_swap_last_refreshed;
      uint64_t dt_ms = now_ms - android_swap_last_summary_ms;
      double dt_seconds = dt_ms ? static_cast<double>(dt_ms) / 1000.0 : 1.0;
      VulkanPipelineCache::CreationStats pipeline_stats;
      if (pipeline_cache_) {
        pipeline_stats = pipeline_cache_->GetCreationStats();
      }
      const int64_t replay_frame = GraphicsSystem::GetActiveReplayFrame();
      const double max_frame_ms = android_swap_max_frame_ms;
      android_swap_max_frame_ms = 0.0;
#if XE_PLATFORM_ANDROID
      const uint64_t kgsl_mb = android_kgsl_usage_ >> 20;
      const uint32_t gpu_mhz = ReadAndroidKgslGpuClockMhz();
#else
      const uint64_t kgsl_mb = 0;
      const uint32_t gpu_mhz = 0;
#endif
      XELOGI(
          "HaloReach SwapSummary dt_ms={} swaps={} (+{}) refreshed={} (+{}) "
          "swap_fps={:.1f} refresh_fps={:.1f} max_frame_ms={:.1f} "
          "replay_frame={} kgsl_mb={} gpu_mhz={} frontbuffer={}x{} format={} "
          "refreshed_last={} pipelines live={} placeholders={} null={} "
          "queued={} busy={} deferred={} warming={}",
          dt_ms, android_swap_total, delta_swaps, android_swap_refreshed_total,
          delta_refreshed, delta_swaps / dt_seconds,
          delta_refreshed / dt_seconds, max_frame_ms, replay_frame, kgsl_mb,
          gpu_mhz, frontbuffer_width_scaled, frontbuffer_height_scaled,
          uint32_t(frontbuffer_format), uint32_t(guest_output_refreshed),
          pipeline_stats.live, pipeline_stats.placeholders,
          pipeline_stats.null_handles, pipeline_stats.queued,
          pipeline_stats.busy, pipeline_stats.deferred,
          pipeline_stats.warmup_remaining);
      {
        static uint64_t last_fp_draws = 0;
        static uint64_t last_fp_coarse = 0;
        const DeferredCommandBuffer::WorkStats& fp_work =
            DeferredCommandBuffer::work_stats();
        const uint64_t fp_d_draws = fp_work.draws - last_fp_draws;
        const uint64_t fp_d_coarse = fp_work.coarse_draws - last_fp_coarse;
        last_fp_draws = fp_work.draws;
        last_fp_coarse = fp_work.coarse_draws;
        const double coarse_pct =
            fp_d_draws ? (100.0 * double(fp_d_coarse) / double(fp_d_draws))
                       : 0.0;
        uint32_t smooth_cnt = 0, stut50 = 0, stut67 = 0, stut100 = 0;
        for (double f : android_swap_frame_ms_window) {
          if (f >= 28.3 && f <= 38.3) ++smooth_cnt;
          if (f > 50.0) ++stut50;
          if (f > 66.7) ++stut67;
          if (f > 100.0) ++stut100;
        }
        std::sort(android_swap_frame_ms_window.begin(),
                  android_swap_frame_ms_window.end());
        std::sort(android_swap_jitter_ms_window.begin(),
                  android_swap_jitter_ms_window.end());
        const double p50 = PercentileSorted(android_swap_frame_ms_window, 50.0);
        const double p95 = PercentileSorted(android_swap_frame_ms_window, 95.0);
        const double p99 = PercentileSorted(android_swap_frame_ms_window, 99.0);
        const double jp50 =
            PercentileSorted(android_swap_jitter_ms_window, 50.0);
        const double jp95 =
            PercentileSorted(android_swap_jitter_ms_window, 95.0);
        const double low1_fps = p99 > 0.1 ? (1000.0 / p99) : 0.0;
        const double smooth_pct =
            android_swap_frame_ms_window.empty()
                ? 0.0
                : (100.0 * double(smooth_cnt) /
                   double(android_swap_frame_ms_window.size()));
        XELOGI(
            "HaloReach FramePacing n={} p50_ms={:.1f} p95_ms={:.1f} "
            "p99_ms={:.1f} max_ms={:.1f} low1_fps={:.1f} jitter_p50={:.1f} "
            "jitter_p95={:.1f} smooth_pct={:.1f} stut50={} stut67={} "
            "stut100={} coarse_pct={:.1f} missing_pipe_frames={}",
            android_swap_frame_ms_window.size(), p50, p95, p99, max_frame_ms,
            low1_fps, jp50, jp95, smooth_pct, stut50, stut67, stut100,
            coarse_pct, android_swap_missing_pipe_frames);
        android_swap_frame_ms_window.clear();
        android_swap_jitter_ms_window.clear();
        android_swap_missing_pipe_frames = 0;
      }
      {
        static DeferredCommandBuffer::WorkStats last_work;
        const DeferredCommandBuffer::WorkStats& work =
            DeferredCommandBuffer::work_stats();
        double per_swap = delta_swaps ? 1.0 / delta_swaps : 0.0;
        {
          static uint64_t last_registered = 0, last_provided = 0,
                          last_calls = 0;
          uint64_t registered = memory_->deferred_bytes_registered.load();
          uint64_t provided = memory_->deferred_bytes_provided.load();
          uint64_t calls = memory_->deferred_provide_calls.load();
          XELOGI(
              "HaloReach DeferredReadback per_swap registered_kb={:.0f} "
              "provided_kb={:.0f} provide_faults={:.1f} armed_pages={} "
              "skipped_pages={} av_reads={} av_writes={}",
              (registered - last_registered) * per_swap / 1024.0,
              (provided - last_provided) * per_swap / 1024.0,
              (calls - last_calls) * per_swap,
              memory_->deferred_pages_armed.load(),
              memory_->deferred_pages_skipped.load(),
              memory_->access_violation_reads.load(),
              memory_->access_violation_writes.load());
          last_registered = registered;
          last_provided = provided;
          last_calls = calls;
        }
        XELOGI(
            "HaloReach GpuWork per_swap render_passes={:.1f} rp_mpix={:.1f} "
            "draws={:.1f} dispatches={:.1f} barriers={:.1f} copies={:.1f} "
            "clears={:.1f} hoisted_uploads={:.1f} draw_use skip={:.1f} "
            "raw={:.1f} waw_or_war={:.1f} other={:.1f} readback "
            "copies={:.1f} kb={:.0f} skip={:.1f} ({:.0f} kb) waits={:.2f} "
            "memexport draws={:.1f} "
            "discard={:.1f} kverts={:.1f} coarse_draws={:.1f} "
            "indexed_draws={:.1f} index_binds={:.1f} "
            "texture_writes={:.1f} texture_revisits={:.1f} "
            "uploads={:.1f} uploaded_kib={:.0f} large_upload_kib={:.0f} "
            "verified_uploads={:.1f} verified_kib={:.0f} "
            "coarse_eligible={:.1f}",
            (work.render_passes - last_work.render_passes) * per_swap,
            (work.render_pass_pixels - last_work.render_pass_pixels) *
                per_swap / 1e6,
            (work.draws - last_work.draws) * per_swap,
            (work.dispatches - last_work.dispatches) * per_swap,
            (work.barriers - last_work.barriers) * per_swap,
            (work.copies - last_work.copies) * per_swap,
            (work.clears - last_work.clears) * per_swap,
            (work.hoisted_uploads - last_work.hoisted_uploads) * per_swap,
            (work.draw_use_skipped - last_work.draw_use_skipped) * per_swap,
            (work.draw_use_raw - last_work.draw_use_raw) * per_swap,
            (work.draw_use_war - last_work.draw_use_war) * per_swap,
            (work.draw_use_ineligible - last_work.draw_use_ineligible) *
                per_swap,
            (work.readback_copies - last_work.readback_copies) * per_swap,
            (work.readback_bytes - last_work.readback_bytes) * per_swap /
                1024.0,
            (work.readback_gpu_copies_skipped -
             last_work.readback_gpu_copies_skipped) *
                per_swap,
            (work.readback_gpu_bytes_skipped -
             last_work.readback_gpu_bytes_skipped) *
                per_swap / 1024.0,
            (work.readback_waits - last_work.readback_waits) * per_swap,
            (work.memexport_draws - last_work.memexport_draws) * per_swap,
            (work.memexport_discard_draws - last_work.memexport_discard_draws) *
                per_swap,
            (work.memexport_vertices - last_work.memexport_vertices) *
                per_swap / 1000.0,
            (work.coarse_draws - last_work.coarse_draws) * per_swap,
            (work.indexed_draws - last_work.indexed_draws) * per_swap,
            (work.index_buffer_binds - last_work.index_buffer_binds) * per_swap,
            (work.texture_sets_written - last_work.texture_sets_written) *
                per_swap,
            (work.texture_sets_revisited - last_work.texture_sets_revisited) *
                per_swap,
            (work.upload_regions - last_work.upload_regions) * per_swap,
            (work.upload_bytes - last_work.upload_bytes) * per_swap / 1024.0,
            (work.large_upload_bytes - last_work.large_upload_bytes) *
                per_swap / 1024.0,
            (shared_memory_->verified_uploads() -
             android_last_verified_uploads_) *
                per_swap,
            (shared_memory_->verified_upload_bytes() -
             android_last_verified_upload_bytes_) *
                per_swap / 1024.0,
            (work.coarse_eligible_draws - last_work.coarse_eligible_draws) *
                per_swap);
        android_last_verified_uploads_ = shared_memory_->verified_uploads();
        android_last_verified_upload_bytes_ =
            shared_memory_->verified_upload_bytes();
        if (cvars::vulkan_render_pass_load_elision ||
            cvars::vulkan_debug_force_load_dont_care) {
          XELOGI(
              "HaloReach LoadElision per_swap elided={:.1f} rejected={:.1f} "
              "forced={:.1f}",
              (work.load_elided - last_work.load_elided) * per_swap,
              (work.load_elision_rejected - last_work.load_elision_rejected) *
                  per_swap,
              (work.load_forced - last_work.load_forced) * per_swap);
        }
        if (cvars::vulkan_gpu_timing || cvars::rt_transfer_skip_clean_copy) {
          static RenderTargetCache::CleanCopySkipCounts last_skip_counts;
          const RenderTargetCache::CleanCopySkipCounts& skip_counts =
              RenderTargetCache::clean_copy_skip_counts();
          XELOGI(
              "HaloReach GpuXferSkip per_swap skipped={:.1f} tiles={:.1f} "
              "blocked_depth={:.1f} blocked_stencil={:.1f} "
              "blocked_color={:.1f} blocked_other={:.1f}",
              double(skip_counts.skipped - last_skip_counts.skipped) *
                  per_swap,
              double(skip_counts.skipped_tiles -
                     last_skip_counts.skipped_tiles) *
                  per_swap,
              double(skip_counts.blocked_depth -
                     last_skip_counts.blocked_depth) *
                  per_swap,
              double(skip_counts.blocked_stencil -
                     last_skip_counts.blocked_stencil) *
                  per_swap,
              double(skip_counts.blocked_color -
                     last_skip_counts.blocked_color) *
                  per_swap,
              double(skip_counts.blocked_other -
                     last_skip_counts.blocked_other) *
                  per_swap);
          last_skip_counts = skip_counts;
        }
        last_work = work;
        static DeferredCommandBuffer::GpuTiming last_timing;
        const DeferredCommandBuffer::GpuTiming& timing =
            DeferredCommandBuffer::gpu_timing();
        if (timing.submissions != last_timing.submissions ||
            timing.dropped != last_timing.dropped) {
          std::string buckets;
          static const char* const kBucketNames[] = {"0", "1", "2-5",
                                                     "6-20", "21-100", "100+"};
          for (size_t i = 0; i < DeferredCommandBuffer::kGpuTimingBuckets;
               ++i) {
            buckets += fmt::format(
                " d{}={:.1f}ms/{:.0f}", kBucketNames[i],
                (timing.bucket_ms[i] - last_timing.bucket_ms[i]) * per_swap,
                (timing.bucket_passes[i] - last_timing.bucket_passes[i]) *
                    per_swap);
          }
          XELOGI(
              "HaloReach GpuTime per_swap total={:.1f}ms glue={:.1f}ms "
              "(dispatch={:.1f}ms/{:.0f} copy={:.1f}ms/{:.0f}) "
              "submissions={:.2f} dropped={:.2f} passes(ms/count):{}",
              (timing.total_ms - last_timing.total_ms) * per_swap,
              (timing.glue_ms - last_timing.glue_ms) * per_swap,
              (timing.dispatch_ms - last_timing.dispatch_ms) * per_swap,
              double(timing.dispatches - last_timing.dispatches) * per_swap,
              (timing.copy_ms - last_timing.copy_ms) * per_swap,
              double(timing.copies - last_timing.copies) * per_swap,
              (timing.submissions - last_timing.submissions) * per_swap,
              double(timing.dropped - last_timing.dropped) * per_swap,
              buckets);
          last_timing = timing;
          // Top compute pipelines by GPU time since the last summary.
          static std::unordered_map<VkPipeline,
                                    DeferredCommandBuffer::DispatchTiming>
              last_dispatch;
          std::vector<std::pair<double, VkPipeline>> dispatch_sorted;
          for (const auto& entry : DeferredCommandBuffer::dispatch_timing()) {
            double ms = entry.second.ms - last_dispatch[entry.first].ms;
            if (ms > 0.0) {
              dispatch_sorted.emplace_back(ms, entry.first);
            }
          }
          std::sort(dispatch_sorted.begin(), dispatch_sorted.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; });
          std::string dispatch_text;
          for (size_t i = 0; i < std::min(dispatch_sorted.size(), size_t(8));
               ++i) {
            VkPipeline pipeline = dispatch_sorted[i].second;
            auto name_it =
                DeferredCommandBuffer::compute_pipeline_names().find(pipeline);
            uint64_t count =
                DeferredCommandBuffer::dispatch_timing()[pipeline].count -
                last_dispatch[pipeline].count;
            dispatch_text += fmt::format(
                " {}={:.2f}ms/{:.1f}",
                name_it != DeferredCommandBuffer::compute_pipeline_names().end()
                    ? name_it->second
                    : fmt::format("{:X}", uint64_t(pipeline)),
                dispatch_sorted[i].first * per_swap, double(count) * per_swap);
          }
          last_dispatch = DeferredCommandBuffer::dispatch_timing();
          XELOGI("HaloReach GpuDispatch per_swap:{}", dispatch_text);
          static std::unordered_map<std::string,
                                    DeferredCommandBuffer::DispatchTiming>
              last_pass;
          std::vector<std::pair<double, std::string>> pass_sorted;
          for (const auto& entry : DeferredCommandBuffer::pass_timing()) {
            double ms = entry.second.ms - last_pass[entry.first].ms;
            if (ms > 0.0) {
              pass_sorted.emplace_back(ms, entry.first);
            }
          }
          std::sort(pass_sorted.begin(), pass_sorted.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; });
          for (size_t i = 0; i < std::min(pass_sorted.size(), size_t(30));
               ++i) {
            const auto& now = DeferredCommandBuffer::pass_timing()[pass_sorted[i].second];
            const auto& before = last_pass[pass_sorted[i].second];
            XELOGI("HaloReach GpuPass {:.2f}ms count={:.1f} draws={:.1f} {}",
                   pass_sorted[i].first * per_swap,
                   double(now.count - before.count) * per_swap,
                   double(now.draws - before.draws) * per_swap,
                   pass_sorted[i].second);
          }
          last_pass = DeferredCommandBuffer::pass_timing();
          // Passes by what they were begun for.
          static DeferredCommandBuffer::CategoryTiming last_category
              [size_t(DeferredCommandBuffer::TimedPassCategory::kCount)];
          const DeferredCommandBuffer::CategoryTiming* category =
              DeferredCommandBuffer::category_timing();
          auto category_ms = [&](DeferredCommandBuffer::TimedPassCategory c) {
            return (category[size_t(c)].ms - last_category[size_t(c)].ms) *
                   per_swap;
          };
          auto category_passes =
              [&](DeferredCommandBuffer::TimedPassCategory c) {
                return double(category[size_t(c)].passes -
                              last_category[size_t(c)].passes) *
                       per_swap;
              };
          XELOGI(
              "HaloReach GpuCat per_swap guest={:.2f}ms/{:.1f} "
              "transfer={:.2f}ms/{:.1f} other={:.2f}ms/{:.1f}",
              category_ms(DeferredCommandBuffer::TimedPassCategory::kGuest),
              category_passes(DeferredCommandBuffer::TimedPassCategory::kGuest),
              category_ms(DeferredCommandBuffer::TimedPassCategory::kTransfer),
              category_passes(
                  DeferredCommandBuffer::TimedPassCategory::kTransfer),
              category_ms(DeferredCommandBuffer::TimedPassCategory::kOther),
              category_passes(
                  DeferredCommandBuffer::TimedPassCategory::kOther));
          {
            // The transfer category is the passes begun for transfers, but
            // guest draws using the same render pass and framebuffer continue
            // in them - split the passes that only contain transfer draws
            // from the ones shared with guest draws.
            const DeferredCommandBuffer::CategoryTiming& transfer_now =
                category[size_t(
                    DeferredCommandBuffer::TimedPassCategory::kTransfer)];
            const DeferredCommandBuffer::CategoryTiming& transfer_before =
                last_category[size_t(
                    DeferredCommandBuffer::TimedPassCategory::kTransfer)];
            double shared_ms =
                (transfer_now.shared_ms - transfer_before.shared_ms) * per_swap;
            double shared_passes = double(transfer_now.shared_passes -
                                          transfer_before.shared_passes) *
                                   per_swap;
            double all_ms = (transfer_now.ms - transfer_before.ms) * per_swap;
            double all_passes =
                double(transfer_now.passes - transfer_before.passes) *
                per_swap;
            double all_draws =
                double(transfer_now.draws - transfer_before.draws) * per_swap;
            double transfer_draws = double(transfer_now.transfer_draws -
                                           transfer_before.transfer_draws) *
                                    per_swap;
            XELOGI(
                "HaloReach GpuXferSplit per_swap transfer_only={:.2f}ms/{:.1f} "
                "shared_with_guest_draws={:.2f}ms/{:.1f} "
                "transfer_draws={:.1f} guest_draws_in_transfer_passes={:.1f}",
                all_ms - shared_ms, all_passes - shared_passes, shared_ms,
                shared_passes, transfer_draws, all_draws - transfer_draws);
          }
          std::copy(category,
                    category + size_t(DeferredCommandBuffer::TimedPassCategory::
                                          kCount),
                    last_category);
          static DeferredCommandBuffer::TransferClassCounts last_class_counts;
          const DeferredCommandBuffer::TransferClassCounts& class_counts =
              DeferredCommandBuffer::transfer_class_counts();
          std::string class_drawn, class_skipped;
          for (size_t i = 0; i < DeferredCommandBuffer::kTransferClassCount;
               ++i) {
            const char* separator = i ? "," : "";
            class_drawn += fmt::format(
                "{}{:.1f}", separator,
                double(class_counts.drawn[i] - last_class_counts.drawn[i]) *
                    per_swap);
            class_skipped += fmt::format(
                "{}{:.1f}", separator,
                double(class_counts.skipped[i] -
                       last_class_counts.skipped[i]) *
                    per_swap);
          }
          XELOGI("HaloReach GpuXferClass per_swap drawn={} skipped={}",
                 class_drawn, class_skipped);
          last_class_counts = class_counts;
          // Top transfer pass signatures by GPU time.
          static std::unordered_map<uint64_t,
                                    DeferredCommandBuffer::TransferTiming>
              last_transfer;
          std::vector<std::pair<double, uint64_t>> transfer_sorted;
          for (const auto& entry : DeferredCommandBuffer::transfer_timing()) {
            double ms = entry.second.ms - last_transfer[entry.first].ms;
            if (ms > 0.0) {
              transfer_sorted.emplace_back(ms, entry.first);
            }
          }
          std::sort(transfer_sorted.begin(), transfer_sorted.end(),
                    [](const auto& a, const auto& b) {
                      return a.first > b.first;
                    });
          auto timed_rt_text = [](uint32_t packed) {
            DeferredCommandBuffer::TimedRenderTarget rt =
                DeferredCommandBuffer::UnpackTimedRenderTarget(packed);
            if (!rt.valid) {
              return std::string("none");
            }
            return fmt::format("{}{}_msaa{}_p{}_b{}", rt.is_depth ? 'd' : 'c',
                               rt.resource_format, rt.msaa_samples,
                               rt.pitch_tiles_at_32bpp, rt.base_tiles);
          };
          for (size_t i = 0; i < std::min(transfer_sorted.size(), size_t(20));
               ++i) {
            uint64_t signature = transfer_sorted[i].second;
            const auto& now =
                DeferredCommandBuffer::transfer_timing()[signature];
            const auto& before = last_transfer[signature];
            // draws includes the guest draws recorded into the passes begun
            // for the transfers (shared passes) - xfer_draws are only the
            // transfer draws.
            XELOGI(
                "HaloReach GpuXfer {:.2f}ms count={:.1f} draws={:.1f} "
                "mpix={:.2f} src={} -> dst={} xfer_draws={:.1f} "
                "shared={:.2f}ms/{:.1f}",
                transfer_sorted[i].first * per_swap,
                double(now.passes - before.passes) * per_swap,
                double(now.draws - before.draws) * per_swap,
                double(now.pixels - before.pixels) * per_swap / 1e6,
                timed_rt_text(uint32_t(signature >> 32)),
                timed_rt_text(uint32_t(signature)),
                double(now.transfer_draws - before.transfer_draws) * per_swap,
                (now.shared_ms - before.shared_ms) * per_swap,
                double(now.shared_passes - before.shared_passes) * per_swap);
          }
          last_transfer = DeferredCommandBuffer::transfer_timing();
          // Top single-draw guest passes by GPU time.
          using SoloDrawKey = DeferredCommandBuffer::SoloDrawKey;
          static std::unordered_map<SoloDrawKey,
                                    DeferredCommandBuffer::DispatchTiming,
                                    SoloDrawKey::Hasher>
              last_solo;
          std::vector<std::pair<double, SoloDrawKey>> solo_sorted;
          for (const auto& entry : DeferredCommandBuffer::solo_draw_timing()) {
            double ms = entry.second.ms - last_solo[entry.first].ms;
            if (ms > 0.0) {
              solo_sorted.emplace_back(ms, entry.first);
            }
          }
          std::sort(solo_sorted.begin(), solo_sorted.end(),
                    [](const auto& a, const auto& b) {
                      return a.first > b.first;
                    });
          for (size_t i = 0; i < std::min(solo_sorted.size(), size_t(20));
               ++i) {
            const SoloDrawKey& key = solo_sorted[i].second;
            const auto& now = DeferredCommandBuffer::solo_draw_timing()[key];
            const auto& before = last_solo[key];
            XELOGI("HaloReach GpuSolo {:.2f}ms count={:.1f} ps={:016X} "
                   "vs={:016X} {}x{}",
                   solo_sorted[i].first * per_swap,
                   double(now.count - before.count) * per_swap, key.ps_hash,
                   key.vs_hash, key.width, key.height);
          }
          last_solo = DeferredCommandBuffer::solo_draw_timing();
        }
#if XE_PLATFORM_ANDROID
        if (cvars::vulkan_log_render_pass_breaks) {
          LogRenderPassBreakCensus(delta_swaps);
          LogRenderPassBreakCensus(delta_swaps, 1);
        }
#endif
      }
#if XE_PLATFORM_ANDROID
      if (pipeline_cache_ &&
          GetAndroidHaloExperiment().log_pipeline_key_census) {
        pipeline_cache_->LogPipelineKeyCensus("swap");
      }
      // Attribute GPU memory per category every summary interval, not only
      // when a pressure limit fires, so growth curves exist for post-mortem
      // analysis even if the device dies before any limit is reached.
      {
        VulkanTextureCache::AllocatorMemoryUsage texture_allocator_usage;
        if (texture_cache_) {
          texture_allocator_usage = texture_cache_->GetAllocatorMemoryUsage();
        }
        uint64_t texture_payload_usage =
            texture_cache_ ? texture_cache_->GetTotalHostMemoryUsage() : 0;
        uint64_t readback_memory_usage = memexport_readback_buffer_size_;
        for (const auto& pair : readback_buffers_) {
          readback_memory_usage +=
              uint64_t(pair.second.sizes[0]) + uint64_t(pair.second.sizes[1]);
        }
        for (const auto& pair : memexport_readback_buffers_) {
          readback_memory_usage +=
              uint64_t(pair.second.sizes[0]) + uint64_t(pair.second.sizes[1]);
        }
        uint64_t host_rss_bytes = 0;
        std::ifstream statm_file("/proc/self/statm");
        if (statm_file) {
          uint64_t total_pages = 0, resident_pages = 0;
          if (statm_file >> total_pages >> resident_pages) {
            host_rss_bytes =
                resident_pages * uint64_t(sysconf(_SC_PAGESIZE));
          }
        }
        const uint64_t mb_round = UINT64_C(1) << 20;
        XELOGI(
            "HaloReach MemSummary host_rss={} MB kgsl={} MB "
            "tex_payload={} MB (hard {} MB) vma_blocks={} MB vma_allocs={} MB "
            "({} blocks {} allocs) vma_heap={} MB rt={} MB rt_upload={} MB "
            "uniform={} MB prim_upload={} MB shared_upload={} MB "
            "sparse_shared={} MB/{} allocs scratch={} MB readback={} MB/{} "
            "keys",
            (host_rss_bytes + mb_round - 1) >> 20,
            (ReadAndroidKgslProcessMemoryUsage() + mb_round - 1) >> 20,
            (texture_payload_usage + mb_round - 1) >> 20,
            texture_cache_ ? texture_cache_->GetHostMemoryHardLimitMB() : 0,
            (uint64_t(texture_allocator_usage.block_bytes) + mb_round - 1) >>
                20,
            (uint64_t(texture_allocator_usage.allocation_bytes) + mb_round -
             1) >>
                20,
            texture_allocator_usage.block_count,
            texture_allocator_usage.allocation_count,
            (uint64_t(texture_allocator_usage.heap_usage_bytes) + mb_round -
             1) >>
                20,
            (uint64_t(render_target_cache_
                          ? render_target_cache_
                                ->render_target_memory_usage_bytes()
                          : 0) +
             mb_round - 1) >>
                20,
            (uint64_t(render_target_cache_
                          ? render_target_cache_->transfer_upload_memory_usage()
                          : 0) +
             mb_round - 1) >>
                20,
            (uint64_t(uniform_buffer_pool_
                          ? uniform_buffer_pool_->GetMemoryUsage()
                          : 0) +
             mb_round - 1) >>
                20,
            (uint64_t(primitive_processor_
                          ? primitive_processor_->upload_buffer_memory_usage()
                          : 0) +
             mb_round - 1) >>
                20,
            (uint64_t(shared_memory_
                          ? shared_memory_->upload_buffer_memory_usage()
                          : 0) +
             mb_round - 1) >>
                20,
            (uint64_t(shared_memory_
                          ? shared_memory_->host_gpu_memory_sparse_used_bytes()
                          : 0) +
             mb_round - 1) >>
                20,
            shared_memory_
                ? shared_memory_->host_gpu_memory_sparse_allocation_count()
                : 0,
            (uint64_t(scratch_buffer_size_) + mb_round - 1) >> 20,
            (readback_memory_usage + mb_round - 1) >> 20,
            readback_buffers_.size() + memexport_readback_buffers_.size() +
                size_t(memexport_readback_buffer_ != VK_NULL_HANDLE));
      }
#endif  // XE_PLATFORM_ANDROID
      android_swap_last_summary_ms = now_ms;
      android_swap_last_total = android_swap_total;
      android_swap_last_refreshed = android_swap_refreshed_total;
    }
  }

#if XE_PLATFORM_ANDROID
  if (cvars::halo_android_diagnostics &&
      cvars::halo_android_gpu_frame_dumps && guest_output_refreshed) {
    static uint32_t android_guest_output_frame_index = 0;
    uint32_t diagnostic_frame_index = ++android_guest_output_frame_index;
    if (ShouldDumpAndroidGuestOutputFrame(diagnostic_frame_index)) {
      XELOGI(
          "Android GPU diagnostic frame {}: frontbuffer={}x{} format={} "
          "guest_capture=enabled",
          diagnostic_frame_index, frontbuffer_width_scaled,
          frontbuffer_height_scaled, uint32_t(frontbuffer_format));
      DumpAndroidGuestOutputFrame(diagnostic_frame_index, frontbuffer_format,
                                  *presenter);
    }
  }
#endif  // XE_PLATFORM_ANDROID

  // End the frame even if did not present for any reason (the image refresher
  // was not called), to prevent leaking per-frame resources.
  EndSubmission(true);
}

void VulkanCommandProcessor::OnPrimaryBufferEnd() {
  if (cvars::submit_on_primary_buffer_end && submission_open_ &&
      !scratch_buffer_used_ && !active_occlusion_query_.valid &&
      CanEndSubmissionImmediately()) {
    EndSubmission(false);
  }
}

bool VulkanCommandProcessor::PushBufferMemoryBarrier(
    VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size,
    VkPipelineStageFlags src_stage_mask, VkPipelineStageFlags dst_stage_mask,
    VkAccessFlags src_access_mask, VkAccessFlags dst_access_mask,
    uint32_t src_queue_family_index, uint32_t dst_queue_family_index,
    bool skip_if_equal) {
  if (skip_if_equal && src_stage_mask == dst_stage_mask &&
      src_access_mask == dst_access_mask &&
      src_queue_family_index == dst_queue_family_index) {
    return false;
  }
#if XE_PLATFORM_ANDROID
  if (cvars::vulkan_log_render_pass_breaks && in_render_pass_) {
    RecordRenderPassBreak(1);
  }
#endif

  // Separate different barriers for overlapping buffer ranges into different
  // pipeline barrier commands.
  for (const VkBufferMemoryBarrier& other_buffer_memory_barrier :
       pending_barriers_buffer_memory_barriers_) {
    if (other_buffer_memory_barrier.buffer != buffer ||
        (size != VK_WHOLE_SIZE &&
         offset + size <= other_buffer_memory_barrier.offset) ||
        (other_buffer_memory_barrier.size != VK_WHOLE_SIZE &&
         other_buffer_memory_barrier.offset +
                 other_buffer_memory_barrier.size <=
             offset)) {
      continue;
    }
    if (other_buffer_memory_barrier.offset == offset &&
        other_buffer_memory_barrier.size == size &&
        other_buffer_memory_barrier.srcAccessMask == src_access_mask &&
        other_buffer_memory_barrier.dstAccessMask == dst_access_mask &&
        other_buffer_memory_barrier.srcQueueFamilyIndex ==
            src_queue_family_index &&
        other_buffer_memory_barrier.dstQueueFamilyIndex ==
            dst_queue_family_index) {
      // The barrier is already pending.
      current_pending_barrier_.src_stage_mask |= src_stage_mask;
      current_pending_barrier_.dst_stage_mask |= dst_stage_mask;
      return true;
    }
    SplitPendingBarrier();
    break;
  }

  current_pending_barrier_.src_stage_mask |= src_stage_mask;
  current_pending_barrier_.dst_stage_mask |= dst_stage_mask;
  VkBufferMemoryBarrier& buffer_memory_barrier =
      pending_barriers_buffer_memory_barriers_.emplace_back();
  buffer_memory_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
  buffer_memory_barrier.pNext = nullptr;
  buffer_memory_barrier.srcAccessMask = src_access_mask;
  buffer_memory_barrier.dstAccessMask = dst_access_mask;
  buffer_memory_barrier.srcQueueFamilyIndex = src_queue_family_index;
  buffer_memory_barrier.dstQueueFamilyIndex = dst_queue_family_index;
  buffer_memory_barrier.buffer = buffer;
  buffer_memory_barrier.offset = offset;
  buffer_memory_barrier.size = size;
  return true;
}

bool VulkanCommandProcessor::PushImageMemoryBarrier(
    VkImage image, const VkImageSubresourceRange& subresource_range,
    VkPipelineStageFlags src_stage_mask, VkPipelineStageFlags dst_stage_mask,
    VkAccessFlags src_access_mask, VkAccessFlags dst_access_mask,
    VkImageLayout old_layout, VkImageLayout new_layout,
    uint32_t src_queue_family_index, uint32_t dst_queue_family_index,
    bool skip_if_equal) {
  if (skip_if_equal && src_stage_mask == dst_stage_mask &&
      src_access_mask == dst_access_mask && old_layout == new_layout &&
      src_queue_family_index == dst_queue_family_index) {
    return false;
  }
#if XE_PLATFORM_ANDROID
  if (cvars::vulkan_log_render_pass_breaks && in_render_pass_) {
    RecordRenderPassBreak(1);
  }
#endif

  // Separate different barriers for overlapping image subresource ranges into
  // different pipeline barrier commands.
  for (const VkImageMemoryBarrier& other_image_memory_barrier :
       pending_barriers_image_memory_barriers_) {
    if (other_image_memory_barrier.image != image ||
        !(other_image_memory_barrier.subresourceRange.aspectMask &
          subresource_range.aspectMask) ||
        (subresource_range.levelCount != VK_REMAINING_MIP_LEVELS &&
         subresource_range.baseMipLevel + subresource_range.levelCount <=
             other_image_memory_barrier.subresourceRange.baseMipLevel) ||
        (other_image_memory_barrier.subresourceRange.levelCount !=
             VK_REMAINING_MIP_LEVELS &&
         other_image_memory_barrier.subresourceRange.baseMipLevel +
                 other_image_memory_barrier.subresourceRange.levelCount <=
             subresource_range.baseMipLevel) ||
        (subresource_range.layerCount != VK_REMAINING_ARRAY_LAYERS &&
         subresource_range.baseArrayLayer + subresource_range.layerCount <=
             other_image_memory_barrier.subresourceRange.baseArrayLayer) ||
        (other_image_memory_barrier.subresourceRange.layerCount !=
             VK_REMAINING_ARRAY_LAYERS &&
         other_image_memory_barrier.subresourceRange.baseArrayLayer +
                 other_image_memory_barrier.subresourceRange.layerCount <=
             subresource_range.baseArrayLayer)) {
      continue;
    }
    if (other_image_memory_barrier.subresourceRange.aspectMask ==
            subresource_range.aspectMask &&
        other_image_memory_barrier.subresourceRange.baseMipLevel ==
            subresource_range.baseMipLevel &&
        other_image_memory_barrier.subresourceRange.levelCount ==
            subresource_range.levelCount &&
        other_image_memory_barrier.subresourceRange.baseArrayLayer ==
            subresource_range.baseArrayLayer &&
        other_image_memory_barrier.subresourceRange.layerCount ==
            subresource_range.layerCount &&
        other_image_memory_barrier.srcAccessMask == src_access_mask &&
        other_image_memory_barrier.dstAccessMask == dst_access_mask &&
        other_image_memory_barrier.oldLayout == old_layout &&
        other_image_memory_barrier.newLayout == new_layout &&
        other_image_memory_barrier.srcQueueFamilyIndex ==
            src_queue_family_index &&
        other_image_memory_barrier.dstQueueFamilyIndex ==
            dst_queue_family_index) {
      // The barrier is already pending.
      current_pending_barrier_.src_stage_mask |= src_stage_mask;
      current_pending_barrier_.dst_stage_mask |= dst_stage_mask;
      return true;
    }
    SplitPendingBarrier();
    break;
  }

  current_pending_barrier_.src_stage_mask |= src_stage_mask;
  current_pending_barrier_.dst_stage_mask |= dst_stage_mask;
  VkImageMemoryBarrier& image_memory_barrier =
      pending_barriers_image_memory_barriers_.emplace_back();
  image_memory_barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  image_memory_barrier.pNext = nullptr;
  image_memory_barrier.srcAccessMask = src_access_mask;
  image_memory_barrier.dstAccessMask = dst_access_mask;
  image_memory_barrier.oldLayout = old_layout;
  image_memory_barrier.newLayout = new_layout;
  image_memory_barrier.srcQueueFamilyIndex = src_queue_family_index;
  image_memory_barrier.dstQueueFamilyIndex = dst_queue_family_index;
  image_memory_barrier.image = image;
  image_memory_barrier.subresourceRange = subresource_range;
  return true;
}

bool VulkanCommandProcessor::SubmitBarriers(bool force_end_render_pass) {
  assert_true(submission_open_);
  SplitPendingBarrier();
  if (pending_barriers_.empty()) {
    if (force_end_render_pass) {
      EndRenderPass();
    }
    return false;
  }
  EndRenderPass();
  for (auto it = pending_barriers_.cbegin(); it != pending_barriers_.cend();
       ++it) {
    auto it_next = std::next(it);
    bool is_last = it_next == pending_barriers_.cend();
    // .data() + offset, not &[offset], for buffer and image barriers, because
    // if there are no buffer or image memory barriers in the last pipeline
    // barriers, the offsets may be equal to the sizes of the vectors.
    deferred_command_buffer_.CmdVkPipelineBarrier(
        it->src_stage_mask ? it->src_stage_mask
                           : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        it->dst_stage_mask ? it->dst_stage_mask
                           : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
        0, 0, nullptr,
        uint32_t((is_last ? pending_barriers_buffer_memory_barriers_.size()
                          : it_next->buffer_memory_barriers_offset) -
                 it->buffer_memory_barriers_offset),
        pending_barriers_buffer_memory_barriers_.data() +
            it->buffer_memory_barriers_offset,
        uint32_t((is_last ? pending_barriers_image_memory_barriers_.size()
                          : it_next->image_memory_barriers_offset) -
                 it->image_memory_barriers_offset),
        pending_barriers_image_memory_barriers_.data() +
            it->image_memory_barriers_offset);
  }
  pending_barriers_.clear();
  pending_barriers_buffer_memory_barriers_.clear();
  pending_barriers_image_memory_barriers_.clear();
  current_pending_barrier_.buffer_memory_barriers_offset = 0;
  current_pending_barrier_.image_memory_barriers_offset = 0;
  return true;
}

void VulkanCommandProcessor::SubmitBarriersAndEnterRenderTargetCacheRenderPass(
    VkRenderPass render_pass,
    const VulkanRenderTargetCache::Framebuffer* framebuffer) {
  SubmitBarriers(false);

  const ui::vulkan::VulkanDevice* vulkan_device = GetVulkanDevice();
  bool use_dynamic_rendering = cvars::vulkan_dynamic_rendering &&
                               vulkan_device->properties().dynamicRendering;

  // Check if we can stay in the current render pass.
  if (use_dynamic_rendering) {
    // For dynamic rendering, compare framebuffer directly.
    if (in_render_pass_ && current_framebuffer_ == framebuffer &&
        current_render_pass_ == VK_NULL_HANDLE) {
      return;
    }
  } else {
    if (current_render_pass_ == render_pass &&
        current_framebuffer_ == framebuffer) {
      return;
    }
  }

  // End current render pass/rendering if active.
  if (in_render_pass_) {
#if XE_PLATFORM_ANDROID
    if (cvars::vulkan_log_render_pass_breaks) {
      RecordRenderPassBreak();
    }
#endif
    if (use_dynamic_rendering) {
      deferred_command_buffer_.CmdVkEndRendering();
    } else {
      deferred_command_buffer_.CmdVkEndRenderPass();
    }
    in_render_pass_ = false;
  }

  current_render_pass_ = use_dynamic_rendering ? VK_NULL_HANDLE : render_pass;
  current_framebuffer_ = framebuffer;

  if (use_dynamic_rendering) {
    // Use dynamic rendering - construct VkRenderingInfo from render targets.
    VkRenderingAttachmentInfo color_attachments[xenos::kMaxColorRenderTargets];
    VkRenderingAttachmentInfo depth_attachment;
    VkRenderingAttachmentInfo stencil_attachment;
    uint32_t color_attachment_count = 0;

    render_target_cache_->GetLastUpdateRenderingAttachments(
        color_attachments, &color_attachment_count, &depth_attachment,
        &stencil_attachment);

    // Check if depth attachment was actually set up (has valid sType).
    bool has_depth =
        depth_attachment.sType == VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    bool has_stencil =
        stencil_attachment.sType == VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;

    VkRenderingInfo rendering_info = {};
    rendering_info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering_info.renderArea.offset.x = 0;
    rendering_info.renderArea.offset.y = 0;
    rendering_info.renderArea.extent = framebuffer->host_extent;
    rendering_info.layerCount = 1;
    rendering_info.colorAttachmentCount = color_attachment_count;
    rendering_info.pColorAttachments =
        color_attachment_count ? color_attachments : nullptr;
    rendering_info.pDepthAttachment = has_depth ? &depth_attachment : nullptr;
    rendering_info.pStencilAttachment =
        has_stencil ? &stencil_attachment : nullptr;

    deferred_command_buffer_.CmdVkBeginRendering(&rendering_info);
  } else {
    // Use traditional render pass.
    VkRenderPassBeginInfo render_pass_begin_info;
    render_pass_begin_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    render_pass_begin_info.pNext = nullptr;
    render_pass_begin_info.renderPass = render_pass;
    render_pass_begin_info.framebuffer = framebuffer->framebuffer;
    render_pass_begin_info.renderArea.offset.x = 0;
    render_pass_begin_info.renderArea.offset.y = 0;
    // TODO(Triang3l): Actual dirty width / height in the deferred command
    // buffer.
    render_pass_begin_info.renderArea.extent = framebuffer->host_extent;
    render_pass_begin_info.clearValueCount = 0;
    render_pass_begin_info.pClearValues = nullptr;
    deferred_command_buffer_.CmdVkBeginRenderPass(&render_pass_begin_info,
                                                  VK_SUBPASS_CONTENTS_INLINE);
    // Diagnostic upper bound, may produce wrong results: don't load any
    // attachment of guest draw passes. current_render_pass_ keeps the
    // original render pass, so pass reuse is unchanged.
    if (cvars::vulkan_debug_force_load_dont_care >= 2 &&
        render_target_cache_->GetPath() ==
            RenderTargetCache::Path::kHostRenderTargets &&
        render_pass == render_target_cache_->last_update_render_pass()) {
      VulkanRenderTargetCache::RenderPassKey guest_render_pass_key =
          render_target_cache_->last_update_render_pass_key();
      deferred_command_buffer_.ForceRenderPassNoLoad(
          render_target_cache_->GetHostRenderTargetsRenderPassNoLoad(
              guest_render_pass_key,
              guest_render_pass_key.depth_and_color_used));
    }
  }
  in_render_pass_ = true;
}

void VulkanCommandProcessor::SubmitBarriersAndEnterRenderTargetCacheRenderPass(
    VkRenderPass render_pass,
    const VulkanRenderTargetCache::Framebuffer* framebuffer,
    VkImageView transfer_dest_view, bool transfer_dest_is_depth) {
  SubmitBarriers(false);

  const ui::vulkan::VulkanDevice* vulkan_device = GetVulkanDevice();
  bool use_dynamic_rendering = cvars::vulkan_dynamic_rendering &&
                               vulkan_device->properties().dynamicRendering;

  // Check if we can stay in the current render pass.
  if (use_dynamic_rendering) {
    // For dynamic rendering, compare framebuffer directly.
    if (in_render_pass_ && current_framebuffer_ == framebuffer &&
        current_render_pass_ == VK_NULL_HANDLE) {
      return;
    }
  } else {
    if (current_render_pass_ == render_pass &&
        current_framebuffer_ == framebuffer) {
      return;
    }
  }

  // End current render pass/rendering if active.
  if (in_render_pass_) {
#if XE_PLATFORM_ANDROID
    if (cvars::vulkan_log_render_pass_breaks) {
      RecordRenderPassBreak();
    }
#endif
    if (use_dynamic_rendering) {
      deferred_command_buffer_.CmdVkEndRendering();
    } else {
      deferred_command_buffer_.CmdVkEndRenderPass();
    }
    in_render_pass_ = false;
  }

  current_render_pass_ = use_dynamic_rendering ? VK_NULL_HANDLE : render_pass;
  current_framebuffer_ = framebuffer;

  if (use_dynamic_rendering) {
    // Use dynamic rendering for transfers - construct VkRenderingInfo from
    // the transfer destination.
    VkRenderingAttachmentInfo color_attachment = {};
    VkRenderingAttachmentInfo depth_attachment = {};
    VkRenderingAttachmentInfo stencil_attachment = {};

    if (transfer_dest_is_depth) {
      depth_attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
      depth_attachment.pNext = nullptr;
      depth_attachment.imageView = transfer_dest_view;
      depth_attachment.imageLayout =
          VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
      depth_attachment.resolveMode = VK_RESOLVE_MODE_NONE;
      depth_attachment.resolveImageView = VK_NULL_HANDLE;
      depth_attachment.resolveImageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      depth_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      depth_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      depth_attachment.clearValue = {};
      // Stencil uses the same attachment.
      stencil_attachment = depth_attachment;
    } else {
      color_attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
      color_attachment.pNext = nullptr;
      color_attachment.imageView = transfer_dest_view;
      color_attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      color_attachment.resolveMode = VK_RESOLVE_MODE_NONE;
      color_attachment.resolveImageView = VK_NULL_HANDLE;
      color_attachment.resolveImageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      color_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      color_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      color_attachment.clearValue = {};
    }

    VkRenderingInfo rendering_info = {};
    rendering_info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering_info.renderArea.offset.x = 0;
    rendering_info.renderArea.offset.y = 0;
    rendering_info.renderArea.extent = framebuffer->host_extent;
    rendering_info.layerCount = 1;
    rendering_info.colorAttachmentCount = transfer_dest_is_depth ? 0 : 1;
    rendering_info.pColorAttachments =
        transfer_dest_is_depth ? nullptr : &color_attachment;
    rendering_info.pDepthAttachment =
        transfer_dest_is_depth ? &depth_attachment : nullptr;
    rendering_info.pStencilAttachment =
        transfer_dest_is_depth ? &stencil_attachment : nullptr;

    deferred_command_buffer_.CmdVkBeginRendering(&rendering_info);
  } else {
    // Use traditional render pass.
    VkRenderPassBeginInfo render_pass_begin_info;
    render_pass_begin_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    render_pass_begin_info.pNext = nullptr;
    render_pass_begin_info.renderPass = render_pass;
    render_pass_begin_info.framebuffer = framebuffer->framebuffer;
    render_pass_begin_info.renderArea.offset.x = 0;
    render_pass_begin_info.renderArea.offset.y = 0;
    render_pass_begin_info.renderArea.extent = framebuffer->host_extent;
    render_pass_begin_info.clearValueCount = 0;
    render_pass_begin_info.pClearValues = nullptr;
    deferred_command_buffer_.CmdVkBeginRenderPass(&render_pass_begin_info,
                                                  VK_SUBPASS_CONTENTS_INLINE);
  }
  in_render_pass_ = true;
}

void VulkanCommandProcessor::EndRenderPass() {
  assert_true(submission_open_);
  if (!in_render_pass_) {
    return;
  }
#if XE_PLATFORM_ANDROID
  if (cvars::vulkan_log_render_pass_breaks) {
    RecordRenderPassBreak();
  }
#endif
  // Use current_render_pass_ to determine which end command to use.
  // VK_NULL_HANDLE means we used dynamic rendering, otherwise traditional.
  if (current_render_pass_ == VK_NULL_HANDLE) {
    deferred_command_buffer_.CmdVkEndRendering();
  } else {
    deferred_command_buffer_.CmdVkEndRenderPass();
  }
  current_render_pass_ = VK_NULL_HANDLE;
  current_framebuffer_ = nullptr;
  in_render_pass_ = false;
}

VkDescriptorSet VulkanCommandProcessor::AllocateSingleTransientDescriptor(
    SingleTransientDescriptorLayout transient_descriptor_layout) {
  assert_true(frame_open_);
  VkDescriptorSet descriptor_set;
  std::vector<VkDescriptorSet>& transient_descriptors_free =
      single_transient_descriptors_free_[size_t(transient_descriptor_layout)];
  if (!transient_descriptors_free.empty()) {
    descriptor_set = transient_descriptors_free.back();
    transient_descriptors_free.pop_back();
  } else {
    const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
    const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
    const VkDevice device = vulkan_device->device();
    bool is_storage_buffer =
        transient_descriptor_layout ==
        SingleTransientDescriptorLayout::kStorageBufferCompute;
    ui::vulkan::LinkedTypeDescriptorSetAllocator&
        transient_descriptor_allocator =
            is_storage_buffer ? transient_descriptor_allocator_storage_buffer_
                              : transient_descriptor_allocator_uniform_buffer_;
    VkDescriptorPoolSize descriptor_count;
    descriptor_count.type = is_storage_buffer
                                ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                                : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    descriptor_count.descriptorCount = 1;
    descriptor_set = transient_descriptor_allocator.Allocate(
        GetSingleTransientDescriptorLayout(transient_descriptor_layout),
        &descriptor_count, 1);
    if (descriptor_set == VK_NULL_HANDLE) {
      return VK_NULL_HANDLE;
    }
  }
  UsedSingleTransientDescriptor used_descriptor;
  used_descriptor.frame = frame_current_;
  used_descriptor.layout = transient_descriptor_layout;
  used_descriptor.set = descriptor_set;
  single_transient_descriptors_used_.emplace_back(used_descriptor);
  return descriptor_set;
}

VkDescriptorSetLayout VulkanCommandProcessor::GetTextureDescriptorSetLayout(
    bool is_vertex, size_t texture_count, size_t sampler_count) {
  size_t binding_count = texture_count + sampler_count;
  if (!binding_count) {
    return descriptor_set_layout_empty_;
  }

  TextureDescriptorSetLayoutKey texture_descriptor_set_layout_key;
  texture_descriptor_set_layout_key.texture_count = uint32_t(texture_count);
  texture_descriptor_set_layout_key.sampler_count = uint32_t(sampler_count);
  texture_descriptor_set_layout_key.is_vertex = uint32_t(is_vertex);
  auto it_existing =
      descriptor_set_layouts_textures_.find(texture_descriptor_set_layout_key);
  if (it_existing != descriptor_set_layouts_textures_.end()) {
    return it_existing->second;
  }

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  descriptor_set_layout_bindings_.clear();
  descriptor_set_layout_bindings_.reserve(binding_count);
  VkShaderStageFlags stage_flags =
      is_vertex ? guest_shader_vertex_stages_ : VK_SHADER_STAGE_FRAGMENT_BIT;
  for (size_t i = 0; i < texture_count; ++i) {
    VkDescriptorSetLayoutBinding& descriptor_set_layout_binding =
        descriptor_set_layout_bindings_.emplace_back();
    descriptor_set_layout_binding.binding = uint32_t(i);
    descriptor_set_layout_binding.descriptorType =
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    descriptor_set_layout_binding.descriptorCount = 1;
    descriptor_set_layout_binding.stageFlags = stage_flags;
  }
  for (size_t i = 0; i < sampler_count; ++i) {
    VkDescriptorSetLayoutBinding& descriptor_set_layout_binding =
        descriptor_set_layout_bindings_.emplace_back();
    descriptor_set_layout_binding.binding = uint32_t(texture_count + i);
    descriptor_set_layout_binding.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    descriptor_set_layout_binding.descriptorCount = 1;
    descriptor_set_layout_binding.stageFlags = stage_flags;
  }
  VkDescriptorSetLayoutCreateInfo descriptor_set_layout_create_info;
  descriptor_set_layout_create_info.sType =
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  descriptor_set_layout_create_info.pNext = nullptr;
  descriptor_set_layout_create_info.flags = 0;
  descriptor_set_layout_create_info.bindingCount = uint32_t(binding_count);
  descriptor_set_layout_create_info.pBindings =
      descriptor_set_layout_bindings_.data();
  VkDescriptorSetLayout texture_descriptor_set_layout;
  if (dfn.vkCreateDescriptorSetLayout(
          device, &descriptor_set_layout_create_info, nullptr,
          &texture_descriptor_set_layout) != VK_SUCCESS) {
    return VK_NULL_HANDLE;
  }
  descriptor_set_layouts_textures_.emplace(texture_descriptor_set_layout_key,
                                           texture_descriptor_set_layout);
  return texture_descriptor_set_layout;
}

const VulkanPipelineCache::PipelineLayoutProvider*
VulkanCommandProcessor::GetPipelineLayout(size_t texture_count_pixel,
                                          size_t sampler_count_pixel,
                                          size_t texture_count_vertex,
                                          size_t sampler_count_vertex) {
  PipelineLayoutKey pipeline_layout_key;
  pipeline_layout_key.texture_count_pixel = uint16_t(texture_count_pixel);
  pipeline_layout_key.sampler_count_pixel = uint16_t(sampler_count_pixel);
  pipeline_layout_key.texture_count_vertex = uint16_t(texture_count_vertex);
  pipeline_layout_key.sampler_count_vertex = uint16_t(sampler_count_vertex);
  {
    auto it = pipeline_layouts_.find(pipeline_layout_key);
    if (it != pipeline_layouts_.end()) {
      return &it->second;
    }
  }

  VkDescriptorSetLayout descriptor_set_layout_textures_vertex =
      GetTextureDescriptorSetLayout(true, texture_count_vertex,
                                    sampler_count_vertex);
  if (descriptor_set_layout_textures_vertex == VK_NULL_HANDLE) {
    XELOGE(
        "Failed to obtain a Vulkan descriptor set layout for {} sampled images "
        "and {} samplers for guest vertex shaders",
        texture_count_vertex, sampler_count_vertex);
    return nullptr;
  }
  VkDescriptorSetLayout descriptor_set_layout_textures_pixel =
      GetTextureDescriptorSetLayout(false, texture_count_pixel,
                                    sampler_count_pixel);
  if (descriptor_set_layout_textures_pixel == VK_NULL_HANDLE) {
    XELOGE(
        "Failed to obtain a Vulkan descriptor set layout for {} sampled images "
        "and {} samplers for guest pixel shaders",
        texture_count_pixel, sampler_count_pixel);
    return nullptr;
  }

  VkDescriptorSetLayout
      descriptor_set_layouts[SpirvShaderTranslator::kDescriptorSetCount];
  // Immutable layouts.
  descriptor_set_layouts
      [SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram] =
          descriptor_set_layout_shared_memory_and_edram_;
  descriptor_set_layouts[SpirvShaderTranslator::kDescriptorSetConstants] =
      descriptor_set_layout_constants_;
  // Mutable layouts.
  descriptor_set_layouts[SpirvShaderTranslator::kDescriptorSetTexturesVertex] =
      descriptor_set_layout_textures_vertex;
  descriptor_set_layouts[SpirvShaderTranslator::kDescriptorSetTexturesPixel] =
      descriptor_set_layout_textures_pixel;

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  VkPipelineLayoutCreateInfo pipeline_layout_create_info;
  pipeline_layout_create_info.sType =
      VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pipeline_layout_create_info.pNext = nullptr;
  pipeline_layout_create_info.flags = 0;
  pipeline_layout_create_info.setLayoutCount =
      uint32_t(xe::countof(descriptor_set_layouts));
  pipeline_layout_create_info.pSetLayouts = descriptor_set_layouts;
  pipeline_layout_create_info.pushConstantRangeCount = 0;
  pipeline_layout_create_info.pPushConstantRanges = nullptr;
  VkPipelineLayout pipeline_layout;
  if (dfn.vkCreatePipelineLayout(device, &pipeline_layout_create_info, nullptr,
                                 &pipeline_layout) != VK_SUCCESS) {
    XELOGE(
        "Failed to create a Vulkan pipeline layout for guest drawing with {} "
        "pixel shader and {} vertex shader textures",
        texture_count_pixel, texture_count_vertex);
    return nullptr;
  }
  auto emplaced_pair = pipeline_layouts_.emplace(
      std::piecewise_construct, std::forward_as_tuple(pipeline_layout_key),
      std::forward_as_tuple(pipeline_layout,
                            descriptor_set_layout_textures_vertex,
                            descriptor_set_layout_textures_pixel));
  // unordered_map insertion doesn't invalidate element references.
  return &emplaced_pair.first->second;
}

VulkanCommandProcessor::ScratchBufferAcquisition
VulkanCommandProcessor::AcquireScratchGpuBuffer(
    VkDeviceSize size, VkPipelineStageFlags initial_stage_mask,
    VkAccessFlags initial_access_mask) {
  assert_true(submission_open_);
  assert_false(scratch_buffer_used_);
  if (!submission_open_ || scratch_buffer_used_ || !size) {
    return ScratchBufferAcquisition();
  }

  uint64_t submission_current = GetCurrentSubmission();

  if (scratch_buffer_ != VK_NULL_HANDLE && size <= scratch_buffer_size_) {
    // Already used previously - transition.
    PushBufferMemoryBarrier(scratch_buffer_, 0, VK_WHOLE_SIZE,
                            scratch_buffer_last_stage_mask_, initial_stage_mask,
                            scratch_buffer_last_access_mask_,
                            initial_access_mask);
    scratch_buffer_last_stage_mask_ = initial_stage_mask;
    scratch_buffer_last_access_mask_ = initial_access_mask;
    scratch_buffer_last_usage_submission_ = submission_current;
    scratch_buffer_used_ = true;
    return ScratchBufferAcquisition(*this, scratch_buffer_, initial_stage_mask,
                                    initial_access_mask);
  }

  size = xe::align(size, kScratchBufferSizeIncrement);

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();

  VkDeviceMemory new_scratch_buffer_memory;
  VkBuffer new_scratch_buffer;
  // VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT for
  // texture loading.
  if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
          vulkan_device, size,
          VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
          ui::vulkan::util::MemoryPurpose::kDeviceLocal, new_scratch_buffer,
          new_scratch_buffer_memory)) {
    XELOGE(
        "VulkanCommandProcessor: Failed to create a {} MB scratch GPU buffer",
        size >> 20);
    return ScratchBufferAcquisition();
  }

  if (GetCompletedSubmission() >= scratch_buffer_last_usage_submission_) {
    const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
    const VkDevice device = vulkan_device->device();
    if (scratch_buffer_ != VK_NULL_HANDLE) {
      dfn.vkDestroyBuffer(device, scratch_buffer_, nullptr);
    }
    if (scratch_buffer_memory_ != VK_NULL_HANDLE) {
      dfn.vkFreeMemory(device, scratch_buffer_memory_, nullptr);
    }
  } else {
    if (scratch_buffer_ != VK_NULL_HANDLE) {
      destroy_buffers_.emplace_back(scratch_buffer_last_usage_submission_,
                                    scratch_buffer_);
    }
    if (scratch_buffer_memory_ != VK_NULL_HANDLE) {
      destroy_memory_.emplace_back(scratch_buffer_last_usage_submission_,
                                   scratch_buffer_memory_);
    }
  }

  scratch_buffer_memory_ = new_scratch_buffer_memory;
  scratch_buffer_ = new_scratch_buffer;
  scratch_buffer_size_ = size;
  // Not used yet, no need for a barrier.
  scratch_buffer_last_stage_mask_ = initial_access_mask;
  scratch_buffer_last_access_mask_ = initial_stage_mask;
  scratch_buffer_last_usage_submission_ = submission_current;
  scratch_buffer_used_ = true;
  return ScratchBufferAcquisition(*this, new_scratch_buffer, initial_stage_mask,
                                  initial_access_mask);
}

void VulkanCommandProcessor::BindExternalGraphicsPipeline(
    VkPipeline pipeline, bool keep_dynamic_depth_bias,
    bool keep_dynamic_blend_constants, bool keep_dynamic_stencil_mask_ref) {
  // External pipelines have a static 1x1 fragment shading rate, binding them
  // invalidates the dynamic one.
  dynamic_fragment_shading_rate_update_needed_ = true;
  if (!keep_dynamic_depth_bias) {
    dynamic_depth_bias_update_needed_ = true;
  }
  if (!keep_dynamic_blend_constants) {
    dynamic_blend_constants_update_needed_ = true;
  }
  if (!keep_dynamic_stencil_mask_ref) {
    dynamic_stencil_compare_mask_front_update_needed_ = true;
    dynamic_stencil_compare_mask_back_update_needed_ = true;
    dynamic_stencil_write_mask_front_update_needed_ = true;
    dynamic_stencil_write_mask_back_update_needed_ = true;
    dynamic_stencil_reference_front_update_needed_ = true;
    dynamic_stencil_reference_back_update_needed_ = true;
  }
  if (current_external_graphics_pipeline_ == pipeline) {
    return;
  }
  deferred_command_buffer_.CmdVkBindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS,
                                             pipeline);
  current_external_graphics_pipeline_ = pipeline;
  current_guest_graphics_pipeline_ = VK_NULL_HANDLE;
  current_guest_graphics_pipeline_layout_ = VK_NULL_HANDLE;
}

void VulkanCommandProcessor::BindExternalComputePipeline(VkPipeline pipeline) {
  current_guest_compute_pipeline_ = VK_NULL_HANDLE;
  current_guest_compute_pipeline_layout_ = nullptr;
  current_compute_descriptor_sets_bound_up_to_date_ = 0;
  if (current_external_compute_pipeline_ == pipeline) {
    return;
  }
  deferred_command_buffer_.CmdVkBindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE,
                                             pipeline);
  current_external_compute_pipeline_ = pipeline;
}

void VulkanCommandProcessor::SetViewport(const VkViewport& viewport) {
  if (!dynamic_viewport_update_needed_) {
    dynamic_viewport_update_needed_ |= dynamic_viewport_.x != viewport.x;
    dynamic_viewport_update_needed_ |= dynamic_viewport_.y != viewport.y;
    dynamic_viewport_update_needed_ |=
        dynamic_viewport_.width != viewport.width;
    dynamic_viewport_update_needed_ |=
        dynamic_viewport_.height != viewport.height;
    dynamic_viewport_update_needed_ |=
        dynamic_viewport_.minDepth != viewport.minDepth;
    dynamic_viewport_update_needed_ |=
        dynamic_viewport_.maxDepth != viewport.maxDepth;
  }
  if (dynamic_viewport_update_needed_) {
    dynamic_viewport_ = viewport;
    deferred_command_buffer_.CmdVkSetViewport(0, 1, &dynamic_viewport_);
    dynamic_viewport_update_needed_ = false;
  }
}

void VulkanCommandProcessor::SetScissor(const VkRect2D& scissor_in) {
  VkRect2D scissor = scissor_in;
  if (cvars::vulkan_debug_tiny_scissor) {
    // Diagnostic: keep vertex work, rasterize (almost) nothing.
    scissor.extent.width = std::min(scissor.extent.width, 1u);
    scissor.extent.height = std::min(scissor.extent.height, 1u);
  }
  if (!dynamic_scissor_update_needed_) {
    dynamic_scissor_update_needed_ |=
        dynamic_scissor_.offset.x != scissor.offset.x;
    dynamic_scissor_update_needed_ |=
        dynamic_scissor_.offset.y != scissor.offset.y;
    dynamic_scissor_update_needed_ |=
        dynamic_scissor_.extent.width != scissor.extent.width;
    dynamic_scissor_update_needed_ |=
        dynamic_scissor_.extent.height != scissor.extent.height;
  }
  if (dynamic_scissor_update_needed_) {
    dynamic_scissor_ = scissor;
    deferred_command_buffer_.CmdVkSetScissor(0, 1, &dynamic_scissor_);
    dynamic_scissor_update_needed_ = false;
  }
}

Shader* VulkanCommandProcessor::LoadShader(xenos::ShaderType shader_type,
                                           uint32_t guest_address,
                                           const uint32_t* host_address,
                                           uint32_t dword_count) {
  return pipeline_cache_->LoadShader(shader_type, host_address, dword_count);
}

bool VulkanCommandProcessor::IssueDraw(xenos::PrimitiveType prim_type,
                                       uint32_t index_count,
                                       IndexBufferInfo* index_buffer_info,
                                       bool major_mode_explicit) {
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES

  const RegisterFile& regs = *register_file_;

  xenos::EdramMode edram_mode = regs.Get<reg::RB_MODECONTROL>().edram_mode;
  if (edram_mode == xenos::EdramMode::kCopy) {
    // Special copy handling.
    return IssueCopyAndDumpResolve();
  }

#if XE_PLATFORM_ANDROID
  // WO44 guest backpressure: the opening flyover requests ~130 unique
  // pipelines in ~6 s while one creation worker drains them one Adreno
  // compile at a time. When the backlog is deep, briefly stall the command
  // processor here (no locks held, bounded) so unique-state requests arrive
  // no faster than compiles complete. This caps how many pipelines - and how
  // much driver compiler memory - can be in flight, which is what pushed the
  // device into system-wide critical memory pressure (t160-t166).
  if (pipeline_cache_) {
    constexpr size_t kBacklogThrottleThreshold = 14;
    constexpr size_t kBacklogThrottleResume = 6;
    constexpr uint64_t kBacklogThrottleMaxMillis = 4;
    constexpr uint64_t kBacklogThrottleMinIntervalMillis = 33;
    VulkanPipelineCache::CreationStats throttle_stats =
        pipeline_cache_->GetCreationQueueStats();
    if (throttle_stats.queued >= kBacklogThrottleThreshold) {
      const uint64_t start_ms = xe::Clock::QueryHostUptimeMillis();
      if (start_ms - android_last_backlog_throttle_ms_ >=
          kBacklogThrottleMinIntervalMillis) {
        android_last_backlog_throttle_ms_ = start_ms;
        const uint64_t throttle_deadline_ms =
            start_ms + kBacklogThrottleMaxMillis;
        for (;;) {
          if (throttle_stats.queued < kBacklogThrottleResume) {
            break;
          }
          const uint64_t now_ms = xe::Clock::QueryHostUptimeMillis();
          if (now_ms >= throttle_deadline_ms) {
            XELOGI(
                "Android pipeline backlog throttle: queued={} busy={} after {} "
                "ms stall",
                throttle_stats.queued, throttle_stats.busy,
                uint32_t(kBacklogThrottleMaxMillis));
            break;
          }
          xe::threading::Sleep(std::chrono::milliseconds(1));
          throttle_stats = pipeline_cache_->GetCreationQueueStats();
        }
      }
    }
  }
  // Reach can load hundreds of megabytes of textures without closing a frame.
  // Texture eviction is submission-completion based, and VMA block bytes may
  // greatly exceed the sum of live allocation bytes on Adreno. Split at this
  // safe pre-draw boundary. The previous draw is fully encoded here, and the
  // next draw hasn't acquired texture pointers.
  const VkDeviceSize texture_allocator_limit =
      VkDeviceSize(cvars::vulkan_texture_memory_limit_mb) << 20;
  const VkDeviceSize vulkan_heap_limit =
      VkDeviceSize(cvars::vulkan_memory_limit_mb) << 20;
  const uint64_t android_kgsl_limit =
      uint64_t(cvars::vulkan_kgsl_memory_limit_mb) << 20;
  // Experiment-file reload between swaps too (long loads with few swaps);
  // Poll() itself is rate-limited to 2 s.
  if (!(++android_halo_experiment_poll_draws_ & 255)) {
    PollAndroidHaloExperiment();
  }
  const AndroidHaloExperiment& android_halo_experiment =
      GetAndroidHaloExperiment();
  const bool android_kgsl_preserve_pipeline_cache =
      android_halo_experiment.kgsl_preserve_pipeline_cache;
  const uint64_t android_kgsl_reclaim_cooldown_millis =
      android_halo_experiment.kgsl_reclaim_cooldown_ms;
  // WO44: consistent KGSL-with-heap-fallback reads for every refresh inside
  // the reclaim cascade, so post-clear decisions use the same signal as the
  // trigger even when debugfs is SELinux-blocked.
  const auto read_android_gpu_memory_usage = [this]() {
    VulkanTextureCache::AllocatorMemoryUsage allocator_usage =
        texture_cache_ ? texture_cache_->GetAllocatorMemoryUsage()
                       : VulkanTextureCache::AllocatorMemoryUsage{};
    return ReadAndroidGpuMemoryUsageWithFallback(allocator_usage.heap_usage_bytes);
  };
  const bool texture_payload_limit_exceeded =
      texture_cache_ && texture_cache_->IsHostMemoryUsageAboveHardLimit();
  // All timers below are hundreds of milliseconds or more, so sample the host
  // clock only every few draws - but always on the first draw and while the
  // texture payload is over its limit (a reclaim may be due).
  if (++android_draw_clock_counter_ >= kAndroidDrawClockSampleInterval ||
      !android_draw_clock_millis_ || texture_payload_limit_exceeded) {
    android_draw_clock_counter_ = 0;
    android_draw_clock_millis_ = xe::Clock::QueryHostUptimeMillis();
  }
  // Not const - refreshed on reclaim cascade entry, which stamps it.
  uint64_t android_kgsl_now_millis = android_draw_clock_millis_;
  // vmaGetHeapBudgets is not free (it may query the driver), so the allocator
  // usage is cached across draws and refreshed every 500 ms, together with the
  // KGSL check, and before any allocator-based trigger is allowed to fire.
  VulkanTextureCache::AllocatorMemoryUsage texture_allocator_usage =
      android_texture_allocator_usage_;
  bool texture_allocator_usage_fresh = false;
  const auto refresh_texture_allocator_usage = [&]() {
    if (!texture_cache_ || texture_allocator_usage_fresh) {
      return;
    }
    android_texture_allocator_usage_ =
        texture_cache_->GetAllocatorMemoryUsage();
    android_texture_allocator_usage_millis_ = android_kgsl_now_millis;
    android_texture_allocator_usage_valid_ = true;
    texture_allocator_usage = android_texture_allocator_usage_;
    texture_allocator_usage_fresh = true;
  };
  if (!android_texture_allocator_usage_valid_ ||
      android_kgsl_now_millis >=
          android_texture_allocator_usage_millis_ + 500) {
    refresh_texture_allocator_usage();
  }
  if (android_kgsl_limit &&
      android_kgsl_now_millis >= android_kgsl_last_check_millis_ + 500) {
    // The heap fallback below needs current allocator usage.
    refresh_texture_allocator_usage();
    // WO44: on SELinux-blocked devices this returns the Vulkan heap usage
    // instead of a bare 0, so the kgsl-limit reclaim valve stays live.
    android_kgsl_usage_ = ReadAndroidGpuMemoryUsageWithFallback(
        texture_allocator_usage.heap_usage_bytes);
    android_kgsl_last_check_millis_ = android_kgsl_now_millis;
  }
  const uint64_t sparse_shared_memory_usage =
      shared_memory_ ? shared_memory_->host_gpu_memory_sparse_used_bytes() : 0;
  const uint64_t excluded_sparse_shared_memory_usage =
      android_halo_experiment.kgsl_exclude_sparse_shared_memory
          ? sparse_shared_memory_usage
          : 0;
  const uint64_t android_kgsl_usage_reclaimable =
      android_kgsl_usage_ > excluded_sparse_shared_memory_usage
          ? android_kgsl_usage_ - excluded_sparse_shared_memory_usage
          : 0;
  const bool android_kgsl_limit_exceeded_raw =
      android_kgsl_limit &&
      android_kgsl_usage_reclaimable > android_kgsl_limit;
  // Give actual in-flight compilation a short grace period, not abandoned
  // null entries. Persistent pressure must eventually reach reclamation.
  const bool android_kgsl_emergency_pressure =
      android_kgsl_limit &&
      android_kgsl_usage_reclaimable >=
          android_kgsl_limit +
              std::max(uint64_t(64) << 20, android_kgsl_limit / 8);
  bool skip_kgsl_reclaim_for_growth = false;
  if (pipeline_cache_ && android_kgsl_limit_exceeded_raw &&
      !texture_payload_limit_exceeded) {
    if (!android_pipeline_pressure_deadline_ms_) {
      android_pipeline_pressure_deadline_ms_ = android_kgsl_now_millis + 5000;
    }
    const VulkanPipelineCache::CreationStats creation_stats =
        pipeline_cache_->GetCreationQueueStats();
    const bool creating = creation_stats.queued || creation_stats.busy;
    skip_kgsl_reclaim_for_growth =
        creating && !android_kgsl_emergency_pressure &&
        android_kgsl_now_millis < android_pipeline_pressure_deadline_ms_;
  } else {
    android_pipeline_pressure_deadline_ms_ = 0;
  }
  // WO36: all persistent pressure sources share one cooldown. Previously only
  // KGSL did, so a global Vulkan heap above its threshold submitted and waited
  // on every draw even while the live texture payload was only a few MiB.
  const bool android_memory_reclaim_cooldown_elapsed = AndroidReclaimDue(
      android_kgsl_now_millis, android_memory_last_reclaim_millis_,
      android_kgsl_preserve_pipeline_cache
          ? android_kgsl_reclaim_cooldown_millis
          : 3000,
      android_kgsl_emergency_pressure, android_last_reclaim_emergency_);
  uint64_t vulkan_heap_usage_reclaimable = 0;
  bool texture_allocator_limit_exceeded_raw = false;
  bool vulkan_heap_limit_exceeded_raw = false;
  const auto evaluate_texture_allocator_usage = [&]() {
    vulkan_heap_usage_reclaimable =
        texture_allocator_usage.heap_usage_bytes >
                excluded_sparse_shared_memory_usage
            ? texture_allocator_usage.heap_usage_bytes -
                  excluded_sparse_shared_memory_usage
            : 0;
    texture_allocator_limit_exceeded_raw =
        texture_allocator_limit &&
        texture_allocator_usage.block_bytes > texture_allocator_limit;
    vulkan_heap_limit_exceeded_raw =
        vulkan_heap_limit &&
        vulkan_heap_usage_reclaimable > vulkan_heap_limit;
  };
  evaluate_texture_allocator_usage();
  // A reclaim submits and waits for the GPU - never fire it on a stale cached
  // allocator reading. Also refresh for an imminent payload-triggered reclaim
  // so its log shows current numbers.
  if (android_memory_reclaim_cooldown_elapsed &&
      !texture_allocator_usage_fresh &&
      (texture_payload_limit_exceeded || texture_allocator_limit_exceeded_raw ||
       vulkan_heap_limit_exceeded_raw)) {
    refresh_texture_allocator_usage();
    evaluate_texture_allocator_usage();
  }
  const bool texture_allocator_limit_exceeded =
      texture_allocator_limit_exceeded_raw &&
      android_memory_reclaim_cooldown_elapsed;
  const bool vulkan_heap_limit_exceeded =
      vulkan_heap_limit_exceeded_raw &&
      android_memory_reclaim_cooldown_elapsed;
  const bool android_kgsl_limit_exceeded =
      android_kgsl_limit_exceeded_raw &&
      android_memory_reclaim_cooldown_elapsed &&
      !skip_kgsl_reclaim_for_growth;
  const bool texture_payload_pressure =
      texture_payload_limit_exceeded &&
      android_memory_reclaim_cooldown_elapsed;
  if (texture_cache_ &&
      (texture_payload_pressure ||
       texture_allocator_limit_exceeded || vulkan_heap_limit_exceeded ||
       android_kgsl_limit_exceeded)) {
    // The cascade stamps the reclaim and check times with this.
    android_kgsl_now_millis = xe::Clock::QueryHostUptimeMillis();
    android_draw_clock_millis_ = android_kgsl_now_millis;
    android_draw_clock_counter_ = 0;
    const uint64_t usage_before = texture_cache_->GetTotalHostMemoryUsage();
    uint64_t readback_memory_usage = memexport_readback_buffer_size_;
    for (const auto& pair : readback_buffers_) {
      readback_memory_usage +=
          uint64_t(pair.second.sizes[0]) + uint64_t(pair.second.sizes[1]);
    }
    for (const auto& pair : memexport_readback_buffers_) {
      readback_memory_usage +=
          uint64_t(pair.second.sizes[0]) + uint64_t(pair.second.sizes[1]);
    }
    const uint64_t uniform_upload_usage =
        uniform_buffer_pool_ ? uniform_buffer_pool_->GetMemoryUsage() : 0;
    const uint64_t primitive_upload_usage =
        primitive_processor_
            ? primitive_processor_->upload_buffer_memory_usage()
            : 0;
    const uint64_t shared_upload_usage =
        shared_memory_ ? shared_memory_->upload_buffer_memory_usage() : 0;
    const uint64_t render_target_usage =
        render_target_cache_
            ? render_target_cache_->render_target_memory_usage_bytes()
            : 0;
    const uint64_t render_target_upload_usage =
        render_target_cache_
            ? render_target_cache_->transfer_upload_memory_usage()
            : 0;
    XELOGW(
        "Android Vulkan memory pressure: payload={} MB (hard limit {} "
        "MB) VMA blocks={} MB allocations={} MB blocks={} allocations={} "
        "Vulkan heap raw/reclaimable/limit={}/{}/{} MB KGSL "
        "raw/reclaimable/limit={}/{}/{} MB sparse_shared={} MB/{} allocs "
        "RT={} MB uploads(uniform/index/shared/RT)={}/{}/{}/{} MB "
        "scratch={} MB readback={} MB/{} keys "
        "pipelines(live/deferred)={}/{} "
        "triggers(payload/blocks/heap/kgsl)={}/{}/{}/{}; submitting before "
        "the next draw",
        (usage_before + ((UINT64_C(1) << 20) - 1)) >> 20,
        texture_cache_->GetHostMemoryHardLimitMB(),
        (texture_allocator_usage.block_bytes + ((VkDeviceSize(1) << 20) - 1)) >>
            20,
        (texture_allocator_usage.allocation_bytes +
         ((VkDeviceSize(1) << 20) - 1)) >>
            20,
        texture_allocator_usage.block_count,
        texture_allocator_usage.allocation_count,
        (texture_allocator_usage.heap_usage_bytes +
         ((VkDeviceSize(1) << 20) - 1)) >>
            20,
        (vulkan_heap_usage_reclaimable + ((UINT64_C(1) << 20) - 1)) >> 20,
        vulkan_heap_limit >> 20,
        (android_kgsl_usage_ + ((UINT64_C(1) << 20) - 1)) >> 20,
        (android_kgsl_usage_reclaimable + ((UINT64_C(1) << 20) - 1)) >> 20,
        android_kgsl_limit >> 20,
        (sparse_shared_memory_usage + ((UINT64_C(1) << 20) - 1)) >> 20,
        shared_memory_
            ? shared_memory_->host_gpu_memory_sparse_allocation_count()
            : 0,
        (render_target_usage + ((UINT64_C(1) << 20) - 1)) >> 20,
        (uniform_upload_usage + ((UINT64_C(1) << 20) - 1)) >> 20,
        (primitive_upload_usage + ((UINT64_C(1) << 20) - 1)) >> 20,
        (shared_upload_usage + ((UINT64_C(1) << 20) - 1)) >> 20,
        (render_target_upload_usage + ((UINT64_C(1) << 20) - 1)) >> 20,
        (uint64_t(scratch_buffer_size_) + ((UINT64_C(1) << 20) - 1)) >> 20,
        (readback_memory_usage + ((UINT64_C(1) << 20) - 1)) >> 20,
        readback_buffers_.size() + memexport_readback_buffers_.size() +
            size_t(memexport_readback_buffer_ != VK_NULL_HANDLE),
        pipeline_cache_->pipeline_count(),
        pipeline_cache_->deferred_pipeline_count(),
        uint32_t(texture_payload_limit_exceeded),
        uint32_t(texture_allocator_limit_exceeded_raw),
        uint32_t(vulkan_heap_limit_exceeded_raw),
        uint32_t(android_kgsl_limit_exceeded_raw));
    if (!EndSubmission(false) || !AwaitAllQueueOperationsCompletion()) {
      XELOGE("Android Vulkan memory reclamation submission failed");
      return false;
    }
    size_t pipelines_trimmed = 0;
    bool pipeline_cache_cleared = false;
    bool retained_pools_cleared = false;
    if (android_halo_experiment.kgsl_reclaim_retained_pools) {
      // The queue is idle here. Release peak allocations that the old
      // pressure path skipped even though the normal full-cache clear frees
      // them. All are recreated lazily on the next draw.
      ClearReadbackBuffers();
      DestroyScratchBuffer();
      ClearTransientDescriptorPools();
      if (resolve_downscale_descriptor_pool_chain_) {
        resolve_downscale_descriptor_pool_chain_->ClearCache();
      }
      uniform_buffer_pool_->ClearCache();
      primitive_processor_->ClearCache();
      shared_memory_->ClearUploadBufferCache();
      current_constant_buffers_up_to_date_ = 0;
      std::memset(current_graphics_descriptor_sets_, 0,
                  sizeof(current_graphics_descriptor_sets_));
      current_graphics_descriptor_sets_
          [SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram] =
              shared_memory_and_edram_descriptor_set_;
      current_graphics_descriptor_set_values_up_to_date_ =
          UINT32_C(1)
          << SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram;
      current_graphics_descriptor_sets_bound_up_to_date_ = 0;
      current_compute_descriptor_sets_bound_up_to_date_ = 0;
      retained_pools_cleared = true;
    }
    VulkanTextureCache::AllocatorMemoryUsage texture_allocator_after =
        texture_cache_->GetAllocatorMemoryUsage();
    if (texture_allocator_limit &&
        texture_allocator_after.block_bytes > texture_allocator_limit) {
      texture_cache_->ClearCache();
      texture_allocator_after = texture_cache_->GetAllocatorMemoryUsage();
    }
    const uint64_t vulkan_heap_after_reclaimable =
        texture_allocator_after.heap_usage_bytes >
                excluded_sparse_shared_memory_usage
            ? texture_allocator_after.heap_usage_bytes -
                  excluded_sparse_shared_memory_usage
            : 0;
    const bool vulkan_heap_over_limit =
        vulkan_heap_limit && vulkan_heap_after_reclaimable > vulkan_heap_limit;
    if (vulkan_heap_over_limit || android_kgsl_limit_exceeded) {
      // Textures and render targets live in the Vulkan heap - clear them when
      // that is over its limit. KGSL pressure alone is pipeline driver memory;
      // see vulkan_kgsl_reclaim_clears_render_targets.
      if (vulkan_heap_over_limit ||
          cvars::vulkan_kgsl_reclaim_clears_render_targets) {
        texture_cache_->ClearCache();
        render_target_cache_->ClearCache("kgsl");
      }
      if (!android_kgsl_preserve_pipeline_cache) {
        pipeline_cache_->ClearCache();
        pipeline_cache_cleared = true;
        current_guest_graphics_pipeline_ = VK_NULL_HANDLE;
        current_guest_graphics_pipeline_layout_ = nullptr;
        current_external_graphics_pipeline_ = VK_NULL_HANDLE;
        current_guest_compute_pipeline_ = VK_NULL_HANDLE;
        current_guest_compute_pipeline_layout_ = nullptr;
        current_external_compute_pipeline_ = VK_NULL_HANDLE;
      } else {
        // Reclaim textures and render targets first. Only trim pipelines when
        // KGSL is still above the configured limit so short-lived spikes don't
        // force shader recompilation.
        android_kgsl_usage_ = read_android_gpu_memory_usage();
        android_kgsl_last_check_millis_ = android_kgsl_now_millis;
        texture_allocator_after = texture_cache_->GetAllocatorMemoryUsage();
        const uint64_t android_kgsl_after_reclaimable =
            android_kgsl_usage_ > excluded_sparse_shared_memory_usage
                ? android_kgsl_usage_ - excluded_sparse_shared_memory_usage
                : 0;
        const uint64_t vulkan_heap_after_cache_reclaimable =
            texture_allocator_after.heap_usage_bytes >
                    excluded_sparse_shared_memory_usage
                ? texture_allocator_after.heap_usage_bytes -
                      excluded_sparse_shared_memory_usage
                : 0;
        if ((android_kgsl_limit &&
             android_kgsl_after_reclaimable > android_kgsl_limit) ||
            (vulkan_heap_limit &&
             vulkan_heap_after_cache_reclaimable > vulkan_heap_limit)) {
          const size_t pipeline_count_before =
              pipeline_cache_->pipeline_count();
          const size_t pipeline_keep_count = std::max<size_t>(
              android_halo_experiment.kgsl_pipeline_min_count,
              (pipeline_count_before *
                   android_halo_experiment.kgsl_pipeline_keep_percent +
               99) /
                  100);
          if (pipeline_keep_count < pipeline_count_before) {
            pipelines_trimmed =
                pipeline_cache_->TrimCache(
                    pipeline_keep_count,
                    android_halo_experiment
                        .kgsl_reset_driver_pipeline_cache_on_trim);
            current_guest_graphics_pipeline_ = VK_NULL_HANDLE;
            current_guest_graphics_pipeline_layout_ = nullptr;
            current_external_graphics_pipeline_ = VK_NULL_HANDLE;
            android_kgsl_usage_ = read_android_gpu_memory_usage();
            android_kgsl_last_check_millis_ = android_kgsl_now_millis;
          }
        }

        const uint64_t android_kgsl_emergency_limit =
            android_kgsl_limit +
            (uint64_t(android_halo_experiment
                          .kgsl_pipeline_emergency_headroom_mb)
             << 20);
        const uint64_t android_kgsl_emergency_usage =
            android_kgsl_usage_ > excluded_sparse_shared_memory_usage
                ? android_kgsl_usage_ - excluded_sparse_shared_memory_usage
                : 0;
        if (android_kgsl_emergency_usage > android_kgsl_emergency_limit) {
          const size_t pipeline_count_before =
              pipeline_cache_->pipeline_count();
          const size_t pipeline_keep_count = std::min<size_t>(
              pipeline_count_before,
              android_halo_experiment.kgsl_pipeline_emergency_keep_count);
          XELOGW(
              "Android KGSL remains at {} MB raw / {} MB reclaimable after "
              "partial reclamation (emergency limit {} MB); emergency LRU "
              "retaining {} of {} pipelines and resetting the driver cache",
              (android_kgsl_usage_ + ((UINT64_C(1) << 20) - 1)) >> 20,
              (android_kgsl_emergency_usage + ((UINT64_C(1) << 20) - 1)) >> 20,
              android_kgsl_emergency_limit >> 20, pipeline_keep_count,
              pipeline_count_before);
          pipelines_trimmed +=
              pipeline_cache_->TrimCache(pipeline_keep_count, true, false);
          current_guest_graphics_pipeline_ = VK_NULL_HANDLE;
          current_guest_graphics_pipeline_layout_ = nullptr;
          current_external_graphics_pipeline_ = VK_NULL_HANDLE;
          android_kgsl_usage_ = read_android_gpu_memory_usage();
          android_kgsl_last_check_millis_ = android_kgsl_now_millis;
        }
      }
      current_graphics_descriptor_sets_bound_up_to_date_ = 0;
      current_compute_descriptor_sets_bound_up_to_date_ = 0;
      texture_allocator_after = texture_cache_->GetAllocatorMemoryUsage();
    }
    android_memory_last_reclaim_millis_ = android_kgsl_now_millis;
    android_last_reclaim_emergency_ = android_kgsl_emergency_pressure;
    android_kgsl_usage_ = read_android_gpu_memory_usage();
    android_kgsl_last_check_millis_ = android_kgsl_now_millis;
    // Seed the draw-path cache with the post-reclaim state.
    android_texture_allocator_usage_ =
        texture_cache_->GetAllocatorMemoryUsage();
    android_texture_allocator_usage_millis_ = android_kgsl_now_millis;
    android_texture_allocator_usage_valid_ = true;
    const uint64_t usage_after = texture_cache_->GetTotalHostMemoryUsage();
    const uint64_t android_kgsl_after_reclaimable =
        android_kgsl_usage_ > excluded_sparse_shared_memory_usage
            ? android_kgsl_usage_ - excluded_sparse_shared_memory_usage
            : 0;
    XELOGW(
        "Android Vulkan memory reclaimed {} MB payload; {} MB payload and {} "
        "MB VMA blocks retained; Vulkan heap={} MB KGSL raw/reclaimable={}/{} "
        "MB pipelines_trimmed={} pipelines_retained={} pipelines_deferred={} "
        "pipeline_cache_cleared={} retained_pools_cleared={}",
        (usage_before - usage_after) >> 20,
        (usage_after + ((UINT64_C(1) << 20) - 1)) >> 20,
        (texture_allocator_after.block_bytes + ((VkDeviceSize(1) << 20) - 1)) >>
            20,
        (texture_allocator_after.heap_usage_bytes +
         ((VkDeviceSize(1) << 20) - 1)) >>
            20,
        (android_kgsl_usage_ + ((UINT64_C(1) << 20) - 1)) >> 20,
        (android_kgsl_after_reclaimable + ((UINT64_C(1) << 20) - 1)) >> 20,
        pipelines_trimmed, pipeline_cache_->pipeline_count(),
        pipeline_cache_->deferred_pipeline_count(),
        uint32_t(pipeline_cache_cleared), uint32_t(retained_pools_cleared));
  }
#endif

  const ui::vulkan::VulkanDevice::Properties& device_properties =
      GetVulkanDevice()->properties();

  memexport_ranges_.clear();

  // Vertex shader analysis.
  auto vertex_shader = static_cast<VulkanShader*>(active_vertex_shader());
  if (!vertex_shader) {
    // Always need a vertex shader.
    XELOGE("TraceDiag IssueDraw: no active vertex shader");
    return false;
  }
  pipeline_cache_->AnalyzeShaderUcode(*vertex_shader);
  // TODO(Triang3l): If the shader uses memory export, but
  // vertexPipelineStoresAndAtomics is not supported, convert the vertex shader
  // to a compute shader and dispatch it after the draw if the draw doesn't use
  // tessellation.
  if (vertex_shader->memexport_eM_written() != 0 &&
      (device_properties.vertexPipelineStoresAndAtomics ||
       cvars::vulkan_memexport_compute)) {
    draw_util::AddMemExportRanges(regs, *vertex_shader, memexport_ranges_);
  }

  // Pixel shader analysis.
  bool primitive_polygonal = draw_util::IsPrimitivePolygonal(regs);
  bool is_rasterization_done =
      draw_util::IsRasterizationPotentiallyDone(regs, primitive_polygonal);
  VulkanShader* pixel_shader = nullptr;
  if (is_rasterization_done) {
    // See xenos::EdramMode for explanation why the pixel shader is only used
    // when it's kColorDepth here.
    if (edram_mode == xenos::EdramMode::kColorDepth) {
      pixel_shader = static_cast<VulkanShader*>(active_pixel_shader());
      if (pixel_shader) {
        pipeline_cache_->AnalyzeShaderUcode(*pixel_shader);
        if (!draw_util::IsPixelShaderNeededWithRasterization(*pixel_shader,
                                                             regs)) {
          pixel_shader = nullptr;
        }
      }
    }
  } else {
    // Disabling pixel shader for this case is also required by the pipeline
    // cache.
    if (memexport_ranges_.empty()) {
      // This draw has no effect.
      return true;
    }
  }
  if (pixel_shader && pixel_shader->memexport_eM_written() != 0 &&
      device_properties.fragmentStoresAndAtomics) {
    draw_util::AddMemExportRanges(regs, *pixel_shader, memexport_ranges_);
  }

  uint32_t ps_param_gen_pos = UINT32_MAX;
  uint32_t interpolator_mask =
      pixel_shader ? (vertex_shader->writes_interpolators() &
                      pixel_shader->GetInterpolatorInputMask(
                          regs.Get<reg::SQ_PROGRAM_CNTL>(),
                          regs.Get<reg::SQ_CONTEXT_MISC>(), ps_param_gen_pos))
                   : 0;

  PrimitiveProcessor::ProcessingResult primitive_processing_result;
  SpirvShaderTranslator::Modification vertex_shader_modification;
  SpirvShaderTranslator::Modification pixel_shader_modification;
  VulkanShader::VulkanTranslation* vertex_shader_translation;
  VulkanShader::VulkanTranslation* pixel_shader_translation;
  uint32_t normalized_color_mask;
  reg::RB_DEPTHCONTROL normalized_depth_control =
      draw_util::GetNormalizedDepthControl(regs);
  bool use_compute_memexport = false;

  // Two iterations because a submission (even the current one - in which case
  // it needs to be ended, and a new one must be started) may need to be awaited
  // in case of a sampler count overflow, and if that happens, all subsystem
  // updates done previously must be performed again because the updates done
  // before the awaiting may be referencing objects destroyed by
  // CompletedSubmissionUpdated.
  for (uint32_t i = 0; i < 2; ++i) {
    if (!BeginSubmission(true)) {
      XELOGE("TraceDiag IssueDraw: BeginSubmission failed");
      return false;
    }

    // Process primitives.
    if (!primitive_processor_->Process(primitive_processing_result)) {
      XELOGE("TraceDiag IssueDraw: primitive processing failed");
      return false;
    }
    if (!primitive_processing_result.host_draw_vertex_count) {
      // Nothing to draw.
      return true;
    }
    if (primitive_processing_result.IsTessellated() &&
        !device_properties.tessellationShader) {
      static bool warned_tessellation_unsupported = false;
      if (!warned_tessellation_unsupported) {
        XELOGW(
            "VulkanCommandProcessor: Skipping tessellated draws because the "
            "host Vulkan device does not support usable tessellation shaders");
        warned_tessellation_unsupported = true;
      }
      return true;
    }
    const bool memexport_pure_discard =
        !memexport_ranges_.empty() &&
        vertex_shader->memexport_eM_written() != 0 && !pixel_shader &&
        !primitive_processing_result.IsTessellated() &&
        !active_occlusion_query_.valid &&
        (!is_rasterization_done ||
         (!normalized_depth_control.z_enable &&
          !normalized_depth_control.stencil_enable));
    const auto orig_host_vs_type =
        primitive_processing_result.host_vertex_shader_type;
    const bool orig_vs_expansion =
        orig_host_vs_type ==
            Shader::HostVertexShaderType::kPointListAsTriangleStrip ||
        orig_host_vs_type ==
            Shader::HostVertexShaderType::kRectangleListAsTriangleStrip;
    const bool memexport_compute_index_supported =
        primitive_processing_result.guest_draw_vertex_count > 0 &&
        (primitive_processing_result.index_buffer_type ==
             PrimitiveProcessor::ProcessedIndexBufferType::kNone ||
         (primitive_processing_result.index_buffer_type ==
              PrimitiveProcessor::ProcessedIndexBufferType::kGuestDMA &&
          !primitive_processing_result.host_primitive_reset_enabled) ||
         (orig_vs_expansion &&
          (primitive_processing_result.index_buffer_type ==
               PrimitiveProcessor::ProcessedIndexBufferType::
                   kHostBuiltinForAuto ||
           primitive_processing_result.index_buffer_type ==
               PrimitiveProcessor::ProcessedIndexBufferType::
                   kHostBuiltinForDMA)));
    use_compute_memexport =
        (cvars::vulkan_memexport_compute ||
         !device_properties.vertexPipelineStoresAndAtomics) &&
        memexport_pure_discard && memexport_compute_index_supported;
    if (use_compute_memexport) {
      primitive_processing_result.host_vertex_shader_type =
          Shader::HostVertexShaderType::kMemExportCompute;
    } else if (cvars::vulkan_memexport_skip_point_expansion &&
               memexport_pure_discard &&
               orig_host_vs_type ==
                   Shader::HostVertexShaderType::kPointListAsTriangleStrip &&
               primitive_processing_result.index_buffer_type ==
                   PrimitiveProcessor::ProcessedIndexBufferType::
                       kHostBuiltinForAuto &&
               primitive_processing_result.guest_draw_vertex_count > 0) {
      primitive_processing_result.host_primitive_type =
          xenos::PrimitiveType::kPointList;
      primitive_processing_result.host_vertex_shader_type =
          Shader::HostVertexShaderType::kVertex;
      primitive_processing_result.host_draw_vertex_count =
          primitive_processing_result.guest_draw_vertex_count;
      primitive_processing_result.host_primitive_reset_enabled = false;
      primitive_processing_result.index_buffer_type =
          PrimitiveProcessor::ProcessedIndexBufferType::kNone;
      primitive_processing_result.host_index_buffer_handle = SIZE_MAX;
    }

    // TODO(Triang3l): Geometry-type-specific vertex shader, vertex shader as
    // compute.
    // Skip unsupported host vertex shader types (but allow tessellation types
    // through - they will be handled in pipeline creation or rejected there if
    // not fully supported yet).
    if (primitive_processing_result.host_vertex_shader_type !=
            Shader::HostVertexShaderType::kVertex &&
        primitive_processing_result.host_vertex_shader_type !=
            Shader::HostVertexShaderType::kMemExportCompute &&
        primitive_processing_result.host_vertex_shader_type !=
            Shader::HostVertexShaderType::kPointListAsTriangleStrip &&
        primitive_processing_result.host_vertex_shader_type !=
            Shader::HostVertexShaderType::kRectangleListAsTriangleStrip &&
        !Shader::IsHostVertexShaderTypeDomain(
            primitive_processing_result.host_vertex_shader_type)) {
      XELOGE("TraceDiag IssueDraw: unsupported host vertex shader type {}",
             uint32_t(primitive_processing_result.host_vertex_shader_type));
      return false;
    }

    // Compute which color render targets are used.
    normalized_color_mask =
        pixel_shader ? draw_util::GetNormalizedColorMask(
                           regs, pixel_shader->writes_color_targets())
                     : 0;

    // Shader modifications.
    vertex_shader_modification =
        pipeline_cache_->GetCurrentVertexShaderModification(
            *vertex_shader, primitive_processing_result.host_vertex_shader_type,
            interpolator_mask, ps_param_gen_pos != UINT32_MAX);
    pixel_shader_modification =
        pixel_shader ? pipeline_cache_->GetCurrentPixelShaderModification(
                           *pixel_shader, interpolator_mask, ps_param_gen_pos,
                           normalized_color_mask)
                     : SpirvShaderTranslator::Modification(0);

    // Translate the shaders now to obtain the sampler bindings.
    vertex_shader_translation = static_cast<VulkanShader::VulkanTranslation*>(
        vertex_shader->GetOrCreateTranslation(
            vertex_shader_modification.value));
    pixel_shader_translation =
        pixel_shader ? static_cast<VulkanShader::VulkanTranslation*>(
                           pixel_shader->GetOrCreateTranslation(
                               pixel_shader_modification.value))
                     : nullptr;
    if (!pipeline_cache_->EnsureShadersTranslated(vertex_shader_translation,
                                                  pixel_shader_translation)) {
      XELOGE("TraceDiag IssueDraw: shader translation failed");
      return false;
    }

    // Obtain the samplers. Note that the bindings don't depend on the shader
    // modification, so if on the second iteration of this loop it becomes
    // different for some reason (like a race condition with the guest in index
    // buffer processing in the primitive processor resulting in different host
    // vertex shader types), the bindings will stay the same.
    // TODO(Triang3l): Sampler caching and reuse for adjacent draws within one
    // submission.
    uint32_t samplers_overflowed_count = 0;
    for (uint32_t j = 0; j < 2; ++j) {
      std::vector<std::pair<VulkanTextureCache::SamplerParameters, VkSampler>>&
          shader_samplers =
              j ? current_samplers_pixel_ : current_samplers_vertex_;
      if (!i) {
        shader_samplers.clear();
      }
      const VulkanShader* shader = j ? pixel_shader : vertex_shader;
      if (!shader) {
        continue;
      }
      const std::vector<VulkanShader::SamplerBinding>& shader_sampler_bindings =
          shader->GetSamplerBindingsAfterTranslation();
      if (!i) {
        shader_samplers.reserve(shader_sampler_bindings.size());
        for (const VulkanShader::SamplerBinding& shader_sampler_binding :
             shader_sampler_bindings) {
          shader_samplers.emplace_back(
              texture_cache_->GetSamplerParameters(shader_sampler_binding),
              VK_NULL_HANDLE);
        }
      }
      for (std::pair<VulkanTextureCache::SamplerParameters, VkSampler>&
               shader_sampler_pair : shader_samplers) {
        // UseSampler calls are needed even on the second iteration in case the
        // submission was broken (and thus the last usage submission indices for
        // the used samplers need to be updated) due to an overflow within one
        // submission. Though sampler overflow is a very rare situation overall.
        bool sampler_overflowed;
        VkSampler shader_sampler = texture_cache_->UseSampler(
            shader_sampler_pair.first, sampler_overflowed);
        shader_sampler_pair.second = shader_sampler;
        if (shader_sampler == VK_NULL_HANDLE) {
          if (!sampler_overflowed || i) {
            // If !sampler_overflowed, just failed to create a sampler for some
            // reason.
            // If i == 1, an overflow has happened twice, can't recover from it
            // anymore (would enter an infinite loop otherwise if the number of
            // attempts was not limited to 2). Possibly too many unique samplers
            // in one draw, or failed to await submission completion.
            XELOGE("TraceDiag IssueDraw: descriptor/sampler overflow");
            return false;
          }
          ++samplers_overflowed_count;
        }
      }
    }
    if (!samplers_overflowed_count) {
      break;
    }
    assert_zero(i);
    // Free space for as many samplers as how many haven't been allocated
    // successfully - obtain the submission index that needs to be awaited to
    // reuse `samplers_overflowed_count` slots. This must be done after all the
    // UseSampler calls, not inside the loop calling UseSampler, because earlier
    // UseSampler calls may "mark for deletion" some samplers that later
    // UseSampler calls in the loop may actually demand.
    uint64_t sampler_overflow_await_submission =
        texture_cache_->GetSubmissionToAwaitOnSamplerOverflow(
            samplers_overflowed_count);
    assert_true(sampler_overflow_await_submission <= GetCurrentSubmission());
    CheckSubmissionCompletionAndDeviceLoss(sampler_overflow_await_submission);
  }

  // Diagnostic telemetry for memexport draws when GPU timing is enabled.
  if (cvars::vulkan_gpu_timing && !memexport_ranges_.empty()) {
    struct MemExportDrawStats {
      uint64_t draws = 0;
      uint64_t verts = 0;
      uint32_t min_verts = UINT32_MAX;
      uint32_t max_verts = 0;
      uint64_t indexed = 0;
      uint64_t compute = 0;
      uint64_t loop15_count_sum = 0;
      uint32_t loop15_count_min = UINT32_MAX;
      uint32_t loop15_count_max = 0;
      uint32_t last_loop15 = 0;
      uint32_t b20_on = 0;
      uint32_t b22_on = 0;
      uint32_t last_prim = 0;
    };
    static std::unordered_map<uint64_t, MemExportDrawStats> me_stats;
    static uint64_t me_last_log_ms = 0;
    const uint64_t vs_hash = vertex_shader->ucode_data_hash();
    MemExportDrawStats& st = me_stats[vs_hash];
    const uint32_t vcnt = primitive_processing_result.guest_draw_vertex_count;
    ++st.draws;
    st.verts += vcnt;
    st.min_verts = std::min(st.min_verts, vcnt);
    st.max_verts = std::max(st.max_verts, vcnt);
    if (primitive_processing_result.index_buffer_type !=
            PrimitiveProcessor::ProcessedIndexBufferType::kNone &&
        primitive_processing_result.index_buffer_type !=
            PrimitiveProcessor::ProcessedIndexBufferType::kHostBuiltinForAuto) {
      ++st.indexed;
    }
    if (use_compute_memexport) {
      ++st.compute;
    }
    const uint32_t loop15 = regs[XE_GPU_REG_SHADER_CONSTANT_LOOP_00 + 15];
    const uint32_t loop15_cnt = loop15 & 0xFFu;
    st.loop15_count_sum += loop15_cnt;
    st.loop15_count_min = std::min(st.loop15_count_min, loop15_cnt);
    st.loop15_count_max = std::max(st.loop15_count_max, loop15_cnt);
    st.last_loop15 = loop15;
    const uint32_t bool0 = regs[XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031];
    if (bool0 & (1u << 20)) ++st.b20_on;
    if (bool0 & (1u << 22)) ++st.b22_on;
    st.last_prim = uint32_t(prim_type);
    const uint64_t now_ms = xe::Clock::QueryHostUptimeMillis();
    if (!me_last_log_ms) {
      me_last_log_ms = now_ms;
    } else if (now_ms - me_last_log_ms >= 5000) {
      for (const auto& entry : me_stats) {
        const MemExportDrawStats& s = entry.second;
        if (!s.draws) continue;
        XELOGI(
            "MemExportStats VS {:016X}: draws={} verts={} (min={} avg={:.1f} "
            "max={}) indexed={} compute={} prim={} loop15_cnt(min/avg/max)="
            "{}/{:.1f}/{} last_loop15=0x{:08X} b20={} b22={}",
            entry.first, s.draws, s.verts, s.min_verts,
            double(s.verts) / double(s.draws), s.max_verts, s.indexed,
            s.compute, s.last_prim, s.loop15_count_min,
            double(s.loop15_count_sum) / double(s.draws), s.loop15_count_max,
            s.last_loop15, s.b20_on, s.b22_on);
      }
      me_stats.clear();
      me_last_log_ms = now_ms;
    }
  }

  // Pure rasterizer-discard memory export compute dispatch path.
  if (use_compute_memexport) {
    VkPipeline compute_pipeline = VK_NULL_HANDLE;
    const VulkanPipelineCache::PipelineLayoutProvider*
        compute_pipeline_layout_provider = nullptr;
    if (!pipeline_cache_->ConfigureComputeMemExportPipeline(
            vertex_shader_translation, &compute_pipeline,
            &compute_pipeline_layout_provider)) {
      XELOGE("IssueDraw: ConfigureComputeMemExportPipeline failed for VS={:016X}",
             vertex_shader->ucode_data_hash());
      return false;
    }

    if (debug_markers_enabled_) {
      char label[draw_util::kDebugMarkerLabelMaxLength];
      draw_util::FormatDrawDebugMarker(
          label, sizeof(label), prim_type, primitive_processing_result,
          vertex_shader->ucode_data_hash(), 0);
      PushDebugMarker("CS %s", label);
    }

    // Request any vertex textures (e.g. tf22 curve/noise lookup tables).
    uint32_t used_texture_mask =
        vertex_shader->GetUsedTextureMaskAfterTranslation();
    if (used_texture_mask) {
      texture_cache_->RequestTextures(used_texture_mask);
    }

    // Ensure vertex buffers are resident.
    const Shader::ConstantRegisterMap& constant_map_vertex =
        vertex_shader->constant_register_map();
    for (uint32_t i = 0; i < xe::countof(constant_map_vertex.vertex_fetch_bitmap);
         ++i) {
      uint32_t vfetch_bits_remaining = constant_map_vertex.vertex_fetch_bitmap[i];
      uint32_t j;
      while (xe::bit_scan_forward(vfetch_bits_remaining, &j)) {
        vfetch_bits_remaining = xe::clear_lowest_bit(vfetch_bits_remaining);
        uint32_t vfetch_index = i * 32 + j;
        xenos::xe_gpu_vertex_fetch_t vfetch_constant =
            regs.GetVertexFetch(vfetch_index);
        if (vfetch_constant.type != xenos::FetchConstantType::kVertex &&
            !(vfetch_constant.type ==
                  xenos::FetchConstantType::kInvalidVertex &&
              cvars::gpu_allow_invalid_fetch_constants) &&
            !cvars::gpu_allow_invalid_fetch_constants) {
          PopDebugMarker();
          return false;
        }
        uint32_t address = vfetch_constant.address;
        uint32_t size = vfetch_constant.size;
        if (!shared_memory_->RequestRange(address << 2, size << 2)) {
          PopDebugMarker();
          return false;
        }
      }
    }

    // Request memexport target ranges.
    uint32_t memexport_extent_start = UINT32_MAX, memexport_extent_end = 0;
    for (const draw_util::MemExportRange& memexport_range : memexport_ranges_) {
      uint32_t memexport_range_base_bytes = memexport_range.base_address_dwords
                                            << 2;
      if (!shared_memory_->RequestRange(memexport_range_base_bytes,
                                        memexport_range.size_bytes)) {
        PopDebugMarker();
        return false;
      }
      memexport_extent_start =
          std::min(memexport_extent_start, memexport_range_base_bytes);
      memexport_extent_end =
          std::max(memexport_extent_end,
                   memexport_range_base_bytes + memexport_range.size_bytes);
    }

    // End any active graphics render pass before binding/dispatching compute.
    EndRenderPass();

    auto compute_pipeline_layout =
        static_cast<const PipelineLayout*>(compute_pipeline_layout_provider);
    if (current_guest_compute_pipeline_ != compute_pipeline) {
      deferred_command_buffer_.CmdVkBindPipeline(
          VK_PIPELINE_BIND_POINT_COMPUTE, compute_pipeline);
      current_guest_compute_pipeline_ = compute_pipeline;
      current_external_compute_pipeline_ = VK_NULL_HANDLE;
    }
    if (current_guest_compute_pipeline_layout_ != compute_pipeline_layout) {
      if (current_guest_compute_pipeline_layout_) {
        uint32_t descriptor_sets_kept =
            uint32_t(SpirvShaderTranslator::kDescriptorSetCount);
        if (current_guest_compute_pipeline_layout_
                ->descriptor_set_layout_textures_vertex_ref() !=
            compute_pipeline_layout
                ->descriptor_set_layout_textures_vertex_ref()) {
          descriptor_sets_kept = std::min(
              descriptor_sets_kept,
              uint32_t(SpirvShaderTranslator::kDescriptorSetTexturesVertex));
        }
        current_compute_descriptor_sets_bound_up_to_date_ &=
            (UINT32_C(1) << descriptor_sets_kept) - 1;
      } else {
        current_compute_descriptor_sets_bound_up_to_date_ = 0;
      }
      current_guest_compute_pipeline_layout_ = compute_pipeline_layout;
    }

    draw_util::ViewportInfo dummy_viewport_info = {};
    UpdateSystemConstantValues(primitive_polygonal, primitive_processing_result,
                               false, dummy_viewport_info, used_texture_mask,
                               normalized_depth_control, 0);
    if (!UpdateBindings(vertex_shader, nullptr, /*is_compute=*/true)) {
      PopDebugMarker();
      return false;
    }

    if (memexport_extent_start < memexport_extent_end) {
      static thread_local std::vector<std::pair<uint32_t, uint32_t>>
          memexport_exact_ranges;
      memexport_exact_ranges.clear();
      for (const draw_util::MemExportRange& memexport_range :
           memexport_ranges_) {
        memexport_exact_ranges.emplace_back(
            memexport_range.base_address_dwords << 2,
            memexport_range.size_bytes);
      }
      shared_memory_->Use(
          VulkanSharedMemory::Usage::kGuestDrawReadWrite,
          std::make_pair(memexport_extent_start,
                         memexport_extent_end - memexport_extent_start),
          true, &memexport_exact_ranges);
    } else {
      shared_memory_->Use(VulkanSharedMemory::Usage::kRead, {}, true);
    }

    SubmitBarriers(true);

    const uint32_t group_size = std::clamp(
        cvars::vulkan_memexport_compute_group_size, uint32_t(1),
        uint32_t(1024));
    const uint32_t group_count_x =
        (primitive_processing_result.guest_draw_vertex_count + group_size - 1) /
        group_size;
    deferred_command_buffer_.CmdVkDispatch(group_count_x, 1, 1);

    shared_memory_->CommitPendingPassReads();
    PopDebugMarker();

    {
      DeferredCommandBuffer::WorkStats& memexport_work_stats =
          DeferredCommandBuffer::work_stats();
      ++memexport_work_stats.memexport_draws;
      ++memexport_work_stats.memexport_discard_draws;
      memexport_work_stats.memexport_vertices +=
          primitive_processing_result.guest_draw_vertex_count;
    }
    for (const draw_util::MemExportRange& memexport_range : memexport_ranges_) {
      shared_memory_->RangeWrittenByGpu(memexport_range.base_address_dwords << 2,
                                        memexport_range.size_bytes);
    }
    if (GetGPUSetting(GPUSetting::ReadbackMemexport)) {
      uint32_t memexport_total_size = 0;
      for (const draw_util::MemExportRange& memexport_range :
           memexport_ranges_) {
        memexport_total_size += memexport_range.size_bytes;
      }
      if (memexport_total_size > 0) {
        if (cvars::readback_memexport_fast) {
          IssueDraw_MemexportReadbackFastPath(memexport_total_size);
        } else {
          IssueDraw_MemexportReadbackFullPath(memexport_total_size);
        }
      }
    }
    return true;
  }

  // Set up the render targets - this may perform dispatches and draws.

  // vulkan_fast_clear_msaa_depth_alias: XDK D3DDevice::Clear clears 1x MSAA
  // depth/stencil buffers using a 4x (or 2x) MSAA rectangle list draw. If the
  // touched EDRAM tile range is already owned by the matching 1x MSAA depth
  // render target, execute vkCmdClearAttachments directly on the 1x target in
  // 2x coordinates instead of forcing a 1x -> MSAA -> 1x transfer round-trip.
  if (cvars::vulkan_fast_clear_msaa_depth_alias && is_rasterization_done &&
      !pixel_shader && !normalized_color_mask && memexport_ranges_.empty() &&
      (edram_mode == xenos::EdramMode::kColorDepth ||
       edram_mode == xenos::EdramMode::kDepthOnly) &&
      !active_occlusion_query_.valid &&
      render_target_cache_->GetPath() ==
          RenderTargetCache::Path::kHostRenderTargets &&
      texture_cache_->draw_resolution_scale_x() == 1 &&
      texture_cache_->draw_resolution_scale_y() == 1 &&
      !cvars::vulkan_debug_framebuffer_max_height &&
      !cvars::vulkan_debug_tiny_scissor &&
      !(cvars::vulkan_debug_scissor_fraction > 0.0 &&
        cvars::vulkan_debug_scissor_fraction < 1.0)) {
    auto vgt_draw_initiator = regs.Get<reg::VGT_DRAW_INITIATOR>();
    auto rb_surface_info = regs.Get<reg::RB_SURFACE_INFO>();
    if (vgt_draw_initiator.prim_type == xenos::PrimitiveType::kRectangleList &&
        vgt_draw_initiator.num_indices == 3 && rb_surface_info.surface_pitch &&
        (rb_surface_info.msaa_samples == xenos::MsaaSamples::k4X ||
         rb_surface_info.msaa_samples == xenos::MsaaSamples::k2X)) {
      const bool writes_depth =
          normalized_depth_control.z_enable &&
          normalized_depth_control.z_write_enable &&
          normalized_depth_control.zfunc == xenos::CompareFunction::kAlways &&
          !regs.Get<reg::PA_SU_SC_MODE_CNTL>().poly_offset_para_enable;
      const bool keeps_depth =
          !normalized_depth_control.z_enable ||
          (!normalized_depth_control.z_write_enable &&
           normalized_depth_control.zfunc == xenos::CompareFunction::kAlways);
      auto is_stencil_const_overwrite = [](xenos::CompareFunction func,
                                           xenos::StencilOp zpass_op,
                                           uint32_t write_mask) -> bool {
        return func == xenos::CompareFunction::kAlways &&
               (zpass_op == xenos::StencilOp::kReplace ||
                zpass_op == xenos::StencilOp::kZero) &&
               write_mask == 0xFF;
      };
      const auto front_stencil = regs.Get<reg::RB_STENCILREFMASK>();
      const uint32_t front_stencil_val =
          normalized_depth_control.stencilzpass == xenos::StencilOp::kZero
              ? 0u
              : uint32_t(front_stencil.stencilref);
      bool writes_stencil = false;
      if (normalized_depth_control.stencil_enable &&
          is_stencil_const_overwrite(normalized_depth_control.stencilfunc,
                                     normalized_depth_control.stencilzpass,
                                     front_stencil.stencilwritemask)) {
        if (!normalized_depth_control.backface_enable) {
          writes_stencil = true;
        } else {
          const auto back_stencil =
              regs.Get<reg::RB_STENCILREFMASK>(XE_GPU_REG_RB_STENCILREFMASK_BF);
          const uint32_t back_stencil_val =
              normalized_depth_control.stencilzpass_bf ==
                      xenos::StencilOp::kZero
                  ? 0u
                  : uint32_t(back_stencil.stencilref);
          writes_stencil =
              is_stencil_const_overwrite(
                  normalized_depth_control.stencilfunc_bf,
                  normalized_depth_control.stencilzpass_bf,
                  back_stencil.stencilwritemask) &&
              back_stencil_val == front_stencil_val;
        }
      }
      const bool keeps_stencil = !normalized_depth_control.stencil_enable;
      if ((writes_depth || keeps_depth) && (writes_stencil || keeps_stencil) &&
          (writes_depth || writes_stencil)) {
        int32_t covered_left, covered_top, covered_right, covered_bottom;
        float rect_z = 0.0f;
        bool exact_pixel_aligned = false;
        if (render_target_cache_->EstimateSingleRectangleDrawCoveredPixels(
                *vertex_shader, covered_left, covered_top, covered_right,
                covered_bottom, &rect_z, &exact_pixel_aligned) &&
            exact_pixel_aligned) {
          draw_util::ViewportInfo fast_vp_info;
          draw_util::GetViewportInfoArgs fast_gviargs{};
          fast_gviargs.Setup(
              1, 1, texture_cache_->draw_resolution_scale_x_divisor(),
              texture_cache_->draw_resolution_scale_y_divisor(), false,
              device_properties.maxViewportDimensions[0],
              device_properties.maxViewportDimensions[1], true,
              normalized_depth_control, false, true, false);
          fast_gviargs.SetupRegisterValues(regs);
          draw_util::GetHostViewportInfo(&fast_gviargs, fast_vp_info);

          draw_util::Scissor fast_scissor;
          draw_util::GetScissor(regs, fast_scissor);
          int64_t x0 = std::max<int64_t>(
              {covered_left, fast_scissor.offset[0], fast_vp_info.xy_offset[0],
               0});
          int64_t x1 = std::min<int64_t>(
              {covered_right,
               int64_t(fast_scissor.offset[0]) + fast_scissor.extent[0],
               int64_t(fast_vp_info.xy_offset[0]) + fast_vp_info.xy_extent[0]});
          int64_t y0 = std::max<int64_t>(
              {covered_top, fast_scissor.offset[1], fast_vp_info.xy_offset[1],
               0});
          int64_t y1 = std::min<int64_t>(
              {covered_bottom,
               int64_t(fast_scissor.offset[1]) + fast_scissor.extent[1],
               int64_t(fast_vp_info.xy_offset[1]) + fast_vp_info.xy_extent[1]});

          bool z_valid = true;
          float host_z = 0.0f;
          if (writes_depth) {
            float z_ndc =
                rect_z * fast_vp_info.ndc_scale[2] + fast_vp_info.ndc_offset[2];
            host_z = z_ndc * (fast_vp_info.z_max - fast_vp_info.z_min) +
                     fast_vp_info.z_min;
            z_valid = std::isfinite(z_ndc) && z_ndc >= 0.0f && z_ndc <= 1.0f &&
                      std::isfinite(host_z) && host_z >= 0.0f && host_z <= 1.0f;
          }
          if (z_valid && x0 < x1 && y0 < y1 &&
              fast_vp_info.xy_extent[0] && fast_vp_info.xy_extent[1]) {
            const uint32_t msaa_samples_x_log2 =
                rb_surface_info.msaa_samples == xenos::MsaaSamples::k4X ? 1u
                                                                        : 0u;
            const uint32_t scale_x = 1u << msaa_samples_x_log2;
            const uint32_t scale_y = 2u;
            const uint32_t pitch_tiles_at_32bpp =
                ((uint32_t(rb_surface_info.surface_pitch)
                  << msaa_samples_x_log2) +
                 (xenos::kEdramTileWidthSamples - 1)) /
                xenos::kEdramTileWidthSamples;
            auto rb_depth_info = regs.Get<reg::RB_DEPTH_INFO>();
            if (render_target_cache_->TryFastClearDepthAlias1x(
                    rb_depth_info.depth_base, pitch_tiles_at_32bpp,
                    rb_depth_info.depth_format, uint32_t(x0) * scale_x,
                    uint32_t(y0) * scale_y, uint32_t(x1 - x0) * scale_x,
                    uint32_t(y1 - y0) * scale_y, writes_depth, host_z,
                    writes_stencil, front_stencil_val,
                    vertex_shader->ucode_data_hash())) {
              return true;
            }
          }
        }
      }
    }
  }
  // vulkan_transfer_skip_overwritten_by_clear_draw: let the render target
  // cache defer the transfers to the depth render target for clear draws
  // until the draw is about to be recorded (below, before entering its render
  // pass). The diagnostic options changing what the host draws disable this.
  // vulkan_clear_draw_load_elision uses the same check.
  const VulkanRenderTargetCache::DepthOverwriteState clear_draw_state =
      GetClearDrawDepthOverwriteState(
          regs, is_rasterization_done, pixel_shader != nullptr,
          !memexport_ranges_.empty(), normalized_depth_control,
          normalized_color_mask,
          render_target_cache_->GetPath() ==
                  RenderTargetCache::Path::kHostRenderTargets &&
              texture_cache_->draw_resolution_scale_x() == 1 &&
              texture_cache_->draw_resolution_scale_y() == 1 &&
              !cvars::vulkan_debug_framebuffer_max_height &&
              !(cvars::vulkan_debug_scissor_fraction > 0.0 &&
                cvars::vulkan_debug_scissor_fraction < 1.0));
  render_target_cache_->SetNextUpdateDepthOverwriteState(clear_draw_state);
  if (!render_target_cache_->Update(is_rasterization_done,
                                    normalized_depth_control,
                                    normalized_color_mask, *vertex_shader)) {
    XELOGE("TraceDiag IssueDraw: render target update failed");
    return false;
  }
  if (ShouldSkipDrawAfterSetupForDump()) {
    return true;
  }

#if XE_PLATFORM_ANDROID
  bool android_targets_base_1350 = false;
  bool android_logged_rt_draw = false;
  android_base1350_draw_context_ = {};
  uint32_t android_base1350_draw_sequence = 0;
  uint32_t android_base1350_target_base = 0;
  uint32_t android_base1350_target_pitch = 0;
  uint32_t android_base1350_target_format = 0;
  uint32_t android_base1350_target_msaa = 0;
  uint32_t android_base1350_target_width = 0;
  if (render_target_cache_->GetPath() ==
      RenderTargetCache::Path::kHostRenderTargets) {
    auto rb_surface_info = regs.Get<reg::RB_SURFACE_INFO>();
    // Poll the live probe file by time, not every 64 draws: two failed
    // /sdcard opens per poll were ~4% of the GPU command thread.
    static uint64_t android_base675_probe_next_poll_millis = 0;
    static uint32_t android_base675_probe_mode =
        AndroidHaloLiveBase675ProbeMode().load(std::memory_order_relaxed);
    static uint64_t android_base675_probe_hash =
        GetAndroidHaloExperiment().base675_draw_probe_hash;
    static uint32_t android_base675_probe_log_count = 0;
    if (android_kgsl_now_millis >= android_base675_probe_next_poll_millis) {
      android_base675_probe_next_poll_millis = android_kgsl_now_millis + 500;
      uint32_t new_probe_mode =
          GetAndroidHaloExperiment().base675_draw_probe_mode;
      uint64_t new_probe_hash =
          GetAndroidHaloExperiment().base675_draw_probe_hash;
      constexpr const char* kProbePaths[] = {
          "/sdcard/Android/data/jp.xenios.emulator.github.debug/files/"
          "halo_scene_probe.txt",
          "/sdcard/Android/data/jp.xenios.emulator.github/files/"
          "halo_scene_probe.txt",
      };
      for (const char* probe_path : kProbePaths) {
        std::ifstream probe_file(probe_path);
        uint32_t file_probe_mode;
        if (probe_file >> file_probe_mode) {
          new_probe_mode = std::min(file_probe_mode, uint32_t(15));
          std::string file_probe_hash;
          if (probe_file >> file_probe_hash) {
            new_probe_hash =
                uint64_t(std::strtoull(file_probe_hash.c_str(), nullptr, 0));
          }
          break;
        }
      }
      if (new_probe_mode != android_base675_probe_mode ||
          new_probe_hash != android_base675_probe_hash) {
        XELOGI(
            "HaloCompat live base675 probe mode {} -> {} hash "
            "0x{:016X} -> 0x{:016X}",
            android_base675_probe_mode, new_probe_mode,
            android_base675_probe_hash, new_probe_hash);
        android_base675_probe_mode = new_probe_mode;
        AndroidHaloLiveBase675ProbeMode().store(new_probe_mode,
                                                std::memory_order_relaxed);
        android_base675_probe_hash = new_probe_hash;
        android_base675_probe_log_count = 0;
      }
    }
    for (uint32_t rt_index = 0; rt_index < xenos::kMaxColorRenderTargets;
         ++rt_index) {
      uint32_t rt_write_mask = (normalized_color_mask >> (rt_index * 4)) & 0xF;
      if (!rt_write_mask) {
        continue;
      }
      auto rb_color_info = regs.Get<reg::RB_COLOR_INFO>(
          reg::RB_COLOR_INFO::rt_register_indices[rt_index]);
      const bool android_targets_this_base_1350 =
          rb_color_info.color_base == 1350;
      android_targets_base_1350 |= android_targets_this_base_1350;
      bool is_64bpp = xenos::IsColorRenderTargetFormat64bpp(
          rb_color_info.color_format);
      const uint32_t android_target_pitch = xenos::GetSurfacePitchTiles(
          rb_surface_info.surface_pitch, rb_surface_info.msaa_samples,
          is_64bpp);
      const bool android_tracks_menu_opaque_source =
          GetAndroidHaloExperiment().log_texture_bindings &&
          rb_color_info.color_base == 0 && android_target_pitch == 29 &&
          rb_surface_info.msaa_samples == xenos::MsaaSamples::k1X &&
          rb_color_info.color_format ==
              xenos::ColorRenderTargetFormat::k_8_8_8_8 &&
          prim_type == xenos::PrimitiveType::kRectangleList &&
          vertex_shader->ucode_data_hash() == UINT64_C(0x1E6883FCCDE1F688) &&
          pixel_shader &&
          pixel_shader->ucode_data_hash() == UINT64_C(0xA4A965C189287B99);
      const bool android_tracks_base1350_source =
          android_targets_this_base_1350 &&
          !GetAndroidHaloExperiment().menu_transfer_in_draw_pass;
      if (android_tracks_base1350_source ||
          android_tracks_menu_opaque_source) {
        android_base1350_target_base = rb_color_info.color_base;
        android_base1350_target_pitch = android_target_pitch;
        android_base1350_target_format = uint32_t(rb_color_info.color_format);
        android_base1350_target_msaa = uint32_t(rb_surface_info.msaa_samples);
        android_base1350_target_width = rb_surface_info.surface_pitch;
        if (GetAndroidHaloExperiment().log_texture_bindings) {
          static uint32_t android_base1350_draw_counter = 0;
          android_base1350_draw_sequence = ++android_base1350_draw_counter;
          if (android_tracks_menu_opaque_source &&
              android_base1350_draw_sequence <= 128) {
            XELOGI(
                "MENU_OPAQUE_SOURCE_TRACE draw={} base={} pitch={} vs=0x{:016X} "
                "ps=0x{:016X}",
                android_base1350_draw_sequence,
                android_base1350_target_base,
                android_base1350_target_pitch,
                vertex_shader->ucode_data_hash(),
                pixel_shader->ucode_data_hash());
          }
        }
        android_base1350_draw_context_.valid = true;
        android_base1350_draw_context_.draw_sequence =
            android_base1350_draw_sequence;
        android_base1350_draw_context_.target_base =
            android_base1350_target_base;
        android_base1350_draw_context_.target_pitch =
            android_base1350_target_pitch;
        android_base1350_draw_context_.target_format =
            android_base1350_target_format;
        android_base1350_draw_context_.target_msaa =
            android_base1350_target_msaa;
        android_base1350_draw_context_.target_width =
            android_base1350_target_width;
      }
      if (GetAndroidHaloExperiment().log_draws ||
          (GetAndroidHaloExperiment().log_base675_draw_state &&
           rb_color_info.color_base == 675) ||
          (GetAndroidHaloExperiment().log_base0_draw_state &&
           rb_color_info.color_base == 0)) {
        static uint32_t android_draw_log_count = 0;
        static uint32_t android_base675_draw_log_count = 0;
        static uint32_t android_base0_draw_log_count = 0;
        // Narrow to Reach's 7e3 scene formats (fmt=3/12) - base 675 is a
        // reused scratch address hit by many unrelated passes (menus, UI,
        // LUTs) first; without this filter a flat counter cap exhausts long
        // before real gameplay's scene draws are ever reached.
        bool android_want_base675_log =
            GetAndroidHaloExperiment().log_base675_draw_state &&
            rb_color_info.color_base == 675 &&
            (rb_color_info.color_format ==
                 xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT ||
             rb_color_info.color_format ==
                 xenos::ColorRenderTargetFormat::
                     k_2_10_10_10_FLOAT_AS_16_16_16_16) &&
            android_base675_draw_log_count < 4096;
        bool android_want_base0_log =
            GetAndroidHaloExperiment().log_base0_draw_state &&
            rb_color_info.color_base == 0 &&
            android_base0_draw_log_count < 4096;
        bool android_want_general_log =
            GetAndroidHaloExperiment().log_draws && android_draw_log_count < 768 &&
            (rb_color_info.color_base == 1350 || android_draw_log_count < 96);
        if (android_want_general_log || android_want_base675_log ||
            android_want_base0_log) {
          bool is_64bpp =
              xenos::IsColorRenderTargetFormat64bpp(rb_color_info.color_format);
          uint32_t pitch_tiles = xenos::GetSurfacePitchTiles(
              rb_surface_info.surface_pitch, rb_surface_info.msaa_samples,
              is_64bpp);
          // WO26 Probe A: also log the guest blend-control fields for this RT
          // slot so a write-mask-vs-blend mismatch (or blend silently
          // disabling B/A) is visible directly, not just inferred from the
          // write mask value.
          auto blend_control = regs.Get<reg::RB_BLENDCONTROL>(
              reg::RB_BLENDCONTROL::rt_register_indices[rt_index]);
          bool android_blend_enabled =
              rt_write_mask != 0 &&
              (uint32_t(blend_control.color_srcblend) != 1 /* kOne */ ||
               uint32_t(blend_control.color_destblend) != 0 /* kZero */ ||
               uint32_t(blend_control.color_comb_fcn) != 0 /* kAdd */ ||
               uint32_t(blend_control.alpha_srcblend) != 1 ||
               uint32_t(blend_control.alpha_destblend) != 0 ||
               uint32_t(blend_control.alpha_comb_fcn) != 0);
          XELOGI(
              "Android draw {}: prim={} index_count={} host_vertices={} "
              "edram_mode={} raster={} color_mask=0x{:X} rt{} write=0x{:X} "
              "base={} pitch={} msaa={} fmt={} exp_bias={} surface_pitch={} "
              "surface_msaa={} blend_enabled={} color_srcblend={} "
              "color_destblend={} color_comb_fcn={} alpha_srcblend={} "
              "alpha_destblend={} alpha_comb_fcn={} vs=0x{:016X} ps=0x{:016X}",
              android_want_base0_log
                  ? android_base0_draw_log_count
                  : (android_want_base675_log ? android_base675_draw_log_count
                                              : android_draw_log_count),
              uint32_t(prim_type), index_count,
              primitive_processing_result.host_draw_vertex_count,
              uint32_t(edram_mode), uint32_t(is_rasterization_done),
              normalized_color_mask, rt_index, rt_write_mask,
              rb_color_info.color_base, pitch_tiles,
              uint32_t(rb_surface_info.msaa_samples),
              uint32_t(rb_color_info.color_format),
              int32_t(rb_color_info.color_exp_bias),
              uint32_t(rb_surface_info.surface_pitch),
              uint32_t(rb_surface_info.msaa_samples),
              uint32_t(android_blend_enabled),
              uint32_t(blend_control.color_srcblend),
              uint32_t(blend_control.color_destblend),
              uint32_t(blend_control.color_comb_fcn),
              uint32_t(blend_control.alpha_srcblend),
              uint32_t(blend_control.alpha_destblend),
              uint32_t(blend_control.alpha_comb_fcn),
              vertex_shader->ucode_data_hash(),
              pixel_shader ? pixel_shader->ucode_data_hash() : 0);
          if (android_want_general_log) {
            ++android_draw_log_count;
          }
          if (android_want_base675_log) {
            ++android_base675_draw_log_count;
          }
          if (android_want_base0_log) {
            ++android_base0_draw_log_count;
          }
          android_logged_rt_draw = true;
        }
      }
      const bool android_menu_base0_draw =
          rb_color_info.color_base == 0 &&
          rb_color_info.color_format ==
              xenos::ColorRenderTargetFormat::k_8_8_8_8 &&
          rb_surface_info.surface_pitch == 2320 &&
          rb_surface_info.msaa_samples == xenos::MsaaSamples::k1X;
      const bool android_skip_menu_rectangle =
          android_menu_base0_draw &&
          GetAndroidHaloExperiment().menu_skip_base0_rectangle_draw &&
          prim_type == xenos::PrimitiveType::kRectangleList &&
          vertex_shader->ucode_data_hash() == UINT64_C(0x1E6883FCCDE1F688) &&
          pixel_shader &&
          pixel_shader->ucode_data_hash() == UINT64_C(0xA4A965C189287B99);
      const bool android_skip_menu_triangle_fan =
          android_menu_base0_draw &&
          GetAndroidHaloExperiment().menu_skip_base0_triangle_fan_draw &&
          prim_type == xenos::PrimitiveType::kTriangleFan &&
          vertex_shader->ucode_data_hash() == UINT64_C(0x4523FA4C99DD7CFE) &&
          pixel_shader &&
          pixel_shader->ucode_data_hash() == UINT64_C(0xA19EF9B63E802A8D);
      const bool android_skip_menu_triangle_list =
          android_menu_base0_draw &&
          GetAndroidHaloExperiment().menu_skip_base0_triangle_list_draw &&
          prim_type == xenos::PrimitiveType::kTriangleList &&
          vertex_shader->ucode_data_hash() == UINT64_C(0x29E9E186F0CAA289) &&
          pixel_shader &&
          pixel_shader->ucode_data_hash() == UINT64_C(0x45B7CB85DB8D0CCE);
      if (android_skip_menu_rectangle || android_skip_menu_triangle_fan ||
          android_skip_menu_triangle_list) {
        static uint32_t android_menu_draw_skip_log_count = 0;
        if (android_menu_draw_skip_log_count++ < 128) {
          const char* skip_type = android_skip_menu_rectangle
                                      ? "rectangle"
                                  : android_skip_menu_triangle_fan
                                      ? "triangle_fan"
                                      : "triangle_list";
          XELOGI(
              "MENU_DRAW_SKIP type={} prim={} indices={} vs=0x{:016X} "
              "ps=0x{:016X}",
              skip_type, uint32_t(prim_type), index_count,
              vertex_shader->ucode_data_hash(),
              pixel_shader->ucode_data_hash());
        }
        return true;
      }

      const bool android_base675_scene_draw =
          android_base675_probe_mode != 0 &&
          rb_color_info.color_base == 675 &&
          rb_surface_info.surface_pitch == 1200 &&
          rb_surface_info.msaa_samples == xenos::MsaaSamples::k1X &&
          (rb_color_info.color_format ==
               xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT ||
           rb_color_info.color_format == xenos::ColorRenderTargetFormat::
                                           k_2_10_10_10_FLOAT_AS_16_16_16_16) &&
          pixel_shader;
      if (android_base675_scene_draw) {
        auto blend_control = regs.Get<reg::RB_BLENDCONTROL>(
            reg::RB_BLENDCONTROL::rt_register_indices[rt_index]);
        const bool blend_enabled =
            uint32_t(blend_control.color_srcblend) != 1 ||
            uint32_t(blend_control.color_destblend) != 0 ||
            uint32_t(blend_control.color_comb_fcn) != 0 ||
            uint32_t(blend_control.alpha_srcblend) != 1 ||
            uint32_t(blend_control.alpha_destblend) != 0 ||
            uint32_t(blend_control.alpha_comb_fcn) != 0;
        const bool src_alpha_blend =
            uint32_t(blend_control.color_srcblend) == 6 &&
            uint32_t(blend_control.color_destblend) == 7;
        const bool color_multiply_blend =
            uint32_t(blend_control.color_srcblend) == 8 &&
            uint32_t(blend_control.color_destblend) == 4;
        const uint64_t pixel_shader_hash = pixel_shader->ucode_data_hash();
        const bool is_fullscreen_8d =
            pixel_shader_hash == UINT64_C(0x8D5529A24BBA7685);
        const bool is_scene_0aef =
            pixel_shader_hash == UINT64_C(0x0AEFB3104700397A);
        bool skip_scene_draw = false;
        switch (android_base675_probe_mode) {
          case 1:
            skip_scene_draw = blend_enabled;
            break;
          case 2:
            skip_scene_draw = src_alpha_blend;
            break;
          case 3:
            skip_scene_draw = color_multiply_blend;
            break;
          case 4:
            skip_scene_draw = is_fullscreen_8d;
            break;
          case 5:
            skip_scene_draw = is_scene_0aef;
            break;
          case 6:
            skip_scene_draw = !is_fullscreen_8d;
            break;
          case 7:
            skip_scene_draw = !is_scene_0aef;
            break;
          case 8:
            skip_scene_draw = pixel_shader_hash == android_base675_probe_hash;
            break;
          case 9:
            skip_scene_draw = pixel_shader_hash != android_base675_probe_hash;
            break;
          default:
            break;
        }
        if (skip_scene_draw) {
          if (android_base675_probe_log_count++ < 256) {
            XELOGI(
                "BASE675_DRAW_PROBE skip mode={} target=0x{:016X} prim={} "
                "indices={} fmt={} blend={} src={} dst={} ps=0x{:016X}",
                android_base675_probe_mode, android_base675_probe_hash,
                uint32_t(prim_type), index_count,
                uint32_t(rb_color_info.color_format), uint32_t(blend_enabled),
                uint32_t(blend_control.color_srcblend),
                uint32_t(blend_control.color_destblend), pixel_shader_hash);
          }
          return true;
        }
      }
    }
  }
  if (GetAndroidHaloExperiment().log_draws) {
    static uint64_t android_drawstat_frame = 0;
    static uint32_t android_drawstat_total_draws = 0;
    static uint32_t android_drawstat_base1350_draws = 0;
    static uint32_t android_drawstat_log_count = 0;
    const uint64_t android_current_frame = frame_current_;
    if (android_drawstat_frame &&
        android_current_frame != android_drawstat_frame) {
      if (android_drawstat_log_count < 1024) {
        XELOGI("DRAWSTAT frame={} total_draws={} draws_base1350={}",
               android_drawstat_frame, android_drawstat_total_draws,
               android_drawstat_base1350_draws);
        ++android_drawstat_log_count;
      }
      android_drawstat_total_draws = 0;
      android_drawstat_base1350_draws = 0;
    }
    android_drawstat_frame = android_current_frame;
    ++android_drawstat_total_draws;
    if (android_targets_base_1350) {
      ++android_drawstat_base1350_draws;
    }
  }
  if (GetAndroidHaloExperiment().log_draws && !android_logged_rt_draw) {
    static uint32_t android_non_rt_draw_log_count = 0;
    if (android_non_rt_draw_log_count < 32) {
      auto rb_surface_info = regs.Get<reg::RB_SURFACE_INFO>();
      XELOGI(
          "Android draw non-RT {}: prim={} index_count={} host_vertices={} "
          "edram_mode={} raster={} color_mask=0x{:X} surface_pitch={} "
          "surface_msaa={} vs=0x{:016X} ps=0x{:016X}",
          android_non_rt_draw_log_count, uint32_t(prim_type), index_count,
          primitive_processing_result.host_draw_vertex_count,
          uint32_t(edram_mode), uint32_t(is_rasterization_done),
          normalized_color_mask, uint32_t(rb_surface_info.surface_pitch),
          uint32_t(rb_surface_info.msaa_samples),
          vertex_shader->ucode_data_hash(),
          pixel_shader ? pixel_shader->ucode_data_hash() : 0);
      ++android_non_rt_draw_log_count;
    }
  }
  if (cvars::halo_android_diag_skip_draws_to_base_1350 &&
      android_targets_base_1350) {
    return true;
  }
#endif

  // Create the pipeline (for this, need the render pass from the render target
  // cache), translating the shaders - doing this now to obtain the used
  // textures.
  VulkanPipelineCache::Pipeline* pipeline;
  if (!pipeline_cache_->ConfigurePipeline(
          vertex_shader_translation, pixel_shader_translation,
          primitive_processing_result, normalized_depth_control,
          normalized_color_mask,
          render_target_cache_->last_update_render_pass_key(), &pipeline)) {
    XELOGE("IssueDraw: ConfigurePipeline failed for VS={:016X} PS={:016X}",
           vertex_shader->ucode_data_hash(),
           pixel_shader ? pixel_shader->ucode_data_hash() : 0);
    return false;
  }

  VkPipeline current_pipeline =
      pipeline->pipeline.load(std::memory_order_acquire);
  if (current_pipeline == VK_NULL_HANDLE) {
    // t164: waiting here serialized the flyover behind Adreno compiles and
    // the device stopped responding. Skip this draw; the worker will store a
    // handle and later draws of this state will proceed.
    return true;
  }
  // If async mode is active, this may be a placeholder pipeline. The real
  // pipeline will be swapped in by the creation thread when ready.
  // We re-load the handle to pick up any swap that may have happened.
  current_pipeline = pipeline->pipeline.load(std::memory_order_acquire);

  // Push debug marker with Xbox 360 draw context for RenderDoc annotation.
  // Done early so texture loads appear nested under the draw that uses them.
  if (debug_markers_enabled_) {
    char label[draw_util::kDebugMarkerLabelMaxLength];
    draw_util::FormatDrawDebugMarker(
        label, sizeof(label), prim_type, primitive_processing_result,
        vertex_shader ? vertex_shader->ucode_data_hash() : 0,
        pixel_shader ? pixel_shader->ucode_data_hash() : 0);
    PushDebugMarker("%s", label);
  }

  // Update the textures before most other work in the submission because
  // samplers depend on this (and in case of sampler overflow in a submission,
  // submissions must be split) - may perform dispatches and copying.
  uint32_t used_texture_mask =
      vertex_shader->GetUsedTextureMaskAfterTranslation() |
      (pixel_shader != nullptr
           ? pixel_shader->GetUsedTextureMaskAfterTranslation()
           : 0);
  texture_cache_->RequestTextures(used_texture_mask);
  if (cvars::vulkan_debug_sync_after_request_textures) {
    // Diagnostic: make texture loads complete before the draw samples them.
    SubmitBarriers(true);
    if (EndSubmission(false)) {
      AwaitAllQueueOperationsCompletion();
    }
    BeginSubmission(true);
  }

  auto pipeline_layout =
      static_cast<const PipelineLayout*>(pipeline->pipeline_layout);
  auto bind_guest_graphics_pipeline = [&]() {
    // Transfer draws bind an external pipeline inside the guest render pass,
    // so this must be reusable immediately before the actual guest draw.
    if (current_guest_graphics_pipeline_ != current_pipeline) {
      deferred_command_buffer_.CmdVkBindPipeline(
          VK_PIPELINE_BIND_POINT_GRAPHICS, current_pipeline);
      current_guest_graphics_pipeline_ = current_pipeline;
      current_external_graphics_pipeline_ = VK_NULL_HANDLE;
    }
    if (current_guest_graphics_pipeline_layout_ != pipeline_layout) {
      if (current_guest_graphics_pipeline_layout_) {
        // Keep descriptor set layouts for which the new pipeline layout is
        // compatible with the previous one.
        uint32_t descriptor_sets_kept =
            uint32_t(SpirvShaderTranslator::kDescriptorSetCount);
        if (current_guest_graphics_pipeline_layout_
                ->descriptor_set_layout_textures_vertex_ref() !=
            pipeline_layout->descriptor_set_layout_textures_vertex_ref()) {
          descriptor_sets_kept = std::min(
              descriptor_sets_kept,
              uint32_t(SpirvShaderTranslator::kDescriptorSetTexturesVertex));
        }
        if (current_guest_graphics_pipeline_layout_
                ->descriptor_set_layout_textures_pixel_ref() !=
            pipeline_layout->descriptor_set_layout_textures_pixel_ref()) {
          descriptor_sets_kept = std::min(
              descriptor_sets_kept,
              uint32_t(SpirvShaderTranslator::kDescriptorSetTexturesPixel));
        }
        current_graphics_descriptor_sets_bound_up_to_date_ &=
            (UINT32_C(1) << descriptor_sets_kept) - 1;
      } else {
        current_graphics_descriptor_sets_bound_up_to_date_ = 0;
      }
      current_guest_graphics_pipeline_layout_ = pipeline_layout;
    }
  };

  // Update the graphics pipeline and its compatible descriptor-set state.
  bind_guest_graphics_pipeline();

  bool host_render_targets_used = render_target_cache_->GetPath() ==
                                  RenderTargetCache::Path::kHostRenderTargets;

  // Get dynamic rasterizer state.
  draw_util::ViewportInfo viewport_info;

  // Just handling maxViewportDimensions is enough - viewportBoundsRange[1] must
  // be at least 2 * max(maxViewportDimensions[0...1]) - 1, and
  // maxViewportDimensions must be greater than or equal to the size of the
  // largest possible framebuffer attachment (if the viewport has positive
  // offset and is between maxViewportDimensions and viewportBoundsRange[1],
  // GetHostViewportInfo will adjust ndc_scale/ndc_offset to clamp it, and the
  // clamped range will be outside the largest possible framebuffer anyway.
  // FIXME(Triang3l): Possibly handle maxViewportDimensions and
  // viewportBoundsRange separately because when using fragment shader
  // interlocks, framebuffers are not used, while the range may be wider than
  // dimensions? Though viewport bigger than 4096 - the smallest possible
  // maximum dimension (which is below the 8192 texture size limit on the Xbox
  // 360) - and with offset, is probably a situation that never happens in real
  // life. Or even disregard the viewport bounds range in the fragment shader
  // interlocks case completely - apply the viewport and the scissor offset
  // directly to pixel address and to things like ps_param_gen.
  uint32_t draw_resolution_scale_x = texture_cache_->draw_resolution_scale_x();
  uint32_t draw_resolution_scale_y = texture_cache_->draw_resolution_scale_y();
  draw_util::GetViewportInfoArgs gviargs{};
  gviargs.Setup(draw_resolution_scale_x, draw_resolution_scale_y,
                texture_cache_->draw_resolution_scale_x_divisor(),
                texture_cache_->draw_resolution_scale_y_divisor(), false,
                device_properties.maxViewportDimensions[0],
                device_properties.maxViewportDimensions[1], true,
                normalized_depth_control, false, host_render_targets_used,
                pixel_shader && pixel_shader->writes_depth());
  gviargs.SetupRegisterValues(regs);

  draw_util::GetHostViewportInfo(&gviargs, viewport_info);
  // Update dynamic graphics pipeline state.
  UpdateDynamicState(viewport_info, primitive_polygonal,
                     normalized_depth_control, draw_resolution_scale_x,
                     draw_resolution_scale_y);
  UpdateFragmentShadingRate(vertex_shader, pixel_shader,
                            normalized_depth_control);

  auto vgt_draw_initiator = regs.Get<reg::VGT_DRAW_INITIATOR>();

  // Whether to load the guest 32-bit (usually big-endian) vertex index
  // indirectly in the vertex shader if full 32-bit indices are not supported by
  // the host.
  bool shader_32bit_index_dma =
      !device_properties.fullDrawIndexUint32 &&
      primitive_processing_result.index_buffer_type ==
          PrimitiveProcessor::ProcessedIndexBufferType::kGuestDMA &&
      vgt_draw_initiator.index_size == xenos::IndexFormat::kInt32 &&
      primitive_processing_result.host_vertex_shader_type ==
          Shader::HostVertexShaderType::kVertex;

  // Update system constants before uploading them.
  UpdateSystemConstantValues(primitive_polygonal, primitive_processing_result,
                             shader_32bit_index_dma, viewport_info,
                             used_texture_mask, normalized_depth_control,
                             normalized_color_mask);

  // Update uniform buffers and descriptor sets after binding the pipeline with
  // the new layout.
  if (!UpdateBindings(vertex_shader, pixel_shader)) {
    return false;
  }

  // Ensure vertex buffers are resident.
  // Every draw requests its vertex buffers, like the Direct3D 12 backend:
  // RequestRange is what re-uploads pages the CPU rewrote (dynamic vertex
  // buffers are commonly refilled at the same address every frame), and it
  // already has a lock-free fast path for pages that are still valid. Skipping
  // it for an unchanged address/size left stale geometry on the GPU and kept
  // such buffers out of frame traces.
  //
  // Use the vertex_fetch_bitmap instead of vertex_bindings() to avoid using
  // cached/stale vertex binding indices. The bitmap is populated during shader
  // translation and represents which fetch constant indices the shader actually
  // references, allowing us to check the current register values at draw time.
  const Shader::ConstantRegisterMap& constant_map_vertex =
      vertex_shader->constant_register_map();
  for (uint32_t i = 0; i < xe::countof(constant_map_vertex.vertex_fetch_bitmap);
       ++i) {
    uint32_t vfetch_bits_remaining = constant_map_vertex.vertex_fetch_bitmap[i];
    uint32_t j;
    while (xe::bit_scan_forward(vfetch_bits_remaining, &j)) {
      vfetch_bits_remaining = xe::clear_lowest_bit(vfetch_bits_remaining);
      uint32_t vfetch_index = i * 32 + j;

      xenos::xe_gpu_vertex_fetch_t vfetch_constant =
          regs.GetVertexFetch(vfetch_index);
      switch (vfetch_constant.type) {
        case xenos::FetchConstantType::kVertex:
          break;
        case xenos::FetchConstantType::kInvalidVertex:
          if (cvars::gpu_allow_invalid_fetch_constants) {
            break;
          }
          XELOGW(
              "Vertex fetch constant {} ({:08X} {:08X}) has \"invalid\" type! "
              "This "
              "is incorrect behavior, but you can try bypassing this by "
              "launching Xenia with --gpu_allow_invalid_fetch_constants=true.",
              vfetch_index, vfetch_constant.dword_0, vfetch_constant.dword_1);
          return false;
        default:
          // Type is kTexture (2) or kInvalidTexture (3) - completely wrong for
          // vertex data
          if (cvars::gpu_allow_invalid_fetch_constants) {
            XELOGW(
                "Vertex fetch constant {} ({:08X} {:08X}) has wrong type {} "
                "(texture fetch constant in vertex slot) - allowing due to "
                "--gpu_allow_invalid_fetch_constants=true. This will likely "
                "crash "
                "or produce garbage!",
                vfetch_index, vfetch_constant.dword_0, vfetch_constant.dword_1,
                static_cast<uint32_t>(vfetch_constant.type));
            break;
          }
          XELOGW(
              "Vertex fetch constant {} ({:08X} {:08X}) is completely invalid! "
              "Type={} - this slot contains a texture fetch constant (type 2), "
              "not a "
              "vertex fetch constant (type 0). This may indicate the shader is "
              "reading "
              "from the wrong fetch constant index, or the game has a bug.",
              vfetch_index, vfetch_constant.dword_0, vfetch_constant.dword_1,
              static_cast<uint32_t>(vfetch_constant.type));
          return false;
      }

      uint32_t address = vfetch_constant.address;
      uint32_t size = vfetch_constant.size;
      if (!shared_memory_->RequestRange(address << 2, size << 2)) {
        XELOGE(
            "Failed to request vertex buffer at 0x{:08X} (size {}) in the "
            "shared "
            "memory",
            address << 2, size << 2);
        return false;
      }
    }
  }

  // Synchronize the memory pages backing memory scatter export streams, and
  // calculate the range that includes the streams for the buffer barrier.
  uint32_t memexport_extent_start = UINT32_MAX, memexport_extent_end = 0;
  for (const draw_util::MemExportRange& memexport_range : memexport_ranges_) {
    uint32_t memexport_range_base_bytes = memexport_range.base_address_dwords
                                          << 2;
    if (!shared_memory_->RequestRange(memexport_range_base_bytes,
                                      memexport_range.size_bytes)) {
      XELOGE(
          "Failed to request memexport stream at 0x{:08X} (size {}) in the "
          "shared memory",
          memexport_range_base_bytes, memexport_range.size_bytes);
      return false;
    }
    memexport_extent_start =
        std::min(memexport_extent_start, memexport_range_base_bytes);
    memexport_extent_end =
        std::max(memexport_extent_end,
                 memexport_range_base_bytes + memexport_range.size_bytes);
  }

  // Insert the shared memory barrier if needed.
  // TODO(Triang3l): Find some PM4 command that can be used for indication of
  // when memexports should be awaited instead of inserting the barrier in Use
  // every time if memory export was done in the previous draw?
  if (memexport_extent_start < memexport_extent_end) {
    static thread_local std::vector<std::pair<uint32_t, uint32_t>>
        memexport_exact_ranges;
    memexport_exact_ranges.clear();
    for (const draw_util::MemExportRange& memexport_range :
         memexport_ranges_) {
      memexport_exact_ranges.emplace_back(
          memexport_range.base_address_dwords << 2, memexport_range.size_bytes);
    }
    shared_memory_->Use(
        VulkanSharedMemory::Usage::kGuestDrawReadWrite,
        std::make_pair(memexport_extent_start,
                       memexport_extent_end - memexport_extent_start),
        true, &memexport_exact_ranges);
  } else {
    shared_memory_->Use(VulkanSharedMemory::Usage::kRead, {}, true);
  }

  // vulkan_transfer_skip_overwritten_by_clear_draw and
  // vulkan_clear_draw_load_elision: the area of the depth render target, in
  // guest pixels, where this clear draw overwrites every sample of depth and
  // stencil regardless of the previous contents - what the rectangle (with
  // the vertices calculated on the CPU) entirely covers within the scissor
  // and the viewport, which are the same ones as set by UpdateDynamicState
  // (the resolution scale is 1 for clear_draw_state to be kCandidate).
  const bool depth_overwrite_transfers_pending =
      render_target_cache_->HasPendingDepthOverwriteTransfers();
  VulkanRenderTargetCache::DepthOverwriteRectangle overwritten_rectangle = {};
  VulkanRenderTargetCache::DepthOverwriteState overwritten_reject_state =
      VulkanRenderTargetCache::DepthOverwriteState::kRejectGeometry;
  if ((clear_draw_state ==
           VulkanRenderTargetCache::DepthOverwriteState::kCandidate &&
       (depth_overwrite_transfers_pending ||
        (cvars::vulkan_clear_draw_load_elision &&
         cvars::vulkan_render_pass_load_elision))) ||
      (clear_draw_state ==
           VulkanRenderTargetCache::DepthOverwriteState::kCandidateDepthOnly &&
       depth_overwrite_transfers_pending)) {
    int32_t covered_left, covered_top, covered_right, covered_bottom;
    if (render_target_cache_->EstimateSingleRectangleDrawCoveredPixels(
            *vertex_shader, covered_left, covered_top, covered_right,
            covered_bottom)) {
      overwritten_reject_state =
          VulkanRenderTargetCache::DepthOverwriteState::kRejectNoCoverage;
      draw_util::Scissor overwritten_scissor;
      draw_util::GetScissor(regs, overwritten_scissor);
      int64_t overwritten_bounds[2][2] = {
          {covered_left, covered_right},
          {covered_top, covered_bottom},
      };
      bool overwritten_bounds_valid =
          viewport_info.xy_extent[0] && viewport_info.xy_extent[1];
      for (uint32_t i = 0; i < 2 && overwritten_bounds_valid; ++i) {
        int64_t bound_low = overwritten_bounds[i][0];
        int64_t bound_high = overwritten_bounds[i][1];
        bound_low = std::max(bound_low, int64_t(overwritten_scissor.offset[i]));
        bound_high =
            std::min(bound_high, int64_t(overwritten_scissor.offset[i]) +
                                     int64_t(overwritten_scissor.extent[i]));
        bound_low = std::max(bound_low, int64_t(viewport_info.xy_offset[i]));
        bound_high =
            std::min(bound_high, int64_t(viewport_info.xy_offset[i]) +
                                     int64_t(viewport_info.xy_extent[i]));
        bound_low = std::max(bound_low, int64_t(0));
        // Inwards to 8 pixels (the alignment of resolve clear rectangles, that
        // the transfer code expects of what it doesn't need to transfer).
        bound_low = (bound_low + 7) & ~int64_t(7);
        bound_high &= ~int64_t(7);
        if (bound_low >= bound_high) {
          overwritten_bounds_valid = false;
          break;
        }
        overwritten_bounds[i][0] = bound_low;
        overwritten_bounds[i][1] = bound_high;
      }
      if (overwritten_bounds_valid) {
        overwritten_rectangle.x_pixels = uint32_t(overwritten_bounds[0][0]);
        overwritten_rectangle.y_pixels = uint32_t(overwritten_bounds[1][0]);
        overwritten_rectangle.width_pixels =
            uint32_t(overwritten_bounds[0][1] - overwritten_bounds[0][0]);
        overwritten_rectangle.height_pixels =
            uint32_t(overwritten_bounds[1][1] - overwritten_bounds[1][0]);
      }
    }
  }
  const bool overwritten_rectangle_valid =
      overwritten_rectangle.width_pixels != 0;

  // vulkan_transfer_skip_overwritten_by_clear_draw: the transfers to the depth
  // render target deferred by the render target cache for this clear draw.
  // Nothing can prevent the draw from being recorded from now on (other than
  // failures to bind what the transfers leave unbound), so the area it
  // overwrites entirely doesn't need the previous contents. Done before
  // entering the draw's render pass as the transfers need their own barriers
  // (the transfer pass is the same as the draw's one if the draw only uses
  // the depth render target, so the draw continues in it).
  const uint64_t draw_render_pass_serial_before =
      deferred_command_buffer_.render_pass_serial();
  if (depth_overwrite_transfers_pending) {
    render_target_cache_->EncodePendingDepthOverwriteTransfers(
        overwritten_rectangle_valid ? &overwritten_rectangle : nullptr,
        overwritten_reject_state);
  }

  // After all commands that may dispatch, copy or insert barriers, submit the
  // barriers (may end the render pass), and (re)enter the render pass before
  // drawing.
  const uint64_t rp_serial_before_draw_enter =
      deferred_command_buffer_.render_pass_serial();
  SubmitBarriersAndEnterRenderTargetCacheRenderPass(
      render_target_cache_->last_update_render_pass(),
      render_target_cache_->last_update_framebuffer());
  render_target_cache_->EncodePendingResolveClearsInCurrentRenderPass(
      deferred_command_buffer_.render_pass_serial() !=
      rp_serial_before_draw_enter);

  // vulkan_clear_draw_load_elision: in a pass with only the depth attachment,
  // the clear draw overwrites everything in its rectangle. Only if the pass
  // has been begun for this draw (or for its transfers above, which can't
  // touch the rectangle), so nothing recorded in it before the draw may
  // depend on the loaded contents of the rectangle - it becomes a load
  // elision candidate (a pass begun for the transfers already is one, with
  // the same render pass variant), and the rectangle is reported once the
  // draw is recorded.
  VkRect2D clear_draw_overwrite_rect = {};
  bool clear_draw_overwrite_reported = false;
  if (overwritten_rectangle_valid && cvars::vulkan_clear_draw_load_elision &&
      cvars::vulkan_render_pass_load_elision &&
      deferred_command_buffer_.render_pass_serial() !=
          draw_render_pass_serial_before) {
    VkRenderPass clear_draw_no_load_render_pass =
        render_target_cache_->GetLastUpdateDepthOnlyNoLoadRenderPass();
    if (clear_draw_no_load_render_pass != VK_NULL_HANDLE) {
      deferred_command_buffer_.MarkRenderPassLoadElisionCandidate(
          clear_draw_no_load_render_pass);
      clear_draw_overwrite_rect.offset.x =
          int32_t(overwritten_rectangle.x_pixels);
      clear_draw_overwrite_rect.offset.y =
          int32_t(overwritten_rectangle.y_pixels);
      clear_draw_overwrite_rect.extent.width =
          overwritten_rectangle.width_pixels;
      clear_draw_overwrite_rect.extent.height =
          overwritten_rectangle.height_pixels;
      clear_draw_overwrite_reported = true;
      ++VulkanRenderTargetCache::clear_draw_load_elision_counts().reported;
    }
  }

  if (render_target_cache_->HasPendingDrawPassTransfers() ||
      depth_overwrite_transfers_pending) {
    // The transfers replace the pipeline, the dynamic state and the bindings
    // of the draw.
    if (render_target_cache_->HasPendingDrawPassTransfers() &&
        !render_target_cache_->EncodePendingDrawPassTransfers()) {
      if (!render_target_cache_->FlushPendingDrawPassTransfers()) {
        return false;
      }
      SubmitBarriersAndEnterRenderTargetCacheRenderPass(
          render_target_cache_->last_update_render_pass(),
          render_target_cache_->last_update_framebuffer());
    }
    bind_guest_graphics_pipeline();
    UpdateDynamicState(viewport_info, primitive_polygonal,
                       normalized_depth_control, draw_resolution_scale_x,
                       draw_resolution_scale_y);
    UpdateFragmentShadingRate(vertex_shader, pixel_shader,
                              normalized_depth_control);
    if (!UpdateBindings(vertex_shader, pixel_shader)) {
      return false;
    }
  }

  if (cvars::vulkan_gpu_timing) {
    deferred_command_buffer_.TagRenderPassForTiming(
        DeferredCommandBuffer::TimedPassCategory::kGuest, 0,
        vertex_shader->ucode_data_hash(),
        pixel_shader ? pixel_shader->ucode_data_hash() : 0);
  }

  // Draw.
  // vulkan_shrink_render_area_viewport: with clipping, polygons can't produce
  // fragments outside the host viewport. Points and lines (possibly wide) and
  // unclipped draws use only the scissor. Set after the pending transfers
  // above, restored right after the draw so other draws see the default.
  const bool draw_clipped_to_viewport =
      !regs.Get<reg::PA_CL_CLIP_CNTL>().clip_disable && primitive_polygonal;
  // Draws that can't produce any fragment output (pure memexport: no pixel
  // shader, depth or stencil, and no occlusion query counting samples) don't
  // need to expand the render pass area. Restored to false after the draw.
  const bool draw_rasterizer_discard =
      !is_rasterization_done ||
      (!pixel_shader && !normalized_depth_control.z_enable &&
       !normalized_depth_control.stencil_enable && !IsOcclusionQueryActive());
  if (primitive_processing_result.index_buffer_type ==
          PrimitiveProcessor::ProcessedIndexBufferType::kNone ||
      shader_32bit_index_dma) {
    deferred_command_buffer_.SetCurrentDrawClippedToViewport(
        draw_clipped_to_viewport);
    deferred_command_buffer_.SetCurrentDrawRasterizerDiscard(
        draw_rasterizer_discard);
    deferred_command_buffer_.CmdVkDraw(
        primitive_processing_result.host_draw_vertex_count, 1, 0, 0);
    deferred_command_buffer_.SetCurrentDrawRasterizerDiscard(false);
    deferred_command_buffer_.SetCurrentDrawClippedToViewport(true);
  } else {
    std::pair<VkBuffer, VkDeviceSize> index_buffer;
    switch (primitive_processing_result.index_buffer_type) {
      case PrimitiveProcessor::ProcessedIndexBufferType::kGuestDMA:
        index_buffer.first = shared_memory_->buffer();
        index_buffer.second = primitive_processing_result.guest_index_base;
        break;
      case PrimitiveProcessor::ProcessedIndexBufferType::kHostConverted:
        index_buffer = primitive_processor_->GetConvertedIndexBuffer(
            primitive_processing_result.host_index_buffer_handle);
        break;
      case PrimitiveProcessor::ProcessedIndexBufferType::kHostBuiltinForAuto:
      case PrimitiveProcessor::ProcessedIndexBufferType::kHostBuiltinForDMA:
        index_buffer = primitive_processor_->GetBuiltinIndexBuffer(
            primitive_processing_result.host_index_buffer_handle);
        break;
      default:
        assert_unhandled_case(primitive_processing_result.index_buffer_type);
        return false;
    }
    const uint32_t first_index =
        deferred_command_buffer_.BindIndexBufferForDraw(
            index_buffer.first, index_buffer.second,
            primitive_processing_result.host_index_format ==
                    xenos::IndexFormat::kInt16
                ? VK_INDEX_TYPE_UINT16
                : VK_INDEX_TYPE_UINT32,
            primitive_processing_result.host_draw_vertex_count);
    deferred_command_buffer_.SetCurrentDrawClippedToViewport(
        draw_clipped_to_viewport);
    deferred_command_buffer_.SetCurrentDrawRasterizerDiscard(
        draw_rasterizer_discard);
    deferred_command_buffer_.CmdVkDrawIndexed(
        primitive_processing_result.host_draw_vertex_count, 1, first_index, 0,
        0);
    deferred_command_buffer_.SetCurrentDrawRasterizerDiscard(false);
    deferred_command_buffer_.SetCurrentDrawClippedToViewport(true);
  }
  if (clear_draw_overwrite_reported) {
    // Clipped to the scissor of the draw, which is still the current one.
    deferred_command_buffer_.AddRenderPassOverwriteRect(
        clear_draw_overwrite_rect, true);
  }
  shared_memory_->CommitPendingPassReads();

  // Pop debug marker for draw call.
  PopDebugMarker();

  if (!memexport_ranges_.empty()) {
    DeferredCommandBuffer::WorkStats& memexport_work_stats =
        DeferredCommandBuffer::work_stats();
    ++memexport_work_stats.memexport_draws;
    if (draw_rasterizer_discard) {
      ++memexport_work_stats.memexport_discard_draws;
    }
    memexport_work_stats.memexport_vertices +=
        primitive_processing_result.host_draw_vertex_count;
  }
  // Invalidate textures in memexported memory and watch for changes.
  for (const draw_util::MemExportRange& memexport_range : memexport_ranges_) {
    shared_memory_->RangeWrittenByGpu(memexport_range.base_address_dwords << 2,
                                      memexport_range.size_bytes);
  }

  // CPU readback for memexport data (if enabled).
  if (GetGPUSetting(GPUSetting::ReadbackMemexport) &&
      !memexport_ranges_.empty()) {
    // Calculate total size of all memexport ranges.
    uint32_t memexport_total_size = 0;
    for (const draw_util::MemExportRange& memexport_range : memexport_ranges_) {
      memexport_total_size += memexport_range.size_bytes;
    }

    if (memexport_total_size > 0) {
#if XE_PLATFORM_ANDROID
      static uint32_t android_memexport_total = 0;
      static uint32_t android_memexport_fast_total = 0;
      static uint32_t android_memexport_full_total = 0;
      static uint64_t android_memexport_last_summary_ms = 0;
      ++android_memexport_total;
      if (cvars::readback_memexport_fast) {
        ++android_memexport_fast_total;
      } else {
        ++android_memexport_full_total;
      }
      bool android_memexport_detail_log =
          cvars::halo_android_diagnostics &&
          (android_memexport_total <= 24 ||
           (android_memexport_total % 120) == 0);
      if (android_memexport_detail_log) {
        const draw_util::MemExportRange& first_range = memexport_ranges_.front();
        XELOGI(
            "HaloReach MemexportReadback total={} mode={} ranges={} bytes={} "
            "first_addr=0x{:08X} first_len={}",
            android_memexport_total,
            cvars::readback_memexport_fast ? "fast" : "full",
            memexport_ranges_.size(), memexport_total_size,
            first_range.base_address_dwords << 2, first_range.size_bytes);
      }
      uint64_t now_ms = xe::Clock::QueryHostUptimeMillis();
      uint32_t summary_interval_ms = cvars::halo_android_gpu_summary_ms
                                         ? cvars::halo_android_gpu_summary_ms
                                         : 5000;
      if (cvars::halo_android_diagnostics &&
          (!android_memexport_last_summary_ms ||
           now_ms - android_memexport_last_summary_ms >=
               summary_interval_ms)) {
        XELOGI(
            "HaloReach MemexportSummary total={} fast={} full={} "
            "last_ranges={} last_bytes={} last_mode={}",
            android_memexport_total, android_memexport_fast_total,
            android_memexport_full_total, memexport_ranges_.size(),
            memexport_total_size,
            cvars::readback_memexport_fast ? "fast" : "full");
        android_memexport_last_summary_ms = now_ms;
      }
#endif  // XE_PLATFORM_ANDROID
      if (cvars::readback_memexport_fast) {
        // Fast mode: use double-buffered readback (delayed sync)
        IssueDraw_MemexportReadbackFastPath(memexport_total_size);
      } else {
        // Full mode: immediate sync (original behavior)
        IssueDraw_MemexportReadbackFullPath(memexport_total_size);
      }
    }
  }

  return true;
}

void VulkanCommandProcessor::IssueDraw_MemexportReadbackFullPath(
    uint32_t memexport_total_size) {
  // Full mode: immediate sync (original behavior)
  VkBuffer readback_buffer = RequestReadbackBuffer(memexport_total_size);
  if (readback_buffer != VK_NULL_HANDLE) {
    const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
    const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
    const VkDevice device = vulkan_device->device();

    VkBuffer shared_memory_buffer = shared_memory_->buffer();

    // Ensure shared memory is ready for transfer and end any active render
    // pass.
    shared_memory_->Use(VulkanSharedMemory::Usage::kRead);
    SubmitBarriers(true);

    InsertDebugMarker("Memexport Readback (sync): %u bytes, %zu ranges",
                      memexport_total_size, memexport_ranges_.size());

    // Copy each memexport range to the readback buffer.
    uint32_t readback_buffer_offset = 0;
    for (const draw_util::MemExportRange& memexport_range : memexport_ranges_) {
      VkBufferCopy copy_region = {};
      copy_region.srcOffset = memexport_range.base_address_dwords << 2;
      copy_region.dstOffset = readback_buffer_offset;
      copy_region.size = memexport_range.size_bytes;

      deferred_command_buffer_.CmdVkCopyBuffer(
          shared_memory_buffer, readback_buffer, 1, &copy_region);

      readback_buffer_offset += memexport_range.size_bytes;
    }

    // Wait for GPU to finish (SYNCHRONIZATION STALL)
    if (AwaitAllQueueOperationsCompletion()) {
      // Map staging buffer and copy to guest memory.
      void* mapped_data;
      if (dfn.vkMapMemory(device, memexport_readback_buffer_memory_, 0,
                          memexport_total_size, 0,
                          &mapped_data) == VK_SUCCESS) {
        if (mapped_data) {
          const uint8_t* readback_bytes =
              static_cast<const uint8_t*>(mapped_data);
#if XE_PLATFORM_ANDROID
          static uint32_t android_memexport_full_copy_sequence = 0;
          ++android_memexport_full_copy_sequence;
          bool android_memexport_stats_log =
              cvars::halo_android_diagnostics &&
              (android_memexport_full_copy_sequence <= 16 ||
               (android_memexport_full_copy_sequence % 120) == 0);
#endif  // XE_PLATFORM_ANDROID
          for (const draw_util::MemExportRange& memexport_range :
               memexport_ranges_) {
            uint32_t dest_address = memexport_range.base_address_dwords << 2;
            uint8_t* dest_ptr = memory_->TranslatePhysical(dest_address);
#if XE_PLATFORM_ANDROID
            if (android_memexport_stats_log) {
              LogAndroidMemexportBufferStats(android_memexport_full_copy_sequence,
                                             "full", "staging", dest_address,
                                             memexport_range.size_bytes,
                                             readback_bytes);
            }
#endif  // XE_PLATFORM_ANDROID
            if ((reinterpret_cast<uintptr_t>(dest_ptr) & 63) == 0 &&
                (reinterpret_cast<uintptr_t>(readback_bytes) & 63) == 0) {
              memory::vastcpy(dest_ptr, const_cast<uint8_t*>(readback_bytes),
                              memexport_range.size_bytes);
            } else {
              std::memcpy(dest_ptr, readback_bytes, memexport_range.size_bytes);
            }
#if XE_PLATFORM_ANDROID
            if (android_memexport_stats_log) {
              LogAndroidMemexportBufferStats(android_memexport_full_copy_sequence,
                                             "full", "guest_after_copy",
                                             dest_address,
                                             memexport_range.size_bytes,
                                             dest_ptr);
            }
#endif  // XE_PLATFORM_ANDROID
            readback_bytes += memexport_range.size_bytes;
          }
        } else {
          XELOGE(
              "VulkanCommandProcessor: Failed to map readback buffer "
              "(mapped_data is null)");
        }
        dfn.vkUnmapMemory(device, memexport_readback_buffer_memory_);
      } else {
        XELOGE(
            "VulkanCommandProcessor: Failed to map readback buffer memory "
            "for memexport");
      }
    } else {
      XELOGE(
          "VulkanCommandProcessor: Failed to complete queue operations for "
          "memexport readback");
    }
  }
}

void VulkanCommandProcessor::IssueDraw_MemexportReadbackFastPath(
    uint32_t memexport_total_size) {
  // Fast mode: double-buffered readback (similar to resolve readback)
  // Create a key based on first range address and total size
  // This should be stable across frames for the same memexport operation
  if (memexport_ranges_.empty()) {
    return;
  }

  uint64_t memexport_key = MakeReadbackResolveKey(
      memexport_ranges_[0].base_address_dwords, memexport_total_size);

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  ReadbackBuffer& rb = memexport_readback_buffers_[memexport_key];
  rb.last_used_frame = frame_current_;

  uint32_t write_index = rb.current_index;
  uint32_t size = AlignReadbackBufferSize(memexport_total_size);

  // Allocate/resize write buffer if needed
  if (size > rb.sizes[write_index]) {
    // Create buffer with TRANSFER_DST usage for copying from GPU.
    VkBufferCreateInfo buffer_info = {};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = size;
    buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer new_buffer;
    if (dfn.vkCreateBuffer(device, &buffer_info, nullptr, &new_buffer) !=
        VK_SUCCESS) {
      XELOGE(
          "VulkanCommandProcessor: Failed to create memexport readback buffer "
          "of {} MB",
          size >> 20);
      return;
    }

    // Get memory requirements.
    VkMemoryRequirements memory_requirements;
    dfn.vkGetBufferMemoryRequirements(device, new_buffer, &memory_requirements);

    // Allocate HOST_VISIBLE | HOST_CACHED | HOST_COHERENT memory for readback.
    const uint32_t memory_type_index = ui::vulkan::util::ChooseMemoryType(
        vulkan_device->memory_types(), memory_requirements.memoryTypeBits,
        ui::vulkan::util::MemoryPurpose::kReadback);

    if (memory_type_index == UINT32_MAX) {
      XELOGE(
          "VulkanCommandProcessor: Failed to find memory type for memexport "
          "readback buffer");
      dfn.vkDestroyBuffer(device, new_buffer, nullptr);
      return;
    }

    VkMemoryAllocateInfo memory_info = {};
    memory_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    memory_info.allocationSize = memory_requirements.size;
    memory_info.memoryTypeIndex = memory_type_index;

    VkDeviceMemory new_memory;
    if (dfn.vkAllocateMemory(device, &memory_info, nullptr, &new_memory) !=
        VK_SUCCESS) {
      XELOGE(
          "VulkanCommandProcessor: Failed to allocate memexport readback "
          "buffer memory");
      dfn.vkDestroyBuffer(device, new_buffer, nullptr);
      return;
    }

    // Bind memory to buffer.
    if (dfn.vkBindBufferMemory(device, new_buffer, new_memory, 0) !=
        VK_SUCCESS) {
      XELOGE(
          "VulkanCommandProcessor: Failed to bind memexport readback buffer "
          "memory");
      dfn.vkFreeMemory(device, new_memory, nullptr);
      dfn.vkDestroyBuffer(device, new_buffer, nullptr);
      return;
    }

    // Clean up old buffer if exists
    // Must wait for GPU to finish using the buffer before destroying it
    if (rb.buffers[write_index] != VK_NULL_HANDLE) {
      if (!AwaitAllQueueOperationsCompletion()) {
        XELOGE(
            "VulkanCommandProcessor: Failed to wait for GPU before "
            "destroying old memexport readback buffer");
        dfn.vkDestroyBuffer(device, new_buffer, nullptr);
        dfn.vkFreeMemory(device, new_memory, nullptr);
        return;
      }
    }
    if (rb.mapped_data[write_index] != nullptr) {
      dfn.vkUnmapMemory(device, rb.memories[write_index]);
      rb.mapped_data[write_index] = nullptr;
    }
    if (rb.buffers[write_index] != VK_NULL_HANDLE) {
      dfn.vkDestroyBuffer(device, rb.buffers[write_index], nullptr);
    }
    if (rb.memories[write_index] != VK_NULL_HANDLE) {
      dfn.vkFreeMemory(device, rb.memories[write_index], nullptr);
    }

    rb.buffers[write_index] = new_buffer;
    rb.memories[write_index] = new_memory;
    rb.sizes[write_index] = size;

    // Map the new buffer persistently
    if (dfn.vkMapMemory(device, new_memory, 0, size, 0,
                        &rb.mapped_data[write_index]) != VK_SUCCESS) {
      XELOGE(
          "VulkanCommandProcessor: Failed to persistently map memexport "
          "readback buffer");
      rb.mapped_data[write_index] = nullptr;
    }
  }

  VkBuffer shared_memory_buffer = shared_memory_->buffer();

  // Ensure shared memory is ready for transfer and end any active render pass.
  shared_memory_->Use(VulkanSharedMemory::Usage::kRead);
  SubmitBarriers(true);

  InsertDebugMarker("Memexport Readback (async): %u bytes, %zu ranges",
                    memexport_total_size, memexport_ranges_.size());

  // Copy exported data to current frame's buffer
  uint32_t readback_buffer_offset = 0;
  for (const draw_util::MemExportRange& memexport_range : memexport_ranges_) {
    VkBufferCopy copy_region = {};
    copy_region.srcOffset = memexport_range.base_address_dwords << 2;
    copy_region.dstOffset = readback_buffer_offset;
    copy_region.size = memexport_range.size_bytes;

    deferred_command_buffer_.CmdVkCopyBuffer(
        shared_memory_buffer, rb.buffers[write_index], 1, &copy_region);

    readback_buffer_offset += memexport_range.size_bytes;
  }

  // Record which submission and range layout will populate the write buffer.
  // The deferred command buffer has not been submitted yet, so this buffer
  // must not be read on the CPU during this call.
  rb.memexport_submissions[write_index] = GetCurrentSubmission();
  rb.memexport_ranges[write_index] = memexport_ranges_;

  // Use a previous buffer only after its GPU submission has completed. On a
  // cold key, defer the CPU update rather than turning the fast path into a
  // full AwaitAllQueueOperationsCompletion stall.
  uint32_t read_index = 1 - write_index;
  const uint64_t completed_submission = GetCompletedSubmission();
  if (rb.memexport_submissions[read_index] != 0 &&
      rb.memexport_submissions[read_index] <= completed_submission &&
      rb.buffers[read_index] != VK_NULL_HANDLE &&
      memexport_total_size <= rb.sizes[read_index] &&
      rb.mapped_data[read_index] != nullptr) {
#if XE_PLATFORM_ANDROID
    static uint32_t android_memexport_fast_copy_sequence = 0;
    ++android_memexport_fast_copy_sequence;
    bool android_memexport_stats_log =
        cvars::halo_android_diagnostics &&
        (android_memexport_fast_copy_sequence <= 16 ||
         (android_memexport_fast_copy_sequence % 120) == 0);
#endif  // XE_PLATFORM_ANDROID
    const uint8_t* readback_bytes =
        static_cast<const uint8_t*>(rb.mapped_data[read_index]);
    for (const draw_util::MemExportRange& memexport_range :
         rb.memexport_ranges[read_index]) {
      uint32_t dest_address = memexport_range.base_address_dwords << 2;
      uint8_t* dest_ptr = memory_->TranslatePhysical(dest_address);
#if XE_PLATFORM_ANDROID
      if (android_memexport_stats_log) {
        LogAndroidMemexportBufferStats(android_memexport_fast_copy_sequence,
                                       "fast", "staging", dest_address,
                                       memexport_range.size_bytes,
                                       readback_bytes);
      }
#endif  // XE_PLATFORM_ANDROID
      // vastcpy requires 64-byte alignment for non-temporal stores.
      // If addresses aren't aligned, fall back to memcpy.
      if ((reinterpret_cast<uintptr_t>(dest_ptr) & 63) == 0 &&
          (reinterpret_cast<uintptr_t>(readback_bytes) & 63) == 0) {
        memory::vastcpy(dest_ptr, const_cast<uint8_t*>(readback_bytes),
                        memexport_range.size_bytes);
      } else {
        std::memcpy(dest_ptr, readback_bytes, memexport_range.size_bytes);
      }
#if XE_PLATFORM_ANDROID
      if (android_memexport_stats_log) {
        LogAndroidMemexportBufferStats(android_memexport_fast_copy_sequence,
                                       "fast", "guest_after_copy",
                                       dest_address, memexport_range.size_bytes,
                                       dest_ptr);
      }
#endif  // XE_PLATFORM_ANDROID
      readback_bytes += memexport_range.size_bytes;
    }
  }

  // Swap buffer index for next time this specific memexport address is used
  // This way next time we write to the other buffer and read from this one
  rb.current_index = 1 - rb.current_index;
}

void VulkanCommandProcessor::EvictOldReadbackBuffers(
    std::unordered_map<uint64_t, ReadbackBuffer>& buffer_map) {
  if (frame_current_ <= kReadbackBufferEvictionAgeFrames) {
    return;
  }

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  for (auto it = buffer_map.begin(); it != buffer_map.end();) {
    if (it->second.last_used_frame <
        frame_current_ - kReadbackBufferEvictionAgeFrames) {
      // Deferred guest memory writes may point into these buffers.
      memory_->FlushDeferredPhysicalMemoryWrites(uint32_t(it->first >> 32),
                                                 uint32_t(it->first));
      // Unmap and release both buffers
      for (int i = 0; i < 2; i++) {
        if (it->second.mapped_data[i] != nullptr) {
          dfn.vkUnmapMemory(device, it->second.memories[i]);
        }
        if (it->second.buffers[i] != VK_NULL_HANDLE) {
          dfn.vkDestroyBuffer(device, it->second.buffers[i], nullptr);
        }
        if (it->second.memories[i] != VK_NULL_HANDLE) {
          dfn.vkFreeMemory(device, it->second.memories[i], nullptr);
        }
      }
      it = buffer_map.erase(it);
    } else {
      ++it;
    }
  }
}

bool VulkanCommandProcessor::IsResolveReadbackDormant(uint32_t written_address,
                                                      uint32_t written_length) {
  const ReadbackResolveMode readback_mode = GetReadbackResolveMode();
  const bool use_delayed_sync = (readback_mode == ReadbackResolveMode::kFast ||
                                 readback_mode == ReadbackResolveMode::kSome);
  if (!use_delayed_sync || !cvars::readback_resolve_deferred ||
      !cvars::readback_resolve_adaptive_gpu_copy || !written_length ||
      texture_cache_->IsDrawResolutionScaled() ||
      uint64_t(written_length) <=
          uint64_t(cvars::readback_resolve_defer_min_kb) * 1024) {
    return false;
  }
  const uint64_t resolve_key =
      MakeReadbackResolveKey(written_address, written_length);
  auto it = readback_buffers_.find(resolve_key);
  if (it == readback_buffers_.end()) {
    return false;
  }
  ReadbackBuffer& rb = it->second;
  if (memory_->ConsumeDeferredPhysicalWriteAccessed(resolve_key)) {
    rb.unused_deferred_resolves = 0;
    rb.gpu_copy_dormant = false;
    return false;
  }
  if (!rb.gpu_copy_dormant) {
    return false;
  }
  const uint32_t dormant_idx = rb.dormant_read_index;
  if (rb.buffers[dormant_idx] == VK_NULL_HANDLE ||
      written_length > rb.sizes[dormant_idx] ||
      rb.mapped_data[dormant_idx] == nullptr) {
    rb.gpu_copy_dormant = false;
    rb.unused_deferred_resolves = 0;
    return false;
  }
  return true;
}

void VulkanCommandProcessor::RecordDormantResolveReadbackSkipped(
    uint32_t written_address, uint32_t written_length) {
  const uint64_t resolve_key =
      MakeReadbackResolveKey(written_address, written_length);
  auto it = readback_buffers_.find(resolve_key);
  if (it == readback_buffers_.end()) {
    return;
  }
  ReadbackBuffer& rb = it->second;
  const uint32_t dormant_idx = rb.dormant_read_index;
  if (!rb.gpu_copy_dormant || rb.buffers[dormant_idx] == VK_NULL_HANDLE ||
      written_length > rb.sizes[dormant_idx] ||
      rb.mapped_data[dormant_idx] == nullptr) {
    return;
  }
  rb.last_used_frame = frame_current_;
  memory_->DeferPhysicalMemoryWrite(written_address, written_length,
                                    rb.mapped_data[dormant_idx], resolve_key);
  ++DeferredCommandBuffer::work_stats().readback_gpu_copies_skipped;
  DeferredCommandBuffer::work_stats().readback_gpu_bytes_skipped +=
      written_length;
}

bool VulkanCommandProcessor::IssueCopy() {
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES

  if (!BeginSubmission(true)) {
    return false;
  }

  // Push debug marker for resolve operation.
  if (debug_markers_enabled_) {
    PushDebugMarker("IssueCopy (Resolve)");
  }

  uint32_t written_address, written_length;
  if (!render_target_cache_->Resolve(*memory_, *shared_memory_, *texture_cache_,
                                     written_address, written_length)) {
    if (debug_markers_enabled_) {
      PopDebugMarker();
    }
    return false;
  }
  RecordResolveWritten(written_address, written_length);
  if (cvars::vulkan_debug_clear_textures_after_resolve && written_length) {
    // Diagnostic: rules out stale texture cache entries over resolved memory.
    if (EndSubmission(false) && AwaitAllQueueOperationsCompletion()) {
      texture_cache_->ClearCache();
    }
    BeginSubmission(true);
  }

  // CPU readback resolve path (if not disabled).
  ReadbackResolveMode readback_mode = GetReadbackResolveMode();
#if XE_PLATFORM_ANDROID
  static uint32_t android_resolve_total = 0;
  static uint32_t android_resolve_written_total = 0;
  static uint32_t android_resolve_unscaled_readback_total = 0;
  static uint32_t android_resolve_scaled_readback_total = 0;
  static uint32_t android_resolve_copy_total = 0;
  static uint32_t android_resolve_inaccessible_total = 0;
  static uint64_t android_resolve_last_summary_ms = 0;
  ++android_resolve_total;
  if (written_length) {
    ++android_resolve_written_total;
  }
  bool android_resolve_detail_log =
      cvars::halo_android_diagnostics && written_length &&
      (android_resolve_written_total <= 24 ||
       (android_resolve_written_total % 120) == 0);
  const bool android_resolve_frontbuffer =
      written_address == 0x03044000 && written_length >= 0x300000;
  const bool android_resolve_stats_log =
      cvars::halo_android_diagnostics && written_length &&
      (android_resolve_written_total <= 24 ||
       (android_resolve_frontbuffer &&
        (android_resolve_written_total % 600) == 0));
  if (android_resolve_detail_log) {
    XELOGI(
        "HaloReach ResolveWrite total={} written={} addr=0x{:08X} len={} "
        "mode={} draw_scaled={}",
        android_resolve_total, android_resolve_written_total, written_address,
        written_length, AndroidReadbackModeName(readback_mode),
        uint32_t(texture_cache_->IsDrawResolutionScaled()));
  }
#endif  // XE_PLATFORM_ANDROID
  if (readback_mode != ReadbackResolveMode::kDisabled &&
      !texture_cache_->IsDrawResolutionScaled() && written_length > 0 &&
      (!cvars::readback_resolve_max_kb ||
       written_length <= cvars::readback_resolve_max_kb * 1024)) {
#if XE_PLATFORM_ANDROID
    ++android_resolve_unscaled_readback_total;
#endif  // XE_PLATFORM_ANDROID
    // Early check: if destination memory is not accessible, skip all the
    // expensive GPU readback work.
    VirtualHeap* physical_heap = memory_->GetPhysicalHeap();
    bool memory_accessible = false;
    if (physical_heap) {
      HeapAllocationInfo alloc_info;
      if (physical_heap->QueryRegionInfo(written_address, &alloc_info) &&
          (alloc_info.state & kMemoryAllocationCommit) &&
          IsWritableProtect(alloc_info.protect)) {
        uint32_t end_address = written_address + written_length;
        uint32_t region_end = alloc_info.base_address + alloc_info.region_size;
        if (end_address <= region_end) {
          memory_accessible = true;
        }
      }
    }

    if (!memory_accessible) {
#if XE_PLATFORM_ANDROID
      ++android_resolve_inaccessible_total;
      if (android_resolve_detail_log) {
        XELOGI(
            "HaloReach ResolveSkip inaccessible addr=0x{:08X} len={} "
            "mode={}",
            written_address, written_length,
            AndroidReadbackModeName(readback_mode));
      }
#endif  // XE_PLATFORM_ANDROID
      // Destination memory not accessible, skip readback entirely
      PopDebugMarker();
      return true;
    }

    // Create a key for this specific resolve operation
    uint64_t resolve_key =
        MakeReadbackResolveKey(written_address, written_length);

    const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
    const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
    const VkDevice device = vulkan_device->device();

    ReadbackBuffer& rb = readback_buffers_[resolve_key];
    rb.last_used_frame = frame_current_;

    const bool use_delayed_sync_early =
        (readback_mode == ReadbackResolveMode::kFast ||
         readback_mode == ReadbackResolveMode::kSome);
    const bool eligible_for_adaptive_skip =
        use_delayed_sync_early && cvars::readback_resolve_deferred &&
        cvars::readback_resolve_adaptive_gpu_copy &&
        written_length > cvars::readback_resolve_defer_min_kb * 1024;
    if (memory_->ConsumeDeferredPhysicalWriteAccessed(resolve_key) ||
        !eligible_for_adaptive_skip) {
      rb.unused_deferred_resolves = 0;
      rb.gpu_copy_dormant = false;
    } else if (rb.gpu_copy_dormant) {
      const uint32_t dormant_idx = rb.dormant_read_index;
      if (rb.buffers[dormant_idx] != VK_NULL_HANDLE &&
          written_length <= rb.sizes[dormant_idx] &&
          rb.mapped_data[dormant_idx] != nullptr) {
        // Keep the deferred page-fault trap armed pointing to the last
        // GPU-complete staging buffer; skip the GPU barrier and copy.
        memory_->DeferPhysicalMemoryWrite(
            written_address, written_length, rb.mapped_data[dormant_idx],
            resolve_key);
        ++DeferredCommandBuffer::work_stats().readback_gpu_copies_skipped;
        DeferredCommandBuffer::work_stats().readback_gpu_bytes_skipped +=
            written_length;
        PopDebugMarker();
        return true;
      }
      rb.gpu_copy_dormant = false;
      rb.unused_deferred_resolves = 0;
    }

    uint32_t write_index = rb.current_index;
    uint32_t size = AlignReadbackBufferSize(written_length);

    // Allocate/resize write buffer if needed
    if (size > rb.sizes[write_index]) {
      // Create buffer with TRANSFER_DST usage for copying from GPU.
      VkBufferCreateInfo buffer_info = {};
      buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
      buffer_info.size = size;
      buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

      VkBuffer new_buffer;
      if (dfn.vkCreateBuffer(device, &buffer_info, nullptr, &new_buffer) !=
          VK_SUCCESS) {
        XELOGE(
            "VulkanCommandProcessor: Failed to create readback buffer of {} MB",
            size >> 20);
        PopDebugMarker();
        return true;
      }

      // Get memory requirements.
      VkMemoryRequirements memory_requirements;
      dfn.vkGetBufferMemoryRequirements(device, new_buffer,
                                        &memory_requirements);

      // Allocate HOST_VISIBLE | HOST_CACHED | HOST_COHERENT memory for
      // readback.
      const uint32_t memory_type_index = ui::vulkan::util::ChooseMemoryType(
          vulkan_device->memory_types(), memory_requirements.memoryTypeBits,
          ui::vulkan::util::MemoryPurpose::kReadback);

      if (memory_type_index == UINT32_MAX) {
        XELOGE(
            "VulkanCommandProcessor: Failed to find memory type for readback "
            "buffer");
        dfn.vkDestroyBuffer(device, new_buffer, nullptr);
        PopDebugMarker();
        return true;
      }

      VkMemoryAllocateInfo memory_info = {};
      memory_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
      memory_info.allocationSize = memory_requirements.size;
      memory_info.memoryTypeIndex = memory_type_index;

      VkDeviceMemory new_memory;
      if (dfn.vkAllocateMemory(device, &memory_info, nullptr, &new_memory) !=
          VK_SUCCESS) {
        XELOGE(
            "VulkanCommandProcessor: Failed to allocate readback buffer "
            "memory");
        dfn.vkDestroyBuffer(device, new_buffer, nullptr);
        PopDebugMarker();
        return true;
      }

      // Bind memory to buffer.
      if (dfn.vkBindBufferMemory(device, new_buffer, new_memory, 0) !=
          VK_SUCCESS) {
        XELOGE("VulkanCommandProcessor: Failed to bind readback buffer memory");
        dfn.vkFreeMemory(device, new_memory, nullptr);
        dfn.vkDestroyBuffer(device, new_buffer, nullptr);
        PopDebugMarker();
        return true;
      }

      // Deferred guest memory writes may point into the buffer being
      // replaced.
      memory_->FlushDeferredPhysicalMemoryWrites(written_address,
                                                 written_length);
      // Clean up old buffer if exists
      // Must wait for GPU to finish using the buffer before destroying it
      if (rb.buffers[write_index] != VK_NULL_HANDLE) {
        if (!AwaitAllQueueOperationsCompletion()) {
          XELOGE(
              "VulkanCommandProcessor: Failed to wait for GPU before "
              "destroying old readback buffer");
          dfn.vkDestroyBuffer(device, new_buffer, nullptr);
          dfn.vkFreeMemory(device, new_memory, nullptr);
          PopDebugMarker();
          return true;
        }
      }
      if (rb.mapped_data[write_index] != nullptr) {
        dfn.vkUnmapMemory(device, rb.memories[write_index]);
        rb.mapped_data[write_index] = nullptr;
      }
      if (rb.buffers[write_index] != VK_NULL_HANDLE) {
        dfn.vkDestroyBuffer(device, rb.buffers[write_index], nullptr);
      }
      if (rb.memories[write_index] != VK_NULL_HANDLE) {
        dfn.vkFreeMemory(device, rb.memories[write_index], nullptr);
      }

      rb.buffers[write_index] = new_buffer;
      rb.memories[write_index] = new_memory;
      rb.sizes[write_index] = size;

      // Map the new buffer persistently
      if (dfn.vkMapMemory(device, new_memory, 0, size, 0,
                          &rb.mapped_data[write_index]) != VK_SUCCESS) {
        XELOGE(
            "VulkanCommandProcessor: Failed to persistently map readback "
            "buffer");
        rb.mapped_data[write_index] = nullptr;
      }
    }

    VkBuffer shared_memory_buffer = shared_memory_->buffer();

    // Ensure shared memory is ready for transfer and end any active render
    // pass.
    shared_memory_->Use(VulkanSharedMemory::Usage::kRead);
    SubmitBarriers(true);

    InsertDebugMarker("Resolve Readback: 0x%08X, %u bytes", written_address,
                      written_length);

    // Copy GPU buffer → staging buffer.
    VkBufferCopy copy_region = {};
    copy_region.srcOffset = written_address;
    copy_region.dstOffset = 0;
    copy_region.size = written_length;

    deferred_command_buffer_.CmdVkCopyBuffer(
        shared_memory_buffer, rb.buffers[write_index], 1, &copy_region);

    bool use_delayed_sync = (readback_mode == ReadbackResolveMode::kFast ||
                             readback_mode == ReadbackResolveMode::kSome);
    uint32_t read_index = write_index;

    if (use_delayed_sync) {
      // Use previous frame's data (avoid stall)
      read_index = 1 - write_index;
    } else {
      // Wait for GPU to finish (accurate but slow)
      if (!AwaitAllQueueOperationsCompletion()) {
        XELOGE(
            "VulkanCommandProcessor: Failed to complete queue operations for "
            "resolve readback");
        PopDebugMarker();
        return true;
      }
    }

    bool is_cache_miss = false;
    // If using delayed sync but previous buffer doesn't exist, use current
    // buffer with sync as fallback
    if (use_delayed_sync && (rb.buffers[read_index] == VK_NULL_HANDLE ||
                             written_length > rb.sizes[read_index])) {
      is_cache_miss = true;
      ++DeferredCommandBuffer::work_stats().readback_waits;
      read_index = write_index;
      if (!AwaitAllQueueOperationsCompletion()) {
        XELOGE(
            "VulkanCommandProcessor: Failed to complete queue operations for "
            "resolve readback fallback");
        PopDebugMarker();
        return true;
      }
    }

    bool should_copy =
        (readback_mode == ReadbackResolveMode::kSome) ? is_cache_miss : true;
    if (should_copy && rb.buffers[read_index] != VK_NULL_HANDLE &&
        written_length <= rb.sizes[read_index] &&
        rb.mapped_data[read_index] != nullptr) {
      uint8_t* dest_ptr = memory_->TranslatePhysical(written_address);
      uint8_t* readback_ptr = static_cast<uint8_t*>(rb.mapped_data[read_index]);
#if XE_PLATFORM_ANDROID
      if (android_resolve_stats_log) {
        LogAndroidResolveBufferStats(android_resolve_written_total, "staging",
                                     written_address, written_length,
                                     readback_ptr);
      }
#endif  // XE_PLATFORM_ANDROID
      if (cvars::readback_resolve_deferred && read_index != write_index &&
          written_length > cvars::readback_resolve_defer_min_kb * 1024) {
        // The previous resolve's data (already complete, as with the eager
        // copy) goes to guest memory on first CPU access.
        memory_->DeferPhysicalMemoryWrite(written_address, written_length,
                                          readback_ptr, resolve_key);
        if (cvars::readback_resolve_adaptive_gpu_copy) {
          ++rb.unused_deferred_resolves;
          const uint32_t idle_threshold =
              std::max<uint32_t>(1, cvars::readback_resolve_adaptive_idle_frames);
          if (rb.unused_deferred_resolves >= idle_threshold) {
            rb.dormant_read_index = read_index;
            rb.gpu_copy_dormant = true;
          }
        }
      } else {
        memory::vastcpy(dest_ptr, readback_ptr, written_length);
      }
      ++DeferredCommandBuffer::work_stats().readback_copies;
      DeferredCommandBuffer::work_stats().readback_bytes += written_length;
#if XE_PLATFORM_ANDROID
      if (android_resolve_stats_log) {
        LogAndroidResolveBufferStats(android_resolve_written_total,
                                     "guest_after_copy", written_address,
                                     written_length, dest_ptr);
      }
      MaybeDumpAndroidResolveImage(android_resolve_written_total,
                                   written_address, written_length, dest_ptr);
      ++android_resolve_copy_total;
      if (android_resolve_detail_log) {
        XELOGI(
            "HaloReach ResolveCopy addr=0x{:08X} len={} mode={} "
            "read_index={} delayed={} cache_miss={}",
            written_address, written_length,
            AndroidReadbackModeName(readback_mode), read_index,
            uint32_t(use_delayed_sync), uint32_t(is_cache_miss));
      }
#endif  // XE_PLATFORM_ANDROID
    }

    // Swap buffer index for next time this specific resolve address is used
    rb.current_index = 1 - rb.current_index;
  } else if (readback_mode != ReadbackResolveMode::kDisabled &&
             texture_cache_->IsDrawResolutionScaled() && written_length > 0) {
#if XE_PLATFORM_ANDROID
    ++android_resolve_scaled_readback_total;
#endif  // XE_PLATFORM_ANDROID
    /* Scaled resolution readback path - GPU compute shader downscaling */

    // Early check: if destination memory is not accessible, skip all the
    // expensive GPU readback work.
    VirtualHeap* physical_heap = memory_->GetPhysicalHeap();
    bool memory_accessible = false;
    if (physical_heap) {
      HeapAllocationInfo alloc_info;
      if (physical_heap->QueryRegionInfo(written_address, &alloc_info) &&
          (alloc_info.state & kMemoryAllocationCommit) &&
          IsWritableProtect(alloc_info.protect)) {
        uint32_t end_address = written_address + written_length;
        uint32_t region_end = alloc_info.base_address + alloc_info.region_size;
        if (end_address <= region_end) {
          memory_accessible = true;
        }
      }
    }

    if (!memory_accessible) {
#if XE_PLATFORM_ANDROID
      ++android_resolve_inaccessible_total;
      if (android_resolve_detail_log) {
        XELOGI(
            "HaloReach ResolveSkip scaled inaccessible addr=0x{:08X} len={} "
            "mode={}",
            written_address, written_length,
            AndroidReadbackModeName(readback_mode));
      }
#endif  // XE_PLATFORM_ANDROID
      // Destination memory not accessible, skip readback entirely
      if (debug_markers_enabled_) {
        PopDebugMarker();
      }
      return true;
    }

    // Get scaled resolve buffer (works for both sparse and simple buffer modes)
    VkBuffer scaled_buffer = texture_cache_->GetCurrentScaledResolveBuffer();
    if (scaled_buffer == VK_NULL_HANDLE) {
      XELOGE("VulkanCommandProcessor: No scaled resolve buffer available");
      if (debug_markers_enabled_) {
        PopDebugMarker();
      }
      return true;
    }

    // Get the current scaled resolve range (not the buffer's total range)
    uint32_t scaled_length = static_cast<uint32_t>(
        texture_cache_->GetCurrentScaledResolveRangeLengthScaled());
    uint64_t scaled_address =
        texture_cache_->GetCurrentScaledResolveRangeStartScaled();

    // Calculate offset within the buffer using the buffer's base address.
    // GetCurrentScaledResolveBufferBaseOffset() returns:
    // - For sparse buffers: buffer_index << 30 (same as D3D12's 1GB chunks)
    // - For simple buffers: the buffer's range_start_scaled
    uint64_t buffer_base =
        texture_cache_->GetCurrentScaledResolveBufferBaseOffset();
    if (scaled_address < buffer_base) {
      XELOGE(
          "VulkanCommandProcessor: Scaled address {} is before buffer start {}",
          scaled_address, buffer_base);
      if (debug_markers_enabled_) {
        PopDebugMarker();
      }
      return true;
    }
    uint64_t source_offset = scaled_address - buffer_base;

    // Get format info for downscaling
    auto copy_dest_info = register_file_->Get<reg::RB_COPY_DEST_INFO>();
    const FormatInfo* format_info =
        FormatInfo::Get(static_cast<uint32_t>(copy_dest_info.copy_dest_format));
    uint32_t bits_per_pixel = format_info->bits_per_pixel;

    uint32_t scale_x = texture_cache_->draw_resolution_scale_x();
    uint32_t scale_y = texture_cache_->draw_resolution_scale_y();

    assert_true(scale_x >= 1 &&
                scale_x <= TextureCache::kMaxDrawResolutionScaleAlongAxis);
    assert_true(scale_y >= 1 &&
                scale_y <= TextureCache::kMaxDrawResolutionScaleAlongAxis);
    assert_true(scale_x > 1 || scale_y > 1);
    assert_true(bits_per_pixel == 8 || bits_per_pixel == 16 ||
                bits_per_pixel == 32 || bits_per_pixel == 64);

    // Use the same keying as non-scaled path
    uint64_t resolve_key =
        MakeReadbackResolveKey(written_address, written_length);

    ReadbackBuffer& rb = readback_buffers_[resolve_key];
    rb.last_used_frame = frame_current_;

    const bool use_delayed_sync_early =
        (readback_mode == ReadbackResolveMode::kFast ||
         readback_mode == ReadbackResolveMode::kSome);
    const bool eligible_for_adaptive_skip =
        use_delayed_sync_early && cvars::readback_resolve_deferred &&
        cvars::readback_resolve_adaptive_gpu_copy &&
        written_length > cvars::readback_resolve_defer_min_kb * 1024;
    if (memory_->ConsumeDeferredPhysicalWriteAccessed(resolve_key) ||
        !eligible_for_adaptive_skip) {
      rb.unused_deferred_resolves = 0;
      rb.gpu_copy_dormant = false;
    } else if (rb.gpu_copy_dormant) {
      const uint32_t dormant_idx = rb.dormant_read_index;
      if (rb.buffers[dormant_idx] != VK_NULL_HANDLE &&
          written_length <= rb.sizes[dormant_idx] &&
          rb.mapped_data[dormant_idx] != nullptr) {
        memory_->DeferPhysicalMemoryWrite(
            written_address, written_length, rb.mapped_data[dormant_idx],
            resolve_key);
        ++DeferredCommandBuffer::work_stats().readback_gpu_copies_skipped;
        DeferredCommandBuffer::work_stats().readback_gpu_bytes_skipped +=
            written_length;
        if (debug_markers_enabled_) {
          PopDebugMarker();
        }
        return true;
      }
      rb.gpu_copy_dormant = false;
      rb.unused_deferred_resolves = 0;
    }

    uint32_t write_index = rb.current_index;
    // Readback buffer is now 1x size (downscaled), not scaled_length
    uint32_t size = AlignReadbackBufferSize(written_length);

    const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
    const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
    const VkDevice device = vulkan_device->device();

    // Allocate/resize write buffer if needed (1x size now)
    if (size > rb.sizes[write_index]) {
      VkBufferCreateInfo buffer_info = {};
      buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
      buffer_info.size = size;
      buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

      VkBuffer new_buffer;
      if (dfn.vkCreateBuffer(device, &buffer_info, nullptr, &new_buffer) !=
          VK_SUCCESS) {
        XELOGE(
            "VulkanCommandProcessor: Failed to create scaled readback buffer "
            "of {} MB",
            size >> 20);
        if (debug_markers_enabled_) {
          PopDebugMarker();
        }
        return true;
      }

      VkMemoryRequirements memory_requirements;
      dfn.vkGetBufferMemoryRequirements(device, new_buffer,
                                        &memory_requirements);

      const uint32_t memory_type_index = ui::vulkan::util::ChooseMemoryType(
          vulkan_device->memory_types(), memory_requirements.memoryTypeBits,
          ui::vulkan::util::MemoryPurpose::kReadback);

      if (memory_type_index == UINT32_MAX) {
        XELOGE(
            "VulkanCommandProcessor: Failed to find memory type for scaled "
            "readback buffer");
        dfn.vkDestroyBuffer(device, new_buffer, nullptr);
        if (debug_markers_enabled_) {
          PopDebugMarker();
        }
        return true;
      }

      VkMemoryAllocateInfo memory_info = {};
      memory_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
      memory_info.allocationSize = memory_requirements.size;
      memory_info.memoryTypeIndex = memory_type_index;

      VkDeviceMemory new_memory;
      if (dfn.vkAllocateMemory(device, &memory_info, nullptr, &new_memory) !=
          VK_SUCCESS) {
        XELOGE(
            "VulkanCommandProcessor: Failed to allocate scaled readback "
            "buffer memory");
        dfn.vkDestroyBuffer(device, new_buffer, nullptr);
        if (debug_markers_enabled_) {
          PopDebugMarker();
        }
        return true;
      }

      if (dfn.vkBindBufferMemory(device, new_buffer, new_memory, 0) !=
          VK_SUCCESS) {
        XELOGE(
            "VulkanCommandProcessor: Failed to bind scaled readback buffer "
            "memory");
        dfn.vkFreeMemory(device, new_memory, nullptr);
        dfn.vkDestroyBuffer(device, new_buffer, nullptr);
        if (debug_markers_enabled_) {
          PopDebugMarker();
        }
        return true;
      }

      // Clean up old buffer if exists
      if (rb.buffers[write_index] != VK_NULL_HANDLE) {
        if (!AwaitAllQueueOperationsCompletion()) {
          XELOGE(
              "VulkanCommandProcessor: Failed to wait for GPU before "
              "destroying old scaled readback buffer");
          dfn.vkDestroyBuffer(device, new_buffer, nullptr);
          dfn.vkFreeMemory(device, new_memory, nullptr);
          if (debug_markers_enabled_) {
            PopDebugMarker();
          }
          return true;
        }
      }
      if (rb.mapped_data[write_index] != nullptr) {
        dfn.vkUnmapMemory(device, rb.memories[write_index]);
        rb.mapped_data[write_index] = nullptr;
      }
      if (rb.buffers[write_index] != VK_NULL_HANDLE) {
        dfn.vkDestroyBuffer(device, rb.buffers[write_index], nullptr);
      }
      if (rb.memories[write_index] != VK_NULL_HANDLE) {
        dfn.vkFreeMemory(device, rb.memories[write_index], nullptr);
      }

      rb.buffers[write_index] = new_buffer;
      rb.memories[write_index] = new_memory;
      rb.sizes[write_index] = size;

      // Map the new buffer persistently
      if (dfn.vkMapMemory(device, new_memory, 0, size, 0,
                          &rb.mapped_data[write_index]) != VK_SUCCESS) {
        XELOGE(
            "VulkanCommandProcessor: Failed to persistently map scaled "
            "readback buffer");
        rb.mapped_data[write_index] = nullptr;
      }
    }

    // Ensure intermediate buffer for GPU downscaling is large enough
    uint32_t downscale_buffer_size = AlignReadbackBufferSize(written_length);
    if (downscale_buffer_size > resolve_downscale_buffer_size_) {
      // Clean up old buffer
      if (resolve_downscale_buffer_ != VK_NULL_HANDLE) {
        if (!AwaitAllQueueOperationsCompletion()) {
          XELOGE(
              "VulkanCommandProcessor: Failed to wait for GPU before "
              "destroying old downscale buffer");
          if (debug_markers_enabled_) {
            PopDebugMarker();
          }
          return true;
        }
        dfn.vkDestroyBuffer(device, resolve_downscale_buffer_, nullptr);
        dfn.vkFreeMemory(device, resolve_downscale_buffer_memory_, nullptr);
        resolve_downscale_buffer_ = VK_NULL_HANDLE;
        resolve_downscale_buffer_memory_ = VK_NULL_HANDLE;
        resolve_downscale_buffer_size_ = 0;
      }

      VkBufferCreateInfo buffer_info = {};
      buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
      buffer_info.size = downscale_buffer_size;
      buffer_info.usage =
          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
      buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

      if (dfn.vkCreateBuffer(device, &buffer_info, nullptr,
                             &resolve_downscale_buffer_) != VK_SUCCESS) {
        XELOGE(
            "VulkanCommandProcessor: Failed to create {} MB downscale buffer",
            downscale_buffer_size >> 20);
        if (debug_markers_enabled_) {
          PopDebugMarker();
        }
        return true;
      }

      VkMemoryRequirements memory_requirements;
      dfn.vkGetBufferMemoryRequirements(device, resolve_downscale_buffer_,
                                        &memory_requirements);

      const uint32_t memory_type_index = ui::vulkan::util::ChooseMemoryType(
          vulkan_device->memory_types(), memory_requirements.memoryTypeBits,
          ui::vulkan::util::MemoryPurpose::kDeviceLocal);

      if (memory_type_index == UINT32_MAX) {
        XELOGE(
            "VulkanCommandProcessor: Failed to find memory type for downscale "
            "buffer");
        dfn.vkDestroyBuffer(device, resolve_downscale_buffer_, nullptr);
        resolve_downscale_buffer_ = VK_NULL_HANDLE;
        if (debug_markers_enabled_) {
          PopDebugMarker();
        }
        return true;
      }

      VkMemoryAllocateInfo memory_info = {};
      memory_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
      memory_info.allocationSize = memory_requirements.size;
      memory_info.memoryTypeIndex = memory_type_index;

      if (dfn.vkAllocateMemory(device, &memory_info, nullptr,
                               &resolve_downscale_buffer_memory_) !=
          VK_SUCCESS) {
        XELOGE(
            "VulkanCommandProcessor: Failed to allocate downscale buffer "
            "memory");
        dfn.vkDestroyBuffer(device, resolve_downscale_buffer_, nullptr);
        resolve_downscale_buffer_ = VK_NULL_HANDLE;
        if (debug_markers_enabled_) {
          PopDebugMarker();
        }
        return true;
      }

      if (dfn.vkBindBufferMemory(device, resolve_downscale_buffer_,
                                 resolve_downscale_buffer_memory_,
                                 0) != VK_SUCCESS) {
        XELOGE(
            "VulkanCommandProcessor: Failed to bind downscale buffer memory");
        dfn.vkFreeMemory(device, resolve_downscale_buffer_memory_, nullptr);
        dfn.vkDestroyBuffer(device, resolve_downscale_buffer_, nullptr);
        resolve_downscale_buffer_ = VK_NULL_HANDLE;
        resolve_downscale_buffer_memory_ = VK_NULL_HANDLE;
        if (debug_markers_enabled_) {
          PopDebugMarker();
        }
        return true;
      }

      resolve_downscale_buffer_size_ = downscale_buffer_size;
    }

    // Allocate descriptor set for source and destination buffers.
    // Uses pool chain to avoid mid-frame GPU stalls on pool exhaustion.
    VkDescriptorSet descriptor_set =
        resolve_downscale_descriptor_pool_chain_->Allocate(
            GetCurrentSubmission());
    if (descriptor_set == VK_NULL_HANDLE) {
      XELOGE(
          "VulkanCommandProcessor: Failed to allocate resolve downscale "
          "descriptor set from pool chain");
      if (debug_markers_enabled_) {
        PopDebugMarker();
      }
      return true;
    }

    // Ensure submission is open
    if (!BeginSubmission(true)) {
      XELOGE(
          "VulkanCommandProcessor: Failed to begin submission for scaled "
          "resolve readback");
      if (debug_markers_enabled_) {
        PopDebugMarker();
      }
      return true;
    }

    // Update descriptor set with buffer bindings
    // Bind source buffer at offset 0 to avoid alignment issues - offset is
    // passed via push constants and applied in the shader
    std::array<VkDescriptorBufferInfo, 2> buffer_infos;
    buffer_infos[0].buffer = scaled_buffer;
    buffer_infos[0].offset = 0;
    buffer_infos[0].range = VK_WHOLE_SIZE;
    // Destination buffer (intermediate device-local buffer)
    buffer_infos[1].buffer = resolve_downscale_buffer_;
    buffer_infos[1].offset = 0;
    buffer_infos[1].range = written_length;

    std::array<VkWriteDescriptorSet, 2> descriptor_writes;
    descriptor_writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    descriptor_writes[0].pNext = nullptr;
    descriptor_writes[0].dstSet = descriptor_set;
    descriptor_writes[0].dstBinding = 0;
    descriptor_writes[0].dstArrayElement = 0;
    descriptor_writes[0].descriptorCount = 1;
    descriptor_writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    descriptor_writes[0].pImageInfo = nullptr;
    descriptor_writes[0].pBufferInfo = &buffer_infos[0];
    descriptor_writes[0].pTexelBufferView = nullptr;

    descriptor_writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    descriptor_writes[1].pNext = nullptr;
    descriptor_writes[1].dstSet = descriptor_set;
    descriptor_writes[1].dstBinding = 1;
    descriptor_writes[1].dstArrayElement = 0;
    descriptor_writes[1].descriptorCount = 1;
    descriptor_writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    descriptor_writes[1].pImageInfo = nullptr;
    descriptor_writes[1].pBufferInfo = &buffer_infos[1];
    descriptor_writes[1].pTexelBufferView = nullptr;

    dfn.vkUpdateDescriptorSets(device, uint32_t(descriptor_writes.size()),
                               descriptor_writes.data(), 0, nullptr);

    // End any active render pass and submit barriers
    SubmitBarriers(true);

    // Barrier for source buffer - ensure resolve copy compute shader writes
    // are complete before readback compute shader reads.
    VkBufferMemoryBarrier source_barrier = {};
    source_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    source_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    source_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    source_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    source_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    source_barrier.buffer = scaled_buffer;
    source_barrier.offset = 0;
    source_barrier.size = VK_WHOLE_SIZE;
    deferred_command_buffer_.CmdVkPipelineBarrier(
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &source_barrier,
        0, nullptr);

    PushDebugMarker("Resolve Downscale: 0x%08X, %u bytes -> %u bytes",
                    written_address, scaled_length, written_length);

    // Bind compute pipeline
    BindExternalComputePipeline(resolve_downscale_pipeline_);

    // Push constants
    uint32_t pixel_size_log2;
    xe::bit_scan_forward(bits_per_pixel >> 3, &pixel_size_log2);
    uint32_t bytes_per_pixel = 1u << pixel_size_log2;
    uint32_t tile_size_1x = 32 * 32 * bytes_per_pixel;
    uint32_t tile_count = written_length / tile_size_1x;

    // Skip if no complete tiles to process
    if (tile_count == 0) {
      XELOGW(
          "VulkanCommandProcessor: Scaled resolve has no complete tiles "
          "(written_length=%u, tile_size=%u)",
          written_length, tile_size_1x);
      if (debug_markers_enabled_) {
        PopDebugMarker();  // Pop "Resolve Downscale"
        PopDebugMarker();  // Pop "IssueCopy (Resolve)"
      }
      return true;
    }

    ResolveDownscaleConstants constants;
    constants.scale_x = scale_x;
    constants.scale_y = scale_y;
    constants.pixel_size_log2 = pixel_size_log2;
    constants.tile_count = tile_count;
    constants.source_offset_bytes = static_cast<uint32_t>(source_offset);
    // Optionally sample from center of scaled block instead of top-left.
    constants.half_pixel_offset = (cvars::readback_resolve_half_pixel_offset &&
                                   (scale_x > 1 || scale_y > 1))
                                      ? 1
                                      : 0;
    deferred_command_buffer_.CmdVkPushConstants(
        resolve_downscale_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
        sizeof(constants), &constants);

    // Bind descriptor set
    deferred_command_buffer_.CmdVkBindDescriptorSets(
        VK_PIPELINE_BIND_POINT_COMPUTE, resolve_downscale_pipeline_layout_, 0,
        1, &descriptor_set, 0, nullptr);

    // Dispatch compute shader - one thread group per 32x32 tile
    deferred_command_buffer_.CmdVkDispatch(tile_count, 1, 1);

    // Barrier for compute shader output before copy
    VkBufferMemoryBarrier downscale_barrier = {};
    downscale_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    downscale_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    downscale_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    downscale_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    downscale_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    downscale_barrier.buffer = resolve_downscale_buffer_;
    downscale_barrier.offset = 0;
    downscale_barrier.size = written_length;
    deferred_command_buffer_.CmdVkPipelineBarrier(
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
        0, nullptr, 1, &downscale_barrier, 0, nullptr);

    // Copy downscaled data to readback buffer
    VkBufferCopy copy_region = {};
    copy_region.srcOffset = 0;
    copy_region.dstOffset = 0;
    copy_region.size = written_length;
    deferred_command_buffer_.CmdVkCopyBuffer(
        resolve_downscale_buffer_, rb.buffers[write_index], 1, &copy_region);

    PopDebugMarker();

    bool use_delayed_sync = (readback_mode == ReadbackResolveMode::kFast ||
                             readback_mode == ReadbackResolveMode::kSome);
    uint32_t read_index = write_index;

    if (use_delayed_sync) {
      // Use previous frame's data (avoid stall)
      read_index = 1 - write_index;
    } else {
      // Wait for GPU to finish (accurate but slow)
      if (!AwaitAllQueueOperationsCompletion()) {
        XELOGE(
            "VulkanCommandProcessor: Failed to complete queue operations for "
            "scaled resolve readback");
        if (debug_markers_enabled_) {
          PopDebugMarker();
        }
        return true;
      }
    }

    // Check if we have valid data to read from
    bool is_cache_miss = false;
    if (use_delayed_sync && (rb.buffers[read_index] == VK_NULL_HANDLE ||
                             written_length > rb.sizes[read_index] ||
                             rb.mapped_data[read_index] == nullptr)) {
      // Cache miss - need to sync and use current buffer
      is_cache_miss = true;
      ++DeferredCommandBuffer::work_stats().readback_waits;
      read_index = write_index;
      if (!AwaitAllQueueOperationsCompletion()) {
        XELOGE(
            "VulkanCommandProcessor: Failed to complete queue operations for "
            "scaled resolve readback fallback");
        if (debug_markers_enabled_) {
          PopDebugMarker();
        }
        return true;
      }
    }

    // Copy to guest memory
    // "some" mode: only copy on cache miss (saves CPU)
    // "fast" mode: always copy (1 frame behind, no GPU stall)
    // "full" mode: always copy (GPU sync already done above)
    bool should_copy =
        (readback_mode == ReadbackResolveMode::kSome) ? is_cache_miss : true;

    // Simple memcpy (or deferred page-fault write) - data is already
    // downscaled by GPU.
    if (should_copy && rb.mapped_data[read_index] != nullptr &&
        written_length <= rb.sizes[read_index]) {
      uint8_t* readback_ptr = static_cast<uint8_t*>(rb.mapped_data[read_index]);
      if (cvars::readback_resolve_deferred && read_index != write_index &&
          written_length > cvars::readback_resolve_defer_min_kb * 1024) {
        memory_->DeferPhysicalMemoryWrite(written_address, written_length,
                                          readback_ptr, resolve_key);
        if (cvars::readback_resolve_adaptive_gpu_copy) {
          ++rb.unused_deferred_resolves;
          const uint32_t idle_threshold =
              std::max<uint32_t>(1, cvars::readback_resolve_adaptive_idle_frames);
          if (rb.unused_deferred_resolves >= idle_threshold) {
            rb.dormant_read_index = read_index;
            rb.gpu_copy_dormant = true;
          }
        }
      } else {
        uint8_t* physaddr = memory_->TranslatePhysical(written_address);
        memory::vastcpy(physaddr, readback_ptr, written_length);
      }
      ++DeferredCommandBuffer::work_stats().readback_copies;
      DeferredCommandBuffer::work_stats().readback_bytes += written_length;
#if XE_PLATFORM_ANDROID
      ++android_resolve_copy_total;
      if (android_resolve_detail_log) {
        XELOGI(
            "HaloReach ResolveCopy scaled addr=0x{:08X} len={} mode={} "
            "read_index={} delayed={} cache_miss={}",
            written_address, written_length,
            AndroidReadbackModeName(readback_mode), read_index,
            uint32_t(use_delayed_sync), uint32_t(is_cache_miss));
      }
#endif  // XE_PLATFORM_ANDROID
    }

    // Swap buffer index for next time
    rb.current_index = 1 - rb.current_index;
  }

#if XE_PLATFORM_ANDROID
  if (cvars::halo_android_diagnostics) {
    uint64_t now_ms = xe::Clock::QueryHostUptimeMillis();
    uint32_t summary_interval_ms = cvars::halo_android_gpu_summary_ms
                                       ? cvars::halo_android_gpu_summary_ms
                                       : 5000;
    if (!android_resolve_last_summary_ms ||
        now_ms - android_resolve_last_summary_ms >= summary_interval_ms) {
      XELOGI(
          "HaloReach ResolveSummary total={} written={} unscaled_readback={} "
          "scaled_readback={} copied={} inaccessible={} last_addr=0x{:08X} "
          "last_len={} mode={} draw_scaled={}",
          android_resolve_total, android_resolve_written_total,
          android_resolve_unscaled_readback_total,
          android_resolve_scaled_readback_total, android_resolve_copy_total,
          android_resolve_inaccessible_total, written_address, written_length,
          AndroidReadbackModeName(readback_mode),
          uint32_t(texture_cache_->IsDrawResolutionScaled()));
      android_resolve_last_summary_ms = now_ms;
    }
  }
#endif  // XE_PLATFORM_ANDROID

  // Pop debug marker for resolve operation.
  if (debug_markers_enabled_) {
    PopDebugMarker();
  }

  return true;
}

VkBuffer VulkanCommandProcessor::RequestReadbackBuffer(uint32_t size) {
  if (size == 0) {
    return VK_NULL_HANDLE;
  }

  size = AlignReadbackBufferSize(size);

  if (size > memexport_readback_buffer_size_) {
    const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
    const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
    const VkDevice device = vulkan_device->device();

    // Create buffer with TRANSFER_DST usage for copying from GPU.
    VkBufferCreateInfo buffer_info = {};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = size;
    buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer new_buffer;
    if (dfn.vkCreateBuffer(device, &buffer_info, nullptr, &new_buffer) !=
        VK_SUCCESS) {
      XELOGE(
          "VulkanCommandProcessor: Failed to create readback buffer of {} MB",
          size >> 20);
      return VK_NULL_HANDLE;
    }

    // Get memory requirements.
    VkMemoryRequirements memory_requirements;
    dfn.vkGetBufferMemoryRequirements(device, new_buffer, &memory_requirements);

    // Allocate HOST_VISIBLE | HOST_CACHED | HOST_COHERENT memory for readback.
    const uint32_t memory_type_index = ui::vulkan::util::ChooseMemoryType(
        vulkan_device->memory_types(), memory_requirements.memoryTypeBits,
        ui::vulkan::util::MemoryPurpose::kReadback);
    if (memory_type_index == UINT32_MAX) {
      XELOGE(
          "VulkanCommandProcessor: Failed to find suitable memory type for "
          "readback buffer");
      dfn.vkDestroyBuffer(device, new_buffer, nullptr);
      return VK_NULL_HANDLE;
    }

    VkMemoryAllocateInfo alloc_info = {};
    alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_info.allocationSize = memory_requirements.size;
    alloc_info.memoryTypeIndex = memory_type_index;

    VkDeviceMemory new_memory;
    if (dfn.vkAllocateMemory(device, &alloc_info, nullptr, &new_memory) !=
        VK_SUCCESS) {
      XELOGE(
          "VulkanCommandProcessor: Failed to allocate memory for readback "
          "buffer");
      dfn.vkDestroyBuffer(device, new_buffer, nullptr);
      return VK_NULL_HANDLE;
    }

    // Bind memory to buffer.
    if (dfn.vkBindBufferMemory(device, new_buffer, new_memory, 0) !=
        VK_SUCCESS) {
      XELOGE(
          "VulkanCommandProcessor: Failed to bind memory to readback buffer");
      dfn.vkFreeMemory(device, new_memory, nullptr);
      dfn.vkDestroyBuffer(device, new_buffer, nullptr);
      return VK_NULL_HANDLE;
    }

    // Destroy old buffer if it exists.
    if (memexport_readback_buffer_ != VK_NULL_HANDLE) {
      dfn.vkDestroyBuffer(device, memexport_readback_buffer_, nullptr);
      dfn.vkFreeMemory(device, memexport_readback_buffer_memory_, nullptr);
    }

    memexport_readback_buffer_ = new_buffer;
    memexport_readback_buffer_memory_ = new_memory;
    memexport_readback_buffer_size_ = size;
  }

  return memexport_readback_buffer_;
}

bool VulkanCommandProcessor::InitializeOcclusionQueryResources() {
  ShutdownOcclusionQueryResources();

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  if (!vulkan_device) {
    return false;
  }
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  VkQueryPoolCreateInfo pool_info;
  pool_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
  pool_info.pNext = nullptr;
  pool_info.flags = 0;
  pool_info.queryType = VK_QUERY_TYPE_OCCLUSION;
  pool_info.queryCount = kMaxOcclusionQueries;
  pool_info.pipelineStatistics = 0;
  if (dfn.vkCreateQueryPool(device, &pool_info, nullptr,
                            &occlusion_query_pool_) != VK_SUCCESS) {
    XELOGW(
        "VulkanCommandProcessor: Failed to create the occlusion query pool, "
        "falling back to fake sample counts.");
    return false;
  }

  VkBufferCreateInfo buffer_info;
  buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  buffer_info.pNext = nullptr;
  buffer_info.flags = 0;
  buffer_info.size = sizeof(uint64_t) * kMaxOcclusionQueries;
  buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  buffer_info.queueFamilyIndexCount = 0;
  buffer_info.pQueueFamilyIndices = nullptr;
  if (dfn.vkCreateBuffer(device, &buffer_info, nullptr,
                         &occlusion_query_readback_buffer_) != VK_SUCCESS) {
    XELOGW(
        "VulkanCommandProcessor: Failed to create the occlusion query "
        "readback buffer, falling back to fake sample counts.");
    ShutdownOcclusionQueryResources();
    return false;
  }

  VkMemoryRequirements memory_requirements;
  dfn.vkGetBufferMemoryRequirements(device, occlusion_query_readback_buffer_,
                                    &memory_requirements);
  uint32_t memory_type = ui::vulkan::util::ChooseMemoryType(
      vulkan_device->memory_types(), memory_requirements.memoryTypeBits,
      ui::vulkan::util::MemoryPurpose::kReadback);
  if (memory_type == UINT32_MAX) {
    XELOGW(
        "VulkanCommandProcessor: Failed to find a memory type for occlusion "
        "query readback, falling back to fake sample counts.");
    ShutdownOcclusionQueryResources();
    return false;
  }

  VkMemoryAllocateInfo allocate_info;
  allocate_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  allocate_info.pNext = nullptr;
  allocate_info.allocationSize = memory_requirements.size;
  allocate_info.memoryTypeIndex = memory_type;
  if (dfn.vkAllocateMemory(device, &allocate_info, nullptr,
                           &occlusion_query_readback_memory_) != VK_SUCCESS) {
    XELOGW(
        "VulkanCommandProcessor: Failed to allocate occlusion query readback "
        "memory, falling back to fake sample counts.");
    ShutdownOcclusionQueryResources();
    return false;
  }

  if (dfn.vkBindBufferMemory(device, occlusion_query_readback_buffer_,
                             occlusion_query_readback_memory_,
                             0) != VK_SUCCESS) {
    XELOGW(
        "VulkanCommandProcessor: Failed to bind occlusion query readback "
        "memory.");
    ShutdownOcclusionQueryResources();
    return false;
  }

  if (dfn.vkMapMemory(
          device, occlusion_query_readback_memory_, 0, VK_WHOLE_SIZE, 0,
          reinterpret_cast<void**>(&occlusion_query_readback_mapping_)) !=
      VK_SUCCESS) {
    XELOGW(
        "VulkanCommandProcessor: Failed to map occlusion query readback "
        "memory.");
    ShutdownOcclusionQueryResources();
    return false;
  }

  occlusion_query_cursor_ = 0;
  pending_occlusion_queries_.clear();
  active_occlusion_query_ = {};
  if (pipeline_cache_) {
    pipeline_cache_->SetGuestOcclusionQueryActive(false);
  }
  occlusion_query_resources_available_ = true;
  return true;
}

void VulkanCommandProcessor::ShutdownOcclusionQueryResources() {
  // Safely disable queries (ends any active query)
  DisableHostOcclusionQueries();

  const ui::vulkan::VulkanDevice* vulkan_device = GetVulkanDevice();
  if (occlusion_query_readback_mapping_ &&
      occlusion_query_readback_memory_ != VK_NULL_HANDLE && vulkan_device) {
    vulkan_device->functions().vkUnmapMemory(vulkan_device->device(),
                                             occlusion_query_readback_memory_);
  }
  occlusion_query_readback_mapping_ = nullptr;
  if (occlusion_query_readback_buffer_ != VK_NULL_HANDLE && vulkan_device) {
    vulkan_device->functions().vkDestroyBuffer(
        vulkan_device->device(), occlusion_query_readback_buffer_, nullptr);
  }
  occlusion_query_readback_buffer_ = VK_NULL_HANDLE;
  if (occlusion_query_readback_memory_ != VK_NULL_HANDLE && vulkan_device) {
    vulkan_device->functions().vkFreeMemory(
        vulkan_device->device(), occlusion_query_readback_memory_, nullptr);
  }
  occlusion_query_readback_memory_ = VK_NULL_HANDLE;
  if (occlusion_query_pool_ != VK_NULL_HANDLE && vulkan_device) {
    vulkan_device->functions().vkDestroyQueryPool(
        vulkan_device->device(), occlusion_query_pool_, nullptr);
  }
  occlusion_query_pool_ = VK_NULL_HANDLE;
}

void VulkanCommandProcessor::DisableHostOcclusionQueries() {
  // End any active query first to avoid Vulkan validation errors
  if (active_occlusion_query_.valid &&
      occlusion_query_pool_ != VK_NULL_HANDLE) {
    if (BeginSubmission(true)) {
      DeferredCommandBuffer& command_buffer = deferred_command_buffer();
      command_buffer.CmdVkEndQuery(occlusion_query_pool_,
                                   active_occlusion_query_.host_index);
      // Don't copy results - we're abandoning the result
      EndSubmission(false);
    }
  }
  occlusion_query_resources_available_ = false;
  active_occlusion_query_ = {};
  if (pipeline_cache_) {
    pipeline_cache_->SetGuestOcclusionQueryActive(false);
  }
  pending_occlusion_queries_.clear();
  occlusion_query_cursor_ = 0;
}

bool VulkanCommandProcessor::AcquireOcclusionQueryIndex(
    uint32_t& host_index_out) {
  if (occlusion_query_cursor_ >= kMaxOcclusionQueries) {
    // Reset cursor - all queries complete synchronously now
    occlusion_query_cursor_ = 0;
  }
  host_index_out = occlusion_query_cursor_++;
  return true;
}

bool VulkanCommandProcessor::BeginGuestOcclusionQuery(
    uint32_t sample_count_address) {
  if (!cvars::occlusion_query_enable || !occlusion_query_resources_available_ ||
      occlusion_query_pool_ == VK_NULL_HANDLE ||
      occlusion_query_readback_mapping_ == nullptr) {
    return false;
  }
  if (active_occlusion_query_.valid) {
    XELOGW(
        "VulkanCommandProcessor: Occlusion query begin issued while another "
        "query is active, disabling hardware queries");
    DisableHostOcclusionQueries();
    return false;
  }
  uint32_t host_index = 0;
  if (!AcquireOcclusionQueryIndex(host_index)) {
    return false;
  }
  if (!BeginSubmission(true)) {
    return false;
  }
  DeferredCommandBuffer& command_buffer = deferred_command_buffer();
  command_buffer.CmdVkResetQueryPool(occlusion_query_pool_, host_index, 1);
  command_buffer.CmdVkBeginQuery(occlusion_query_pool_, host_index, 0);
  active_occlusion_query_.sample_count_address = sample_count_address;
  active_occlusion_query_.host_index = host_index;
  active_occlusion_query_.valid = true;
  if (pipeline_cache_) {
    pipeline_cache_->SetGuestOcclusionQueryActive(true);
  }
  return true;
}

bool VulkanCommandProcessor::EndGuestOcclusionQuery(
    uint32_t sample_count_address) {
  if (!cvars::occlusion_query_enable || !occlusion_query_resources_available_ ||
      !active_occlusion_query_.valid ||
      occlusion_query_pool_ == VK_NULL_HANDLE ||
      occlusion_query_readback_mapping_ == nullptr) {
    return false;
  }

  const uint32_t host_index = active_occlusion_query_.host_index;

  // Mark as invalid BEFORE ending to prevent restart in BeginSubmission
  active_occlusion_query_.valid = false;
  if (pipeline_cache_) {
    pipeline_cache_->SetGuestOcclusionQueryActive(false);
  }

  if (!BeginSubmission(true)) {
    return false;
  }

  DeferredCommandBuffer& command_buffer = deferred_command_buffer();
  command_buffer.CmdVkEndQuery(occlusion_query_pool_, host_index);
  InsertDebugMarker("Occlusion Query Readback: index %u", host_index);
  command_buffer.CmdVkCopyQueryPoolResults(
      occlusion_query_pool_, host_index, 1, occlusion_query_readback_buffer_,
      sizeof(uint64_t) * host_index, sizeof(uint64_t),
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);

  // Force submission and wait for GPU to complete the query synchronously
  if (!EndSubmission(false)) {
    return false;
  }

  // Wait for the GPU to complete this query
  if (!AwaitAllQueueOperationsCompletion()) {
    return false;
  }

  // Read the result immediately from persistently mapped memory
  const uint64_t* results =
      reinterpret_cast<const uint64_t*>(occlusion_query_readback_mapping_);
  uint64_t samples = results[host_index];

  samples = NormalizeOcclusionSamples(samples);
  WriteGuestOcclusionResult(sample_count_address, samples);

  return true;
}

uint64_t VulkanCommandProcessor::NormalizeOcclusionSamples(
    uint64_t samples) const {
  if (samples == 0 || !texture_cache_) {
    return samples;
  }
  uint64_t scale_x = texture_cache_->draw_resolution_scale_x();
  uint64_t scale_y = texture_cache_->draw_resolution_scale_y();
  uint64_t scale = scale_x * scale_y;
  if (scale <= 1) {
    return samples;
  }
  return (samples + (scale >> 1)) / scale;
}

void VulkanCommandProcessor::WriteGuestOcclusionResult(
    uint32_t sample_count_address, uint64_t samples) {
  auto* sample_counts =
      memory_->TranslatePhysical<xenos::xe_gpu_depth_sample_counts*>(
          sample_count_address);
  if (!sample_counts) {
    return;
  }
  uint32_t clamped =
      samples > uint64_t(UINT32_MAX) ? UINT32_MAX : uint32_t(samples);
  sample_counts->Total_A = clamped;
  sample_counts->Total_B = 0;
  sample_counts->ZPass_A = clamped;
  sample_counts->ZPass_B = 0;
  sample_counts->ZFail_A = 0;
  sample_counts->ZFail_B = 0;
  sample_counts->StencilFail_A = 0;
  sample_counts->StencilFail_B = 0;
}

void VulkanCommandProcessor::ProcessReadyOcclusionQueries(
    uint64_t completed_submission_hint) {
  if (!occlusion_query_resources_available_ ||
      pending_occlusion_queries_.empty() ||
      occlusion_query_readback_mapping_ == nullptr) {
    return;
  }
  uint64_t completed_submission = completed_submission_hint;
  if (completed_submission == UINT64_MAX) {
    completed_submission = GetCompletedSubmission();
  }
  if (pending_occlusion_queries_.front().submission > completed_submission) {
    return;
  }
  const uint64_t* results =
      reinterpret_cast<const uint64_t*>(occlusion_query_readback_mapping_);
  while (!pending_occlusion_queries_.empty() &&
         pending_occlusion_queries_.front().submission <=
             completed_submission) {
    PendingOcclusionQuery query = pending_occlusion_queries_.front();
    pending_occlusion_queries_.pop_front();
    uint64_t samples = results[query.host_index];
    samples = NormalizeOcclusionSamples(samples);
    WriteGuestOcclusionResult(query.sample_count_address, samples);
  }
}

bool VulkanCommandProcessor::ReadbackEdramForDump(
    std::vector<uint8_t>& out) {
  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
          vulkan_device, xenos::kEdramSizeBytes,
          VK_BUFFER_USAGE_TRANSFER_DST_BIT,
          ui::vulkan::util::MemoryPurpose::kReadback, buffer, memory)) {
    return false;
  }
  bool result = false;
  if (BeginSubmission(true) &&
      render_target_cache_->SaveStateSubmitEdramDownload(buffer) &&
      AwaitAllQueueOperationsCompletion()) {
    void* mapping = nullptr;
    if (dfn.vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &mapping) ==
        VK_SUCCESS) {
      const uint8_t* bytes = static_cast<const uint8_t*>(mapping);
      out.assign(bytes, bytes + xenos::kEdramSizeBytes);
      dfn.vkUnmapMemory(device, memory);
      result = true;
    }
  }
  AwaitAllQueueOperationsCompletion();
  dfn.vkDestroyBuffer(device, buffer, nullptr);
  dfn.vkFreeMemory(device, memory, nullptr);
  return result;
}

void VulkanCommandProcessor::DumpTextureAfterDraw(
    uint32_t draw, const std::filesystem::path& dir) {
  if (cvars::trace_dump_texture_slot >= 0 && texture_cache_) {
    const uint32_t slot = uint32_t(cvars::trace_dump_texture_slot);
    VkImage image;
    uint32_t width, height, vk_format;
    VkPipelineStageFlags stage_mask;
    VkAccessFlags access_mask;
    VkImageLayout layout;
    if (texture_cache_->DebugGetBindingImage(slot, false, image, width, height,
                                             vk_format, stage_mask,
                                             access_mask, layout)) {
      DumpImageForTrace(
          image, width, height, stage_mask, access_mask, layout,
          dir / fmt::format("texture_draw_{:05}_slot{}_{}x{}_vkfmt{}.bin",
                            draw, slot, width, height, vk_format));
    }
  }
  if (cvars::trace_dump_color0_host && render_target_cache_) {
    VkImage image;
    uint32_t width, height, vk_format;
    VkPipelineStageFlags stage_mask;
    VkAccessFlags access_mask;
    VkImageLayout layout;
    if (render_target_cache_->DebugGetColor0Image(image, width, height,
                                                  vk_format, stage_mask,
                                                  access_mask, layout)) {
      DumpImageForTrace(
          image, width, height, stage_mask, access_mask, layout,
          dir / fmt::format("rt0_draw_{:05}_{}x{}_vkfmt{}.bin", draw, width,
                            height, vk_format));
    }
  }
}

void VulkanCommandProcessor::DumpImageForTrace(
    VkImage image, uint32_t width, uint32_t height,
    VkPipelineStageFlags stage_mask, VkAccessFlags access_mask,
    VkImageLayout layout, const std::filesystem::path& path) {
  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  // Upper bound: 16 bytes per texel.
  const VkDeviceSize buffer_size = VkDeviceSize(width) * height * 16;
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
          vulkan_device, buffer_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
          ui::vulkan::util::MemoryPurpose::kReadback, buffer, memory)) {
    return;
  }
  if (BeginSubmission(true)) {
    const VkImageSubresourceRange range =
        ui::vulkan::util::InitializeSubresourceRange(VK_IMAGE_ASPECT_COLOR_BIT);
    PushImageMemoryBarrier(image, range, stage_mask,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, access_mask,
                           VK_ACCESS_TRANSFER_READ_BIT, layout,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    SubmitBarriers(true);
    VkBufferImageCopy region = {};
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.layerCount = 1;
    region.imageExtent = {width, height, 1};
    deferred_command_buffer_.CmdVkCopyImageToBuffer(
        image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &region);
    PushImageMemoryBarrier(image, range, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           stage_mask, VK_ACCESS_TRANSFER_READ_BIT, access_mask,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, layout);
    PushBufferMemoryBarrier(buffer, 0, VK_WHOLE_SIZE,
                            VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_HOST_BIT,
                            VK_ACCESS_TRANSFER_WRITE_BIT,
                            VK_ACCESS_HOST_READ_BIT);
    SubmitBarriers(true);
    if (EndSubmission(false) && AwaitAllQueueOperationsCompletion()) {
      void* mapping = nullptr;
      if (dfn.vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &mapping) ==
          VK_SUCCESS) {
        FILE* file = xe::filesystem::OpenFile(path, "wb");
        if (file) {
          std::fwrite(mapping, 1, size_t(buffer_size), file);
          std::fclose(file);
        }
        dfn.vkUnmapMemory(device, memory);
      }
    }
  }
  AwaitAllQueueOperationsCompletion();
  dfn.vkDestroyBuffer(device, buffer, nullptr);
  dfn.vkFreeMemory(device, memory, nullptr);
}

void VulkanCommandProcessor::InitializeTrace() {
  CommandProcessor::InitializeTrace();

  if (!BeginSubmission(true)) {
    return;
  }
  // Snapshot the EDRAM (host render targets dumped into the EDRAM buffer) so a
  // replay starts from the same render target contents as the recording
  // instead of whatever the replaying device's memory held.
  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  VkBuffer edram_download_buffer = VK_NULL_HANDLE;
  VkDeviceMemory edram_download_memory = VK_NULL_HANDLE;
  bool edram_submitted = false;
  if (ui::vulkan::util::CreateDedicatedAllocationBuffer(
          vulkan_device, xenos::kEdramSizeBytes,
          VK_BUFFER_USAGE_TRANSFER_DST_BIT,
          ui::vulkan::util::MemoryPurpose::kReadback, edram_download_buffer,
          edram_download_memory)) {
    edram_submitted = render_target_cache_->SaveStateSubmitEdramDownload(
        edram_download_buffer);
  } else {
    XELOGE("Trace: failed to allocate the EDRAM snapshot readback buffer");
  }
  bool shared_memory_submitted =
      shared_memory_->InitializeTraceSubmitDownloads();
  if (edram_submitted || shared_memory_submitted) {
    AwaitAllQueueOperationsCompletion();
  }
  if (edram_submitted) {
    void* mapping = nullptr;
    if (dfn.vkMapMemory(device, edram_download_memory, 0, VK_WHOLE_SIZE, 0,
                        &mapping) == VK_SUCCESS) {
      trace_writer_.WriteEdramSnapshot(mapping);
      dfn.vkUnmapMemory(device, edram_download_memory);
    }
  }
  if (edram_download_buffer != VK_NULL_HANDLE) {
    // The queue is idle here, or nothing referencing the buffer was submitted.
    dfn.vkDestroyBuffer(device, edram_download_buffer, nullptr);
    dfn.vkFreeMemory(device, edram_download_memory, nullptr);
  }
  if (shared_memory_submitted) {
    shared_memory_->InitializeTraceCompleteDownloads();
  }
}

void VulkanCommandProcessor::CheckSubmissionCompletionAndDeviceLoss(
    uint64_t await_submission) {
  // Only report once, no need to retry a wait that won't succeed anyway.
  if (device_lost_) {
    return;
  }

  if (await_submission >= GetCurrentSubmission()) {
    if (submission_open_) {
      EndSubmission(false);
    }
    // A submission won't be ended if it hasn't been started, or if ending
    // has failed - clamp the index.
    await_submission = GetCurrentSubmission() - 1;
  }

  completion_timeline_.AwaitSubmissionAndUpdateCompleted(await_submission);

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();

  if (vulkan_device->IsLost()) {
    device_lost_ = true;
    graphics_system_->OnHostGpuLossFromAnyThread(true);
    return;
  }

  const uint64_t completed_submission = GetCompletedSubmission();

  // Reclaim semaphores.
  while (!submissions_in_flight_semaphores_.empty()) {
    const auto& semaphore_submission =
        submissions_in_flight_semaphores_.front();
    if (semaphore_submission.first > completed_submission) {
      break;
    }
    semaphores_free_.push_back(semaphore_submission.second);
    submissions_in_flight_semaphores_.pop_front();
  }

  // Reclaim command pools.
  while (!command_buffers_submitted_.empty()) {
    const auto& command_buffer_pair = command_buffers_submitted_.front();
    if (command_buffer_pair.first > completed_submission) {
      break;
    }
    command_buffers_writable_.push_back(command_buffer_pair.second);
    command_buffers_submitted_.pop_front();
  }

  shared_memory_->CompletedSubmissionUpdated();

  primitive_processor_->CompletedSubmissionUpdated();

  render_target_cache_->CompletedSubmissionUpdated();

  texture_cache_->CompletedSubmissionUpdated(completed_submission);

  pipeline_cache_->CompletedSubmissionUpdated();

  // Reclaim descriptor pools that the GPU has finished using.
  if (resolve_downscale_descriptor_pool_chain_) {
    resolve_downscale_descriptor_pool_chain_->Reclaim(completed_submission);
  }

  ProcessReadyOcclusionQueries(completed_submission);

  // Destroy objects scheduled for destruction.
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  while (!destroy_framebuffers_.empty()) {
    const auto& destroy_pair = destroy_framebuffers_.front();
    if (destroy_pair.first > completed_submission) {
      break;
    }
    dfn.vkDestroyFramebuffer(device, destroy_pair.second, nullptr);
    destroy_framebuffers_.pop_front();
  }
  while (!destroy_buffers_.empty()) {
    const auto& destroy_pair = destroy_buffers_.front();
    if (destroy_pair.first > completed_submission) {
      break;
    }
    dfn.vkDestroyBuffer(device, destroy_pair.second, nullptr);
    destroy_buffers_.pop_front();
  }
  while (!destroy_image_views_.empty()) {
    const auto& destroy_pair = destroy_image_views_.front();
    if (destroy_pair.first > completed_submission) {
      break;
    }
    dfn.vkDestroyImageView(device, destroy_pair.second, nullptr);
    destroy_image_views_.pop_front();
  }
  while (!destroy_images_.empty()) {
    const auto& destroy_pair = destroy_images_.front();
    if (destroy_pair.first > completed_submission) {
      break;
    }
    dfn.vkDestroyImage(device, destroy_pair.second, nullptr);
    destroy_images_.pop_front();
  }
  while (!destroy_memory_.empty()) {
    const auto& destroy_pair = destroy_memory_.front();
    if (destroy_pair.first > completed_submission) {
      break;
    }
    dfn.vkFreeMemory(device, destroy_pair.second, nullptr);
    destroy_memory_.pop_front();
  }
}

bool VulkanCommandProcessor::BeginSubmission(bool is_guest_command) {
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES

  if (device_lost_) {
    return false;
  }

  bool is_opening_frame = is_guest_command && !frame_open_;
  if (submission_open_ && !is_opening_frame) {
    return true;
  }

  // Check the fence - needed for all kinds of submissions (to reclaim transient
  // resources early) and specifically for frames (not to queue too many), and
  // await the availability of the current frame. Also check whether the device
  // is still available, and whether the await was successful.
  uint64_t await_submission =
      is_opening_frame
          ? closed_frame_submissions_[frame_current_ % kMaxFramesInFlight]
          : 0;
  CheckSubmissionCompletionAndDeviceLoss(await_submission);
  const uint64_t completed_submission = GetCompletedSubmission();
  if (device_lost_ || completed_submission < await_submission) {
    return false;
  }

  if (is_opening_frame) {
    // Update the completed frame index, also obtaining the actual completed
    // frame number (since the CPU may be actually less than 3 frames behind)
    // before reclaiming resources tracked with the frame number.
    frame_completed_ = std::max(frame_current_, uint64_t(kMaxFramesInFlight)) -
                       kMaxFramesInFlight;
    for (uint64_t frame = frame_completed_ + 1; frame < frame_current_;
         ++frame) {
      if (closed_frame_submissions_[frame % kMaxFramesInFlight] >
          completed_submission) {
        break;
      }
      frame_completed_ = frame;
    }
  }

  if (!submission_open_) {
    submission_open_ = true;

    // Start a new deferred command buffer - will submit it to the real one in
    // the end of the submission (when async pipeline object creation requests
    // are fulfilled).
    deferred_command_buffer_.Reset();

    // Reset cached state of the command buffer.
    dynamic_viewport_update_needed_ = true;
    dynamic_scissor_update_needed_ = true;
    dynamic_depth_bias_update_needed_ = true;
    dynamic_blend_constants_update_needed_ = true;
    dynamic_stencil_compare_mask_front_update_needed_ = true;
    dynamic_stencil_compare_mask_back_update_needed_ = true;
    dynamic_stencil_write_mask_front_update_needed_ = true;
    dynamic_stencil_write_mask_back_update_needed_ = true;
    dynamic_stencil_reference_front_update_needed_ = true;
    dynamic_stencil_reference_back_update_needed_ = true;
    dynamic_fragment_shading_rate_update_needed_ = true;
    current_render_pass_ = VK_NULL_HANDLE;
    current_framebuffer_ = nullptr;
    in_render_pass_ = false;
    current_guest_graphics_pipeline_ = VK_NULL_HANDLE;
    current_external_graphics_pipeline_ = VK_NULL_HANDLE;
    current_guest_compute_pipeline_ = VK_NULL_HANDLE;
    current_external_compute_pipeline_ = VK_NULL_HANDLE;
    current_guest_graphics_pipeline_layout_ = nullptr;
    current_guest_compute_pipeline_layout_ = nullptr;
    current_graphics_descriptor_sets_bound_up_to_date_ = 0;
    current_compute_descriptor_sets_bound_up_to_date_ = 0;

    primitive_processor_->BeginSubmission();

    texture_cache_->BeginSubmission(GetCurrentSubmission());
  }

  if (is_opening_frame) {
    frame_open_ = true;

    // Reset bindings that depend on transient data.
    std::memset(current_float_constant_map_vertex_, 0,
                sizeof(current_float_constant_map_vertex_));
    std::memset(current_float_constant_map_pixel_, 0,
                sizeof(current_float_constant_map_pixel_));
    std::memset(current_graphics_descriptor_sets_, 0,
                sizeof(current_graphics_descriptor_sets_));
    current_constant_buffers_up_to_date_ = 0;
    current_graphics_descriptor_sets_
        [SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram] =
            shared_memory_and_edram_descriptor_set_;
    current_graphics_descriptor_set_values_up_to_date_ =
        UINT32_C(1)
        << SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram;

    // Reclaim pool pages - no need to do this every small submission since some
    // may be reused.
    // FIXME(Triang3l): This will result in a memory leak if the guest is not
    // presenting.
    uniform_buffer_pool_->Reclaim(frame_completed_);
    while (!single_transient_descriptors_used_.empty()) {
      const UsedSingleTransientDescriptor& used_transient_descriptor =
          single_transient_descriptors_used_.front();
      if (used_transient_descriptor.frame > frame_completed_) {
        break;
      }
      single_transient_descriptors_free_[size_t(
                                             used_transient_descriptor.layout)]
          .push_back(used_transient_descriptor.set);
      single_transient_descriptors_used_.pop_front();
    }
    while (!constants_transient_descriptors_used_.empty()) {
      const std::pair<uint64_t, VkDescriptorSet>& used_transient_descriptor =
          constants_transient_descriptors_used_.front();
      if (used_transient_descriptor.first > frame_completed_) {
        break;
      }
      constants_transient_descriptors_free_.push_back(
          used_transient_descriptor.second);
      constants_transient_descriptors_used_.pop_front();
    }
    while (!texture_transient_descriptor_sets_used_.empty()) {
      const UsedTextureTransientDescriptorSet& used_transient_descriptor_set =
          texture_transient_descriptor_sets_used_.front();
      if (used_transient_descriptor_set.frame > frame_completed_) {
        break;
      }
      auto it = texture_transient_descriptor_sets_free_.find(
          used_transient_descriptor_set.layout);
      if (it == texture_transient_descriptor_sets_free_.end()) {
        it =
            texture_transient_descriptor_sets_free_
                .emplace(
                    std::piecewise_construct,
                    std::forward_as_tuple(used_transient_descriptor_set.layout),
                    std::forward_as_tuple())
                .first;
      }
      it->second.push_back(used_transient_descriptor_set.set);
      texture_transient_descriptor_sets_used_.pop_front();
    }

    primitive_processor_->BeginFrame();

    texture_cache_->BeginFrame();
  }

  return true;
}

bool VulkanCommandProcessor::CanEndSubmissionImmediately() {
  if (!submission_open_ || !pipeline_cache_) {
    return true;
  }
  // Placeholders make the recorded command buffer valid before the real
  // pipeline exists. Waiting here would batch the whole compile storm into
  // one submit and stall presentation.
  if (cvars::async_shader_compilation) {
    return true;
  }
  return !pipeline_cache_->IsCreatingPipelines();
}

bool VulkanCommandProcessor::EndSubmission(bool is_swap) {
  // Queued transfers must stay in this submission even when their guest draw
  // was skipped. Finish them before ending the pass or reclaiming resources.
  if (submission_open_ &&
      !render_target_cache_->FlushPendingDrawPassTransfers()) {
    return false;
  }
  ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  // Make sure everything needed for submitting exist.
  if (submission_open_) {
    if (!sparse_memory_binds_.empty() && semaphores_free_.empty()) {
      VkSemaphoreCreateInfo semaphore_create_info;
      semaphore_create_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
      semaphore_create_info.pNext = nullptr;
      semaphore_create_info.flags = 0;
      VkSemaphore semaphore;
      if (dfn.vkCreateSemaphore(device, &semaphore_create_info, nullptr,
                                &semaphore) != VK_SUCCESS) {
        XELOGE("Failed to create a Vulkan semaphore");
        return false;
      }
      semaphores_free_.push_back(semaphore);
    }
    if (command_buffers_writable_.empty()) {
      CommandBuffer command_buffer;
      VkCommandPoolCreateInfo command_pool_create_info;
      command_pool_create_info.sType =
          VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
      command_pool_create_info.pNext = nullptr;
      command_pool_create_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
      command_pool_create_info.queueFamilyIndex =
          vulkan_device->queue_family_graphics_compute();
      if (dfn.vkCreateCommandPool(device, &command_pool_create_info, nullptr,
                                  &command_buffer.pool) != VK_SUCCESS) {
        XELOGE("Failed to create a Vulkan command pool");
        return false;
      }
      VkCommandBufferAllocateInfo command_buffer_allocate_info;
      command_buffer_allocate_info.sType =
          VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
      command_buffer_allocate_info.pNext = nullptr;
      command_buffer_allocate_info.commandPool = command_buffer.pool;
      command_buffer_allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      command_buffer_allocate_info.commandBufferCount = 1;
      if (dfn.vkAllocateCommandBuffers(device, &command_buffer_allocate_info,
                                       &command_buffer.buffer) != VK_SUCCESS) {
        XELOGE("Failed to allocate a Vulkan command buffer");
        dfn.vkDestroyCommandPool(device, command_buffer.pool, nullptr);
        return false;
      }
      command_buffers_writable_.push_back(command_buffer);
    }
  }

  bool is_closing_frame = is_swap && frame_open_;

  if (is_closing_frame) {
    primitive_processor_->EndFrame();
  }

  if (submission_open_) {
    assert_false(scratch_buffer_used_);

    EndRenderPass();

    render_target_cache_->EndSubmission();

    primitive_processor_->EndSubmission();

    shared_memory_->EndSubmission();

    uniform_buffer_pool_->FlushWrites();

    // Submit sparse binds earlier, before executing the deferred command
    // buffer, to reduce latency.
    if (!sparse_memory_binds_.empty()) {
      sparse_buffer_bind_infos_temp_.clear();
      sparse_buffer_bind_infos_temp_.reserve(sparse_buffer_binds_.size());
      for (const SparseBufferBind& sparse_buffer_bind : sparse_buffer_binds_) {
        VkSparseBufferMemoryBindInfo& sparse_buffer_bind_info =
            sparse_buffer_bind_infos_temp_.emplace_back();
        sparse_buffer_bind_info.buffer = sparse_buffer_bind.buffer;
        sparse_buffer_bind_info.bindCount = sparse_buffer_bind.bind_count;
        sparse_buffer_bind_info.pBinds =
            sparse_memory_binds_.data() + sparse_buffer_bind.bind_offset;
      }
      assert_false(semaphores_free_.empty());
      VkSemaphore bind_sparse_semaphore = semaphores_free_.back();
      VkBindSparseInfo bind_sparse_info;
      bind_sparse_info.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
      bind_sparse_info.pNext = nullptr;
      bind_sparse_info.waitSemaphoreCount = 0;
      bind_sparse_info.pWaitSemaphores = nullptr;
      bind_sparse_info.bufferBindCount =
          uint32_t(sparse_buffer_bind_infos_temp_.size());
      bind_sparse_info.pBufferBinds =
          !sparse_buffer_bind_infos_temp_.empty()
              ? sparse_buffer_bind_infos_temp_.data()
              : nullptr;
      bind_sparse_info.imageOpaqueBindCount = 0;
      bind_sparse_info.pImageOpaqueBinds = nullptr;
      bind_sparse_info.imageBindCount = 0;
      bind_sparse_info.pImageBinds = 0;
      bind_sparse_info.signalSemaphoreCount = 1;
      bind_sparse_info.pSignalSemaphores = &bind_sparse_semaphore;
      VkResult bind_sparse_result;
      {
        ui::vulkan::VulkanDevice::Queue::Acquisition queue_acquisition =
            vulkan_device->AcquireQueue(
                vulkan_device->queue_family_sparse_binding(), 0);
        bind_sparse_result = dfn.vkQueueBindSparse(
            queue_acquisition.queue(), 1, &bind_sparse_info, VK_NULL_HANDLE);
      }
      if (bind_sparse_result != VK_SUCCESS) {
        XELOGE("Failed to submit Vulkan sparse binds");
        return false;
      }
      current_submission_wait_semaphores_.push_back(bind_sparse_semaphore);
      semaphores_free_.pop_back();
      current_submission_wait_stage_masks_.push_back(
          sparse_bind_wait_stage_mask_);
      sparse_bind_wait_stage_mask_ = 0;
      sparse_buffer_binds_.clear();
      sparse_memory_binds_.clear();
    }

    // End any active occlusion query before closing the command buffer
    // Vulkan requires BeginQuery/EndQuery to be within the same command buffer
    // This should never happen in synchronous mode - log a warning
    if (active_occlusion_query_.valid && occlusion_query_resources_available_) {
      XELOGW(
          "VulkanCommandProcessor: EndSubmission called with active occlusion "
          "query - disabling hardware queries");
      DisableHostOcclusionQueries();
    }

    SubmitBarriers(true);

    assert_false(command_buffers_writable_.empty());
    CommandBuffer command_buffer = command_buffers_writable_.back();
    if (dfn.vkResetCommandPool(device, command_buffer.pool, 0) != VK_SUCCESS) {
      XELOGE("Failed to reset a Vulkan command pool");
      return false;
    }
    VkCommandBufferBeginInfo command_buffer_begin_info;
    command_buffer_begin_info.sType =
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    command_buffer_begin_info.pNext = nullptr;
    command_buffer_begin_info.flags =
        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    command_buffer_begin_info.pInheritanceInfo = nullptr;
    if (dfn.vkBeginCommandBuffer(command_buffer.buffer,
                                 &command_buffer_begin_info) != VK_SUCCESS) {
      XELOGE("Failed to begin a Vulkan command buffer");
      return false;
    }
    deferred_command_buffer_.Execute(command_buffer.buffer);
    if (dfn.vkEndCommandBuffer(command_buffer.buffer) != VK_SUCCESS) {
      XELOGE("Failed to end a Vulkan command buffer");
      return false;
    }

    const uint64_t submission_index = GetCurrentSubmission();

    VkSubmitInfo submit_info = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    if (!current_submission_wait_semaphores_.empty()) {
      submit_info.waitSemaphoreCount =
          uint32_t(current_submission_wait_semaphores_.size());
      submit_info.pWaitSemaphores = current_submission_wait_semaphores_.data();
      submit_info.pWaitDstStageMask =
          current_submission_wait_stage_masks_.data();
    }
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &command_buffer.buffer;
    // WO44 revert of t166: serializing vkQueueSubmit against pipeline
    // creation made every frame wait a full Adreno compile (swap_fps
    // 0.7-0.8) without preventing the flyover hang. Async compiles now stay
    // bounded via the capped creation queue and the IssueDraw backlog
    // throttle instead.
    const VkResult submit_result = completion_timeline_.AcquireFenceAndSubmit(
        vulkan_device->queue_family_graphics_compute(), 0, 1, &submit_info);
    if (submit_result != VK_SUCCESS) {
      XELOGE(
          "Failed to submit a Vulkan command buffer - VkResult: {} (0x{:08X}), "
          "submission_index: {}, wait_semaphores: {}, draw_resolution_scale: "
          "{}x{}",
          static_cast<int32_t>(submit_result),
          static_cast<uint32_t>(submit_result), GetCurrentSubmission(),
          submit_info.waitSemaphoreCount,
          render_target_cache_ ? render_target_cache_->draw_resolution_scale_x()
                               : 0,
          render_target_cache_ ? render_target_cache_->draw_resolution_scale_y()
                               : 0);
      if (submit_result == VK_ERROR_DEVICE_LOST) {
        XELOGE(
            "VK_ERROR_DEVICE_LOST - GPU crashed or hung. This may be caused by "
            "an invalid shader, out-of-bounds memory access, or driver bug.");
      }
      if (vulkan_device->IsLost() && !device_lost_) {
        device_lost_ = true;
        graphics_system_->OnHostGpuLossFromAnyThread(true);
      }
      return false;
    }
    current_submission_wait_stage_masks_.clear();
    for (VkSemaphore semaphore : current_submission_wait_semaphores_) {
      submissions_in_flight_semaphores_.emplace_back(submission_index,
                                                     semaphore);
    }
    current_submission_wait_semaphores_.clear();
    command_buffers_submitted_.emplace_back(submission_index, command_buffer);
    command_buffers_writable_.pop_back();

    // AcquireFenceAndSubmit refreshes the completion timeline before queuing
    // this submission. Reclaim pipelines retired by older submissions even
    // when proactive LRU is disabled.
    pipeline_cache_->CompletedSubmissionUpdated();
    pipeline_cache_->EndSubmission();

#if XE_PLATFORM_ANDROID
    const AndroidHaloExperiment& android_halo_experiment =
        GetAndroidHaloExperiment();
    if (android_halo_experiment.kgsl_preserve_pipeline_cache &&
        android_halo_experiment.kgsl_pipeline_proactive_limit) {
      pipeline_cache_->TrimCacheAfterSubmission(
          android_halo_experiment.kgsl_pipeline_proactive_limit,
          submission_index);
    }
#endif

    // Mark descriptor pool chains with submission index for reclaim tracking.
    if (resolve_downscale_descriptor_pool_chain_) {
      resolve_downscale_descriptor_pool_chain_->EndSubmission(submission_index);
    }

    submission_open_ = false;
  }

  if (is_closing_frame) {
    if (cvars::clear_memory_page_state) {
      shared_memory_->SetSystemPageBlocksValidWithGpuDataWritten();
    }

    frame_open_ = false;
    // Submission already closed now, so minus 1.
    closed_frame_submissions_[(frame_current_++) % kMaxFramesInFlight] =
        GetCurrentSubmission() - 1;

    // Evict old readback buffers once per frame
    EvictOldReadbackBuffers(readback_buffers_);
    EvictOldReadbackBuffers(memexport_readback_buffers_);

    if (cache_clear_requested_ && AwaitAllQueueOperationsCompletion()) {
      cache_clear_requested_ = false;

      ClearReadbackBuffers();

      DestroyScratchBuffer();

      assert_true(command_buffers_submitted_.empty());
      for (const CommandBuffer& command_buffer : command_buffers_writable_) {
        dfn.vkDestroyCommandPool(device, command_buffer.pool, nullptr);
      }
      command_buffers_writable_.clear();

      ClearTransientDescriptorPools();

      uniform_buffer_pool_->ClearCache();

      texture_cache_->ClearCache();

      render_target_cache_->ClearCache();

      // Not clearing the pipeline layouts and the descriptor set layouts as
      // they're referenced by pipelines, which are not destroyed.

      primitive_processor_->ClearCache();

      shared_memory_->ClearCache();
    }
  }

  return true;
}

void VulkanCommandProcessor::ClearTransientDescriptorPools() {
  for (auto& cache : texture_descriptor_cache_) {
    cache.Clear();
  }
  texture_transient_descriptor_sets_free_.clear();
  texture_transient_descriptor_sets_used_.clear();
  transient_descriptor_allocator_textures_.Reset();

  constants_transient_descriptors_free_.clear();
  constants_transient_descriptors_used_.clear();
  for (std::vector<VkDescriptorSet>& transient_descriptors_free :
       single_transient_descriptors_free_) {
    transient_descriptors_free.clear();
  }
  single_transient_descriptors_used_.clear();
  transient_descriptor_allocator_storage_buffer_.Reset();
  transient_descriptor_allocator_uniform_buffer_.Reset();

  // Must be dropped whenever uniform_buffer_pool_ pages may be destroyed, as
  // the cache is keyed by their VkBuffer handles.
  constants_dynamic_descriptor_sets_.clear();
  constants_dynamic_descriptor_sets_free_.clear();
  if (constants_dynamic_descriptor_allocator_) {
    constants_dynamic_descriptor_allocator_->Reset();
  }
}

VkDescriptorSet VulkanCommandProcessor::GetConstantsDynamicDescriptorSet() {
  assert_true(constants_dynamic_offsets_);
  ConstantsDynamicDescriptorSetKey key;
  for (uint32_t i = 0; i < SpirvShaderTranslator::kConstantBufferCount; ++i) {
    key.buffers[i] = current_constant_buffer_infos_[i].buffer;
  }
  auto it = constants_dynamic_descriptor_sets_.find(key);
  if (it != constants_dynamic_descriptor_sets_.end()) {
    it->second.last_usage_frame = frame_current_;
    return it->second.set;
  }
  if (constants_dynamic_descriptor_sets_.size() >=
      kConstantsDynamicDescriptorSetSoftLimit) {
    // Recycle sets not referenced by any frame that may still be in flight.
    for (auto recycle_it = constants_dynamic_descriptor_sets_.begin();
         recycle_it != constants_dynamic_descriptor_sets_.end();) {
      if (recycle_it->second.last_usage_frame <= frame_completed_) {
        constants_dynamic_descriptor_sets_free_.push_back(
            recycle_it->second.set);
        recycle_it = constants_dynamic_descriptor_sets_.erase(recycle_it);
      } else {
        ++recycle_it;
      }
    }
  }
  VkDescriptorSet descriptor_set;
  if (!constants_dynamic_descriptor_sets_free_.empty()) {
    descriptor_set = constants_dynamic_descriptor_sets_free_.back();
    constants_dynamic_descriptor_sets_free_.pop_back();
  } else {
    VkDescriptorPoolSize descriptor_count;
    descriptor_count.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    descriptor_count.descriptorCount =
        SpirvShaderTranslator::kConstantBufferCount;
    descriptor_set = constants_dynamic_descriptor_allocator_->Allocate(
        descriptor_set_layout_constants_, &descriptor_count, 1);
    if (descriptor_set == VK_NULL_HANDLE) {
      return VK_NULL_HANDLE;
    }
  }
  // Static offset 0 and a fixed range per binding - the dynamic offset is the
  // upload offset. The float constant buffers have a variable size, so they
  // use the largest possible range, and UpdateBindings places them so that
  // the whole range is within the page buffer. The other ranges never change.
  VkDescriptorBufferInfo
      buffer_infos[SpirvShaderTranslator::kConstantBufferCount];
  VkWriteDescriptorSet
      write_descriptor_sets[SpirvShaderTranslator::kConstantBufferCount];
  for (uint32_t i = 0; i < SpirvShaderTranslator::kConstantBufferCount; ++i) {
    VkDescriptorBufferInfo& buffer_info = buffer_infos[i];
    buffer_info.buffer = key.buffers[i];
    buffer_info.offset = 0;
    buffer_info.range =
        (i == SpirvShaderTranslator::kConstantBufferFloatVertex ||
         i == SpirvShaderTranslator::kConstantBufferFloatPixel)
            ? kConstantsDynamicFloatConstantsRange
            : current_constant_buffer_infos_[i].range;
    VkWriteDescriptorSet& write_descriptor_set = write_descriptor_sets[i];
    write_descriptor_set.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write_descriptor_set.pNext = nullptr;
    write_descriptor_set.dstSet = descriptor_set;
    write_descriptor_set.dstBinding = i;
    write_descriptor_set.dstArrayElement = 0;
    write_descriptor_set.descriptorCount = 1;
    write_descriptor_set.descriptorType =
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    write_descriptor_set.pImageInfo = nullptr;
    write_descriptor_set.pBufferInfo = &buffer_info;
    write_descriptor_set.pTexelBufferView = nullptr;
  }
  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  vulkan_device->functions().vkUpdateDescriptorSets(
      vulkan_device->device(), SpirvShaderTranslator::kConstantBufferCount,
      write_descriptor_sets, 0, nullptr);
  ConstantsDynamicDescriptorSet& cached_set =
      constants_dynamic_descriptor_sets_[key];
  cached_set.set = descriptor_set;
  cached_set.last_usage_frame = frame_current_;
  return descriptor_set;
}

void VulkanCommandProcessor::SplitPendingBarrier() {
  size_t pending_buffer_memory_barrier_count =
      pending_barriers_buffer_memory_barriers_.size();
  size_t pending_image_memory_barrier_count =
      pending_barriers_image_memory_barriers_.size();
  if (!current_pending_barrier_.src_stage_mask &&
      !current_pending_barrier_.dst_stage_mask &&
      current_pending_barrier_.buffer_memory_barriers_offset >=
          pending_buffer_memory_barrier_count &&
      current_pending_barrier_.image_memory_barriers_offset >=
          pending_image_memory_barrier_count) {
    return;
  }
  pending_barriers_.emplace_back(current_pending_barrier_);
  current_pending_barrier_.src_stage_mask = 0;
  current_pending_barrier_.dst_stage_mask = 0;
  current_pending_barrier_.buffer_memory_barriers_offset =
      pending_buffer_memory_barrier_count;
  current_pending_barrier_.image_memory_barriers_offset =
      pending_image_memory_barrier_count;
}

void VulkanCommandProcessor::DestroyScratchBuffer() {
  assert_false(scratch_buffer_used_);

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  scratch_buffer_last_usage_submission_ = 0;
  scratch_buffer_last_access_mask_ = 0;
  scratch_buffer_last_stage_mask_ = 0;
  scratch_buffer_size_ = 0;
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device,
                                         scratch_buffer_);
  ui::vulkan::util::DestroyAndNullHandle(dfn.vkFreeMemory, device,
                                         scratch_buffer_memory_);
}

void VulkanCommandProcessor::UpdateFragmentShadingRate(
    const Shader* vertex_shader, const Shader* pixel_shader,
    reg::RB_DEPTHCONTROL normalized_depth_control) {
  const bool has_hw_fsr =
      GetVulkanDevice()->cmd_set_fragment_shading_rate() != nullptr;
  const bool count_only = !has_hw_fsr && cvars::vulkan_coarse_shading > 0 &&
                          cvars::halo_android_diagnostics;
  if (!has_hw_fsr && !count_only) {
    return;
  }
  if (!pixel_shader && !normalized_depth_control.z_enable &&
      !normalized_depth_control.stencil_enable && !IsOcclusionQueryActive() &&
      (!has_hw_fsr || !dynamic_fragment_shading_rate_update_needed_)) {
    // No fragment output (pure memexport, rasterizer discard) - the rate
    // doesn't matter, keep the current one instead of changing it.
    return;
  }
  const RegisterFile& regs = *register_file_;
  int32_t level = cvars::vulkan_coarse_shading;
  uint32_t rate = 1;
  // Fragment height when it differs from the width (2x1 in levels 10 and 11),
  // otherwise 0 (square, rate x rate).
  uint32_t rate_height = 0;
  auto rb_surface_info = regs.Get<reg::RB_SURFACE_INFO>();
  const bool single_sample =
      rb_surface_info.msaa_samples == xenos::MsaaSamples::k1X;
  if (level == 8 || level == 9) {
    // Halo-tuned: 2x2 for depth-tested scene draws (including blended and
    // alpha-tested), and for draws without the depth test only on multiple
    // render targets (deferred / effect passes) or with heavy pixel shaders,
    // keeping light HUD / UI / text shaders at the full rate. 9 also allows
    // supported MSAA passes and smaller depth-tested targets like 7.
    // Ucode dwords at which a pixel shader without the depth test is shaded
    // coarsely (ALU instructions are 3 dwords).
    constexpr size_t kHeavyPixelShaderUcodeDwords = 64;
    const bool tuned_extended = level == 9;
    const bool tuned_allow_msaa =
        tuned_extended && GetVulkanDevice()->supports_coarse_msaa_2x2() &&
        (rb_surface_info.msaa_samples == xenos::MsaaSamples::k2X ||
         rb_surface_info.msaa_samples == xenos::MsaaSamples::k4X);
    const bool tuned_wide = rb_surface_info.surface_pitch >= 1024;
    const bool tuned_small_scene = tuned_extended &&
                                   normalized_depth_control.z_enable &&
                                   rb_surface_info.surface_pitch >= 256;
    if (pixel_shader && (single_sample || tuned_allow_msaa) &&
        (tuned_wide || tuned_small_scene) && !pixel_shader->writes_depth() &&
        !pixel_shader->memexport_eM_written() &&
        !(vertex_shader && vertex_shader->memexport_eM_written())) {
      if (normalized_depth_control.z_enable) {
        rate = 2;
      } else {
        bool mrt =
            render_target_cache_->GetPath() ==
                RenderTargetCache::Path::kHostRenderTargets &&
            xe::bit_count(uint32_t(render_target_cache_
                                       ->last_update_render_pass_key()
                                       .depth_and_color_used >>
                                   1)) >= 2;
        if (mrt || pixel_shader->ucode_dword_count() >=
                       kHeavyPixelShaderUcodeDwords) {
          rate = 2;
        }
      }
    }
  }
  if (level == 10 || level == 11) {
    // HUD-safe 3D-only: only depth-tested draws (the 3D scene - HUD, UI, text
    // and full-screen post-processing don't use the depth test) on wide
    // single-sample targets are shaded coarsely, everything without the depth
    // test stays at the full rate.
    // 10: 2x2 for depth-tested draws not writing depth (particles,
    // volumetrics, transparency), 2x1 for depth-writing draws to a 7e3 HDR
    // RT0 or with non-trivial pixel shaders.
    // 11: like 10, but 2x2 for depth-writing draws to a 7e3 HDR RT0 with heavy
    // pixel shaders, 2x1 for all other depth-writing draws.
    // 2x1 and 2x2 for 1 sample are required by VK_KHR_fragment_shading_rate.
    constexpr size_t kTrivialPixelShaderUcodeDwords = 24;
    constexpr size_t kHeavyHdrPixelShaderUcodeDwords = 48;
    if (pixel_shader && normalized_depth_control.z_enable && single_sample &&
        rb_surface_info.surface_pitch >= 1024 &&
        !pixel_shader->writes_depth() &&
        !pixel_shader->memexport_eM_written() &&
        !(vertex_shader && vertex_shader->memexport_eM_written())) {
      xenos::ColorRenderTargetFormat rt0_format =
          regs.Get<reg::RB_COLOR_INFO>(
                  reg::RB_COLOR_INFO::rt_register_indices[0])
              .color_format;
      const bool rt0_written = (regs[XE_GPU_REG_RB_COLOR_MASK] & 0xF) != 0;
      const bool rt0_hdr =
          rt0_written &&
          (rt0_format == xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT ||
           rt0_format == xenos::ColorRenderTargetFormat::
                             k_2_10_10_10_FLOAT_AS_16_16_16_16);
      const size_t ps_ucode_dwords = pixel_shader->ucode_dword_count();
      if (!normalized_depth_control.z_write_enable) {
        rate = 2;
      } else if (level == 11 && rt0_hdr &&
                 ps_ucode_dwords >= kHeavyHdrPixelShaderUcodeDwords) {
        rate = 2;
      } else if (level == 11 || rt0_hdr ||
                 (rt0_written &&
                  ps_ucode_dwords > kTrivialPixelShaderUcodeDwords)) {
        rate = 2;
        rate_height = 1;
      }
    }
  }
  if (level == 12) {
    // HUD-safe 2x2 all 3D: 2x2 for all depth-tested 3D scene draws (including
    // blended, alpha-tested, smaller depth-tested targets pitch >= 256, and
    // supported MSAA passes), while keeping all non-depth-tested draws (HUD,
    // UI, text, full-screen post-processing) at full 1x1 resolution.
    const bool allow_msaa_12 =
        GetVulkanDevice()->supports_coarse_msaa_2x2() &&
        (rb_surface_info.msaa_samples == xenos::MsaaSamples::k2X ||
         rb_surface_info.msaa_samples == xenos::MsaaSamples::k4X);
    if (pixel_shader && normalized_depth_control.z_enable &&
        (single_sample || allow_msaa_12) &&
        rb_surface_info.surface_pitch >= 256 &&
        !pixel_shader->writes_depth() &&
        !pixel_shader->memexport_eM_written() &&
        !(vertex_shader && vertex_shader->memexport_eM_written())) {
      rate = 2;
    }
  }
  const bool extended = level == 7;
  const bool allow_msaa =
      extended && GetVulkanDevice()->supports_coarse_msaa_2x2() &&
      (rb_surface_info.msaa_samples == xenos::MsaaSamples::k2X ||
       rb_surface_info.msaa_samples == xenos::MsaaSamples::k4X);
  const bool wide = rb_surface_info.surface_pitch >= 1024;
  // A coarse pixel in a downsampled effect may cover a large region of the
  // final image. Keep small post-processing targets at their original rate.
  const bool small_scene = extended && normalized_depth_control.z_enable &&
                           rb_surface_info.surface_pitch >= 256;
  if (level > 0 && level < 8 && pixel_shader &&
      (single_sample || allow_msaa) && (wide || small_scene) &&
      !pixel_shader->writes_depth() && !pixel_shader->memexport_eM_written() &&
      !(vertex_shader && vertex_shader->memexport_eM_written()) &&
      (level == 4 || level == 6 || extended ||
       normalized_depth_control.z_enable)) {
    auto rb_colorcontrol = regs.Get<reg::RB_COLORCONTROL>();
    bool alpha_dependent_coverage = pixel_shader->kills_pixels() ||
                                    rb_colorcontrol.alpha_test_enable ||
                                    rb_colorcontrol.alpha_to_mask_enable;
    auto rb_blendcontrol = regs.Get<reg::RB_BLENDCONTROL>();
    bool blended = rb_blendcontrol.color_srcblend != xenos::BlendFactor::kOne ||
                   rb_blendcontrol.color_destblend != xenos::BlendFactor::kZero;
    if (level >= 3 || (!alpha_dependent_coverage && (level >= 2 || !blended))) {
      rate = wide && single_sample && level >= 5 &&
                     GetVulkanDevice()->supports_coarse_4x4()
                 ? 4
                 : 2;
    }
  }
  if (!rate_height) {
    rate_height = rate;
  }
  if (rate != 1 || rate_height != 1) {
    ++DeferredCommandBuffer::work_stats().coarse_eligible_draws;
    if (has_hw_fsr) {
      ++DeferredCommandBuffer::work_stats().coarse_draws;
    }
  }
  if (!has_hw_fsr) {
    return;
  }
  if (!dynamic_fragment_shading_rate_update_needed_ &&
      dynamic_fragment_shading_rate_ == rate &&
      dynamic_fragment_shading_rate_height_ == rate_height) {
    return;
  }
  dynamic_fragment_shading_rate_ = rate;
  dynamic_fragment_shading_rate_height_ = rate_height;
  dynamic_fragment_shading_rate_update_needed_ = false;
  deferred_command_buffer_.CmdVkSetFragmentShadingRate(rate, rate_height);
}

void VulkanCommandProcessor::UpdateDynamicState(
    const draw_util::ViewportInfo& viewport_info, bool primitive_polygonal,
    reg::RB_DEPTHCONTROL normalized_depth_control,
    uint32_t draw_resolution_scale_x, uint32_t draw_resolution_scale_y) {
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES

  const RegisterFile& regs = *register_file_;

  // Window parameters.
  // http://ftp.tku.edu.tw/NetBSD/NetBSD-current/xsrc/external/mit/xf86-video-ati/dist/src/r600_reg_auto_r6xx.h
  // See r200UpdateWindow:
  // https://github.com/freedreno/mesa/blob/master/src/mesa/drivers/dri/r200/r200_state.c
  auto pa_sc_window_offset = regs.Get<reg::PA_SC_WINDOW_OFFSET>();

  // Viewport.
  VkViewport viewport;
  if (viewport_info.xy_extent[0] && viewport_info.xy_extent[1]) {
    viewport.x = float(viewport_info.xy_offset[0]);
    viewport.y = float(viewport_info.xy_offset[1]);
    viewport.width = float(viewport_info.xy_extent[0]);
    viewport.height = float(viewport_info.xy_extent[1]);
  } else {
    // Vulkan viewport width must be greater than 0.0f, but the Xenia  viewport
    // may be empty for various reasons - set the viewport to outside the
    // framebuffer.
    viewport.x = -1.0f;
    viewport.y = -1.0f;
    viewport.width = 1.0f;
    viewport.height = 1.0f;
  }
  viewport.minDepth = viewport_info.z_min;
  viewport.maxDepth = viewport_info.z_max;
  SetViewport(viewport);

  // Scissor.
  draw_util::Scissor scissor;
  draw_util::GetScissor(regs, scissor);
  // Scale the scissor to match the render target resolution scale
  scissor.offset[0] *= draw_resolution_scale_x;
  scissor.offset[1] *= draw_resolution_scale_y;
  scissor.extent[0] *= draw_resolution_scale_x;
  scissor.extent[1] *= draw_resolution_scale_y;
  {
    // Diagnostic: shrink guest draws only (transfers use SetScissor directly)
    // to estimate how much fill a sub-native resolution would save. The
    // viewport is left unchanged, so the content is cropped, not scaled.
    double scissor_fraction = cvars::vulkan_debug_scissor_fraction;
    if (scissor_fraction > 0.0 && scissor_fraction < 1.0) {
      for (uint32_t i = 0; i < 2; ++i) {
        uint64_t left = scissor.offset[i];
        uint64_t right = left + scissor.extent[i];
        if (viewport_info.xy_extent[0] && viewport_info.xy_extent[1]) {
          // Both are in host pixels here.
          uint64_t viewport_left = viewport_info.xy_offset[i];
          uint64_t viewport_right = viewport_left + viewport_info.xy_extent[i];
          left = std::max(left, viewport_left);
          right = std::min(right, viewport_right);
        }
        uint32_t extent = 0;
        if (right > left) {
          extent = std::max(
              uint32_t(1),
              uint32_t(std::ceil(double(right - left) * scissor_fraction)));
        }
        scissor.offset[i] = uint32_t(left);
        scissor.extent[i] = extent;
      }
    }
  }
  VkRect2D scissor_rect;
  scissor_rect.offset.x = int32_t(scissor.offset[0]);
  scissor_rect.offset.y = int32_t(scissor.offset[1]);
  scissor_rect.extent.width = scissor.extent[0];
  scissor_rect.extent.height = scissor.extent[1];
  if (cvars::vulkan_debug_framebuffer_max_height &&
      render_target_cache_->GetPath() ==
          RenderTargetCache::Path::kHostRenderTargets) {
    // Diagnostic capped framebuffer: keep the scissor within the render area
    // (the render targets are already updated for this draw).
    const VulkanRenderTargetCache::Framebuffer* scissor_framebuffer =
        render_target_cache_->last_update_framebuffer();
    if (scissor_framebuffer) {
      uint32_t max_x = scissor_framebuffer->host_extent.width;
      uint32_t max_y = scissor_framebuffer->host_extent.height;
      uint32_t x0 = std::min(uint32_t(scissor_rect.offset.x), max_x);
      uint32_t y0 = std::min(uint32_t(scissor_rect.offset.y), max_y);
      uint32_t x1 = uint32_t(std::min(
          uint64_t(scissor_rect.offset.x) + scissor_rect.extent.width,
          uint64_t(max_x)));
      uint32_t y1 = uint32_t(std::min(
          uint64_t(scissor_rect.offset.y) + scissor_rect.extent.height,
          uint64_t(max_y)));
      scissor_rect.offset.x = int32_t(x0);
      scissor_rect.offset.y = int32_t(y0);
      scissor_rect.extent.width = x1 - x0;
      scissor_rect.extent.height = y1 - y0;
    }
  }
  SetScissor(scissor_rect);

  if (render_target_cache_->GetPath() ==
      RenderTargetCache::Path::kHostRenderTargets) {
    // Depth bias.
    float depth_bias_constant_factor, depth_bias_slope_factor;
    draw_util::GetPreferredFacePolygonOffset(regs, primitive_polygonal,
                                             depth_bias_slope_factor,
                                             depth_bias_constant_factor);
    depth_bias_constant_factor *=
        regs.Get<reg::RB_DEPTH_INFO>().depth_format ==
                xenos::DepthRenderTargetFormat::kD24S8
            ? draw_util::kD3D10PolygonOffsetFactorUnorm24
            : draw_util::kD3D10PolygonOffsetFactorFloat24;
    // With non-square resolution scaling, make sure the worst-case impact is
    // reverted (slope only along the scaled axis), thus max. More bias is
    // better than less bias, because less bias means Z fighting with the
    // background is more likely.
    depth_bias_slope_factor *=
        xenos::kPolygonOffsetScaleSubpixelUnit *
        float(std::max(render_target_cache_->draw_resolution_scale_x(),
                       render_target_cache_->draw_resolution_scale_y()));
    // std::memcmp instead of != so in case of NaN, every draw won't be
    // invalidating it.
    dynamic_depth_bias_update_needed_ |=
        std::memcmp(&dynamic_depth_bias_constant_factor_,
                    &depth_bias_constant_factor, sizeof(float)) != 0;
    dynamic_depth_bias_update_needed_ |=
        std::memcmp(&dynamic_depth_bias_slope_factor_, &depth_bias_slope_factor,
                    sizeof(float)) != 0;
    if (dynamic_depth_bias_update_needed_) {
      dynamic_depth_bias_constant_factor_ = depth_bias_constant_factor;
      dynamic_depth_bias_slope_factor_ = depth_bias_slope_factor;
      deferred_command_buffer_.CmdVkSetDepthBias(
          dynamic_depth_bias_constant_factor_, 0.0f,
          dynamic_depth_bias_slope_factor_);
      dynamic_depth_bias_update_needed_ = false;
    }

    // Blend constants.
    float blend_constants[] = {
        regs.Get<float>(XE_GPU_REG_RB_BLEND_RED),
        regs.Get<float>(XE_GPU_REG_RB_BLEND_GREEN),
        regs.Get<float>(XE_GPU_REG_RB_BLEND_BLUE),
        regs.Get<float>(XE_GPU_REG_RB_BLEND_ALPHA),
    };
    dynamic_blend_constants_update_needed_ |=
        std::memcmp(dynamic_blend_constants_, blend_constants,
                    sizeof(float) * 4) != 0;
    if (dynamic_blend_constants_update_needed_) {
      std::memcpy(dynamic_blend_constants_, blend_constants, sizeof(float) * 4);
      deferred_command_buffer_.CmdVkSetBlendConstants(dynamic_blend_constants_);
      dynamic_blend_constants_update_needed_ = false;
    }

    // Stencil masks and references.
    // Due to pretty complex conditions involving registers not directly related
    // to stencil (primitive type, culling), changing the values only when
    // stencil is actually needed. However, due to the way dynamic state needs
    // to be set in Vulkan, which doesn't take into account whether the state
    // actually has effect on drawing, and because the masks and the references
    // are always dynamic in Xenia guest pipelines, they must be set in the
    // command buffer before any draw.
    if (normalized_depth_control.stencil_enable) {
      Register stencil_ref_mask_front_reg, stencil_ref_mask_back_reg;
      if (primitive_polygonal && normalized_depth_control.backface_enable) {
        if (GetVulkanDevice()->properties().separateStencilMaskRef) {
          stencil_ref_mask_front_reg = XE_GPU_REG_RB_STENCILREFMASK;
          stencil_ref_mask_back_reg = XE_GPU_REG_RB_STENCILREFMASK_BF;
        } else {
          // Choose the back face values only if drawing only back faces.
          stencil_ref_mask_front_reg =
              regs.Get<reg::PA_SU_SC_MODE_CNTL>().cull_front
                  ? XE_GPU_REG_RB_STENCILREFMASK_BF
                  : XE_GPU_REG_RB_STENCILREFMASK;
          stencil_ref_mask_back_reg = stencil_ref_mask_front_reg;
        }
      } else {
        stencil_ref_mask_front_reg = XE_GPU_REG_RB_STENCILREFMASK;
        stencil_ref_mask_back_reg = XE_GPU_REG_RB_STENCILREFMASK;
      }
      auto stencil_ref_mask_front =
          regs.Get<reg::RB_STENCILREFMASK>(stencil_ref_mask_front_reg);
      auto stencil_ref_mask_back =
          regs.Get<reg::RB_STENCILREFMASK>(stencil_ref_mask_back_reg);
      // Compare mask.
      dynamic_stencil_compare_mask_front_update_needed_ |=
          dynamic_stencil_compare_mask_front_ !=
          stencil_ref_mask_front.stencilmask;
      dynamic_stencil_compare_mask_front_ = stencil_ref_mask_front.stencilmask;
      dynamic_stencil_compare_mask_back_update_needed_ |=
          dynamic_stencil_compare_mask_back_ !=
          stencil_ref_mask_back.stencilmask;
      dynamic_stencil_compare_mask_back_ = stencil_ref_mask_back.stencilmask;
      // Write mask.
      dynamic_stencil_write_mask_front_update_needed_ |=
          dynamic_stencil_write_mask_front_ !=
          stencil_ref_mask_front.stencilwritemask;
      dynamic_stencil_write_mask_front_ =
          stencil_ref_mask_front.stencilwritemask;
      dynamic_stencil_write_mask_back_update_needed_ |=
          dynamic_stencil_write_mask_back_ !=
          stencil_ref_mask_back.stencilwritemask;
      dynamic_stencil_write_mask_back_ = stencil_ref_mask_back.stencilwritemask;
      // Reference.
      dynamic_stencil_reference_front_update_needed_ |=
          dynamic_stencil_reference_front_ != stencil_ref_mask_front.stencilref;
      dynamic_stencil_reference_front_ = stencil_ref_mask_front.stencilref;
      dynamic_stencil_reference_back_update_needed_ |=
          dynamic_stencil_reference_back_ != stencil_ref_mask_back.stencilref;
      dynamic_stencil_reference_back_ = stencil_ref_mask_back.stencilref;
    }
    // Using VK_STENCIL_FACE_FRONT_AND_BACK for higher safety when running on
    // the Vulkan portability subset without separateStencilMaskRef.
    if (dynamic_stencil_compare_mask_front_update_needed_ ||
        dynamic_stencil_compare_mask_back_update_needed_) {
      if (dynamic_stencil_compare_mask_front_ ==
          dynamic_stencil_compare_mask_back_) {
        deferred_command_buffer_.CmdVkSetStencilCompareMask(
            VK_STENCIL_FACE_FRONT_AND_BACK,
            dynamic_stencil_compare_mask_front_);
      } else {
        if (dynamic_stencil_compare_mask_front_update_needed_) {
          deferred_command_buffer_.CmdVkSetStencilCompareMask(
              VK_STENCIL_FACE_FRONT_BIT, dynamic_stencil_compare_mask_front_);
        }
        if (dynamic_stencil_compare_mask_back_update_needed_) {
          deferred_command_buffer_.CmdVkSetStencilCompareMask(
              VK_STENCIL_FACE_BACK_BIT, dynamic_stencil_compare_mask_back_);
        }
      }
      dynamic_stencil_compare_mask_front_update_needed_ = false;
      dynamic_stencil_compare_mask_back_update_needed_ = false;
    }
    if (dynamic_stencil_write_mask_front_update_needed_ ||
        dynamic_stencil_write_mask_back_update_needed_) {
      if (dynamic_stencil_write_mask_front_ ==
          dynamic_stencil_write_mask_back_) {
        deferred_command_buffer_.CmdVkSetStencilWriteMask(
            VK_STENCIL_FACE_FRONT_AND_BACK, dynamic_stencil_write_mask_front_);
      } else {
        if (dynamic_stencil_write_mask_front_update_needed_) {
          deferred_command_buffer_.CmdVkSetStencilWriteMask(
              VK_STENCIL_FACE_FRONT_BIT, dynamic_stencil_write_mask_front_);
        }
        if (dynamic_stencil_write_mask_back_update_needed_) {
          deferred_command_buffer_.CmdVkSetStencilWriteMask(
              VK_STENCIL_FACE_BACK_BIT, dynamic_stencil_write_mask_back_);
        }
      }
      dynamic_stencil_write_mask_front_update_needed_ = false;
      dynamic_stencil_write_mask_back_update_needed_ = false;
    }
    if (dynamic_stencil_reference_front_update_needed_ ||
        dynamic_stencil_reference_back_update_needed_) {
      if (dynamic_stencil_reference_front_ == dynamic_stencil_reference_back_) {
        deferred_command_buffer_.CmdVkSetStencilReference(
            VK_STENCIL_FACE_FRONT_AND_BACK, dynamic_stencil_reference_front_);
      } else {
        if (dynamic_stencil_reference_front_update_needed_) {
          deferred_command_buffer_.CmdVkSetStencilReference(
              VK_STENCIL_FACE_FRONT_BIT, dynamic_stencil_reference_front_);
        }
        if (dynamic_stencil_reference_back_update_needed_) {
          deferred_command_buffer_.CmdVkSetStencilReference(
              VK_STENCIL_FACE_BACK_BIT, dynamic_stencil_reference_back_);
        }
      }
      dynamic_stencil_reference_front_update_needed_ = false;
      dynamic_stencil_reference_back_update_needed_ = false;
    }
  }

  // TODO(Triang3l): VK_EXT_extended_dynamic_state and
  // VK_EXT_extended_dynamic_state2.
}

void VulkanCommandProcessor::UpdateSystemConstantValues(
    bool primitive_polygonal,
    const PrimitiveProcessor::ProcessingResult& primitive_processing_result,
    bool shader_32bit_index_dma, const draw_util::ViewportInfo& viewport_info,
    uint32_t used_texture_mask, reg::RB_DEPTHCONTROL normalized_depth_control,
    uint32_t normalized_color_mask) {
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES

  const RegisterFile& regs = *register_file_;
  auto pa_cl_vte_cntl = regs.Get<reg::PA_CL_VTE_CNTL>();
  auto pa_su_sc_mode_cntl = regs.Get<reg::PA_SU_SC_MODE_CNTL>();
  auto rb_alpha_ref = regs.Get<float>(XE_GPU_REG_RB_ALPHA_REF);
  auto rb_colorcontrol = regs.Get<reg::RB_COLORCONTROL>();
  auto rb_depth_info = regs.Get<reg::RB_DEPTH_INFO>();
  auto rb_stencilrefmask = regs.Get<reg::RB_STENCILREFMASK>();
  auto rb_stencilrefmask_bf =
      regs.Get<reg::RB_STENCILREFMASK>(XE_GPU_REG_RB_STENCILREFMASK_BF);
  auto rb_surface_info = regs.Get<reg::RB_SURFACE_INFO>();
  auto vgt_draw_initiator = regs.Get<reg::VGT_DRAW_INITIATOR>();
  auto vgt_indx_offset = regs.Get<int32_t>(XE_GPU_REG_VGT_INDX_OFFSET);

  bool edram_fragment_shader_interlock =
      render_target_cache_->GetPath() ==
      RenderTargetCache::Path::kPixelShaderInterlock;
  uint32_t draw_resolution_scale_x = texture_cache_->draw_resolution_scale_x();
  uint32_t draw_resolution_scale_y = texture_cache_->draw_resolution_scale_y();

  // Get the color info register values for each render target. Also, for FSI,
  // exclude components that don't exist in the format from the write mask.
  // Don't exclude fully overlapping render targets, however - two render
  // targets with the same base address are used in the lighting pass of
  // 4D5307E6, for example, with the needed one picked with dynamic control
  // flow.
  reg::RB_COLOR_INFO color_infos[xenos::kMaxColorRenderTargets];
  float rt_clamp[4][4];
  // Two UINT32_MAX if no components actually existing in the RT are written.
  uint32_t rt_keep_masks[4][2];
  for (uint32_t i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
    auto color_info = regs.Get<reg::RB_COLOR_INFO>(
        reg::RB_COLOR_INFO::rt_register_indices[i]);
    color_infos[i] = color_info;
    if (edram_fragment_shader_interlock) {
      RenderTargetCache::GetPSIColorFormatInfo(
          color_info.color_format, (normalized_color_mask >> (i * 4)) & 0b1111,
          rt_clamp[i][0], rt_clamp[i][1], rt_clamp[i][2], rt_clamp[i][3],
          rt_keep_masks[i][0], rt_keep_masks[i][1]);
    }
  }

  // Disable depth and stencil if it aliases a color render target (for
  // instance, during the XBLA logo in 58410954, though depth writing is already
  // disabled there).
  bool depth_stencil_enabled = normalized_depth_control.stencil_enable ||
                               normalized_depth_control.z_enable;
  if (edram_fragment_shader_interlock && depth_stencil_enabled) {
    for (uint32_t i = 0; i < 4; ++i) {
      if (rb_depth_info.depth_base == color_infos[i].color_base &&
          (rt_keep_masks[i][0] != UINT32_MAX ||
           rt_keep_masks[i][1] != UINT32_MAX)) {
        depth_stencil_enabled = false;
        break;
      }
    }
  }

  bool dirty = false;

  // Flags.
  uint32_t flags = 0;
  // Vertex index shader loading.
  if (shader_32bit_index_dma) {
    flags |= SpirvShaderTranslator::kSysFlag_VertexIndexLoad;
  }
  const bool is_compute_memexport =
      primitive_processing_result.host_vertex_shader_type ==
      Shader::HostVertexShaderType::kMemExportCompute;
  if (primitive_processing_result.index_buffer_type ==
          PrimitiveProcessor::ProcessedIndexBufferType::kHostBuiltinForDMA ||
      (is_compute_memexport &&
       primitive_processing_result.index_buffer_type ==
           PrimitiveProcessor::ProcessedIndexBufferType::kGuestDMA)) {
    flags |= SpirvShaderTranslator::kSysFlag_ComputeOrPrimitiveVertexIndexLoad;
    if (vgt_draw_initiator.index_size == xenos::IndexFormat::kInt32) {
      flags |= SpirvShaderTranslator::
          kSysFlag_ComputeOrPrimitiveVertexIndexLoad32Bit;
    }
  }
  // W0 division control.
  // http://www.x.org/docs/AMD/old/evergreen_3D_registers_v2.pdf
  // 8: VTX_XY_FMT = true: the incoming XY have already been multiplied by 1/W0.
  //               = false: multiply the X, Y coordinates by 1/W0.
  // 9: VTX_Z_FMT = true: the incoming Z has already been multiplied by 1/W0.
  //              = false: multiply the Z coordinate by 1/W0.
  // 10: VTX_W0_FMT = true: the incoming W0 is not 1/W0. Perform the reciprocal
  //                        to get 1/W0.
  if (pa_cl_vte_cntl.vtx_xy_fmt) {
    flags |= SpirvShaderTranslator::kSysFlag_XYDividedByW;
  }
  if (pa_cl_vte_cntl.vtx_z_fmt) {
    flags |= SpirvShaderTranslator::kSysFlag_ZDividedByW;
  }
  if (pa_cl_vte_cntl.vtx_w0_fmt) {
    flags |= SpirvShaderTranslator::kSysFlag_WNotReciprocal;
  }
  // Whether the primitive is polygonal, and gl_FrontFacing matters.
  if (primitive_polygonal) {
    flags |= SpirvShaderTranslator::kSysFlag_PrimitivePolygonal;
  }
  // Primitive type.
  if (draw_util::IsPrimitiveLine(regs)) {
    flags |= SpirvShaderTranslator::kSysFlag_PrimitiveLine;
  }
  // MSAA sample count.
  flags |= uint32_t(rb_surface_info.msaa_samples)
           << SpirvShaderTranslator::kSysFlag_MsaaSamples_Shift;
  // Depth format.
  if (rb_depth_info.depth_format == xenos::DepthRenderTargetFormat::kD24FS8) {
    flags |= SpirvShaderTranslator::kSysFlag_DepthFloat24;
  }
  // Alpha test.
  xenos::CompareFunction alpha_test_function =
      rb_colorcontrol.alpha_test_enable ? rb_colorcontrol.alpha_func
                                        : xenos::CompareFunction::kAlways;
#if XE_PLATFORM_ANDROID
  // A/B experiment: if a bogus alpha-test kill (driven by misread guest
  // register state) is discarding all fragments after early-Z, forcing the
  // test to always-pass restores color output without affecting depth.
  if (GetAndroidHaloExperiment().force_alpha_pass) {
    alpha_test_function = xenos::CompareFunction::kAlways;
  }
#endif
  flags |= uint32_t(alpha_test_function)
           << SpirvShaderTranslator::kSysFlag_AlphaPassIfLess_Shift;
  // Gamma writing.
  // TODO(Triang3l): Gamma as unorm8 check.
  if (!edram_fragment_shader_interlock) {
    for (uint32_t i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
      if (color_infos[i].color_format ==
          xenos::ColorRenderTargetFormat::k_8_8_8_8_GAMMA) {
        flags |= SpirvShaderTranslator::kSysFlag_ConvertColor0ToGamma << i;
      }
    }
  }
  if (edram_fragment_shader_interlock && depth_stencil_enabled) {
    flags |= SpirvShaderTranslator::kSysFlag_FSIDepthStencil;
    if (normalized_depth_control.z_enable) {
      flags |= uint32_t(normalized_depth_control.zfunc)
               << SpirvShaderTranslator::kSysFlag_FSIDepthPassIfLess_Shift;
      if (normalized_depth_control.z_write_enable) {
        flags |= SpirvShaderTranslator::kSysFlag_FSIDepthWrite;
      }
    } else {
      // In case stencil is used without depth testing - always pass, and
      // don't modify the stored depth.
      flags |= SpirvShaderTranslator::kSysFlag_FSIDepthPassIfLess |
               SpirvShaderTranslator::kSysFlag_FSIDepthPassIfEqual |
               SpirvShaderTranslator::kSysFlag_FSIDepthPassIfGreater;
    }
    if (normalized_depth_control.stencil_enable) {
      flags |= SpirvShaderTranslator::kSysFlag_FSIStencilTest;
    }
    // Hint - if not applicable to the shader, will not have effect.
    if (alpha_test_function == xenos::CompareFunction::kAlways &&
        !rb_colorcontrol.alpha_to_mask_enable) {
      flags |= SpirvShaderTranslator::kSysFlag_FSIDepthStencilEarlyWrite;
    }
  }
  dirty |= system_constants_.flags != flags;
  system_constants_.flags = flags;

  // Index buffer address for loading in the shaders.
  if (flags &
      (SpirvShaderTranslator::kSysFlag_VertexIndexLoad |
       SpirvShaderTranslator::kSysFlag_ComputeOrPrimitiveVertexIndexLoad)) {
    dirty |= system_constants_.vertex_index_load_address !=
             primitive_processing_result.guest_index_base;
    system_constants_.vertex_index_load_address =
        primitive_processing_result.guest_index_base;
  }

  // VS expansion creates more host vertices than the guest supplied. Bound
  // shared-memory index loads by the original guest count so rectangle and
  // point expansion lanes cannot read unrelated indices.
  const bool is_vs_expansion_draw =
      primitive_processing_result.host_vertex_shader_type ==
          Shader::HostVertexShaderType::kPointListAsTriangleStrip ||
      primitive_processing_result.host_vertex_shader_type ==
          Shader::HostVertexShaderType::kRectangleListAsTriangleStrip ||
      is_compute_memexport;
  const uint32_t vertex_index_count =
      is_vs_expansion_draw ? primitive_processing_result.guest_draw_vertex_count
                           : primitive_processing_result.host_draw_vertex_count;
  dirty |= system_constants_.vertex_index_count != vertex_index_count;
  system_constants_.vertex_index_count = vertex_index_count;

  // Index or tessellation edge factor buffer endianness.
  dirty |= system_constants_.vertex_index_endian !=
           primitive_processing_result.host_shader_index_endian;
  system_constants_.vertex_index_endian =
      primitive_processing_result.host_shader_index_endian;

  // Vertex index offset.
  dirty |= system_constants_.vertex_base_index != vgt_indx_offset;
  system_constants_.vertex_base_index = vgt_indx_offset;

  // Conversion to host normalized device coordinates.
  for (uint32_t i = 0; i < 3; ++i) {
    dirty |= system_constants_.ndc_scale[i] != viewport_info.ndc_scale[i];
    dirty |= system_constants_.ndc_offset[i] != viewport_info.ndc_offset[i];
    system_constants_.ndc_scale[i] = viewport_info.ndc_scale[i];
    system_constants_.ndc_offset[i] = viewport_info.ndc_offset[i];
  }

  // User clip planes (for vertex shaders)
  auto pa_cl_clip_cntl = regs.Get<reg::PA_CL_CLIP_CNTL>();
  if (!pa_cl_clip_cntl.clip_disable && pa_cl_clip_cntl.ucp_ena) {
    float* user_clip_plane_write_ptr =
        clip_plane_constants_.user_clip_planes[0];
    uint32_t user_clip_planes_remaining = pa_cl_clip_cntl.ucp_ena;
    uint32_t user_clip_plane_index;
    while (xe::bit_scan_forward(user_clip_planes_remaining,
                                &user_clip_plane_index)) {
      user_clip_planes_remaining =
          xe::clear_lowest_bit(user_clip_planes_remaining);
      // Validate plane index is within bounds (0-5).
      assert(user_clip_plane_index < 6);
      if (user_clip_plane_index >= 6) {
        continue;
      }
      const void* user_clip_plane_regs =
          &regs[XE_GPU_REG_PA_CL_UCP_0_X + user_clip_plane_index * 4];
      if (std::memcmp(user_clip_plane_write_ptr, user_clip_plane_regs,
                      4 * sizeof(float))) {
        dirty = true;
        std::memcpy(user_clip_plane_write_ptr, user_clip_plane_regs,
                    4 * sizeof(float));
      }
      user_clip_plane_write_ptr += 4;
    }
  }

  // Point size.
  if (vgt_draw_initiator.prim_type == xenos::PrimitiveType::kPointList) {
    auto pa_su_point_minmax = regs.Get<reg::PA_SU_POINT_MINMAX>();
    auto pa_su_point_size = regs.Get<reg::PA_SU_POINT_SIZE>();
    float point_vertex_diameter_min =
        float(pa_su_point_minmax.min_size) * (2.0f / 16.0f);
    float point_vertex_diameter_max =
        float(pa_su_point_minmax.max_size) * (2.0f / 16.0f);
    float point_constant_diameter_x =
        float(pa_su_point_size.width) * (2.0f / 16.0f);
    float point_constant_diameter_y =
        float(pa_su_point_size.height) * (2.0f / 16.0f);
    dirty |= system_constants_.point_vertex_diameter_min !=
             point_vertex_diameter_min;
    dirty |= system_constants_.point_vertex_diameter_max !=
             point_vertex_diameter_max;
    dirty |= system_constants_.point_constant_diameter[0] !=
             point_constant_diameter_x;
    dirty |= system_constants_.point_constant_diameter[1] !=
             point_constant_diameter_y;
    system_constants_.point_vertex_diameter_min = point_vertex_diameter_min;
    system_constants_.point_vertex_diameter_max = point_vertex_diameter_max;
    system_constants_.point_constant_diameter[0] = point_constant_diameter_x;
    system_constants_.point_constant_diameter[1] = point_constant_diameter_y;
    // 2 because 1 in the NDC is half of the viewport's axis, 0.5 for diameter
    // to radius conversion to avoid multiplying the per-vertex diameter by an
    // additional constant in the shader.
    float point_screen_diameter_to_ndc_radius_x =
        (/* 0.5f * 2.0f * */ float(draw_resolution_scale_x)) /
        std::max(viewport_info.xy_extent[0], uint32_t(1));
    float point_screen_diameter_to_ndc_radius_y =
        (/* 0.5f * 2.0f * */ float(draw_resolution_scale_y)) /
        std::max(viewport_info.xy_extent[1], uint32_t(1));
    dirty |= system_constants_.point_screen_diameter_to_ndc_radius[0] !=
             point_screen_diameter_to_ndc_radius_x;
    dirty |= system_constants_.point_screen_diameter_to_ndc_radius[1] !=
             point_screen_diameter_to_ndc_radius_y;
    system_constants_.point_screen_diameter_to_ndc_radius[0] =
        point_screen_diameter_to_ndc_radius_x;
    system_constants_.point_screen_diameter_to_ndc_radius[1] =
        point_screen_diameter_to_ndc_radius_y;
  }

  // Texture signedness / gamma.
  {
    uint32_t textures_remaining = used_texture_mask;
    uint32_t texture_index;
    while (xe::bit_scan_forward(textures_remaining, &texture_index)) {
      textures_remaining &= ~(UINT32_C(1) << texture_index);
      uint32_t& texture_signs_uint =
          system_constants_.texture_swizzled_signs[texture_index >> 2];
      uint32_t texture_signs_shift = 8 * (texture_index & 3);
      uint8_t texture_signs =
          texture_cache_->GetActiveTextureSwizzledSigns(texture_index);
      uint32_t texture_signs_shifted = uint32_t(texture_signs)
                                       << texture_signs_shift;
      uint32_t texture_signs_mask = ((UINT32_C(1) << 8) - 1)
                                    << texture_signs_shift;
      dirty |=
          (texture_signs_uint & texture_signs_mask) != texture_signs_shifted;
      texture_signs_uint =
          (texture_signs_uint & ~texture_signs_mask) | texture_signs_shifted;
    }
  }

  // Texture host swizzle in the shader.
  if (!GetVulkanDevice()->properties().imageViewFormatSwizzle) {
    uint32_t textures_remaining = used_texture_mask;
    uint32_t texture_index;
    while (xe::bit_scan_forward(textures_remaining, &texture_index)) {
      textures_remaining &= ~(UINT32_C(1) << texture_index);
      uint32_t& texture_swizzles_uint =
          system_constants_.texture_swizzles[texture_index >> 1];
      uint32_t texture_swizzle_shift = 12 * (texture_index & 1);
      uint32_t texture_swizzle =
          texture_cache_->GetActiveTextureHostSwizzle(texture_index);
      uint32_t texture_swizzle_shifted = uint32_t(texture_swizzle)
                                         << texture_swizzle_shift;
      uint32_t texture_swizzle_mask = ((UINT32_C(1) << 12) - 1)
                                      << texture_swizzle_shift;
      dirty |= (texture_swizzles_uint & texture_swizzle_mask) !=
               texture_swizzle_shifted;
      texture_swizzles_uint = (texture_swizzles_uint & ~texture_swizzle_mask) |
                              texture_swizzle_shifted;
    }
  }

  // Textures resolution scaled - which textures are from scaled resolve
  // operations.
  {
    uint32_t textures_resolved = 0;
    uint32_t textures_remaining = used_texture_mask;
    uint32_t texture_index;
    while (xe::bit_scan_forward(textures_remaining, &texture_index)) {
      textures_remaining &= ~(UINT32_C(1) << texture_index);
      textures_resolved |=
          uint32_t(
              texture_cache_->IsActiveTextureResolutionScaled(texture_index))
          << texture_index;
    }
    dirty |= system_constants_.textures_resolved != textures_resolved;
    system_constants_.textures_resolved = textures_resolved;
  }

  // Alpha test.
  dirty |= system_constants_.alpha_test_reference != rb_alpha_ref;
  system_constants_.alpha_test_reference = rb_alpha_ref;

  // Alpha to coverage.
  uint32_t alpha_to_mask = rb_colorcontrol.alpha_to_mask_enable
                               ? (rb_colorcontrol.value >> 24) | (1 << 8)
                               : 0;
#if XE_PLATFORM_ANDROID
  if (GetAndroidHaloExperiment().force_alpha_pass) {
    alpha_to_mask = 0;
  }
#endif
  dirty |= system_constants_.alpha_to_mask != alpha_to_mask;
  system_constants_.alpha_to_mask = alpha_to_mask;

  uint32_t edram_tile_dwords_scaled =
      xenos::kEdramTileWidthSamples * xenos::kEdramTileHeightSamples *
      (draw_resolution_scale_x * draw_resolution_scale_y);

  // EDRAM pitch for FSI render target writing.
  if (edram_fragment_shader_interlock) {
    // Align, then multiply by 32bpp tile size in dwords.
    uint32_t edram_32bpp_tile_pitch_dwords_scaled =
        ((rb_surface_info.surface_pitch *
          (rb_surface_info.msaa_samples >= xenos::MsaaSamples::k4X ? 2 : 1)) +
         (xenos::kEdramTileWidthSamples - 1)) /
        xenos::kEdramTileWidthSamples * edram_tile_dwords_scaled;
    dirty |= system_constants_.edram_32bpp_tile_pitch_dwords_scaled !=
             edram_32bpp_tile_pitch_dwords_scaled;
    system_constants_.edram_32bpp_tile_pitch_dwords_scaled =
        edram_32bpp_tile_pitch_dwords_scaled;
  }

  // Color exponent bias and FSI render target writing.
#if XE_PLATFORM_ANDROID
  const uint32_t android_live_base675_probe_mode =
      AndroidHaloLiveBase675ProbeMode().load(std::memory_order_relaxed);
#endif
  for (uint32_t i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
    reg::RB_COLOR_INFO color_info = color_infos[i];
    // Exponent bias is in bits 20:25 of RB_COLOR_INFO.
    int32_t color_exp_bias = color_info.color_exp_bias;
#if XE_PLATFORM_ANDROID
    bool android_host_7e3 =
        render_target_cache_->GetPath() ==
            RenderTargetCache::Path::kHostRenderTargets &&
        (color_info.color_format ==
             xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT ||
         color_info.color_format == xenos::ColorRenderTargetFormat::
                                        k_2_10_10_10_FLOAT_AS_16_16_16_16);
    uint32_t android_host_7e3_range_mode =
        GetAndroidHaloExperiment().host_7e3_range_mode;
    if (android_host_7e3 &&
        !render_target_cache_->UsesScaledUNorm7e3RenderTargets() &&
        (android_host_7e3_range_mode == 1 ||
         android_host_7e3_range_mode == 3)) {
      // Keep the host attachment normalized and cancel the paired resolve -5.
      color_exp_bias -= 5;
    }
#endif
    if (render_target_cache_->GetPath() ==
            RenderTargetCache::Path::kHostRenderTargets &&
        (color_info.color_format == xenos::ColorRenderTargetFormat::k_16_16 &&
             !render_target_cache_->IsFixedRG16TruncatedToMinus1To1() ||
         color_info.color_format ==
                 xenos::ColorRenderTargetFormat::k_16_16_16_16 &&
             !render_target_cache_->IsFixedRGBA16TruncatedToMinus1To1())) {
      // Remap from -32...32 to -1...1 by dividing the output values by 32,
      // losing blending correctness, but getting the full range.
      color_exp_bias -= 5;
    }
    float color_exp_bias_scale = std::ldexp(1.0f, color_exp_bias);
    dirty |= system_constants_.color_exp_bias[i] != color_exp_bias_scale;
    system_constants_.color_exp_bias[i] = color_exp_bias_scale;

    uint32_t format_flags = uint32_t(color_info.color_format);
    if (edram_fragment_shader_interlock) {
      format_flags =
          RenderTargetCache::AddPSIColorFormatFlags(color_info.color_format);
    }
#if XE_PLATFORM_ANDROID
    else {
      uint32_t host_7e3_alpha_mode =
          GetAndroidHaloExperiment().host_7e3_alpha_mode;
      bool is_7e3 =
          color_info.color_format ==
              xenos::ColorRenderTargetFormat::k_2_10_10_10_FLOAT ||
          color_info.color_format == xenos::ColorRenderTargetFormat::
                                         k_2_10_10_10_FLOAT_AS_16_16_16_16;
      const bool live_base675_output_probe =
          is_7e3 && color_info.color_base == 675 &&
          android_live_base675_probe_mode >= 10;
      if (live_base675_output_probe) {
        host_7e3_alpha_mode = android_live_base675_probe_mode == 10
                                  ? 0
                              : android_live_base675_probe_mode == 11
                                  ? 1
                                  : 2;
      }
      if (is_7e3 && host_7e3_alpha_mode != 0) {
        format_flags =
            RenderTargetCache::AddPSIColorFormatFlags(color_info.color_format);
        if (host_7e3_alpha_mode >= 2) {
          format_flags |=
              RenderTargetCache::kHostColorFormatFlag_UnbiasedAlpha;
        }
      }
      uint32_t host_7e3_range_mode =
          GetAndroidHaloExperiment().host_7e3_range_mode;
      if (is_7e3 && host_7e3_range_mode >= 2) {
        format_flags |= RenderTargetCache::kHostColorFormatFlag_ClampColor;
        if (host_7e3_range_mode == 3) {
          format_flags |=
              RenderTargetCache::kHostColorFormatFlag_NormalizedColor;
        }
      }
      if (is_7e3 &&
          render_target_cache_->UsesScaledUNorm7e3RenderTargets()) {
        format_flags =
            RenderTargetCache::AddPSIColorFormatFlags(color_info.color_format);
        format_flags |= RenderTargetCache::kHostColorFormatFlag_ClampColor |
                        RenderTargetCache::kHostColorFormatFlag_ScaledUNormColor;
        const reg::RB_BLENDCONTROL blend_control =
            regs.Get<reg::RB_BLENDCONTROL>(
                reg::RB_BLENDCONTROL::rt_register_indices[i]);
        if (blend_control.color_srcblend == xenos::BlendFactor::kDstColor &&
            blend_control.color_destblend == xenos::BlendFactor::kSrcColor &&
            blend_control.color_comb_fcn == xenos::BlendOp::kAdd) {
          // If D' = D / 31.875 is stored in the UNORM target, using C / 31.875
          // as the source would make 2 * C * D another 31.875 times too dark.
          // Keeping C unscaled gives 2 * C * D' = (2 * C * D) / 31.875.
          format_flags |= RenderTargetCache::
              kHostColorFormatFlag_ScaledUNormSourceColor;
        }
        if (host_7e3_alpha_mode >= 2) {
          format_flags |=
              RenderTargetCache::kHostColorFormatFlag_UnbiasedAlpha;
        }
      }
      if (live_base675_output_probe) {
        if (android_live_base675_probe_mode == 13) {
          format_flags |= RenderTargetCache::kHostColorFormatFlag_RGBScale2;
        } else if (android_live_base675_probe_mode == 14) {
          format_flags |= RenderTargetCache::kHostColorFormatFlag_RGBScale4;
        } else if (android_live_base675_probe_mode == 15) {
          format_flags |= RenderTargetCache::kHostColorFormatFlag_RGBScaleHalf;
        }
      }
    }
#endif
    dirty |= system_constants_.edram_rt_format_flags[i] != format_flags;
    system_constants_.edram_rt_format_flags[i] = format_flags;

    if (edram_fragment_shader_interlock) {
      dirty |=
          system_constants_.edram_rt_keep_mask[i][0] != rt_keep_masks[i][0];
      system_constants_.edram_rt_keep_mask[i][0] = rt_keep_masks[i][0];
      dirty |=
          system_constants_.edram_rt_keep_mask[i][1] != rt_keep_masks[i][1];
      system_constants_.edram_rt_keep_mask[i][1] = rt_keep_masks[i][1];
      if (rt_keep_masks[i][0] != UINT32_MAX ||
          rt_keep_masks[i][1] != UINT32_MAX) {
        uint32_t rt_base_dwords_scaled =
            color_info.color_base * edram_tile_dwords_scaled;
        dirty |= system_constants_.edram_rt_base_dwords_scaled[i] !=
                 rt_base_dwords_scaled;
        system_constants_.edram_rt_base_dwords_scaled[i] =
            rt_base_dwords_scaled;
        uint32_t blend_factors_ops =
            regs[reg::RB_BLENDCONTROL::rt_register_indices[i]] & 0x1FFF1FFF;
        dirty |= system_constants_.edram_rt_blend_factors_ops[i] !=
                 blend_factors_ops;
        system_constants_.edram_rt_blend_factors_ops[i] = blend_factors_ops;
        // Can't do float comparisons here because NaNs would result in always
        // setting the dirty flag.
        dirty |= std::memcmp(system_constants_.edram_rt_clamp[i], rt_clamp[i],
                             4 * sizeof(float)) != 0;
        std::memcpy(system_constants_.edram_rt_clamp[i], rt_clamp[i],
                    4 * sizeof(float));
      }
    }
  }

  if (edram_fragment_shader_interlock) {
    uint32_t depth_base_dwords_scaled =
        rb_depth_info.depth_base * edram_tile_dwords_scaled;
    dirty |= system_constants_.edram_depth_base_dwords_scaled !=
             depth_base_dwords_scaled;
    system_constants_.edram_depth_base_dwords_scaled = depth_base_dwords_scaled;

    // For non-polygons, front polygon offset is used, and it's enabled if
    // POLY_OFFSET_PARA_ENABLED is set, for polygons, separate front and back
    // are used.
    float poly_offset_front_scale = 0.0f, poly_offset_front_offset = 0.0f;
    float poly_offset_back_scale = 0.0f, poly_offset_back_offset = 0.0f;
    if (primitive_polygonal) {
      if (pa_su_sc_mode_cntl.poly_offset_front_enable) {
        poly_offset_front_scale =
            regs.Get<float>(XE_GPU_REG_PA_SU_POLY_OFFSET_FRONT_SCALE);
        poly_offset_front_offset =
            regs.Get<float>(XE_GPU_REG_PA_SU_POLY_OFFSET_FRONT_OFFSET);
      }
      if (pa_su_sc_mode_cntl.poly_offset_back_enable) {
        poly_offset_back_scale =
            regs.Get<float>(XE_GPU_REG_PA_SU_POLY_OFFSET_BACK_SCALE);
        poly_offset_back_offset =
            regs.Get<float>(XE_GPU_REG_PA_SU_POLY_OFFSET_BACK_OFFSET);
      }
    } else {
      if (pa_su_sc_mode_cntl.poly_offset_para_enable) {
        poly_offset_front_scale =
            regs.Get<float>(XE_GPU_REG_PA_SU_POLY_OFFSET_FRONT_SCALE);
        poly_offset_front_offset =
            regs.Get<float>(XE_GPU_REG_PA_SU_POLY_OFFSET_FRONT_OFFSET);
        poly_offset_back_scale = poly_offset_front_scale;
        poly_offset_back_offset = poly_offset_front_offset;
      }
    }
    // With non-square resolution scaling, make sure the worst-case impact is
    // reverted (slope only along the scaled axis), thus max. More bias is
    // better than less bias, because less bias means Z fighting with the
    // background is more likely.
    float poly_offset_scale_factor =
        xenos::kPolygonOffsetScaleSubpixelUnit *
        std::max(draw_resolution_scale_x, draw_resolution_scale_y);
    poly_offset_front_scale *= poly_offset_scale_factor;
    poly_offset_back_scale *= poly_offset_scale_factor;
    dirty |= system_constants_.edram_poly_offset_front_scale !=
             poly_offset_front_scale;
    system_constants_.edram_poly_offset_front_scale = poly_offset_front_scale;
    dirty |= system_constants_.edram_poly_offset_front_offset !=
             poly_offset_front_offset;
    system_constants_.edram_poly_offset_front_offset = poly_offset_front_offset;
    dirty |= system_constants_.edram_poly_offset_back_scale !=
             poly_offset_back_scale;
    system_constants_.edram_poly_offset_back_scale = poly_offset_back_scale;
    dirty |= system_constants_.edram_poly_offset_back_offset !=
             poly_offset_back_offset;
    system_constants_.edram_poly_offset_back_offset = poly_offset_back_offset;

    if (depth_stencil_enabled && normalized_depth_control.stencil_enable) {
      uint32_t stencil_front_reference_masks =
          rb_stencilrefmask.value & 0xFFFFFF;
      dirty |= system_constants_.edram_stencil_front_reference_masks !=
               stencil_front_reference_masks;
      system_constants_.edram_stencil_front_reference_masks =
          stencil_front_reference_masks;
      uint32_t stencil_func_ops =
          (normalized_depth_control.value >> 8) & ((1 << 12) - 1);
      dirty |=
          system_constants_.edram_stencil_front_func_ops != stencil_func_ops;
      system_constants_.edram_stencil_front_func_ops = stencil_func_ops;

      if (primitive_polygonal && normalized_depth_control.backface_enable) {
        uint32_t stencil_back_reference_masks =
            rb_stencilrefmask_bf.value & 0xFFFFFF;
        dirty |= system_constants_.edram_stencil_back_reference_masks !=
                 stencil_back_reference_masks;
        system_constants_.edram_stencil_back_reference_masks =
            stencil_back_reference_masks;
        uint32_t stencil_func_ops_bf =
            (normalized_depth_control.value >> 20) & ((1 << 12) - 1);
        dirty |= system_constants_.edram_stencil_back_func_ops !=
                 stencil_func_ops_bf;
        system_constants_.edram_stencil_back_func_ops = stencil_func_ops_bf;
      } else {
        dirty |= std::memcmp(system_constants_.edram_stencil_back,
                             system_constants_.edram_stencil_front,
                             2 * sizeof(uint32_t)) != 0;
        std::memcpy(system_constants_.edram_stencil_back,
                    system_constants_.edram_stencil_front,
                    2 * sizeof(uint32_t));
      }
    }

    dirty |= system_constants_.edram_blend_constant[0] !=
             regs.Get<float>(XE_GPU_REG_RB_BLEND_RED);
    system_constants_.edram_blend_constant[0] =
        regs.Get<float>(XE_GPU_REG_RB_BLEND_RED);
    dirty |= system_constants_.edram_blend_constant[1] !=
             regs.Get<float>(XE_GPU_REG_RB_BLEND_GREEN);
    system_constants_.edram_blend_constant[1] =
        regs.Get<float>(XE_GPU_REG_RB_BLEND_GREEN);
    dirty |= system_constants_.edram_blend_constant[2] !=
             regs.Get<float>(XE_GPU_REG_RB_BLEND_BLUE);
    system_constants_.edram_blend_constant[2] =
        regs.Get<float>(XE_GPU_REG_RB_BLEND_BLUE);
    dirty |= system_constants_.edram_blend_constant[3] !=
             regs.Get<float>(XE_GPU_REG_RB_BLEND_ALPHA);
    system_constants_.edram_blend_constant[3] =
        regs.Get<float>(XE_GPU_REG_RB_BLEND_ALPHA);
  }

  if (dirty) {
    current_constant_buffers_up_to_date_ &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferSystem);
  }
}

bool VulkanCommandProcessor::UpdateBindings(const VulkanShader* vertex_shader,
                                            const VulkanShader* pixel_shader,
                                            bool is_compute) {
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES

  const RegisterFile& regs = *register_file_;

  const ui::vulkan::VulkanDevice* const vulkan_device = GetVulkanDevice();
  const ui::vulkan::VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();

  // Invalidate constant buffers and descriptors for changed data.
  if (cvars::vulkan_debug_reupload_constants) {
    current_constant_buffers_up_to_date_ = 0;
  }

  // Float constants.
  // These are the constant base addresses/ranges for shaders.
  // We have these hardcoded right now cause nothing seems to differ on the Xbox
  // 360 (however, OpenGL ES on Adreno 200 on Android has different ranges).
  assert_true(regs[XE_GPU_REG_SQ_VS_CONST] == 0x000FF000 ||
              regs[XE_GPU_REG_SQ_VS_CONST] == 0x00000000);
  assert_true(regs[XE_GPU_REG_SQ_PS_CONST] == 0x000FF100 ||
              regs[XE_GPU_REG_SQ_PS_CONST] == 0x00000000);
  // Check if the float constant layout is still the same and get the counts.
  const Shader::ConstantRegisterMap& float_constant_map_vertex =
      vertex_shader->constant_register_map();
  uint32_t float_constant_count_vertex = float_constant_map_vertex.float_count;
  for (uint32_t i = 0; i < 4; ++i) {
    if (current_float_constant_map_vertex_[i] !=
        float_constant_map_vertex.float_bitmap[i]) {
      current_float_constant_map_vertex_[i] =
          float_constant_map_vertex.float_bitmap[i];
      // If no float constants at all, any buffer can be reused for them, so not
      // invalidating.
      if (float_constant_count_vertex) {
        current_constant_buffers_up_to_date_ &=
            ~(UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatVertex);
      }
    }
  }
  uint32_t float_constant_count_pixel = 0;
  if (pixel_shader != nullptr) {
    const Shader::ConstantRegisterMap& float_constant_map_pixel =
        pixel_shader->constant_register_map();
    float_constant_count_pixel = float_constant_map_pixel.float_count;
    for (uint32_t i = 0; i < 4; ++i) {
      if (current_float_constant_map_pixel_[i] !=
          float_constant_map_pixel.float_bitmap[i]) {
        current_float_constant_map_pixel_[i] =
            float_constant_map_pixel.float_bitmap[i];
        if (float_constant_count_pixel) {
          current_constant_buffers_up_to_date_ &= ~(
              UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatPixel);
        }
      }
    }
  } else {
    std::memset(current_float_constant_map_pixel_, 0,
                sizeof(current_float_constant_map_pixel_));
  }

  // Write the new constant buffers.
  constexpr uint32_t kAllConstantBuffersMask =
      (UINT32_C(1) << SpirvShaderTranslator::kConstantBufferCount) - 1;
  assert_zero(current_constant_buffers_up_to_date_ & ~kAllConstantBuffersMask);
  if ((current_constant_buffers_up_to_date_ & kAllConstantBuffersMask) !=
      kAllConstantBuffersMask) {
    current_graphics_descriptor_set_values_up_to_date_ &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetConstants);
    size_t uniform_buffer_alignment =
        size_t(vulkan_device->properties().minUniformBufferOffsetAlignment);
    // With dynamic constant buffers, the float constant descriptors have the
    // largest possible range, which must fit in the page buffer at every
    // dynamic offset. Near the end of a page, request the full range instead
    // (rare - only the last few KB of a page are wasted).
    const auto request_float_constants =
        [&](size_t size, VkDescriptorBufferInfo& buffer_info) -> uint8_t* {
      uint8_t* float_constants_mapping = uniform_buffer_pool_->Request(
          frame_current_, size, uniform_buffer_alignment, buffer_info.buffer,
          buffer_info.offset);
      if (float_constants_mapping && constants_dynamic_offsets_ &&
          buffer_info.offset + kConstantsDynamicFloatConstantsRange >
              VkDeviceSize(uniform_buffer_pool_page_size_min_)) {
        float_constants_mapping = uniform_buffer_pool_->Request(
            frame_current_, size_t(kConstantsDynamicFloatConstantsRange),
            uniform_buffer_alignment, buffer_info.buffer, buffer_info.offset);
      }
      return float_constants_mapping;
    };
    // System constants.
    if (!(current_constant_buffers_up_to_date_ &
          (UINT32_C(1) << SpirvShaderTranslator::kConstantBufferSystem))) {
      VkDescriptorBufferInfo& buffer_info = current_constant_buffer_infos_
          [SpirvShaderTranslator::kConstantBufferSystem];
      uint8_t* mapping = uniform_buffer_pool_->Request(
          frame_current_, sizeof(SpirvShaderTranslator::SystemConstants),
          uniform_buffer_alignment, buffer_info.buffer, buffer_info.offset);
      if (!mapping) {
        return false;
      }
      buffer_info.range = sizeof(SpirvShaderTranslator::SystemConstants);
      std::memcpy(mapping, &system_constants_,
                  sizeof(SpirvShaderTranslator::SystemConstants));
      current_constant_buffers_up_to_date_ |=
          UINT32_C(1) << SpirvShaderTranslator::kConstantBufferSystem;
    }
    // Clip plane constants.
    // Always initialize the buffer info, even if clip planes are disabled,
    // because the descriptor set write always includes all constant buffers.
    if (!(current_constant_buffers_up_to_date_ &
          (UINT32_C(1) << SpirvShaderTranslator::kConstantBufferClipPlanes))) {
      VkDescriptorBufferInfo& buffer_info = current_constant_buffer_infos_
          [SpirvShaderTranslator::kConstantBufferClipPlanes];
      uint8_t* mapping = uniform_buffer_pool_->Request(
          frame_current_, sizeof(SpirvShaderTranslator::ClipPlaneConstants),
          uniform_buffer_alignment, buffer_info.buffer, buffer_info.offset);
      if (!mapping) {
        return false;
      }
      buffer_info.range = sizeof(SpirvShaderTranslator::ClipPlaneConstants);
      auto pa_cl_clip_cntl = regs.Get<reg::PA_CL_CLIP_CNTL>();
      bool clip_planes_enabled =
          !pa_cl_clip_cntl.clip_disable && pa_cl_clip_cntl.ucp_ena;
      if (clip_planes_enabled) {
        std::memcpy(mapping, &clip_plane_constants_,
                    sizeof(SpirvShaderTranslator::ClipPlaneConstants));
      } else {
        // Zero out the buffer when clip planes are disabled
        std::memset(mapping, 0,
                    sizeof(SpirvShaderTranslator::ClipPlaneConstants));
      }
      current_constant_buffers_up_to_date_ |=
          UINT32_C(1) << SpirvShaderTranslator::kConstantBufferClipPlanes;
    }
    // Tessellation constants.
    // Always initialize the buffer info, even if tessellation is not active,
    // because the descriptor set write always includes all constant buffers.
    if (!(current_constant_buffers_up_to_date_ &
          (UINT32_C(1)
           << SpirvShaderTranslator::kConstantBufferTessellation))) {
      VkDescriptorBufferInfo& buffer_info = current_constant_buffer_infos_
          [SpirvShaderTranslator::kConstantBufferTessellation];
      uint8_t* mapping = uniform_buffer_pool_->Request(
          frame_current_, sizeof(SpirvShaderTranslator::TessellationConstants),
          uniform_buffer_alignment, buffer_info.buffer, buffer_info.offset);
      if (!mapping) {
        return false;
      }
      buffer_info.range = sizeof(SpirvShaderTranslator::TessellationConstants);
      // Populate tessellation constants from registers.
      SpirvShaderTranslator::TessellationConstants tessellation_constants;
      // Tessellation factor range, plus 1.0 according to Xbox 360 docs.
      // For fractional_even partitioning (continuous mode), minimum must be
      // >= 2.0.
      float tess_factor_min =
          regs.Get<float>(XE_GPU_REG_VGT_HOS_MIN_TESS_LEVEL) + 1.0f;
      float tess_factor_max =
          regs.Get<float>(XE_GPU_REG_VGT_HOS_MAX_TESS_LEVEL) + 1.0f;
      tessellation_constants.tessellation_factor_range[0] = tess_factor_min;
      tessellation_constants.tessellation_factor_range[1] = tess_factor_max;
      tessellation_constants.padding0[0] = 0.0f;
      tessellation_constants.padding0[1] = 0.0f;
      // Vertex index processing parameters for tessellation shaders.
      auto vgt_dma_size = regs.Get<reg::VGT_DMA_SIZE>();
      tessellation_constants.vertex_index_endian =
          static_cast<uint32_t>(vgt_dma_size.swap_mode);
      tessellation_constants.vertex_index_offset =
          regs[XE_GPU_REG_VGT_INDX_OFFSET];
      tessellation_constants.vertex_index_min_max[0] =
          regs[XE_GPU_REG_VGT_MIN_VTX_INDX];
      tessellation_constants.vertex_index_min_max[1] =
          regs[XE_GPU_REG_VGT_MAX_VTX_INDX];
      std::memcpy(mapping, &tessellation_constants,
                  sizeof(SpirvShaderTranslator::TessellationConstants));
      current_constant_buffers_up_to_date_ |=
          UINT32_C(1) << SpirvShaderTranslator::kConstantBufferTessellation;
    }
    // Vertex shader float constants.
    if (!(current_constant_buffers_up_to_date_ &
          (UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatVertex))) {
      VkDescriptorBufferInfo& buffer_info = current_constant_buffer_infos_
          [SpirvShaderTranslator::kConstantBufferFloatVertex];
      // Even if the shader doesn't need any float constants, a valid binding
      // must still be provided (the pipeline layout always has float constants,
      // for both the vertex shader and the pixel shader), so if the first draw
      // in the frame doesn't have float constants at all, still allocate a
      // dummy buffer.
      size_t float_constants_size =
          sizeof(float) * 4 *
          std::max(float_constant_count_vertex, UINT32_C(1));
      uint8_t* mapping = request_float_constants(float_constants_size,
                                                 buffer_info);
      if (!mapping) {
        return false;
      }
      buffer_info.range = VkDeviceSize(float_constants_size);
      PackFloatConstants(mapping, &regs[XE_GPU_REG_SHADER_CONSTANT_000_X],
                         current_float_constant_map_vertex_);
      current_constant_buffers_up_to_date_ |=
          UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatVertex;
    }
    // Pixel shader float constants.
    if (!(current_constant_buffers_up_to_date_ &
          (UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatPixel))) {
      VkDescriptorBufferInfo& buffer_info = current_constant_buffer_infos_
          [SpirvShaderTranslator::kConstantBufferFloatPixel];
      size_t float_constants_size =
          sizeof(float) * 4 * std::max(float_constant_count_pixel, UINT32_C(1));
      uint8_t* mapping = request_float_constants(float_constants_size,
                                                 buffer_info);
      if (!mapping) {
        return false;
      }
      buffer_info.range = VkDeviceSize(float_constants_size);
      PackFloatConstants(mapping, &regs[XE_GPU_REG_SHADER_CONSTANT_256_X],
                         current_float_constant_map_pixel_);
      current_constant_buffers_up_to_date_ |=
          UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFloatPixel;
    }
    // Bool and loop constants.
    if (!(current_constant_buffers_up_to_date_ &
          (UINT32_C(1) << SpirvShaderTranslator::kConstantBufferBoolLoop))) {
      VkDescriptorBufferInfo& buffer_info = current_constant_buffer_infos_
          [SpirvShaderTranslator::kConstantBufferBoolLoop];
      constexpr size_t kBoolLoopConstantsSize = sizeof(uint32_t) * (8 + 32);
      uint8_t* mapping = uniform_buffer_pool_->Request(
          frame_current_, kBoolLoopConstantsSize, uniform_buffer_alignment,
          buffer_info.buffer, buffer_info.offset);
      if (!mapping) {
        return false;
      }
      buffer_info.range = VkDeviceSize(kBoolLoopConstantsSize);
      std::memcpy(mapping, &regs[XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031],
                  kBoolLoopConstantsSize);
      current_constant_buffers_up_to_date_ |=
          UINT32_C(1) << SpirvShaderTranslator::kConstantBufferBoolLoop;
    }
    // Fetch constants.
    if (!(current_constant_buffers_up_to_date_ &
          (UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFetch))) {
      VkDescriptorBufferInfo& buffer_info = current_constant_buffer_infos_
          [SpirvShaderTranslator::kConstantBufferFetch];
      constexpr size_t kFetchConstantsSize = sizeof(uint32_t) * 6 * 32;
      uint8_t* mapping = uniform_buffer_pool_->Request(
          frame_current_, kFetchConstantsSize, uniform_buffer_alignment,
          buffer_info.buffer, buffer_info.offset);
      if (!mapping) {
        return false;
      }
      buffer_info.range = VkDeviceSize(kFetchConstantsSize);
      std::memcpy(mapping, &regs[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0],
                  kFetchConstantsSize);
      current_constant_buffers_up_to_date_ |=
          UINT32_C(1) << SpirvShaderTranslator::kConstantBufferFetch;
    }
  }

#if XE_PLATFORM_ANDROID
  if (GetAndroidHaloExperiment().log_scene_fetch_constants) {
    struct AndroidSceneFetchLogEntry {
      uint32_t fetch_index;
      uint64_t pixel_shader_hash;
      std::array<uint32_t, 6> dwords;
    };
    static std::array<AndroidSceneFetchLogEntry, 64>
        android_scene_fetch_log_entries;
    static uint32_t android_scene_fetch_log_count = 0;
    const uint64_t pixel_shader_hash =
        pixel_shader ? pixel_shader->ucode_data_hash() : uint64_t(0);
    for (uint32_t fetch_index = 0;
         fetch_index < xenos::kTextureFetchConstantCount; ++fetch_index) {
      const xenos::xe_gpu_texture_fetch_t fetch =
          regs.GetTextureFetch(fetch_index);
      const uint32_t physical_base_page = fetch.base_address & 0x1FFFF;
      if (fetch.type != xenos::FetchConstantType::kTexture ||
          physical_base_page < (UINT32_C(0x02354000) >> 12) ||
          physical_base_page >= (UINT32_C(0x029A8000) >> 12)) {
        continue;
      }
      const std::array<uint32_t, 6> fetch_dwords = {
          fetch.dword_0, fetch.dword_1, fetch.dword_2,
          fetch.dword_3, fetch.dword_4, fetch.dword_5};
      bool already_logged = false;
      for (uint32_t log_index = 0;
           log_index < android_scene_fetch_log_count; ++log_index) {
        const AndroidSceneFetchLogEntry& entry =
            android_scene_fetch_log_entries[log_index];
        if (entry.fetch_index == fetch_index &&
            entry.pixel_shader_hash == pixel_shader_hash &&
            entry.dwords == fetch_dwords) {
          already_logged = true;
          break;
        }
      }
      if (already_logged ||
          android_scene_fetch_log_count >=
              android_scene_fetch_log_entries.size()) {
        continue;
      }
      AndroidSceneFetchLogEntry& entry =
          android_scene_fetch_log_entries[android_scene_fetch_log_count];
      entry.fetch_index = fetch_index;
      entry.pixel_shader_hash = pixel_shader_hash;
      entry.dwords = fetch_dwords;
      XELOGI(
          "HaloCompat scene fetch constant {}: fetch={} base=0x{:08X} "
          "raw_base_page=0x{:05X} format={} endian={} signs={}/{}/{}/{} "
          "exp_adjust={} num_format={} ps=0x{:016X}",
          android_scene_fetch_log_count, fetch_index,
          uint32_t(physical_base_page << 12), uint32_t(fetch.base_address),
          uint32_t(fetch.format), uint32_t(fetch.endianness),
          uint32_t(fetch.sign_x), uint32_t(fetch.sign_y),
          uint32_t(fetch.sign_z), uint32_t(fetch.sign_w),
          int32_t(fetch.exp_adjust), fetch.num_format, pixel_shader_hash);
      ++android_scene_fetch_log_count;
    }
  }
#endif

  // Textures and samplers.
  const auto& textures_vertex =
      vertex_shader->GetTextureBindingsAfterTranslation();
  const auto* textures_pixel =
      pixel_shader ? &pixel_shader->GetTextureBindingsAfterTranslation()
                   : nullptr;
  const uint32_t texture_count_vertex = uint32_t(textures_vertex.size());
  const uint32_t texture_count_pixel =
      textures_pixel ? uint32_t(textures_pixel->size()) : 0;
  // IssueDraw has already resolved all samplers for these shaders.
  const uint32_t sampler_count_vertex =
      uint32_t(current_samplers_vertex_.size());
  const uint32_t sampler_count_pixel = uint32_t(current_samplers_pixel_.size());
  assert_true(sampler_count_vertex ==
              vertex_shader->GetSamplerBindingsAfterTranslation().size());
  assert_true(sampler_count_pixel ==
              (pixel_shader
                   ? pixel_shader->GetSamplerBindingsAfterTranslation().size()
                   : 0));
#if XE_PLATFORM_ANDROID
  if (android_base1350_draw_context_.valid &&
      GetAndroidHaloExperiment().log_texture_bindings) {
    if (android_base1350_draw_context_.draw_sequence >
        GetAndroidHaloExperiment().log_texture_binding_skip_draws) {
      uint32_t texture_binding_index = 0;
      for (const VulkanShader::TextureBinding& texture_binding :
           textures_vertex) {
        texture_cache_->LogActiveTextureBindingForAndroidDraw(
            "VS", android_base1350_draw_context_.draw_sequence,
            android_base1350_draw_context_.target_base,
            android_base1350_draw_context_.target_pitch,
            android_base1350_draw_context_.target_format,
            android_base1350_draw_context_.target_msaa,
            android_base1350_draw_context_.target_width,
            vertex_shader->ucode_data_hash(),
            pixel_shader ? pixel_shader->ucode_data_hash() : 0,
            texture_binding_index++,
            texture_binding.fetch_constant, texture_binding.dimension,
            bool(texture_binding.is_signed));
      }
      if (textures_pixel) {
        texture_binding_index = 0;
        for (const VulkanShader::TextureBinding& texture_binding :
             *textures_pixel) {
          texture_cache_->LogActiveTextureBindingForAndroidDraw(
              "PS", android_base1350_draw_context_.draw_sequence,
              android_base1350_draw_context_.target_base,
              android_base1350_draw_context_.target_pitch,
              android_base1350_draw_context_.target_format,
              android_base1350_draw_context_.target_msaa,
              android_base1350_draw_context_.target_width,
              vertex_shader->ucode_data_hash(), pixel_shader->ucode_data_hash(),
              texture_binding_index++,
              texture_binding.fetch_constant, texture_binding.dimension,
              bool(texture_binding.is_signed));
        }
      }
    }
  }
#endif
  // Revalidate each stage against the current image views and samplers below.
  current_graphics_descriptor_set_values_up_to_date_ &=
      ~((UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesVertex) |
        (UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesPixel));

  // Make sure new descriptor sets are bound to the command buffer.

  const PipelineLayout* active_pipeline_layout =
      is_compute ? current_guest_compute_pipeline_layout_
                 : current_guest_graphics_pipeline_layout_;
  uint32_t& active_descriptor_sets_bound_up_to_date =
      is_compute ? current_compute_descriptor_sets_bound_up_to_date_
                 : current_graphics_descriptor_sets_bound_up_to_date_;
  const uint32_t graphics_bound_before =
      current_graphics_descriptor_sets_bound_up_to_date_;
  const uint32_t compute_bound_before =
      current_compute_descriptor_sets_bound_up_to_date_;
  current_graphics_descriptor_sets_bound_up_to_date_ &=
      current_graphics_descriptor_set_values_up_to_date_;
  current_compute_descriptor_sets_bound_up_to_date_ &=
      current_graphics_descriptor_set_values_up_to_date_;

  // Fill the texture and sampler write image infos.

  bool write_vertex_textures =
      (texture_count_vertex || sampler_count_vertex) &&
      !(current_graphics_descriptor_set_values_up_to_date_ &
        (UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesVertex));
  bool write_pixel_textures =
      (texture_count_pixel || sampler_count_pixel) &&
      !(current_graphics_descriptor_set_values_up_to_date_ &
        (UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesPixel));
  // These records are rewritten every draw. Keep the high-water allocation
  // and fill every field, including when a slot changes from view to sampler.
  const size_t image_count = size_t(texture_count_vertex) +
                             sampler_count_vertex + texture_count_pixel +
                             sampler_count_pixel;
  if (descriptor_write_image_info_.size() < image_count) {
    descriptor_write_image_info_.resize(image_count);
  }
  size_t image_index = 0;
  auto fill_textures = [&](const auto& textures) {
    for (const VulkanShader::TextureBinding& binding : textures) {
      VkImageView view = texture_cache_->GetActiveBindingOrNullImageView(
          binding.fetch_constant, binding.dimension, bool(binding.is_signed));
      descriptor_write_image_info_[image_index++] = {
          VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    }
  };
  auto fill_samplers = [&](const auto& samplers) {
    for (const auto& sampler : samplers) {
      descriptor_write_image_info_[image_index++] = {
          sampler.second, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    }
  };
  const size_t vertex_texture_image_info_offset = image_index;
  fill_textures(textures_vertex);
  const size_t vertex_sampler_image_info_offset = image_index;
  fill_samplers(current_samplers_vertex_);
  const size_t pixel_texture_image_info_offset = image_index;
  if (textures_pixel) {
    fill_textures(*textures_pixel);
  }
  const size_t pixel_sampler_image_info_offset = image_index;
  fill_samplers(current_samplers_pixel_);
  assert_true(image_index == image_count);

  // Write the new descriptor sets.

  // Consecutive bindings updated via a single VkWriteDescriptorSet must have
  // identical stage flags, but for the constants they vary. Plus vertex and
  // pixel texture images and samplers.
  std::array<VkWriteDescriptorSet,
             SpirvShaderTranslator::kConstantBufferCount + 2 * 2>
      write_descriptor_sets;
  uint32_t write_descriptor_set_count = 0;
  uint32_t write_descriptor_set_bits = 0;
  assert_not_zero(
      current_graphics_descriptor_set_values_up_to_date_ &
      (UINT32_C(1)
       << SpirvShaderTranslator::kDescriptorSetSharedMemoryAndEdram));
  // Look up exactly the views and samplers requested by this draw. Always do
  // the resource lookups above so their usage is tracked even on a cache hit.
  const bool reuse_texture_descriptor_sets =
      cvars::vulkan_reuse_texture_descriptor_sets;
  const uint64_t texture_descriptor_submission = GetCurrentSubmission();
  const auto texture_bindings = [&](uint32_t stage) {
    return TextureDescriptorCache::Bindings{
        texture_descriptor_submission,
        frame_current_,
        stage ? active_pipeline_layout->descriptor_set_layout_textures_pixel_ref()
              : active_pipeline_layout
                    ->descriptor_set_layout_textures_vertex_ref(),
        stage ? texture_count_pixel : texture_count_vertex,
        stage ? sampler_count_pixel : sampler_count_vertex,
        descriptor_write_image_info_.data() +
            (stage ? pixel_texture_image_info_offset
                   : vertex_texture_image_info_offset)};
  };
  if (reuse_texture_descriptor_sets) {
    for (uint32_t stage = 0; stage < 2; ++stage) {
      bool& write_stage_textures =
          stage ? write_pixel_textures : write_vertex_textures;
      if (!write_stage_textures) {
        continue;
      }
      VkDescriptorSet reused =
          texture_descriptor_cache_[stage].Find(texture_bindings(stage));
      if (reused == VK_NULL_HANDLE) {
        continue;
      }
      const uint32_t descriptor_set_index =
          stage ? uint32_t(SpirvShaderTranslator::kDescriptorSetTexturesPixel)
                : uint32_t(SpirvShaderTranslator::kDescriptorSetTexturesVertex);
      const uint32_t descriptor_set_bit = UINT32_C(1) << descriptor_set_index;
      if (current_graphics_descriptor_sets_[descriptor_set_index] == reused) {
        // Still bound with a compatible layout - no need to rebind either.
        current_graphics_descriptor_sets_bound_up_to_date_ |=
            graphics_bound_before & descriptor_set_bit;
        current_compute_descriptor_sets_bound_up_to_date_ |=
            compute_bound_before & descriptor_set_bit;
      } else {
        ++DeferredCommandBuffer::work_stats().texture_sets_revisited;
      }
      current_graphics_descriptor_sets_[descriptor_set_index] = reused;
      write_descriptor_set_bits |= descriptor_set_bit;
      write_stage_textures = false;
    }
  }
  // Constant buffers.
  if (!(current_graphics_descriptor_set_values_up_to_date_ &
        (UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetConstants)) &&
      constants_dynamic_offsets_) {
    // Usually the same cached set as for the previous draw - only the dynamic
    // offsets change. The bound bit for the constants set is already cleared
    // (the values bit is clear), so it's rebound with the new offsets below.
    VkDescriptorSet constants_descriptor_set =
        GetConstantsDynamicDescriptorSet();
    if (constants_descriptor_set == VK_NULL_HANDLE) {
      return false;
    }
    write_descriptor_set_bits |=
        UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetConstants;
    current_graphics_descriptor_sets_
        [SpirvShaderTranslator::kDescriptorSetConstants] =
            constants_descriptor_set;
  } else if (!(current_graphics_descriptor_set_values_up_to_date_ &
               (UINT32_C(1)
                << SpirvShaderTranslator::kDescriptorSetConstants))) {
    VkDescriptorSet constants_descriptor_set;
    if (!constants_transient_descriptors_free_.empty()) {
      constants_descriptor_set = constants_transient_descriptors_free_.back();
      constants_transient_descriptors_free_.pop_back();
    } else {
      VkDescriptorPoolSize constants_descriptor_count;
      constants_descriptor_count.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
      constants_descriptor_count.descriptorCount =
          SpirvShaderTranslator::kConstantBufferCount;
      constants_descriptor_set =
          transient_descriptor_allocator_uniform_buffer_.Allocate(
              descriptor_set_layout_constants_, &constants_descriptor_count, 1);
      if (constants_descriptor_set == VK_NULL_HANDLE) {
        return false;
      }
    }
    constants_transient_descriptors_used_.emplace_back(
        frame_current_, constants_descriptor_set);
    // Consecutive bindings updated via a single VkWriteDescriptorSet must have
    // identical stage flags, but for the constants they vary.
    for (uint32_t i = 0; i < SpirvShaderTranslator::kConstantBufferCount; ++i) {
      VkWriteDescriptorSet& write_constants =
          write_descriptor_sets[write_descriptor_set_count++];
      write_constants.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      write_constants.pNext = nullptr;
      write_constants.dstSet = constants_descriptor_set;
      write_constants.dstBinding = i;
      write_constants.dstArrayElement = 0;
      write_constants.descriptorCount = 1;
      write_constants.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
      write_constants.pImageInfo = nullptr;
      write_constants.pBufferInfo = &current_constant_buffer_infos_[i];
      write_constants.pTexelBufferView = nullptr;
    }
    write_descriptor_set_bits |=
        UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetConstants;
    current_graphics_descriptor_sets_
        [SpirvShaderTranslator::kDescriptorSetConstants] =
            constants_descriptor_set;
  }
  // Vertex shader textures and samplers.
  if (write_vertex_textures) {
    VkWriteDescriptorSet* write_textures =
        write_descriptor_sets.data() + write_descriptor_set_count;
    uint32_t texture_descriptor_set_write_count = WriteTransientTextureBindings(
        true, texture_count_vertex, sampler_count_vertex,
        active_pipeline_layout->descriptor_set_layout_textures_vertex_ref(),
        descriptor_write_image_info_.data() + vertex_texture_image_info_offset,
        descriptor_write_image_info_.data() + vertex_sampler_image_info_offset,
        write_textures);
    if (!texture_descriptor_set_write_count) {
      return false;
    }
    write_descriptor_set_count += texture_descriptor_set_write_count;
    write_descriptor_set_bits |=
        UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesVertex;
    current_graphics_descriptor_sets_
        [SpirvShaderTranslator::kDescriptorSetTexturesVertex] =
            write_textures[0].dstSet;
  }
  // Pixel shader textures and samplers.
  if (write_pixel_textures) {
    VkWriteDescriptorSet* write_textures =
        write_descriptor_sets.data() + write_descriptor_set_count;
    uint32_t texture_descriptor_set_write_count = WriteTransientTextureBindings(
        false, texture_count_pixel, sampler_count_pixel,
        active_pipeline_layout->descriptor_set_layout_textures_pixel_ref(),
        descriptor_write_image_info_.data() + pixel_texture_image_info_offset,
        descriptor_write_image_info_.data() + pixel_sampler_image_info_offset,
        write_textures);
    if (!texture_descriptor_set_write_count) {
      return false;
    }
    write_descriptor_set_count += texture_descriptor_set_write_count;
    write_descriptor_set_bits |=
        UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesPixel;
    current_graphics_descriptor_sets_
        [SpirvShaderTranslator::kDescriptorSetTexturesPixel] =
            write_textures[0].dstSet;
  }
  // Write.
  if (write_descriptor_set_count) {
    dfn.vkUpdateDescriptorSets(device, write_descriptor_set_count,
                               write_descriptor_sets.data(), 0, nullptr);
  }
  // Publish only after both stages were allocated and updated successfully.
  // If a later allocation fails, no unwritten set may be reused on retry.
  if (write_vertex_textures || write_pixel_textures) {
    DeferredCommandBuffer::work_stats().texture_sets_written +=
        uint32_t(write_vertex_textures) + uint32_t(write_pixel_textures);
    if (reuse_texture_descriptor_sets) {
      if (write_vertex_textures) {
        texture_descriptor_cache_[0].Insert(
            texture_bindings(0),
            current_graphics_descriptor_sets_
                [SpirvShaderTranslator::kDescriptorSetTexturesVertex]);
      }
      if (write_pixel_textures) {
        texture_descriptor_cache_[1].Insert(
            texture_bindings(1),
            current_graphics_descriptor_sets_
                [SpirvShaderTranslator::kDescriptorSetTexturesPixel]);
      }
    }
  }
  // Only make valid if all descriptor sets have been allocated and written
  // successfully.
  current_graphics_descriptor_set_values_up_to_date_ |=
      write_descriptor_set_bits;

  // Bind the new descriptor sets.
  uint32_t descriptor_sets_needed =
      (UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetCount) - 1;
  if (!texture_count_vertex && !sampler_count_vertex) {
    descriptor_sets_needed &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesVertex);
  }
  if (!texture_count_pixel && !sampler_count_pixel) {
    descriptor_sets_needed &=
        ~(UINT32_C(1) << SpirvShaderTranslator::kDescriptorSetTexturesPixel);
  }
  uint32_t descriptor_sets_remaining =
      descriptor_sets_needed & ~active_descriptor_sets_bound_up_to_date;
  uint32_t descriptor_set_index;
  while (
      xe::bit_scan_forward(descriptor_sets_remaining, &descriptor_set_index)) {
    uint32_t descriptor_set_mask_tzcnt =
        xe::tzcnt(~(descriptor_sets_remaining |
                    ((UINT32_C(1) << descriptor_set_index) - 1)));
    // Dynamic offsets for every dynamic descriptor in the bound range - in
    // binding order of the constants set, the only set with them.
    uint32_t dynamic_offset_count = 0;
    uint32_t dynamic_offsets[SpirvShaderTranslator::kConstantBufferCount];
    if (constants_dynamic_offsets_ &&
        uint32_t(SpirvShaderTranslator::kDescriptorSetConstants) >=
            descriptor_set_index &&
        uint32_t(SpirvShaderTranslator::kDescriptorSetConstants) <
            descriptor_set_mask_tzcnt) {
      for (uint32_t i = 0; i < SpirvShaderTranslator::kConstantBufferCount;
           ++i) {
        dynamic_offsets[i] = uint32_t(current_constant_buffer_infos_[i].offset);
      }
      dynamic_offset_count = SpirvShaderTranslator::kConstantBufferCount;
    }
    deferred_command_buffer_.CmdVkBindDescriptorSets(
        is_compute ? VK_PIPELINE_BIND_POINT_COMPUTE
                   : VK_PIPELINE_BIND_POINT_GRAPHICS,
        active_pipeline_layout->GetPipelineLayout(), descriptor_set_index,
        descriptor_set_mask_tzcnt - descriptor_set_index,
        current_graphics_descriptor_sets_ + descriptor_set_index,
        dynamic_offset_count, dynamic_offset_count ? dynamic_offsets : nullptr);
    if (descriptor_set_mask_tzcnt >= 32) {
      break;
    }
    descriptor_sets_remaining &=
        ~((UINT32_C(1) << descriptor_set_mask_tzcnt) - 1);
  }
  active_descriptor_sets_bound_up_to_date |= descriptor_sets_needed;

  return true;
}

uint32_t VulkanCommandProcessor::WriteTransientTextureBindings(
    bool is_vertex, uint32_t texture_count, uint32_t sampler_count,
    VkDescriptorSetLayout descriptor_set_layout,
    const VkDescriptorImageInfo* texture_image_info,
    const VkDescriptorImageInfo* sampler_image_info,
    VkWriteDescriptorSet* descriptor_set_writes_out) {
  assert_true(frame_open_);
  if (!texture_count && !sampler_count) {
    return 0;
  }
  TextureDescriptorSetLayoutKey texture_descriptor_set_layout_key;
  texture_descriptor_set_layout_key.texture_count = texture_count;
  texture_descriptor_set_layout_key.sampler_count = sampler_count;
  texture_descriptor_set_layout_key.is_vertex = uint32_t(is_vertex);
  VkDescriptorSet texture_descriptor_set;
  auto textures_free_it = texture_transient_descriptor_sets_free_.find(
      texture_descriptor_set_layout_key);
  if (textures_free_it != texture_transient_descriptor_sets_free_.end() &&
      !textures_free_it->second.empty()) {
    texture_descriptor_set = textures_free_it->second.back();
    textures_free_it->second.pop_back();
  } else {
    std::array<VkDescriptorPoolSize, 2> texture_descriptor_counts;
    uint32_t texture_descriptor_counts_count = 0;
    if (texture_count) {
      VkDescriptorPoolSize& texture_descriptor_count =
          texture_descriptor_counts[texture_descriptor_counts_count++];
      texture_descriptor_count.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
      texture_descriptor_count.descriptorCount = texture_count;
    }
    if (sampler_count) {
      VkDescriptorPoolSize& texture_descriptor_count =
          texture_descriptor_counts[texture_descriptor_counts_count++];
      texture_descriptor_count.type = VK_DESCRIPTOR_TYPE_SAMPLER;
      texture_descriptor_count.descriptorCount = sampler_count;
    }
    assert_not_zero(texture_descriptor_counts_count);
    texture_descriptor_set = transient_descriptor_allocator_textures_.Allocate(
        descriptor_set_layout, texture_descriptor_counts.data(),
        texture_descriptor_counts_count);
    if (texture_descriptor_set == VK_NULL_HANDLE) {
      return 0;
    }
  }
  UsedTextureTransientDescriptorSet& used_texture_descriptor_set =
      texture_transient_descriptor_sets_used_.emplace_back();
  used_texture_descriptor_set.frame = frame_current_;
  used_texture_descriptor_set.layout = texture_descriptor_set_layout_key;
  used_texture_descriptor_set.set = texture_descriptor_set;
  uint32_t descriptor_set_write_count = 0;
  if (texture_count) {
    VkWriteDescriptorSet& descriptor_set_write =
        descriptor_set_writes_out[descriptor_set_write_count++];
    descriptor_set_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    descriptor_set_write.pNext = nullptr;
    descriptor_set_write.dstSet = texture_descriptor_set;
    descriptor_set_write.dstBinding = 0;
    descriptor_set_write.dstArrayElement = 0;
    descriptor_set_write.descriptorCount = texture_count;
    descriptor_set_write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    descriptor_set_write.pImageInfo = texture_image_info;
    descriptor_set_write.pBufferInfo = nullptr;
    descriptor_set_write.pTexelBufferView = nullptr;
  }
  if (sampler_count) {
    VkWriteDescriptorSet& descriptor_set_write =
        descriptor_set_writes_out[descriptor_set_write_count++];
    descriptor_set_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    descriptor_set_write.pNext = nullptr;
    descriptor_set_write.dstSet = texture_descriptor_set;
    descriptor_set_write.dstBinding = texture_count;
    descriptor_set_write.dstArrayElement = 0;
    descriptor_set_write.descriptorCount = sampler_count;
    descriptor_set_write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    descriptor_set_write.pImageInfo = sampler_image_info;
    descriptor_set_write.pBufferInfo = nullptr;
    descriptor_set_write.pTexelBufferView = nullptr;
  }
  assert_not_zero(descriptor_set_write_count);
  return descriptor_set_write_count;
}

#define COMMAND_PROCESSOR VulkanCommandProcessor
#define XE_GPU_OVERRIDES_EVENT_WRITE_ZPD
#include "../pm4_command_processor_implement.h"
#undef XE_GPU_OVERRIDES_EVENT_WRITE_ZPD
#undef COMMAND_PROCESSOR
}  // namespace vulkan
}  // namespace gpu
}  // namespace xe
