/**
 * Native Windows Vulkan XeniOS Simulator for AYN Odin2 Portal (Adreno 740 @ 680 MHz).
 *
 * Runs XeniOS natively on Windows Vulkan (zero Android VM / gfxstream overhead)
 * with the exact Odin2 Portal GPU profile, full cross-architecture ARM64 .xes
 * checkpoint restore, SwapSummary/GpuWork/GpuTime/GpuCat/GpuXferSplit telemetry,
 * and optional real-time frame pacing (--odin_sim_pacing=true) matching the
 * physical Odin2 Portal's calibrated frame times.
 */

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "xenia/base/platform_win.h"
#include <timeapi.h>

#include "third_party/fmt/include/fmt/format.h"
#include "third_party/tomlplusplus/toml.hpp"
#include "xenia/apu/nop/nop_audio_system.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/main_win.h"
#include "xenia/base/string.h"
#include "xenia/config.h"
#include "xenia/emulator.h"
#include "xenia/gpu/vulkan/vulkan_command_processor.h"
#include "xenia/gpu/vulkan/vulkan_graphics_system.h"
#include "xenia/hid/input.h"
#include "xenia/hid/input_driver.h"
#include "xenia/ui/file_picker.h"
#include "xenia/ui/presenter.h"
#include "xenia/ui/surface_win.h"
#include "xenia/ui/window.h"
#include "xenia/ui/windowed_app_context.h"

DECLARE_bool(odin_sim_pacing);
DECLARE_double(odin_sim_clock_mhz);

// Storage/UI cvars normally defined in xenia_main.cc / emulator_window.cc.
DEFINE_bool(mount_scratch, false, "Enable scratch mount", "Storage");
DEFINE_bool(mount_cache, true, "Enable cache mount", "Storage");
DEFINE_path(achievement_sound_path, "",
            "Path to a sound file played when an achievement is unlocked.",
            "UI");

namespace xe {
namespace ui {
std::unique_ptr<FilePicker> FilePicker::Create() { return nullptr; }
}  // namespace ui
}  // namespace xe

extern "C" {
int ff_get_cpu_flags_x86(void) { return 0; }
size_t ff_get_cpu_max_align_x86(void) { return 8; }
void ff_mpadsp_init_x86(void*) {}
void ff_mpadsp_init_x86_tabs(void) {}
}

DEFINE_string(sim_target, "", "Path to Xbox 360 ISO, XEX, or ZAR to launch.",
              "Simulator");
DEFINE_string(sim_restore_xes, "",
              "Optional path to a .xes save-state checkpoint to restore "
              "automatically after the first rendered frames.",
              "Simulator");
DEFINE_int32(sim_restore_delay_ms, 1500,
             "Milliseconds after first refreshed swap before restoring "
             "--sim_restore_xes.",
             "Simulator");
DEFINE_string(sim_storage_root, "",
              "Storage root directory (defaults to ./win-sim-storage).",
              "Simulator");
DEFINE_string(sim_content_root, "",
              "Content root directory containing Xbox 360 profiles/saves.",
              "Simulator");
DEFINE_string(sim_cache_root, "",
              "Cache root directory (defaults to ./win-sim-cache).",
              "Simulator");
DEFINE_bool(sim_odin_profile, true,
            "Apply the calibrated Odin2 Portal (Adreno 740) Vulkan mirror "
            "profile as defaults (explicit CLI flags still override).",
            "Simulator");
DEFINE_int32(sim_auto_exit_seconds, 0,
             "If > 0, automatically flush logs and exit after this many "
             "seconds (measured after restore if --sim_restore_xes is set).",
             "Simulator");
DEFINE_bool(sim_headless, false,
            "Open the simulator window minimized/off-screen for unattended "
            "bulk runs.",
            "Simulator");
DEFINE_int32(sim_width, 1280, "Initial client window width.", "Simulator");
DEFINE_int32(sim_height, 720, "Initial client window height.", "Simulator");
DEFINE_string(sim_capture_ppm, "",
              "Optional path to save the latest GPU guest output frame as a "
              "binary PPM (P6) right before --sim_auto_exit_seconds exits.",
              "Simulator");
DEFINE_string(sim_capture_dir, "",
              "Optional directory to save timed GPU guest output frames "
              "(t<sec>s.ppm) at timestamps listed in --sim_capture_times_s.",
              "Simulator");
DEFINE_string(sim_capture_times_s, "",
              "Optional comma-separated post-restore timestamps in seconds "
              "(e.g. '15,30,45,58') to capture GPU guest output frames into "
              "--sim_capture_dir.",
              "Simulator");

namespace {

using xe::X_RESULT;
using xe::X_STATUS;

constexpr UINT kMsgPendingFunctions = WM_APP + 1;
constexpr UINT_PTR kTimerTitleUpdate = 1;

// ABI-compatible XInput structures (loaded dynamically to avoid header macro
// collisions with Xenia's X_INPUT_* enums).
struct RawXInputGamepad {
  uint16_t buttons;
  uint8_t left_trigger;
  uint8_t right_trigger;
  int16_t thumb_lx;
  int16_t thumb_ly;
  int16_t thumb_rx;
  int16_t thumb_ry;
};
struct RawXInputState {
  uint32_t packet_number;
  RawXInputGamepad gamepad;
};
struct RawXInputVibration {
  uint16_t left_motor_speed;
  uint16_t right_motor_speed;
};
using FnXInputGetState = DWORD(WINAPI*)(DWORD, RawXInputState*);
using FnXInputSetState = DWORD(WINAPI*)(DWORD, RawXInputVibration*);

class Win32SimInputDriver final : public xe::hid::InputDriver {
 public:
  explicit Win32SimInputDriver(xe::ui::Window* window, HWND hwnd)
      : InputDriver(window, 0), hwnd_(hwnd) {}
  ~Win32SimInputDriver() override {
    if (xinput_dll_) {
      FreeLibrary(xinput_dll_);
    }
  }

  xe::X_STATUS Setup() override {
    xinput_dll_ = LoadLibraryW(L"xinput1_4.dll");
    if (!xinput_dll_) {
      xinput_dll_ = LoadLibraryW(L"xinput9_1_0.dll");
    }
    if (xinput_dll_) {
      xinput_get_state_ = reinterpret_cast<FnXInputGetState>(
          GetProcAddress(xinput_dll_, "XInputGetState"));
      xinput_set_state_ = reinterpret_cast<FnXInputSetState>(
          GetProcAddress(xinput_dll_, "XInputSetState"));
    }
    return X_STATUS_SUCCESS;
  }

  xe::X_RESULT GetCapabilities(
      uint32_t user_index, uint32_t flags,
      xe::hid::X_INPUT_CAPABILITIES* out_caps) override {
    if (user_index >= 4) {
      return X_ERROR_DEVICE_NOT_CONNECTED;
    }
    if (user_index > 0) {
      RawXInputState state = {};
      if (!xinput_get_state_ ||
          xinput_get_state_(user_index, &state) != ERROR_SUCCESS) {
        return X_ERROR_DEVICE_NOT_CONNECTED;
      }
    }
    if (out_caps) {
      std::memset(out_caps, 0, sizeof(*out_caps));
      out_caps->type = xe::hid::XINPUT_DEVTYPE_GAMEPAD;
      out_caps->sub_type = xe::hid::XINPUT_DEVSUBTYPE_GAMEPAD;
      out_caps->flags = 0;
      out_caps->gamepad.buttons = 0xF3FF;
      out_caps->gamepad.left_trigger = 0xFF;
      out_caps->gamepad.right_trigger = 0xFF;
      out_caps->gamepad.thumb_lx = static_cast<int16_t>(0xFFC0);
      out_caps->gamepad.thumb_ly = static_cast<int16_t>(0xFFC0);
      out_caps->gamepad.thumb_rx = static_cast<int16_t>(0xFFC0);
      out_caps->gamepad.thumb_ry = static_cast<int16_t>(0xFFC0);
    }
    return X_ERROR_SUCCESS;
  }

  xe::X_RESULT GetState(uint32_t user_index,
                        xe::hid::X_INPUT_STATE* out_state) override {
    if (user_index >= 4 || !out_state) {
      return X_ERROR_DEVICE_NOT_CONNECTED;
    }
    std::memset(out_state, 0, sizeof(*out_state));

    if (xinput_get_state_) {
      RawXInputState xi = {};
      if (xinput_get_state_(user_index, &xi) == ERROR_SUCCESS) {
        out_state->packet_number = xi.packet_number;
        out_state->gamepad.buttons = xi.gamepad.buttons;
        out_state->gamepad.left_trigger = xi.gamepad.left_trigger;
        out_state->gamepad.right_trigger = xi.gamepad.right_trigger;
        out_state->gamepad.thumb_lx = xi.gamepad.thumb_lx;
        out_state->gamepad.thumb_ly = xi.gamepad.thumb_ly;
        out_state->gamepad.thumb_rx = xi.gamepad.thumb_rx;
        out_state->gamepad.thumb_ry = xi.gamepad.thumb_ry;
        return X_ERROR_SUCCESS;
      }
    }

    // Keep player 0 connected with lightweight keyboard bindings when focused.
    if (user_index != 0) {
      return X_ERROR_DEVICE_NOT_CONNECTED;
    }
    uint16_t buttons = 0;
    int16_t lx = 0, ly = 0, rx = 0, ry = 0;
    uint8_t lt = 0, rt = 0;
    if (hwnd_ && GetForegroundWindow() == hwnd_) {
      auto down = [](int vk) { return (GetAsyncKeyState(vk) & 0x8000) != 0; };
      if (down(VK_UP)) buttons |= xe::hid::X_INPUT_GAMEPAD_DPAD_UP;
      if (down(VK_DOWN)) buttons |= xe::hid::X_INPUT_GAMEPAD_DPAD_DOWN;
      if (down(VK_LEFT)) buttons |= xe::hid::X_INPUT_GAMEPAD_DPAD_LEFT;
      if (down(VK_RIGHT)) buttons |= xe::hid::X_INPUT_GAMEPAD_DPAD_RIGHT;
      if (down(VK_RETURN)) buttons |= xe::hid::X_INPUT_GAMEPAD_START;
      if (down(VK_BACK)) buttons |= xe::hid::X_INPUT_GAMEPAD_BACK;
      if (down(VK_SPACE)) buttons |= xe::hid::X_INPUT_GAMEPAD_A;
      if (down('C')) buttons |= xe::hid::X_INPUT_GAMEPAD_B;
      if (down('R') || down('E')) buttons |= xe::hid::X_INPUT_GAMEPAD_X;
      if (down('Q')) buttons |= xe::hid::X_INPUT_GAMEPAD_Y;
      if (down('Z')) buttons |= xe::hid::X_INPUT_GAMEPAD_LEFT_SHOULDER;
      if (down('X')) buttons |= xe::hid::X_INPUT_GAMEPAD_RIGHT_SHOULDER;
      if (down('W')) ly = 32767;
      if (down('S')) ly = -32767;
      if (down('A')) lx = -32767;
      if (down('D')) lx = 32767;
      if (down('J')) rx = -24000;
      if (down('L')) rx = 24000;
      if (down('I')) ry = 24000;
      if (down('K')) ry = -24000;
      if (down(VK_LSHIFT)) lt = 255;
      if (down(VK_RSHIFT) || down('F')) rt = 255;
    }
    out_state->packet_number = ++packet_number_;
    out_state->gamepad.buttons = buttons;
    out_state->gamepad.left_trigger = lt;
    out_state->gamepad.right_trigger = rt;
    out_state->gamepad.thumb_lx = lx;
    out_state->gamepad.thumb_ly = ly;
    out_state->gamepad.thumb_rx = rx;
    out_state->gamepad.thumb_ry = ry;
    return X_ERROR_SUCCESS;
  }

  xe::X_RESULT SetState(uint32_t user_index,
                        xe::hid::X_INPUT_VIBRATION* vibration) override {
    if (user_index >= 4) {
      return X_ERROR_DEVICE_NOT_CONNECTED;
    }
    if (xinput_set_state_ && vibration) {
      RawXInputVibration v = {vibration->left_motor_speed,
                              vibration->right_motor_speed};
      xinput_set_state_(user_index, &v);
    }
    return X_ERROR_SUCCESS;
  }

  xe::X_RESULT GetKeystroke(
      uint32_t user_index, uint32_t flags,
      xe::hid::X_INPUT_KEYSTROKE* out_keystroke) override {
    return X_ERROR_EMPTY;
  }

  xe::hid::InputType GetInputType() const override {
    return xe::hid::InputType::Controller;
  }

 private:
  HWND hwnd_ = nullptr;
  HMODULE xinput_dll_ = nullptr;
  FnXInputGetState xinput_get_state_ = nullptr;
  FnXInputSetState xinput_set_state_ = nullptr;
  uint32_t packet_number_ = 0;
};

class Win32AppContext final : public xe::ui::WindowedAppContext {
 public:
  Win32AppContext() : ui_thread_win_id_(GetCurrentThreadId()) {}
  ~Win32AppContext() override = default;

  void RunMessageLoop() {
    MSG msg = {};
    while (!HasQuitFromUIThread()) {
      BOOL res = GetMessageW(&msg, nullptr, 0, 0);
      if (res <= 0) {
        break;
      }
      if (msg.hwnd == nullptr && msg.message == kMsgPendingFunctions) {
        ExecutePendingFunctionsFromUIThread();
        continue;
      }
      TranslateMessage(&msg);
      DispatchMessageW(&msg);
      ExecutePendingFunctionsFromUIThread();
    }
  }

 protected:
  void NotifyUILoopOfPendingFunctions() override {
    PostThreadMessageW(ui_thread_win_id_, kMsgPendingFunctions, 0, 0);
  }

  void PlatformQuitFromUIThread() override { PostQuitMessage(0); }

 private:
  DWORD ui_thread_win_id_;
};

class Win32SimWindow final : public xe::ui::Window {
 public:
  Win32SimWindow(xe::ui::WindowedAppContext& app_context,
                 const std::string_view title, uint32_t width, uint32_t height,
                 bool headless)
      : Window(app_context, title, width, height),
        hinstance_(GetModuleHandleW(nullptr)),
        headless_(headless) {}

  ~Win32SimWindow() override {
    EnterDestructor();
    if (hwnd_) {
      KillTimer(hwnd_, kTimerTitleUpdate);
      DestroyWindow(hwnd_);
      hwnd_ = nullptr;
    }
  }

  HWND hwnd() const { return hwnd_; }

  void SetStatusSuffix(const std::string& suffix) {
    status_suffix_ = suffix;
    UpdateWindowTitleText();
  }

  void UpdateWindowTitleText() {
    if (!hwnd_) {
      return;
    }
    auto stats = xe::gpu::vulkan::VulkanCommandProcessor::GetOdinSimLiveStats();
    std::string title;
    if (stats.total_swaps > 2) {
      title = fmt::format(
          "XeniOS Odin2 Portal Sim | Live: {:.1f} FPS | Odin2 Est: {:.1f} FPS "
          "({:.1f} ms @ {:.0f} MHz) | Pacing [F9]: {} | G:{:.0f} T:{:.0f} "
          "D:{:.0f} Disp:{:.0f} Copy:{:.0f}{}",
          stats.live_swap_fps, stats.predicted_odin_fps,
          stats.predicted_odin_gpu_ms, cvars::odin_sim_clock_mhz,
          cvars::odin_sim_pacing ? "ON" : "OFF", stats.guest_passes,
          stats.transfer_passes, stats.guest_draws, stats.dispatches,
          stats.copies, status_suffix_);
    } else {
      title = fmt::format("XeniOS Odin2 Portal Sim | Starting... | Pacing [F9]: {}{}",
                          cvars::odin_sim_pacing ? "ON" : "OFF", status_suffix_);
    }
    std::u16string wtitle = xe::to_utf16(title);
    SetWindowTextW(hwnd_, reinterpret_cast<const wchar_t*>(wtitle.c_str()));
  }

 protected:
  uint32_t GetLatestDpiImpl() const override { return 96; }

  bool OpenImpl() override {
    static bool class_registered = false;
    static const wchar_t* kClassName = L"XeniOSOdinSimWinClass";
    if (!class_registered) {
      WNDCLASSEXW wc = {};
      wc.cbSize = sizeof(wc);
      wc.style = CS_HREDRAW | CS_VREDRAW | CS_OWNDC;
      wc.lpfnWndProc = &Win32SimWindow::StaticWndProc;
      wc.hInstance = hinstance_;
      wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
      wc.hbrBackground = reinterpret_cast<HBRUSH>(GetStockObject(BLACK_BRUSH));
      wc.lpszClassName = kClassName;
      if (!RegisterClassExW(&wc)) {
        return false;
      }
      class_registered = true;
    }

    DWORD style = WS_OVERLAPPEDWINDOW;
    RECT rc = {0, 0, static_cast<LONG>(GetDesiredLogicalWidth()),
               static_cast<LONG>(GetDesiredLogicalHeight())};
    AdjustWindowRectEx(&rc, style, FALSE, 0);
    int win_w = rc.right - rc.left;
    int win_h = rc.bottom - rc.top;
    int screen_w = GetSystemMetrics(SM_CXSCREEN);
    int screen_h = GetSystemMetrics(SM_CYSCREEN);
    int pos_x = headless_ ? -32000 : std::max(40, (screen_w - win_w) / 2);
    int pos_y = headless_ ? -32000 : std::max(40, (screen_h - win_h) / 2);

    std::u16string wtitle = xe::to_utf16(GetTitle());
    hwnd_ = CreateWindowExW(
        0, kClassName, reinterpret_cast<const wchar_t*>(wtitle.c_str()), style,
        pos_x, pos_y, win_w, win_h, nullptr, nullptr, hinstance_, this);
    if (!hwnd_) {
      return false;
    }

    ShowWindow(hwnd_, headless_ ? SW_SHOWMINNOACTIVE : SW_SHOWNORMAL);
    UpdateWindow(hwnd_);
    SetTimer(hwnd_, kTimerTitleUpdate, 500, nullptr);

    RECT client_rc = {};
    GetClientRect(hwnd_, &client_rc);
    WindowDestructionReceiver receiver(this);
    OnActualSizeUpdate(
        static_cast<uint32_t>(std::max<LONG>(1, client_rc.right - client_rc.left)),
        static_cast<uint32_t>(std::max<LONG>(1, client_rc.bottom - client_rc.top)),
        receiver);
    if (!headless_) {
      OnFocusUpdate(true, receiver);
    }
    return true;
  }

  void RequestCloseImpl() override {
    if (hwnd_) {
      PostMessageW(hwnd_, WM_CLOSE, 0, 0);
    }
  }

  void ApplyNewTitle() override {
    if (hwnd_) {
      std::u16string wtitle = xe::to_utf16(GetTitle());
      SetWindowTextW(hwnd_, reinterpret_cast<const wchar_t*>(wtitle.c_str()));
    }
  }

  std::unique_ptr<xe::ui::Surface> CreateSurfaceImpl(
      xe::ui::Surface::TypeFlags allowed_types) override {
    if (!hwnd_ ||
        !(allowed_types & xe::ui::Surface::kTypeFlag_Win32Hwnd)) {
      return nullptr;
    }
    return std::make_unique<xe::ui::Win32HwndSurface>(hinstance_, hwnd_);
  }

  void RequestPaintImpl() override {
    if (hwnd_) {
      InvalidateRect(hwnd_, nullptr, FALSE);
    }
  }

 private:
  static LRESULT CALLBACK StaticWndProc(HWND hwnd, UINT msg, WPARAM wparam,
                                        LPARAM lparam) {
    Win32SimWindow* self = nullptr;
    if (msg == WM_NCCREATE) {
      auto* cs = reinterpret_cast<CREATESTRUCTW*>(lparam);
      self = reinterpret_cast<Win32SimWindow*>(cs->lpCreateParams);
      SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
    } else {
      self = reinterpret_cast<Win32SimWindow*>(
          GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    }
    if (self) {
      return self->WndProc(hwnd, msg, wparam, lparam);
    }
    return DefWindowProcW(hwnd, msg, wparam, lparam);
  }

  LRESULT WndProc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    switch (msg) {
      case WM_ERASEBKGND:
        return 1;
      case WM_PAINT: {
        PAINTSTRUCT ps;
        BeginPaint(hwnd, &ps);
        OnPaint(true);
        EndPaint(hwnd, &ps);
        return 0;
      }
      case WM_SIZE: {
        if (wparam != SIZE_MINIMIZED) {
          uint32_t w = LOWORD(lparam);
          uint32_t h = HIWORD(lparam);
          if (w > 0 && h > 0) {
            WindowDestructionReceiver receiver(this);
            OnActualSizeUpdate(w, h, receiver);
            if (!receiver.IsWindowDestroyedOrClosed()) {
              OnSurfaceChanged(true);
            }
          }
        }
        return 0;
      }
      case WM_TIMER: {
        if (wparam == kTimerTitleUpdate) {
          UpdateWindowTitleText();
          return 0;
        }
        break;
      }
      case WM_KEYDOWN: {
        if (wparam == VK_F9) {
          cvars::odin_sim_pacing = !cvars::odin_sim_pacing;
          XELOGI("OdinSim: toggled odin_sim_pacing={}",
                 cvars::odin_sim_pacing ? "true" : "false");
          UpdateWindowTitleText();
          return 0;
        }
        if (wparam == VK_ESCAPE) {
          PostMessageW(hwnd, WM_CLOSE, 0, 0);
          return 0;
        }
        break;
      }
      case WM_CLOSE: {
        WindowDestructionReceiver receiver(this);
        OnBeforeClose(receiver);
        if (!receiver.IsWindowDestroyed()) {
          KillTimer(hwnd, kTimerTitleUpdate);
          DestroyWindow(hwnd);
          hwnd_ = nullptr;
          OnAfterClose();
        }
        app_context().QuitFromUIThread();
        return 0;
      }
      case WM_DESTROY: {
        hwnd_ = nullptr;
        return 0;
      }
    }
    return DefWindowProcW(hwnd, msg, wparam, lparam);
  }

  HINSTANCE hinstance_ = nullptr;
  HWND hwnd_ = nullptr;
  bool headless_ = false;
  std::string status_suffix_;
};

// Apply Odin2 Portal Adreno 740 Vulkan mirror settings via config layer so
// explicit command-line flags always take precedence.
void ApplyOdin2PortalDefaults() {
  if (!cvar::ConfigVars) {
    return;
  }
  const char* kProfileToml = R"(
render_target_path_vulkan = "fbo"
vulkan_dynamic_rendering = false
vulkan_sparse_shared_memory = false
tiled_shared_memory = true
native_2x_msaa = true
readback_resolve = "fast"
readback_resolve_max_kb = 256
readback_resolve_defer_min_kb = 16
readback_resolve_deferred = true
readback_resolve_adaptive_gpu_copy = true
clear_memory_page_state = true
mmio_watch_fault_callback_first = true
mount_cache = false
readback_memexport = false
readback_memexport_fast = false
async_shader_compilation = true
vulkan_pipeline_creation_threads = 1
texture_cache_memory_limit_soft = 384
texture_cache_memory_limit_soft_lifetime = 10
texture_cache_memory_limit_hard = 640
texture_cache_memory_limit_render_to_texture = 64
vulkan_render_target_memory_limit_mb = 512
vulkan_memory_limit_mb = 3328
vulkan_texture_memory_limit_mb = 1024
vulkan_gpu_timing = true
vulkan_shrink_render_area = true
vulkan_shrink_render_area_viewport = true
vulkan_transfer_in_draw_pass = false
vulkan_render_pass_load_elision = true
vulkan_clear_draw_load_elision = true
vulkan_transfer_skip_overwritten_by_clear_draw = true
vulkan_transfer_skip_overwritten_depth_clear_color_src = true
vulkan_fast_clear_msaa_depth_alias = true
vulkan_defer_resolve_clears = true
vulkan_reuse_texture_descriptor_sets = true
vulkan_dynamic_constant_buffers = true
vulkan_coarse_shading = 12
vulkan_rgba16_fixed_float_fallback = true
vulkan_shared_memory_texel_buffer = true
vulkan_hoist_shared_memory_uploads = true
vulkan_cache_verified_uploads = true
vulkan_shared_memory_hazard_barriers = true
vulkan_shared_memory_skip_waw_barriers = true
vulkan_direct_rt_to_texture_resolve = true
vulkan_direct_rt_to_texture_resolve_skip_shared_memory = true
vulkan_direct_rt_to_texture_resolve_skip_allow_overlap = true
vulkan_direct_rt_to_texture_resolve_skip_stale_limit = 2
vulkan_direct_rt_to_texture_blit_resolve = true
vulkan_direct_rt_to_texture_blit_depth = true
vulkan_direct_rt_to_texture_blit_extended = 31
vulkan_memexport_rasterizer_discard = true
vulkan_memexport_skip_point_expansion = true
vulkan_robust_buffer_access = false
rt_transfer_skip_clean_copy = true
vulkan_skip_zero_stencil_transfers = true
depth_transfer_not_equal_test = true
spirv_disable_float_controls = true
spirv_shared_memory_batched_fetch = true
spirv_guest_zero_multiply_fast = true
spirv_fast_finite_zero_multiply = true
spirv_reduce_transcendental_precision = false
spirv_specialize_texture_sign = true
spirv_memexport_function = true
spirv_specialize_memexport = true
spirv_scalar_registers = true
vulkan_precise_interpolation = false
store_shaders = true
halo_android_diagnostics = true
halo_android_gpu_summary_ms = 5000
framerate_limit = 60
log_level = 2
)";
  toml::table tbl = toml::parse(kProfileToml);
  for (const auto& [key, node] : tbl) {
    std::string name(key.str());
    auto it = cvar::ConfigVars->find(name);
    if (it != cvar::ConfigVars->end()) {
      it->second->LoadConfigValue(&node);
    }
  }
}

void AutoSelectProfileForSlot0(const std::filesystem::path& content_root) {
  if (!cvar::ConfigVars) {
    return;
  }
  auto it = cvar::ConfigVars->find("logged_profile_slot_0_xuid");
  if (it == cvar::ConfigVars->end()) {
    return;
  }
  // Respect explicit CLI override or already-configured profile.
  std::string current = it->second->config_value();
  if (!current.empty() && current != "\"\"") {
    return;
  }
  std::error_code ec;
  if (!std::filesystem::exists(content_root, ec)) {
    return;
  }
  for (const auto& entry : std::filesystem::directory_iterator(content_root, ec)) {
    if (!entry.is_directory(ec)) {
      continue;
    }
    std::string name = entry.path().filename().string();
    if (name.size() != 16 || name == "0000000000000000") {
      continue;
    }
    bool all_hex = true;
    for (char c : name) {
      if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
            (c >= 'A' && c <= 'F'))) {
        all_hex = false;
        break;
      }
    }
    if (!all_hex) {
      continue;
    }
    toml::table tbl = toml::parse(
        fmt::format("logged_profile_slot_0_xuid = \"{}\"", name));
    if (auto* node = tbl.get("logged_profile_slot_0_xuid")) {
      it->second->LoadConfigValue(node);
      XELOGI("OdinSim: Auto-signing profile '{}' into slot 0", name);
    }
    break;
  }
}

}  // namespace

int main(int argc, char** argv) {
  (void)argc;
  (void)argv;
  timeBeginPeriod(1);
  // Prevent Windows 11 EcoQoS / timer coalescing from throttling minimized
  // (--sim_headless) simulator runs to 15.6 ms timer ticks (~24 FPS instead of
  // 30 FPS).
  {
    PROCESS_POWER_THROTTLING_STATE power_throttling = {};
    power_throttling.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    power_throttling.ControlMask =
        PROCESS_POWER_THROTTLING_EXECUTION_SPEED |
        PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
    power_throttling.StateMask = 0;
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling,
                          &power_throttling, sizeof(power_throttling));
  }

  std::vector<std::string> args;
  xe::ParseWin32LaunchArguments(false, "[target]", {"sim_target"}, &args);

  if (cvars::sim_odin_profile) {
    ApplyOdin2PortalDefaults();
  }

  xe::InitializeWin32App("odin_sim_win", true);

  std::filesystem::path target_path = xe::to_path(cvars::sim_target);
  if (target_path.empty()) {
    XELOGE("OdinSim: No target specified. Pass --sim_target=<path-to-iso-or-xex>");
    xe::FlushLog();
    timeEndPeriod(1);
    return 2;
  }
  if (!std::filesystem::exists(target_path)) {
    XELOGE("OdinSim: Target does not exist: {}", xe::path_to_utf8(target_path));
    xe::FlushLog();
    timeEndPeriod(1);
    return 2;
  }

  std::filesystem::path storage_root =
      cvars::sim_storage_root.empty()
          ? (std::filesystem::current_path() / "win-sim-storage")
          : xe::to_path(cvars::sim_storage_root);
  std::filesystem::path content_root =
      cvars::sim_content_root.empty() ? (storage_root / "content")
                                      : xe::to_path(cvars::sim_content_root);
  std::filesystem::path cache_root =
      cvars::sim_cache_root.empty() ? (storage_root / "cache")
                                    : xe::to_path(cvars::sim_cache_root);
  std::error_code ec;
  std::filesystem::create_directories(storage_root, ec);
  std::filesystem::create_directories(content_root, ec);
  std::filesystem::create_directories(cache_root, ec);

  AutoSelectProfileForSlot0(content_root);

  XELOGI(
      "OdinSim: Starting native Windows Vulkan simulator target='{}' "
      "content_root='{}' odin_profile={} pacing={} clock_mhz={:.0f} "
      "restore_xes='{}' auto_exit_s={}",
      xe::path_to_utf8(target_path), xe::path_to_utf8(content_root),
      cvars::sim_odin_profile, cvars::odin_sim_pacing,
      cvars::odin_sim_clock_mhz, cvars::sim_restore_xes,
      cvars::sim_auto_exit_seconds);

  Win32AppContext app_context;
  auto window = std::make_unique<Win32SimWindow>(
      app_context, "XeniOS Odin2 Portal Sim",
      static_cast<uint32_t>(std::max(320, cvars::sim_width)),
      static_cast<uint32_t>(std::max(240, cvars::sim_height)),
      cvars::sim_headless);
  if (!window->Open()) {
    XELOGE("OdinSim: Failed to open Win32 window.");
    xe::FlushLog();
    timeEndPeriod(1);
    return 3;
  }

  auto emulator = std::make_unique<xe::Emulator>(
      target_path, storage_root, content_root, cache_root);

  HWND hwnd = window->hwnd();
  xe::X_STATUS setup_status = emulator->Setup(
      window.get(), nullptr, true,
      [](xe::cpu::Processor* processor) {
        return xe::apu::nop::NopAudioSystem::Create(processor);
      },
      []() -> std::unique_ptr<xe::gpu::GraphicsSystem> {
        return std::make_unique<xe::gpu::vulkan::VulkanGraphicsSystem>();
      },
      [hwnd](xe::ui::Window* w) {
        std::vector<std::unique_ptr<xe::hid::InputDriver>> drivers;
        auto driver = std::make_unique<Win32SimInputDriver>(w, hwnd);
        if (XSUCCEEDED(driver->Setup())) {
          drivers.push_back(std::move(driver));
        }
        return drivers;
      });
  if (XFAILED(setup_status)) {
    XELOGE("OdinSim: Emulator::Setup failed: {:08X}", setup_status);
    xe::FlushLog();
    timeEndPeriod(1);
    return 4;
  }

  if (auto* gs = emulator->graphics_system()) {
    if (auto* presenter = gs->presenter()) {
      window->SetPresenter(presenter);
    }
  }

  std::atomic<bool> stop_worker{false};
  std::atomic<int> exit_code{0};
  std::thread runner([&]() {
    xe::X_STATUS launch_status = emulator->LaunchPath(target_path);
    if (XFAILED(launch_status)) {
      XELOGE("OdinSim: LaunchPath failed: {:08X}", launch_status);
      exit_code.store(5);
      app_context.RequestDeferredQuit();
      return;
    }

    // Optional automatic .xes checkpoint restore after first rendered frames.
    if (!cvars::sim_restore_xes.empty()) {
      std::filesystem::path xes_path = xe::to_path(cvars::sim_restore_xes);
      XELOGI("OdinSim: Waiting for initial guest swap before restoring '{}'",
             xe::path_to_utf8(xes_path));
      auto wait_start = std::chrono::steady_clock::now();
      while (!stop_worker.load()) {
        auto stats =
            xe::gpu::vulkan::VulkanCommandProcessor::GetOdinSimLiveStats();
        if (stats.total_refreshed >= 2) {
          break;
        }
        auto elapsed_s = std::chrono::duration_cast<std::chrono::seconds>(
                             std::chrono::steady_clock::now() - wait_start)
                             .count();
        if (elapsed_s >= 30) {
          XELOGW("OdinSim: Timed out waiting for initial swap; attempting restore anyway.");
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
      if (!stop_worker.load() && cvars::sim_restore_delay_ms > 0) {
        std::this_thread::sleep_for(
            std::chrono::milliseconds(cvars::sim_restore_delay_ms));
      }
      if (!stop_worker.load()) {
        auto t0 = std::chrono::steady_clock::now();
        std::string err;
        bool ok = emulator->RestoreFromFile(xes_path, &err);
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
        XELOGI("OdinSim: RestoreFromFile('{}') success={} elapsed_ms={} err='{}'",
               xe::path_to_utf8(xes_path), ok, ms, err);
        if (!ok) {
          exit_code.store(6);
          app_context.RequestDeferredQuit();
          return;
        }
        std::string xes_label = " | Slot: " + xes_path.filename().string();
        app_context.CallInUIThreadDeferred(
            [&window, xes_label]() { window->SetStatusSuffix(xes_label); });
      }
    }

    auto save_guest_ppm = [&](const std::filesystem::path& ppm_path) {
      auto* gs = emulator->graphics_system();
      auto* presenter = gs ? gs->presenter() : nullptr;
      xe::ui::RawImage image;
      if (presenter && presenter->CaptureGuestOutput(image) &&
          image.width > 0 && image.height > 0 && !image.data.empty()) {
        std::error_code mkdir_ec;
        if (ppm_path.has_parent_path()) {
          std::filesystem::create_directories(ppm_path.parent_path(), mkdir_ec);
        }
        FILE* fp = nullptr;
        if (_wfopen_s(&fp, ppm_path.c_str(), L"wb") == 0 && fp) {
          std::fprintf(fp, "P6\n%u %u\n255\n", image.width, image.height);
          std::vector<uint8_t> row_rgb(size_t(image.width) * 3);
          for (uint32_t y = 0; y < image.height; ++y) {
            const uint8_t* src = image.data.data() + size_t(y) * image.stride;
            for (uint32_t x = 0; x < image.width; ++x) {
              row_rgb[size_t(x) * 3 + 0] = src[size_t(x) * 4 + 0];
              row_rgb[size_t(x) * 3 + 1] = src[size_t(x) * 4 + 1];
              row_rgb[size_t(x) * 3 + 2] = src[size_t(x) * 4 + 2];
            }
            std::fwrite(row_rgb.data(), 1, row_rgb.size(), fp);
          }
          std::fclose(fp);
          XELOGI("OdinSim: Captured GPU frame {}x{} to '{}'", image.width,
                 image.height, xe::path_to_utf8(ppm_path));
        } else {
          XELOGW("OdinSim: Failed to open capture path '{}'",
                 xe::path_to_utf8(ppm_path));
        }
      } else {
        XELOGW("OdinSim: CaptureGuestOutput failed for '{}'.",
               xe::path_to_utf8(ppm_path));
      }
    };

    std::vector<int64_t> capture_times;
    if (!cvars::sim_capture_dir.empty() && !cvars::sim_capture_times_s.empty()) {
      const std::string& spec = cvars::sim_capture_times_s;
      size_t pos = 0;
      while (pos < spec.size()) {
        size_t comma = spec.find(',', pos);
        std::string tok = spec.substr(
            pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!tok.empty()) {
          int64_t sec = std::strtoll(tok.c_str(), nullptr, 10);
          if (sec > 0) {
            capture_times.push_back(sec);
          }
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
      }
    }
    size_t next_capture_idx = 0;

    if (cvars::sim_auto_exit_seconds > 0 || !capture_times.empty()) {
      auto start = std::chrono::steady_clock::now();
      while (!stop_worker.load()) {
        auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
                           std::chrono::steady_clock::now() - start)
                           .count();
        while (next_capture_idx < capture_times.size() &&
               elapsed >= capture_times[next_capture_idx]) {
          int64_t sec = capture_times[next_capture_idx++];
          std::filesystem::path p =
              xe::to_path(cvars::sim_capture_dir) /
              fmt::format("t{}s.ppm", sec);
          save_guest_ppm(p);
        }
        if (cvars::sim_auto_exit_seconds > 0 &&
            elapsed >= cvars::sim_auto_exit_seconds) {
          if (!cvars::sim_capture_ppm.empty()) {
            save_guest_ppm(xe::to_path(cvars::sim_capture_ppm));
          }
          XELOGI("OdinSim: Auto-exit reached after {}s; flushing logs.",
                 elapsed);
          xe::FlushLog();
          app_context.RequestDeferredQuit();
          return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }
    }
  });

  app_context.RunMessageLoop();
  stop_worker.store(true);
  if (runner.joinable()) {
    runner.join();
  }

  XELOGI("OdinSim: Shutting down cleanly.");
  xe::FlushLog();
  window->SetPresenter(nullptr);
  emulator->TerminateTitle();
  emulator->Shutdown();
  emulator.reset();
  window.reset();
  xe::ShutdownWin32App();
  timeEndPeriod(1);
  return exit_code.load();
}
