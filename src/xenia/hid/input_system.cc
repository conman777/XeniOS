/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2013 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/base/logging.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <sstream>

#include "xenia/hid/input_system.h"

#include "xenia/base/clock.h"
#include "xenia/base/profiling.h"
#include "xenia/hid/hid_flags.h"
#include "xenia/hid/input_driver.h"
#include "xenia/kernel/util/shim_utils.h"

#include "xenia/hid/skylander/skylander_emulated.h"
#ifdef XE_PLATFORM_WIN32
#include "xenia/hid/skylander/skylander_hardware.h"
#endif  // XE_PLATFORM_WIN32

namespace xe {
namespace hid {

DEFINE_bool(vibration, true, "Toggle controller vibration.", "HID");

DEFINE_double(left_stick_deadzone_percentage, 0.0,
              "Defines deadzone level for left stick. Allowed range [0.0-1.0].",
              "HID");
DEFINE_double(
    right_stick_deadzone_percentage, 0.0,
    "Defines deadzone level for right stick. Allowed range [0.0-1.0].", "HID");

DEFINE_string(
    input_replay_path, "",
    "Path to a predefined timedemo script or recorded .xein file to play on "
    "controller slot 0 (stepped by guest frame count).",
    "HID");
DEFINE_string(
    input_record_path, "",
    "Path to record controller slot 0 inputs (.xein) per guest frame.", "HID");
DEFINE_uint32(
    input_replay_warmup_frames, 0,
    "Extra guest frames of neutral input after savestate restore before "
    "starting input_replay_path.",
    "HID");
DEFINE_bool(input_replay_loop, false,
            "Loop input_replay_path indefinitely after completing.", "HID");

namespace {
std::atomic<uint64_t> g_hid_guest_frame_count{0};
std::atomic<InputSystem*> g_active_input_system{nullptr};
std::atomic<int64_t> g_active_replay_frame{-1};

int16_t FloatToStickAxis(float v) {
  v = std::clamp(v, -1.0f, 1.0f);
  long r = std::lround(v * (v < 0.0f ? 32768.0f : 32767.0f));
  return static_cast<int16_t>(std::clamp(r, -32768L, 32767L));
}

uint8_t ParseTriggerToken(const std::string& tok) {
  if (tok.find('.') != std::string::npos) {
    float f = std::strtof(tok.c_str(), nullptr);
    return static_cast<uint8_t>(
        std::clamp(std::lround(std::clamp(f, 0.0f, 1.0f) * 255.0f), 0L, 255L));
  }
  long v = std::strtol(tok.c_str(), nullptr, 0);
  return static_cast<uint8_t>(std::clamp(v, 0L, 255L));
}

uint16_t ParseButtonsToken(const std::string& raw) {
  if (raw.empty() || raw == "0" || raw == "NONE" || raw == "none") {
    return 0;
  }
  if (raw.size() > 2 && raw[0] == '0' && (raw[1] == 'x' || raw[1] == 'X')) {
    return static_cast<uint16_t>(std::strtoul(raw.c_str(), nullptr, 16));
  }
  uint16_t mask = 0;
  std::stringstream ss(raw);
  std::string item;
  while (std::getline(ss, item, '|')) {
    std::string up;
    up.reserve(item.size());
    for (char c : item) {
      up.push_back(
          static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
    }
    if (up == "A")
      mask |= X_INPUT_GAMEPAD_A;
    else if (up == "B")
      mask |= X_INPUT_GAMEPAD_B;
    else if (up == "X")
      mask |= X_INPUT_GAMEPAD_X;
    else if (up == "Y")
      mask |= X_INPUT_GAMEPAD_Y;
    else if (up == "LB")
      mask |= X_INPUT_GAMEPAD_LEFT_SHOULDER;
    else if (up == "RB")
      mask |= X_INPUT_GAMEPAD_RIGHT_SHOULDER;
    else if (up == "LS" || up == "L3")
      mask |= X_INPUT_GAMEPAD_LEFT_THUMB;
    else if (up == "RS" || up == "R3")
      mask |= X_INPUT_GAMEPAD_RIGHT_THUMB;
    else if (up == "START")
      mask |= X_INPUT_GAMEPAD_START;
    else if (up == "BACK")
      mask |= X_INPUT_GAMEPAD_BACK;
    else if (up == "GUIDE")
      mask |= X_INPUT_GAMEPAD_GUIDE;
    else if (up == "UP" || up == "DPAD_UP")
      mask |= X_INPUT_GAMEPAD_DPAD_UP;
    else if (up == "DOWN" || up == "DPAD_DOWN")
      mask |= X_INPUT_GAMEPAD_DPAD_DOWN;
    else if (up == "LEFT" || up == "DPAD_LEFT")
      mask |= X_INPUT_GAMEPAD_DPAD_LEFT;
    else if (up == "RIGHT" || up == "DPAD_RIGHT")
      mask |= X_INPUT_GAMEPAD_DPAD_RIGHT;
    else if (!up.empty() && up != "NONE") {
      mask |= static_cast<uint16_t>(std::strtoul(up.c_str(), nullptr, 0));
    }
  }
  return mask;
}
}  // namespace

InputSystem::InputSystem(xe::ui::Window* window) : window_(window) {
  skylander_portal_ = std::make_unique<SkylanderPortalEmulated>();

#ifdef XE_PLATFORM_WIN32
  skylander_portal_ = std::make_unique<SkylanderPortalLibusb>();
#endif  // XE_PLATFORM_WIN32
}

InputSystem::~InputSystem() {
  InputSystem* expected = this;
  g_active_input_system.compare_exchange_strong(expected, nullptr,
                                                std::memory_order_acq_rel);
  g_active_replay_frame.store(-1, std::memory_order_relaxed);
  std::lock_guard<std::mutex> lock(timedemo_mutex_);
  if (record_active_ && record_file_.is_open()) {
    record_file_ << "END " << record_last_frame_ << "\n";
    record_file_.flush();
    record_file_.close();
  }
}

X_STATUS InputSystem::Setup() {
  g_active_input_system.store(this, std::memory_order_release);
  std::lock_guard<std::mutex> lock(timedemo_mutex_);
  if (!cvars::input_replay_path.empty()) {
    LoadReplayFile(cvars::input_replay_path);
  } else if (!cvars::input_record_path.empty()) {
    OpenRecordFile(cvars::input_record_path);
  }
  return X_STATUS_SUCCESS;
}

bool InputSystem::LoadReplayFile(const std::string& path) {
  std::ifstream in(path);
  if (!in.is_open()) {
    XELOGE("TimedemoReplay: failed to open '{}'", path);
    return false;
  }
  replay_segments_.clear();
  replay_loaded_ = false;
  replay_wait_for_restore_ = false;
  replay_armed_ = false;
  replay_started_logged_ = false;
  replay_completed_logged_ = false;
  replay_warmup_frames_ = cvars::input_replay_warmup_frames;
  replay_total_frames_ = 0;
  replay_last_logged_segment_ = SIZE_MAX;

  enum class Format { kUnknown, kScript, kRec };
  Format fmt = Format::kUnknown;
  uint64_t cursor = 0;
  struct RawRecEntry {
    uint64_t frame;
    X_INPUT_GAMEPAD pad;
  };
  std::vector<RawRecEntry> rec_entries;
  uint64_t rec_end_frame = 0;

  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    size_t hash_pos = line.find('#');
    std::string comment;
    if (hash_pos != std::string::npos) {
      comment = line.substr(hash_pos + 1);
      while (!comment.empty() && comment.front() == ' ')
        comment.erase(comment.begin());
      line = line.substr(0, hash_pos);
    }
    std::istringstream iss(line);
    std::string cmd;
    if (!(iss >> cmd)) continue;
    if (cmd == "XEIN_SCRIPT") {
      fmt = Format::kScript;
      continue;
    }
    if (cmd == "XEIN_REC") {
      fmt = Format::kRec;
      continue;
    }
    if (cmd == "wait_restore") {
      replay_wait_for_restore_ = true;
      continue;
    }
    if (cmd == "warmup") {
      uint64_t w = 0;
      if (iss >> w) {
        replay_warmup_frames_ = w + cvars::input_replay_warmup_frames;
      }
      continue;
    }
    if (fmt == Format::kRec) {
      if (cmd == "END") {
        iss >> rec_end_frame;
        continue;
      }
      uint64_t f = std::strtoull(cmd.c_str(), nullptr, 10);
      std::string btn_tok;
      uint32_t lt = 0, rt = 0;
      int32_t lx = 0, ly = 0, rx = 0, ry = 0;
      if (iss >> btn_tok >> lt >> rt >> lx >> ly >> rx >> ry) {
        RawRecEntry e{};
        e.frame = f;
        e.pad.buttons = ParseButtonsToken(btn_tok);
        e.pad.left_trigger = static_cast<uint8_t>(std::clamp(lt, 0u, 255u));
        e.pad.right_trigger = static_cast<uint8_t>(std::clamp(rt, 0u, 255u));
        e.pad.thumb_lx = static_cast<int16_t>(std::clamp(lx, -32768, 32767));
        e.pad.thumb_ly = static_cast<int16_t>(std::clamp(ly, -32768, 32767));
        e.pad.thumb_rx = static_cast<int16_t>(std::clamp(rx, -32768, 32767));
        e.pad.thumb_ry = static_cast<int16_t>(std::clamp(ry, -32768, 32767));
        rec_entries.push_back(e);
      }
      continue;
    }
    if (fmt == Format::kUnknown) {
      fmt = Format::kScript;
    }
    if (cmd == "wait") {
      uint64_t frames = 0;
      if (iss >> frames && frames > 0) {
        ReplaySegment seg;
        seg.start_frame = cursor;
        seg.end_frame = cursor + frames;
        std::string rest;
        std::getline(iss, rest);
        while (!rest.empty() && rest.front() == ' ') rest.erase(rest.begin());
        seg.label = !rest.empty() ? rest : (!comment.empty() ? comment : "wait");
        cursor = seg.end_frame;
        replay_segments_.push_back(std::move(seg));
      }
    } else if (cmd == "seg") {
      uint64_t frames = 0;
      float lx = 0, ly = 0, rx = 0, ry = 0;
      std::string lt_tok, rt_tok, btn_tok;
      if (iss >> frames >> lx >> ly >> rx >> ry >> lt_tok >> rt_tok >>
              btn_tok &&
          frames > 0) {
        ReplaySegment seg;
        seg.start_frame = cursor;
        seg.end_frame = cursor + frames;
        seg.lx0 = seg.lx1 = FloatToStickAxis(lx);
        seg.ly0 = seg.ly1 = FloatToStickAxis(ly);
        seg.rx0 = seg.rx1 = FloatToStickAxis(rx);
        seg.ry0 = seg.ry1 = FloatToStickAxis(ry);
        seg.lt = ParseTriggerToken(lt_tok);
        seg.rt = ParseTriggerToken(rt_tok);
        seg.buttons = ParseButtonsToken(btn_tok);
        std::string rest;
        std::getline(iss, rest);
        while (!rest.empty() && rest.front() == ' ') rest.erase(rest.begin());
        seg.label = !rest.empty() ? rest : comment;
        cursor = seg.end_frame;
        replay_segments_.push_back(std::move(seg));
      }
    } else if (cmd == "ramp") {
      uint64_t frames = 0;
      float lx0 = 0, ly0 = 0, rx0 = 0, ry0 = 0;
      float lx1 = 0, ly1 = 0, rx1 = 0, ry1 = 0;
      std::string lt_tok, rt_tok, btn_tok;
      if (iss >> frames >> lx0 >> ly0 >> rx0 >> ry0 >> lx1 >> ly1 >> rx1 >>
              ry1 >> lt_tok >> rt_tok >> btn_tok &&
          frames > 0) {
        ReplaySegment seg;
        seg.start_frame = cursor;
        seg.end_frame = cursor + frames;
        seg.lx0 = FloatToStickAxis(lx0);
        seg.ly0 = FloatToStickAxis(ly0);
        seg.rx0 = FloatToStickAxis(rx0);
        seg.ry0 = FloatToStickAxis(ry0);
        seg.lx1 = FloatToStickAxis(lx1);
        seg.ly1 = FloatToStickAxis(ly1);
        seg.rx1 = FloatToStickAxis(rx1);
        seg.ry1 = FloatToStickAxis(ry1);
        seg.lt = ParseTriggerToken(lt_tok);
        seg.rt = ParseTriggerToken(rt_tok);
        seg.buttons = ParseButtonsToken(btn_tok);
        seg.ramp = true;
        std::string rest;
        std::getline(iss, rest);
        while (!rest.empty() && rest.front() == ' ') rest.erase(rest.begin());
        seg.label = !rest.empty() ? rest : comment;
        cursor = seg.end_frame;
        replay_segments_.push_back(std::move(seg));
      }
    }
  }

  if (fmt == Format::kRec && !rec_entries.empty()) {
    for (size_t i = 0; i < rec_entries.size(); ++i) {
      ReplaySegment seg;
      seg.start_frame = rec_entries[i].frame;
      seg.end_frame =
          (i + 1 < rec_entries.size())
              ? rec_entries[i + 1].frame
              : std::max(rec_end_frame, rec_entries[i].frame + 1);
      if (seg.end_frame <= seg.start_frame) {
        seg.end_frame = seg.start_frame + 1;
      }
      seg.lx0 = seg.lx1 = static_cast<int16_t>(rec_entries[i].pad.thumb_lx);
      seg.ly0 = seg.ly1 = static_cast<int16_t>(rec_entries[i].pad.thumb_ly);
      seg.rx0 = seg.rx1 = static_cast<int16_t>(rec_entries[i].pad.thumb_rx);
      seg.ry0 = seg.ry1 = static_cast<int16_t>(rec_entries[i].pad.thumb_ry);
      seg.lt = rec_entries[i].pad.left_trigger;
      seg.rt = rec_entries[i].pad.right_trigger;
      seg.buttons = static_cast<uint16_t>(rec_entries[i].pad.buttons);
      replay_segments_.push_back(std::move(seg));
    }
    cursor = replay_segments_.back().end_frame;
  }

  if (replay_segments_.empty()) {
    XELOGW("TimedemoReplay: '{}' contained 0 segments", path);
    return false;
  }

  replay_total_frames_ = cursor;
  replay_loaded_ = true;
  if (!replay_wait_for_restore_) {
    replay_origin_frame_ =
        g_hid_guest_frame_count.load(std::memory_order_relaxed);
    replay_armed_ = true;
  }
  XELOGI(
      "TimedemoReplay LOADED path='{}' segments={} total_frames={} "
      "warmup_frames={} wait_restore={}",
      path, replay_segments_.size(), replay_total_frames_,
      replay_warmup_frames_, uint32_t(replay_wait_for_restore_));
  return true;
}

bool InputSystem::OpenRecordFile(const std::string& path) {
  record_path_ = path;
  record_file_.open(path, std::ios::out | std::ios::trunc);
  if (!record_file_.is_open()) {
    XELOGE("TimedemoRecord: failed to open '{}' for writing", path);
    return false;
  }
  record_file_ << "XEIN_REC 1\nwait_restore\n";
  record_file_.flush();
  record_active_ = true;
  record_has_last_ = false;
  record_origin_frame_ =
      g_hid_guest_frame_count.load(std::memory_order_relaxed);
  record_last_frame_ = 0;
  XELOGI("TimedemoRecord OPEN path='{}'", path);
  return true;
}

void InputSystem::OnSaveStateRestored() {
  std::lock_guard<std::mutex> lock(timedemo_mutex_);
  const uint64_t now_frame =
      g_hid_guest_frame_count.load(std::memory_order_relaxed);
  if (replay_loaded_) {
    replay_origin_frame_ = now_frame;
    replay_armed_ = true;
    replay_started_logged_ = false;
    replay_completed_logged_ = false;
    replay_last_logged_segment_ = SIZE_MAX;
    replay_start_host_ms_ = 0;
    std::memset(&replay_last_gamepad_, 0, sizeof(replay_last_gamepad_));
    g_active_replay_frame.store(0, std::memory_order_relaxed);
    XELOGI(
        "TimedemoReplay ARMED after restore: origin_frame={} warmup_frames={} "
        "total_frames={}",
        replay_origin_frame_, replay_warmup_frames_, replay_total_frames_);
  }
  if (record_active_ && !record_path_.empty()) {
    if (record_file_.is_open()) {
      record_file_.close();
    }
    record_file_.open(record_path_, std::ios::out | std::ios::trunc);
    if (record_file_.is_open()) {
      record_file_ << "XEIN_REC 1\nwait_restore\n";
      record_file_.flush();
      record_origin_frame_ = now_frame;
      record_last_frame_ = 0;
      record_has_last_ = false;
      XELOGI("TimedemoRecord RESET after restore: path='{}' origin_frame={}",
             record_path_, record_origin_frame_);
    }
  }
}

void InputSystem::NotifyGuestFramePresented() {
  const uint64_t frame =
      g_hid_guest_frame_count.fetch_add(1, std::memory_order_acq_rel) + 1;
  InputSystem* inst = g_active_input_system.load(std::memory_order_acquire);
  if (inst) {
    inst->OnGuestFramePresentedInternal(frame);
  }
}

int64_t InputSystem::GetActiveReplayFrame() {
  return g_active_replay_frame.load(std::memory_order_relaxed);
}

void InputSystem::OnGuestFramePresentedInternal(uint64_t global_frame) {
  std::lock_guard<std::mutex> lock(timedemo_mutex_);
  if (!replay_loaded_ || !replay_armed_) {
    return;
  }
  const uint64_t elapsed = global_frame >= replay_origin_frame_
                               ? global_frame - replay_origin_frame_
                               : 0;
  g_active_replay_frame.store(static_cast<int64_t>(elapsed),
                              std::memory_order_relaxed);
  if (elapsed < replay_warmup_frames_) {
    return;
  }
  uint64_t path_frame = elapsed - replay_warmup_frames_;
  if (!replay_started_logged_) {
    replay_started_logged_ = true;
    replay_start_host_ms_ = xe::Clock::QueryHostUptimeMillis();
    XELOGI("TimedemoReplay START global_frame={} warmup={} total_frames={}",
           global_frame, replay_warmup_frames_, replay_total_frames_);
  }
  if (path_frame >= replay_total_frames_) {
    if (cvars::input_replay_loop && replay_total_frames_ > 0) {
      path_frame %= replay_total_frames_;
    } else if (!replay_completed_logged_) {
      replay_completed_logged_ = true;
      uint64_t elapsed_ms =
          xe::Clock::QueryHostUptimeMillis() - replay_start_host_ms_;
      XELOGI(
          "TimedemoReplay COMPLETE path_frames={} elapsed_ms={} avg_fps={:.2f}",
          replay_total_frames_, elapsed_ms,
          elapsed_ms ? (double(replay_total_frames_) * 1000.0 / elapsed_ms)
                     : 0.0);
    }
    return;
  }
  size_t seg_idx = SIZE_MAX;
  X_INPUT_GAMEPAD unused{};
  if (SampleReplayGamepad(path_frame, &unused, &seg_idx) &&
      seg_idx != replay_last_logged_segment_ &&
      seg_idx < replay_segments_.size()) {
    replay_last_logged_segment_ = seg_idx;
    const ReplaySegment& seg = replay_segments_[seg_idx];
    if (!seg.label.empty()) {
      XELOGI("TimedemoReplay SEG idx={} frame={}/{} label='{}'", seg_idx,
             path_frame, replay_total_frames_, seg.label);
    }
  }
}

bool InputSystem::SampleReplayGamepad(uint64_t path_frame,
                                      X_INPUT_GAMEPAD* out_gamepad,
                                      size_t* segment_index_out) {
  std::memset(out_gamepad, 0, sizeof(*out_gamepad));
  if (segment_index_out) {
    *segment_index_out = SIZE_MAX;
  }
  if (!replay_total_frames_) {
    return false;
  }
  if (path_frame >= replay_total_frames_) {
    if (cvars::input_replay_loop) {
      path_frame %= replay_total_frames_;
    } else {
      return false;
    }
  }
  auto it = std::upper_bound(
      replay_segments_.begin(), replay_segments_.end(), path_frame,
      [](uint64_t f, const ReplaySegment& s) { return f < s.end_frame; });
  if (it == replay_segments_.end() || path_frame < it->start_frame) {
    return false;
  }
  if (segment_index_out) {
    *segment_index_out = static_cast<size_t>(it - replay_segments_.begin());
  }
  const ReplaySegment& s = *it;
  out_gamepad->buttons = s.buttons;
  out_gamepad->left_trigger = s.lt;
  out_gamepad->right_trigger = s.rt;
  if (s.ramp && s.end_frame > s.start_frame + 1) {
    float t = float(path_frame - s.start_frame) /
              float(s.end_frame - s.start_frame - 1);
    auto lerp_i16 = [t](int16_t a, int16_t b) -> int16_t {
      return static_cast<int16_t>(
          std::clamp(std::lround(a + (b - a) * t), -32768L, 32767L));
    };
    out_gamepad->thumb_lx = lerp_i16(s.lx0, s.lx1);
    out_gamepad->thumb_ly = lerp_i16(s.ly0, s.ly1);
    out_gamepad->thumb_rx = lerp_i16(s.rx0, s.rx1);
    out_gamepad->thumb_ry = lerp_i16(s.ry0, s.ry1);
  } else {
    out_gamepad->thumb_lx = s.lx0;
    out_gamepad->thumb_ly = s.ly0;
    out_gamepad->thumb_rx = s.rx0;
    out_gamepad->thumb_ry = s.ry0;
  }
  return true;
}

void InputSystem::AddDriver(std::unique_ptr<InputDriver> driver) {
  auto admission = save_state_admission_gate_.Enter();
  drivers_.push_back(std::move(driver));
}

void InputSystem::UpdateUsedSlot(InputDriver* driver, uint8_t slot,
                                 bool connected) {
  if (slot == XUserIndexAny) {
    XELOGW("{} received requrest for slot any! Unsupported", __func__);
    return;
  }

  // Do not report passthrough as a controller.
  if (driver && driver->GetInputType() == InputType::Keyboard) {
    return;
  }

  if (connected_slots.test(slot) == connected) {
    // No state change, so nothing to do.
    return;
  }

  XELOGI(controller_slot_state_change_message[connected].c_str(), slot);
  connected_slots.flip(slot);
  if (kernel::kernel_state()) {
    kernel::kernel_state()->BroadcastNotification(
        kXNotificationSystemInputDevicesChanged, 0);
  }

  if (driver) {
    X_INPUT_CAPABILITIES capabilities = {};
    const X_RESULT result = driver->GetCapabilities(slot, 0, &capabilities);
    if (result != X_STATUS_SUCCESS) {
      return;
    }

    controllers_max_joystick_value[slot] = {
        {capabilities.gamepad.thumb_lx, capabilities.gamepad.thumb_ly},
        {capabilities.gamepad.thumb_rx, capabilities.gamepad.thumb_ry}};
  }
}

std::vector<InputDriver*> InputSystem::FilterDrivers(uint32_t flags) {
  std::vector<InputDriver*> filtered_drivers;
  for (auto& driver : drivers_) {
    if (driver->GetInputType() == InputType::None) {
      continue;
    }

    if ((flags & driver->GetInputType()) != 0) {
      filtered_drivers.push_back(driver.get());
    }
  }
  return filtered_drivers;
}

X_RESULT InputSystem::GetCapabilities(uint32_t user_index, uint32_t flags,
                                      X_INPUT_CAPABILITIES* out_caps) {
  SCOPE_profile_cpu_f("hid");
  auto admission = save_state_admission_gate_.Enter();

  std::vector<InputDriver*> filtered_drivers = FilterDrivers(flags);

  for (auto& driver : filtered_drivers) {
    X_RESULT result = driver->GetCapabilities(user_index, flags, out_caps);
    if (result == X_ERROR_SUCCESS) {
      return result;
    }
  }
  if (user_index == 0) {
    std::lock_guard<std::mutex> lock(timedemo_mutex_);
    if (replay_loaded_ && out_caps) {
      std::memset(out_caps, 0, sizeof(X_INPUT_CAPABILITIES));
      out_caps->type = XINPUT_DEVTYPE_GAMEPAD;
      out_caps->sub_type = XINPUT_DEVSUBTYPE_GAMEPAD;
      out_caps->flags = 0;
      out_caps->gamepad.buttons = 0xFFFF;
      out_caps->gamepad.left_trigger = 0xFF;
      out_caps->gamepad.right_trigger = 0xFF;
      out_caps->gamepad.thumb_lx = 0x7FFF;
      out_caps->gamepad.thumb_ly = 0x7FFF;
      out_caps->gamepad.thumb_rx = 0x7FFF;
      out_caps->gamepad.thumb_ry = 0x7FFF;
      return X_ERROR_SUCCESS;
    }
  }
  return X_ERROR_DEVICE_NOT_CONNECTED;
}

X_RESULT InputSystem::GetState(uint32_t user_index, uint32_t flags,
                               X_INPUT_STATE* out_state) {
  SCOPE_profile_cpu_f("hid");
  auto admission = save_state_admission_gate_.Enter();

  // If UI is blocking input, return zeroed state to the game
  if (ui_input_blockers_.load() > 0) {
    std::memset(out_state, 0, sizeof(X_INPUT_STATE));
    return X_ERROR_SUCCESS;
  }

  // Predefined timedemo replay on slot 0 (works with or without a physical pad).
  if (user_index == 0) {
    std::lock_guard<std::mutex> lock(timedemo_mutex_);
    if (replay_loaded_) {
      X_INPUT_GAMEPAD pad{};
      if (replay_armed_) {
        const uint64_t global_frame =
            g_hid_guest_frame_count.load(std::memory_order_relaxed);
        const uint64_t elapsed = global_frame >= replay_origin_frame_
                                     ? global_frame - replay_origin_frame_
                                     : 0;
        if (elapsed >= replay_warmup_frames_) {
          SampleReplayGamepad(elapsed - replay_warmup_frames_, &pad, nullptr);
        }
      }
      if (std::memcmp(&pad, &replay_last_gamepad_, sizeof(pad)) != 0) {
        replay_last_gamepad_ = pad;
        ++replay_packet_number_;
      }
      out_state->packet_number = replay_packet_number_;
      out_state->gamepad = pad;
      UpdateUsedSlot(nullptr, 0, true);
      return X_ERROR_SUCCESS;
    }
  }

  X_RESULT result = GetStateForUIImpl(user_index, flags, out_state);

  // Record live slot 0 inputs when input_record_path is set.
  if (result == X_ERROR_SUCCESS && user_index == 0) {
    std::lock_guard<std::mutex> lock(timedemo_mutex_);
    if (record_active_ && record_file_.is_open()) {
      const uint64_t global_frame =
          g_hid_guest_frame_count.load(std::memory_order_relaxed);
      const uint64_t rel_frame = global_frame >= record_origin_frame_
                                     ? global_frame - record_origin_frame_
                                     : 0;
      record_last_frame_ = rel_frame;
      if (!record_has_last_ ||
          std::memcmp(&out_state->gamepad, &record_last_gamepad_,
                      sizeof(X_INPUT_GAMEPAD)) != 0) {
        record_last_gamepad_ = out_state->gamepad;
        record_has_last_ = true;
        record_file_ << rel_frame << " 0x" << std::hex
                     << static_cast<uint16_t>(out_state->gamepad.buttons)
                     << std::dec << " "
                     << static_cast<uint32_t>(out_state->gamepad.left_trigger)
                     << " "
                     << static_cast<uint32_t>(out_state->gamepad.right_trigger)
                     << " "
                     << static_cast<int16_t>(out_state->gamepad.thumb_lx) << " "
                     << static_cast<int16_t>(out_state->gamepad.thumb_ly) << " "
                     << static_cast<int16_t>(out_state->gamepad.thumb_rx) << " "
                     << static_cast<int16_t>(out_state->gamepad.thumb_ry)
                     << "\n";
        record_file_.flush();
      }
    }
  }

  // Handle consumed buttons - these are buttons that were held when a UI dialog
  // closed. We mask them from the game until they are released.
  if (result == X_ERROR_SUCCESS && user_index < XUserMaxUserCount &&
      consumed_buttons_[user_index] != 0) {
    uint16_t buttons = out_state->gamepad.buttons;
    // Update consumed_buttons_ to only include buttons still being held
    consumed_buttons_[user_index] &= buttons;
    // Mask consumed buttons from the output
    out_state->gamepad.buttons = buttons & ~consumed_buttons_[user_index];
  }

  return result;
}

X_RESULT InputSystem::GetStateForUI(uint32_t user_index, uint32_t flags,
                                    X_INPUT_STATE* out_state) {
  SCOPE_profile_cpu_f("hid");
  auto admission = save_state_admission_gate_.Enter();
  return GetStateForUIImpl(user_index, flags, out_state);
}

X_RESULT InputSystem::GetStateForUIImpl(uint32_t user_index, uint32_t flags,
                                        X_INPUT_STATE* out_state) {
  std::vector<InputDriver*> filtered_drivers = FilterDrivers(flags);
  if (filtered_drivers.empty()) {
    return X_ERROR_DEVICE_NOT_CONNECTED;
  }

  for (auto& driver : filtered_drivers) {
    X_RESULT result = driver->GetState(user_index, out_state);
    if (result == X_ERROR_SUCCESS) {
      UpdateUsedSlot(driver, user_index, true);
      AdjustDeadzoneLevels(user_index, &out_state->gamepad);

      if (out_state->gamepad.buttons != 0) {
        last_used_slot = user_index;
      }
      return result;
    }
  }
  UpdateUsedSlot(nullptr, user_index, false);
  return X_ERROR_DEVICE_NOT_CONNECTED;
}

void InputSystem::AddUIInputBlocker() {
  auto admission = save_state_admission_gate_.Enter();
  ui_input_blockers_.fetch_add(1);
}

void InputSystem::RemoveUIInputBlocker() {
  auto admission = save_state_admission_gate_.Enter();
  // Before removing the blocker, capture any currently pressed buttons.
  // These will be masked from game input until they are released, preventing
  // the button press that closed the UI from carrying over into the game.
  X_INPUT_STATE state;
  for (uint32_t user_index = 0; user_index < XUserMaxUserCount; user_index++) {
    if (GetStateForUIImpl(user_index, 1, &state) == X_ERROR_SUCCESS) {
      consumed_buttons_[user_index] |= state.gamepad.buttons;
    }
  }

  ui_input_blockers_.fetch_sub(1);
}

X_RESULT InputSystem::SetState(uint32_t user_index,
                               X_INPUT_VIBRATION* vibration) {
  SCOPE_profile_cpu_f("hid");
  auto admission = save_state_admission_gate_.Enter();
  return SetStateImpl(user_index, vibration);
}

X_RESULT InputSystem::SetStateImpl(uint32_t user_index,
                                   X_INPUT_VIBRATION* vibration) {
  X_INPUT_VIBRATION modified_vibration = ModifyVibrationLevel(vibration);
  for (auto& driver : drivers_) {
    X_RESULT result = driver->SetState(user_index, &modified_vibration);
    if (result == X_ERROR_SUCCESS) {
      return result;
    }
  }
  return X_ERROR_DEVICE_NOT_CONNECTED;
}

X_RESULT InputSystem::GetKeystroke(uint32_t user_index, uint32_t flags,
                                   X_INPUT_KEYSTROKE* out_keystroke) {
  SCOPE_profile_cpu_f("hid");
  auto admission = save_state_admission_gate_.Enter();

  // If UI is blocking input, return empty keystroke to the game
  if (ui_input_blockers_.load() > 0) {
    std::memset(out_keystroke, 0, sizeof(X_INPUT_KEYSTROKE));
    return X_ERROR_EMPTY;
  }

  std::vector<InputDriver*> filtered_drivers = FilterDrivers(flags);

  bool any_connected = false;
  for (auto& driver : filtered_drivers) {
    // connected_slots
    X_RESULT result = driver->GetKeystroke(user_index, flags, out_keystroke);
    if (result == X_ERROR_INVALID_PARAMETER ||
        result == X_ERROR_DEVICE_NOT_CONNECTED) {
      continue;
    }

    any_connected = true;

    if (result == X_ERROR_SUCCESS) {
      last_used_slot = user_index;
      return result;
    }

    if (result == X_ERROR_EMPTY) {
      continue;
    }
  }
  return any_connected ? X_ERROR_EMPTY : X_ERROR_DEVICE_NOT_CONNECTED;
}

bool InputSystem::GetVibrationCvar() { return cvars::vibration; }

void InputSystem::ToggleVibration() {
  auto admission = save_state_admission_gate_.Enter();
  OVERRIDE_bool(vibration, !cvars::vibration);
  // Send instant update to vibration state to prevent awaiting for next tick.
  X_INPUT_VIBRATION vibration = X_INPUT_VIBRATION();

  for (uint8_t user_index = 0; user_index < XUserMaxUserCount; user_index++) {
    SetStateImpl(user_index, &vibration);
  }
}

X_STATUS InputSystem::ReadSkylanderPortal(std::vector<uint8_t>& data) {
  auto admission = save_state_admission_gate_.Enter();
  return skylander_portal_->read(data);
}

X_STATUS InputSystem::WriteSkylanderPortal(std::vector<uint8_t>& data) {
  auto admission = save_state_admission_gate_.Enter();
  return skylander_portal_->write(data);
}

void InputSystem::AdjustDeadzoneLevels(const uint8_t slot,
                                       X_INPUT_GAMEPAD* gamepad) {
  if (slot > XUserMaxUserCount) {
    return;
  }

  // Left stick
  if (cvars::left_stick_deadzone_percentage > 0.0 &&
      cvars::left_stick_deadzone_percentage < 1.0) {
    const double deadzone_lx_percentage =
        controllers_max_joystick_value[slot].first.first *
        cvars::left_stick_deadzone_percentage;
    const double deadzone_ly_percentage =
        controllers_max_joystick_value[slot].first.second *
        cvars::left_stick_deadzone_percentage;

    const double theta = std::atan2(static_cast<double>(gamepad->thumb_ly),
                                    static_cast<double>(gamepad->thumb_lx));

    const double deadzone_y_value = std::sin(theta) * deadzone_ly_percentage;
    const double deadzone_x_value = std::cos(theta) * deadzone_lx_percentage;

    if (gamepad->thumb_ly > -deadzone_y_value &&
        gamepad->thumb_ly < deadzone_y_value) {
      gamepad->thumb_ly = 0;
    }

    if (gamepad->thumb_lx > -deadzone_x_value &&
        gamepad->thumb_lx < deadzone_x_value) {
      gamepad->thumb_lx = 0;
    }
  }

  // Right stick
  if (cvars::right_stick_deadzone_percentage > 0.0 &&
      cvars::right_stick_deadzone_percentage < 1.0) {
    const double deadzone_rx_percentage =
        controllers_max_joystick_value[slot].second.first *
        cvars::right_stick_deadzone_percentage;
    const double deadzone_ry_percentage =
        controllers_max_joystick_value[slot].second.second *
        cvars::right_stick_deadzone_percentage;

    const double theta = std::atan2(static_cast<double>(gamepad->thumb_ry),
                                    static_cast<double>(gamepad->thumb_rx));

    const double deadzone_y_value = std::sin(theta) * deadzone_ry_percentage;
    const double deadzone_x_value = std::cos(theta) * deadzone_rx_percentage;

    if (gamepad->thumb_ry > -deadzone_y_value &&
        gamepad->thumb_ry < deadzone_y_value) {
      gamepad->thumb_ry = 0;
    }

    if (gamepad->thumb_rx > -deadzone_x_value &&
        gamepad->thumb_rx < deadzone_x_value) {
      gamepad->thumb_rx = 0;
    }
  }
}

X_INPUT_VIBRATION InputSystem::ModifyVibrationLevel(
    X_INPUT_VIBRATION* vibration) {
  X_INPUT_VIBRATION modified_vibration = *vibration;
  if (cvars::vibration) {
    return modified_vibration;
  }

  // TODO(Gliniak): Use modifier instead of boolean value.
  modified_vibration.left_motor_speed = 0;
  modified_vibration.right_motor_speed = 0;
  return modified_vibration;
}
std::unique_lock<xe_unlikely_mutex> InputSystem::lock() {
  return std::unique_lock<xe_unlikely_mutex>{lock_};
}
}  // namespace hid
}  // namespace xe
