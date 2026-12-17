/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/kernel/xtimer.h"

#include "xenia/base/byte_stream.h"
#include "xenia/base/logging.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/xthread.h"

namespace xe {
namespace kernel {

XTimer::XTimer(KernelState* kernel_state)
    : XObject(kernel_state, kObjectType) {}

XTimer::~XTimer() {
  if (!kernel_state_) {
    return;
  }
  auto timer_admission =
      kernel_state_->AcquireSaveStateKernelAsyncAdmission(
          save_state::KernelAsyncDomain::kTimer);
  // Destroying the host timer while admitted makes callback teardown part of
  // the same reversible boundary.
  callback_queued_.reset();
  timer_.reset();
  if (save_state_pending_accounted_) {
    timer_admission.RecordDequeued();
  }
}

void XTimer::Initialize(uint32_t timer_type) {
  assert_false(timer_);
  timer_type_ = timer_type;
  switch (timer_type) {
    case 0:  // NotificationTimer
      timer_ = xe::threading::Timer::CreateManualResetTimer();
      break;
    case 1:  // SynchronizationTimer
      timer_ = xe::threading::Timer::CreateSynchronizationTimer();
      break;
    default:
      assert_always();
      break;
  }
  assert_not_null(timer_);
}

X_STATUS XTimer::SetTimer(int64_t due_time, uint32_t period_ms,
                          uint32_t routine, uint32_t routine_arg, bool resume,
                          XThread* callback_thread) {
  auto admission =
      kernel_state()->AcquireSaveStateKernelDispatchTimerAdmission();
  auto timer_admission =
      kernel_state()->AcquireSaveStateKernelAsyncAdmission(
          save_state::KernelAsyncDomain::kTimer);
  // Caller is checking for STATUS_TIMER_RESUME_IGNORED.
  if (resume) {
    return X_STATUS_TIMER_RESUME_IGNORED;
  }

  std::lock_guard<std::mutex> lock(timer_lock_);

  save_state_due_time_ = due_time;
  save_state_period_ms_ = period_ms;
  const auto after = TimeoutDuration(due_time);
  period_ms = TimeoutTicksToMs(-int64_t(period_ms) * 10000);

  XThread* target =
      callback_thread ? callback_thread : XThread::GetCurrentThread();
  callback_thread_handle_ = target->handle();
  callback_routine_ = routine;
  callback_routine_arg_ = routine_arg;
  callback_queued_.reset();

  std::function<void()> callback;
  if (routine) {
    callback_queued_ = std::make_shared<std::atomic<bool>>(false);
    std::weak_ptr<std::atomic<bool>> token = callback_queued_;
    callback = [kernel = kernel_state(), thread_id = target->thread_id(),
                handle = callback_thread_handle_, routine, routine_arg, token] {
      auto timer_fire_admission = kernel->AcquireSaveStateKernelAsyncAdmission(
          save_state::KernelAsyncDomain::kTimer);
      auto callback_admission =
          kernel->AcquireSaveStateKernelDispatchTimerAdmission();
      auto queued = token.lock();
      if (!queued || queued->exchange(true)) {
        return;
      }

      // The host timer service is a std::thread without a guest CPU context.
      // Use the kernel worker to insert the APC, preserving its firing time.
      const uint64_t time = Clock::QueryGuestSystemTime();
      kernel->QueueDispatch(
          [kernel, thread_id, handle, routine, routine_arg, token, time] {
            auto pending = token.lock();
            if (!pending) {
              return;
            }
            auto thread = kernel->GetThreadByID(thread_id);
            if (thread && thread->handle() == handle) {
              thread->EnqueueApc(routine, routine_arg, uint32_t(time),
                                 uint32_t(time >> 32));
            }
            pending->store(false);
          });
    };
  }

  bool result;
  if (!period_ms) {
    result = timer_->SetOnceAfter(after, std::move(callback));
  } else {
    result = timer_->SetRepeatingAfter(
        after, std::chrono::milliseconds(period_ms), std::move(callback));
  }
  if (result && !save_state_pending_accounted_) {
    timer_admission.RecordEnqueued();
    save_state_pending_accounted_ = true;
  }

  return result ? X_STATUS_SUCCESS : X_STATUS_UNSUCCESSFUL;
}

X_STATUS XTimer::Cancel() {
  auto admission =
      kernel_state()->AcquireSaveStateKernelDispatchTimerAdmission();
  auto timer_admission =
      kernel_state()->AcquireSaveStateKernelAsyncAdmission(
          save_state::KernelAsyncDomain::kTimer);
  std::lock_guard<std::mutex> lock(timer_lock_);
  const bool result = timer_->Cancel();
  if (result) {
    callback_queued_.reset();
  }
  if (result && save_state_pending_accounted_) {
    timer_admission.RecordDequeued();
    save_state_pending_accounted_ = false;
  }
  return result ? X_STATUS_SUCCESS : X_STATUS_UNSUCCESSFUL;
}

bool XTimer::Save(ByteStream* stream) {
  std::lock_guard<std::mutex> lock(timer_lock_);
  if (!SaveObject(stream)) {
    return false;
  }
  stream->Write(kTimerSaveSignature);
  stream->Write(timer_type_);
  stream->Write(save_state_pending_accounted_);
  stream->Write(save_state_due_time_);
  stream->Write(save_state_period_ms_);
  stream->Write(callback_routine_);
  stream->Write(callback_routine_arg_);
  stream->Write(callback_thread_handle_);
  return true;
}

object_ref<XTimer> XTimer::Restore(KernelState* kernel_state,
                                   ByteStream* stream) {
  auto timer = object_ref<XTimer>(new XTimer(kernel_state));
  if (!timer->RestoreObject(stream) ||
      stream->Read<uint32_t>() != kTimerSaveSignature) {
    return nullptr;
  }
  const uint32_t timer_type = stream->Read<uint32_t>();
  const bool pending = stream->Read<bool>();
  const int64_t due_time = stream->Read<int64_t>();
  const uint32_t period_ms = stream->Read<uint32_t>();
  const uint32_t routine = stream->Read<uint32_t>();
  const uint32_t routine_arg = stream->Read<uint32_t>();
  const uint32_t callback_thread_handle = stream->Read<uint32_t>();
  if (timer_type > 1) {
    return nullptr;
  }
  timer->Initialize(timer_type);
  if (pending) {
    auto callback_thread =
        kernel_state->object_table()->LookupObject<XThread>(
            callback_thread_handle);
    if (!callback_thread ||
        XFAILED(timer->SetTimer(due_time, period_ms, routine, routine_arg,
                               false, callback_thread.get()))) {
      return nullptr;
    }
  }
  return timer;
}

}  // namespace kernel
}  // namespace xe
