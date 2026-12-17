/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <thread>

#include "third_party/catch/include/catch.hpp"
#include "xenia/base/clock.h"
#include "xenia/cpu/thread_state.h"
#include "xenia/emulator.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/xboxkrnl/xboxkrnl_threading.h"
#include "xenia/kernel/xevent.h"
#include "xenia/kernel/xfile.h"
#include "xenia/kernel/xiocompletion.h"
#include "xenia/kernel/xthread.h"
#include "xenia/kernel/xtimer.h"

namespace xe::kernel {

namespace xam {
dword_result_t NetDll_WSAWaitForMultipleEvents_entry(dword_t count,
                                                     lpdword_t events,
                                                     dword_t wait_all,
                                                     dword_t timeout,
                                                     dword_t alertable);
}
namespace xboxkrnl {
dword_result_t NtRemoveIoCompletion_entry(dword_t handle, lpdword_t key_context,
                                          lpdword_t apc_context,
                                          pointer_t<X_IO_STATUS_BLOCK> status,
                                          lpqword_t timeout);
}

namespace {
using namespace std::chrono_literals;
namespace fs = std::filesystem;

struct ScratchRoot {
  ScratchRoot() {
    auto name = (fs::temp_directory_path() / "xenia-wait-XXXXXX").string();
    REQUIRE(mkdtemp(name.data()) != nullptr);
    path = name;
  }
  ~ScratchRoot() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
  fs::path path;
};

struct TimeoutTest : XObject {
  using XObject::TimeoutDuration;
  using XObject::TimeoutTicksToMs;
};

struct WaitResults {
  int previous[4]{};
  X_STATUS any = X_STATUS_UNSUCCESSFUL;
  X_STATUS all = X_STATUS_UNSUCCESSFUL;
  X_STATUS no_event = X_STATUS_UNSUCCESSFUL;
  X_STATUS io = X_STATUS_UNSUCCESSFUL;
  X_STATUS io_ready = X_STATUS_UNSUCCESSFUL;
  std::chrono::steady_clock::duration delay{};
  uint32_t received_key = 0;
};

void CheckGuestWaits(KernelState* kernel, WaitResults& results) {
  auto a = object_ref<XEvent>(new XEvent(kernel));
  auto b = object_ref<XEvent>(new XEvent(kernel));
  a->Initialize(true, false);
  b->Initialize(true, true);
  results.previous[0] = a->Set(0, false);
  results.previous[1] = a->Set(0, false);
  results.previous[2] = a->Reset();
  results.previous[3] = a->Reset();
  xe::be<uint32_t> events[] = {a->handle(), b->handle()};
  auto wait = [&](bool all) -> X_STATUS {
    return xam::NetDll_WSAWaitForMultipleEvents_entry(
        2, reinterpret_cast<uint32_t*>(events), all, 0, 0);
  };
  results.any = wait(false);
  results.all = wait(true);
  b->Reset();
  results.no_event = wait(false);

  auto* self = XThread::GetCurrentThread();
  auto start = std::chrono::steady_clock::now();
  self->Delay(0, 0, Clock::QueryGuestSystemTime() + 200000);
  results.delay = std::chrono::steady_clock::now() - start;

  // If the negative timeout loses its upper 32 bits, release the wait with a
  // real completion so the test fails promptly instead of sleeping for days.
  auto port = object_ref<XIOCompletion>(new XIOCompletion(kernel));
  std::thread producer([&] {
    threading::Sleep(100ms);
    XIOCompletion::IONotification item{123, 456, X_STATUS_SUCCESS, 789};
    port->QueueNotification(item);
  });
  auto dequeue = [&](uint64_t ticks) -> X_STATUS {
    xe::be<uint64_t> timeout = ticks;
    xe::be<uint32_t> key = 0;
    auto status = xboxkrnl::NtRemoveIoCompletion_entry(
        port->handle(), reinterpret_cast<uint32_t*>(&key),
        static_cast<uint32_t*>(nullptr),
        static_cast<X_IO_STATUS_BLOCK*>(nullptr),
        reinterpret_cast<uint64_t*>(&timeout));
    results.received_key = key;
    return status;
  };
  results.io = dequeue(uint64_t(-100000LL));
  producer.join();
  results.io_ready = dequeue(0);
}

void CheckThreadSuspension(KernelState* kernel) {
  // The kernel keeps a guest count independent of emulator pauses. Releasing
  // both guest suspensions must let a created-suspended thread start once.
  auto thread = object_ref<XHostThread>(new XHostThread(
      kernel, 512 * 1024, X_CREATE_SUSPENDED, [] { return 0; },
      kernel->GetSystemProcess()));
  REQUIRE(thread->Create() == X_STATUS_SUCCESS);
  uint32_t count = 99;
  CHECK(thread->Suspend(&count) == X_STATUS_SUCCESS);
  CHECK(count == 1);
  CHECK(thread->Resume(&count) == X_STATUS_SUCCESS);
  CHECK(count == 2);
  CHECK(threading::Wait(thread->thread(), false, 20ms) ==
        threading::WaitResult::kTimeout);
  CHECK(thread->Resume(&count) == X_STATUS_SUCCESS);
  CHECK(count == 1);
  auto done = threading::Wait(thread->thread(), false, 1s);
  CHECK(done == threading::WaitResult::kSuccess);
  if (done != threading::WaitResult::kSuccess) {
    // Drain an unbalanced host count before tearing the emulator down.
    thread->thread()->Resume();
    REQUIRE(threading::Wait(thread->thread(), false, 2s) ==
            threading::WaitResult::kSuccess);
  }

  // A resume with zero guest count must leave an emulator pause alone.
  auto paused = object_ref<XHostThread>(new XHostThread(
      kernel, 512 * 1024, X_CREATE_SUSPENDED, [] { return 0; },
      kernel->GetSystemProcess()));
  REQUIRE(paused->Create() == X_STATUS_SUCCESS);
  CHECK(paused->thread()->Suspend());
  CHECK(paused->Resume(&count) == X_STATUS_SUCCESS);
  CHECK(count == 1);
  CHECK(paused->Resume(&count) == X_STATUS_SUCCESS);
  CHECK(count == 0);
  CHECK(threading::Wait(paused->thread(), false, 20ms) ==
        threading::WaitResult::kTimeout);
  CHECK(paused->thread()->Resume(&count));
  CHECK(count == 1);
  REQUIRE(threading::Wait(paused->thread(), false, 2s) ==
          threading::WaitResult::kSuccess);
}

bool CheckTimerApc(KernelState* kernel) {
  auto timer = object_ref<XTimer>(new XTimer(kernel));
  timer->Initialize(1);
  auto* ctx = cpu::ThreadState::Get()->context();
  auto* guest = XThread::GetCurrentThread()->guest_object<X_KTHREAD>();
  auto& list = guest->apc_lists[1];
  // Inspect the queued guest data under its lock. No guest code or game
  // files are needed. Remove the test APCs before leaving the thread.
  auto consume = [&](uint32_t expected) {
    auto irql = xboxkrnl::xeKeKfAcquireSpinLock(ctx, &guest->apc_lock);
    bool valid = !list.empty(ctx) &&
                 list.HeadObject(ctx)->normal_routine == 0x12345678u &&
                 list.HeadObject(ctx)->normal_context == expected;
    xboxkrnl::xeKeKfReleaseSpinLock(ctx, &guest->apc_lock, irql);
    xboxkrnl::xeRundownApcs(ctx);
    return valid && list.empty(ctx) &&
           threading::AlertableSleep(0ms) == threading::SleepResult::kSuccess;
  };
  if (XFAILED(timer->SetTimer(-100000, 0, 0x12345678u, 1, false)) ||
      threading::AlertableSleep(2s) != threading::SleepResult::kAlerted ||
      !consume(1)) {
    return false;
  }

  // Hold the worker until a repeating timer has fired, then cancel, rearm
  // or deliver. Old work must not survive cancellation or rearming.
  for (uint32_t action = 0; action < 3; ++action) {
    if (!kernel->PauseDispatchWorkerForSaveState(2s, nullptr)) {
      return false;
    }
    if (XFAILED(timer->SetTimer(-10000, 5, 0x12345678u, 2, false))) {
      return false;
    }
    uint64_t timeout = uint64_t(-10000000LL);
    if (timer->Wait(0, 0, false, &timeout) != X_STATUS_SUCCESS) {
      return false;
    }
    threading::Sleep(20ms);
    if (!action) {
      timer->Cancel();
    } else if (action == 1 &&
               XFAILED(timer->SetTimer(-20000, 0, 0x12345678u, 3, false))) {
      return false;
    }
    kernel->ResumeDispatchWorkerAfterSaveState();
    auto result = threading::AlertableSleep(action ? 2s : 40ms);
    timer->Cancel();
    if (!action) {
      if (result != threading::SleepResult::kSuccess) {
        return false;
      }
    } else if (result != threading::SleepResult::kAlerted ||
               !consume(action == 1 ? 3 : 2)) {
      return false;
    }
  }
  return true;
}
}  // namespace

TEST_CASE("Kernel waits keep full deadlines and deliver timer APCs",
          "[kernel]") {
  ScratchRoot root;
  Emulator emulator({}, root.path, root.path / "content", root.path / "cache");
  REQUIRE(emulator.Setup(nullptr, nullptr, false, nullptr, nullptr, nullptr) ==
          X_STATUS_SUCCESS);
  auto* kernel = emulator.kernel_state();
  REQUIRE(kernel);
  CHECK(TimeoutTest::TimeoutTicksToMs(0) == 0);
  CHECK(TimeoutTest::TimeoutTicksToMs(10000) == 0);
  CHECK(TimeoutTest::TimeoutTicksToMs(-10000) == 1);
  CHECK(TimeoutTest::TimeoutDuration(-1) == 1us);
  CHECK(TimeoutTest::TimeoutDuration(-12345) == 1235us);
  const double saved_rate = Clock::guest_time_scalar();
  Clock::set_guest_time_scalar(2.0);
  CHECK(TimeoutTest::TimeoutDuration(-20000) == 1ms);
  Clock::set_guest_time_scalar(0.5);
  CHECK(TimeoutTest::TimeoutDuration(-20000) == 4ms);
  Clock::set_guest_time_scalar(saved_rate);
  CHECK(TimeoutTest::TimeoutTicksToMs(-10001) == 2);
  CHECK(TimeoutTest::TimeoutTicksToMs(std::numeric_limits<int64_t>::min()) ==
        0xFFFFFFFEu);
  CheckThreadSuspension(kernel);
  kernel->StartDispatchThread();
  WaitResults results;
  bool timer_ok = false;
  auto thread = object_ref<XHostThread>(new XHostThread(
      kernel, 512 * 1024, 0,
      [&] {
        CheckGuestWaits(kernel, results);
        timer_ok = CheckTimerApc(kernel);
        return 0;
      },
      kernel->GetSystemProcess()));
  REQUIRE(thread->Create() == X_STATUS_SUCCESS);
  auto completed = threading::Wait(thread->thread(), false, 10s);
  kernel->ResumeDispatchWorkerAfterSaveState();
  REQUIRE(completed == threading::WaitResult::kSuccess);
  kernel->ShutdownDispatchThread();
  CHECK(results.previous[0] == 0);
  CHECK(results.previous[1] == 1);
  CHECK(results.previous[2] == 1);
  CHECK(results.previous[3] == 0);
  CHECK(results.any == 1);
  CHECK(results.all == X_STATUS_TIMEOUT);
  CHECK(results.no_event == X_STATUS_TIMEOUT);
  CHECK(results.delay >= 10ms);
  CHECK(results.io == X_STATUS_TIMEOUT);
  CHECK(results.io_ready == X_STATUS_SUCCESS);
  CHECK(results.received_key == 123);
  CHECK(timer_ok);
}

}  // namespace xe::kernel
