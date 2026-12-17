/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/base/threading.h"

#include "xenia/base/assert.h"
#include "xenia/base/chrono_steady_cast.h"
#include "xenia/base/platform.h"
#include "xenia/base/threading_timer_queue.h"

#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <ctime>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <vector>

#include "logging.h"

#if XE_PLATFORM_APPLE
#include <mach/mach.h>
#endif

#if XE_PLATFORM_ANDROID
#include <dlfcn.h>
#include <linux/futex.h>

#include "xenia/base/main_android.h"
#include "xenia/base/string_util.h"
#endif

#if XE_PLATFORM_LINUX
// SIGEV_THREAD_ID in timer_create(...) is a Linux extension
#define XE_HAS_SIGEV_THREAD_ID 1
#ifdef __GLIBC__
#define sigev_notify_thread_id _sigev_un._tid
#endif
#if __GLIBC__ == 2 && __GLIBC_MINOR__ < 30
#define gettid() syscall(SYS_gettid)
#endif
#else
#define XE_HAS_SIGEV_THREAD_ID 0
#endif

namespace xe {
namespace threading {

#if XE_PLATFORM_ANDROID
// May be null if no dynamically loaded functions are required.
static void* android_libc_;
// API 26+.
static int (*android_pthread_getname_np_)(pthread_t pthread, char* buf,
                                          size_t n);

void AndroidInitialize() {
  if (xe::GetAndroidApiLevel() >= 26) {
    android_libc_ = dlopen("libc.so", RTLD_NOW);
    assert_not_null(android_libc_);
    if (android_libc_) {
      android_pthread_getname_np_ =
          reinterpret_cast<decltype(android_pthread_getname_np_)>(
              dlsym(android_libc_, "pthread_getname_np"));
      assert_not_null(android_pthread_getname_np_);
    }
  }
}

void AndroidShutdown() {
  android_pthread_getname_np_ = nullptr;
  if (android_libc_) {
    dlclose(android_libc_);
    android_libc_ = nullptr;
  }
}
#endif

template <typename _Rep, typename _Period>
timespec DurationToTimeSpec(std::chrono::duration<_Rep, _Period> duration) {
  auto nanoseconds =
      std::chrono::duration_cast<std::chrono::nanoseconds>(duration);
  auto div = ldiv(nanoseconds.count(), 1000000000L);
  return timespec{div.quot, div.rem};
}

// Thread interruption is done using user-defined signals
// This implementation uses the SIGRTMAX - SIGRTMIN to signal to a thread
// gdb tip, for SIG = SIGRTMIN + SignalType : handle SIG nostop
// lldb tip, for SIG = SIGRTMIN + SignalType : process handle SIG -s false
enum class SignalType {
  kThreadSuspend,
#if XE_PLATFORM_ANDROID
  // pthread_cancel is not available on Android, using a signal handler for
  // simplified PTHREAD_CANCEL_ASYNCHRONOUS-like behavior - not disabling
  // cancellation currently, so should be enough.
  kThreadTerminate = 2,
#endif
  k_Count
};

#if XE_PLATFORM_APPLE
// macOS lacks real-time signals (SIGRTMIN/SIGRTMAX). Use SIGUSR1.
int GetSystemSignal(SignalType num) {
  switch (num) {
    case SignalType::kThreadSuspend:
      return SIGUSR1;
    default:
      assert_always();
      return SIGUSR1;
  }
}

SignalType GetSystemSignalType(int num) {
  switch (num) {
    case SIGUSR1:
      return SignalType::kThreadSuspend;
    default:
      assert_always();
      return SignalType::k_Count;
  }
}
#else
int GetSystemSignal(SignalType num) {
  auto result = SIGRTMIN + static_cast<int>(num);
  assert_true(result < SIGRTMAX);
  return result;
}

SignalType GetSystemSignalType(int num) {
  return static_cast<SignalType>(num - SIGRTMIN);
}
#endif

static void signal_handler(int signal, siginfo_t* info, void* context);

static bool install_signal_handler(SignalType type) {
  static std::array<std::atomic<bool>, static_cast<size_t>(SignalType::k_Count)>
      installed = {};
  static std::mutex install_mutex;
  auto& ready = installed[static_cast<size_t>(type)];
  if (ready.load(std::memory_order_acquire)) {
    return true;
  }
  // Another creator must not send a signal until sigaction has completed.
  std::lock_guard lock(install_mutex);
  if (ready.load(std::memory_order_relaxed)) {
    return true;
  }
  struct sigaction action{};
  action.sa_flags = SA_SIGINFO | SA_RESTART;
  action.sa_sigaction = signal_handler;
  sigemptyset(&action.sa_mask);
  if (sigaction(GetSystemSignal(type), &action, nullptr) != 0) {
    return false;
  }
  ready.store(true, std::memory_order_release);
  return true;
}

// TODO(dougvj)
void EnableAffinityConfiguration() {}

// uint64_t ticks() { return mach_absolute_time(); }

uint32_t current_thread_system_id() {
#if XE_PLATFORM_APPLE
  return static_cast<uint32_t>(pthread_mach_thread_np(pthread_self()));
#elif XE_PLATFORM_ANDROID
  return static_cast<uint32_t>(::gettid());
#else
  return static_cast<uint32_t>(syscall(SYS_gettid));
#endif
}

void MaybeYield() {
#if XE_PLATFORM_ANDROID
  // Android can stay hot-spinning on sched_yield under guest contention.
  const timespec sleep_duration = {0, 50 * 1000};
  nanosleep(&sleep_duration, nullptr);
#else
  sched_yield();
#endif
  __sync_synchronize();
}

void SyncMemory() { __sync_synchronize(); }

void Sleep(std::chrono::microseconds duration) {
  timespec rqtp = DurationToTimeSpec(duration);
  timespec rmtp = {};
  auto p_rqtp = &rqtp;
  auto p_rmtp = &rmtp;
  int ret = 0;
  do {
    ret = nanosleep(p_rqtp, p_rmtp);
    // Swap requested for remaining in case of signal interruption
    // in which case, we start sleeping again for the remainder
    std::swap(p_rqtp, p_rmtp);
  } while (ret == -1 && errno == EINTR);
}

void NanoSleep(int64_t duration) { Sleep(std::chrono::nanoseconds(duration)); }

TlsHandle AllocateTlsHandle() {
  auto key = static_cast<pthread_key_t>(-1);
  auto res = pthread_key_create(&key, nullptr);
  assert_zero(res);
  assert_true(key != static_cast<pthread_key_t>(-1));
  return static_cast<TlsHandle>(key);
}

bool FreeTlsHandle(TlsHandle handle) { return pthread_key_delete(handle) == 0; }

uintptr_t GetTlsValue(TlsHandle handle) {
  return reinterpret_cast<uintptr_t>(pthread_getspecific(handle));
}

bool SetTlsValue(TlsHandle handle, uintptr_t value) {
  return pthread_setspecific(handle, reinterpret_cast<void*>(value)) == 0;
}

class PosixConditionBase {
 public:
  PosixConditionBase() {
#if !XE_PLATFORM_APPLE && !XE_PLATFORM_ANDROID
    // Initialize as robust mutex to handle thread termination gracefully.
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_setrobust(&attr, PTHREAD_MUTEX_ROBUST);

    // Get the native handle and set it as robust.
    auto native_mutex = static_cast<pthread_mutex_t*>(mutex_.native_handle());
    pthread_mutex_destroy(native_mutex);      // Destroy default mutex.
    pthread_mutex_init(native_mutex, &attr);  // Reinit as robust.
    pthread_mutexattr_destroy(&attr);
#endif
  }

  virtual ~PosixConditionBase() = default;
  virtual bool Signal() = 0;

  WaitResult Wait(std::chrono::milliseconds timeout) {
    bool executed;
    auto predicate = [this] { return this->signaled(); };
#if XE_PLATFORM_APPLE || XE_PLATFORM_ANDROID
    // Standard locking on macOS (no robust mutex support).
    std::unique_lock<std::mutex> lock(mutex_);
#else
    // Handle robust mutex locking.
    auto native_mutex = static_cast<pthread_mutex_t*>(mutex_.native_handle());
    int lock_result = pthread_mutex_lock(native_mutex);
    if (lock_result == EOWNERDEAD) {
      pthread_mutex_consistent(native_mutex);
    } else if (lock_result != 0) {
      return WaitResult::kFailed;
    }
    std::unique_lock<std::mutex> lock(mutex_, std::adopt_lock);
#endif
    if (predicate()) {
      executed = true;
    } else {
      if (timeout == std::chrono::milliseconds::max()) {
        cond_.wait(lock, predicate);
        executed = true;  // Did not time out;
      } else {
        executed = cond_.wait_for(lock, timeout, predicate);
      }
    }
    if (executed) {
      post_execution();
      return WaitResult::kSuccess;
    }
    return WaitResult::kTimeout;
  }

  static std::pair<WaitResult, size_t> WaitMultiple(
      std::vector<PosixConditionBase*>&& handles, bool wait_all,
      std::chrono::milliseconds timeout, PosixConditionBase* interrupt) {
    if (handles.empty()) {
      return {WaitResult::kFailed, 0};
    }
    if (handles.size() == 1 && !interrupt) {
      return {handles[0]->Wait(timeout), 0};
    }

    using Clock = std::chrono::steady_clock;
    const auto deadline = timeout == std::chrono::milliseconds::max()
                              ? Clock::time_point::max()
                              : Clock::now() + timeout;
    // Take each mutex once, in a stable order across all overlapping waits.
    // Selection still follows guest order, even when two handles alias.
    auto order = handles;
    if (interrupt) {
      order.push_back(interrupt);
    }
    const size_t requested = order.size();
    std::sort(order.begin(), order.end(), std::less<PosixConditionBase*>());
    order.erase(std::unique(order.begin(), order.end()), order.end());
    if (wait_all && order.size() != requested) {
      return {WaitResult::kFailed, 0};
    }

    std::vector<std::unique_lock<std::mutex>> locks;
    locks.reserve(order.size());
    std::shared_ptr<MultiWait> waiter;
    for (;;) {
      for (auto* handle : order) {
#if XE_PLATFORM_APPLE || XE_PLATFORM_ANDROID
        locks.emplace_back(handle->mutex_);
#else
        auto* native = handle->mutex_.native_handle();
        const int result = pthread_mutex_lock(native);
        if (result == EOWNERDEAD) {
          pthread_mutex_consistent(native);
        } else if (result != 0) {
          return {WaitResult::kFailed, 0};
        }
        locks.emplace_back(handle->mutex_, std::adopt_lock);
#endif
      }

      // The interrupt can wake even a wait-all with unsignaled handles.
      // Leave every object untouched when dispatching a user callback.
      if (interrupt && interrupt->signaled()) {
        return {WaitResult::kUserCallback, 0};
      }
      if (wait_all) {
        if (std::all_of(handles.begin(), handles.end(),
                        [](auto* handle) { return handle->signaled(); })) {
          for (auto* handle : handles) {
            handle->post_execution();
          }
          return {WaitResult::kSuccess, 0};
        }
      } else {
        for (size_t i = 0; i < handles.size(); ++i) {
          if (handles[i]->signaled()) {
            handles[i]->post_execution();
            return {WaitResult::kSuccess, i};
          }
        }
      }
      if (Clock::now() >= deadline) {
        return {WaitResult::kTimeout, 0};
      }
      if (!waiter) {
        // Subscribe while all conditions are locked. An early signal sets
        // notified even if this thread has not yet entered the wait.
        waiter = std::make_shared<MultiWait>();
        for (auto* handle : order) {
          auto& listeners = handle->multi_waiters_;
          listeners.erase(
              std::remove_if(listeners.begin(), listeners.end(),
                             [](const auto& w) { return w.expired(); }),
              listeners.end());
          listeners.emplace_back(waiter);
        }
      }
      locks.clear();
      std::unique_lock lock(waiter->mutex);
      auto notified = [&] { return waiter->notified; };
      if (deadline == Clock::time_point::max()) {
        waiter->condition.wait(lock, notified);
      } else if (!waiter->condition.wait_until(lock, deadline, notified)) {
        return {WaitResult::kTimeout, 0};
      }
      waiter->notified = false;
      // Recheck all predicates after a wake. Another waiting thread may
      // already have consumed an auto-reset event or semaphore.
    }
  }

  [[nodiscard]] virtual void* native_handle() const {
    return const_cast<std::condition_variable&>(cond_).native_handle();
  }

 private:
  struct MultiWait {
    std::mutex mutex;
    std::condition_variable condition;
    bool notified = false;
  };

  // Protected by mutex_. A timeout or a return from another handle ends the
  // wait without having to acquire the other handles during cleanup.
  std::vector<std::weak_ptr<MultiWait>> multi_waiters_;

 protected:
  // Called under this handle's mutex whenever it may have become signaled.
  void NotifyLocked() {
    cond_.notify_all();
    for (auto it = multi_waiters_.begin(); it != multi_waiters_.end();) {
      if (auto waiter = it->lock()) {
        std::lock_guard lock(waiter->mutex);
        if (!waiter->notified) {
          waiter->notified = true;
          waiter->condition.notify_one();
        }
        ++it;
      } else {
        it = multi_waiters_.erase(it);
      }
    }
  }

  [[nodiscard]] inline virtual bool signaled() const = 0;
  inline virtual void post_execution() = 0;
  std::condition_variable cond_;
  std::mutex mutex_;
};

// User callbacks are queued even while the target is not alertable. They run
// on that thread after releasing all wait locks, never in a signal handler.
class UserCallbacks final : public PosixConditionBase {
 public:
  void Enqueue(std::function<void()> callback) {
    std::lock_guard lock(mutex_);
    callbacks_.push_back(std::move(callback));
    NotifyLocked();
  }

  void SetGuestApcPending(bool pending) {
    std::lock_guard lock(mutex_);
    if (guest_apc_pending_ == pending) {
      return;
    }
    guest_apc_pending_ = pending;
    if (pending) {
      NotifyLocked();
    }
  }

  void Dispatch() {
    for (;;) {
      std::function<void()> callback;
      {
        std::lock_guard lock(mutex_);
        if (callbacks_.empty()) {
          return;
        }
        callback = std::move(callbacks_.front());
        callbacks_.pop_front();
      }
      callback();
    }
  }

  bool WaitFor(std::chrono::microseconds duration) {
    std::unique_lock lock(mutex_);
    return cond_.wait_for(lock, duration, [this] { return signaled(); });
  }

 private:
  bool Signal() override { return false; }
  bool signaled() const override {
    return guest_apc_pending_ || !callbacks_.empty();
  }
  void post_execution() override {}

  std::deque<std::function<void()>> callbacks_;
  bool guest_apc_pending_ = false;
};

static UserCallbacks* CurrentUserCallbacks();

SleepResult AlertableSleep(std::chrono::microseconds duration) {
  auto* callbacks = CurrentUserCallbacks();
  if (!callbacks) {
    Sleep(duration);
  } else if (callbacks->WaitFor(duration)) {
    callbacks->Dispatch();
    return SleepResult::kAlerted;
  }
  return SleepResult::kSuccess;
}

// There really is no native POSIX handle for a single wait/signal construct
// pthreads is at a lower level with more handles for such a mechanism.
// This simple wrapper class functions as our handle and uses conditional
// variables for waits and signals.
template <typename T>
class PosixCondition {};

template <>
class PosixCondition<Event> : public PosixConditionBase {
 public:
  PosixCondition(bool manual_reset, bool initial_state)
      : signal_(initial_state), manual_reset_(manual_reset) {}
  ~PosixCondition() override = default;

  bool Signal() override {
    Exchange(true);
    return true;
  }

  bool Exchange(bool state) {
    std::lock_guard lock(mutex_);
    const bool previous = signal_;
    signal_ = state;
    if (state) {
      NotifyLocked();
    }
    return previous;
  }

  EventInfo Query() {
    std::lock_guard lock(mutex_);
    return {manual_reset_ ? 0u : 1u, signal_ ? 1u : 0u};
  }

 private:
  [[nodiscard]] bool signaled() const override { return signal_; }
  void post_execution() override {
    if (!manual_reset_) {
      signal_ = false;
    }
  }
  bool signal_;
  const bool manual_reset_;
};

template <>
class PosixCondition<Semaphore> final : public PosixConditionBase {
 public:
  PosixCondition(uint32_t initial_count, uint32_t maximum_count)
      : count_(initial_count), maximum_count_(maximum_count) {}

  bool Signal() override { return Release(1, nullptr); }

  bool Release(uint32_t release_count, int* out_previous_count) {
    auto lock = std::unique_lock(mutex_);
    // Validate that releasing would not exceed the maximum count
    if (release_count > maximum_count_ - count_) {
      return false;
    }
    if (out_previous_count) *out_previous_count = count_;
    count_ += release_count;
    NotifyLocked();
    return true;
  }

 private:
  [[nodiscard]] bool signaled() const override { return count_ > 0; }
  void post_execution() override { --count_; }
  uint32_t count_;
  const uint32_t maximum_count_;
};

template <>
class PosixCondition<Mutant> final : public PosixConditionBase {
 public:
  explicit PosixCondition(bool initial_owner) : count_(0) {
    if (initial_owner) {
      count_ = 1;
      owner_ = std::this_thread::get_id();
    }
  }

  bool Signal() override { return Release(); }

  bool Release() {
    auto lock = std::unique_lock(mutex_);
    if (owner_ == std::this_thread::get_id() && count_ > 0) {
      --count_;
      // Free to be acquired by another thread
      if (count_ == 0) {
        NotifyLocked();
      }
      return true;
    }
    return false;
  }

  [[nodiscard]] void* native_handle() const override {
    return const_cast<std::mutex&>(mutex_).native_handle();
  }

 private:
  [[nodiscard]] bool signaled() const override {
    return count_ == 0 || owner_ == std::this_thread::get_id();
  }
  void post_execution() override {
    count_++;
    owner_ = std::this_thread::get_id();
  }
  uint32_t count_;
  std::thread::id owner_;
};

template <>
class PosixCondition<Timer> final : public PosixConditionBase {
 public:
  explicit PosixCondition(bool manual_reset)
      : callback_(nullptr), signal_(false), manual_reset_(manual_reset) {}

  ~PosixCondition() override { Cancel(); }

  bool Signal() override {
    std::lock_guard lock(mutex_);
    signal_ = true;
    NotifyLocked();
    return true;
  }

  void SetOnce(std::chrono::steady_clock::time_point due_time,
               std::function<void()> opt_callback) {
    Cancel();

    std::lock_guard lock(mutex_);

    callback_ = std::move(opt_callback);
    signal_ = false;
    wait_item_ = QueueTimerOnce(&CompletionRoutine, this, due_time);
  }

  void SetRepeating(std::chrono::steady_clock::time_point due_time,
                    std::chrono::milliseconds period,
                    std::function<void()> opt_callback) {
    Cancel();

    std::lock_guard lock(mutex_);

    callback_ = std::move(opt_callback);
    signal_ = false;
    wait_item_ =
        QueueTimerRecurring(&CompletionRoutine, this, due_time, period);
  }

  void Cancel() const {
    if (auto wait_item = wait_item_.lock()) {
      wait_item->Disarm();
    }
  }

  [[nodiscard]] void* native_handle() const override {
    assert_always();
    return nullptr;
  }

 private:
  static void CompletionRoutine(void* userdata) {
    assert_not_null(userdata);
    auto timer = static_cast<PosixCondition*>(userdata);
    timer->Signal();
    // As the callback may reset the timer, store local.
    std::function<void()> callback;
    {
      std::lock_guard lock(timer->mutex_);
      callback = timer->callback_;
    }
    if (callback) {
      callback();
    }
  }

  [[nodiscard]] bool signaled() const override { return signal_; }
  void post_execution() override {
    if (!manual_reset_) {
      signal_ = false;
    }
  }
  std::weak_ptr<TimerQueueWaitItem> wait_item_;
  std::function<void()> callback_;
  bool signal_;  // Protected by mutex_
  const bool manual_reset_;
};

struct ThreadStartData {
  std::function<void()> start_routine;
  bool create_suspended;
  Thread* thread_obj;
};

template <>
class PosixCondition<Thread> final : public PosixConditionBase {
  enum class State {
    kUninitialized,
    kRunning,
    kSuspended,
    kFinished,
  };

 public:
  PosixCondition()
      : thread_(0),
        signaled_(false),
        exit_code_(0),
        state_(State::kUninitialized),
        suspend_count_(0),
        joinable_(false) {
#if XE_PLATFORM_ANDROID
    android_pre_api_26_name_[0] = '\0';
#endif
  }
  bool Initialize(Thread::CreationParameters params,
                  ThreadStartData* start_data) {
    start_data->create_suspended = params.create_suspended;

    auto attempt_create = [&](size_t stack_size, bool use_custom_stack_size) {
      pthread_attr_t attr;
      int result = pthread_attr_init(&attr);
      if (result != 0) {
        return result;
      }

      if (use_custom_stack_size) {
        result = pthread_attr_setstacksize(&attr, stack_size);
        if (result != 0) {
          pthread_attr_destroy(&attr);
          return result;
        }
      }

      if (params.initial_priority != 0) {
        sched_param sched{};
        sched.sched_priority = params.initial_priority + 1;
        result = pthread_attr_setschedpolicy(&attr, SCHED_FIFO);
        if (result != 0) {
          pthread_attr_destroy(&attr);
          return result;
        }
        result = pthread_attr_setschedparam(&attr, &sched);
        if (result != 0) {
          pthread_attr_destroy(&attr);
          return result;
        }
      }

      result = pthread_create(&thread_, &attr, ThreadStartRoutine, start_data);
      joinable_ = result == 0;
      pthread_attr_destroy(&attr);
      return result;
    };

    int result = attempt_create(params.stack_size, true);
    if (result == 0) {
      return true;
    }

#if XE_PLATFORM_IOS
    XELOGW(
        "pthread_create failed (stack=0x{:X}, err={} '{}'); "
        "retrying with smaller stack",
        static_cast<uint32_t>(params.stack_size), result,
        std::strerror(result));
    // iOS can fail thread creation under memory pressure if requested stack
    // size is too large. Retry with progressively smaller stacks before giving
    // up.
    size_t retry_stack_size = params.stack_size / 2;
    constexpr size_t kMinRetryStackSize = size_t(1) * 1024 * 1024;
    while (retry_stack_size >= kMinRetryStackSize) {
      result = attempt_create(retry_stack_size, true);
      if (result == 0) {
        XELOGW("pthread_create succeeded with fallback stack size 0x{:X}",
               static_cast<uint32_t>(retry_stack_size));
        return true;
      }
      retry_stack_size /= 2;
    }

    // Final attempt using platform default stack size.
    result = attempt_create(0, false);
    if (result == 0) {
      XELOGW(
          "pthread_create succeeded using platform default stack size after "
          "fallback retries");
      return true;
    }
#endif

    XELOGE("pthread_create failed (stack=0x{:X}, err={} '{}')",
           static_cast<uint32_t>(params.stack_size), result,
           std::strerror(result));
    return false;
  }

  /// Constructor for existing thread. This should only happen once called by
  /// Thread::GetCurrentThread() on the main thread
  explicit PosixCondition(pthread_t thread)
      : thread_(thread),
        signaled_(false),
        exit_code_(0),
        state_(State::kRunning),
        suspend_count_(0),
        joinable_(false) {
#if XE_PLATFORM_ANDROID
    android_pre_api_26_name_[0] = '\0';
#endif
  }

  ~PosixCondition() override {
    // A guest may close its handle without ever waiting. The last reference
    // can go away in the thread's own exit cleanup, where joining would
    // deadlock. Detach so pthreads can reclaim the stack when it exits.
    if (joinable_) {
      pthread_detach(thread_);
    }
  }

  bool Signal() override { return true; }

  std::string name() const {
    WaitStarted();
    auto result = std::array<char, 17>{'\0'};
    std::unique_lock lock(state_mutex_);
    if (state_ != State::kUninitialized && state_ != State::kFinished) {
#if XE_PLATFORM_ANDROID
      // pthread_getname_np was added in API 26 - below that, store the name in
      // this object, which may be only modified through Xenia threading, but
      // should be enough in most cases.
      if (android_pthread_getname_np_) {
        if (android_pthread_getname_np_(thread_, result.data(),
                                        result.size() - 1) != 0) {
          assert_always();
        }
      } else {
        std::lock_guard<std::mutex> lock(android_pre_api_26_name_mutex_);
        std::strcpy(result.data(), android_pre_api_26_name_);
      }
#else
      if (pthread_getname_np(thread_, result.data(), result.size() - 1) != 0) {
        assert_always();
      }
#endif
    }
    return std::string(result.data());
  }

  void set_name(const std::string& name) const {
    WaitStarted();
    std::unique_lock<std::mutex> lock(state_mutex_);
    if (state_ != State::kUninitialized && state_ != State::kFinished) {
#if XE_PLATFORM_APPLE
      // macOS can only set the current thread's name.
      if (pthread_self() == thread_) {
        pthread_setname_np(std::string(name).c_str());
      }
#else
      pthread_setname_np(thread_, std::string(name).c_str());
#if XE_PLATFORM_ANDROID
      SetAndroidPreApi26Name(name);
#endif
#endif
    }
  }

#if XE_PLATFORM_ANDROID
  void SetAndroidPreApi26Name(const std::string_view name) const {
    if (android_pthread_getname_np_) {
      return;
    }
    std::lock_guard<std::mutex> lock(android_pre_api_26_name_mutex_);
    xe::string_util::copy_truncating(android_pre_api_26_name_, name,
                                     xe::countof(android_pre_api_26_name_));
  }
#endif

  uint32_t system_id() const {
#if XE_PLATFORM_APPLE
    return static_cast<uint32_t>(pthread_mach_thread_np(thread_));
#else
    return static_cast<uint32_t>(thread_);
#endif
  }

  uint64_t affinity_mask() const {
    WaitStarted();
    std::lock_guard lock(state_mutex_);
    if (state_ == State::kFinished) {
      return 0;
    }
#if XE_PLATFORM_APPLE
    // Thread affinity is not supported on macOS.
    return 0;
#else
    cpu_set_t cpu_set;
#if XE_PLATFORM_ANDROID
    if (sched_getaffinity(pthread_gettid_np(thread_), sizeof(cpu_set_t),
                          &cpu_set) != 0) {
      assert_always();
    }
#else
    if (pthread_getaffinity_np(thread_, sizeof(cpu_set_t), &cpu_set) != 0) {
      assert_always();
    }
#endif
    uint64_t result = 0;
    auto cpu_count = std::min(CPU_SETSIZE, 64);
    for (auto i = 0u; i < cpu_count; i++) {
      auto set = CPU_ISSET(i, &cpu_set);
      result |= uint64_t(set != 0) << i;
    }
    return result;
#endif
  }

  void set_affinity_mask(uint64_t mask) const {
    WaitStarted();
    std::lock_guard lock(state_mutex_);
    if (state_ == State::kFinished) {
      return;
    }
#if XE_PLATFORM_APPLE
    // Thread affinity is not supported on macOS.
    (void)mask;
    return;
#else
    cpu_set_t cpu_set;
    CPU_ZERO(&cpu_set);
    for (auto i = 0u; i < 64; i++) {
      if (mask & (uint64_t(1) << i)) {
        CPU_SET(i, &cpu_set);
      }
    }
#if XE_PLATFORM_ANDROID
    if (sched_setaffinity(pthread_gettid_np(thread_), sizeof(cpu_set_t),
                          &cpu_set) != 0) {
      assert_always();
    }
#else
    if (pthread_setaffinity_np(thread_, sizeof(cpu_set_t), &cpu_set) != 0) {
      assert_always();
    }
#endif
#endif
  }

  int priority() const {
    WaitStarted();
    std::lock_guard lock(state_mutex_);
    if (state_ == State::kFinished) {
      return -1;
    }
    int policy;
    sched_param param{};
    int ret = pthread_getschedparam(thread_, &policy, &param);
    if (ret != 0) {
      return -1;
    }

    return param.sched_priority;
  }

  void set_priority(int new_priority) const {
    WaitStarted();
    std::lock_guard lock(state_mutex_);
    if (state_ == State::kFinished) {
      return;
    }
    sched_param param{};
    param.sched_priority = new_priority;
    int res = pthread_setschedparam(thread_, SCHED_FIFO, &param);
    if (res != 0) {
      switch (res) {
        case EPERM:
          XELOGW("Permission denied while setting priority");
          break;
        case EINVAL:
          assert_always();
        default:
          XELOGW("Unknown error while setting priority");
      }
    }
  }

  UserCallbacks& callbacks() { return callbacks_; }

  bool Resume(uint32_t* out_previous_suspend_count = nullptr) {
    if (out_previous_suspend_count) {
      *out_previous_suspend_count = 0;
    }
    WaitStarted();
    std::unique_lock lock(state_mutex_);
    if (state_ != State::kSuspended || !suspend_count_) {
      return false;
    }
    if (out_previous_suspend_count) {
      *out_previous_suspend_count = suspend_count_;
    }
    if (--suspend_count_ == 0) {
      state_ = State::kRunning;
#if XE_PLATFORM_ANDROID
      // The signal handler cannot take a mutex. Wake it separately from
      // threads waiting at startup or voluntarily suspending themselves.
      syscall(SYS_futex, &suspend_count_, FUTEX_WAKE_PRIVATE, 1, nullptr,
              nullptr, 0);
#endif
      state_signal_.notify_all();
    }
    return true;
  }

  bool Suspend(uint32_t* out_previous_suspend_count = nullptr) {
    if (out_previous_suspend_count) {
      *out_previous_suspend_count = 0;
    }
    WaitStarted();
    std::unique_lock lock(state_mutex_);
    if (state_ == State::kFinished || suspend_count_ == UINT32_MAX) {
      return false;
    }
    if (out_previous_suspend_count) {
      *out_previous_suspend_count = suspend_count_;
    }
    if (++suspend_count_ != 1) {
      return true;
    }
    state_ = State::kSuspended;
    if (pthread_equal(thread_, pthread_self())) {
      state_signal_.wait(lock, [this] { return suspend_count_ == 0; });
      return true;
    }
    // Keep the state lock through delivery. A normal exit cannot publish
    // completion and let a waiter join (and retire) the pthread meanwhile.
    if (pthread_kill(thread_, GetSystemSignal(SignalType::kThreadSuspend))) {
      suspend_count_ = 0;
      state_ = State::kRunning;
      return false;
    }
    return true;
  }

  void Terminate(int exit_code) {
    bool is_current_thread = pthread_self() == thread_;
    {
      std::unique_lock lock(state_mutex_);
      if (state_ == State::kFinished) {
        if (is_current_thread) {
          // This is really bad. Some thread must have called Terminate() on us
          // just before we decided to terminate ourselves
          assert_always();
          for (;;) {
            // Wait for pthread_cancel() to actually happen.
          }
        }
        return;
      }
      state_ = State::kFinished;
    }

    {
      std::lock_guard lock(mutex_);

      exit_code_ = exit_code;
      signaled_ = true;
      NotifyLocked();
    }
    if (is_current_thread) {
#if XE_PLATFORM_APPLE && !XE_PLATFORM_IOS && defined(__aarch64__)
      pthread_jit_write_protect_np(1);
#endif
      pthread_exit(reinterpret_cast<void*>(exit_code));
    }
#ifdef XE_PLATFORM_ANDROID
    if (pthread_kill(thread_, GetSystemSignal(SignalType::kThreadTerminate)) !=
        0) {
      assert_always();
    }
#else
    if (pthread_cancel(thread_) != 0) {
      assert_always();
    }
#endif
  }

  void WaitStarted() const {
    std::unique_lock lock(state_mutex_);
    state_signal_.wait(lock,
                       [this] { return state_ != State::kUninitialized; });
  }

  void WaitSuspended() {
#if XE_PLATFORM_ANDROID
    // A signal may interrupt the thread inside libc or a lock operation.
    // Wait on the counter directly and recheck after a wake or an early
    // Resume that races the futex comparison. Preserve the caller's errno.
    static_assert(std::atomic<uint32_t>::is_always_lock_free);
    static_assert(sizeof(suspend_count_) == sizeof(uint32_t));
    const int saved_errno = errno;
    while (uint32_t count = suspend_count_.load(std::memory_order_acquire)) {
      syscall(SYS_futex, &suspend_count_, FUTEX_WAIT_PRIVATE, count, nullptr,
              nullptr, 0);
    }
    errno = saved_errno;
#else
    std::unique_lock lock(state_mutex_);
    state_signal_.wait(lock, [this] { return suspend_count_ == 0; });
#endif
  }

  void* native_handle() const override {
    return reinterpret_cast<void*>(thread_);
  }

 private:
  static void* ThreadStartRoutine(void* parameter);
  bool signaled() const override { return signaled_; }
  void post_execution() override {
    if (joinable_ && pthread_join(thread_, nullptr) == 0) {
      joinable_ = false;
    }
  }
  pthread_t thread_;
  bool signaled_;
  int exit_code_;
  State state_;             // Protected by state_mutex_
  // Mutations are serialized by state_mutex_. The Android suspend signal
  // handler also reads this without locking.
#if XE_PLATFORM_ANDROID
  alignas(4) std::atomic<uint32_t> suspend_count_;
#else
  uint32_t suspend_count_;
#endif
  bool joinable_;           // Own a created thread until joined or detached.
  mutable std::mutex state_mutex_;
  mutable std::condition_variable state_signal_;
  UserCallbacks callbacks_;
#if XE_PLATFORM_ANDROID
  // Name accessible via name() on Android before API 26 which added
  // pthread_getname_np.
  mutable std::mutex android_pre_api_26_name_mutex_;
  mutable char android_pre_api_26_name_[16];
#endif
};

class PosixWaitHandle {
 public:
  virtual ~PosixWaitHandle() = default;
  virtual PosixConditionBase& condition() = 0;
};

// This wraps a condition object as our handle because posix has no single
// native handle for higher level concurrency constructs such as semaphores
template <typename T>
class PosixConditionHandle : public T, public PosixWaitHandle {
 public:
  PosixConditionHandle() = default;
  explicit PosixConditionHandle(bool);
  explicit PosixConditionHandle(pthread_t thread);
  PosixConditionHandle(bool manual_reset, bool initial_state);
  PosixConditionHandle(uint32_t initial_count, uint32_t maximum_count);
  ~PosixConditionHandle() override = default;

  PosixCondition<T>& condition() override { return handle_; }
  [[nodiscard]] void* native_handle() const override {
    return handle_.native_handle();
  }

 protected:
  PosixCondition<T> handle_;
  friend PosixCondition<T>;
};

template <>
PosixConditionHandle<Semaphore>::PosixConditionHandle(uint32_t initial_count,
                                                      uint32_t maximum_count)
    : handle_(initial_count, maximum_count) {}

template <>
PosixConditionHandle<Mutant>::PosixConditionHandle(bool initial_owner)
    : handle_(initial_owner) {}

template <>
PosixConditionHandle<Timer>::PosixConditionHandle(bool manual_reset)
    : handle_(manual_reset) {}

template <>
PosixConditionHandle<Event>::PosixConditionHandle(bool manual_reset,
                                                  bool initial_state)
    : handle_(manual_reset, initial_state) {}

template <>
PosixConditionHandle<Thread>::PosixConditionHandle(pthread_t thread)
    : handle_(thread) {}

static std::pair<WaitResult, size_t> WaitForConditions(
    std::vector<PosixConditionBase*>&& handles, bool wait_all,
    UserCallbacks* callbacks, std::chrono::milliseconds timeout) {
  auto result = PosixConditionBase::WaitMultiple(std::move(handles), wait_all,
                                                 timeout, callbacks);
  if (result.first == WaitResult::kUserCallback) {
    callbacks->Dispatch();
  }
  return result;
}

static WaitResult WaitForCondition(PosixConditionBase& handle,
                                   bool is_alertable,
                                   std::chrono::milliseconds timeout) {
  auto* callbacks = is_alertable ? CurrentUserCallbacks() : nullptr;
  if (!callbacks) {
    return handle.Wait(timeout);
  }
  return WaitForConditions({&handle}, false, callbacks, timeout).first;
}

WaitResult Wait(WaitHandle* wait_handle, bool is_alertable,
                std::chrono::milliseconds timeout) {
  auto posix_wait_handle = dynamic_cast<PosixWaitHandle*>(wait_handle);
  if (posix_wait_handle == nullptr) {
    return WaitResult::kFailed;
  }
  return WaitForCondition(posix_wait_handle->condition(), is_alertable,
                          timeout);
}

WaitResult SignalAndWait(WaitHandle* wait_handle_to_signal,
                         WaitHandle* wait_handle_to_wait_on, bool is_alertable,
                         std::chrono::milliseconds timeout) {
  auto result = WaitResult::kFailed;
  auto posix_wait_handle_to_signal =
      dynamic_cast<PosixWaitHandle*>(wait_handle_to_signal);
  auto posix_wait_handle_to_wait_on =
      dynamic_cast<PosixWaitHandle*>(wait_handle_to_wait_on);
  if (posix_wait_handle_to_signal == nullptr ||
      posix_wait_handle_to_wait_on == nullptr) {
    return WaitResult::kFailed;
  }
  if (posix_wait_handle_to_signal->condition().Signal()) {
    result = WaitForCondition(posix_wait_handle_to_wait_on->condition(),
                              is_alertable, timeout);
  }
  return result;
}

std::pair<WaitResult, size_t> WaitMultiple(WaitHandle* wait_handles[],
                                           size_t wait_handle_count,
                                           bool wait_all, bool is_alertable,
                                           std::chrono::milliseconds timeout) {
  std::vector<PosixConditionBase*> conditions;
  conditions.reserve(wait_handle_count);
  for (size_t i = 0u; i < wait_handle_count; ++i) {
    auto handle = dynamic_cast<PosixWaitHandle*>(wait_handles[i]);
    if (handle == nullptr) {
      return std::make_pair(WaitResult::kFailed, 0);
    }
    conditions.push_back(&handle->condition());
  }
  return WaitForConditions(std::move(conditions), wait_all,
                           is_alertable ? CurrentUserCallbacks() : nullptr,
                           timeout);
}

class PosixEvent final : public PosixConditionHandle<Event> {
 public:
  PosixEvent(bool manual_reset, bool initial_state)
      : PosixConditionHandle(manual_reset, initial_state) {}
  ~PosixEvent() override = default;
  bool Set() override { return handle_.Exchange(true); }
  bool Reset() override { return handle_.Exchange(false); }
  EventInfo Query() override { return handle_.Query(); }
  bool Pulse() override {
    using namespace std::chrono_literals;
    const bool previous = Set();
    MaybeYield();
    Sleep(10us);
    Reset();
    return previous;
  }
};

std::unique_ptr<Event> Event::CreateManualResetEvent(bool initial_state) {
  return std::make_unique<PosixEvent>(true, initial_state);
}

std::unique_ptr<Event> Event::CreateAutoResetEvent(bool initial_state) {
  return std::make_unique<PosixEvent>(false, initial_state);
}

class PosixSemaphore final : public PosixConditionHandle<Semaphore> {
 public:
  PosixSemaphore(int initial_count, int maximum_count)
      : PosixConditionHandle(static_cast<uint32_t>(initial_count),
                             static_cast<uint32_t>(maximum_count)) {}
  ~PosixSemaphore() override = default;
  bool Release(int release_count, int* out_previous_count) override {
    if (release_count < 1) {
      return false;
    }
    return handle_.Release(static_cast<uint32_t>(release_count),
                           out_previous_count);
  }
};

std::unique_ptr<Semaphore> Semaphore::Create(int initial_count,
                                             int maximum_count) {
  if (initial_count < 0 || initial_count > maximum_count ||
      maximum_count <= 0) {
    return nullptr;
  }
  return std::make_unique<PosixSemaphore>(initial_count, maximum_count);
}

class PosixMutant final : public PosixConditionHandle<Mutant> {
 public:
  explicit PosixMutant(bool initial_owner)
      : PosixConditionHandle(initial_owner) {}
  ~PosixMutant() override = default;
  bool Release() override { return handle_.Release(); }
};

std::unique_ptr<Mutant> Mutant::Create(bool initial_owner) {
  return std::make_unique<PosixMutant>(initial_owner);
}

class PosixTimer final : public PosixConditionHandle<Timer> {
  using WClock_ = WClock_;
  using GClock_ = GClock_;

 public:
  explicit PosixTimer(bool manual_reset) : PosixConditionHandle(manual_reset) {}
  ~PosixTimer() override = default;

  bool SetOnceAfter(xe::chrono::hundrednanoseconds rel_time,
                    std::function<void()> opt_callback = nullptr) override {
    return SetOnceAt(GClock_::now() + rel_time, std::move(opt_callback));
  }
  bool SetOnceAt(WClock_::time_point due_time,
                 std::function<void()> opt_callback = nullptr) override {
    return SetOnceAt(date::clock_cast<GClock_>(due_time),
                     std::move(opt_callback));
  };
  bool SetOnceAt(GClock_::time_point due_time,
                 std::function<void()> opt_callback = nullptr) override {
    handle_.SetOnce(due_time, std::move(opt_callback));
    return true;
  }

  bool SetRepeatingAfter(
      xe::chrono::hundrednanoseconds rel_time, std::chrono::milliseconds period,
      std::function<void()> opt_callback = nullptr) override {
    return SetRepeatingAt(GClock_::now() + rel_time, period,
                          std::move(opt_callback));
  }
  bool SetRepeatingAt(WClock_::time_point due_time,
                      std::chrono::milliseconds period,
                      std::function<void()> opt_callback = nullptr) override {
    return SetRepeatingAt(date::clock_cast<GClock_>(due_time), period,
                          std::move(opt_callback));
  }
  bool SetRepeatingAt(GClock_::time_point due_time,
                      std::chrono::milliseconds period,
                      std::function<void()> opt_callback = nullptr) override {
    handle_.SetRepeating(due_time, period, std::move(opt_callback));
    return true;
  }
  bool Cancel() override {
    handle_.Cancel();
    return true;
  }
};

std::unique_ptr<Timer> Timer::CreateManualResetTimer() {
  return std::make_unique<PosixTimer>(true);
}

std::unique_ptr<Timer> Timer::CreateSynchronizationTimer() {
  return std::make_unique<PosixTimer>(false);
}

class PosixThread final : public PosixConditionHandle<Thread> {
 public:
  PosixThread() = default;
  explicit PosixThread(pthread_t thread) : PosixConditionHandle(thread) {}
  ~PosixThread() override = default;

  bool Initialize(CreationParameters params,
                  std::function<void()> start_routine) {
    auto start_data =
        new ThreadStartData({std::move(start_routine), false, this});
    if (!handle_.Initialize(params, start_data)) {
      delete start_data;
      return false;
    }
    return true;
  }

  void set_name(std::string name) override {
    handle_.WaitStarted();
    std::lock_guard lock(name_mutex_);
    Thread::set_name(name);
    if (name.length() > 15) {
      name = name.substr(0, 15);
    }
    handle_.set_name(name);
  }

  uint32_t system_id() const override { return handle_.system_id(); }

  uint64_t affinity_mask() override { return handle_.affinity_mask(); }
  void set_affinity_mask(uint64_t mask) override {
    handle_.set_affinity_mask(mask);
  }

  int priority() override { return handle_.priority(); }
  void set_priority(int new_priority) override {
    handle_.set_priority(new_priority);
  }

  void QueueUserCallback(std::function<void()> callback) override {
    handle_.callbacks().Enqueue(std::move(callback));
  }
#if XE_PLATFORM_ANDROID
  void SetGuestApcPending(bool pending) override {
    handle_.callbacks().SetGuestApcPending(pending);
  }
#endif

  bool Resume(uint32_t* out_previous_suspend_count) override {
    return handle_.Resume(out_previous_suspend_count);
  }

  bool Suspend(uint32_t* out_previous_suspend_count) override {
    return handle_.Suspend(out_previous_suspend_count);
  }

  void Terminate(int exit_code) override { handle_.Terminate(exit_code); }

  void WaitSuspended() { handle_.WaitSuspended(); }

 private:
  mutable std::mutex name_mutex_;
};

thread_local PosixThread* current_thread_ = nullptr;

static UserCallbacks* CurrentUserCallbacks() {
  if (!current_thread_) {
    return nullptr;
  }
  return &current_thread_->condition().callbacks();
}

void* PosixCondition<Thread>::ThreadStartRoutine(void* parameter) {
#if !XE_PLATFORM_ANDROID
  if (pthread_setcanceltype(PTHREAD_CANCEL_ASYNCHRONOUS, nullptr) != 0) {
    assert_always();
  }
#endif
  threading::set_name("");

  auto start_data = static_cast<ThreadStartData*>(parameter);
  assert_not_null(start_data);
  assert_not_null(start_data->thread_obj);

  auto thread = dynamic_cast<PosixThread*>(start_data->thread_obj);
  auto start_routine = std::move(start_data->start_routine);
  auto create_suspended = start_data->create_suspended;
  delete start_data;

  current_thread_ = thread;
  {
    std::unique_lock lock(thread->handle_.state_mutex_);
    // Resume waits for a published state. Publish the initial suspension
    // count under the same lock, or a fast Resume can see kSuspended with
    // a zero count and leave the new thread waiting indefinitely.
    thread->handle_.suspend_count_ = create_suspended ? 1 : 0;
    thread->handle_.state_ =
        create_suspended ? State::kSuspended : State::kRunning;
    thread->handle_.state_signal_.notify_all();
    if (create_suspended) {
      thread->handle_.state_signal_.wait(
          lock, [thread] { return thread->handle_.suspend_count_ == 0; });
      thread->handle_.state_ = State::kRunning;
    }
  }

  start_routine();

  {
    std::unique_lock lock(thread->handle_.state_mutex_);
    thread->handle_.state_ = State::kFinished;
  }

  std::unique_lock lock(thread->handle_.mutex_);
  thread->handle_.exit_code_ = 0;
  thread->handle_.signaled_ = true;
  thread->handle_.NotifyLocked();

  current_thread_ = nullptr;
  return nullptr;
}

std::unique_ptr<Thread> Thread::Create(CreationParameters params,
                                       std::function<void()> start_routine) {
  if (!install_signal_handler(SignalType::kThreadSuspend)) {
    return nullptr;
  }
#if XE_PLATFORM_ANDROID
  if (!install_signal_handler(SignalType::kThreadTerminate)) {
    return nullptr;
  }
#endif
  auto thread = std::make_unique<PosixThread>();
  if (!thread->Initialize(params, std::move(start_routine))) return nullptr;
  assert_not_null(thread);
  return thread;
}

Thread* Thread::GetCurrentThread() {
  if (current_thread_) {
    return current_thread_;
  }

  // Should take this route only for threads not created by Thread::Create.
  // The only thread not created by Thread::Create should be the main thread.
  pthread_t handle = pthread_self();

  current_thread_ = new PosixThread(handle);
  // TODO(bwrsandman): Disabling deleting thread_local current thread to prevent
  //                   assert in destructor. Since this is thread local, the
  //                   "memory leaking" is controlled.
  // atexit([] { delete current_thread_; });

  return current_thread_;
}

void Thread::Exit(int exit_code) {
  if (current_thread_) {
    current_thread_->Terminate(exit_code);
  } else {
    // Should only happen with the main thread
#if XE_PLATFORM_APPLE && !XE_PLATFORM_IOS && defined(__aarch64__)
    pthread_jit_write_protect_np(1);
#endif
    pthread_exit(reinterpret_cast<void*>(exit_code));
  }
  // Function must not return
  assert_always();
}

void set_name(const std::string_view name) {
#if XE_PLATFORM_APPLE
  pthread_setname_np(std::string(name).c_str());
#else
  pthread_setname_np(pthread_self(), std::string(name).c_str());
#if XE_PLATFORM_ANDROID
  if (!android_pthread_getname_np_ && current_thread_) {
    current_thread_->condition().SetAndroidPreApi26Name(name);
  }
#endif
#endif
}

static void signal_handler(int signal, siginfo_t* info, void* /*context*/) {
  switch (GetSystemSignalType(signal)) {
    case SignalType::kThreadSuspend: {
      if (!current_thread_) {
        // current_thread_ is NULL - this can happen if the signal arrives
        // before the thread has initialized or after it has exited.
        return;
      }
      current_thread_->WaitSuspended();
    } break;
#if XE_PLATFORM_ANDROID
    case SignalType::kThreadTerminate: {
      pthread_exit(reinterpret_cast<void*>(-1));
    } break;
#endif
    default:
      assert_always();
  }
}

}  // namespace threading
}  // namespace xe
