/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/gpu/shared_memory.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <new>

#include "xenia/base/assert.h"
#include "xenia/base/bit_range.h"
#include "xenia/base/logging.h"
#include "xenia/base/profiling.h"

namespace {

XE_FORCEINLINE uint64_t LoadValidFlag(uint64_t* ptr) {
#if XE_PLATFORM_ANDROID
  return __atomic_load_n(ptr, __ATOMIC_RELAXED);
#else
  return std::atomic_ref<uint64_t>(*ptr).load(std::memory_order_relaxed);
#endif
}

XE_FORCEINLINE void StoreValidFlag(uint64_t* ptr, uint64_t value) {
#if XE_PLATFORM_ANDROID
  __atomic_store_n(ptr, value, __ATOMIC_RELAXED);
#else
  std::atomic_ref<uint64_t>(*ptr).store(value, std::memory_order_relaxed);
#endif
}

XE_FORCEINLINE void OrValidFlag(uint64_t* ptr, uint64_t value) {
#if XE_PLATFORM_ANDROID
  __atomic_fetch_or(ptr, value, __ATOMIC_RELAXED);
#else
  std::atomic_ref<uint64_t>(*ptr).fetch_or(value, std::memory_order_relaxed);
#endif
}

XE_FORCEINLINE void AndValidFlag(uint64_t* ptr, uint64_t value) {
#if XE_PLATFORM_ANDROID
  __atomic_fetch_and(ptr, value, __ATOMIC_RELAXED);
#else
  std::atomic_ref<uint64_t>(*ptr).fetch_and(value, std::memory_order_relaxed);
#endif
}

}  // namespace

namespace xe {
namespace gpu {

// Keep the exact bytes sent to the GPU, never just a hash. Assign slots in
// upload order so buffers at regular guest address intervals don't evict
// each other. Large streaming uploads bypass the bounded working set.
struct SharedMemory::CpuUploadCache {
  static constexpr uint32_t kPageSize = 4096;
  static constexpr uint32_t kSlots = 4096;
  static constexpr uint32_t kMaxPages = 512;
  static_assert(kSlots < UINT16_MAX);
  std::array<uint16_t, kBufferSize / kPageSize> slots;
  std::array<uint32_t, kSlots> owners;
  uint32_t next;
  alignas(XE_HOST_CACHE_LINE_SIZE) uint8_t bytes[kSlots * kPageSize];

  CpuUploadCache() { Clear(); }
  void Clear() {
    slots.fill(UINT16_MAX);
    owners.fill(UINT32_MAX);
    next = 0;
  }
  void Invalidate(uint32_t first, uint32_t last) {
    std::fill_n(slots.data() + first, last - first + 1, UINT16_MAX);
  }

  uint8_t* Find(uint32_t first, uint32_t count) {
    const uint32_t slot = slots[first];
    if (count > kMaxPages || slot + count > kSlots) {
      return nullptr;
    }
    for (uint32_t i = 0; i < count; ++i) {
      // A range may have been split, replaced or invalidated in the middle.
      if (slots[first + i] != slot + i || owners[slot + i] != first + i) {
        return nullptr;
      }
    }
    return bytes + slot * kPageSize;
  }

  uint8_t* Store(uint32_t first, uint32_t count, uint8_t* src) {
    if (count > kMaxPages) {
      Invalidate(first, first + count - 1);
      return src;
    }
    uint8_t* dest = Find(first, count);
    if (!dest) {
      if (next + count > kSlots) {
        next = 0;
      }
      dest = bytes + next * kPageSize;
      for (uint32_t i = 0; i < count; ++i) {
        slots[first + i] = uint16_t(next + i);
        owners[next + i] = first + i;
      }
      next += count;
    }
    std::memcpy(dest, src, count * kPageSize);
    return dest;
  }
};

SharedMemory::SharedMemory(Memory& memory) : memory_(memory) {
#if XE_PLATFORM_ANDROID
  // Uploads must start on a guest page. Rounding an index buffer down to
  // 16 KiB can point at an entirely unrelated, uncommitted allocation.
  // PhysicalHeap already expands write watches to the host page size.
  page_size_log2_ = 12;
#else
  page_size_log2_ = xe::log2_ceil(uint32_t(xe::memory::page_size()));
#endif
}

SharedMemory::~SharedMemory() { ShutdownCommon(); }

bool SharedMemory::InitializeCommon(bool cache_cpu_uploads) {
  // Alternating valid and invalid pages give at most one range per pair.
  if (!upload_ranges_.data() ||
      (kBufferSize >> page_size_log2_) > MAX_UPLOAD_RANGES * 2) {
    XELOGE("SharedMemory: Unable to allocate sufficient upload ranges");
    return false;
  }
  size_t num_system_page_flags_entries =
      ((kBufferSize >> page_size_log2_) + 63) / 64;
  num_system_page_flags_ = static_cast<uint32_t>(num_system_page_flags_entries);

  assert_true(num_system_page_flags_ <= 32 * 64);
  const size_t flags_size =
      2 * num_system_page_flags_entries * sizeof(uint64_t);
  valid_flags_ = static_cast<uint64_t*>(memory::AllocFixed(
      nullptr, flags_size, memory::AllocationType::kReserveCommit,
      memory::PageAccess::kReadWrite));
  if (!valid_flags_) {
    XELOGE("SharedMemory: Failed to allocate system page flags");
    return false;
  }
  system_page_flags_valid_and_gpu_written_ =
      valid_flags_ + num_system_page_flags_;
  std::memset(valid_flags_, 0, flags_size);
  cpu_upload_blocks_ = 0;
  if (cache_cpu_uploads && page_size_log2_ == 12) {
    cpu_upload_cache_.reset(new (std::nothrow) CpuUploadCache);
  }

  memory_invalidation_callback_handle_ =
      memory_.RegisterPhysicalMemoryInvalidationCallback(
          MemoryInvalidationCallbackThunk, this);
  return true;
}

void SharedMemory::InitializeSparseHostGpuMemory(uint32_t granularity_log2) {
  assert_true(granularity_log2 <= kBufferSizeLog2);
  assert_true(host_gpu_memory_sparse_granularity_log2_ == UINT32_MAX);
  host_gpu_memory_sparse_granularity_log2_ = granularity_log2;
  host_gpu_memory_sparse_allocated_.resize(
      size_t(1) << (std::max(kBufferSizeLog2 - granularity_log2, uint32_t(6)) -
                    6));
}

void SharedMemory::ShutdownCommon() {
  ReleaseTraceDownloadRanges();

  FireWatches(0, (kBufferSize - 1) >> page_size_log2_, false);
  assert_true(global_watches_.empty());
  // No watches now, so no references to the pools accessible by guest threads -
  // safe not to enter the global critical region.
  watch_node_first_free_ = nullptr;
  watch_node_current_pool_allocated_ = 0;
  for (WatchNode* pool : watch_node_pools_) {
    delete[] pool;
  }
  watch_node_pools_.clear();
  watch_range_first_free_ = nullptr;
  watch_range_current_pool_allocated_ = 0;
  for (WatchRange* pool : watch_range_pools_) {
    delete[] pool;
  }
  watch_range_pools_.clear();

  if (memory_invalidation_callback_handle_ != nullptr) {
    memory_.UnregisterPhysicalMemoryInvalidationCallback(
        memory_invalidation_callback_handle_);
    memory_invalidation_callback_handle_ = nullptr;
  }

  if (host_gpu_memory_sparse_used_bytes_) {
    host_gpu_memory_sparse_used_bytes_ = 0;
    COUNT_profile_set("gpu/shared_memory/host_gpu_memory_sparse_used_mb", 0);
  }
  if (host_gpu_memory_sparse_allocations_) {
    host_gpu_memory_sparse_allocations_ = 0;
    COUNT_profile_set("gpu/shared_memory/host_gpu_memory_sparse_allocations",
                      0);
  }
  host_gpu_memory_sparse_allocated_.clear();
  host_gpu_memory_sparse_allocated_.shrink_to_fit();
  host_gpu_memory_sparse_granularity_log2_ = UINT32_MAX;

  if (valid_flags_) {
    memory::DeallocFixed(valid_flags_,
                         2 * num_system_page_flags_ * sizeof(uint64_t),
                         memory::DeallocationType::kRelease);
    valid_flags_ = nullptr;
  }
  system_page_flags_valid_and_gpu_written_ = nullptr;
  cpu_upload_cache_.reset();
  num_system_page_flags_ = 0;
  cpu_upload_blocks_ = 0;
}

void SharedMemory::InvalidateAllPages() {
  auto global_lock = global_critical_region_.Acquire();
  if (cpu_upload_cache_) {
    cpu_upload_cache_->Clear();
  }
  for (uint32_t i = 0; i < num_system_page_flags_; ++i) {
    StoreValidFlag(&valid_flags_[i], 0);
    StoreValidFlag(&system_page_flags_valid_and_gpu_written_[i], 0);
  }
  cpu_upload_blocks_ = 0;
}

void SharedMemory::ClearCache() {
  if (cpu_upload_cache_) {
    auto global_lock = global_critical_region_.Acquire();
    cpu_upload_cache_->Clear();
  }
  // Keeping GPU-written data, so "invalidated by GPU".
  FireWatches(0, (kBufferSize - 1) >> page_size_log2_, true);
  // No watches now, so no references to the pools accessible by guest threads -
  // safe not to enter the global critical region.
  watch_node_first_free_ = nullptr;
  watch_node_current_pool_allocated_ = 0;
  for (WatchNode* pool : watch_node_pools_) {
    delete[] pool;
  }
  watch_node_pools_.clear();
  watch_range_first_free_ = nullptr;
  watch_range_current_pool_allocated_ = 0;
  for (WatchRange* pool : watch_range_pools_) {
    delete[] pool;
  }
  watch_range_pools_.clear();
  SetSystemPageBlocksValidWithGpuDataWritten();
}

void SharedMemory::SetSystemPageBlocksValidWithGpuDataWritten() {
  // Reusing a partially refreshed staging buffer can resurrect CPU pages
  // from two frames ago. Clear CPU-only validity in place under the same lock
  // as MakeRangeValid and MemoryInvalidationCallback. GPU writes and CPU
  // invalidations already update both bitsets and don't need a separate copy.
  auto global_lock = global_critical_region_.Acquire();
  while (cpu_upload_blocks_) {
    uint32_t block;
    xe::bit_scan_forward(cpu_upload_blocks_, &block);
    cpu_upload_blocks_ &= cpu_upload_blocks_ - 1;
    const uint32_t end = std::min((block + 1) * 64, num_system_page_flags_);
    for (uint32_t i = block * 64; i < end; ++i) {
      StoreValidFlag(
          &valid_flags_[i],
          LoadValidFlag(&system_page_flags_valid_and_gpu_written_[i]));
    }
  }
}

SharedMemory::GlobalWatchHandle SharedMemory::RegisterGlobalWatch(
    GlobalWatchCallback callback, void* callback_context) {
  GlobalWatch* watch = new GlobalWatch;
  watch->callback = callback;
  watch->callback_context = callback_context;

  auto global_lock = global_critical_region_.Acquire();
  global_watches_.push_back(watch);

  return reinterpret_cast<GlobalWatchHandle>(watch);
}

void SharedMemory::UnregisterGlobalWatch(GlobalWatchHandle handle) {
  auto watch = reinterpret_cast<GlobalWatch*>(handle);

  {
    auto global_lock = global_critical_region_.Acquire();
    auto it = std::find(global_watches_.begin(), global_watches_.end(), watch);
    assert_false(it == global_watches_.end());
    if (it != global_watches_.end()) {
      global_watches_.erase(it);
    }
  }

  delete watch;
}

SharedMemory::WatchHandle SharedMemory::WatchMemoryRange(
    uint32_t start, uint32_t length, WatchCallback callback,
    void* callback_context, void* callback_data, uint64_t callback_argument) {
  if (length == 0 || start >= kBufferSize) {
    return nullptr;
  }
  length = std::min(length, kBufferSize - start);
  uint32_t watch_page_first = start >> page_size_log2_;
  uint32_t watch_page_last = (start + length - 1) >> page_size_log2_;
  uint32_t bucket_first =
      watch_page_first << page_size_log2_ >> kWatchBucketSizeLog2;
  uint32_t bucket_last =
      watch_page_last << page_size_log2_ >> kWatchBucketSizeLog2;
  // chrispy: Not required the global lock is always held by the caller
  // auto global_lock = global_critical_region_.Acquire();

  // Allocate the range.
  WatchRange* range = watch_range_first_free_;
  if (range != nullptr) {
    watch_range_first_free_ = range->next_free;
  } else {
    if (watch_range_pools_.empty() ||
        watch_range_current_pool_allocated_ >= kWatchRangePoolSize) {
      watch_range_pools_.push_back(new WatchRange[kWatchRangePoolSize]);
      watch_range_current_pool_allocated_ = 0;
    }
    range = &(watch_range_pools_.back()[watch_range_current_pool_allocated_++]);
  }
  range->callback = callback;
  range->callback_context = callback_context;
  range->callback_data = callback_data;
  range->callback_argument = callback_argument;
  range->page_first = watch_page_first;
  range->page_last = watch_page_last;

  // Allocate and link the nodes.
  WatchNode* node_previous = nullptr;
  for (uint32_t i = bucket_first; i <= bucket_last; ++i) {
    WatchNode* node = watch_node_first_free_;
    if (node != nullptr) {
      watch_node_first_free_ = node->next_free;
    } else {
      if (watch_node_pools_.empty() ||
          watch_node_current_pool_allocated_ >= kWatchNodePoolSize) {
        watch_node_pools_.push_back(new WatchNode[kWatchNodePoolSize]);
        watch_node_current_pool_allocated_ = 0;
      }
      node = &(watch_node_pools_.back()[watch_node_current_pool_allocated_++]);
    }
    node->range = range;
    node->range_node_next = nullptr;
    if (node_previous != nullptr) {
      node_previous->range_node_next = node;
    } else {
      range->node_first = node;
    }
    node_previous = node;
    node->bucket_node_previous = nullptr;
    node->bucket_node_next = watch_buckets_[i];
    if (watch_buckets_[i] != nullptr) {
      watch_buckets_[i]->bucket_node_previous = node;
    }
    watch_buckets_[i] = node;
  }

  return reinterpret_cast<WatchHandle>(range);
}

void SharedMemory::UnwatchMemoryRange(WatchHandle& handle) {
  auto global_lock = global_critical_region_.Acquire();
  // FireWatches may have retired this range while we waited for the lock.
  // A stale copy would insert it into the free list a second time.
  if (handle) {
    UnlinkWatchRange(reinterpret_cast<WatchRange*>(handle));
    handle = nullptr;
  }
}

void SharedMemory::FireWatches(uint32_t page_first, uint32_t page_last,
                               bool invalidated_by_gpu) {
  uint32_t address_first = page_first << page_size_log2_;
  uint32_t address_last =
      (page_last << page_size_log2_) + ((1 << page_size_log2_) - 1);
  uint32_t bucket_first = address_first >> kWatchBucketSizeLog2;
  uint32_t bucket_last = address_last >> kWatchBucketSizeLog2;

  auto global_lock = global_critical_region_.Acquire();

  // Fire global watches.
  for (const auto global_watch : global_watches_) {
    global_watch->callback(global_lock, global_watch->callback_context,
                           address_first, address_last, invalidated_by_gpu);
  }

  // Fire per-range watches.
  for (uint32_t i = bucket_first; i <= bucket_last; ++i) {
    WatchNode* node = watch_buckets_[i];
    if (i + 1 <= bucket_last) {
      WatchNode* nextnode = watch_buckets_[i + 1];
      if (nextnode) {
        swcache::PrefetchL1(nextnode->range);
      }
    }
    while (node != nullptr) {
      WatchRange* range = node->range;
      // Store the next node now since when the callback is triggered, the links
      // will be broken.
      node = node->bucket_node_next;
      if (node) {
        swcache::PrefetchL1(node);
      }
      if (page_first <= range->page_last && page_last >= range->page_first) {
        range->callback(global_lock, range->callback_context,
                        range->callback_data, range->callback_argument,
                        invalidated_by_gpu);
        if (node && node->range) {
          swcache::PrefetchL1(node->range);
        }
        UnlinkWatchRange(range);
      }
    }
  }
}

void SharedMemory::RangeWrittenByGpu(uint32_t start, uint32_t length) {
  if (length == 0 || start >= kBufferSize) {
    return;
  }
  length = std::min(length, kBufferSize - start);
  uint32_t end = start + length - 1;
  uint32_t page_first = start >> page_size_log2_;
  uint32_t page_last = end >> page_size_log2_;

  // Trigger modification callbacks so, for instance, resolved data is loaded to
  // the texture.
  FireWatches(page_first, page_last, true);

  // Mark the range as valid (so pages are not reuploaded until modified by the
  // CPU) and watch it so the CPU can reuse it and this will be caught.
  MakeRangeValid(start, length, true);
}

bool SharedMemory::AllocateSparseHostGpuMemoryRange(
    uint32_t offset_allocations, uint32_t length_allocations) {
  assert_always(
      "Sparse host GPU memory allocation has been initialized, but the "
      "implementation doesn't provide AllocateSparseHostGpuMemoryRange");
  return false;
}

void SharedMemory::MakeRangeValid(uint32_t start, uint32_t length,
                                  bool written_by_gpu) {
  if (length == 0 || start >= kBufferSize) {
    return;
  }
  length = std::min(length, kBufferSize - start);
  uint32_t last = start + length - 1;
  uint32_t valid_page_first = start >> page_size_log2_;
  uint32_t valid_page_last = last >> page_size_log2_;
  {
    auto global_lock = global_critical_region_.Acquire();
    MarkPagesValid(valid_page_first, valid_page_last, written_by_gpu);
  }

  if (memory_invalidation_callback_handle_) {
    memory().EnablePhysicalMemoryAccessCallbacks(
        valid_page_first << page_size_log2_,
        (valid_page_last - valid_page_first + 1) << page_size_log2_, true,
        false);
  }
}

// Caller holds the global critical region.
void SharedMemory::MarkPagesValid(uint32_t valid_page_first,
                                  uint32_t valid_page_last,
                                  bool written_by_gpu) {
  const uint32_t valid_block_first = valid_page_first >> 6;
  const uint32_t valid_block_last = valid_page_last >> 6;
  if (written_by_gpu && cpu_upload_cache_) {
    cpu_upload_cache_->Invalidate(valid_page_first, valid_page_last);
  }
  for (uint32_t i = valid_block_first; i <= valid_block_last; ++i) {
    uint64_t valid_bits = UINT64_MAX;
    if (i == valid_block_first) {
      valid_bits &= ~((uint64_t(1) << (valid_page_first & 63)) - 1);
    }
    if (i == valid_block_last && (valid_page_last & 63) != 63) {
      valid_bits &= (uint64_t(1) << ((valid_page_last & 63) + 1)) - 1;
    }
    OrValidFlag(&valid_flags_[i], valid_bits);
    if (written_by_gpu) {
      OrValidFlag(&system_page_flags_valid_and_gpu_written_[i], valid_bits);
    } else {
      AndValidFlag(&system_page_flags_valid_and_gpu_written_[i], ~valid_bits);
      cpu_upload_blocks_ |= 1u << (i >> 6);
    }
  }
}

uint8_t* SharedMemory::GetUploadSource(uint32_t start, uint32_t length) {
  memory().ProvideDeferredPhysicalMemoryWrites(start, length);
  uint8_t* src = memory().TranslatePhysical(start);
  if (!cpu_upload_cache_) {
    return src;
  }
  assert_zero(start & (CpuUploadCache::kPageSize - 1));
  assert_zero(length & (CpuUploadCache::kPageSize - 1));
  auto global_lock = global_critical_region_.Acquire();
  return cpu_upload_cache_->Store(start >> page_size_log2_,
                                  length >> page_size_log2_, src);
}

bool SharedMemory::TryReuseUpload(uint32_t page_first, uint32_t page_count) {
  if (page_count > CpuUploadCache::kMaxPages) {
    return false;
  }
  auto global_lock = global_critical_region_.Acquire();
  const uint8_t* cached = cpu_upload_cache_->Find(page_first, page_count);
  if (!cached) {
    return false;
  }
  const uint32_t start = page_first << page_size_log2_;
  const uint32_t length = page_count << page_size_log2_;
  if (memory().GetPhysicalHeap()->QueryRangeAccess(start, start + length - 1) ==
      memory::PageAccess::kNoAccess) {
    return false;
  }
  // Cover any newly mapped aliases before comparing. Keep the lock through
  // publication so an intervening write fault will invalidate the result.
  memory().EnablePhysicalMemoryAccessCallbacks(start, length, true, false);
  // Also catch host writes bypassing virtual page protection.
  memory().ProvideDeferredPhysicalMemoryWrites(start, length);
  if (std::memcmp(cached, memory().TranslatePhysical(start), length)) {
    return false;
  }
  MarkPagesValid(page_first, page_first + page_count - 1, false);
  ++verified_uploads_;
  verified_upload_bytes_ += length;
  return true;
}

void SharedMemory::UnlinkWatchRange(WatchRange* range) {
  uint32_t bucket =
      range->page_first << page_size_log2_ >> kWatchBucketSizeLog2;
  WatchNode* node = range->node_first;
  while (node != nullptr) {
    WatchNode* node_next = node->range_node_next;
    if (node->bucket_node_previous != nullptr) {
      node->bucket_node_previous->bucket_node_next = node->bucket_node_next;
    } else {
      watch_buckets_[bucket] = node->bucket_node_next;
    }
    if (node->bucket_node_next != nullptr) {
      node->bucket_node_next->bucket_node_previous = node->bucket_node_previous;
    }
    node->next_free = watch_node_first_free_;
    watch_node_first_free_ = node;
    node = node_next;
    ++bucket;
  }
  range->next_free = watch_range_first_free_;
  watch_range_first_free_ = range;
}

// todo: optimize, an enormous amount of cpu time (1.34%) is spent here.
bool SharedMemory::RequestRange(uint32_t start, uint32_t length) {
  bool result = RequestRangeImpl(start, length);
  if (result && length) {
    OnRangeRequested(start, length);
  }
  return result;
}

bool SharedMemory::RequestRangeImpl(uint32_t start, uint32_t length) {
  if (!length) {
    // Some texture or buffer is empty, for example - safe to draw in this case.
    return true;
  }
  if (start > kBufferSize || (kBufferSize - start) < length) {
    return false;
  }

  SCOPE_profile_cpu_f("gpu");

  if (!EnsureHostGpuMemoryAllocated(start, length)) {
    return false;
  }

  unsigned int current_upload_range = 0;
  uint32_t page_first = start >> page_size_log2_;
  uint32_t page_last = (start + length - 1) >> page_size_log2_;

  uint32_t block_first = page_first >> 6;
  uint32_t block_last = page_last >> 6;

  // Lockless fast-path: check if all pages are already valid.
  // This avoids lock acquisition for the common case where pages are resident.
  uint64_t* valid_flags = valid_flags_;
  if (valid_flags) {
    bool all_valid = true;
    for (uint32_t i = block_first; i <= block_last && all_valid; ++i) {
      uint64_t block_valid = LoadValidFlag(&valid_flags[i]);
      if (i == block_first) {
        // Mask out pages before page_first
        uint64_t block_before = (uint64_t(1) << (page_first & 63)) - 1;
        block_valid |= block_before;
      }
      if (i == block_last && (page_last & 63) != 63) {
        // Mask out pages after page_last
        uint64_t block_after = ~((uint64_t(1) << ((page_last & 63) + 1)) - 1);
        block_valid |= block_after;
      }
      if (block_valid != ~uint64_t(0)) {
        all_valid = false;
      }
    }
    if (all_valid) {
      // All pages already valid, nothing to upload
      return true;
    }
  }

  upload_ranges_.clear();

  std::pair<uint32_t, uint32_t>* uploads =
      reinterpret_cast<std::pair<uint32_t, uint32_t>*>(upload_ranges_.data());

  // swcache::PrefetchL1(&system_page_flags_[block_first]);
  uint32_t range_start = UINT32_MAX;

  {
    auto global_lock = global_critical_region_.Acquire();
    TryFindUploadRange(block_first, block_last, page_first, page_last,
                       range_start, current_upload_range, uploads);
  }
  if (range_start != UINT32_MAX) {
    uploads[current_upload_range++] =
        (std::make_pair(range_start, page_last + 1 - range_start));
  }
  if (!current_upload_range) {
    return true;
  }

  if (cpu_upload_cache_) {
    // GPU-written or already-valid pages split one request into disjoint
    // spans. Only submit changed spans, preserving their address order.
    unsigned int pending = 0;
    for (unsigned int i = 0; i < current_upload_range; ++i) {
      if (!TryReuseUpload(uploads[i].first, uploads[i].second)) {
        uploads[pending++] = uploads[i];
      }
    }
    if (!pending) {
      return true;
    }
    current_upload_range = pending;
  }
  return UploadRanges(uploads, current_upload_range);
}

template <typename T>
XE_FORCEINLINE XE_NOALIAS static T mod_shift_left(T value, uint32_t by) {
  return value << (by % (sizeof(T) * CHAR_BIT));
}
void SharedMemory::TryFindUploadRange(const uint32_t& block_first,
                                      const uint32_t& block_last,
                                      const uint32_t& page_first,
                                      const uint32_t& page_last,
                                      uint32_t& range_start,
                                      unsigned int& current_upload_range,
                                      std::pair<uint32_t, uint32_t>* uploads) {
  for (uint32_t i = block_first; i <= block_last; ++i) {
    uint64_t block_valid = LoadValidFlag(&valid_flags_[i]);
    if (i == block_first) {
      uint64_t block_before = mod_shift_left(uint64_t(1), page_first) - 1;
      block_valid |= block_before;
    }
    if (i == block_last && (page_last & 63) != 63) {
      uint64_t block_inside = mod_shift_left(uint64_t(1), page_last + 1) - 1;
      block_valid |= ~block_inside;
    }
    TryGetNextUploadRange(range_start, block_valid, i, current_upload_range,
                          uploads);
  }
}

static bool UploadRange_DoBestScanForward(uint64_t v, uint32_t* out) {
#if XE_ARCH_AMD64 == 1 && XE_PLATFORM_WIN32
  if (!v) {
    return false;
  }
  if (amd64::GetFeatureFlags() & amd64::kX64EmitBMI1) {
    *out = static_cast<uint32_t>(_tzcnt_u64(v));
  } else {
    unsigned char bsfres = _BitScanForward64((unsigned long*)out, v);

    XE_MSVC_ASSUME(bsfres == 1);
  }
  return true;
#else
  return xe::bit_scan_forward(v, out);
#endif
}

void SharedMemory::TryGetNextUploadRange(
    uint32_t& range_start, uint64_t& block_valid, const uint32_t& i,
    unsigned int& current_upload_range,
    std::pair<uint32_t, uint32_t>* uploads) {
  while (true) {
    uint32_t block_page = 0;
    if (range_start == UINT32_MAX) {
      // Check if need to open a new range.
      if (!UploadRange_DoBestScanForward(~block_valid, &block_page)) {
        break;
      }
      range_start = (i << 6) + block_page;
    } else {
      // Check if need to close the range.
      // Ignore the valid pages before the beginning of the range.
      uint64_t block_valid_from_start = block_valid;
      if (i == (range_start >> 6)) {
        block_valid_from_start &=
            ~(mod_shift_left(uint64_t(1), range_start) - 1);
      }
      if (!UploadRange_DoBestScanForward(block_valid_from_start, &block_page)) {
        break;
      }
      assert_true(current_upload_range < MAX_UPLOAD_RANGES);
      uploads[current_upload_range++] =
          std::make_pair(range_start, (i << 6) + block_page - range_start);
      // In the next iteration within this block, consider this range valid
      // since it has been queued for upload.
      block_valid |= (uint64_t(1) << block_page) - 1;
      range_start = UINT32_MAX;
    }
  }
}

std::pair<uint32_t, uint32_t> SharedMemory::MemoryInvalidationCallbackThunk(
    void* context_ptr, uint32_t physical_address_start, uint32_t length,
    bool exact_range) {
  return reinterpret_cast<SharedMemory*>(context_ptr)
      ->MemoryInvalidationCallback(physical_address_start, length, exact_range);
}

std::pair<uint32_t, uint32_t> SharedMemory::MemoryInvalidationCallback(
    uint32_t physical_address_start, uint32_t length, bool exact_range) {
  if (length == 0 || physical_address_start >= kBufferSize) {
    return std::make_pair(uint32_t(0), UINT32_MAX);
  }
  length = std::min(length, kBufferSize - physical_address_start);
  uint32_t physical_address_last = physical_address_start + (length - 1);

  uint32_t page_first = physical_address_start >> page_size_log2_;
  uint32_t page_last = physical_address_last >> page_size_log2_;
  uint32_t block_first = page_first >> 6;
  uint32_t block_last = page_last >> 6;

  auto global_lock = global_critical_region_.Acquire();

  if (!exact_range) {
    // Check if a somewhat wider range (up to 256 KB with 4 KB pages) can be
    // invalidated - if no GPU-written data nearby that was not intended to be
    // invalidated since it's not in sync with CPU memory and can't be
    // reuploaded. It's a lot cheaper to upload some excess data than to catch
    // access violations - with 4 KB callbacks, 58410824 (being a
    // software-rendered game) runs at 4 FPS on Intel Core i7-3770, with 64 KB,
    // the CPU game code takes 3 ms to run per frame, but with 256 KB, it's
    // 0.7 ms.
    if (page_first & 63) {
      uint64_t gpu_written_start =
          LoadValidFlag(&system_page_flags_valid_and_gpu_written_[block_first]);
      gpu_written_start &= (uint64_t(1) << (page_first & 63)) - 1;
      page_first =
          (page_first & ~uint32_t(63)) + (64 - xe::lzcnt(gpu_written_start));
    }
    if ((page_last & 63) != 63) {
      uint64_t gpu_written_end =
          LoadValidFlag(&system_page_flags_valid_and_gpu_written_[block_last]);
      gpu_written_end &= ~((uint64_t(1) << ((page_last & 63) + 1)) - 1);
      page_last = (page_last & ~uint32_t(63)) +
                  (std::max(xe::tzcnt(gpu_written_end), uint8_t(1)) - 1);
    }
  }

  for (uint32_t i = block_first; i <= block_last; ++i) {
    uint64_t invalidate_bits = UINT64_MAX;
    if (i == block_first) {
      invalidate_bits &= ~((uint64_t(1) << (page_first & 63)) - 1);
    }
    if (i == block_last && (page_last & 63) != 63) {
      invalidate_bits &= (uint64_t(1) << ((page_last & 63) + 1)) - 1;
    }
    AndValidFlag(&valid_flags_[i], ~invalidate_bits);
    AndValidFlag(&system_page_flags_valid_and_gpu_written_[i],
                 ~invalidate_bits);
  }

  // This is a CPU invalidation. It removes residency and fires watches, but
  // does not modify the GPU buffer. Keep the last upload for an exact byte
  // comparison on the next request. GPU writes discard it in MarkPagesValid.
  FireWatches(page_first, page_last, false);

  return std::make_pair(page_first << page_size_log2_,
                        (page_last - page_first + 1) << page_size_log2_);
}

bool SharedMemory::PrepareForTraceDownload() {
  ReleaseTraceDownloadRanges();
  assert_true(trace_download_ranges_.empty());
  assert_zero(trace_download_page_count_);

  // Invalidate the entire memory CPU->GPU memory copy so all the history
  // doesn't have to be written into every frame trace, and collect the list of
  // ranges with data modified on the GPU.

  uint32_t fire_watches_range_start = UINT32_MAX;
  uint32_t gpu_written_range_start = UINT32_MAX;
  bool allocation_success = true;
  auto global_lock = global_critical_region_.Acquire();
  if (cpu_upload_cache_) {
    cpu_upload_cache_->Clear();
  }
  cpu_upload_blocks_ = 0;
  for (uint32_t i = 0; i < num_system_page_flags_; ++i) {
    uint64_t previously_valid_block = LoadValidFlag(&valid_flags_[i]);
    uint64_t gpu_written_block =
        LoadValidFlag(&system_page_flags_valid_and_gpu_written_[i]);
    StoreValidFlag(&valid_flags_[i], gpu_written_block);

    // Fire watches on the invalidated pages.
    uint64_t fire_watches_block = previously_valid_block & ~gpu_written_block;
    uint64_t fire_watches_break_block = ~fire_watches_block;
    while (true) {
      uint32_t fire_watches_block_page;
      if (!xe::bit_scan_forward(fire_watches_range_start == UINT32_MAX
                                    ? fire_watches_block
                                    : fire_watches_break_block,
                                &fire_watches_block_page)) {
        break;
      }
      uint32_t fire_watches_page = (i << 6) + fire_watches_block_page;
      if (fire_watches_range_start == UINT32_MAX) {
        fire_watches_range_start = fire_watches_page;
      } else {
        FireWatches(fire_watches_range_start, fire_watches_page - 1, false);
        fire_watches_range_start = UINT32_MAX;
      }
      uint64_t fire_watches_block_mask =
          ~((uint64_t(1) << fire_watches_block_page) - 1);
      fire_watches_block &= fire_watches_block_mask;
      fire_watches_break_block &= fire_watches_block_mask;
    }

    // Add to the GPU-written ranges.
    uint64_t gpu_written_break_block = ~gpu_written_block;
    while (true) {
      uint32_t gpu_written_block_page;
      if (!xe::bit_scan_forward(gpu_written_range_start == UINT32_MAX
                                    ? gpu_written_block
                                    : gpu_written_break_block,
                                &gpu_written_block_page)) {
        break;
      }
      uint32_t gpu_written_page = (i << 6) + gpu_written_block_page;
      if (gpu_written_range_start == UINT32_MAX) {
        gpu_written_range_start = gpu_written_page;
      } else {
        uint32_t gpu_written_range_length =
            gpu_written_page - gpu_written_range_start;
        // Call EnsureHostGpuMemoryAllocated in case the page was marked as
        // GPU-written not as a result to an actual write to the shared memory
        // buffer, but, for instance, by resolving with resolution scaling (to a
        // separate buffer).
        if (EnsureHostGpuMemoryAllocated(
                gpu_written_range_start << page_size_log2_,
                gpu_written_range_length << page_size_log2_)) {
          trace_download_ranges_.push_back(
              std::make_pair(gpu_written_range_start << page_size_log2_,
                             gpu_written_range_length << page_size_log2_));
          trace_download_page_count_ += gpu_written_range_length;
        } else {
          allocation_success = false;
        }
        gpu_written_range_start = UINT32_MAX;
      }
      uint64_t gpu_written_block_mask =
          ~((uint64_t(1) << gpu_written_block_page) - 1);
      gpu_written_block &= gpu_written_block_mask;
      gpu_written_break_block &= gpu_written_block_mask;
    }
  }
  uint32_t page_count = kBufferSize >> page_size_log2_;
  if (fire_watches_range_start != UINT32_MAX) {
    FireWatches(fire_watches_range_start, page_count - 1, false);
  }
  if (gpu_written_range_start != UINT32_MAX) {
    uint32_t gpu_written_range_length = page_count - gpu_written_range_start;
    if (EnsureHostGpuMemoryAllocated(
            gpu_written_range_start << page_size_log2_,
            gpu_written_range_length << page_size_log2_)) {
      trace_download_ranges_.push_back(
          std::make_pair(gpu_written_range_start << page_size_log2_,
                         gpu_written_range_length << page_size_log2_));
      trace_download_page_count_ += gpu_written_range_length;
    } else {
      allocation_success = false;
    }
  }
  return allocation_success;
}

void SharedMemory::ReleaseTraceDownloadRanges() {
  trace_download_ranges_.clear();
  trace_download_ranges_.shrink_to_fit();
  trace_download_page_count_ = 0;
}

bool SharedMemory::EnsureHostGpuMemoryAllocated(uint32_t start,
                                                uint32_t length) {
  if (host_gpu_memory_sparse_granularity_log2_ != UINT32_MAX && length) {
    if (start <= kBufferSize && (kBufferSize - start) >= length) {
      uint32_t page_first = start >> page_size_log2_;
      uint32_t page_last = (start + length - 1) >> page_size_log2_;
      uint32_t allocation_first = page_first << page_size_log2_ >>
                                  host_gpu_memory_sparse_granularity_log2_;
      uint32_t allocation_last = page_last << page_size_log2_ >>
                                 host_gpu_memory_sparse_granularity_log2_;
      while (true) {
        std::pair<size_t, size_t> allocation_range =
            xe::bit_range::NextUnsetRange(
                host_gpu_memory_sparse_allocated_.data(), allocation_first,
                allocation_last - allocation_first + 1);
        if (!allocation_range.second) {
          break;
        }
        if (!AllocateSparseHostGpuMemoryRange(
                uint32_t(allocation_range.first),
                uint32_t(allocation_range.second))) {
          return false;
        }
        xe::bit_range::SetRange(host_gpu_memory_sparse_allocated_.data(),
                                allocation_range.first,
                                allocation_range.second);
        ++host_gpu_memory_sparse_allocations_;
        COUNT_profile_set(
            "gpu/shared_memory/host_gpu_memory_sparse_allocations",
            host_gpu_memory_sparse_allocations_);
        host_gpu_memory_sparse_used_bytes_ +=
            uint32_t(allocation_range.second)
            << host_gpu_memory_sparse_granularity_log2_;
        COUNT_profile_set(
            "gpu/shared_memory/host_gpu_memory_sparse_used_mb",
            (host_gpu_memory_sparse_used_bytes_ + ((1 << 20) - 1)) >> 20);
        allocation_first =
            uint32_t(allocation_range.first + allocation_range.second);
      }
    } else {
      return false;
    }
  } else {
    return true;
  }
  return true;
}

}  // namespace gpu
}  // namespace xe
