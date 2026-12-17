// Native regression tests for Android guest memory uploads. The recording
// backend replaces the device copy only, leaving the real page tracker in use.
#include <array>
#include <cstring>
#include <thread>

#include "third_party/catch/include/catch.hpp"
#include "xenia/gpu/shared_memory.h"

namespace xe::gpu::test {
namespace {

using Range = std::pair<uint32_t, uint32_t>;
constexpr uint32_t kPage = 4096;

class RecordingMemory final : public SharedMemory {
 public:
  explicit RecordingMemory(Memory& memory, bool cache = false)
      : SharedMemory(memory), cache_(cache) {
    REQUIRE(InitializeCommon(cache));
  }
  std::vector<Range> uploads;

 private:
  bool cache_;
  bool UploadRanges(const Range* ranges, uint32_t count) override {
    for (uint32_t i = 0; i < count; ++i) {
      uint32_t start = ranges[i].first << page_size_log2();
      uint32_t length = ranges[i].second << page_size_log2();
      uploads.emplace_back(start, length);
      MakeRangeValid(start, length, false);
      if (cache_) {
        auto source = GetUploadSource(start, length);
        CHECK(std::memcmp(source, memory().TranslatePhysical(start), length) ==
              0);
      }
    }
    return true;
  }
};

TEST_CASE("Texture watch cancellation and invalidation share the same handle",
          "[shared_memory][watch]") {
  Memory owner;
  RecordingMemory gpu(owner);
  struct Listener {
    SharedMemory::WatchHandle handle = nullptr;
    uint32_t fired = 0;
  };
  auto fire = [](const global_unique_lock_type&, void* context, void*, uint64_t,
                 bool) {
    auto& listener = *static_cast<Listener*>(context);
    listener.handle = nullptr;
    ++listener.fired;
  };
  Listener a, b;
  constexpr uint32_t kStart = 0x003FF000;
  auto watch = [&](Listener& listener) {
    global_critical_region region;
    auto lock = region.Acquire();
    listener.handle =
        gpu.WatchMemoryRange(kStart, 2 * kPage, fire, &listener, nullptr, 0);
    REQUIRE(listener.handle);
  };

  // Both paths must retire the handle exactly once. Returning the same
  // watch twice can put a self-reference in the range or node free list.
  watch(a);
  gpu.UnwatchMemoryRange(a.handle);
  REQUIRE(a.handle == nullptr);
  gpu.UnwatchMemoryRange(a.handle);
  watch(a);
  watch(b);
  REQUIRE(a.handle != b.handle);
  gpu.RangeWrittenByGpu(kStart, 2 * kPage);
  REQUIRE(a.handle == nullptr);
  REQUIRE(b.handle == nullptr);
  CHECK(a.fired == 1);
  CHECK(b.fired == 1);
  gpu.UnwatchMemoryRange(a.handle);
  gpu.UnwatchMemoryRange(b.handle);

  // A texture can be destroyed while the guest invalidates its pages.
  for (unsigned i = 0; i < 64; ++i) {
    watch(a);
    std::thread guest(
        [&] { gpu.MemoryInvalidationCallback(kStart, kPage, true); });
    gpu.UnwatchMemoryRange(a.handle);
    guest.join();
    REQUIRE(a.handle == nullptr);
    watch(a);
    watch(b);
    REQUIRE(a.handle != b.handle);
    gpu.UnwatchMemoryRange(a.handle);
    gpu.UnwatchMemoryRange(b.handle);
  }
  gpu.ClearCache();
  CHECK(b.fired == 1);
}

TEST_CASE("A fully fragmented guest buffer can use every upload slot",
          "[shared_memory][upload_limit]") {
  Memory owner;
  RecordingMemory gpu(owner);
  // GPU owns every odd page. The last valid page closes upload 65536.
  for (uint32_t pos = kPage; pos < SharedMemory::kBufferSize;
       pos += 2 * kPage) {
    gpu.RangeWrittenByGpu(pos, kPage);
  }
  REQUIRE(gpu.RequestRange(0, SharedMemory::kBufferSize));
  REQUIRE(gpu.uploads.size() == SharedMemory::kBufferSize / (2 * kPage));
  CHECK(gpu.uploads.front() == Range(0, kPage));
  CHECK(gpu.uploads.back() ==
        Range(SharedMemory::kBufferSize - 2 * kPage, kPage));
  gpu.uploads.clear();
  REQUIRE(gpu.RequestRange(0, SharedMemory::kBufferSize));
  CHECK(gpu.uploads.empty());
}

TEST_CASE("Vulkan uploads start at the requested guest page",
          "[shared_memory]") {
  Memory owner;
  RecordingMemory gpu(owner);
  // A buffer beginning in the fourth 4 KiB allocation of a host page. The
  // preceding three allocations need not be readable or even committed.
  REQUIRE(gpu.RequestRange(0x15643000, 0x14B2));
  REQUIRE(gpu.uploads.size() == 1);
  CHECK(gpu.uploads[0] == Range(0x15643000, 2 * kPage));
  REQUIRE(gpu.RequestRange(0x15643004, 200));
  CHECK(gpu.uploads.size() == 1);
  gpu.MemoryInvalidationCallback(0x15640000, 4 * kPage, true);
  REQUIRE(gpu.RequestRange(0x15643000, 0x14B2));
  REQUIRE(gpu.uploads.size() == 2);
  CHECK(gpu.uploads.back() == Range(0x15643000, kPage));
}

TEST_CASE("A frame reset keeps GPU writes and never revives stale CPU data",
          "[shared_memory]") {
  Memory owner;
  RecordingMemory gpu(owner);
  const uint32_t a = 0x01000000;
  const uint32_t b = 0x08000000;
  const uint32_t c = 0x1FFFF000;
  REQUIRE(gpu.RequestRange(a, kPage));
  REQUIRE(gpu.RequestRange(b, kPage));
  gpu.RangeWrittenByGpu(b, kPage);
  gpu.SetSystemPageBlocksValidWithGpuDataWritten();
  gpu.uploads.clear();
  REQUIRE(gpu.RequestRange(b, kPage));
  CHECK(gpu.uploads.empty());
  REQUIRE(gpu.RequestRange(a, kPage));
  CHECK(gpu.uploads.size() == 1);
  gpu.RangeWrittenByGpu(c, kPage);
  gpu.SetSystemPageBlocksValidWithGpuDataWritten();
  gpu.uploads.clear();
  REQUIRE(gpu.RequestRange(b, kPage));
  REQUIRE(gpu.RequestRange(c, kPage));
  CHECK(gpu.uploads.empty());
  REQUIRE(gpu.RequestRange(a, kPage));
  CHECK(gpu.uploads == std::vector<Range>{Range(a, kPage)});
  gpu.MemoryInvalidationCallback(b, kPage, true);
  gpu.SetSystemPageBlocksValidWithGpuDataWritten();
  gpu.SetSystemPageBlocksValidWithGpuDataWritten();
  gpu.uploads.clear();
  REQUIRE(gpu.RequestRange(c, kPage));
  CHECK(gpu.uploads.empty());
  REQUIRE(gpu.RequestRange(b, kPage));
  CHECK(gpu.uploads == std::vector<Range>{Range(b, kPage)});
  gpu.InvalidateAllPages();
  gpu.uploads.clear();
  REQUIRE(gpu.RequestRange(c, 1));
  CHECK(gpu.uploads == std::vector<Range>{Range(c, kPage)});
}

TEST_CASE("Sparse uploads do not overwrite GPU generated data",
          "[shared_memory]") {
  Memory owner;
  RecordingMemory gpu(owner);
  constexpr uint32_t first = 63 * kPage;
  gpu.RangeWrittenByGpu(first + kPage, kPage);
  gpu.RangeWrittenByGpu(first + 65 * kPage, kPage);
  REQUIRE(gpu.RequestRange(first, 67 * kPage));
  const std::vector<Range> expected = {{first, kPage},
                                       {first + 2 * kPage, 63 * kPage},
                                       {first + 66 * kPage, kPage}};
  CHECK(gpu.uploads == expected);
  CHECK_FALSE(gpu.RequestRange(SharedMemory::kBufferSize - 1, 2));
}

TEST_CASE("Unchanged uploads survive frame checks without hiding CPU writes",
          "[shared_memory][upload_cache]") {
  Memory owner;
  REQUIRE(owner.Initialize());
  constexpr uint32_t address = 0xA8000000;
  auto* heap = owner.LookupHeap(address);
  REQUIRE(heap);
  REQUIRE(heap->AllocFixed(address, 0x10000, 0x10000,
                           kMemoryAllocationReserve | kMemoryAllocationCommit,
                           kMemoryProtectRead | kMemoryProtectWrite));
  const uint32_t start = owner.GetPhysicalAddress(address);
  auto* data = owner.TranslatePhysical(start);
  std::memset(data, 0x55, 2 * kPage);
  RecordingMemory gpu(owner, true);
  auto next_frame = [&] {
    gpu.SetSystemPageBlocksValidWithGpuDataWritten();
    gpu.uploads.clear();
    REQUIRE(gpu.RequestRange(start, 2 * kPage));
  };
  REQUIRE(gpu.RequestRange(start, 2 * kPage));
  REQUIRE(gpu.uploads.size() == 1);
  next_frame();
  CHECK(gpu.uploads.empty());
  CHECK(gpu.verified_uploads() == 1);
  CHECK(gpu.verified_upload_bytes() == 2 * kPage);
  // Simulate an untracked host write that bypasses virtual page protection.
  data[2 * kPage - 1] ^= 1;
  next_frame();
  CHECK_FALSE(gpu.uploads.empty());
  next_frame();
  CHECK(gpu.uploads.empty());
  // A normal guest write must also be visible within the same frame.
  owner.TranslateVirtual<uint8_t*>(address)[0] = 0x42;
  REQUIRE(gpu.RequestRange(start, kPage));
  CHECK_FALSE(gpu.uploads.empty());
  next_frame();
  next_frame();
  CHECK(gpu.uploads.empty());
  // Resolve readback must be provided before comparing the page snapshot.
  std::array<uint8_t, kPage> readback{};
  readback[4] = 0xB2;
  owner.DeferPhysicalMemoryWrite(start, kPage, readback.data(), 0xABC);
  next_frame();
  CHECK_FALSE(gpu.uploads.empty());
  CHECK(data[4] == 0xB2);
  CHECK(owner.ConsumeDeferredPhysicalWriteAccessed(0xABC));
  next_frame();
  CHECK(gpu.uploads.empty());
  // A GPU write supersedes the old upload, even if the CPU bytes still
  // match it when the guest takes the allocation back.
  gpu.RangeWrittenByGpu(start, kPage);
  gpu.MemoryInvalidationCallback(start, kPage, true);
  next_frame();
  CHECK_FALSE(gpu.uploads.empty());
  gpu.InvalidateAllPages();
  next_frame();
  CHECK_FALSE(gpu.uploads.empty());
  gpu.ClearCache();
  next_frame();
  CHECK_FALSE(gpu.uploads.empty());
  REQUIRE(heap->Release(address));
}

TEST_CASE("A split request only stages the changed CPU ranges",
          "[shared_memory][upload_cache]") {
  Memory owner;
  REQUIRE(owner.Initialize());
  constexpr uint32_t address = 0xAA000000;
  auto* heap = owner.LookupHeap(address);
  REQUIRE(heap);
  REQUIRE(heap->AllocFixed(address, 0x10000, 0x10000,
                           kMemoryAllocationReserve | kMemoryAllocationCommit,
                           kMemoryProtectRead | kMemoryProtectWrite));
  const uint32_t start = owner.GetPhysicalAddress(address);
  auto* data = owner.TranslatePhysical(start);
  std::memset(data, 0x4D, 8 * kPage);
  RecordingMemory gpu(owner, true);
  gpu.RangeWrittenByGpu(start + 2 * kPage, kPage);
  gpu.RangeWrittenByGpu(start + 5 * kPage, kPage);
  auto next_frame = [&] {
    gpu.SetSystemPageBlocksValidWithGpuDataWritten();
    gpu.uploads.clear();
    REQUIRE(gpu.RequestRange(start, 8 * kPage));
  };
  next_frame();
  REQUIRE(gpu.uploads.size() == 3);
  next_frame();
  CHECK(gpu.uploads.empty());
  CHECK(gpu.verified_uploads() == 3);
  CHECK(gpu.verified_upload_bytes() == 6 * kPage);
  data[3 * kPage + 1] ^= 1;
  next_frame();
  CHECK(gpu.uploads == std::vector<Range>{Range(start + 3 * kPage, 2 * kPage)});
  next_frame();
  CHECK(gpu.uploads.empty());

  // A CPU write that restores the same bytes leaves the GPU copy usable.
  auto* alias = owner.TranslateVirtual<volatile uint8_t*>(address);
  alias[1] = 0;
  alias[1] = 0x4D;
  gpu.uploads.clear();
  REQUIRE(gpu.RequestRange(start, kPage));
  CHECK(gpu.uploads.empty());
  // The comparison must re-arm the write watch.
  alias[2] = 0xFF;
  REQUIRE(gpu.RequestRange(start, kPage));
  CHECK(gpu.uploads == std::vector<Range>{Range(start, kPage)});
  REQUIRE(heap->Release(address));
}

TEST_CASE("Static vertex buffers do not evict each other by guest address",
          "[shared_memory][upload_cache]") {
  Memory owner;
  REQUIRE(owner.Initialize());
  constexpr uint32_t kBase = 0xA4000000;
  constexpr uint32_t kStride = 0x01000000;
  constexpr uint32_t kSize = 0x40000;
  auto* heap = owner.LookupHeap(kBase);
  REQUIRE(heap);
  RecordingMemory gpu(owner, true);
  auto request = [&](uint32_t addr) {
    REQUIRE(gpu.RequestRange(addr, 4 * kPage));
    REQUIRE(gpu.RequestRange(addr + 4 * kPage, kSize - 4 * kPage));
  };
  for (uint32_t address : {kBase, kBase + kStride}) {
    REQUIRE(heap->AllocFixed(address, kSize, 0x10000,
                             kMemoryAllocationReserve | kMemoryAllocationCommit,
                             kMemoryProtectRead | kMemoryProtectWrite));
    const uint32_t physical = owner.GetPhysicalAddress(address);
    std::memset(owner.TranslatePhysical(physical), address >> 24, kSize);
    request(physical);
  }
  REQUIRE(gpu.uploads.size() == 4);
  gpu.SetSystemPageBlocksValidWithGpuDataWritten();
  gpu.uploads.clear();
  const uint32_t a = owner.GetPhysicalAddress(kBase);
  const uint32_t b = owner.GetPhysicalAddress(kBase + kStride);
  request(a);
  request(b);
  CHECK(gpu.uploads.empty());
  owner.TranslatePhysical<uint8_t*>(a)[kSize - 1] ^= 1;
  gpu.SetSystemPageBlocksValidWithGpuDataWritten();
  request(a);
  request(b);
  CHECK(gpu.uploads ==
        std::vector<Range>{Range(a + 4 * kPage, kSize - 4 * kPage)});
  REQUIRE(heap->Release(kBase));
  REQUIRE(heap->Release(kBase + kStride));
}

TEST_CASE("Recycled upload slots cannot establish residency for another page",
          "[shared_memory][upload_cache]") {
  Memory owner;
  REQUIRE(owner.Initialize());
  constexpr uint32_t kBase = 0xA4000000;
  constexpr uint32_t kChunk = 2 * 1024 * 1024;
  constexpr uint32_t kSize = 9 * kChunk;
  auto* heap = owner.LookupHeap(kBase);
  REQUIRE(heap);
  REQUIRE(heap->AllocFixed(kBase, kSize, 0x10000,
                           kMemoryAllocationReserve | kMemoryAllocationCommit,
                           kMemoryProtectRead | kMemoryProtectWrite));
  RecordingMemory gpu(owner, true);
  const uint32_t start = owner.GetPhysicalAddress(kBase);
  auto* data = owner.TranslatePhysical(start);
  for (unsigned i = 0; i < 9; ++i) {
    std::memset(data + i * kChunk, i, kChunk);
    REQUIRE(gpu.RequestRange(start + i * kChunk, kChunk));
  }
  // The last chunk occupies the first chunk's old slots. Make the CPU
  // bytes match that snapshot, while the GPU still has zeros here.
  std::memset(data, 8, kPage);
  gpu.SetSystemPageBlocksValidWithGpuDataWritten();
  gpu.uploads.clear();
  REQUIRE(gpu.RequestRange(start, kPage));
  CHECK(gpu.uploads == std::vector<Range>{Range(start, kPage)});
  // Bypassing the cache with a larger replacement must discard old tags.
  gpu.SetSystemPageBlocksValidWithGpuDataWritten();
  data[0] = 0x7F;
  REQUIRE(gpu.RequestRange(start, 2 * kChunk));
  data[0] = 8;
  gpu.SetSystemPageBlocksValidWithGpuDataWritten();
  gpu.uploads.clear();
  REQUIRE(gpu.RequestRange(start, kPage));
  CHECK(gpu.uploads == std::vector<Range>{Range(start, kPage)});
  REQUIRE(heap->Release(kBase));
}

}  // namespace
}  // namespace xe::gpu::test
