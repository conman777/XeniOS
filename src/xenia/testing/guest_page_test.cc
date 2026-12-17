/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include <cstring>
#include <vector>

#include "third_party/catch/include/catch.hpp"
#include "xenia/base/byte_stream.h"
#include "xenia/memory.h"

namespace xe::test {
namespace {

constexpr uint32_t kPage = 4096;
constexpr uint32_t kCommit = kMemoryAllocationReserve | kMemoryAllocationCommit;
constexpr uint32_t kWritable = kMemoryProtectRead | kMemoryProtectWrite;
constexpr uint32_t kMappingSize = 32 * kPage;

TEST_CASE("GPU copies include short tails without touching adjacent memory",
          "[memory][gpu_copy]") {
  constexpr size_t kSize = 16640;
  alignas(64) uint8_t src[kSize], dst[kSize];
  for (size_t i = 0; i < kSize; ++i) {
    src[i] = uint8_t(i * 13 + 7);
  }
  for (uint32_t length :
       {0u, 1u, 17u, 63u, 64u, 65u, 127u, 8195u, 16384u, 16481u}) {
    CAPTURE(length);
    std::memset(dst, 0xED, kSize);
    memory::vastcpy(dst + 64, src, length);
    swcache::WriteFence();
    CHECK(std::memcmp(dst + 64, src, length) == 0);
    CHECK(dst[63] == 0xED);
    CHECK(dst[64 + length] == 0xED);

    std::memset(dst, 0xED, kSize);
    memory::vastcpy(dst + 1, src + 3, length);
    swcache::WriteFence();
    CHECK(std::memcmp(dst + 1, src + 3, length) == 0);
    CHECK(dst[0] == 0xED);
    CHECK(dst[1 + length] == 0xED);
  }
}

class TestHeap final : public BaseHeap {
 public:
  explicit TestHeap(uint32_t offset = 0) {
    mapping_ = static_cast<uint8_t*>(memory::AllocFixed(
        nullptr, kMappingSize, memory::AllocationType::kReserveCommit,
        memory::PageAccess::kReadWrite));
    REQUIRE(mapping_);
    Initialize(nullptr, mapping_, HeapType::kGuestVirtual, 0, 24 * kPage, kPage,
               offset);
  }
  ~TestHeap() override {
    memory::DeallocFixed(mapping_, kMappingSize,
                         memory::DeallocationType::kRelease);
  }
  memory::PageAccess HostAccess(uint32_t address) {
    memory::PageAccess access;
    size_t length = kPage;
    REQUIRE(memory::QueryProtect(TranslateRelative(address), length, access));
    return access;
  }

 private:
  uint8_t* mapping_;
};

TEST_CASE("Committing a guest page preserves writable neighbours",
          "[memory][guest_page]") {
  using Access = memory::PageAccess;
  TestHeap heap;
  constexpr uint32_t base = 4 * kPage;
  REQUIRE(heap.AllocFixed(base, kPage, kPage, kCommit, kWritable));
  *heap.TranslateRelative(base) = 0x5A;
  uint32_t allocated = 0;
  REQUIRE(heap.AllocRange(base + kPage, base + 3 * kPage - 1, kPage, kPage,
                          kCommit, kMemoryProtectRead, false, &allocated));
  REQUIRE(allocated == base + kPage);
  CHECK(heap.HostAccess(base) == Access::kReadWrite);
  CHECK(*heap.TranslateRelative(base) == 0x5A);
  uint32_t old = 0;
  REQUIRE(heap.Protect(allocated, kPage, kMemoryProtectNoAccess, &old));
  CHECK(old == kMemoryProtectRead);
  CHECK(heap.HostAccess(base) == Access::kReadWrite);
  REQUIRE(heap.Protect(base, kPage, kMemoryProtectRead));
  CHECK(heap.HostAccess(base) == Access::kReadOnly);
  REQUIRE(heap.Protect(base, kPage, kMemoryProtectNoAccess));
  CHECK(heap.HostAccess(base) == Access::kNoAccess);
}

TEST_CASE("Guest protection spans both edges of a shifted physical view",
          "[memory][guest_page]") {
  using Access = memory::PageAccess;
  const bool shared = memory::page_size() > kPage;
  TestHeap heap(shared ? kPage : 0);
  constexpr uint32_t base = 4 * kPage;
  REQUIRE(heap.AllocFixed(base, 12 * kPage, kPage, kCommit, kWritable));
  REQUIRE(heap.Protect(base + kPage, 10 * kPage, kMemoryProtectRead));
  CHECK(heap.HostAccess(base) == Access::kReadWrite);
  CHECK(heap.HostAccess(base + 5 * kPage) == Access::kReadOnly);
  CHECK(heap.HostAccess(base + 11 * kPage) == Access::kReadWrite);
  REQUIRE(heap.Protect(base, 12 * kPage, kMemoryProtectNoAccess));
  CHECK(heap.HostAccess(base) == Access::kNoAccess);
  CHECK(heap.HostAccess(base + 11 * kPage) == Access::kNoAccess);
}

TEST_CASE("Heap serialization restores guest contents and permissions",
          "[memory][guest_page]") {
  using Access = memory::PageAccess;
  TestHeap heap;
  constexpr uint32_t base = 4 * kPage;
  REQUIRE(heap.AllocFixed(base, 8 * kPage, kPage, kCommit, kWritable));
  for (uint32_t page = 0; page < 8; ++page) {
    *heap.TranslateRelative(base + page * kPage) = uint8_t(0x40 + page);
  }
  REQUIRE(heap.Protect(base + kPage, 7 * kPage, kMemoryProtectNoAccess));
  std::vector<uint8_t> bytes(9 * kPage);
  ByteStream stream(bytes.data(), bytes.size());
  REQUIRE(heap.Save(&stream));
  CHECK(heap.HostAccess(base) == Access::kReadWrite);
  CHECK(heap.HostAccess(base + 4 * kPage) == Access::kNoAccess);
  REQUIRE(heap.Protect(base, 8 * kPage, kWritable));
  std::memset(heap.TranslateRelative(base), 0, 8 * kPage);
  stream.set_offset(0);
  REQUIRE(heap.Restore(&stream));
  REQUIRE(heap.HostAccess(base) == Access::kReadWrite);
  CHECK(heap.HostAccess(base + 4 * kPage) == Access::kNoAccess);
  REQUIRE(heap.Protect(base, 8 * kPage, kWritable));
  for (uint32_t page = 0; page < 8; ++page) {
    CHECK(*heap.TranslateRelative(base + page * kPage) == uint8_t(0x40 + page));
  }
}

TEST_CASE("Restoring a sparse heap drops later allocations on the same page",
          "[memory][guest_page]") {
  TestHeap heap;
  constexpr uint32_t base = 4 * kPage;
  REQUIRE(heap.AllocFixed(base, kPage, kPage, kCommit, kMemoryProtectRead));
  std::vector<uint8_t> bytes(2 * kPage);
  ByteStream stream(bytes.data(), bytes.size());
  REQUIRE(heap.Save(&stream));
  REQUIRE(heap.AllocFixed(base + kPage, kPage, kPage, kCommit, kWritable));
  REQUIRE(heap.reserved_page_count() == 2);
  stream.set_offset(0);
  REQUIRE(heap.Restore(&stream));
  CHECK(heap.HostAccess(base) == memory::PageAccess::kReadOnly);
  CHECK(heap.reserved_page_count() == 1);
  heap.Reset();
  CHECK(heap.reserved_page_count() == 0);
}

TEST_CASE("GPU write watches include later guests on a shared host page",
          "[memory][guest_page]") {
  using Access = memory::PageAccess;
  Memory owner;
  TestHeap backing;
  PhysicalHeap view;
  view.Initialize(&owner, backing.TranslateRelative(0),
                  HeapType::kGuestPhysical, 0, backing.heap_size(), kPage,
                  nullptr);
  constexpr uint32_t address = 5 * kPage;
  REQUIRE(view.BaseHeap::AllocFixed(address, kPage, kPage, kCommit, kWritable));
  view.EnableAccessCallbacks(address, 4, true, false);
  CHECK(backing.HostAccess(address) == Access::kReadOnly);
  REQUIRE(view.BaseHeap::AllocFixed(address + kPage, kPage, kPage, kCommit,
                                    kWritable));
  CHECK(backing.HostAccess(address) == Access::kReadOnly);
  view.ArmDataProvider(address, 4);
  CHECK(backing.HostAccess(address) == Access::kNoAccess);
  REQUIRE(view.BaseHeap::AllocFixed(address - kPage, kPage, kPage, kCommit,
                                    kWritable));
  CHECK(backing.HostAccess(address) == Access::kNoAccess);
  CHECK(view.TriggerCallbacks(global_critical_region::Acquire(), address, 4,
                              false, true));
  CHECK(backing.HostAccess(address) == Access::kReadOnly);
  CHECK(view.TriggerCallbacks(global_critical_region::Acquire(), address, 4,
                              true, true));
  CHECK(backing.HostAccess(address) == Access::kReadWrite);
  CHECK_FALSE(view.TriggerCallbacks(global_critical_region::Acquire(), address,
                                    4, true, true));
}

TEST_CASE("Physical writes notify once per watched host page",
          "[memory][guest_page]") {
  using Access = memory::PageAccess;
  Memory owner;
  TestHeap backing;
  PhysicalHeap view;
  view.Initialize(&owner, backing.TranslateRelative(0),
                  HeapType::kGuestPhysical, 0, backing.heap_size(), kPage,
                  nullptr);
  constexpr uint32_t address = 4 * kPage;
  REQUIRE(view.BaseHeap::AllocFixed(address, kPage, kPage, kCommit, kWritable));
  view.EnableAccessCallbacks(address, 4, true, false);
  REQUIRE(view.BaseHeap::AllocFixed(address + kPage, kPage, kPage, kCommit,
                                    kWritable));
  CHECK(backing.HostAccess(address) == Access::kReadOnly);
  CHECK(view.TriggerCallbacks(global_critical_region::Acquire(), address, 4,
                              true, true));
  CHECK(backing.HostAccess(address) == Access::kReadWrite);
  CHECK_FALSE(view.TriggerCallbacks(global_critical_region::Acquire(), address,
                                    4, true, true));
}

TEST_CASE("Invalidation never drops neighbouring GPU watches",
          "[memory][guest_page][partial_unwatch]") {
  using Access = memory::PageAccess;
  Memory owner;
  TestHeap backing;
  PhysicalHeap view;
  view.Initialize(&owner, backing.TranslateRelative(0),
                  HeapType::kGuestPhysical, 0, backing.heap_size(), kPage,
                  nullptr);
  REQUIRE(view.BaseHeap::AllocFixed(4 * kPage, 16 * kPage, kPage, kCommit,
                                    kWritable));
  view.EnableAccessCallbacks(4 * kPage, 16 * kPage, true, false);
  // Simulate a shared-memory callback allowing extra invalidation between
  // two GPU-owned 4 KiB pages. Neither edge covers a whole 16 KiB page.
  void* callback = owner.RegisterPhysicalMemoryInvalidationCallback(
      [](void*, uint32_t, uint32_t, bool) {
        return std::make_pair(5 * kPage, 14 * kPage);
      },
      nullptr);
  REQUIRE(view.TriggerCallbacks(global_critical_region::Acquire(), 9 * kPage, 4,
                                true, false));
  CHECK(backing.HostAccess(9 * kPage) == Access::kReadWrite);
  CHECK(backing.HostAccess(4 * kPage) == Access::kReadOnly);
  CHECK(backing.HostAccess(19 * kPage) == Access::kReadOnly);
  CHECK(view.TriggerCallbacks(global_critical_region::Acquire(), 4 * kPage, 4,
                              true, true));
  CHECK(view.TriggerCallbacks(global_critical_region::Acquire(), 19 * kPage, 4,
                              true, true));
  owner.UnregisterPhysicalMemoryInvalidationCallback(callback);
}

}  // namespace
}  // namespace xe::test
