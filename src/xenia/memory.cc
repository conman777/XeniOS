/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/memory.h"

#include <cerrno>
#include <chrono>
#include <cstring>
#include <random>

#if XE_PLATFORM_APPLE
#include <sys/mman.h>
#endif
#if XE_PLATFORM_ANDROID
#include <android/log.h>
#endif

#include "third_party/fmt/include/fmt/format.h"
#include "xenia/base/assert.h"
#include "xenia/base/byte_stream.h"
#include "xenia/base/clock.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/math.h"
#include "xenia/base/threading.h"

#include "xenia/cpu/mmio_handler.h"
#include "xenia/save_state_live_memory.h"
#include "xenia/save_state_phase2.h"

// TODO(benvanik): move xbox.h out
#include "xenia/xbox.h"

DEFINE_bool(protect_zero, true, "Protect the zero page from reads and writes.",
            "Memory");
DEFINE_bool(protect_on_release, false,
            "Protect released memory to prevent accesses.", "Memory");
DEFINE_bool(scribble_heap, false,
            "Scribble specific or random value into all allocated heap memory.",
            "Memory");
DEFINE_int32(scribble_heap_value, 0,
             "Value used to fill all allocated heap memory. 0 - Random value. "
             "Valid range: [1-255]",
             "Memory");
#if XE_PLATFORM_ANDROID
DEFINE_bool(halo_android_disable_high_4k_physical_routing, false,
            "Disable the Android workaround that routes small 4 KB physical "
            "allocations to high physical memory.",
            "Android");
#endif
namespace xe {
uint32_t get_page_count(uint32_t value, uint32_t page_size) {
  return xe::round_up(value, page_size) / page_size;
}

/**
 * Memory map:
 * 0x00000000 - 0x3FFFFFFF (1024mb) - virtual 4k pages
 * 0x40000000 - 0x7FFFFFFF (1024mb) - virtual 64k pages
 * 0x80000000 - 0x8BFFFFFF ( 192mb) - xex 64k pages
 * 0x8C000000 - 0x8FFFFFFF (  64mb) - xex 64k pages (encrypted)
 * 0x90000000 - 0x9FFFFFFF ( 256mb) - xex 4k pages
 * 0xA0000000 - 0xBFFFFFFF ( 512mb) - physical 64k pages
 * 0xC0000000 - 0xDFFFFFFF          - physical 16mb pages
 * 0xE0000000 - 0xFFFFFFFF          - physical 4k pages
 *
 * We use the host OS to create an entire addressable range for this. That way
 * we don't have to emulate a TLB. It'd be really cool to pass through page
 * sizes or use madvice to let the OS know what to expect.
 *
 * We create our own heap of committed memory that lives at
 * memory_HEAP_LOW to memory_HEAP_HIGH - all normal user allocations
 * come from there. Since the Xbox has no paging, we know that the size of
 * this heap will never need to be larger than ~512MB (realistically, smaller
 * than that). We place it far away from the XEX data and keep the memory
 * around it uncommitted so that we have some warning if things go astray.
 *
 * For XEX/GPU/etc data we allow placement allocations (base_address != 0) and
 * commit the requested memory as needed. This bypasses the standard heap, but
 * XEXs should never be overwriting anything so that's fine. We can also query
 * for previous commits and assert that we really isn't committing twice.
 *
 * GPU memory is mapped onto the lower 512mb of the virtual 4k range (0).
 * So 0xA0000000 = 0x00000000. A more sophisticated allocator could handle
 * this.
 */

static Memory* active_memory_ = nullptr;

void CrashDump() {
  static std::atomic<int> in_crash_dump(0);
  if (in_crash_dump.fetch_add(1)) {
    xe::FatalError(
        "Hard crash: the memory system crashed while dumping a crash dump.");
    return;
  }
  active_memory_->DumpMap();
  --in_crash_dump;
}

xe::memory::PageAccess ToPageAccess(uint32_t protect) {
  bool is_writable = IsWritableProtect(protect);

  if ((protect & kMemoryProtectRead) && !is_writable) {
    return xe::memory::PageAccess::kReadOnly;
  } else if ((protect & kMemoryProtectRead) && is_writable) {
    return xe::memory::PageAccess::kReadWrite;
  } else {
    return xe::memory::PageAccess::kNoAccess;
  }
}

static inline bool ShouldSkipHostCommit(const BaseHeap& heap) {
#if XE_PLATFORM_APPLE
  // On macOS ARM64 the host page size is 16 KB, and mprotect-based "commit"
  // creates fragmentation in the 0..512 MB parent physical heap.
  if (heap.heap_type() == HeapType::kGuestPhysical && heap.heap_base() == 0x0 &&
      xe::memory::page_size() > 0x1000) {
    return true;
  }
#endif
  return false;
}

void RandomizeMemory(void* range_start, uint32_t size) {
  if (!cvars::scribble_heap) {
    return;
  }

  if (!cvars::scribble_heap_value) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> dis(0, std::numeric_limits<uint8_t>::max());

    std::generate(static_cast<char*>(range_start),
                  static_cast<char*>(range_start) + size,
                  [&]() { return dis(gen); });
  } else {
    std::memset(range_start, cvars::scribble_heap_value, size);
  }
}

Memory::Memory() {
  system_page_size_ = uint32_t(xe::memory::page_size());
  system_allocation_granularity_ =
      uint32_t(xe::memory::allocation_granularity());
  assert_zero(active_memory_);
  active_memory_ = this;
}

Memory::~Memory() {
  assert_true(active_memory_ == this);
  active_memory_ = nullptr;

  // Uninstall the MMIO handler, as we won't be able to service more
  // requests.
  mmio_handler_.reset();

  for (auto invalidation_callback : physical_memory_invalidation_callbacks_) {
    delete invalidation_callback;
  }

  heaps_.v00000000.Dispose();
  heaps_.v40000000.Dispose();
  heaps_.v80000000.Dispose();
  heaps_.v90000000.Dispose();
  heaps_.vA0000000.Dispose();
  heaps_.vC0000000.Dispose();
  heaps_.vE0000000.Dispose();
  heaps_.physical.Dispose();

  // Unmap all views and close mapping.
  if (mapping_ != xe::memory::kFileMappingHandleInvalid) {
    UnmapViews();
    xe::memory::CloseFileMappingHandle(mapping_, file_name_);
    mapping_base_ = nullptr;
    mapping_ = xe::memory::kFileMappingHandleInvalid;
  }

  virtual_membase_ = nullptr;
  physical_membase_ = nullptr;
}

bool Memory::Initialize() {
  file_name_ = fmt::format("xenia_memory_{}", Clock::QueryHostTickCount());

  // Create main page file-backed mapping. This is all reserved but
  // uncommitted (so it shouldn't expand page file).
  // Entire 4gb space + 512mb physical, plus alignment slack for 4K offset
  // mappings on platforms with 4K pages.
  const size_t mapping_size =
      xe::round_up(0x120000000ull + system_allocation_granularity_,
                   system_allocation_granularity_);
  mapping_ = xe::memory::CreateFileMappingHandle(
      file_name_, mapping_size, xe::memory::PageAccess::kReadWrite, false);
  if (mapping_ == xe::memory::kFileMappingHandleInvalid) {
    XELOGE("Unable to reserve the 4gb guest address space.");
    assert_always();
    return false;
  }

#if XE_PLATFORM_APPLE
  // On macOS, reserve a contiguous region chosen by the OS, then map views
  // into it at fixed offsets.
  if (MapViewsMac()) {
    XELOGE("Unable to find a continuous block in the 64bit address space.");
    assert_always();
    return false;
  }
  mapping_base_ = views_.all_views[0];
#else
  // Attempt to create our views. This may fail at the first address
  // we pick, so try a few times.
  mapping_base_ = 0;
  for (size_t n = 32; n < 64; n++) {
    auto mapping_base = reinterpret_cast<uint8_t*>(1ull << n);
    if (!MapViews(mapping_base)) {
      mapping_base_ = mapping_base;
      break;
    }
  }
  if (!mapping_base_) {
    XELOGE("Unable to find a continuous block in the 64bit address space.");
    assert_always();
    return false;
  }
#endif
  virtual_membase_ = mapping_base_;
  physical_membase_ = mapping_base_ + 0x100000000ull;

  // Prepare virtual heaps.
  heaps_.v00000000.Initialize(this, virtual_membase_, HeapType::kGuestVirtual,
                              0x00000000, 0x40000000, 4096);
  heaps_.v40000000.Initialize(this, virtual_membase_, HeapType::kGuestVirtual,
                              0x40000000, 0x40000000 - 0x01000000, 64 * 1024);
  heaps_.v80000000.Initialize(this, virtual_membase_, HeapType::kGuestXex,
                              0x80000000, 0x10000000, 64 * 1024);
  heaps_.v90000000.Initialize(this, virtual_membase_, HeapType::kGuestXex,
                              0x90000000, 0x10000000, 4096);

  // Prepare physical heaps.
  heaps_.physical.Initialize(this, physical_membase_, HeapType::kGuestPhysical,
                             0x00000000, 0x20000000, 4096);
  heaps_.vA0000000.Initialize(this, virtual_membase_, HeapType::kGuestPhysical,
                              0xA0000000, 0x20000000, 64 * 1024,
                              &heaps_.physical);
  heaps_.vC0000000.Initialize(this, virtual_membase_, HeapType::kGuestPhysical,
                              0xC0000000, 0x20000000, 16 * 1024 * 1024,
                              &heaps_.physical);
  heaps_.vE0000000.Initialize(this, virtual_membase_, HeapType::kGuestPhysical,
                              0xE0000000, 0x1FD00000, 4096, &heaps_.physical);

  // Protect the first and last 64kb of memory.
  heaps_.v00000000.AllocFixed(
      0x00000000, 0x10000, 0x10000,
      kMemoryAllocationReserve | kMemoryAllocationCommit,
      !cvars::protect_zero ? kMemoryProtectRead | kMemoryProtectWrite
                           : kMemoryProtectNoAccess);
#if XE_PLATFORM_ANDROID
  XELOGI("Android: not reserving final 64KB of physical memory");
#else
  heaps_.physical.AllocFixed(0x1FFF0000, 0x10000, 0x10000,
                             kMemoryAllocationReserve, kMemoryProtectNoAccess);
#endif

  // GPU writeback.
  // 0xC... is physical, 0x7F... is virtual. We may need to overlay these.
  heaps_.vC0000000.AllocFixed(
      0xC0000000, 0x01000000, 32,
      kMemoryAllocationReserve | kMemoryAllocationCommit,
      kMemoryProtectRead | kMemoryProtectWrite);

  // TODO(Gliniak): Seems like GPU has access to whole physical memory range
  // without any restriction. This however needs some form of validation.
  // That's why we're commiting whole physical memory range and deal with
  // allocations issues on custom page protection level.
  // Commit the entire 512MB physical memory range
  xe::memory::AllocFixed(heaps_.physical.TranslateRelative(0x01000000),
                         0x1F000000, xe::memory::AllocationType::kCommit,
                         xe::memory::PageAccess::kReadWrite);

  // Add handlers for MMIO.
  mmio_handler_ = cpu::MMIOHandler::Install(
      virtual_membase_, physical_membase_, physical_membase_ + 0x1FFFFFFF,
      HostToGuestVirtualThunk, this, AccessViolationCallbackThunk, this,
      nullptr, nullptr);
  if (!mmio_handler_) {
    XELOGE("Unable to install MMIO handlers");
    assert_always();
    return false;
  }

  // ?
  // Android titles such as Halo: Reach request a near-full physical heap block
  // during startup. Keeping this unclear reservation on Android fragments the
  // top of the 512 MB physical range enough to make those allocations fail.
#if XE_PLATFORM_ANDROID
  XELOGI("Android: skipping unknown 0x340000 physical reservation");
#else
  uint32_t unk_phys_alloc;
  heaps_.vA0000000.Alloc(0x340000, 64 * 1024, kMemoryAllocationReserve,
                         kMemoryProtectNoAccess, true, &unk_phys_alloc);
#endif

  uint32_t unknown_xex_range;  // Probably hypervisor?
  heaps_.v80000000.Alloc(0x40000, 4 * 1024, kMemoryAllocationCommit,
                         kMemoryProtectRead | kMemoryProtectWrite, false,
                         &unknown_xex_range);

  // Value taken from 544307D5. Title explicitly access this address and this is
  // a value underneath it (It's constant between multiple runs)
  uint32_t value_to_write = xe::byte_swap(0x2a6e3f38);
  memcpy(TranslateVirtual(0x80000000 + 0x1C), &value_to_write,
         sizeof(uint32_t));

  return true;
}

void Memory::SetMMIOExceptionRecordingCallback(
    cpu::MmioAccessRecordCallback callback, void* context) {
  mmio_handler_->SetMMIOExceptionRecordingCallback(callback, context);
}

static const struct {
  uint64_t virtual_address_start;
  uint64_t virtual_address_end;
  uint64_t target_address;
} map_info[] = {
    // (1024mb) - virtual 4k pages
    {
        0x00000000,
        0x3FFFFFFF,
        0x0000000000000000ull,
    },
    // (1024mb) - virtual 64k pages (cont)
    {
        0x40000000,
        0x7EFFFFFF,
        0x0000000040000000ull,
    },
    //   (16mb) - GPU writeback + 15mb of XPS?
    {
        0x7F000000,
        0x7FFFFFFF,
        0x0000000100000000ull,
    },
    //  (256mb) - xex 64k pages
    {
        0x80000000,
        0x8FFFFFFF,
        0x0000000080000000ull,
    },
    //  (256mb) - xex 4k pages
    {
        0x90000000,
        0x9FFFFFFF,
        0x0000000080000000ull,
    },
    //  (512mb) - physical 64k pages
    {
        0xA0000000,
        0xBFFFFFFF,
        0x0000000100000000ull,
    },
    //          - physical 16mb pages
    {
        0xC0000000,
        0xDFFFFFFF,
        0x0000000100000000ull,
    },
    //          - physical 4k pages
    {
        0xE0000000,
        0xFFFFFFFF,
        0x0000000100001000ull,
    },
    //          - physical raw
    {
        0x100000000,
        0x11FFFFFFF,
        0x0000000100000000ull,
    },
};
#if XE_PLATFORM_APPLE
int Memory::MapViewsMac() {
  assert_true(xe::countof(map_info) == xe::countof(views_.all_views));

  // macOS does not guarantee that a non-MAP_FIXED mmap will honor the requested
  // address. Reserve a contiguous address range first, then MAP_FIXED each view
  // within that reserved range to keep the guest layout identical to Windows.
  const size_t total_size =
      map_info[xe::countof(map_info) - 1].virtual_address_end -
      map_info[0].virtual_address_start + 1;

  void* reserved_base =
      mmap(nullptr, total_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (reserved_base == MAP_FAILED) {
    XELOGE("MapViewsMac: reserve failed: {}", std::strerror(errno));
    return 1;
  }

  uint8_t* mapping_base = reinterpret_cast<uint8_t*>(reserved_base);
  uint64_t granularity_mask = ~uint64_t(system_allocation_granularity_ - 1);

  for (size_t n = 0; n < xe::countof(map_info); n++) {
    size_t view_size =
        map_info[n].virtual_address_end - map_info[n].virtual_address_start + 1;
    size_t file_offset = map_info[n].target_address & granularity_mask;
    void* target_address = mapping_base + map_info[n].virtual_address_start;
    void* result = mmap(target_address, view_size, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_FIXED, mapping_, file_offset);
    if (result == MAP_FAILED || result != target_address) {
      int err = errno;
      XELOGE(
          "MapViewsMac: map failed view {} addr 0x{:016X} size 0x{:X} "
          "offset 0x{:X} err {} ({})",
          n, reinterpret_cast<uintptr_t>(target_address), view_size,
          file_offset, err, std::strerror(err));
      munmap(reserved_base, total_size);
      for (auto& view : views_.all_views) {
        view = nullptr;
      }
      return 1;
    }
    views_.all_views[n] = reinterpret_cast<uint8_t*>(result);
  }

  return 0;
}
#endif  // XE_PLATFORM_APPLE
int Memory::MapViews(uint8_t* mapping_base) {
  assert_true(xe::countof(map_info) == xe::countof(views_.all_views));
  // 0xE0000000 4 KB offset is emulated via host_address_offset and on the CPU
  // side if system allocation granularity is bigger than 4 KB.
  uint64_t granularity_mask = ~uint64_t(system_allocation_granularity_ - 1);
  for (size_t n = 0; n < xe::countof(map_info); n++) {
    views_.all_views[n] = reinterpret_cast<uint8_t*>(xe::memory::MapFileView(
        mapping_, mapping_base + map_info[n].virtual_address_start,
        map_info[n].virtual_address_end - map_info[n].virtual_address_start + 1,
        xe::memory::PageAccess::kReadWrite,
        map_info[n].target_address & granularity_mask));
    if (!views_.all_views[n]) {
      // Failed, so bail and try again.
      UnmapViews();
      return 1;
    }
  }
  return 0;
}

void Memory::UnmapViews() {
  for (size_t n = 0; n < xe::countof(views_.all_views); n++) {
    if (views_.all_views[n]) {
      size_t length = map_info[n].virtual_address_end -
                      map_info[n].virtual_address_start + 1;
      xe::memory::UnmapFileView(mapping_, views_.all_views[n], length);
    }
  }
}

void Memory::Reset() {
  heaps_.v00000000.Reset();
  heaps_.v40000000.Reset();
  heaps_.v80000000.Reset();
  heaps_.v90000000.Reset();
  heaps_.physical.Reset();
}
// clang does not like non-standard layout offsetof
#if XE_COMPILER_MSVC == 1 && XE_COMPILER_CLANG_CL == 0
XE_NOALIAS
const BaseHeap* Memory::LookupHeap(uint32_t address) const {
#define HEAP_INDEX(name) \
  offsetof(Memory, heaps_.name) - offsetof(Memory, heaps_)

  const char* heap_select = (const char*)&this->heaps_;

  unsigned selected_heap_offset = 0;
  unsigned high_nibble = address >> 28;

  if (high_nibble < 0x4) {
    selected_heap_offset = HEAP_INDEX(v00000000);
  } else if (address < 0x7F000000) {
    selected_heap_offset = HEAP_INDEX(v40000000);
  } else if (high_nibble < 0x8) {
    heap_select = nullptr;
    // return nullptr;
  } else if (high_nibble < 0x9) {
    selected_heap_offset = HEAP_INDEX(v80000000);
    // return &heaps_.v80000000;
  } else if (high_nibble < 0xA) {
    // return &heaps_.v90000000;
    selected_heap_offset = HEAP_INDEX(v90000000);
  } else if (high_nibble < 0xC) {
    // return &heaps_.vA0000000;
    selected_heap_offset = HEAP_INDEX(vA0000000);
  } else if (high_nibble < 0xE) {
    // return &heaps_.vC0000000;
    selected_heap_offset = HEAP_INDEX(vC0000000);
  } else if (address < 0xFFD00000) {
    // return &heaps_.vE0000000;
    selected_heap_offset = HEAP_INDEX(vE0000000);
  } else {
    //  return nullptr;
    heap_select = nullptr;
  }
  return reinterpret_cast<const BaseHeap*>(selected_heap_offset + heap_select);
}
#else
XE_NOALIAS
const BaseHeap* Memory::LookupHeap(uint32_t address) const {
  if (address < 0x40000000) {
    return &heaps_.v00000000;
  } else if (address < 0x7F000000) {
    return &heaps_.v40000000;
  } else if (address < 0x80000000) {
    return nullptr;
  } else if (address < 0x90000000) {
    return &heaps_.v80000000;
  } else if (address < 0xA0000000) {
    return &heaps_.v90000000;
  } else if (address < 0xC0000000) {
    return &heaps_.vA0000000;
  } else if (address < 0xE0000000) {
    return &heaps_.vC0000000;
  } else if (address < 0xFFD00000) {
    return &heaps_.vE0000000;
  } else {
    return nullptr;
  }
}
#endif
BaseHeap* Memory::LookupHeapByType(bool physical, uint32_t page_size) {
  if (physical) {
    if (page_size <= 4096) {
      return &heaps_.vE0000000;
    } else if (page_size <= 64 * 1024) {
      return &heaps_.vA0000000;
    } else {
      return &heaps_.vC0000000;
    }
  } else {
    if (page_size <= 4096) {
      return &heaps_.v00000000;
    } else {
      return &heaps_.v40000000;
    }
  }
}

VirtualHeap* Memory::GetPhysicalHeap() { return &heaps_.physical; }

void Memory::GetHeapsPageStatsSummary(const BaseHeap* const* provided_heaps,
                                      size_t heaps_count,
                                      uint32_t& unreserved_pages,
                                      uint32_t& reserved_pages,
                                      uint32_t& used_pages,
                                      uint32_t& reserved_bytes) {
  auto lock = global_critical_region_.Acquire();
  for (size_t i = 0; i < heaps_count; i++) {
    const BaseHeap* heap = provided_heaps[i];
    uint32_t heap_unreserved_pages = heap->unreserved_page_count();
    uint32_t heap_reserved_pages = heap->reserved_page_count();

    unreserved_pages += heap_unreserved_pages;
    reserved_pages += heap_reserved_pages;
    used_pages += ((heap->total_page_count() - heap_unreserved_pages) *
                   heap->page_size()) /
                  4096;
    reserved_bytes += heap_reserved_pages * heap->page_size();
  }
}

uint32_t Memory::HostToGuestVirtual(const void* host_address) const {
  size_t virtual_address = reinterpret_cast<size_t>(host_address) -
                           reinterpret_cast<size_t>(virtual_membase_);
  uint32_t vE0000000_host_offset = heaps_.vE0000000.host_address_offset();
  size_t vE0000000_host_base =
      size_t(heaps_.vE0000000.heap_base()) + vE0000000_host_offset;
  if (virtual_address >= vE0000000_host_base &&
      virtual_address <=
          (vE0000000_host_base + (heaps_.vE0000000.heap_size() - 1))) {
    virtual_address -= vE0000000_host_offset;
  }
  return uint32_t(virtual_address);
}

uint32_t Memory::HostToGuestVirtualThunk(const void* context,
                                         const void* host_address) {
  return reinterpret_cast<const Memory*>(context)->HostToGuestVirtual(
      host_address);
}

uint32_t Memory::GetPhysicalAddress(uint32_t address) const {
  const BaseHeap* heap = LookupHeap(address);
  if (!heap || heap->heap_type() != HeapType::kGuestPhysical) {
    return UINT32_MAX;
  }
  return static_cast<const PhysicalHeap*>(heap)->GetPhysicalAddress(address);
}

void Memory::Zero(uint32_t address, uint32_t size) {
  std::memset(TranslateVirtual(address), 0, size);
}

void Memory::Fill(uint32_t address, uint32_t size, uint8_t value) {
  std::memset(TranslateVirtual(address), value, size);
}

void Memory::Copy(uint32_t dest, uint32_t src, uint32_t size) {
  uint8_t* pdest = TranslateVirtual(dest);
  const uint8_t* psrc = TranslateVirtual(src);
  std::memcpy(pdest, psrc, size);
}

uint32_t Memory::SearchAligned(uint32_t start, uint32_t end,
                               const uint32_t* values, size_t value_count) {
  assert_true(start <= end);
  auto p = TranslateVirtual<const uint32_t*>(start);
  auto pe = TranslateVirtual<const uint32_t*>(end);
  while (p != pe) {
    if (*p == values[0]) {
      const uint32_t* pc = p + 1;
      size_t matched = 1;
      for (size_t n = 1; n < value_count; n++, pc++) {
        if (*pc != values[n]) {
          break;
        }
        matched++;
      }
      if (matched == value_count) {
        return HostToGuestVirtual(p);
      }
    }
    p++;
  }
  return 0;
}

bool Memory::AddVirtualMappedRange(uint32_t virtual_address, uint32_t mask,
                                   uint32_t size, void* context,
                                   cpu::MMIOReadCallback read_callback,
                                   cpu::MMIOWriteCallback write_callback) {
  if (!xe::memory::AllocFixed(TranslateVirtual(virtual_address), size,
                              xe::memory::AllocationType::kCommit,
                              xe::memory::PageAccess::kNoAccess)) {
    XELOGE("Unable to map range; commit/protect failed");
    return false;
  }
  return mmio_handler_->RegisterRange(virtual_address, mask, size, context,
                                      read_callback, write_callback);
}

cpu::MMIORange* Memory::LookupVirtualMappedRange(uint32_t virtual_address) {
  return mmio_handler_->LookupRange(virtual_address);
}

bool Memory::AccessViolationCallback(
    global_unique_lock_type global_lock_locked_once, void* host_address,
    bool is_write) {
  // Access via physical_membase_ is special, when need to bypass everything
  // (for instance, for a data provider to actually write the data) so only
  // triggering callbacks on virtual memory regions.
  if (reinterpret_cast<size_t>(host_address) <
          reinterpret_cast<size_t>(virtual_membase_) ||
      reinterpret_cast<size_t>(host_address) >=
          reinterpret_cast<size_t>(physical_membase_)) {
    return false;
  }
  uint32_t virtual_address = HostToGuestVirtual(host_address);
  ++(is_write ? access_violation_writes : access_violation_reads);
  BaseHeap* heap = LookupHeap(virtual_address);
  if (heap->heap_type() != HeapType::kGuestPhysical) {
    return false;
  }

  // Access violation callbacks from the guest are triggered when the global
  // critical region mutex is locked once.
  //
  // Will be rounded to physical page boundaries internally, so just pass 1 as
  // the length - guranteed not to cross page boundaries also.
  auto physical_heap = static_cast<PhysicalHeap*>(heap);
  return physical_heap->TriggerCallbacks(std::move(global_lock_locked_once),
                                         virtual_address, 1, is_write, false);
}

bool Memory::AccessViolationCallbackThunk(
    global_unique_lock_type global_lock_locked_once, void* context,
    void* host_address, bool is_write) {
  return reinterpret_cast<Memory*>(context)->AccessViolationCallback(
      std::move(global_lock_locked_once), host_address, is_write);
}

bool Memory::TriggerPhysicalMemoryCallbacks(
    global_unique_lock_type global_lock_locked_once, uint32_t virtual_address,
    uint32_t length, bool is_write, bool unwatch_exact_range, bool unprotect) {
  BaseHeap* heap = LookupHeap(virtual_address);
  if (heap->heap_type() == HeapType::kGuestPhysical) {
    auto physical_heap = static_cast<PhysicalHeap*>(heap);
    return physical_heap->TriggerCallbacks(std::move(global_lock_locked_once),
                                           virtual_address, length, is_write,
                                           unwatch_exact_range, unprotect);
  }
  return false;
}

void* Memory::RegisterPhysicalMemoryInvalidationCallback(
    PhysicalMemoryInvalidationCallback callback, void* callback_context) {
  auto entry = new std::pair<PhysicalMemoryInvalidationCallback, void*>(
      callback, callback_context);
  auto lock = global_critical_region_.Acquire();
  physical_memory_invalidation_callbacks_.push_back(entry);
  return entry;
}

void Memory::UnregisterPhysicalMemoryInvalidationCallback(
    void* callback_handle) {
  auto entry =
      reinterpret_cast<std::pair<PhysicalMemoryInvalidationCallback, void*>*>(
          callback_handle);
  {
    auto lock = global_critical_region_.Acquire();
    auto it = std::find(physical_memory_invalidation_callbacks_.begin(),
                        physical_memory_invalidation_callbacks_.end(), entry);
    assert_true(it != physical_memory_invalidation_callbacks_.end());
    if (it != physical_memory_invalidation_callbacks_.end()) {
      physical_memory_invalidation_callbacks_.erase(it);
    }
  }
  delete entry;
}

void Memory::TakeDeferredPhysicalWritesLocked(uint32_t start, uint32_t end,
                                              bool copy,
                                              bool record_guest_access) {
  if (start >= end || deferred_physical_writes_.empty()) {
    return;
  }
  auto it = deferred_physical_writes_.upper_bound(start);
  if (it != deferred_physical_writes_.begin()) {
    --it;
  }
  while (it != deferred_physical_writes_.end() && it->first < end) {
    uint32_t entry_start = it->first;
    uint32_t entry_end = entry_start + it->second.length;
    if (entry_end <= start) {
      ++it;
      continue;
    }
    DeferredPhysicalWrite entry = it->second;
    it = deferred_physical_writes_.erase(it);
    uint32_t take_start = std::max(entry_start, start);
    uint32_t take_end = std::min(entry_end, end);
    if (copy) {
      ++deferred_provide_calls;
      deferred_bytes_provided += take_end - take_start;
      if (record_guest_access && entry.tag != 0) {
        deferred_provided_tags_.insert(entry.tag);
      }
      std::memcpy(TranslatePhysical(take_start),
                  entry.src + (take_start - entry_start),
                  take_end - take_start);
    }
    // Keep the parts outside the range.
    if (entry_start < take_start) {
      deferred_physical_writes_.emplace(
          entry_start, DeferredPhysicalWrite{take_start - entry_start,
                                             entry.src, entry.tag});
    }
    if (take_end < entry_end) {
      it = deferred_physical_writes_
               .emplace(take_end,
                        DeferredPhysicalWrite{
                            entry_end - take_end,
                            entry.src + (take_end - entry_start), entry.tag})
               .first;
      ++it;
    }
  }
}

void Memory::DeferPhysicalMemoryWrite(uint32_t physical_address,
                                      uint32_t length, const void* src,
                                      uint64_t tag) {
  if (!length) {
    return;
  }
  bool already_armed = false;
  {
    std::lock_guard<std::mutex> lock(deferred_physical_writes_mutex_);
    // Older deferred bytes in the range are superseded, not copied.
    TakeDeferredPhysicalWritesLocked(physical_address,
                                     physical_address + length, false, false);
    deferred_physical_writes_.emplace(
        physical_address,
        DeferredPhysicalWrite{length, static_cast<const uint8_t*>(src), tag});
    deferred_bytes_registered += length;
    if (deferred_armed_ranges_stale_.exchange(false,
                                              std::memory_order_acq_rel)) {
      deferred_armed_ranges_.clear();
    }
    auto armed_it = deferred_armed_ranges_.upper_bound(physical_address);
    if (armed_it != deferred_armed_ranges_.begin()) {
      --armed_it;
      already_armed = armed_it->second >= physical_address + length;
    }
    if (!already_armed) {
      deferred_armed_ranges_[physical_address] = physical_address + length;
    }
  }
  if (already_armed) {
    return;
  }
  // Protect after the entry exists, so a fault always finds it. Never done
  // while holding the deferred write mutex (faults take the global lock
  // first, then that mutex).
  heaps_.vA0000000.ArmDataProvider(physical_address, length);
  heaps_.vC0000000.ArmDataProvider(physical_address, length);
  heaps_.vE0000000.ArmDataProvider(physical_address, length);
}

bool Memory::ConsumeDeferredPhysicalWriteAccessed(uint64_t tag) {
  if (!tag) {
    return false;
  }
  std::lock_guard<std::mutex> lock(deferred_physical_writes_mutex_);
  return deferred_provided_tags_.erase(tag) > 0;
}

void Memory::FlushDeferredPhysicalMemoryWrites(uint32_t physical_address,
                                               uint32_t length) {
  std::lock_guard<std::mutex> lock(deferred_physical_writes_mutex_);
  TakeDeferredPhysicalWritesLocked(
      physical_address, uint32_t(std::min(uint64_t(physical_address) + length,
                                          uint64_t(UINT32_MAX))),
      true, false);
}

void Memory::DropDeferredPhysicalMemoryWrites() {
  std::lock_guard<std::mutex> lock(deferred_physical_writes_mutex_);
  deferred_physical_writes_.clear();
  deferred_provided_tags_.clear();
  // Protection may have been reset with the memory image.
  deferred_armed_ranges_.clear();
}

void Memory::ProvideDeferredPhysicalMemoryWrites(uint32_t physical_address,
                                                 uint32_t length) {
  std::lock_guard<std::mutex> lock(deferred_physical_writes_mutex_);
  TakeDeferredPhysicalWritesLocked(physical_address, physical_address + length,
                                   true, true);
}

void Memory::EnablePhysicalMemoryAccessCallbacks(
    uint32_t physical_address, uint32_t length,
    bool enable_invalidation_notifications, bool enable_data_providers) {
  heaps_.vA0000000.EnableAccessCallbacks(physical_address, length,
                                         enable_invalidation_notifications,
                                         enable_data_providers);
  heaps_.vC0000000.EnableAccessCallbacks(physical_address, length,
                                         enable_invalidation_notifications,
                                         enable_data_providers);
  heaps_.vE0000000.EnableAccessCallbacks(physical_address, length,
                                         enable_invalidation_notifications,
                                         enable_data_providers);
}

uint32_t Memory::SystemHeapAlloc(uint32_t size, uint32_t alignment,
                                 uint32_t system_heap_flags) {
  // TODO(benvanik): lightweight pool.
  bool is_physical = !!(system_heap_flags & kSystemHeapPhysical);
  auto heap = LookupHeapByType(is_physical, 4096);
  uint32_t address;
  if (!heap->AllocSystemHeap(
          size, alignment, kMemoryAllocationReserve | kMemoryAllocationCommit,
          kMemoryProtectRead | kMemoryProtectWrite, false, &address)) {
    return 0;
  }
  Zero(address, size);
  return address;
}

void Memory::SystemHeapFree(uint32_t address, uint32_t* out_region_size) {
  if (!address) {
    return;
  }
  // TODO(benvanik): lightweight pool.
  auto heap = LookupHeap(address);
  heap->Release(address, out_region_size);
}

void Memory::DumpMap() {
  XELOGE("==================================================================");
  XELOGE("Memory Dump");
  XELOGE("==================================================================");
  XELOGE("               System Page Size: {0} ({0:08X})", system_page_size_);
  XELOGE("  System Allocation Granularity: {0} ({0:08X})",
         system_allocation_granularity_);
  XELOGE("                Virtual Membase: {}",
         static_cast<void*>(virtual_membase_));
  XELOGE("               Physical Membase: {}",
         static_cast<void*>(physical_membase_));
  XELOGE("");
  XELOGE("------------------------------------------------------------------");
  XELOGE("Virtual Heaps");
  XELOGE("------------------------------------------------------------------");
  XELOGE("");
  heaps_.v00000000.DumpMap();
  heaps_.v40000000.DumpMap();
  heaps_.v80000000.DumpMap();
  heaps_.v90000000.DumpMap();
  XELOGE("");
  XELOGE("------------------------------------------------------------------");
  XELOGE("Physical Heaps");
  XELOGE("------------------------------------------------------------------");
  XELOGE("");
  heaps_.physical.DumpMap();
  heaps_.vA0000000.DumpMap();
  heaps_.vC0000000.DumpMap();
  heaps_.vE0000000.DumpMap();
  XELOGE("");
}

bool Memory::Save(ByteStream* stream) {
  XELOGD("Serializing memory...");
  return heaps_.v00000000.Save(stream) && heaps_.v40000000.Save(stream) &&
         heaps_.v80000000.Save(stream) && heaps_.v90000000.Save(stream) &&
         heaps_.physical.Save(stream);
}

bool Memory::Restore(ByteStream* stream) {
  XELOGD("Restoring memory...");
  if (!heaps_.v00000000.Restore(stream) || !heaps_.v40000000.Restore(stream) ||
      !heaps_.v80000000.Restore(stream) || !heaps_.v90000000.Restore(stream) ||
      !heaps_.physical.Restore(stream)) {
    return false;
  }
  return RestorePhysicalAliasHeaps();
}

bool Memory::RestorePhysicalAliasHeaps() {
  auto global_lock = global_critical_region_.Acquire();

  // Clear pre-restore write-watches / deferred data providers and wipe stale
  // alias page tables before rebuilding them from the restored physical heap.
  heaps_.vA0000000.ClearAccessCallbacks();
  heaps_.vC0000000.ClearAccessCallbacks();
  heaps_.vE0000000.ClearAccessCallbacks();
  heaps_.vA0000000.Reset();
  heaps_.vC0000000.Reset();
  heaps_.vE0000000.Reset();

  const auto& parent_table = heaps_.physical.page_table_;
  const uint32_t total_pages = uint32_t(parent_table.size());
  uint32_t synced_a = 0;
  uint32_t synced_c = 0;
  uint32_t synced_e = 0;

  auto populate_alias_region = [&](PhysicalHeap* target, uint32_t start_page,
                                   uint32_t region_pages) -> bool {
    const uint32_t phys_start = start_page << 12;
    const uint32_t phys_size = region_pages << 12;
    const uint32_t phys_offset = target->GetPhysicalAddress(target->heap_base_);
    const uint32_t alias_start =
        (phys_start - phys_offset) >> target->page_size_shift_;
    const uint32_t alias_count = phys_size >> target->page_size_shift_;
    const uint32_t parent_per_alias = target->page_size_ >> 12;
    if (!alias_count || alias_start >= target->page_table_.size() ||
        alias_count > target->page_table_.size() - alias_start) {
      return false;
    }

    uint32_t run_start = UINT32_MAX;
    memory::PageAccess run_access = memory::PageAccess::kNoAccess;
    auto flush_run = [&](uint32_t run_end) -> bool {
      if (run_start == UINT32_MAX || run_end <= run_start) {
        return true;
      }
      const uint32_t run_count = run_end - run_start;
      if (!target->SetHostAccess(run_start, run_count, run_access, true)) {
        return false;
      }
#if XE_PLATFORM_WIN32
      if (!target->SetHostAccess(run_start, run_count, run_access, false)) {
        return false;
      }
#endif
      run_start = UINT32_MAX;
      return true;
    };

    for (uint32_t k = 0; k < alias_count; ++k) {
      uint32_t combined_state = 0;
      uint32_t alloc_protect = 0;
      uint32_t current_protect = 0;
      const uint32_t parent_begin = start_page + k * parent_per_alias;
      for (uint32_t sub = 0; sub < parent_per_alias; ++sub) {
        const auto& src = parent_table[parent_begin + sub];
        combined_state |= src.state;
        if (!alloc_protect && src.allocation_protect) {
          alloc_protect = src.allocation_protect;
        }
        current_protect |= src.current_protect;
      }
      auto& dst = target->page_table_[alias_start + k];
      dst.base_address = alias_start;
      dst.region_page_count = alias_count;
      dst.allocation_protect = alloc_protect;
      dst.current_protect = current_protect;
      dst.state = combined_state;
      if (combined_state & kMemoryAllocationReserve) {
        --target->unreserved_page_count_;
      }

      if (combined_state & kMemoryAllocationCommit) {
        const auto access = ToPageAccess(current_protect);
        if (run_start == UINT32_MAX) {
          run_start = alias_start + k;
          run_access = access;
        } else if (access != run_access) {
          if (!flush_run(alias_start + k)) {
            return false;
          }
          run_start = alias_start + k;
          run_access = access;
        }
      } else {
        if (!flush_run(alias_start + k)) {
          return false;
        }
      }
    }
    return flush_run(alias_start + alias_count);
  };

  uint32_t page = 0;
  while (page < total_pages) {
    const auto& entry = parent_table[page];
    if (!entry.state) {
      ++page;
      continue;
    }
    uint32_t region_end = page + 1;
    if (entry.base_address == page && entry.region_page_count > 0 &&
        page + entry.region_page_count <= total_pages) {
      region_end = page + entry.region_page_count;
    } else {
      const uint32_t base_addr = entry.base_address;
      while (region_end < total_pages && parent_table[region_end].state != 0 &&
             parent_table[region_end].base_address == base_addr) {
        ++region_end;
      }
    }
    const uint32_t region_pages = region_end - page;
    const uint32_t phys_start = page << 12;
    const uint32_t phys_size = region_pages << 12;

    PhysicalHeap* target = nullptr;
    if (phys_start == 0x00000000 && phys_size == 0x01000000) {
      target = &heaps_.vC0000000;
      ++synced_c;
    } else if ((phys_start & 0xFFFF) == 0 && (phys_size & 0xFFFF) == 0) {
      target = &heaps_.vA0000000;
      ++synced_a;
    } else if (phys_start >= 0x1000 &&
               uint64_t(phys_start) + phys_size <=
                   0x1000ull + heaps_.vE0000000.heap_size_) {
      target = &heaps_.vE0000000;
      ++synced_e;
    } else if ((phys_start & 0xFFFFFF) == 0 && (phys_size & 0xFFFFFF) == 0) {
      target = &heaps_.vC0000000;
      ++synced_c;
    }

    if (target && !populate_alias_region(target, page, region_pages)) {
      XELOGE(
          "Memory::RestorePhysicalAliasHeaps failed to populate region "
          "phys=0x{:08X} size=0x{:08X} in heap 0x{:08X}",
          phys_start, phys_size, target->heap_base_);
      return false;
    }
    page = region_end;
  }

#if XE_PLATFORM_WIN32
  // On Windows the physical alias views (0xA0000000/0xC0000000/0xE0000000) are
  // separate MapViewOfFileEx views of the SEC_RESERVE page-file section. Commit
  // and synchronize host protections across all three views for every committed
  // physical run so accesses via any alias view cannot fault on uncommitted
  // host PTEs (zero extra RAM since all views share backing pages).
  PhysicalHeap* const alias_heaps[3] = {&heaps_.vA0000000, &heaps_.vC0000000,
                                        &heaps_.vE0000000};
  uint32_t run_begin = UINT32_MAX;
  memory::PageAccess run_access = memory::PageAccess::kNoAccess;
  auto commit_all_views = [&](uint32_t run_end) -> bool {
    if (run_begin == UINT32_MAX || run_end <= run_begin) {
      return true;
    }
    const uint32_t phys_start = run_begin << 12;
    const uint32_t phys_end = run_end << 12;
    for (PhysicalHeap* heap : alias_heaps) {
      const uint32_t phys_offset = heap->GetPhysicalAddress(heap->heap_base_);
      const uint32_t clamped_start = std::max(phys_start, phys_offset);
      const uint32_t clamped_end =
          std::min(phys_end, phys_offset + heap->heap_size_);
      if (clamped_start >= clamped_end) {
        continue;
      }
      uint8_t* ptr = heap->membase_ + heap->heap_base_ +
                     heap->host_address_offset_ +
                     (clamped_start - phys_offset);
      const size_t len = clamped_end - clamped_start;
      if (!xe::memory::AllocFixed(ptr, len, xe::memory::AllocationType::kCommit,
                                  run_access)) {
        return false;
      }
      if (!xe::memory::Protect(ptr, len, run_access)) {
        return false;
      }
    }
    run_begin = UINT32_MAX;
    return true;
  };
  for (uint32_t p = 0; p < total_pages; ++p) {
    const auto& entry = parent_table[p];
    if (entry.state & kMemoryAllocationCommit) {
      const auto access = ToPageAccess(entry.current_protect);
      if (run_begin == UINT32_MAX) {
        run_begin = p;
        run_access = access;
      } else if (access != run_access) {
        if (!commit_all_views(p)) {
          return false;
        }
        run_begin = p;
        run_access = access;
      }
    } else {
      if (!commit_all_views(p)) {
        return false;
      }
    }
  }
  if (!commit_all_views(total_pages)) {
    return false;
  }
#endif

  XELOGI(
      "Memory::RestorePhysicalAliasHeaps: synced regions vA={} vC={} vE={}",
      synced_a, synced_c, synced_e);
  return true;
}

bool Memory::AdoptRestoredPhysicalRegion(PhysicalHeap* target_heap,
                                         uint32_t physical_address) {
  auto global_lock = global_critical_region_.Acquire();
  const uint32_t parent_page = physical_address >> 12;
  const auto& parent_table = heaps_.physical.page_table_;
  if (parent_page >= parent_table.size() || !parent_table[parent_page].state) {
    return false;
  }
  const uint32_t region_start = parent_table[parent_page].base_address;
  const uint32_t region_pages = parent_table[parent_page].region_page_count;
  if (!region_pages || region_start + region_pages > parent_table.size()) {
    return false;
  }
  const uint32_t phys_start = region_start << 12;
  const uint32_t phys_size = region_pages << 12;
  const uint32_t target_offset =
      target_heap->GetPhysicalAddress(target_heap->heap_base_);
  if (phys_start < target_offset ||
      uint64_t(phys_start) + phys_size >
          uint64_t(target_offset) + target_heap->heap_size_ ||
      ((phys_start - target_offset) & (target_heap->page_size_ - 1)) != 0 ||
      (phys_size & (target_heap->page_size_ - 1)) != 0) {
    return false;
  }
  const uint32_t target_start =
      (phys_start - target_offset) >> target_heap->page_size_shift_;
  const uint32_t target_count = phys_size >> target_heap->page_size_shift_;
  for (uint32_t k = 0; k < target_count; ++k) {
    if (target_heap->page_table_[target_start + k].state != 0) {
      return false;
    }
  }

  // Remove the matching region from whichever sibling alias heap currently
  // holds it so MmQueryStatistics never double-counts physical pages.
  PhysicalHeap* const alias_heaps[3] = {&heaps_.vA0000000, &heaps_.vC0000000,
                                        &heaps_.vE0000000};
  for (PhysicalHeap* sib : alias_heaps) {
    if (sib == target_heap) {
      continue;
    }
    const uint32_t sib_offset = sib->GetPhysicalAddress(sib->heap_base_);
    if (phys_start < sib_offset ||
        uint64_t(phys_start) + phys_size >
            uint64_t(sib_offset) + sib->heap_size_ ||
        ((phys_start - sib_offset) & (sib->page_size_ - 1)) != 0 ||
        (phys_size & (sib->page_size_ - 1)) != 0) {
      continue;
    }
    const uint32_t sib_start = (phys_start - sib_offset) >> sib->page_size_shift_;
    const uint32_t sib_count = phys_size >> sib->page_size_shift_;
    if (sib_start < sib->page_table_.size() &&
        sib->page_table_[sib_start].state != 0 &&
        sib->page_table_[sib_start].base_address == sib_start &&
        sib->page_table_[sib_start].region_page_count == sib_count) {
      for (uint32_t k = 0; k < sib_count; ++k) {
        if (sib->page_table_[sib_start + k].state & kMemoryAllocationReserve) {
          ++sib->unreserved_page_count_;
        }
        sib->page_table_[sib_start + k].qword = 0;
      }
      break;
    }
  }

  const uint32_t parent_per_target = target_heap->page_size_ >> 12;
  for (uint32_t k = 0; k < target_count; ++k) {
    uint32_t combined_state = 0;
    uint32_t alloc_protect = 0;
    uint32_t current_protect = 0;
    const uint32_t parent_begin = region_start + k * parent_per_target;
    for (uint32_t sub = 0; sub < parent_per_target; ++sub) {
      const auto& src = parent_table[parent_begin + sub];
      combined_state |= src.state;
      if (!alloc_protect && src.allocation_protect) {
        alloc_protect = src.allocation_protect;
      }
      current_protect |= src.current_protect;
    }
    auto& dst = target_heap->page_table_[target_start + k];
    dst.base_address = target_start;
    dst.region_page_count = target_count;
    dst.allocation_protect = alloc_protect;
    dst.current_protect = current_protect;
    dst.state = combined_state;
    if (combined_state & kMemoryAllocationReserve) {
      --target_heap->unreserved_page_count_;
    }
  }
  return true;
}

bool Memory::CaptureSaveStateAllocationInventory(
    save_state::MemoryAllocationInventory* inventory) {
  if (!inventory) {
    return false;
  }
  auto global_lock = global_critical_region_.Acquire();
  save_state::MemoryAllocationInventory captured;
  const auto append_heap =
      [&captured](const BaseHeap& heap,
                  save_state::MemoryAddressSpace address_space,
                  const PhysicalHeap* physical_alias) {
        for (uint32_t index = 0; index < heap.page_table_.size(); ++index) {
          const PageEntry page = heap.page_table_[index];
          if (!page.state) {
            continue;
          }
          const uint32_t address = heap.heap_base_ + index * heap.page_size_;
          captured.pages.push_back({
              address_space,
              address,
              heap.page_size_,
              page.state,
              heap.heap_base_ + (page.base_address << heap.page_size_shift_),
              page.region_page_count,
              page.allocation_protect,
              page.current_protect,
              physical_alias
                  ? physical_alias->GetPhysicalAddress(address)
                  : save_state::kNoPhysicalBacking,
          });
        }
      };
  append_heap(heaps_.v00000000, save_state::MemoryAddressSpace::kVirtual,
              nullptr);
  append_heap(heaps_.v40000000, save_state::MemoryAddressSpace::kVirtual,
              nullptr);
  append_heap(heaps_.v80000000, save_state::MemoryAddressSpace::kVirtual,
              nullptr);
  append_heap(heaps_.v90000000, save_state::MemoryAddressSpace::kVirtual,
              nullptr);
  append_heap(heaps_.vA0000000, save_state::MemoryAddressSpace::kVirtual,
              &heaps_.vA0000000);
  append_heap(heaps_.vC0000000, save_state::MemoryAddressSpace::kVirtual,
              &heaps_.vC0000000);
  append_heap(heaps_.vE0000000, save_state::MemoryAddressSpace::kVirtual,
              &heaps_.vE0000000);
  append_heap(heaps_.physical, save_state::MemoryAddressSpace::kPhysical,
              nullptr);
  std::sort(captured.pages.begin(), captured.pages.end(),
            [](const save_state::MemoryInventoryPage& left,
               const save_state::MemoryInventoryPage& right) {
              if (left.address_space != right.address_space) {
                return uint32_t(left.address_space) <
                       uint32_t(right.address_space);
              }
              return left.address < right.address;
            });
  *inventory = std::move(captured);
  return true;
}

save_state::StateProviderResult
Memory::PrepareSaveStateStablePageTransaction(
    const save_state::MemorySnapshot& target,
    const save_state::MemoryCaptureLimits& limits,
    std::unique_ptr<save_state::StablePageMemoryTransaction>* output,
    std::string* error_message) {
  if (!output || *output) {
    if (error_message) {
      *error_message = "Stable-page transaction output is invalid.";
    }
    return save_state::StateProviderResult::kInvalidState;
  }
  const save_state::SnapshotCodecValidation validation =
      save_state::ValidateMemorySnapshot(target);
  if (!validation.ok()) {
    if (error_message) {
      *error_message = validation.message;
    }
    return save_state::StateProviderResult::kInvalidState;
  }

  auto global_lock = global_critical_region_.Acquire();
  save_state::MemoryAllocationInventory current;
  if (!CaptureSaveStateAllocationInventory(&current)) {
    if (error_message) {
      *error_message = "Current memory topology could not be captured.";
    }
    return save_state::StateProviderResult::kFailed;
  }
  if (current.pages.size() != target.pages.size()) {
    if (error_message) {
      *error_message =
          "Stable-page restore does not support topology changes.";
    }
    return save_state::StateProviderResult::kUnsupported;
  }

  const auto metadata_equal =
      [](const save_state::MemoryInventoryPage& live,
         const save_state::MemoryPageSnapshot& saved) {
        return live.address_space == saved.address_space &&
               live.address == saved.address &&
               live.page_size == saved.page_size &&
               live.state == saved.state &&
               live.allocation_base == saved.allocation_base &&
               live.allocation_page_count == saved.allocation_page_count &&
               live.allocation_protect == saved.allocation_protect &&
               live.current_protect == saved.current_protect &&
               live.backing_physical_address ==
                   saved.backing_physical_address;
      };

  std::vector<save_state::StablePageCopyBinding> bindings;
  bindings.reserve(target.pages.size());
  for (size_t index = 0; index < target.pages.size(); ++index) {
    const save_state::MemoryPageSnapshot& page = target.pages[index];
    if (!metadata_equal(current.pages[index], page)) {
      if (error_message) {
        *error_message =
            "Stable-page restore does not support topology or protection "
            "changes.";
      }
      return save_state::StateProviderResult::kUnsupported;
    }
    if (page.data.empty()) {
      continue;
    }
    if ((page.state & save_state::kMemorySnapshotCommit) == 0 ||
        !IsWritableProtect(page.current_protect)) {
      if (error_message) {
        *error_message =
            "Stable-page restore requires committed writable backing pages.";
      }
      return save_state::StateProviderResult::kUnsupported;
    }

    uint8_t* live_data = nullptr;
    if (page.address_space == save_state::MemoryAddressSpace::kPhysical) {
      live_data = TranslatePhysical(page.address);
    } else if (page.backing_physical_address ==
               save_state::kNoPhysicalBacking) {
      live_data = TranslateVirtual(page.address);
    } else {
      // Physical aliases never carry data in the canonical snapshot and must
      // not be copied independently.
      return save_state::StateProviderResult::kInvalidState;
    }
    const uint64_t backing_identity =
        (uint64_t(page.address_space) + 1) << 32 | page.address;
    bindings.push_back(
        {backing_identity, live_data, page.data.data(), page.page_size});
  }

  if (bindings.empty()) {
    if (error_message) {
      *error_message = "Stable-page restore contains no writable page data.";
    }
    return save_state::StateProviderResult::kUnsupported;
  }
  class StablePageGlobalLock final
      : public save_state::StablePageTransactionLock {
   public:
    explicit StablePageGlobalLock(global_unique_lock_type lock)
        : lock_(std::move(lock)) {}

   private:
    global_unique_lock_type lock_;
  };
  auto transaction_lock =
      std::make_unique<StablePageGlobalLock>(std::move(global_lock));
  return save_state::StablePageMemoryTransaction::Prepare(
      bindings, limits, std::move(transaction_lock), output, error_message);
}


BaseHeap::BaseHeap()
    : membase_(nullptr), heap_base_(0), heap_size_(0), page_size_(0) {}

BaseHeap::~BaseHeap() = default;

void BaseHeap::Initialize(Memory* memory, uint8_t* membase, HeapType heap_type,
                          uint32_t heap_base, uint32_t heap_size,
                          uint32_t page_size, uint32_t host_address_offset) {
  memory_ = memory;
  membase_ = membase;
  heap_type_ = heap_type;
  heap_base_ = heap_base;
  heap_size_ = heap_size;
  page_size_ = page_size;
  xenia_assert(xe::is_pow2(page_size_));
  page_size_shift_ = xe::log2_floor(page_size_);
  host_address_offset_ = host_address_offset;
  page_table_.resize(heap_size / page_size);
  unreserved_page_count_ = uint32_t(page_table_.size());
}

void BaseHeap::Dispose() {
  // Walk table and release all regions.
  for (uint32_t page_number = 0; page_number < page_table_.size();
       ++page_number) {
    auto& page_entry = page_table_[page_number];
    if (page_entry.state) {
      xe::memory::DeallocFixed(TranslateRelative(page_number * page_size_),
                               page_entry.region_page_count * page_size_,
                               xe::memory::DeallocationType::kRelease);
      page_number += page_entry.region_page_count;
    }
  }
}

void BaseHeap::DumpMap() {
  auto global_lock = global_critical_region_.Acquire();
  XELOGE("------------------------------------------------------------------");
  XELOGE("Heap: {:08X}-{:08X}", heap_base_, heap_base_ + (heap_size_ - 1));
  XELOGE("------------------------------------------------------------------");
  XELOGE("            Heap Base: {:08X}", heap_base_);
  XELOGE("            Heap Size: {0} ({0:08X})", heap_size_);
  XELOGE("            Page Size: {0} ({0:08X})", page_size_);
  XELOGE("           Page Count: {}", page_table_.size());
  XELOGE("  Host Address Offset: {0} ({0:08X})", host_address_offset_);
  bool is_empty_span = false;
  uint32_t empty_span_start = 0;
  for (uint32_t i = 0; i < uint32_t(page_table_.size()); ++i) {
    auto& page = page_table_[i];
    if (!page.state) {
      if (!is_empty_span) {
        is_empty_span = true;
        empty_span_start = i;
      }
      continue;
    }
    if (is_empty_span) {
      XELOGE("  {:08X}-{:08X} {:6d}p {:10d}b unreserved",
             heap_base_ + empty_span_start * page_size_,
             heap_base_ + i * page_size_, i - empty_span_start,
             (i - empty_span_start) * page_size_);
      is_empty_span = false;
    }
    const char* state_name = "   ";
    if (page.state & kMemoryAllocationCommit) {
      state_name = "COM";
    } else if (page.state & kMemoryAllocationReserve) {
      state_name = "RES";
    }
    char access_r = (page.current_protect & kMemoryProtectRead) ? 'R' : ' ';
    char access_w = IsWritableProtect(page.current_protect) ? 'W' : ' ';
    XELOGE("  {:08X}-{:08X} {:6d}p {:10d}b {} {}{}",
           heap_base_ + i * page_size_,
           heap_base_ + (i + page.region_page_count) * page_size_,
           page.region_page_count, page.region_page_count * page_size_,
           state_name, access_r, access_w);
    i += page.region_page_count - 1;
  }
  if (is_empty_span) {
    XELOGE("  {:08X}-{:08X} - {} unreserved pages)",
           heap_base_ + empty_span_start * page_size_,
           heap_base_ + (heap_size_ - 1),
           page_table_.size() - empty_span_start);
  }
}

bool BaseHeap::SetHostAccess(uint32_t first, uint32_t count,
                             memory::PageAccess access, bool commit) {
  using Access = memory::PageAccess;
  const size_t host_size = memory::page_size();
  const size_t mask = host_size - 1;
  const size_t begin = host_address_offset_ + size_t(first) * page_size_;
  const size_t end = begin + size_t(count) * page_size_;
  uint8_t* const base = membase_ + heap_base_;
  if (!((begin | end) & mask)) {
    if (commit) {
      return memory::AllocFixed(base + begin, end - begin,
                                memory::AllocationType::kCommit,
                                access) != nullptr;
    }
    return memory::Protect(base + begin, end - begin, access);
  }

  // On Android and Apple the heap views are already mapped. A 4 KiB guest
  // allocation may start in the middle of a 16 KiB host page (also account
  // for the biased 0xE0000000 view). Only the two edges can have neighbours.
  // Keep their access while retaining exact permissions in the page table.
  auto set_edge = [&](size_t offset) {
    Access combined = access;
    size_t guest = offset > host_address_offset_
                       ? (offset - host_address_offset_) >> page_size_shift_
                       : 0;
    const size_t limit = std::min(
        page_table_.size(),
        (offset + host_size - host_address_offset_) >> page_size_shift_);
    for (; guest < limit && combined != Access::kReadWrite; ++guest) {
      if (guest >= first && guest < first + count) {
        continue;
      }
      const auto& page = page_table_[guest];
      if (!(page.state & kMemoryAllocationCommit)) {
        continue;
      }
      Access neighbour = ToPageAccess(page.current_protect);
      if (neighbour == Access::kReadWrite || combined == Access::kNoAccess) {
        combined = neighbour;
      }
    }
    // An allocation beside a watched page must not silently disarm GPU
    // invalidation or expose a pending readback before it is provided.
    combined = RestrictSharedPageAccess(uint32_t(offset / host_size), combined);
    return memory::Protect(base + offset, host_size, combined);
  };

  const size_t interior_begin = (begin + mask) & ~mask;
  const size_t interior_end = end & ~mask;
  if ((begin & mask) && !set_edge(begin & ~mask)) {
    return false;
  }
  if (interior_begin < interior_end &&
      !memory::Protect(base + interior_begin, interior_end - interior_begin,
                       access)) {
    return false;
  }
  return !(end & mask) || interior_end < interior_begin ||
         set_edge(interior_end);
}

bool BaseHeap::Save(ByteStream* stream) {
  XELOGD("Heap {:08X}-{:08X}", heap_base_, heap_base_ + (heap_size_ - 1));
  const auto started_at = std::chrono::steady_clock::now();
  size_t committed_page_count = 0;
  size_t temporarily_readable_page_count = 0;
  const size_t host_size = memory::page_size();
  const size_t protect_size = std::max(host_size, size_t(page_size_));

  for (size_t i = 0; i < page_table_.size(); i++) {
    auto& page = page_table_[i];
    stream->Write(page.qword);
    if (!page.state) {
      // Unallocated.
      continue;
    }

    // TODO(DrChat): write compressed with snappy.
    if (page.state & kMemoryAllocationCommit) {
      ++committed_page_count;
      void* addr = TranslateRelative(i * page_size_);

      // Most committed guest pages are already host-readable. Avoid two
      // mprotect calls per page in that overwhelmingly common case — on
      // Android, hundreds of thousands of those calls dominated live capture
      // time. Temporarily expose only genuinely no-access pages, and request
      // read-only access because serialization never writes guest memory.
      memory::PageAccess old_access = memory::PageAccess::kNoAccess;
      const bool temporarily_make_readable =
          (page.current_protect & kMemoryProtectRead) == 0;
      void* host_page = reinterpret_cast<void*>(
          reinterpret_cast<uintptr_t>(addr) & ~(host_size - 1));
      if (temporarily_make_readable) {
        ++temporarily_readable_page_count;
        if (!memory::Protect(host_page, protect_size,
                             memory::PageAccess::kReadOnly, &old_access)) {
          return false;
        }
      }

      stream->Write(addr, page_size_);

      if (temporarily_make_readable &&
          !memory::Protect(host_page, protect_size, old_access)) {
        return false;
      }
    }
  }

  const auto duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - started_at)
                               .count();
  XELOGI(
      "Diagnostic save state: heap {:08X}-{:08X} serialized pages={} "
      "temporary_access_changes={} duration_ms={}",
      heap_base_, heap_base_ + (heap_size_ - 1), committed_page_count,
      temporarily_readable_page_count, duration_ms);
  return true;
}

bool BaseHeap::Restore(ByteStream* stream) {
  XELOGD("Heap {:08X}-{:08X}", heap_base_, heap_base_ + (heap_size_ - 1));

  // Saved entries are interleaved with their contents. A neighbour we have
  // not read yet must never contribute permissions from the previous game.
  Reset();
  for (size_t i = 0; i < page_table_.size(); i++) {
    auto& page = page_table_[i];
    page.qword = stream->Read<uint64_t>();
    if (!page.state) {
      // Unallocated.
      continue;
    }

    if (page.state & kMemoryAllocationReserve) {
      --unreserved_page_count_;
    }
    if (page.state & kMemoryAllocationCommit) {
      if (!SetHostAccess(uint32_t(i), 1, memory::PageAccess::kReadWrite,
                         true)) {
        return false;
      }
#if XE_PLATFORM_WIN32
      // Recommitting an existing Windows mapping may retain its protection.
      if (!SetHostAccess(uint32_t(i), 1, memory::PageAccess::kReadWrite)) {
        return false;
      }
#endif
      stream->Read(TranslateRelative(i * page_size_), page_size_);
      if (!SetHostAccess(uint32_t(i), 1, ToPageAccess(page.current_protect))) {
        return false;
      }
    }
  }

  return true;
}

void BaseHeap::Reset() {
  // TODO(DrChat): protect pages.
  std::memset(page_table_.data(), 0, sizeof(PageEntry) * page_table_.size());
  unreserved_page_count_ = uint32_t(page_table_.size());
  // TODO(Triang3l): Remove access callbacks from pages if this is a physical
  // memory heap.
}

bool BaseHeap::Alloc(uint32_t size, uint32_t alignment,
                     uint32_t allocation_type, uint32_t protect, bool top_down,
                     uint32_t* out_address) {
  *out_address = 0;
  size = xe::round_up(size, page_size_);
  alignment = xe::round_up(alignment, page_size_);

  // TODO(Gliniak): Find better way to deal with this!
  // Because 0x3XXXXXX and 0x7XXXXXX is used strictly as place for thread stacks
  // 0x3 is probably for system threads and 0x7 for title threads
  uint32_t heap_virtual_guest_offset = 0;
  if (heap_type_ == HeapType::kGuestVirtual) {
    heap_virtual_guest_offset = 0x10000000;

    // Adjust for 64k pages region, to prevent having a bit too little memory
    if (page_size_ == 0x10000) {
      heap_virtual_guest_offset = 0x0F000000;
    }
  }

  uint32_t low_address = heap_base_;
  uint32_t high_address =
      heap_base_ + (heap_size_ - 1) - heap_virtual_guest_offset;
  return AllocRange(low_address, high_address, size, alignment, allocation_type,
                    protect, top_down, out_address);
}

bool BaseHeap::AllocFixed(uint32_t base_address, uint32_t size,
                          uint32_t alignment, uint32_t allocation_type,
                          uint32_t protect) {
  alignment = xe::round_up(alignment, page_size_);
  size = xe::align(size, alignment);
  if (heap_type_ == HeapType::kGuestPhysical && heap_base_ == 0x0 &&
      base_address < 0x01100000) {
    XELOGI(
        "BaseHeap::AllocFixed low physical: base=0x{:08X} size=0x{:08X} "
        "alignment=0x{:08X} allocation_type=0x{:08X} protect=0x{:08X} "
        "page_size=0x{:08X}",
        base_address, size, alignment, allocation_type, protect, page_size_);
  }
#if XE_PLATFORM_ANDROID
  if (base_address % alignment != 0) {
    __android_log_print(
        ANDROID_LOG_ERROR, "xenia",
        "BaseHeap::AllocFixed unaligned: heap_type=%u heap_base=0x%08X "
        "heap_size=0x%08X page_size=0x%08X base=0x%08X size=0x%08X "
        "alignment=0x%08X allocation_type=0x%08X protect=0x%08X",
        static_cast<uint32_t>(heap_type_), heap_base_, heap_size_, page_size_,
        base_address, size, alignment, allocation_type, protect);
  }
#endif
  assert_true(base_address % alignment == 0);
  uint32_t page_count = get_page_count(size, page_size_);
  uint32_t start_page_number = (base_address - heap_base_) / page_size_;
  uint32_t end_page_number = start_page_number + page_count - 1;
  if (!page_count || start_page_number >= page_table_.size() ||
      page_count > page_table_.size() - start_page_number) {
    XELOGE("BaseHeap::AllocFixed passed out of range address range");
    return false;
  }

  auto global_lock = global_critical_region_.Acquire();

  // - If we are reserving the entire range requested must not be already
  //   reserved.
  // - If we are committing it's ok for pages within the range to already be
  //   committed.
  for (uint32_t page_number = start_page_number; page_number <= end_page_number;
       ++page_number) {
    uint32_t state = page_table_[page_number].state;
    if ((allocation_type == kMemoryAllocationReserve) && state) {
      // Already reserved.
      XELOGE(
          "BaseHeap::AllocFixed attempting to reserve an already reserved "
          "range");
      return false;
    }
    if ((allocation_type == kMemoryAllocationCommit) &&
        !(state & kMemoryAllocationReserve)) {
      // Attempting a commit-only op on an unreserved page.
      // This may be OK.
      XELOGW("BaseHeap::AllocFixed attempting commit on unreserved page");
      allocation_type |= kMemoryAllocationReserve;
      break;
    }
  }

  // Views are already reserved. Apply host permissions before publishing the
  // guest mapping so an allocation failure leaves the page table untouched.
  if (allocation_type & kMemoryAllocationCommit) {
    if (!ShouldSkipHostCommit(*this) &&
        !SetHostAccess(start_page_number, page_count, ToPageAccess(protect),
                       true)) {
      XELOGE("BaseHeap failed to commit guest pages");
      return false;
    }
    if (cvars::scribble_heap && IsWritableProtect(protect)) {
      RandomizeMemory(TranslateRelative(start_page_number * page_size_),
                      page_count * page_size_);
    }
  }

  // Set page state.
  for (uint32_t page_number = start_page_number; page_number <= end_page_number;
       ++page_number) {
    auto& page_entry = page_table_[page_number];
    if (allocation_type & kMemoryAllocationReserve) {
      // Region is based on reservation.
      page_entry.base_address = start_page_number;
      page_entry.region_page_count = page_count;
    }
    page_entry.allocation_protect = protect;
    page_entry.current_protect = protect;
    if (!(page_entry.state & kMemoryAllocationReserve)) {
      unreserved_page_count_--;
    }
    page_entry.state = kMemoryAllocationReserve | allocation_type;
  }

  return true;
}
template <typename T>
static inline T QuickMod(T value, uint32_t modv) {
  if (xe::is_pow2(modv)) {
    return value & (modv - 1);
  } else {
    return value % modv;
  }
}

bool BaseHeap::AllocRange(uint32_t low_address, uint32_t high_address,
                          uint32_t size, uint32_t alignment,
                          uint32_t allocation_type, uint32_t protect,
                          bool top_down, uint32_t* out_address) {
  *out_address = 0;

  alignment = xe::round_up(alignment, page_size_);
  uint32_t page_count = get_page_count(size, page_size_);
  low_address = std::max(heap_base_, xe::align(low_address, alignment));
  high_address = std::min(heap_base_ + (heap_size_ - 1), high_address);

  uint32_t low_page_number = (low_address - heap_base_) >> page_size_shift_;
  uint32_t high_page_number = (high_address - heap_base_) >> page_size_shift_;
  low_page_number = std::min(uint32_t(page_table_.size()) - 1, low_page_number);
  high_page_number =
      std::min(uint32_t(page_table_.size()) - 1, high_page_number);

  const uint32_t available_page_count =
      high_page_number >= low_page_number
          ? (high_page_number - low_page_number + 1)
          : 0;
  if (page_count > available_page_count) {
    XELOGE("BaseHeap::Alloc page count too big for requested range");
    return false;
  }

  auto global_lock = global_critical_region_.Acquire();

  // Find a free page range.
  // The base page must match the requested alignment, so we first scan for
  // a free aligned page and only then check for continuous free pages.
  // TODO(benvanik): optimized searching (free list buckets, bitmap, etc).
  uint32_t start_page_number = UINT_MAX;
  uint32_t end_page_number = UINT_MAX;
  // chrispy:todo, page_scan_stride is probably always a power of two...
  uint32_t page_scan_stride = alignment >> page_size_shift_;
  if (top_down) {
    int64_t base_page_number =
        int64_t(high_page_number) + 1 - page_count;
    base_page_number -=
        QuickMod(uint32_t(base_page_number), page_scan_stride);
    for (;
         base_page_number >= low_page_number;
         base_page_number -= page_scan_stride) {
      if (page_table_[base_page_number].state != 0) {
        // Base page not free, skip to next usable page.
        continue;
      }
      // Check requested range to ensure free.
      start_page_number = uint32_t(base_page_number);
      end_page_number = uint32_t(base_page_number) + page_count - 1;
      assert_true(end_page_number < page_table_.size());
      bool any_taken = false;
      for (uint32_t page_number = uint32_t(base_page_number);
           !any_taken && page_number <= end_page_number; ++page_number) {
        bool is_free = page_table_[page_number].state == 0;
        if (!is_free) {
          // At least one page in the range is used, skip to next.
          // We know we'll be starting at least before this page.
          any_taken = true;
          if (page_count > page_number) {
            // Not enough space left to fit entire page range. Breaks outer
            // loop.
            base_page_number = -1;
          } else {
            base_page_number = page_number - page_count;
            base_page_number -= QuickMod(base_page_number, page_scan_stride);
            base_page_number += page_scan_stride;  // cancel out loop logic
          }
          break;
        }
      }
      if (!any_taken) {
        // Found our place.
        break;
      }
      // Retry.
      start_page_number = end_page_number = UINT_MAX;
    }
  } else {
    for (uint32_t base_page_number = low_page_number;
         base_page_number <= high_page_number &&
         page_count <= high_page_number - base_page_number + 1;
         base_page_number += page_scan_stride) {
      if (page_table_[base_page_number].state != 0) {
        // Base page not free, skip to next usable page.
        continue;
      }
      // Check requested range to ensure free.
      start_page_number = base_page_number;
      end_page_number = base_page_number + page_count - 1;
      bool any_taken = false;
      for (uint32_t page_number = base_page_number;
           !any_taken && page_number <= end_page_number; ++page_number) {
        bool is_free = page_table_[page_number].state == 0;
        if (!is_free) {
          // At least one page in the range is used, skip to next.
          // We know we'll be starting at least after this page.
          any_taken = true;
          base_page_number = xe::round_up(page_number + 1, page_scan_stride);
          base_page_number -= page_scan_stride;  // cancel out loop logic
          break;
        }
      }
      if (!any_taken) {
        // Found our place.
        break;
      }
      // Retry.
      start_page_number = end_page_number = UINT_MAX;
    }
  }
  if (start_page_number == UINT_MAX || end_page_number == UINT_MAX) {
    // Out of memory.
    XELOGE("BaseHeap::Alloc failed to find contiguous range");
    if (size >= 0x10000000) {
      XELOGE(
          "BaseHeap::Alloc range detail: heap={} base=0x{:08X} size=0x{:08X} "
          "request=0x{:08X} alignment=0x{:08X} low=0x{:08X} high=0x{:08X} "
          "low_page=0x{:X} high_page=0x{:X} page_count=0x{:X} "
          "stride=0x{:X} top_down={}",
          static_cast<int>(heap_type_), heap_base_, heap_size_, size,
          alignment, low_address, high_address, low_page_number,
          high_page_number, page_count, page_scan_stride, top_down);
      uint32_t logged_ranges = 0;
      for (uint32_t page_number = low_page_number;
           page_number <= high_page_number && logged_ranges < 8;) {
        const auto& page_entry = page_table_[page_number];
        if (page_entry.state == 0) {
          ++page_number;
          continue;
        }
        const uint32_t range_start = page_number;
        const uint32_t state = page_entry.state;
        const uint32_t protect = page_entry.current_protect;
        while (page_number <= high_page_number &&
               page_table_[page_number].state == state &&
               page_table_[page_number].current_protect == protect) {
          ++page_number;
        }
        XELOGE(
            "BaseHeap::Alloc occupied range: pages=0x{:X}-0x{:X} "
            "addr=0x{:08X}-0x{:08X} state=0x{:X} protect=0x{:X}",
            range_start, page_number - 1,
            heap_base_ + (range_start << page_size_shift_),
            heap_base_ + ((page_number << page_size_shift_) - 1), state,
            protect);
        ++logged_ranges;
      }
    }
    // assert_always("Heap exhausted!");
    return false;
  }

  // Views are already reserved. Apply host permissions before publishing the
  // guest mapping so an allocation failure leaves the page table untouched.
  if (allocation_type & kMemoryAllocationCommit) {
    if (!ShouldSkipHostCommit(*this) &&
        !SetHostAccess(start_page_number, page_count, ToPageAccess(protect),
                       true)) {
      XELOGE("BaseHeap failed to commit guest pages");
      return false;
    }
    if (cvars::scribble_heap && IsWritableProtect(protect)) {
      RandomizeMemory(TranslateRelative(start_page_number * page_size_),
                      page_count * page_size_);
    }
  }

  // Set page state.
  for (uint32_t page_number = start_page_number; page_number <= end_page_number;
       ++page_number) {
    auto& page_entry = page_table_[page_number];
    page_entry.base_address = start_page_number;
    page_entry.region_page_count = page_count;
    page_entry.allocation_protect = protect;
    page_entry.current_protect = protect;
    page_entry.state = kMemoryAllocationReserve | allocation_type;
    unreserved_page_count_--;
  }

  *out_address = heap_base_ + (start_page_number << page_size_shift_);
  if (heap_type_ == HeapType::kGuestPhysical && heap_base_ == 0x0 &&
      *out_address < 0x01100000) {
    XELOGI(
        "BaseHeap::AllocRange low physical: address=0x{:08X} size=0x{:08X} "
        "alignment=0x{:08X} allocation_type=0x{:08X} protect=0x{:08X} "
        "low=0x{:08X} high=0x{:08X} page_size=0x{:08X}",
        *out_address, size, alignment, allocation_type, protect, low_address,
        high_address, page_size_);
  }
  return true;
}

bool BaseHeap::AllocSystemHeap(uint32_t size, uint32_t alignment,
                               uint32_t allocation_type, uint32_t protect,
                               bool top_down, uint32_t* out_address) {
  *out_address = 0;
  size = xe::round_up(size, page_size_);
  alignment = xe::round_up(alignment, page_size_);

  uint32_t low_address = heap_base_;
  if (heap_type_ == xe::HeapType::kGuestVirtual) {
    // Both virtual heaps are same size, so we can assume that we substract
    // constant value.
    low_address = heap_base_ + heap_size_ - 0x10000000;
  }
  uint32_t high_address = heap_base_ + (heap_size_ - 1);
  return AllocRange(low_address, high_address, size, alignment, allocation_type,
                    protect, top_down, out_address);
}

bool BaseHeap::Decommit(uint32_t address, uint32_t size) {
  uint32_t page_count = get_page_count(size, page_size_);
  uint32_t start_page_number = (address - heap_base_) / page_size_;
  uint32_t end_page_number = start_page_number + page_count - 1;
  start_page_number =
      std::min(uint32_t(page_table_.size()) - 1, start_page_number);
  end_page_number = std::min(uint32_t(page_table_.size()) - 1, end_page_number);

  auto global_lock = global_critical_region_.Acquire();

  // Release from host.
  // TODO(benvanik): find a way to actually decommit memory;
  //     mapped memory cannot be decommitted.
  /*BOOL result =
      VirtualFree(TranslateRelative(start_page_number * page_size_),
                  page_count * page_size_, MEM_DECOMMIT);
  if (!result) {
    PLOGW("BaseHeap::Decommit failed due to host VirtualFree failure");
    return false;
  }*/

  // Perform table change.
  for (uint32_t page_number = start_page_number; page_number <= end_page_number;
       ++page_number) {
    auto& page_entry = page_table_[page_number];
    page_entry.state &= ~kMemoryAllocationCommit;
  }

  return true;
}

bool BaseHeap::Release(uint32_t base_address, uint32_t* out_region_size) {
  auto global_lock = global_critical_region_.Acquire();

  // Given address must be a region base address.
  uint32_t base_page_number = (base_address - heap_base_) / page_size_;
  auto base_page_entry = page_table_[base_page_number];
  if (base_page_entry.base_address != base_page_number) {
    XELOGE("BaseHeap::Release failed because address is not a region start");
    return false;
  }

  if (heap_base_ == 0x00000000 && base_page_number == 0 &&
      heap_type_ != HeapType::kGuestPhysical) {
    XELOGE("BaseHeap::Release: Attempt to free 0!");
    return false;
  }

  if (out_region_size) {
    *out_region_size = (base_page_entry.region_page_count * page_size_);
  }

  // Release from host not needed as mapping reserves the range for us.
  // TODO(benvanik): protect with NOACCESS?
  /*BOOL result = VirtualFree(
      TranslateRelative(base_page_number * page_size_), 0, MEM_RELEASE);
  if (!result) {
    PLOGE("BaseHeap::Release failed due to host VirtualFree failure");
    return false;
  }*/
  if (cvars::protect_on_release &&
      !SetHostAccess(base_page_number, base_page_entry.region_page_count,
                     memory::PageAccess::kNoAccess)) {
    XELOGW("BaseHeap::Release failed to protect released pages");
  }

  // Perform table change.
  uint32_t end_page_number =
      base_page_number + base_page_entry.region_page_count - 1;
  for (uint32_t page_number = base_page_number; page_number <= end_page_number;
       ++page_number) {
    auto& page_entry = page_table_[page_number];
    page_entry.qword = 0;
    unreserved_page_count_++;
  }

  return true;
}

bool BaseHeap::Protect(uint32_t address, uint32_t size, uint32_t protect,
                       uint32_t* old_protect) {
  if (!size) {
    XELOGE("BaseHeap::Protect failed due to zero size");
    return false;
  }

  // From the VirtualProtect MSDN page:
  //
  // "The region of affected pages includes all pages containing one or more
  //  bytes in the range from the lpAddress parameter to (lpAddress+dwSize).
  //  This means that a 2-byte range straddling a page boundary causes the
  //  protection attributes of both pages to be changed."
  //
  // "The access protection value can be set only on committed pages. If the
  //  state of any page in the specified region is not committed, the function
  //  fails and returns without modifying the access protection of any pages in
  //  the specified region."

  uint32_t start_page_number = (address - heap_base_) >> page_size_shift_;
  if (start_page_number >= page_table_.size()) {
    XELOGE("BaseHeap::Protect failed due to out-of-bounds base address {:08X}",
           address);
    return false;
  }
  uint32_t end_page_number =
      uint32_t((uint64_t(address) + size - 1 - heap_base_) >> page_size_shift_);
  if (end_page_number >= page_table_.size()) {
    XELOGE(
        "BaseHeap::Protect failed due to out-of-bounds range ({:08X} bytes "
        "from {:08x})",
        size, address);
    return false;
  }

  auto global_lock = global_critical_region_.Acquire();

  // Ensure all pages are in the same reserved region and all are committed.
  uint32_t first_base_address = UINT_MAX;
  for (uint32_t page_number = start_page_number; page_number <= end_page_number;
       ++page_number) {
    auto page_entry = page_table_[page_number];
    if (first_base_address == UINT_MAX) {
      first_base_address = page_entry.base_address;
    } else if (first_base_address != page_entry.base_address) {
      XELOGE("BaseHeap::Protect failed due to request spanning regions");
      return false;
    }
    if (!(page_entry.state & kMemoryAllocationCommit)) {
      XELOGE("BaseHeap::Protect failed due to uncommitted page");
      return false;
    }
  }
  const uint32_t page_count = end_page_number - start_page_number + 1;
  if (!SetHostAccess(start_page_number, page_count, ToPageAccess(protect))) {
    XELOGE("BaseHeap::Protect failed to update host page permissions");
    return false;
  }
  if (old_protect) {
    *old_protect = page_table_[start_page_number].current_protect;
  }

  // Perform table change.
  for (uint32_t page_number = start_page_number; page_number <= end_page_number;
       ++page_number) {
    auto& page_entry = page_table_[page_number];
    page_entry.current_protect = protect;
  }

  return true;
}

bool BaseHeap::QueryRegionInfo(uint32_t base_address,
                               HeapAllocationInfo* out_info) {
  uint32_t start_page_number = (base_address - heap_base_) >> page_size_shift_;
  if (start_page_number > page_table_.size()) {
    XELOGE("BaseHeap::QueryRegionInfo base page out of range");
    return false;
  }

  auto global_lock = global_critical_region_.Acquire();

  auto start_page_entry = page_table_[start_page_number];
  out_info->base_address = base_address;
  out_info->allocation_base = 0;
  out_info->allocation_protect = 0;
  out_info->region_size = 0;
  out_info->state = 0;
  out_info->protect = 0;
  if (start_page_entry.state) {
    // Committed/reserved region.
    out_info->allocation_base =
        heap_base_ + (start_page_entry.base_address << page_size_shift_);
    out_info->allocation_protect = start_page_entry.allocation_protect;
    out_info->allocation_size = start_page_entry.region_page_count
                                << page_size_shift_;
    out_info->state = start_page_entry.state;
    out_info->protect = start_page_entry.current_protect;

    // Scan forward and report the size of the region matching the initial
    // base address's attributes.
    for (uint32_t page_number = start_page_number;
         page_number <
         start_page_entry.base_address + start_page_entry.region_page_count;
         ++page_number) {
      auto page_entry = page_table_[page_number];
      if (page_entry.base_address != start_page_entry.base_address ||
          page_entry.state != start_page_entry.state ||
          page_entry.current_protect != start_page_entry.current_protect) {
        // Different region or different properties within the region; done.
        break;
      }
      out_info->region_size += page_size_;
    }
  } else {
    // Free region.
    for (uint32_t page_number = start_page_number;
         page_number < page_table_.size(); ++page_number) {
      auto page_entry = page_table_[page_number];
      if (page_entry.state) {
        // First non-free page; done with region.
        break;
      }
      out_info->region_size += page_size_;
    }
  }
  return true;
}

bool BaseHeap::QuerySize(uint32_t address, uint32_t* out_size) {
  uint32_t page_number = (address - heap_base_) >> page_size_shift_;
  if (page_number > page_table_.size()) {
    XELOGE("BaseHeap::QuerySize base page out of range");
    *out_size = 0;
    return false;
  }
  auto global_lock = global_critical_region_.Acquire();
  auto page_entry = page_table_[page_number];
  *out_size = (page_entry.region_page_count << page_size_shift_);
  return true;
}

bool BaseHeap::QueryBaseAndSize(uint32_t* in_out_address, uint32_t* out_size) {
  uint32_t page_number = (*in_out_address - heap_base_) >> page_size_shift_;
  if (page_number > page_table_.size()) {
    XELOGE("BaseHeap::QuerySize base page out of range");
    *out_size = 0;
    return false;
  }
  auto global_lock = global_critical_region_.Acquire();
  auto page_entry = page_table_[page_number];
  *in_out_address = (page_entry.base_address << page_size_shift_);
  *out_size = (page_entry.region_page_count << page_size_shift_);
  return true;
}

bool BaseHeap::QueryProtect(uint32_t address, uint32_t* out_protect) {
  uint32_t page_number = (address - heap_base_) >> page_size_shift_;
  if (page_number > page_table_.size()) {
    XELOGE("BaseHeap::QueryProtect base page out of range");
    *out_protect = 0;
    return false;
  }
  auto global_lock = global_critical_region_.Acquire();
  auto page_entry = page_table_[page_number];
  *out_protect = page_entry.current_protect;
  return true;
}

xe::memory::PageAccess BaseHeap::QueryRangeAccess(uint32_t low_address,
                                                  uint32_t high_address) {
  if (low_address > high_address || low_address < heap_base_ ||
      (high_address - heap_base_) >= heap_size_) {
    return xe::memory::PageAccess::kNoAccess;
  }
  uint32_t low_page_number = (low_address - heap_base_) >> page_size_shift_;
  uint32_t high_page_number = (high_address - heap_base_) >> page_size_shift_;
  bool all_readable = true;
  bool all_writable = true;
  {
    auto global_lock = global_critical_region_.Acquire();
    for (uint32_t i = low_page_number; i <= high_page_number; ++i) {
      uint32_t page_protect = page_table_[i].current_protect;
      if (!(page_protect & kMemoryProtectRead)) {
        all_readable = false;
      }
      // Check if page is writable in any form (Write or WriteCombine)
      if (!(page_protect & kMemoryProtectWrite) &&
          !(page_protect & kMemoryProtectWriteCombine)) {
        all_writable = false;
      }
    }
  }
  if (all_readable && all_writable) {
    return xe::memory::PageAccess::kReadWrite;
  } else if (all_readable) {
    return xe::memory::PageAccess::kReadOnly;
  } else {
    return xe::memory::PageAccess::kNoAccess;
  }
}

VirtualHeap::VirtualHeap() = default;

VirtualHeap::~VirtualHeap() = default;

void VirtualHeap::Initialize(Memory* memory, uint8_t* membase,
                             HeapType heap_type, uint32_t heap_base,
                             uint32_t heap_size, uint32_t page_size) {
  BaseHeap::Initialize(memory, membase, heap_type, heap_base, heap_size,
                       page_size);
}

PhysicalHeap::PhysicalHeap() : parent_heap_(nullptr) {}

PhysicalHeap::~PhysicalHeap() = default;

void PhysicalHeap::Initialize(Memory* memory, uint8_t* membase,
                              HeapType heap_type, uint32_t heap_base,
                              uint32_t heap_size, uint32_t page_size,
                              VirtualHeap* parent_heap) {
  uint32_t host_address_offset;
  if (heap_base >= 0xE0000000 &&
      xe::memory::allocation_granularity() > 0x1000) {
    host_address_offset = 0x1000;
  } else {
    host_address_offset = 0;
  }

  BaseHeap::Initialize(memory, membase, heap_type, heap_base, heap_size,
                       page_size, host_address_offset);
  parent_heap_ = parent_heap;
  system_page_size_ = uint32_t(xe::memory::page_size());
  xenia_assert(xe::is_pow2(system_page_size_));
  system_page_shift_ = xe::log2_floor(system_page_size_);

  system_page_count_ =
      (size_t(heap_size_) + host_address_offset + (system_page_size_ - 1)) /
      system_page_size_;
  system_page_flags_.resize((system_page_count_ + 63) / 64);
}

bool PhysicalHeap::Alloc(uint32_t size, uint32_t alignment,
                         uint32_t allocation_type, uint32_t protect,
                         bool top_down, uint32_t* out_address) {
  *out_address = 0;

  // Adjust alignment size our page size differs from the parent.
  size = xe::round_up(size, page_size_);
  alignment = xe::round_up(alignment, page_size_);

  auto global_lock = global_critical_region_.Acquire();

  // Allocate from parent heap (gets our physical address in 0-512mb).
  uint32_t parent_heap_start = GetPhysicalAddress(heap_base_);
  uint32_t parent_heap_end = GetPhysicalAddress(heap_base_ + (heap_size_ - 1));
  uint32_t parent_range_low = parent_heap_start;
  bool try_high_4k_physical = false;
#if XE_PLATFORM_ANDROID
  // Halo: Reach needs almost the full 64 KB physical heap range for mainmenu.
  // Keep small default 4 KB physical allocations out of that low contiguous
  // window so they don't fragment the later large-map allocation.
  if (!cvars::halo_android_disable_high_4k_physical_routing &&
      heap_base_ >= 0xE0000000 && page_size_ == 0x1000 &&
      size <= 0x10000 && alignment <= 0x10000 &&
      parent_heap_start <= 0x00010000 &&
      parent_heap_end >= 0x1FD00FFF) {
    XELOGI(
        "Android: routing small 4K physical alloc high: size=0x{:08X} "
        "alignment=0x{:08X} parent_low=0x{:08X}->0x1FC00000 "
        "parent_high=0x{:08X}",
        size, alignment, parent_heap_start, parent_heap_end);
    parent_range_low = 0x1FC00000;
    try_high_4k_physical = true;
  }
#endif
  uint32_t parent_address;
  if (!parent_heap_->AllocRange(parent_range_low, parent_heap_end, size,
                                alignment, allocation_type, protect, top_down,
                                &parent_address)) {
#if XE_PLATFORM_ANDROID
    if (try_high_4k_physical) {
      XELOGW(
          "Android: high 4K physical alloc route failed, retrying full range: "
          "size=0x{:08X} alignment=0x{:08X}",
          size, alignment);
      if (parent_heap_->AllocRange(parent_heap_start, parent_heap_end, size,
                                   alignment, allocation_type, protect,
                                   top_down, &parent_address)) {
        goto physical_alloc_parent_succeeded;
      }
    }
#endif
    XELOGE(
        "PhysicalHeap::Alloc unable to alloc physical memory in parent heap");
    return false;
  }

#if XE_PLATFORM_ANDROID
physical_alloc_parent_succeeded:
#endif
  // Given the address we've reserved in the parent heap, pin that here.
  // Shouldn't be possible for it to be allocated already.
  uint32_t address = heap_base_ + parent_address - parent_heap_start;
  if (!BaseHeap::AllocFixed(address, size, alignment, allocation_type,
                            protect)) {
    XELOGE(
        "PhysicalHeap::Alloc unable to pin physical memory in physical heap");
    // TODO(benvanik): don't leak parent memory.
    return false;
  }
  *out_address = address;
  return true;
}

bool PhysicalHeap::AllocFixed(uint32_t base_address, uint32_t size,
                              uint32_t alignment, uint32_t allocation_type,
                              uint32_t protect) {
  // Adjust alignment size our page size differs from the parent.
  size = xe::round_up(size, page_size_);
  alignment = xe::round_up(alignment, page_size_);

  auto global_lock = global_critical_region_.Acquire();

  // Allocate from parent heap (gets our physical address in 0-512mb).
  // NOTE: this can potentially overwrite heap contents if there are already
  // committed pages in the requested physical range.
  // TODO(benvanik): flag for ensure-not-committed?
  uint32_t parent_base_address = GetPhysicalAddress(base_address);
  if (!parent_heap_->AllocFixed(parent_base_address, size, alignment,
                                allocation_type, protect)) {
    XELOGE(
        "PhysicalHeap::Alloc unable to alloc physical memory in parent heap");
    return false;
  }

  // Given the address we've reserved in the parent heap, pin that here.
  // Shouldn't be possible for it to be allocated already.
  uint32_t address =
      heap_base_ + parent_base_address - GetPhysicalAddress(heap_base_);
  if (!BaseHeap::AllocFixed(address, size, alignment, allocation_type,
                            protect)) {
    XELOGE(
        "PhysicalHeap::Alloc unable to pin physical memory in physical heap");
    // TODO(benvanik): don't leak parent memory.
    return false;
  }

  return true;
}

bool PhysicalHeap::AllocRange(uint32_t low_address, uint32_t high_address,
                              uint32_t size, uint32_t alignment,
                              uint32_t allocation_type, uint32_t protect,
                              bool top_down, uint32_t* out_address) {
  *out_address = 0;

  // Adjust alignment size our page size differs from the parent.
  size = xe::round_up(size, page_size_);
  alignment = xe::round_up(alignment, page_size_);

  auto global_lock = global_critical_region_.Acquire();

  // Allocate from parent heap (gets our physical address in 0-512mb).
  low_address = std::max(heap_base_, low_address);
  high_address = std::min(heap_base_ + (heap_size_ - 1), high_address);
  uint32_t parent_low_address = GetPhysicalAddress(low_address);
  uint32_t parent_high_address = GetPhysicalAddress(high_address);
  uint32_t original_parent_low_address = parent_low_address;
  bool try_high_4k_physical = false;
#if XE_PLATFORM_ANDROID
  // Halo: Reach requests a near-full 64 KB physical block while loading
  // d:\maps\mainmenu. The 4 KB alias heap can otherwise consume a few pages at
  // 0x01000000 first, which fragments that request. For only small, broad-range
  // Android 4 KB physical allocations, use the high alias-only area instead.
  if (!cvars::halo_android_disable_high_4k_physical_routing &&
      heap_base_ >= 0xE0000000 && page_size_ == 0x1000 &&
      size <= 0x10000 && alignment <= 0x10000 &&
      parent_low_address <= 0x00010000 &&
      parent_high_address >= 0x1FD00FFF) {
    XELOGI(
        "Android: routing small 4K physical range high: size=0x{:08X} "
        "alignment=0x{:08X} parent_low=0x{:08X}->0x1FC00000 "
        "parent_high=0x{:08X}",
        size, alignment, parent_low_address, parent_high_address);
    parent_low_address = 0x1FC00000;
    try_high_4k_physical = true;
  }
#endif
  uint32_t parent_address;
  if (!parent_heap_->AllocRange(parent_low_address, parent_high_address, size,
                                alignment, allocation_type, protect, top_down,
                                &parent_address)) {
#if XE_PLATFORM_ANDROID
    if (try_high_4k_physical) {
      XELOGW(
          "Android: high 4K physical range route failed, retrying full range: "
          "size=0x{:08X} alignment=0x{:08X}",
          size, alignment);
      if (parent_heap_->AllocRange(original_parent_low_address,
                                   parent_high_address, size, alignment,
                                   allocation_type, protect, top_down,
                                   &parent_address)) {
        goto physical_alloc_range_parent_succeeded;
      }
    }
#endif
    XELOGE(
        "PhysicalHeap::Alloc unable to alloc physical memory in parent heap");
    return false;
  }

#if XE_PLATFORM_ANDROID
physical_alloc_range_parent_succeeded:
#endif
  // Given the address we've reserved in the parent heap, pin that here.
  // Shouldn't be possible for it to be allocated already.
  uint32_t address =
      heap_base_ + parent_address - GetPhysicalAddress(heap_base_);
  if (size >= 0x10000000) {
    XELOGI(
        "PhysicalHeap::AllocRange pin: heap_base=0x{:08X} parent=0x{:08X} "
        "address=0x{:08X} size=0x{:08X} alignment=0x{:08X} "
        "allocation_type=0x{:08X} protect=0x{:08X}",
        heap_base_, parent_address, address, size, alignment, allocation_type,
        protect);
  }
  if (!BaseHeap::AllocFixed(address, size, alignment, allocation_type,
                            protect)) {
    XELOGE(
        "PhysicalHeap::Alloc unable to pin physical memory in physical heap");
    // TODO(benvanik): don't leak parent memory.
    return false;
  }
  *out_address = address;
  return true;
}

bool PhysicalHeap::AllocSystemHeap(uint32_t size, uint32_t alignment,
                                   uint32_t allocation_type, uint32_t protect,
                                   bool top_down, uint32_t* out_address) {
  return Alloc(size, alignment, allocation_type, protect, top_down,
               out_address);
}

bool PhysicalHeap::Decommit(uint32_t address, uint32_t size) {
  auto global_lock = global_critical_region_.Acquire();

  uint32_t parent_address = GetPhysicalAddress(address);
  if (!parent_heap_->Decommit(parent_address, size)) {
    XELOGE("PhysicalHeap::Decommit failed due to parent heap failure");
    return false;
  }

  // Not caring about the contents anymore.
  TriggerCallbacks(std::move(global_lock), address, size, true, true);

  return BaseHeap::Decommit(address, size);
}

bool PhysicalHeap::Release(uint32_t base_address, uint32_t* out_region_size) {
  auto global_lock = global_critical_region_.Acquire();

  uint32_t parent_base_address = GetPhysicalAddress(base_address);
  uint32_t base_page_number = (base_address - heap_base_) / page_size_;
  if (base_page_number < page_table_.size() &&
      (!page_table_[base_page_number].state ||
       page_table_[base_page_number].base_address != base_page_number)) {
    memory_->AdoptRestoredPhysicalRegion(this, parent_base_address);
  }
  if (!parent_heap_->Release(parent_base_address, out_region_size)) {
    XELOGE("PhysicalHeap::Release failed due to parent heap failure");
    return false;
  }

  // Must invalidate here because the range being released may be reused in
  // another mapping of physical memory - but callback flags are set in each
  // heap separately (https://github.com/xenia-project/xenia/issues/1559 -
  // dynamic vertices in 4D5307F2 start screen and menu allocated in 0xA0000000
  // at addresses that overlap intro video textures in 0xE0000000, with the
  // state of the allocator as of February 24th, 2020). If memory is invalidated
  // in Alloc instead, Alloc won't be aware of callbacks enabled in other heaps,
  // thus callback handlers will keep considering this range valid forever.
  uint32_t region_size;
  if (QuerySize(base_address, &region_size)) {
    TriggerCallbacks(std::move(global_lock), base_address, region_size, true,
                     true);
  }

  return BaseHeap::Release(base_address, out_region_size);
}

bool PhysicalHeap::Protect(uint32_t address, uint32_t size, uint32_t protect,
                           uint32_t* old_protect) {
  auto global_lock = global_critical_region_.Acquire();

  // Only invalidate if making writable again, for simplicity - not when simply
  // marking some range as immutable, for instance.
  if (IsWritableProtect(protect)) {
    TriggerCallbacks(std::move(global_lock), address, size, true, true, false);
  }

  const uint32_t parent_address = GetPhysicalAddress(address);
  if (!parent_heap_->Protect(parent_address, size, protect, old_protect)) {
    XELOGE("PhysicalHeap::Protect failed due to parent heap failure");
    return false;
  }

  const uint32_t start_page_number = (address - heap_base_) >> page_size_shift_;
  if (start_page_number < page_table_.size() &&
      !page_table_[start_page_number].state) {
    memory_->AdoptRestoredPhysicalRegion(this, parent_address);
  }

  return BaseHeap::Protect(address, size, protect);
}

memory::PageAccess PhysicalHeap::SystemPageAccess(uint32_t system_page) const {
  using Access = memory::PageAccess;
  const uint32_t first = SystemPagenumToGuestPagenum(system_page);
  if (first >= page_table_.size()) {
    return Access::kNoAccess;
  }
  if (system_page_size_ <= page_size_) {
    return ToPageAccess(page_table_[first].current_protect);
  }
  // A texture or index buffer may start in any quarter of a 16 KiB page.
  const uint32_t end = std::min(SystemPagenumToGuestPagenum(system_page + 1),
                                uint32_t(page_table_.size()));
  Access access = Access::kNoAccess;
  for (uint32_t i = first; i < end; ++i) {
    if (!(page_table_[i].state & kMemoryAllocationCommit)) {
      continue;
    }
    Access part = ToPageAccess(page_table_[i].current_protect);
    if (part == Access::kReadWrite) {
      return part;
    }
    if (part == Access::kReadOnly) {
      access = part;
    }
  }
  return access;
}

memory::PageAccess PhysicalHeap::RestrictSharedPageAccess(
    uint32_t system_page, memory::PageAccess access) const {
  const auto& flags = system_page_flags_[system_page >> 6];
  const uint64_t bit = uint64_t(1) << (system_page & 63);
  if (flags.provide_data & bit) {
    return memory::PageAccess::kNoAccess;
  }
  if (access == memory::PageAccess::kReadWrite &&
      (flags.notify_on_invalidation & bit)) {
    return memory::PageAccess::kReadOnly;
  }
  return access;
}

void PhysicalHeap::ArmDataProvider(uint32_t physical_address,
                                   uint32_t length) {
  uint32_t physical_address_offset = GetPhysicalAddress(heap_base_);
  if (physical_address < physical_address_offset) {
    if (physical_address_offset - physical_address >= length) {
      return;
    }
    length -= physical_address_offset - physical_address;
    physical_address = physical_address_offset;
  }
  uint32_t heap_relative_address = physical_address - physical_address_offset;
  if (heap_relative_address >= heap_size_) {
    return;
  }
  length = std::min(length, heap_size_ - heap_relative_address);
  if (!length) {
    return;
  }
  uint32_t system_page_first =
      (heap_relative_address + host_address_offset()) >> system_page_shift_;
  uint32_t system_page_last =
      std::min((heap_relative_address + length - 1 + host_address_offset()) >>
                   system_page_shift_,
               system_page_count_ - 1);
  uint8_t* protect_base = membase_ + heap_base_;
  auto global_lock = global_critical_region_.Acquire();
  uint32_t protect_first = UINT32_MAX;
  uint32_t newly_armed = 0;
  for (uint32_t i = system_page_first; i <= system_page_last + 1; ++i) {
    bool protect_page = false;
    if (i <= system_page_last) {
      uint64_t page_bit = uint64_t(1) << (i & 63);
      SystemPageFlagsBlock& flags = system_page_flags_[i >> 6];
      // A pending protection run must be closed before skipping a block.
      if (flags.provide_data == UINT64_MAX && protect_first == UINT32_MAX) {
        i = std::min(i | 63u, system_page_last);
        continue;
      }
      // Leave inaccessible pages alone (real access violations there), and
      // pages already armed.
      if (!(flags.provide_data & page_bit) &&
          SystemPageAccess(i) != memory::PageAccess::kNoAccess) {
        flags.provide_data |= page_bit;
        protect_page = true;
        ++newly_armed;
      }
    }
    if (protect_page) {
      if (protect_first == UINT32_MAX) {
        protect_first = i;
      }
    } else if (protect_first != UINT32_MAX) {
      xe::memory::Protect(protect_base + (protect_first << system_page_shift_),
                          (i - protect_first) << system_page_shift_,
                          xe::memory::PageAccess::kNoAccess);
      protect_first = UINT32_MAX;
    }
  }
  // These are diagnostic counts. One readback can span thousands of pages.
  const uint32_t skipped =
      system_page_last + 1 - system_page_first - newly_armed;
  if (newly_armed) {
    memory_->deferred_pages_armed.fetch_add(newly_armed,
                                            std::memory_order_relaxed);
  }
  if (skipped) {
    memory_->deferred_pages_skipped.fetch_add(skipped,
                                              std::memory_order_relaxed);
  }
}

void PhysicalHeap::ClearAccessCallbacks() {
  auto global_lock = global_critical_region_.Acquire();
  uint8_t* protect_base = membase_ + heap_base_;
  for (uint32_t block_idx = 0; block_idx < system_page_flags_.size();
       ++block_idx) {
    auto& block = system_page_flags_[block_idx];
    uint64_t dirty = block.notify_on_invalidation | block.provide_data;
    if (!dirty) {
      continue;
    }
    block.notify_on_invalidation = 0;
    block.provide_data = 0;
    const uint32_t base_sys_page = block_idx << 6;
    for (uint32_t bit = 0; bit < 64 && dirty; ++bit) {
      const uint64_t mask = uint64_t(1) << bit;
      if (!(dirty & mask)) {
        continue;
      }
      dirty &= ~mask;
      const uint32_t sys_page = base_sys_page + bit;
      if (sys_page >= system_page_count_) {
        break;
      }
      const auto access = SystemPageAccess(sys_page);
      if (access != memory::PageAccess::kNoAccess) {
        xe::memory::Protect(
            protect_base + (size_t(sys_page) << system_page_shift_),
            system_page_size_, access);
      }
    }
  }
}

void PhysicalHeap::EnableAccessCallbacks(uint32_t physical_address,
                                         uint32_t length,
                                         bool enable_invalidation_notifications,
                                         bool enable_data_providers) {
  // TODO(Triang3l): Implement data providers.
  assert_false(enable_data_providers);
  if (!enable_invalidation_notifications && !enable_data_providers) {
    return;
  }
  uint32_t physical_address_offset = GetPhysicalAddress(heap_base_);
  if (physical_address < physical_address_offset) {
    if (physical_address_offset - physical_address >= length) {
      return;
    }
    length -= physical_address_offset - physical_address;
    physical_address = physical_address_offset;
  }
  uint32_t heap_relative_address = physical_address - physical_address_offset;
  if (heap_relative_address >= heap_size_) {
    return;
  }
  length = std::min(length, heap_size_ - heap_relative_address);
  if (length == 0) {
    return;
  }

  uint32_t system_page_first =
      (heap_relative_address + host_address_offset()) >> system_page_shift_;
  swcache::PrefetchL1(&system_page_flags_[system_page_first >> 6]);
  uint32_t system_page_last =
      (heap_relative_address + length - 1 + host_address_offset()) >>
      system_page_shift_;
  system_page_last = std::min(system_page_last, system_page_count_ - 1);
  assert_true(system_page_first <= system_page_last);

  // Update callback flags for system pages and make their protection stricter
  // if needed.
  xe::memory::PageAccess protect_access =
      enable_data_providers ? xe::memory::PageAccess::kNoAccess
                            : xe::memory::PageAccess::kReadOnly;

  auto global_lock = global_critical_region_.Acquire();
  if (enable_invalidation_notifications) {
    EnableAccessCallbacksInner<true>(system_page_first, system_page_last,
                                     protect_access);
  } else {
    EnableAccessCallbacksInner<false>(system_page_first, system_page_last,
                                      protect_access);
  }
}

template <bool enable_invalidation_notifications>
XE_NOINLINE void PhysicalHeap::EnableAccessCallbacksInner(
    const uint32_t system_page_first, const uint32_t system_page_last,
    xe::memory::PageAccess protect_access) XE_RESTRICT {
  uint8_t* protect_base = membase_ + heap_base_;
  uint32_t protect_system_page_first = UINT32_MAX;

  SystemPageFlagsBlock* XE_RESTRICT sys_page_flags = system_page_flags_.data();
  for (uint32_t i = system_page_first; i <= system_page_last; ++i) {
    // Check if need to enable callbacks for the page and raise its protection.
    //
    // If enabling invalidation notifications:
    // - Page writable and not watched for changes yet - protect and enable
    //   invalidation notifications.
    // - Page seen as writable by the guest, but only needs data providers -
    //   just set the bits to enable invalidation notifications (already has
    //   even stricter protection than needed).
    // - Page not writable as requested by the game - don't do anything (need
    //   real access violations here).
    // If enabling data providers:
    // - Page accessible (either read/write or read-only) and didn't need data
    //   providers initially - protect and enable data providers.
    // - Otherwise - do nothing.
    //
    // It's safe not to await data provider completion here before protecting as
    // this never makes protection lighter, so it can't interfere with page
    // faults that await data providers.
    //
    // Enabling data providers doesn't need to be deferred - providers will be
    // polled for the last time without releasing the lock.
    SystemPageFlagsBlock& page_flags_block = sys_page_flags[i >> 6];

    uint64_t page_flags_bit = uint64_t(1) << (i & 63);
    if constexpr (enable_invalidation_notifications) {
      if (protect_system_page_first == UINT32_MAX &&
          (page_flags_block.notify_on_invalidation & page_flags_bit)) {
        if (page_flags_block.notify_on_invalidation == UINT64_MAX) {
          i = std::min(i | 63u, system_page_last);
        }
        continue;
      }
    }
    const auto current_page_access = SystemPageAccess(i);
    if (current_page_access == xe::memory::PageAccess::kNoAccess &&
        page_size_ > system_page_size_ &&
        protect_system_page_first == UINT32_MAX) {
      // Unused 64 KiB and 16 MiB aliases have one guest permission for
      // many host pages. The biased 4 KiB heap never takes this path.
      i = std::min(
          GuestPagenumToSystemPagenum(SystemPagenumToGuestPagenum(i) + 1) - 1,
          system_page_last);
      continue;
    }
    bool protect_system_page = false;
    // Don't do anything with inaccessible pages - don't protect, don't enable
    // callbacks - because real access violations are needed there. And don't
    // enable invalidation notifications for read-only pages for the same
    // reason.
    if (current_page_access != xe::memory::PageAccess::kNoAccess) {
      // TODO(Triang3l): Enable data providers.
      if constexpr (enable_invalidation_notifications) {
        if ((page_flags_block.provide_data & page_flags_bit) != 0) {
          // Already inaccessible until its data is provided - stricter than
          // needed, so only enable the notifications.
          page_flags_block.notify_on_invalidation |= page_flags_bit;
        } else if (current_page_access != xe::memory::PageAccess::kReadOnly &&
            (page_flags_block.notify_on_invalidation & page_flags_bit) == 0) {
          // TODO(Triang3l): Check if data providers are already enabled.
          // If data providers are already enabled for the page, it has even
          // stricter protection.
          protect_system_page = true;
          page_flags_block.notify_on_invalidation |= page_flags_bit;
        }
      }
    }
    if (protect_system_page) {
      if (protect_system_page_first == UINT32_MAX) {
        protect_system_page_first = i;
      }
    } else {
      if (protect_system_page_first != UINT32_MAX) {
        xe::memory::Protect(
            protect_base + (protect_system_page_first << system_page_shift_),
            (i - protect_system_page_first) << system_page_shift_,
            protect_access);
        protect_system_page_first = UINT32_MAX;
      }
    }
  }

  if (protect_system_page_first != UINT32_MAX) {
    xe::memory::Protect(
        protect_base + (protect_system_page_first << system_page_shift_),
        (system_page_last + 1 - protect_system_page_first)
            << system_page_shift_,
        protect_access);
  }
}
bool PhysicalHeap::TriggerCallbacks(
    global_unique_lock_type global_lock_locked_once, uint32_t virtual_address,
    uint32_t length, bool is_write, bool unwatch_exact_range, bool unprotect) {
  if (virtual_address < heap_base_) {
    if (heap_base_ - virtual_address >= length) {
      return false;
    }
    length -= heap_base_ - virtual_address;
    virtual_address = heap_base_;
  }
  uint32_t heap_relative_address = virtual_address - heap_base_;
  if (heap_relative_address >= heap_size_) {
    return false;
  }
  length = std::min(length, heap_size_ - heap_relative_address);
  if (length == 0) {
    return false;
  }

  uint32_t system_page_first =
      (heap_relative_address + host_address_offset()) >> system_page_shift_;
  uint32_t system_page_last =
      (heap_relative_address + length - 1 + host_address_offset()) >>
      system_page_shift_;
  system_page_last = std::min(system_page_last, system_page_count_ - 1);
  assert_true(system_page_first <= system_page_last);
  uint32_t block_index_first = system_page_first >> 6;
  uint32_t block_index_last = system_page_last >> 6;

  // Deferred data first, so writes to these pages merge with it and reads see
  // it.
  bool any_provided = false;
  for (uint32_t i = system_page_first; i <= system_page_last; ++i) {
    uint64_t page_bit = uint64_t(1) << (i & 63);
    SystemPageFlagsBlock& flags = system_page_flags_[i >> 6];
    if (!(flags.provide_data & page_bit)) {
      continue;
    }
    any_provided = true;
    flags.provide_data &= ~page_bit;
    memory_->OnDeferredPagesDisarmed();
    uint32_t page_heap_relative =
        xe::sat_sub(i << system_page_shift_, host_address_offset());
    uint32_t page_length =
        std::min(system_page_size_ -
                     std::min(system_page_size_,
                              xe::sat_sub(host_address_offset(),
                                          i << system_page_shift_)),
                 heap_size_ - std::min(heap_size_, page_heap_relative));
    if (page_length) {
      memory_->ProvideDeferredPhysicalMemoryWrites(
          GetPhysicalAddress(heap_base_) + page_heap_relative, page_length);
    }
    // Back to what the page needs without deferred data: read-only if still
    // watched for invalidation (a write continues below), otherwise the
    // guest-requested access.
    const auto access = RestrictSharedPageAccess(i, SystemPageAccess(i));
    xe::memory::Protect(membase_ + heap_base_ + (i << system_page_shift_),
                        system_page_size_, access);
  }
  if (!is_write) {
    return any_provided;
  }

  // Check if watching any page, whether need to call the callback at all.
  bool any_watched = false;
  for (uint32_t i = block_index_first; i <= block_index_last; ++i) {
    uint64_t block = system_page_flags_[i].notify_on_invalidation;
    if (i == block_index_first) {
      block &= ~((uint64_t(1) << (system_page_first & 63)) - 1);
    }
    if (i == block_index_last && (system_page_last & 63) != 63) {
      block &= (uint64_t(1) << ((system_page_last & 63) + 1)) - 1;
    }
    if (block) {
      any_watched = true;
      break;
    }
  }
  if (!any_watched) {
    return any_provided;
  }

  // Trigger callbacks.
  if (!unprotect) {
    // If not doing anything with protection, no point in unwatching excess
    // pages.
    unwatch_exact_range = true;
  }
  uint32_t physical_address_offset = GetPhysicalAddress(heap_base_);
  uint32_t physical_address_start =
      xe::sat_sub(system_page_first << system_page_shift_,
                  host_address_offset()) +
      physical_address_offset;
  uint32_t physical_length = std::min(
      xe::sat_sub((system_page_last << system_page_shift_) + system_page_size_,
                  host_address_offset()) +
          physical_address_offset - physical_address_start,
      heap_size_ - (physical_address_start - physical_address_offset));
  uint32_t unwatch_first = 0;
  uint32_t unwatch_last = UINT32_MAX;
  for (auto invalidation_callback :
       memory_->physical_memory_invalidation_callbacks_) {
    std::pair<uint32_t, uint32_t> callback_unwatch_range =
        invalidation_callback->first(invalidation_callback->second,
                                     physical_address_start, physical_length,
                                     unwatch_exact_range);
    if (!unwatch_exact_range) {
      unwatch_first = std::max(unwatch_first, callback_unwatch_range.first);
      unwatch_last = std::min(
          unwatch_last,
          xe::sat_add(
              callback_unwatch_range.first,
              std::max(callback_unwatch_range.second, uint32_t(1)) - 1));
    }
  }
  if (!unwatch_exact_range) {
    // Always unwatch at least the requested pages.
    unwatch_first = std::min(unwatch_first, physical_address_start);
    unwatch_last =
        std::max(unwatch_last, physical_address_start + physical_length - 1);
    // Don't unprotect too much if not caring much about the region (limit to
    // 4 MB - somewhat random, but max 1024 iterations of the page loop).
    constexpr uint32_t kMaxUnwatchExcess = 4 * 1024 * 1024;
    unwatch_first = std::max(unwatch_first,
                             physical_address_start & ~(kMaxUnwatchExcess - 1));
    unwatch_last =
        std::min(unwatch_last, (physical_address_start + physical_length - 1) |
                                   (kMaxUnwatchExcess - 1));
    // Convert to heap-relative addresses.
    unwatch_first = xe::sat_sub(unwatch_first, physical_address_offset);
    unwatch_last = xe::sat_sub(unwatch_last, physical_address_offset);
    // Clamp to the heap upper bound.
    unwatch_first = std::min(unwatch_first, heap_size_ - 1);
    unwatch_last = std::min(unwatch_last, heap_size_ - 1);
    // The callback may allow extra 4 KiB guest pages on either side.
    // Only drop an extra host page when every guest page in it is safe.
    // The original faulting pages must always be writable, even when the
    // first or last host page only partly overlaps the biased physical heap.
    unwatch_first += host_address_offset();
    unwatch_last += host_address_offset();
    assert_true(unwatch_first <= unwatch_last);
    system_page_first =
        std::min(system_page_first,
                 (unwatch_first + system_page_size_ - 1) >> system_page_shift_);
    system_page_last = std::max(system_page_last + 1,
                                (unwatch_last + 1) >> system_page_shift_) -
                       1;
    block_index_first = system_page_first >> 6;
    block_index_last = system_page_last >> 6;
  }

  // Unprotect ranges that need unprotection.
  if (unprotect) {
    uint8_t* protect_base = membase_ + heap_base_;
    uint32_t unprotect_system_page_first = UINT32_MAX;
    for (uint32_t i = system_page_first; i <= system_page_last; ++i) {
      // Check if need to allow writing to this page.
      bool unprotect_page = (system_page_flags_[i >> 6].notify_on_invalidation &
                             (uint64_t(1) << (i & 63))) != 0 &&
                            (system_page_flags_[i >> 6].provide_data &
                             (uint64_t(1) << (i & 63))) == 0;
      if (unprotect_page) {
        unprotect_page = SystemPageAccess(i) == memory::PageAccess::kReadWrite;
      }
      if (unprotect_page) {
        if (unprotect_system_page_first == UINT32_MAX) {
          unprotect_system_page_first = i;
        }
      } else {
        if (unprotect_system_page_first != UINT32_MAX) {
          xe::memory::Protect(
              protect_base +
                  (unprotect_system_page_first << system_page_shift_),
              (i - unprotect_system_page_first) << system_page_shift_,
              xe::memory::PageAccess::kReadWrite);
          unprotect_system_page_first = UINT32_MAX;
        }
      }
    }
    if (unprotect_system_page_first != UINT32_MAX) {
      xe::memory::Protect(
          protect_base + (unprotect_system_page_first << system_page_shift_),
          (system_page_last + 1 - unprotect_system_page_first)
              << system_page_shift_,
          xe::memory::PageAccess::kReadWrite);
    }
  }

  // Mark pages as not write-watched.
  for (uint32_t i = block_index_first; i <= block_index_last; ++i) {
    uint64_t mask = 0;
    if (i == block_index_first) {
      mask |= (uint64_t(1) << (system_page_first & 63)) - 1;
    }
    if (i == block_index_last && (system_page_last & 63) != 63) {
      mask |= ~((uint64_t(1) << ((system_page_last & 63) + 1)) - 1);
    }
    system_page_flags_[i].notify_on_invalidation &= mask;
  }

  return true;
}

uint32_t PhysicalHeap::GetPhysicalAddress(uint32_t address) const {
  assert_true(address >= heap_base_);
  address -= heap_base_;
  assert_true(address < heap_size_);
  if (heap_base_ >= 0xE0000000) {
    address += 0x1000;
  }
  return address;
}

}  // namespace xe
