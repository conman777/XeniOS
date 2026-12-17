/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include <signal.h>
#include <cstring>

#include "xenia/base/exception_handler.h"
#include "xenia/cpu/testing/util.h"

#if XE_ARCH_AMD64
DECLARE_bool(delay_via_maybeyield);
#endif

using namespace xe;
using namespace xe::cpu;
using namespace xe::cpu::hir;
using namespace xe::cpu::testing;
using xe::cpu::ppc::PPCContext;

namespace {

TEST_CASE("Adjacent spin hints yield only once per wait on Android",
          "[instr][spin_wait]") {
#if XE_ARCH_AMD64
  const bool saved_mode = cvars::delay_via_maybeyield;
  cvars::delay_via_maybeyield = true;
#endif
  // Retain one source marker per guest instruction in each version. The
  // repeated hints should add no calls, even with markers between them.
  auto compile = [](unsigned hints, bool split) {
    TestFunction test([&](HIRBuilder& b) {
      for (unsigned i = 0; i < 8; ++i) {
        b.SourceOffset(0x80000000 + 4 * i);
        if (i == 4 && split) {
          b.MemoryBarrier();
        }
        if (i < hints) {
          b.DelayExecution();
        }
      }
      b.Return();
    });
    auto* fn = static_cast<GuestFunction*>(
        test.processors.front()->ResolveFunction(0x80000000));
    return fn ? fn->machine_code_length() : size_t(0);
  };
  const size_t empty = compile(0, false);
  const size_t one = compile(1, false);
  const size_t consecutive = compile(8, false);
  const size_t separate = compile(8, true);
  const size_t one_with_barrier = compile(1, true);
#if XE_ARCH_AMD64
  cvars::delay_via_maybeyield = saved_mode;
#endif
  REQUIRE(empty != 0);
  CHECK(one > empty);
  CHECK(consecutive == one);
  CHECK(separate > one_with_barrier);

  HIRBuilder b;
  b.DelayExecution();
  b.MarkLabel(b.NewLabel());
  b.SourceOffset(0x80000004);
  b.DelayExecution();
  CHECK_FALSE(b.last_instr()->FollowsDelayExecution());
  b.SourceOffset(0x80000008);
  b.DelayExecution();
  CHECK(b.last_instr()->FollowsDelayExecution());
}

TEST_CASE("AArch64 literal loads are always reads", "[instr][fault]") {
  for (uint32_t instruction : {0x18000000u, 0x58000001u, 0x9c00001fu}) {
    bool is_store = true;
    REQUIRE(IsArm64LoadPrefetchStore(instruction, is_store));
    CHECK_FALSE(is_store);
  }
}

#if XE_ARCH_ARM64
TEST_CASE("Restoring V registers does not restore unrelated X registers",
          "[instr][fault]") {
  // Use a complete Android signal frame. Native bridges can omit FPSIMD
  // records and cannot deliver faults from translated SIMD instructions.
  ucontext_t frame{};
  auto& cpu = frame.uc_mcontext;
  auto* simd = reinterpret_cast<fpsimd_context*>(cpu.__reserved);
  simd->head.magic = FPSIMD_MAGIC;
  simd->head.size = sizeof(fpsimd_context);
  cpu.regs[9] = 0x1234;
  cpu.sp = 0x4560;
  const uint32_t ldr_w10 = 0xB940000A;
  cpu.pc = reinterpret_cast<uintptr_t>(&ldr_w10);
  auto handler = [](Exception* ex, void*) {
    // Only registers marked through Modify* are to be copied back.
    ex->thread_context()->x[9] = 0xFFFF;
    ex->ModifyVRegister(9).low = 0x2345;
    ex->ModifyVRegister(31).low = 0x3456;
    ex->set_resume_pc(ex->pc() + 4);
    return true;
  };
  siginfo_t fault{};
  struct sigaction action{};
  ExceptionHandler::Install(handler, nullptr);
  int status = sigaction(SIGSEGV, nullptr, &action);
  if (!status && (action.sa_flags & SA_SIGINFO)) {
    action.sa_sigaction(SIGSEGV, &fault, &frame);
  }
  ExceptionHandler::Uninstall(handler, nullptr);
  REQUIRE(status == 0);
  REQUIRE(action.sa_flags & SA_SIGINFO);
  CHECK(cpu.pc == reinterpret_cast<uintptr_t>(&ldr_w10) + 4);
  CHECK(cpu.regs[9] == 0x1234);
  CHECK(cpu.sp == 0x4560);
  CHECK(uint64_t(simd->vregs[9]) == 0x2345);
  CHECK(uint64_t(simd->vregs[31]) == 0x3456);
}
#endif

TEST_CASE("Guest MMIO accesses agree for inline and faulted instructions",
          "[instr][mmio]") {
  constexpr uint32_t kBase = 0x7FC80000;
  struct Registers {
    uint32_t reads[8] = {};
    uint32_t writes[8] = {};
  } registers;
  TestFunction test([](HIRBuilder& b) {
    auto fixed = b.LoadConstantUint64(kBase);
    auto dynamic = LoadGPR(b, 4);
    auto offset = b.LoadConstantInt64(12);
    auto load_word = [&](int reg, Value* data) {
      StoreGPR(b, reg, b.ZeroExtend(b.ByteSwap(data), INT64_TYPE));
    };
    load_word(6, b.Load(fixed, INT32_TYPE));
    load_word(7, b.Load(dynamic, INT32_TYPE));
    load_word(8, b.LoadOffset(dynamic, b.LoadConstantInt64(4), INT32_TYPE));
    load_word(9, b.LoadOffset(fixed, offset, INT32_TYPE));
    auto raw = b.Load(dynamic, INT32_TYPE);
    StoreGPR(b, 10, b.ZeroExtend(raw, INT64_TYPE));
    auto merged = b.LoadOffset(dynamic, b.LoadConstantInt64(4), INT32_TYPE,
                               LOAD_STORE_BYTE_SWAP);
    StoreGPR(b, 11, b.ZeroExtend(merged, INT64_TYPE));
    auto value = b.ByteSwap(b.Truncate(LoadGPR(b, 12), INT32_TYPE));
    b.Store(fixed, value);
    b.Store(dynamic, value);
    b.StoreOffset(dynamic, b.LoadConstantInt64(4),
                  b.LoadConstantUint32(0x78563412));
    b.StoreOffset(fixed, offset, value);
    b.Return();
  });
  REQUIRE(test.memory->AddVirtualMappedRange(
      kBase, 0xFFFF0000, 0x10000, &registers,
      [](void*, void* context, uint32_t address) -> uint32_t {
        ++static_cast<Registers*>(context)->reads[(address >> 2) & 7];
        return 0xABCDEF00u + (address & 0xFFFF);
      },
      [](void*, void* context, uint32_t address, uint32_t value) {
        static_cast<Registers*>(context)->writes[(address >> 2) & 7] = value;
      }));
  test.Run(
      [](PPCContext* ctx) {
        ctx->r[4] = kBase + 4;
        ctx->r[12] = 0x31415926;
      },
      [&](PPCContext* ctx) {
        CHECK(ctx->r[6] == 0xABCDEF00);
        CHECK(ctx->r[7] == 0xABCDEF04);
        CHECK(ctx->r[8] == 0xABCDEF08);
        CHECK(ctx->r[9] == 0xABCDEF0C);
        CHECK(ctx->r[10] == 0x04EFCDAB);
        CHECK(ctx->r[11] == 0xABCDEF08);
        CHECK(registers.reads[0] == 1);
        CHECK(registers.reads[1] == 2);
        CHECK(registers.reads[2] == 2);
        CHECK(registers.reads[3] == 1);
        CHECK(registers.writes[0] == 0x31415926);
        CHECK(registers.writes[1] == 0x31415926);
        CHECK(registers.writes[2] == 0x12345678);
        CHECK(registers.writes[3] == 0x31415926);
      });
}

// Use the real HIR compiler, backend, thread context and Android mappings.
// Compare against CPU memory, not a round trip through the same JIT code.
void CheckAddress(uint32_t address, int32_t displacement) {
  constexpr uint64_t kSource = 0x123456789ABCDEF0ull;
  constexpr uint64_t kStored = 0x3141592653589793ull;
  constexpr uint64_t kHighBits = 0xABCD123400000000ull;
  const uint32_t base = address - uint32_t(displacement);
  TestFunction test([=](HIRBuilder& b) {
    auto reg = LoadGPR(b, 4);
    auto fixed = b.LoadConstantUint64(kHighBits | base);
    auto offset = b.LoadConstantInt64(displacement);
    StoreGPR(b, 6, b.LoadOffset(reg, offset, INT64_TYPE));
    StoreGPR(b, 7, b.LoadOffset(fixed, offset, INT64_TYPE));
    StoreGPR(b, 8, b.Load(LoadGPR(b, 5), INT64_TYPE));
    b.StoreOffset(reg, b.LoadConstantInt64(displacement + 8), LoadGPR(b, 9));
    b.StoreOffset(fixed, b.LoadConstantInt64(displacement + 16),
                  b.LoadConstantUint64(kStored));
    b.Store(LoadGPR(b, 10), b.LoadConstantUint64(kStored));
    b.Return();
  });

  auto* heap = test.memory->LookupHeap(address);
  REQUIRE(heap);
  REQUIRE(heap->AllocFixed(address, 0x4000, 0x1000,
                           kMemoryAllocationReserve | kMemoryAllocationCommit,
                           kMemoryProtectRead | kMemoryProtectWrite));
  auto* words = test.memory->TranslateVirtual<uint64_t*>(address);
  words[0] = kSource;
  words[1] = words[2] = words[3] = 0;
  test.Run(
      [&](PPCContext* ctx) {
        ctx->r[4] = kHighBits | base;
        ctx->r[5] = kHighBits | address;
        ctx->r[9] = kStored;
        ctx->r[10] = kHighBits | (address + 24);
      },
      [&](PPCContext* ctx) {
        CAPTURE(address, displacement);
        CHECK(ctx->r[6] == kSource);
        CHECK(ctx->r[7] == kSource);
        CHECK(ctx->r[8] == kSource);
        CHECK(words[1] == kStored);
        CHECK(words[2] == kStored);
        CHECK(words[3] == kStored);
      });
  REQUIRE(heap->Release(address));
}

TEST_CASE("JIT addresses match Android guest mappings", "[instr][address]") {
  SECTION("ordinary memory") { CheckAddress(0x02000000, -0x1010); }
  SECTION("physical alias") { CheckAddress(0xE1000000, 0x20); }
  SECTION("enter physical alias") { CheckAddress(0xE1000000, 0x1000020); }
  SECTION("wrap to low memory") { CheckAddress(0x02000000, 0x2000010); }
}

TEST_CASE("A guest store triggers its physical write watch", "[instr][watch]") {
  constexpr uint32_t kAddress = 0xE1000000;
  TestFunction test([](HIRBuilder& b) {
    b.Store(LoadGPR(b, 4), LoadVR(b, 5));
    b.Return();
  });
  auto* heap = test.memory->LookupHeap(kAddress);
  REQUIRE(heap);
  REQUIRE(heap->AllocFixed(kAddress, 0x10000, 0x1000,
                           kMemoryAllocationReserve | kMemoryAllocationCommit,
                           kMemoryProtectRead | kMemoryProtectWrite));
  const uint32_t physical = test.memory->GetPhysicalAddress(kAddress);
  uint32_t invalidations = 0;
  auto* callback = test.memory->RegisterPhysicalMemoryInvalidationCallback(
      [](void* context, uint32_t address, uint32_t length, bool) {
        ++*static_cast<uint32_t*>(context);
        return std::make_pair(address, length);
      },
      &invalidations);
  for (uint32_t offset = 0; offset < 0x10000; offset += 0x1000) {
    const auto data = vec128i(0x01020304, 0xF0E0D0C0, offset, 0xDEADBEEF);
    auto* result = test.memory->TranslatePhysical<vec128_t*>(physical + offset);
    *result = vec128i(0);
    test.memory->EnablePhysicalMemoryAccessCallbacks(physical + offset, 16,
                                                     true, false);
    const auto before = invalidations;
    test.Run(
        [&](PPCContext* ctx) {
          ctx->r[4] = kAddress + offset;
          ctx->v[5] = data;
        },
        [&](PPCContext*) {
          CAPTURE(offset);
          CHECK(*result == data);
          CHECK(invalidations == before + 1);
        });
  }
  test.memory->UnregisterPhysicalMemoryInvalidationCallback(callback);
  REQUIRE(heap->Release(kAddress));
}

TEST_CASE(
    "Guest vector and float copies consume deferred reads and invalidate "
    "writes",
    "[instr][watch]") {
  constexpr uint32_t kAddress = 0xE1000000;
  constexpr uint32_t kDest = kAddress + 0x8000;
  constexpr uint32_t kTag = 77;
  for (TypeName type : {FLOAT32_TYPE, FLOAT64_TYPE, VEC128_TYPE}) {
    CAPTURE(int(type));
    const size_t bytes = GetTypeSize(type);
    TestFunction test([type](HIRBuilder& b) {
      auto* value = b.Load(LoadGPR(b, 4), type);
      b.Store(LoadGPR(b, 5), value);
      b.Return();
    });
    auto* heap = test.memory->LookupHeap(kAddress);
    REQUIRE(heap);
    REQUIRE(heap->AllocFixed(kAddress, 0x10000, 0x1000,
                             kMemoryAllocationReserve | kMemoryAllocationCommit,
                             kMemoryProtectRead | kMemoryProtectWrite));
    const auto src = test.memory->GetPhysicalAddress(kAddress);
    const auto dst = test.memory->GetPhysicalAddress(kDest);
    const auto data = vec128i(0x3F812345, 0xC0489876, 0xABCDEF03, 0x01234567);
    auto* result = test.memory->TranslatePhysical<vec128_t*>(dst);
    *result = vec128i(0);
    auto* original = test.memory->TranslatePhysical<vec128_t*>(src);
    *original = vec128i(0);
    test.memory->DeferPhysicalMemoryWrite(src, sizeof(data), &data, kTag);
    test.memory->EnablePhysicalMemoryAccessCallbacks(dst, sizeof(data), true,
                                                     false);
    auto before = test.memory->access_violation_writes.load();
    test.Run(
        [](PPCContext* ctx) {
          ctx->r[4] = kAddress;
          ctx->r[5] = kDest;
        },
        [&](PPCContext*) {
          vec128_t expected{};
          std::memcpy(&expected, &data, bytes);
          CHECK(*result == expected);
          CHECK(test.memory->ConsumeDeferredPhysicalWriteAccessed(kTag));
          CHECK(test.memory->access_violation_writes.load() > before);
        });
    REQUIRE(heap->Release(kAddress));
  }
}

TEST_CASE("Overlapping readback and write watches preserve all page boundaries",
          "[memory][watch]") {
  Memory memory;
  REQUIRE(memory.Initialize());
  const uint32_t page = uint32_t(xe::memory::page_size());
  constexpr uint32_t kStart = 0xA8000000;
  constexpr uint32_t kCount = 192;
  auto* heap = static_cast<PhysicalHeap*>(memory.LookupHeap(kStart));
  REQUIRE(heap);
  REQUIRE(heap->AllocFixed(kStart, kCount * page, 0x10000,
                           kMemoryAllocationReserve | kMemoryAllocationCommit,
                           kMemoryProtectRead | kMemoryProtectWrite));
  uint32_t physical = heap->GetPhysicalAddress(kStart);
  // Overlap fully armed blocks, an unarmed prefix and a partial last block.
  heap->ArmDataProvider(physical + 5 * page, 130 * page);
  heap->ArmDataProvider(physical, kCount * page);
  heap->ArmDataProvider(physical + page, (kCount - 2) * page);
  CHECK(memory.deferred_pages_armed.load() == kCount);
  CHECK(memory.deferred_pages_skipped.load() == 130 + kCount - 2);
  heap->EnableAccessCallbacks(physical + 64 * page, 64 * page, true, false);
  heap->EnableAccessCallbacks(physical, kCount * page, true, false);
  for (uint32_t n = 0; n < kCount; ++n) {
    const uint32_t address = kStart + n * page;
    CAPTURE(n);
    CHECK(heap->TriggerCallbacks(global_critical_region::Acquire(), address, 1,
                                 false, true));
    CHECK(heap->TriggerCallbacks(global_critical_region::Acquire(), address, 1,
                                 true, true));
    CHECK_FALSE(heap->TriggerCallbacks(global_critical_region::Acquire(),
                                       address, 1, true, true));
  }
  REQUIRE(heap->Release(kStart));
}

}  // namespace
