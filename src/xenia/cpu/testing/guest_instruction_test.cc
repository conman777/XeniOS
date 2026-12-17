/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include <array>
#include <cstring>
#include <initializer_list>

#include "xenia/base/memory.h"
#include "xenia/cpu/raw_module.h"
#include "xenia/cpu/testing/util.h"

namespace xe::cpu::testing {
namespace {

// Run guest words through the actual PPC decoder, HIR passes and JIT.
class GuestCode {
 public:
  explicit GuestCode(std::initializer_list<uint32_t> words)
      : test_([](hir::HIRBuilder& b) { b.Return(); }) {
    constexpr uint32_t kCode = 0x82010000;
    constexpr uint32_t kSize = 0x10000;
    auto* processor = test_.processors.front().get();
    REQUIRE(test_.memory->LookupHeap(kCode)->AllocFixed(
        kCode, kSize, 0, kMemoryAllocationReserve | kMemoryAllocationCommit,
        kMemoryProtectRead | kMemoryProtectWrite));
    auto* dest = test_.memory->TranslateVirtual<uint32_t*>(kCode);
    for (uint32_t word : words) {
      xe::store_and_swap(dest++, word);
    }
    auto module = std::make_unique<RawModule>(processor);
    module->SetAddressRange(kCode, kSize);
    REQUIRE(processor->AddModule(std::move(module)));
    fn_ = processor->ResolveFunction(kCode);
    REQUIRE(fn_ != nullptr);
    constexpr uint32_t kStackSize = 64 * 1024;
    uint32_t stack = test_.memory->SystemHeapAlloc(kStackSize);
    REQUIRE(stack != 0);
    thread_ =
        std::make_unique<ThreadState>(processor, 0x100, stack + kStackSize);
  }

  ppc::PPCContext* ctx() { return thread_->context(); }
  Memory* memory() { return test_.memory.get(); }
  void Run() {
    ctx()->lr = 0xBCBCBCBC;
    REQUIRE(fn_->Call(thread_.get(), uint32_t(ctx()->lr)));
  }

 private:
  TestFunction test_;
  std::unique_ptr<ThreadState> thread_;
  Function* fn_ = nullptr;
};

TEST_CASE("PPC loads and stores use exact guest byte order", "[ppc][bytes]") {
  GuestCode code({
      0x80A30000u,  // lwz r5,0(r3)
      0x88C30003u,  // lbz r6,3(r3)
      0xA0E30002u,  // lhz r7,2(r3)
      0xA9030004u,  // lha r8,4(r3)
      0xE9230008u,  // ld r9,8(r3)
      0x7D401C2Cu,  // lwbrx r10,0,r3
      0x7D601E2Cu,  // lhbrx r11,0,r3
      0x7D8018CEu,  // lvx v12,0,r3
      0x7D8021CEu,  // stvx v12,0,r4
      0xF9240010u,  // std r9,16(r4)
      0x90A40018u,  // stw r5,24(r4)
      0x98C4001Du,  // stb r6,29(r4)
      0xB0E4001Eu,  // sth r7,30(r4)
      0x4E800020u,  // blr
  });
  constexpr uint8_t kBytes[] = {1, 2, 3, 4, 0xFF, 0x7F, 0xA1, 0x80,
                                5, 6, 7, 8, 9,    10,   11,   12};
  auto* ctx = code.ctx();
  const uint32_t input = code.memory()->SystemHeapAlloc(64);
  REQUIRE(input != 0);
  auto* bytes = code.memory()->TranslateVirtual<uint8_t*>(input);
  std::memcpy(bytes, kBytes, 16);
  auto* output = bytes + 32;
  std::memset(output, 0xED, 32);
  ctx->r[3] = input;
  ctx->r[4] = input + 32;
  code.Run();
  CHECK(ctx->r[5] == 0x01020304);
  CHECK(ctx->r[6] == 4);
  CHECK(ctx->r[7] == 0x0304);
  CHECK(ctx->r[8] == 0xFFFFFFFFFFFFFF7FULL);
  CHECK(ctx->r[9] == 0x05060708090A0B0CULL);
  CHECK(ctx->r[10] == 0x04030201);
  CHECK(ctx->r[11] == 0x0201);
  CHECK(ctx->v[12] == vec128i(0x01020304, 0xFF7FA180, 0x05060708, 0x090A0B0C));
  CHECK(std::memcmp(bytes, kBytes, 16) == 0);
  CHECK(std::memcmp(output, kBytes, 16) == 0);
  CHECK(std::memcmp(output + 16, kBytes + 8, 8) == 0);
  CHECK(std::memcmp(output + 24, kBytes, 4) == 0);
  CHECK(output[28] == 0xED);
  CHECK(output[29] == 4);
  CHECK(output[30] == 3);
  CHECK(output[31] == 4);
}

TEST_CASE("PPC multiple-word transfers include every remaining register",
          "[ppc][multiword]") {
  GuestCode code({
      0xB9C30000u,  // lmw r14,0(r3)
      0xBDC40000u,  // stmw r14,0(r4)
      0x4E800020u,
  });
  const uint32_t address = code.memory()->SystemHeapAlloc(256);
  REQUIRE(address != 0);
  auto* bytes = code.memory()->TranslateVirtual<uint8_t*>(address);
  std::memset(bytes, 0xEE, 256);
  for (unsigned i = 0; i < 18 * 4; ++i) {
    bytes[i] = uint8_t(i + 0x80);
  }
  auto* ctx = code.ctx();
  ctx->r[3] = address;
  ctx->r[4] = address + 128;
  ctx->r[13] = 0xAA11;
  code.Run();
  CHECK(ctx->r[13] == 0xAA11);
  for (unsigned i = 0; i < 18; ++i) {
    CHECK(ctx->r[14 + i] == 0x80818283u + 0x04040404u * i);
  }
  CHECK(std::memcmp(bytes, bytes + 128, 72) == 0);
  CHECK(bytes[127] == 0xEE);
  CHECK(bytes[200] == 0xEE);
}

TEST_CASE("PPC immediate string transfers wrap and preserve adjacent bytes",
          "[ppc][string]") {
  for (bool full : {false, true}) {
    GuestCode code({
        full ? 0x7D8304AAu : 0x7FE33CAAu,  // lswi r12,r3,0 or r31,r3,7
        full ? 0x7D8405AAu : 0x7FE43DAAu,  // stswi r12,r4,0 or r31,r4,7
        0x4E800020u,
    });
    const uint32_t address = code.memory()->SystemHeapAlloc(128);
    REQUIRE(address != 0);
    auto* data = code.memory()->TranslateVirtual<uint8_t*>(address);
    std::memset(data, 0xCD, 128);
    for (int j = 0; j < 32; ++j) {
      data[1 + j] = uint8_t(0x80 + j);
    }
    auto* ctx = code.ctx();
    ctx->r[3] = address + 1;
    ctx->r[4] = address + 65;
    ctx->r[0] = UINT64_MAX;
    const uint64_t original_stack = ctx->r[1];
    code.Run();
    CHECK(ctx->r[full ? 12 : 31] == 0x80818283u);
    CHECK(ctx->r[full ? 19 : 0] == (full ? 0x9C9D9E9Fu : 0x84858600u));
    CHECK(ctx->r[1] == original_stack);
    size_t count = full ? 32 : 7;
    CHECK(std::memcmp(data + 1, data + 65, count) == 0);
    CHECK(data[64] == 0xCD);
    CHECK(data[65 + count] == 0xCD);
  }
}

TEST_CASE("PPC indexed string transfers respect the XER byte count",
          "[ppc][string]") {
  GuestCode code({
      0x7CA103A6u,  // mtxer r5
      0x7D23342Au,  // lswx r9,r3,r6
      0x7D24352Au,  // stswx r9,r4,r6
      0x7D0102A6u,  // mfxer r8
      0x4E800020u,
  });
  auto* ctx = code.ctx();
  const uint32_t address = code.memory()->SystemHeapAlloc(128);
  REQUIRE(address != 0);
  auto* data = code.memory()->TranslateVirtual<uint8_t*>(address);
  for (unsigned j = 0; j < 12; ++j) {
    data[1 + j] = uint8_t(0x90 + j);
  }
  for (uint32_t count = 0; count <= 12; ++count) {
    CAPTURE(count);
    ctx->r[9] = ctx->r[10] = ctx->r[11] = UINT64_MAX;
    ctx->r[3] = address;
    ctx->r[4] = address + 64;
    ctx->r[5] = 0xA0000000u | count;
    ctx->r[6] = 1;
    std::memset(data + 64, 0xCD, 64);
    code.Run();
    CHECK(ctx->r[8] == (0xA0000000u | count));
    CHECK(std::memcmp(data + 1, data + 65, count) == 0);
    CHECK(data[64] == 0xCD);
    CHECK(data[65 + count] == 0xCD);
    if (count) {
      uint32_t word = 0;
      for (uint32_t j = (count - 1) & ~3u; j < count; ++j) {
        word |= uint32_t(data[1 + j]) << (24 - 8 * (j & 3));
      }
      CHECK(ctx->r[9 + (count - 1) / 4] == word);
    } else {
      CHECK(ctx->r[9] == UINT64_MAX);
      CHECK(ctx->r[10] == UINT64_MAX);
    }
  }
}

TEST_CASE("PPC indexed stores stop at the page boundary after 127 bytes",
          "[ppc][string]") {
  GuestCode code({
      0x7CA103A6u,  // mtxer r5
      0x7D24352Au,  // stswx r9,r4,r6
      0x4E800020u,
  });
  constexpr uint32_t kPage = 65536;
  const uint32_t address = code.memory()->SystemHeapAlloc(2 * kPage, kPage);
  REQUIRE(address != 0);
  auto* heap = code.memory()->LookupHeap(address);
  REQUIRE(heap->Protect(address + kPage, kPage, kMemoryProtectNoAccess));
  auto* end = code.memory()->TranslateVirtual<uint8_t*>(address + kPage);
  auto* ctx = code.ctx();
  for (uint32_t i = 0; i < 32; ++i) {
    if (i != 1) {
      ctx->r[i] = 0xF0F0F0F0A1B2C300ull | i;
    }
  }
  for (uint32_t count : {0u, 1u, 3u, 4u, 95u, 126u, 127u}) {
    CAPTURE(count);
    std::memset(end - 128, 0xCD, 128);
    ctx->r[4] = address + kPage - count - 1;
    ctx->r[5] = count;
    ctx->r[6] = 1;
    code.Run();
    CHECK(*(end - count - 1) == 0xCD);
    for (uint32_t j = 0; j < count; ++j) {
      const uint64_t value = ctx->r[(9 + j / 4) & 31];
      CHECK((end - count)[j] == uint8_t(value >> (24 - 8 * (j & 3))));
    }
  }
}

TEST_CASE("PPC XER round-trips status and the string byte count",
          "[ppc][xer]") {
  GuestCode code({
      0x7CA103A6u,  // mtxer r5
      0x7D0102A6u,  // mfxer r8
      0x7D000400u,  // mcrxr cr2
      0x7D2102A6u,  // mfxer r9
      0x4E800020u,
  });
  auto* ctx = code.ctx();
  for (uint32_t flags = 0; flags < 8; ++flags) {
    ctx->r[5] = uint64_t(flags << 29) | 0x67u;
    ctx->set_cr(0x55001234u);
    code.Run();
    CHECK(ctx->r[8] == ctx->r[5]);
    CHECK(ctx->cr() == (0x55001234u | (flags << 21)));
    CHECK(ctx->r[9] == 0x67u);
  }
}

TEST_CASE("PPC CR field moves keep all four bits, including summary overflow",
          "[ppc][crmove]") {
  GuestCode code({
      0x7C6FF120u,  // mtcrf 255,r3
      0x4E880000u,  // mcrf cr5,cr2
      0x4D080000u,  // mcrf cr2,cr2
      0x4F940000u,  // mcrf cr7,cr5
      0x7CB04026u,  // mfocrf r5,4
      0x7D200026u,  // mfcr r9
      0x4E800020u,
  });
  auto* ctx = code.ctx();
  for (uint32_t field = 0; field < 16; ++field) {
    CAPTURE(field);
    ctx->r[3] = 0x12045B78u | (field << 20);
    code.Run();
    uint32_t expected = 0x12045070u | field * 0x00100101u;
    CHECK(ctx->cr() == expected);
    CHECK((ctx->r[5] & 0xF00u) == (field << 8));
    CHECK(ctx->r[9] == expected);
  }
}

TEST_CASE("PPC compares and record forms copy the final XER summary",
          "[ppc][crmove]") {
  GuestCode code({
      0x7CC103A6u,  // mtxer r6
      0x7D832000u,  // cmpw cr3,r3,r4
      0x7E232040u,  // cmpld cr4,r3,r4
      0x7CA32215u,  // add. r5,r3,r4
      0x4E800020u,
  });
  auto* ctx = code.ctx();
  for (uint32_t so : {0u, 1u}) {
    ctx->r[3] = UINT64_MAX;
    ctx->r[4] = 1;
    ctx->r[6] = (so << 31) | 0x40000000u;
    ctx->set_cr(so ? 0 : UINT32_MAX);
    code.Run();
    CHECK((ctx->cr() & 0xF00FF000u) == (0x20084000u | so * 0x10011000u));
  }
}

TEST_CASE("PPC add and subtract overflow, carry and sticky summary",
          "[ppc][overflow]") {
  // Arithmetic flags in the Xbox guest's 32-bit mode use the low word.
  // An independent wide signed sum covers carry into and out of the sign bit.
  enum class Right { kRegister, kZero, kMinusOne };
  enum class Carry { kZero, kOne, kXer };
  struct Op {
    uint32_t word;
    bool invert_a;
    Right right;
    Carry carry;
    bool update_ca;
  };
  const Op ops[] = {
      {0x7CA32615u, false, Right::kRegister, Carry::kZero, false},  // addo.
      {0x7CA32415u, false, Right::kRegister, Carry::kZero, true},   // addco.
      {0x7CA32515u, false, Right::kRegister, Carry::kXer, true},    // addeo.
      {0x7CA305D5u, false, Right::kMinusOne, Carry::kXer, true},    // addmeo.
      {0x7CA30595u, false, Right::kZero, Carry::kXer, true},        // addzeo.
      {0x7CA32451u, true, Right::kRegister, Carry::kOne, false},    // subfo.
      {0x7CA32411u, true, Right::kRegister, Carry::kOne, true},     // subfco.
      {0x7CA32511u, true, Right::kRegister, Carry::kXer, true},     // subfeo.
      {0x7CA305D1u, true, Right::kMinusOne, Carry::kXer, true},     // subfmeo.
      {0x7CA30591u, true, Right::kZero, Carry::kXer, true},         // subfzeo.
      {0x7CA304D1u, true, Right::kZero, Carry::kOne, false},        // nego.
  };
  constexpr uint64_t inputs[] = {0,          1,          UINT64_MAX,
                                 0x7FFFFFFF, 0x80000000, 0xFEDCBA9800000001ull};
  for (const Op& op : ops) {
    GuestCode code({
        0x7CC103A6u,  // mtxer r6
        op.word,      // op. r5,r3[,r4]
        0x7CE102A6u,  // mfxer r7
        0x4E800020u,
    });
    auto* ctx = code.ctx();
    for (uint64_t a : inputs) {
      for (uint64_t b : inputs) {
        for (uint32_t flags : {0u, 1u, 2u, 5u, 7u}) {
          CAPTURE(op.word, a, b, flags);
          ctx->r[3] = a;
          ctx->r[4] = b;
          ctx->r[6] = (flags << 29) | 73u;
          const uint64_t left = op.invert_a ? ~a : a;
          const uint64_t right = op.right == Right::kRegister ? b
                                 : op.right == Right::kZero   ? 0
                                                              : UINT64_MAX;
          const uint32_t carry =
              op.carry == Carry::kXer ? flags & 1 : op.carry == Carry::kOne;
          const int64_t sum = int64_t(int32_t(left)) + int32_t(right) + carry;
          const uint64_t wide =
              uint64_t(uint32_t(left)) + uint32_t(right) + carry;
          const uint32_t ca = op.update_ca ? uint32_t(wide >> 32) : flags & 1;
          const uint32_t ov = sum > INT32_MAX || sum < INT32_MIN;
          const uint32_t so = (flags >> 2) | ov;
          const uint32_t cr = int32_t(sum) < 0 ? 8 : int32_t(sum) > 0 ? 4 : 2;
          code.Run();
          CHECK(ctx->r[5] == left + right + carry);
          CHECK(ctx->r[7] == ((so << 31) | (ov << 30) | (ca << 29) | 73u));
          CHECK((ctx->cr() >> 28) == (cr | so));
        }
      }
    }
  }
}

TEST_CASE("PPC multiply and divide report overflow at the instruction width",
          "[ppc][overflow]") {
  struct Case {
    uint32_t word;
    uint64_t a, b, expected;
    bool overflow;
  };
  constexpr uint64_t kMin64 = 1ull << 63;
  const Case cases[] = {
      {0x7CA325D7u, 0x7FFFFFFF, 2, 0xFFFFFFFE, true},  // mullwo.
      {0x7CA325D7u, UINT64_MAX, 7, uint64_t(-7), false},
      {0x7CA325D3u, kMin64, 2, 0, true},  // mulldo.
      {0x7CA325D3u, kMin64, 1, kMin64, false},
      {0x7CA325D3u, kMin64, UINT64_MAX, kMin64, true},
      {0x7CA327D7u, 0x80000000, UINT64_MAX, 0, true},  // divwo.
      {0x7CA327D7u, uint64_t(-15), 3, uint32_t(-5), false},
      {0x7CA32797u, 10, 0x100000000ull, 0, true},  // divwuo.
      {0x7CA32797u, UINT64_MAX, 2, 0x7FFFFFFF, false},
      {0x7CA327D3u, kMin64, UINT64_MAX, 0, true},  // divdo.
      {0x7CA327D3u, kMin64, 1, kMin64, false},
      {0x7CA32793u, UINT64_MAX, 0, 0, true},  // divduo.
      {0x7CA32793u, UINT64_MAX, 2, kMin64 - 1, false},
  };
  for (auto test : cases) {
    CAPTURE(test.word, test.a, test.b);
    GuestCode code({0x7CC103A6u, test.word, 0x7CE102A6u, 0x4E800020u});
    auto* ctx = code.ctx();
    ctx->r[3] = test.a;
    ctx->r[4] = test.b;
    ctx->r[6] = 0x6000007Fu;
    code.Run();
    CHECK(ctx->r[5] == test.expected);
    CHECK(ctx->r[7] == (test.overflow ? 0xE000007Fu : 0x2000007Fu));
    CHECK(((ctx->cr() >> 28) & 1) == test.overflow);
  }
}

TEST_CASE("PPC division handles constant divisors and register reuse",
          "[ppc][division]") {
  // A quotient may overwrite either input, including the overflow case.
  GuestCode code({
      0x3880FFFFu,  // li r4,-1
      0x7CA323D6u,  // divw r5,r3,r4
      0x7C6323D2u,  // divd r3,r3,r4
      0x7C8633D2u,  // divd r4,r6,r6
      0x7CE73B96u,  // divwu r7,r7,r7
      0x7D084392u,  // divdu r8,r8,r8
      0x4E800020u,
  });
  auto* r = code.ctx()->r;
  for (uint64_t input : std::array<uint64_t, 7>{
           0, 1, UINT64_MAX, 0x80000000, 0x8000000000000000ull,
           0x8000000000000001ull, 0x7FFFFFFFFFFFFFFFull}) {
    CAPTURE(input);
    r[3] = r[6] = r[7] = r[8] = input;
    code.Run();
    CHECK(r[3] == (input == (1ull << 63) ? 0 : 0 - input));
    CHECK(r[4] == (input != 0));
    CHECK(r[5] == (uint32_t(input) == 0x80000000u ? 0 : 0u - uint32_t(input)));
    CHECK(r[7] == (uint32_t(input) != 0));
    CHECK(r[8] == (input != 0));
  }
}

TEST_CASE("PPC 128-bit shifts carry between guest words", "[ppc][shift]") {
  GuestCode code({
      0x108111C4u,  // vsl v4,v1,v2
      0x10A112C4u,  // vsr v5,v1,v2
      0x4E800020u,  // blr
  });
  const vec128_t data = vec128i(0x80010203, 0xF0203017, 0x88334455, 0x9166AA7B);
  auto* ctx = code.ctx();
  for (uint32_t shift = 0; shift < 8; ++shift) {
    CAPTURE(shift);
    ctx->v[1] = data;
    ctx->v[2] = vec128i(0x01010101u * (shift + 8));
    code.Run();
    for (int i = 0; i < 4; ++i) {
      uint64_t next = i == 3 ? 0 : data.u32[i + 1];
      uint64_t prev = i == 0 ? 0 : data.u32[i - 1];
      CHECK(ctx->v[4].u32[i] ==
            ((data.u32[i] << shift) | uint32_t(next >> (32 - shift))));
      CHECK(ctx->v[5].u32[i] ==
            ((data.u32[i] >> shift) | uint32_t(prev << (32 - shift))));
    }
  }
  // Xenon applies each byte's count to that byte and its incoming carry.
  ctx->v[2] = vec128i(0x00070605, 0x04030201, 0x01020304, 0x05060700);
  code.Run();
  CHECK(ctx->v[4] == vec128i(0x8081807E, 0x0201C02F, 0x10CD2259, 0x2CAA3D7B));
  CHECK(ctx->v[5] == vec128i(0x80000410, 0x3F040C0B, 0xC40C6845, 0xAC45CD7B));
}

TEST_CASE("PPC vector bounds report unordered and all-in-bounds results",
          "[ppc][bounds]") {
  GuestCode code({
      0x106117C6u,  // vcmpbfp. v3,v1,v2
      0x4E800020u,  // blr
  });
  auto* ctx = code.ctx();
  ctx->v[1] = vec128i(0x7FC01234, 0x40000000, 0xC0400000, 0);
  ctx->v[2] = vec128i(0x3F800000, 0x3F800000, 0x3F800000, 0xFFF00000);
  code.Run();
  CHECK(ctx->v[3] == vec128i(0xC0000000, 0x80000000, 0x40000000, 0xC0000000));
  CHECK(ctx->cr6.cr6_all_equal == 0);
  CHECK(ctx->cr6.cr6_none_equal == 0);
  ctx->v[1] = vec128f(-1, 0, 1, 0.5f);
  ctx->v[2] = vec128f(1);
  code.Run();
  CHECK(ctx->v[3] == vec128i(0));
  CHECK(ctx->cr6.cr6_all_equal == 0);
  CHECK(ctx->cr6.cr6_none_equal == 1);
}

TEST_CASE("PPC condition register round-trips all 32 bits", "[ppc][fpscr]") {
  ppc::PPCContext ctx{};
  ctx.fpscr.value = 0x12345678;
  for (uint32_t i = 0; i < 32; ++i) {
    ctx.set_cr(1ull << i);
    CHECK(ctx.cr() == (1ull << i));
  }
  ctx.set_cr(0xFFFFFFFF80800001ull);
  CHECK(ctx.cr0.cr0_lt == 1);
  CHECK(ctx.cr2.cr2_0 == 1);
  CHECK(ctx.cr7.cr7_3 == 1);
  CHECK(ctx.cr() == 0x80800001u);
  CHECK(ctx.fpscr.value == 0x12345678);
}

TEST_CASE("FPSCR fields use PPC numbering and the immediate starts at bit 12",
          "[ppc][fpscr]") {
  SECTION("mtfsfi does not spill into an adjacent field") {
    GuestCode code({
        0xFD80F10Cu,  // mtfsfi 3,15
        0xFF80310Cu,  // mtfsfi 7,3
        0x4E800020u,
    });
    code.ctx()->fpscr.value = 0;
    code.Run();
    // Bit 12 is VXVC, so VX is derived even though FX is unchanged.
    CHECK(code.ctx()->fpscr.value == 0x200F0003u);
  }
  SECTION("mtfsf field zero is selected by the high mask bit") {
    GuestCode code({
        0xFD000D8Eu,  // mtfsf 128,f1
        0x4E800020u,
    });
    code.ctx()->fpscr.value = 0x00001000u;
    uint64_t src = 0x30003002;
    std::memcpy(&code.ctx()->f[1], &src, sizeof(src));
    code.Run();
    CHECK(code.ctx()->fpscr.value == 0x10001000u);
  }
  SECTION("mtfsf. keeps unselected fields and reports derived status") {
    GuestCode code({
        0xFDC00D8Fu,  // mtfsf. 224,f1
        0x4E800020u,
    });
    code.ctx()->fpscr.value = 0x00000080u;
    uint64_t src = 0x23200000;
    std::memcpy(&code.ctx()->f[1], &src, sizeof(src));
    code.Run();
    CHECK(code.ctx()->fpscr.value == 0x63200080u);
    CHECK((code.ctx()->cr() & 0x0F000000u) == 0x06000000u);
  }
  SECTION("mcrfs clears only the selected exception bits") {
    GuestCode code({
        0xFD000080u,  // mcrfs 2,0
        0xFD840080u,  // mcrfs 3,1
        0xFE0C0080u,  // mcrfs 4,3
        0xFF1C0080u,  // mcrfs 6,7
        0x4E800020u,
    });
    auto* ctx = code.ctx();
    ctx->fpscr.value = 0xF1030081u;
    ctx->set_cr(0);
    code.Run();
    CHECK(ctx->cr() == 0x00F13010u);
    CHECK(ctx->fpscr.value == 0x00030081u);
  }
}

TEST_CASE("FPSCR bit operations and recorded moves preserve sticky state",
          "[ppc][fpscr]") {
  SECTION("setting an exception bit changes FX on a zero to one transition") {
    GuestCode code({
        0xFCE0004Du,  // mtfsb1. 7 (VXSNAN)
        0xFF00004Du,  // mtfsb1. 24 (VE)
        0x4E800020u,
    });
    auto* ctx = code.ctx();
    ctx->fpscr.value = 0;
    code.Run();
    CHECK(ctx->fpscr.value == 0xE1000080u);
    CHECK((ctx->cr() & 0x0F000000u) == 0x0E000000u);
    ctx->fpscr.value &= ~0x80000000u;
    code.Run();
    CHECK(ctx->fpscr.value == 0x61000080u);
    CHECK((ctx->cr() & 0x0F000000u) == 0x06000000u);
  }
  SECTION("FEX and VX cannot be written directly") {
    GuestCode code({
        0xFC20004Cu,  // mtfsb1 1
        0xFC40004Cu,  // mtfsb1 2
        0x4E800020u,
    });
    code.ctx()->fpscr.value = 0;
    code.Run();
    CHECK(code.ctx()->fpscr.value == 0);
  }
  SECTION("clearing the last exception also updates FEX and VX") {
    GuestCode code({
        0xFCE0008Du,  // mtfsb0. 7
        0x4E800020u,
    });
    code.ctx()->fpscr.value = 0xE1000080u;
    code.Run();
    CHECK(code.ctx()->fpscr.value == 0x80000080u);
    CHECK((code.ctx()->cr() & 0x0F000000u) == 0x08000000u);
  }
  SECTION("a non-exceptional arithmetic instruction preserves status") {
    GuestCode code({
        0xFC81182Au,  // fadd f4,f1,f3
        0x4E800020u,
    });
    auto* ctx = code.ctx();
    ctx->fpscr.value = 0xE1000080u;
    ctx->f[1] = ctx->f[3] = 1.0;
    ctx->set_cr(0x12345678);
    code.Run();
    CHECK(ctx->f[4] == 2.0);
    CHECK((ctx->fpscr.value & 0xFFFF00FFu) == 0xE1000080u);
    CHECK(ctx->cr() == 0x12345678);
  }
  SECTION("recorded moves copy the existing FPSCR summary to CR1") {
    for (uint32_t word :
         {0xFC400891u, 0xFC400A11u, 0xFC400911u, 0xFC400851u, 0xFC8118AFu}) {
      CAPTURE(word);
      GuestCode code({word, 0x4E800020u});
      auto* ctx = code.ctx();
      ctx->fpscr.value = 0xE1000080u;
      ctx->f[1] = ctx->f[2] = ctx->f[3] = 1.0;
      ctx->set_cr(0x10234567);
      code.Run();
      CHECK(ctx->fpscr.value == 0xE1000080u);
      CHECK(ctx->cr() == 0x1E234567);
    }
  }
}

TEST_CASE("JIT integer select handles a constant on either side",
          "[instr][select]") {
  using namespace hir;
  constexpr uint64_t kTrue = 0xD2D1CBA9345678DDull;
  constexpr uint64_t kFalse = 0x12345678876543AAull;
  for (auto type : {INT8_TYPE, INT16_TYPE, INT32_TYPE, INT64_TYPE}) {
    TestFunction test([&](HIRBuilder& b) {
      auto narrow = [&](Value* v) {
        return type == INT64_TYPE ? v : b.Truncate(v, type);
      };
      auto* cond = b.Truncate(LoadGPR(b, 4), INT8_TYPE);
      auto* a = narrow(LoadGPR(b, 5));
      auto* c = narrow(LoadGPR(b, 6));
      auto* yes = narrow(b.LoadConstantUint64(kTrue));
      auto* no = narrow(b.LoadConstantUint64(kFalse));
      auto select = [&](unsigned reg, Value* left, Value* right) {
        auto* v = b.Select(cond, left, right);
        StoreGPR(b, reg, type == INT64_TYPE ? v : b.ZeroExtend(v, INT64_TYPE));
      };
      select(7, yes, no);
      select(8, a, no);
      select(9, yes, c);
      select(10, a, c);
      b.Return();
    });
    const uint64_t mask = UINT64_MAX >> (64 - 8 * GetTypeSize(type));
    for (auto input : {0u, 1u, 128u, 256u, 257u}) {
      CAPTURE(type, input);
      test.Run(
          [&](PPCContext* ctx) {
            ctx->r[4] = input;
            ctx->r[5] = ~kTrue;
            ctx->r[6] = ~kFalse;
          },
          [&](PPCContext* ctx) {
            const bool choose = uint8_t(input) != 0;
            CHECK(ctx->r[7] == ((choose ? kTrue : kFalse) & mask));
            CHECK(ctx->r[8] == ((choose ? ~kTrue : kFalse) & mask));
            CHECK(ctx->r[9] == ((choose ? kTrue : ~kFalse) & mask));
            CHECK(ctx->r[10] == ((choose ? ~kTrue : ~kFalse) & mask));
          });
    }
  }
}

TEST_CASE("PPC floating comparisons update FPCC and distinguish NaNs",
          "[ppc][fpcompare]") {
  for (bool ordered : {false, true}) {
    GuestCode code({
        ordered ? 0xFD011040u : 0xFD011000u,  // fcmpo or fcmpu cr2,f1,f2
        0xFC80048Eu,                          // mffs f4
        0x4E800020u,
    });
    auto* ctx = code.ctx();
    struct Case {
      uint64_t a;
      uint32_t fpcc;
      uint32_t flags;
    };
    for (bool enable : {false, true}) {
      const uint32_t quiet = ordered ? 0x00080000u : 0;
      const uint32_t signaling = 0x01000000u | (enable ? 0u : quiet);
      const Case cases[] = {{0xBFF0000000000000ull, 8, 0},
                            {0x3FF0000000000000ull, 4, 0},
                            {0x8000000000000000ull, 2, 0},
                            {0xFFF8000000000000ull, 1, quiet},
                            {0x7FF0000000000001ull, 1, signaling}};
      for (auto test : cases) {
        CAPTURE(ordered, enable, test.a);
        ctx->fpscr.value = 0x0001F000u | (enable ? 0x80u : 0);
        ctx->set_cr(0x12A45678u);
        std::memcpy(&ctx->f[1], &test.a, sizeof(test.a));
        ctx->f[2] = 0;
        code.Run();
        uint64_t saved;
        std::memcpy(&saved, &ctx->f[4], sizeof(saved));
        uint32_t expected = 0x00010000u | (test.fpcc << 12) | test.flags;
        if (enable) expected |= 0x80u;
        if (test.flags) expected |= enable ? 0xE0000000u : 0xA0000000u;
        CHECK(ctx->cr() == (0x12045678u | (test.fpcc << 20)));
        CHECK(uint32_t(saved) == expected);
        CHECK(ctx->fpscr.value == expected);
      }
    }
  }
}

TEST_CASE("PPC floating-point arithmetic reports exceptions to CR1 and FPSCR",
          "[ppc][fpstatus]") {
  constexpr uint32_t kCauses = 0xFFF80700u;
  const auto bits = [](uint64_t raw) {
    double value;
    std::memcpy(&value, &raw, sizeof(value));
    return value;
  };
  const double inf = bits(0x7FF0000000000000ull);
  const double snan = bits(0x7FF4000000000000ull);
  const double qnan = bits(0xFFF8000000000000ull);
  const double largest = bits(0x7FEFFFFFFFFFFFFFull);
  const double smallest = bits(0x0010000000000000ull);
  struct Case {
    uint32_t word;
    double a, b, c;
    uint32_t expected;
  };
  const Case tests[] = {
      {0xFC611025u, 1, 0, 0, 0x84000000u},          // fdiv. ZX
      {0xFC611025u, 1, 3, 0, 0x82000000u},          // XX
      {0xFC611025u, 0, 0, 0, 0xA0200000u},          // VXZDZ
      {0xFC611025u, inf, inf, 0, 0xA0400000u},      // VXIDI
      {0xFC611025u, largest, 0.5, 0, 0x92000000u},  // OX + XX
      {0xFC611025u, smallest, 3, 0, 0x8A000000u},   // UX + XX
      {0xFC61102Bu, snan, 0, 0, 0xA1000000u},       // fadd. VXSNAN
      {0xFC61102Bu, qnan, 0, 0, 0},                 // Quiet NaN.
      {0xFC611029u, inf, inf, 0, 0xA0800000u},      // fsub. VXISI
      {0xFC6100B3u, inf, 0, 0, 0xA0100000u},        // fmul. VXIMZ
      {0xFC8118BBu, 0, inf, 2, 0xA0100000u},        // fmadd. VXIMZ
      {0xFC8118BBu, 0, inf, qnan, 0xA0100000u},     // Even with a qNaN addend.
      {0xEC8118BBu, -inf, -0.0, qnan, 0xA0100000u},
      {0xFC8118BBu, -0.0, inf, snan, 0xA1100000u},  // VXIMZ and VXSNAN.
      {0xFC8118BBu, 1, inf, qnan, 0},
      {0xFC8118BBu, qnan, 0, inf, 0},
      {0xFC8118BBu, inf, 2, -inf, 0xA0800000u},  // fmadd. VXISI
      {0xFC8118BBu, 2, 1, snan, 0xA1000000u},    // fmadd. VXSNAN
      {0xFC60082Du, -1, 0, 0, 0xA0000200u},      // fsqrt. VXSQRT
      {0xEC600831u, 0, 0, 0, 0x84000000u},       // fres. ZX
      {0xEC600831u, -0.0, 0, 0, 0x84000000u},
      {0xEC600831u, snan, 0, 0, 0xA1000000u},  // VXSNAN
      {0xEC600831u, qnan, 0, 0, 0},
      {0xEC600831u, 3, 0, 0, 0},                   // Estimates don't set XX.
      {0xEC600831u, smallest, 0, 0, 0x90000000u},  // OX
      {0xEC600831u, largest, 0, 0, 0x88000000u},   // UX
      {0xFC600835u, 0, 0, 0, 0x84000000u},         // frsqrte. ZX
      {0xFC600835u, -0.0, 0, 0, 0x84000000u},
      {0xFC600835u, -inf, 0, 0, 0xA0000200u},  // VXSQRT
      {0xFC600835u, -1, 0, 0, 0xA0000200u},
      {0xFC600835u, snan, 0, 0, 0xA1000000u},
      {0xFC600835u, qnan, 0, 0, 0},
      {0xFC600835u, inf, 0, 0, 0},
      {0xFC600819u, 1.0 + 0x1p-30, 0, 0, 0x82000000u},  // frsp. XX
      {0xEC8118BBu, 1, 1, 0x1p-30, 0x82000000u},        // fmadds. XX
      {0xFC611025u, 2, 2, 0, 0},                        // Exact.
  };
  for (auto test : tests) {
    CAPTURE(test.word, test.expected);
    GuestCode code({test.word, 0x4E800020u});
    auto* ctx = code.ctx();
    ctx->fpscr.value = 0;
    ctx->set_cr(0xB1234567u);
    ctx->f[1] = test.a;
    ctx->f[2] = test.b;
    ctx->f[3] = test.c;
    code.Run();
    CHECK((ctx->fpscr.value & kCauses) == test.expected);
    CHECK(ctx->cr() == (0xB0234567u | ((test.expected >> 4) & 0x0F000000u)));
  }
}

TEST_CASE("PPC estimates consume doubles and respect enabled exceptions",
          "[ppc][fpstatus][estimate]") {
  GuestCode code({
      0xEC600831u,  // fres. f3,f1
      0xFC401035u,  // frsqrte. f2,f2
      0x4E800020u,
  });
  auto* ctx = code.ctx();
  ctx->f[1] = 0x1p129;
  ctx->f[2] = 1.0;
  code.Run();
  CHECK(ctx->f[3] == 0x1p-129);
  ctx->f[1] = -0.0;
  ctx->f[2] = -2.0;
  ctx->f[3] = 123.0;
  ctx->fpscr.value = 0x00004090u;  // Positive FPRF, VE and ZE.
  code.Run();
  CHECK(ctx->f[3] == 123.0);
  CHECK(ctx->f[2] == -2.0);
  CHECK(ctx->fpscr.value == 0xE4004290u);
  CHECK((ctx->cr() & 0x0F000000u) == 0x0E000000u);
}

TEST_CASE("PPC status survives intervening arithmetic and register reuse",
          "[ppc][fpstatus]") {
  GuestCode code({
      0xFC611024u,  // fdiv f3,f1,f2
      0xFC61102Bu,  // fadd. f3,f1,f2 (overwrites result)
      0xFC80048Eu,  // mffs f4
      0x4E800020u,
  });
  auto* ctx = code.ctx();
  ctx->f[1] = 1.0;
  ctx->f[2] = 0.0;
  ctx->fpscr.value = 0x10u;  // ZE
  code.Run();
  uint64_t saved;
  std::memcpy(&saved, &ctx->f[4], sizeof(saved));
  CHECK((saved & 0xFFF807FFu) == 0xC4000010u);
  CHECK((ctx->cr() & 0x0F000000u) == 0x0C000000u);
  CHECK(ctx->f[3] == 1.0);
  ctx->fpscr.value = 0;
  ctx->f[2] = 1.0;
  code.Run();
  CHECK((ctx->fpscr.value & 0xFFF807FFu) == 0);
  CHECK((ctx->cr() & 0x0F000000u) == 0);
}

TEST_CASE("PPC integer conversions use FPSCR rounding and report saturation",
          "[ppc][fpstatus][fp_integer]") {
  constexpr uint32_t kInvalid = 0xA0000100u;
  constexpr uint32_t kInexact = 0x82020000u;
  constexpr uint32_t kRoundedUp = kInexact | 0x40000u;
  constexpr uint64_t kWordMin = 0xFFFFFFFF80000000ull;
  constexpr uint64_t kLongMin = 0x8000000000000000ull;
  constexpr uint32_t kFctiw = 0xFC40081Du, kFctiwz = 0xFC40081Fu;
  constexpr uint32_t kFctid = 0xFC400E5Du, kFctidz = 0xFC400E5Fu;
  const auto as_double = [](uint64_t raw) {
    double v;
    std::memcpy(&v, &raw, sizeof(v));
    return v;
  };
  struct Case {
    uint32_t word;
    uint32_t mode;
    double input;
    uint64_t expected;
    uint32_t flags;
  };
  const Case cases[] = {
      {kFctiw, 0, 2.5, 2, kInexact},  // Ties to even.
      {kFctiw, 1, 1.9, 1, kInexact},
      {kFctiw, 2, 1.1, 2, kRoundedUp},
      {kFctiw, 3, -1.1, uint64_t(-2), kRoundedUp},
      {kFctiwz, 2, 1.9, 1, kInexact},
      {kFctiw, 0, 2147483647.25, 0x7FFFFFFF, kInexact},
      {kFctiw, 0, 2147483647.5, 0x7FFFFFFF, kInvalid},
      {kFctiw, 2, 2147483647.25, 0x7FFFFFFF, kInvalid},
      {kFctiw, 3, 2147483647.75, 0x7FFFFFFF, kInexact},
      {kFctiw, 0, -2147483648.5, kWordMin, kInexact},
      {kFctiw, 0, -2147483648.75, kWordMin, kInvalid},
      {kFctiw, 2, -2147483648.75, kWordMin, kInexact},
      {kFctiw, 3, -2147483648.25, kWordMin, kInvalid},
      {kFctiw, 0, -0.0, 0, 0},
      {kFctiwz, 0, as_double(0xFFF8000000002345ull), kWordMin, kInvalid},
      {kFctiwz, 0, 2147483647.75, 0x7FFFFFFF, kInexact},
      {kFctiwz, 0, -2147483648.0, kWordMin, 0},
      {kFctiwz, 0, -2147483649.0, kWordMin, kInvalid},
      {kFctiw, 0, as_double(0x7FF8000000001234ull), kWordMin, kInvalid},
      {kFctiw, 0, as_double(0x7FF4000000001234ull), kWordMin,
       kInvalid | 0x01000000u},
      {kFctid, 0, 3.5, 4, kRoundedUp},
      {kFctid, 2, 1.1, 2, kRoundedUp},
      {kFctidz, 3, -1.1, uint64_t(-1), kInexact},
      {kFctid, 0, 0x1p63, 0x7FFFFFFFFFFFFFFFull, kInvalid},
      {kFctidz, 0, -0x1p63, kLongMin, 0},
      {kFctid, 0, as_double(0xFFF8000000000000ull), kLongMin, kInvalid},
  };
  for (auto test : cases) {
    CAPTURE(test.word, test.mode, test.input, test.expected);
    GuestCode code({
        0xFF80010Cu | (test.mode << 12),  // mtfsfi 7,mode
        test.word,
        0xFF80010Cu,  // mtfsfi 7,0
        0x4E800020u,
    });
    auto* ctx = code.ctx();
    ctx->f[1] = test.input;
    ctx->fpscr.value = 0;
    ctx->set_cr(0);
    code.Run();
    uint64_t raw;
    std::memcpy(&raw, &ctx->f[2], sizeof(raw));
    CHECK(raw == test.expected);
    CHECK((ctx->fpscr.value & 0xFFFE0700u) == test.flags);
    CHECK(ctx->cr() == ((test.flags >> 4) & 0x0F000000u));
  }
}

TEST_CASE("PPC rounding mode is active for the next scalar conversion",
          "[ppc][fpstatus]") {
  GuestCode code({
      0xFF80210Cu,  // mtfsfi 7,2
      0xFC602018u,  // frsp f3,f4
      0xFF80010Cu,  // mtfsfi 7,0
      0x4E800020u,
  });
  code.ctx()->f[4] = 1.0 + 0x1p-30;
  code.Run();
  CHECK(code.ctx()->f[3] == 1.0 + 0x1p-23);
  CHECK((code.ctx()->fpscr.value & 7) == 0);
}

TEST_CASE("PPC invalid scalar operations produce the default quiet NaN",
          "[ppc][scalar_nan]") {
  GuestCode code({
      0xFC61102Au,  // fadd f3,f1,f2
      0xFC811028u,  // fsub f4,f1,f2
      0xFCA100B2u,  // fmul f5,f1,f2
      0xFCC11024u,  // fdiv f6,f1,f2
      0xFCE0082Cu,  // fsqrt f7,f1
      0xED00082Cu,  // fsqrts f8,f1
      0xFC20082Cu,  // fsqrt f1,f1
      0x4E800020u,
  });
  double* f = code.ctx()->f;
  auto bits = [&](size_t index) {
    uint64_t raw;
    std::memcpy(&raw, f + index, sizeof(raw));
    return raw;
  };
  constexpr uint64_t kDefault = 0x7FF8000000000000ull;
  const double inf = std::numeric_limits<double>::infinity();
  f[1] = -inf;
  f[2] = inf;
  code.Run();
  for (size_t index : {1, 3, 6, 7, 8}) {
    CAPTURE(index);
    CHECK(bits(index) == kDefault);
  }
  f[1] = inf;
  f[2] = inf;
  code.Run();
  CHECK(bits(4) == kDefault);
  f[1] = -0.0;
  f[2] = inf;
  code.Run();
  CHECK(bits(5) == kDefault);
  CHECK(bits(7) == 0x8000000000000000ull);
  CHECK(bits(8) == 0x8000000000000000ull);
  f[1] = 0.0;
  f[2] = -0.0;
  code.Run();
  CHECK(bits(6) == kDefault);

  // Existing negative NaNs keep their signs and double-precision payloads.
  constexpr uint64_t kNan = 0xFFF4000000001357ull;
  std::memcpy(&f[1], &kNan, sizeof(kNan));
  f[2] = 1.0;
  code.Run();
  for (size_t index : {1, 3, 4, 5, 6, 7}) {
    CAPTURE(index);
    CHECK(bits(index) == (kNan | (1ull << 51)));
  }
}

TEST_CASE("PPC multiply-add rounds once and selects the guest NaN",
          "[ppc][fma]") {
  GuestCode code({
      0xFC8118BAu,  // fmadd f4,f1,f2,f3
      0xFCA118B8u,  // fmsub f5,f1,f2,f3
      0xFCC118BEu,  // fnmadd f6,f1,f2,f3
      0xFCE118BCu,  // fnmsub f7,f1,f2,f3
      0x4E800020u,  // blr
  });
  double* f = code.ctx()->f;
  f[1] = 0x1.0000000000001p0;
  f[2] = 0x1.fffffffffffffp-1;
  f[3] = 1.0;
  code.Run();
  CHECK(f[4] == 2.0);
  CHECK(f[5] == 0x1.ffffffffffffep-54);
  CHECK(f[6] == -2.0);
  CHECK(f[7] == -0x1.ffffffffffffep-54);
  f[3] = -1.0;
  code.Run();
  CHECK(f[4] == 0x1.ffffffffffffep-54);
  CHECK(f[5] == 2.0);

  auto check_nan = [&](uint64_t a, uint64_t c, uint64_t b, uint64_t expected) {
    std::memcpy(f + 1, &a, 8);
    std::memcpy(f + 2, &c, 8);
    std::memcpy(f + 3, &b, 8);
    code.Run();
    for (int reg = 4; reg <= 7; ++reg) {
      CAPTURE(reg, a, c, b);
      uint64_t actual;
      std::memcpy(&actual, f + reg, 8);
      CHECK(actual == expected);
    }
  };
  // Invalid operation with no NaN input, then priorities FRA, FRB, FRC.
  check_nan(0, 0x7FF0000000000000, 0, 0x7FF8000000000000);
  check_nan(0xFFF8000000001111, 0x7FF4000000002222, 0x7FF8000000003333,
            0xFFF8000000001111);
  check_nan(0, 0xFFF8000000002222, 0x7FF4000000003333, 0x7FFC000000003333);
  check_nan(0, 0xFFF4000000002222, 0, 0xFFFC000000002222);
}

TEST_CASE("VMX fused operations preserve NaN priority and signed zero",
          "[ppc][fma]") {
  GuestCode code({
      0x108118AEu,  // vmaddfp v4,v1,v2,v3
      0x10A118AFu,  // vnmsubfp v5,v1,v2,v3
      0x4E800020u,  // blr
  });
  auto* v = code.ctx()->v;
  v[1] = vec128i(0x7FC01111, 0, 0, 0);
  v[2] = vec128i(0xFFA02222, 0xFFC02222, 0xFFA02222, 0);
  v[3] = vec128i(0x7FC03333, 0x7FA03333, 0, 0);
  code.Run();
  CHECK(v[4] == vec128i(0x7FC01111, 0x7FE03333, 0xFFE02222, 0));
  CHECK(v[5] == vec128i(0x7FC01111, 0x7FE03333, 0xFFE02222, 0x80000000));
  v[1] = vec128i(0x40000000);
  v[2] = vec128i(0x40400000);
  v[3] = vec128i(0x40800000);
  code.Run();
  CHECK(v[4] == vec128i(0x41200000));
  CHECK(v[5] == vec128i(0xC0000000));
}

TEST_CASE("VMX estimates handle subnormal lanes and special values",
          "[ppc][vmx_estimates]") {
  GuestCode code({
      0x104009CAu,  // vlogefp v2,v1
      0x1060098Au,  // vexptefp v3,v1
      0x4E800020u,  // blr
  });
  auto* v = code.ctx()->v;
  v[1] = vec128i(1, 0x80081010, 0, 0x80000000);
  code.Run();
  CHECK(v[2] == vec128i(0xFF800000));
  CHECK(v[3] == vec128i(0x3F800000));
  v[1] = vec128i(0xBF800000, 0xFF800000, 0x7F800000, 0x7F800203);
  code.Run();
  CHECK(v[2] == vec128i(0x7FC00000, 0x7FC00000, 0x7F800000, 0x7FC00203));
  CHECK(v[3] == vec128i(0x3F000000, 0, 0x7F800000, 0x7FC00203));
  v[1] = vec128i(0xFF800203, 0xC2FE0000, 0x40000000, 0x3F800000);
  code.Run();
  CHECK(v[2] == vec128i(0xFFC00203, 0x7FC00000, 0x3F800000, 0));
  CHECK(v[3] == vec128i(0xFFC00203, 0, 0x40800000, 0x40000000));
}

TEST_CASE("VMX min/max flush subnormal lanes and select first NaN",
          "[ppc][minmax]") {
  GuestCode code({
      0x1061144Au,  // vminfp v3,v1,v2
      0x1081140Au,  // vmaxfp v4,v1,v2
      0x4E800020u,  // blr
  });
  auto* v = code.ctx()->v;
  v[1] = vec128i(1, 0x80000001, 0xFFFF0000, 0x3F800000);
  v[2] = vec128i(0, 0x80000000, 0x7FC01234, 0x7FC00002);
  code.Run();
  const vec128_t expected = vec128i(0, 0x80000000, 0xFFFF0000, 0x7FC00002);
  CHECK(v[3] == expected);
  CHECK(v[4] == expected);

  v[1] = vec128i(0, 0x80000000, 0xFFA01111, 0x7FC02222);
  v[2] = vec128i(0x80000000, 0, 0x3F800000, 0xFFA03333);
  code.Run();
  CHECK(v[3] == vec128i(0x80000000, 0x80000000, 0xFFE01111, 0x7FC02222));
  CHECK(v[4] == vec128i(0, 0, 0xFFE01111, 0x7FC02222));

  v[1] = vec128i(0x40000000, 0xBF800000, 0xFF800000, 0x00800000);
  v[2] = vec128i(0xBF800000, 0xC0000000, 0x7F800000, 0x807FFFFF);
  code.Run();
  CHECK(v[3] == vec128i(0xBF800000, 0xC0000000, 0xFF800000, 0x80000000));
  CHECK(v[4] == vec128i(0x40000000, 0xBF800000, 0x7F800000, 0x00800000));
}

}  // namespace
}  // namespace xe::cpu::testing
