/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include <cmath>
#include <cstring>
#include <limits>

#include "xenia/base/math.h"
#include "xenia/cpu/testing/util.h"

using namespace xe;
using namespace xe::cpu;
using namespace xe::cpu::hir;
using namespace xe::cpu::testing;
using xe::cpu::ppc::PPCContext;

namespace {

template <typename T>
void CheckShifts(TypeName type) {
  constexpr size_t kLanes = 16 / sizeof(T);
  constexpr unsigned kBits = sizeof(T) * 8;
  const vec128_t input =
      vec128i(0x80010181, 0x7F80FF23, 0x12345678, 0xC381FA95);
  T counts[kLanes] = {};
  // All but the last host lane are equal, including in the upper half.
  for (auto& count : counts) {
    count = kBits + 1;
  }
  counts[kLanes - 1] = 2 * kBits - 1;
  vec128_t fixed;
  std::memcpy(&fixed, counts, sizeof(fixed));

  TestFunction test([&](HIRBuilder& b) {
    auto store = [&](int reg, Value* data, Value* amount) {
      StoreVR(b, reg, b.VectorShl(data, amount, type));
      StoreVR(b, reg + 1, b.VectorShr(data, amount, type));
      StoreVR(b, reg + 2, b.VectorSha(data, amount, type));
      StoreVR(b, reg + 3, b.VectorRotateLeft(data, amount, type));
    };
    store(8, LoadVR(b, 4), LoadVR(b, 5));
    store(12, LoadVR(b, 4), b.LoadConstantVec128(fixed));
    store(16, b.LoadConstantVec128(input), LoadVR(b, 5));
    store(20, LoadVR(b, 4), b.LoadConstantVec128(vec128i(0)));
    b.Return();
  });

  for (unsigned seed = 0; seed < kBits; ++seed) {
    T variable[kLanes];
    for (size_t i = 0; i < kLanes; ++i) {
      variable[i] = T(0xFFFFFF00u | (seed + i * 7));
    }
    test.Run(
        [&](PPCContext* ctx) {
          ctx->v[4] = input;
          std::memcpy(&ctx->v[5], variable, sizeof(variable));
        },
        [&](PPCContext* ctx) {
          auto check = [&](int reg, const T* amounts) {
            T data[kLanes], expected[4][kLanes];
            std::memcpy(data, &input, sizeof(data));
            for (size_t i = 0; i < kLanes; ++i) {
              unsigned shift = amounts[i] & (kBits - 1);
              uint32_t value = data[i];
              expected[0][i] = T(value << shift);
              expected[1][i] = T(value >> shift);
              expected[2][i] = T(std::make_signed_t<T>(data[i]) >> shift);
              expected[3][i] =
                  T((value << shift) | (value >> ((-shift) & (kBits - 1))));
            }
            for (int n = 0; n < 4; ++n) {
              vec128_t result;
              std::memcpy(&result, expected[n], sizeof(result));
              CAPTURE(reg, seed, n);
              REQUIRE(ctx->v[reg + n] == result);
            }
          };
          check(8, variable);
          check(12, counts);
          check(16, variable);
          for (int n = 20; n < 24; ++n) {
            REQUIRE(ctx->v[n] == input);
          }
        });
  }
}

TEST_CASE("Whole-vector bit shifts agree for constants and registers",
          "[instr][lanes]") {
  const vec128_t data = vec128i(0x80010203, 0xF0203017, 0x88334455, 0x9166AA7B);
  const vec128_t counts =
      vec128i(0x00070605, 0x04030201, 0x01020304, 0x05060700);
  TestFunction test([&](HIRBuilder& b) {
    auto shift = [&](int reg, Value* input, Value* amount) {
      StoreVR(b, reg, b.VectorShl(input, amount, VEC128_TYPE));
      StoreVR(b, reg + 1, b.VectorShr(input, amount, VEC128_TYPE));
    };
    shift(8, LoadVR(b, 4), LoadVR(b, 5));
    shift(10, b.LoadConstantVec128(data), LoadVR(b, 5));
    shift(12, LoadVR(b, 4), b.LoadConstantVec128(counts));
    shift(14, b.LoadConstantVec128(data), b.LoadConstantVec128(counts));
    b.Return();
  });
  test.Run(
      [&](PPCContext* ctx) {
        ctx->v[4] = data;
        ctx->v[5] = counts;
      },
      [](PPCContext* ctx) {
        for (int reg = 8; reg <= 14; reg += 2) {
          CAPTURE(reg);
          CHECK(ctx->v[reg] ==
                vec128i(0x8081807E, 0x0201C02F, 0x10CD2259, 0x2CAA3D7B));
          CHECK(ctx->v[reg + 1] ==
                vec128i(0x80000410, 0x3F040C0B, 0xC40C6845, 0xAC45CD7B));
        }
      });
}

TEST_CASE("Vector shifts mask each lane independently", "[instr][lanes]") {
  SECTION("byte") { CheckShifts<uint8_t>(INT8_TYPE); }
  SECTION("halfword") { CheckShifts<uint16_t>(INT16_TYPE); }
  SECTION("word") { CheckShifts<uint32_t>(INT32_TYPE); }
}

TEST_CASE("Vector half conversions use Xenos range and ordering",
          "[instr][lanes]") {
  TestFunction test([](HIRBuilder& b) {
    StoreVR(b, 8, b.Pack(LoadVR(b, 4), PACK_TYPE_FLOAT16_2));
    StoreVR(b, 9, b.Pack(LoadVR(b, 4), PACK_TYPE_FLOAT16_4));
    StoreVR(b, 10, b.Unpack(LoadVR(b, 5), PACK_TYPE_FLOAT16_2));
    StoreVR(b, 11, b.Unpack(LoadVR(b, 5), PACK_TYPE_FLOAT16_4));
    b.Return();
  });
  // Signed zero, denormals, ties, saturation, exponent 31 and non-finite input.
  const vec128_t floats[] = {
      vec128i(0, 0x80000000, 0x387FFFFF, 0xB87FFFFF),
      vec128i(0x38800000, 0xB8800000, 0x3F801000, 0xBF803000),
      vec128i(0x3F803000, 0xBF801000, 0x477FF000, 0xC77FF000),
      vec128i(0x47800000, 0xC7800000, 0x47FFDFFF, 0xC7FFDFFF),
      vec128i(0x47FFE000, 0xC7FFE000, 0x7F800000, 0xFF800000),
      vec128i(0x7FC00000, 0xFFC00001, 0x7F7FFFFF, 0xFF7FFFFF)};
  const uint32_t halves[] = {0x00008000, 0x03FF83FF, 0x04008400, 0x7C00FC00,
                             0x7FFFFFFF, 0x7D00FD00, 0x3C01BC01};
  for (unsigned k = 0; k < std::size(floats); ++k) {
    const auto packed = vec128i(~0u, ~0u, halves[k], halves[k + 1]);
    test.Run(
        [&](PPCContext* ctx) {
          ctx->v[4] = floats[k];
          ctx->v[5] = packed;
        },
        [&](PPCContext* ctx) {
          for (unsigned n : {2u, 4u}) {
            CAPTURE(k, n);
            vec128_t encoded{};
            vec128_t decoded = vec128f(0, 0, 0, 1);
            for (unsigned i = 0; i < n; ++i) {
              unsigned lane = (8 - n + i) ^ 1;
              encoded.u16[lane] =
                  float_to_xenos_half(floats[k].f32[i], false, n == 4);
              decoded.f32[i] = xenos_half_to_float(packed.u16[lane]);
            }
            CHECK(ctx->v[n == 2 ? 8 : 9] == encoded);
            CHECK(ctx->v[n == 2 ? 10 : 11] == decoded);
          }
        });
  }
}

TEST_CASE("Dot products accumulate in pairs and broadcast every lane",
          "[instr][dot]") {
  const auto fixed = vec128f(2.5f, -1, 0.5f, 4);
  TestFunction test([&](HIRBuilder& b) {
    auto a = LoadVR(b, 4);
    auto c = LoadVR(b, 5);
    auto k = b.LoadConstantVec128(fixed);
    StoreVR(b, 8, b.DotProduct3(a, c));
    StoreVR(b, 9, b.DotProduct4(a, c));
    StoreVR(b, 10, b.DotProduct3(a, a));
    StoreVR(b, 11, b.DotProduct4(c, c));
    StoreVR(b, 12, b.DotProduct3(k, a));
    StoreVR(b, 13, b.DotProduct4(c, k));
    b.Return();
  });
  const float maximum = std::numeric_limits<float>::max();
  const float infinity = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  auto run = [&](vec128_t a, vec128_t c) {
    test.Run(
        [&](PPCContext* ctx) {
          ctx->v[4] = a;
          ctx->v[5] = c;
        },
        [&](PPCContext* ctx) {
          auto check = [&](int reg, vec128_t lhs, vec128_t rhs, bool dot3) {
            double p[4];
            for (int i = 0; i < 4; ++i) {
              p[i] = double(lhs.f32[i]) * double(rhs.f32[i]);
            }
            double sum = (p[0] + p[2]) + (dot3 ? p[1] : p[1] + p[3]);
            CAPTURE(reg, sum);
            if (std::isnan(sum) ||
                (std::isfinite(sum) && std::fabs(sum) > maximum)) {
              for (float value : ctx->v[reg].f32) {
                CHECK(std::isnan(value));
              }
            } else {
              CHECK(ctx->v[reg] == vec128f(float(sum)));
            }
          };
          check(8, a, c, true);
          check(9, a, c, false);
          check(10, a, a, true);
          check(11, c, c, false);
          check(12, fixed, a, true);
          check(13, c, fixed, false);
        });
  };
  run(vec128f(1, 2, 3, 4), vec128f(7, -2, 1, 10));
  run(vec128f(0x1p60f, 1, -0x1p60f, 2), vec128f(1));
  run(vec128f(maximum, 0, 0, 0), vec128f(-2, 0, 0, 0));
  run(vec128f(1, 2, 3, nan), vec128f(7, 5, -2, 4));
  run(vec128f(-infinity, 1, 0, 0), vec128f(1, 1, 1, -infinity));
  run(vec128f(-0.0f), vec128f(1));
  for (int i = -16; i <= 16; ++i) {
    float v = float(i) / 7.0f;
    run(vec128f(v, 1 + v, v * v, 4 - v), vec128f(1 - v, v / 3, -v, v));
  }
}

#if XE_ARCH_ARM64
TEST_CASE("PPC rounding and non-IEEE settings use the correct FPCR bits",
          "[instr][rounding]") {
  TestFunction test([](HIRBuilder& b) {
    b.SourceOffset(0x80000000);
    b.SetRoundingMode(b.Truncate(LoadGPR(b, 3), INT32_TYPE));
    auto a = LoadVR(b, 4);
    auto v = LoadVR(b, 5);
    auto sum = b.DotProduct3(a, v);
    b.SourceOffset(0x80000004);
    auto result = b.DotProduct4(sum, a);
    StoreVR(b, 6, result);
    StoreFPR(b, 10, b.Add(LoadFPR(b, 4), LoadFPR(b, 5)));
    StoreFPR(b, 11, b.Add(LoadFPR(b, 6), LoadFPR(b, 7)));
    StoreFPR(b, 12, b.Mul(LoadFPR(b, 8), LoadFPR(b, 9)));
    b.SetRoundingMode(b.LoadConstantInt32(0));
    b.Return();
  });
  auto read_fpcr = [] {
    uint64_t fpcr;
    asm volatile("mrs %0, fpcr" : "=r"(fpcr));
    return fpcr;
  };
  auto* backend = test.processors.front()->backend();
  const uint64_t previous_fpcr = read_fpcr();
  constexpr uint64_t modes[] = {0, 3, 1, 2, 4, 7, 5, 6};
  for (uint32_t mode = 0; mode < 8; ++mode) {
    CAPTURE(mode);
    backend->SetGuestRoundingMode(nullptr, mode);
    const uint64_t fpcr = read_fpcr();
    asm volatile("msr fpcr, %0" : : "r"(previous_fpcr));
    CHECK(((fpcr >> 22) & 7) == modes[mode]);
    CHECK((fpcr & (1ull << 25)) == (previous_fpcr & (1ull << 25)));

    test.Run(
        [&](PPCContext* ctx) {
          ctx->r[3] = mode;
          ctx->v[4] = vec128f(1, 1, 0, 0);
          ctx->v[5] = vec128f(1, 0x1p-24f, 0, 0);
          ctx->f[4] = 1;
          ctx->f[5] = 0x1.8p-53;
          ctx->f[6] = -1;
          ctx->f[7] = -0x1.8p-53;
          ctx->f[8] = std::numeric_limits<double>::min();
          ctx->f[9] = 0.5;
        },
        [&](PPCContext* ctx) {
          // VMX always rounds to nearest. Scalar operations must see the
          // original guest controls immediately after the VMX instructions.
          CHECK(ctx->v[6] == vec128f(2));
          const bool up = (mode & 3) == 0 || (mode & 3) == 2;
          const bool down = (mode & 3) == 0 || (mode & 3) == 3;
          CHECK(ctx->f[10] == (up ? 0x1.0000000000001p0 : 1.0));
          CHECK(ctx->f[11] == (down ? -0x1.0000000000001p0 : -1.0));
          CHECK(ctx->f[12] == ((mode & 4) ? 0.0 : 0x1p-1023));
        });
  }
  asm volatile("msr fpcr, %0" : : "r"(previous_fpcr));
}
#endif  // XE_ARCH_ARM64

}  // namespace
